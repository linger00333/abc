"""Exportable ProTravEFElev wrapper (unrolled query_chunk=720 + avg_pool2d) & §3.7 FP32/FP16 parity verifier."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

PKG_ROOT = Path(__file__).resolve().parent
if str(PKG_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT.parent))

from protrav_ros.array_utils import to_numpy  # noqa: E402
from protrav_ros.eval_roscar import load_trained_model  # noqa: E402
from protrav_ros.roscar_dataset import RosCarDataset  # noqa: E402
from reo_core import nerf_positional_encoding  # noqa: E402


class ExportableProTravEFElev(nn.Module):
    """Static-shape, TRT/ONNX-friendly wrapper with unrolled query_chunk slices and FP32 uncertainty tail."""

    def __init__(self, base_model, temperature: float = 1.0, fp16_body: bool = False):
        super().__init__()
        base_model.eval()
        self.backbone = base_model.backbone
        self.height = base_model.height
        self.sampler = base_model.sampler
        self.fp16_body = bool(fp16_body)

        enc = self.height.image_encoder
        ph, pw = enc.pool_size
        self.pool_size = (int(ph), int(pw))
        self.num_grids_z = int(self.height.num_grids_z)
        self.num_grids_x = int(self.height.num_grids_x)
        self.attn_grid = (int(self.height.attn_grid[0]), int(self.height.attn_grid[1]))

        n_q = self.attn_grid[0] * self.attn_grid[1]
        chunk = int(self.height.query_chunk)
        assert n_q % chunk == 0, f'N_Q={n_q} must divide query_chunk={chunk}'
        self.chunk_slices = tuple((i * chunk, (i + 1) * chunk) for i in range(n_q // chunk))

        dev = base_model.bin_centers.device
        with torch.no_grad():
            ys = torch.linspace(-1.0, 1.0, ph, device=dev, dtype=torch.float32)
            xs = torch.linspace(-1.0, 1.0, pw, device=dev, dtype=torch.float32)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
            coords_2d = torch.stack((grid_x, grid_y), dim=-1).reshape(1, ph * pw, 2)
            freq = (2.0 ** torch.arange(enc.num_freqs, device=dev, dtype=torch.float32)) * math.pi
            scaled = coords_2d.unsqueeze(-1) * freq
            pos = torch.cat((scaled.sin(), scaled.cos()), dim=-1).reshape(1, ph * pw, -1)
            token_pos = (enc.pos_proj(pos) + enc.token_pos_embed).detach().float()

            coords_3d = self.height.build_query_grid(1, dev, torch.float32, self.attn_grid)
            encoded_3d = nerf_positional_encoding(coords_3d, enc.num_freqs, bounds=self.height.coord_bounds)
            q_base = (self.height.query_norm(self.height.query_embed(encoded_3d)) + self.height.query_pos_embed[:, :n_q]).detach().float()

        self.register_buffer('token_pos', token_pos)
        self.register_buffer('query_base', q_base)
        self.register_buffer('bin_centers', base_model.bin_centers.detach().float().view(1, -1, 1, 1))
        self.register_buffer('tail15_mask', (base_model.bin_centers.detach().float().abs() >= 15.0).view(1, -1, 1, 1))
        self.register_buffer('temperature', torch.tensor(float(temperature), device=dev, dtype=torch.float32))

    def _forward_body(self, image: torch.Tensor) -> torch.Tensor:
        b = image.shape[0]
        feature = self.backbone(image)
        enc = self.height.image_encoder
        projected = enc.proj(feature)
        projected = F.avg_pool2d(projected, kernel_size=2, stride=2)
        tokens = projected.flatten(2).transpose(1, 2)
        tokens = enc.norm(tokens) + self.token_pos.to(dtype=tokens.dtype)

        query = self.query_base.to(dtype=tokens.dtype).expand(b, -1, -1)
        outs = []
        for s0, s1 in self.chunk_slices:
            piece = query[:, s0:s1]
            for block in self.height.blocks:
                piece, _ = block(piece, tokens)
            outs.append(piece)
        query_cat = torch.cat(outs, dim=1)

        nz, nx = self.attn_grid
        bev = F.interpolate(
            query_cat.transpose(1, 2).reshape(b, -1, nz, nx),
            size=(self.num_grids_z, self.num_grids_x),
            mode='bilinear',
            align_corners=False,
        )
        if self.sampler is not None:
            cell = bev.flatten(2).transpose(1, 2)
            fine = self.sampler.fine_proj(feature)
            add, _ = self.sampler(cell, tokens, fine)
            bev = bev + add.transpose(1, 2).reshape_as(bev)
        return self.height.bev_head(self.height.bev_refine(bev))

    def forward(self, image: torch.Tensor):
        if self.fp16_body and image.is_cuda:
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                logits = self._forward_body(image)
        else:
            logits = self._forward_body(image)

        logits_fp32 = logits.float()
        probs = F.softmax(logits_fp32 / self.temperature, dim=1)
        mu = (probs * self.bin_centers).sum(dim=1)
        var = (probs * (self.bin_centers - mu.unsqueeze(1)) ** 2).sum(dim=1)
        sigma = torch.sqrt(var.clamp_min(1e-8))
        p_ovf = probs[:, 0] + probs[:, -1]
        p_tail15 = (probs * self.tail15_mask.to(probs.dtype)).sum(dim=1)
        return logits_fp32, mu, sigma, p_ovf, p_tail15


def compute_risk_class(mu: torch.Tensor, p_tail15: torch.Tensor) -> torch.Tensor:
    """Discrete R550 risk class (0=safe, 1=caution, 2=lethal) matching §3.5 h_clr=2.5 cm."""
    # Neighbor 3x3 local height range proxy for step s_n
    mu_pad = F.pad(mu.unsqueeze(1), (1, 1, 1, 1), mode='replicate')
    s_max = F.max_pool2d(mu_pad, kernel_size=3, stride=1) - (-F.max_pool2d(-mu_pad, kernel_size=3, stride=1))
    s_n = s_max[:, 0]
    lethal = (s_n > 2.5) | (mu.abs() >= 2.5) | (p_tail15 >= 0.5)
    caution = (~lethal) & ((s_n >= 1.5) | (mu.abs() >= 1.5))
    cls = torch.zeros_like(mu, dtype=torch.int64)
    cls[caution] = 1
    cls[lethal] = 2
    return cls


def benchmark_latency(mod: nn.Module, x: torch.Tensor, warmup: int = 40, iters: int = 100):
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for _ in range(warmup):
            _ = mod(x)
        torch.cuda.synchronize()
        times_ms = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = mod(x)
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        'mean_ms': float(arr.mean()),
        'p50_ms': float(np.percentile(arr, 50)),
        'p95_ms': float(np.percentile(arr, 95)),
        'hz': float(1000.0 / arr.mean()),
        'peak_vram_gb': float(torch.cuda.max_memory_allocated() / (1024 ** 3)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', type=Path, required=True)
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--split', choices=['block60', 'loro_r03'], default='block60')
    ap.add_argument('--out-dir', type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((PKG_ROOT / 'configs/roscar_ef_elev.yaml').read_text(encoding='utf-8'))
    ckpt = torch.load(args.run_dir / 'checkpoints/best.ckpt', map_location='cpu', weights_only=False)
    eval_cfg = ckpt.get('config', cfg)
    eval_cfg['paths'] = cfg['paths']

    device = torch.device('cuda:0')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    base_model, best_ep, best_val_mae = load_trained_model('ef_elev', args.run_dir, eval_cfg, device)
    exp_fp32 = ExportableProTravEFElev(base_model, temperature=args.temperature, fp16_body=False).to(device).eval()
    exp_fp16 = ExportableProTravEFElev(base_model, temperature=args.temperature, fp16_body=True).to(device).eval()

    h_in, w_in = [int(v) for v in eval_cfg['camera']['img_in_hw']]
    dummy = torch.randn(1, 3, h_in, w_in, device=device, dtype=torch.float32)

    # 1. Exact eager FP32 check vs ProTravEFElev
    with torch.inference_mode():
        ref_out = base_model.components(dummy)
        lg32, mu32, sig32, _, _ = exp_fp32(dummy)
        eager_diff_logits = float((ref_out['logits'].float() - lg32).abs().max().item())
        ref_p = F.softmax(ref_out['logits'].float() / args.temperature, dim=1)
        ref_mu = (ref_p * exp_fp32.bin_centers).sum(dim=1)
        eager_diff_mu = float((ref_mu - mu32).abs().max().item())
    assert eager_diff_logits < 5e-3 and eager_diff_mu < 5e-3, (
        f'Eager export diff too large: logits={eager_diff_logits}, mu={eager_diff_mu}'
    )

    # 2. TorchScript trace export & verify
    ts_path = args.out_dir / f'protrav_ef_elev_{h_in}x{w_in}_ts.pt'
    with torch.inference_mode():
        traced = torch.jit.trace(exp_fp32, (dummy,))
        traced.save(str(ts_path))
        traced_loaded = torch.jit.load(str(ts_path), map_location=device)
        t_lg, t_mu, t_sig, _, _ = traced_loaded(dummy)
        ts_diff_logits = float((lg32 - t_lg).abs().max().item())
        ts_diff_mu = float((mu32 - t_mu).abs().max().item())
    assert ts_diff_logits < 5e-3 and ts_diff_mu < 5e-3, (
        f'TorchScript diff too large: logits={ts_diff_logits}, mu={ts_diff_mu}'
    )

    # 3. Optional ONNX opset 16 export (if onnx is installed)
    onnx_spec = importlib.util.find_spec('onnx')
    onnx_info = {'onnx_exported': False}
    if onnx_spec is not None:
        onnx_path = args.out_dir / f'protrav_ef_elev_{h_in}x{w_in}_opset16.onnx'
        torch.onnx.export(
            exp_fp32,
            (dummy,),
            str(onnx_path),
            opset_version=16,
            input_names=['image'],
            output_names=['logits', 'mu', 'sigma', 'p_ovf', 'p_tail15'],
        )
        onnx_info = {'onnx_exported': True, 'onnx_path': str(onnx_path), 'opset_version': 16}
    else:
        onnx_info = {
            'onnx_exported': False,
            'reason': 'onnx package not installed in mamba env (kept unmodified due to mixed-NumPy ABI); TorchScript unrolled graph & FP16 parity verified instead.',
        }

    # 4. Full test-set numerical parity: FP32 vs TRT-style FP16 (grid_sample/softmax/moments FP32)
    test_csv = Path(eval_cfg['paths']['splits_dir']) / f'{args.split}_test.csv'
    test_ds = RosCarDataset(str(test_csv), eval_cfg, augment=False)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)

    dmu_all, dsig_all = [], []
    err32_frames, err16_frames = [], []
    cls_agree_cnt, cls_total_cnt = 0, 0

    with torch.inference_mode():
        for b in test_loader:
            x = b['image'].to(device, non_blocking=True)
            gt = b['gt_cm'].to(device, non_blocking=True)
            sup_m = b['sup_mask'].to(device, non_blocking=True)
            in_m = b['inrange_mask'].to(device, non_blocking=True)

            _, mu_32, sig_32, _, pt15_32 = exp_fp32(x)
            _, mu_16, sig_16, _, pt15_16 = exp_fp16(x)

            if in_m.any():
                dmu_all.append(to_numpy((mu_32 - mu_16).abs()[in_m]))
                dsig_all.append(to_numpy((sig_32 - sig_16).abs()[in_m]))
                e32 = float((mu_32[in_m] - gt[in_m]).abs().mean().item())
                e16 = float((mu_16[in_m] - gt[in_m]).abs().mean().item())
                err32_frames.append(e32)
                err16_frames.append(e16)

            if sup_m.any():
                c32 = compute_risk_class(mu_32, pt15_32)
                c16 = compute_risk_class(mu_16, pt15_16)
                cls_agree_cnt += int((c32[sup_m] == c16[sup_m]).sum().item())
                cls_total_cnt += int(sup_m.sum().item())

    dmu_np = np.concatenate(dmu_all)
    dsig_np = np.concatenate(dsig_all)
    mae32 = float(np.mean(err32_frames))
    mae16 = float(np.mean(err16_frames))
    delta_mae = abs(mae16 - mae32)
    cls_agree_pct = 100.0 * float(cls_agree_cnt) / float(max(cls_total_cnt, 1))

    lat_fp32 = benchmark_latency(exp_fp32, dummy)
    lat_fp16 = benchmark_latency(exp_fp16, dummy)

    parity = {
        'run_dir': str(args.run_dir),
        'split': args.split,
        'test_frames': len(test_ds),
        'best_epoch': best_ep,
        'best_val_MAE_cm': best_val_mae,
        'temperature': float(args.temperature),
        'input_hw': [h_in, w_in],
        'query_chunk': int(eval_cfg['ef_elev']['query_chunk']),
        'chunk_slices': [list(s) for s in exp_fp32.chunk_slices],
        'eager_diff_logits': eager_diff_logits,
        'eager_diff_mu': eager_diff_mu,
        'torchscript_path': str(ts_path),
        'torchscript_diff_logits': ts_diff_logits,
        'torchscript_diff_mu': ts_diff_mu,
        'onnx': onnx_info,
        'fp16_parity': {
            'delta_mu_p50_cm': float(np.percentile(dmu_np, 50)),
            'delta_mu_p99_cm': float(np.percentile(dmu_np, 99)),
            'delta_mu_max_cm': float(dmu_np.max()),
            'delta_sigma_p50_cm': float(np.percentile(dsig_np, 50)),
            'delta_sigma_p99_cm': float(np.percentile(dsig_np, 99)),
            'delta_sigma_max_cm': float(dsig_np.max()),
            'mae_fp32_cm': mae32,
            'mae_fp16_cm': mae16,
            'delta_mae_cm': delta_mae,
            'risk_class_agreement_pct': cls_agree_pct,
            'gates_passed': {
                'delta_mu_p99_le_0p10': bool(np.percentile(dmu_np, 99) <= 0.10),
                'delta_sigma_p99_le_0p10': bool(np.percentile(dsig_np, 99) <= 0.10),
                'delta_mae_le_0p01': bool(delta_mae <= 0.01),
                'risk_class_ge_99p5': bool(cls_agree_pct >= 99.5),
            },
        },
        'benchmark_a100_b1': {
            'fp32': lat_fp32,
            'fp16': lat_fp16,
        },
    }

    rep_path = args.out_dir / 'export_parity_report.json'
    rep_path.write_text(json.dumps(parity, indent=2), encoding='utf-8')
    print(json.dumps(parity, indent=2), flush=True)


if __name__ == '__main__':
    main()
