"""P2.3 Zero-retrain uncertainty re-evaluation on RSRD-dense and data1 (E2, E4, E10).

Runs in /home/lixl/miniconda3/envs/mamba/bin/python.
Outputs JSON/CSV summaries under /data/lixl/protrav_project/results/zero_retrain/.
"""
import argparse
from contextlib import nullcontext
import csv
import json
import math
from pathlib import Path
import pickle
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

PKG_ROOT = Path(__file__).resolve().parent
if str(PKG_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT.parent))

ABC_ROOT = Path('/data/lixl/protrav_project/code/abc')
EXP_ROOT = Path('/home/lixl/Project/roadbev_5mix/reo/experiments')
RELEASE_CKPTS = Path('/home/lixl/Project/roadbev_5mix/reo/release/ef_elev_paper_20261016/checkpoints_weights_only')

from protrav_ros.array_utils import to_numpy, to_torch  # noqa: E402
from protrav_ros.model_factory import RoadBEVModelLogitsAdapter  # noqa: E402
from protrav_ros.uncertainty import (  # noqa: E402
    UncertaintyAccumulator,
    build_temperature_map,
    encode_gt_bins,
    fit_distance_temperature,
    fit_scalar_temperature,
    logits_to_moments,
    make_bin_centers,
)

for _p in (str(ABC_ROOT / 'src/ef_elev'), str(ABC_ROOT / 'src/roadbev')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from geometry import axis_rotation, project_points  # noqa: E402
from improved import Improved  # noqa: E402
from models.model import Elevation  # noqa: E402
from sampler import Exp29  # noqa: E402
from self_inference import SelfSfree  # noqa: E402


def warp_image_a2_safe(source_rgb: np.ndarray, k_half: np.ndarray, delta: np.ndarray, output_wh=(960, 528)):
    """Exact match to abc/src/ef_elev/geometry.py:warp_image_a2 without torch.from_numpy."""
    w, h = map(int, output_wh)
    if np.array_equal(delta, np.eye(3)):
        return source_rgb[:h, :w].copy(), np.ones((h, w), dtype=bool)
    k = np.asarray(k_half, dtype=np.float64)
    homography = k @ delta @ np.linalg.inv(k)
    src_h, src_w = source_rgb.shape[:2]
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    dest = np.stack([xx, yy, np.ones((h, w))], axis=0).reshape(3, -1)
    mapped = np.linalg.inv(homography) @ dest
    uv = mapped[:2] / mapped[2:]
    grid_np = np.stack([2.0 * uv[0] / (src_w - 1) - 1.0, 2.0 * uv[1] / (src_h - 1) - 1.0], axis=-1)
    grid = to_torch(grid_np.astype(np.float32).reshape(1, h, w, 2))
    pixels = to_torch(np.array(source_rgb, copy=True), dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
    ones = torch.ones((1, 1, src_h, src_w), dtype=torch.float32)
    with torch.inference_mode():
        transformed = torch.nn.functional.grid_sample(pixels, grid, mode='bilinear', padding_mode='zeros', align_corners=True)
        support = torch.nn.functional.grid_sample(ones, grid, mode='bilinear', padding_mode='zeros', align_corners=True)
    warped = to_numpy(transformed[0].permute(1, 2, 0).round().clamp(0, 255).to(torch.uint8))
    sup_np = to_numpy(support[0, 0]) >= (1.0 - 1e-6)
    return warped, sup_np


def rsrd_indices_safe(k: np.ndarray, rotation: np.ndarray) -> torch.Tensor:
    grid_res = torch.tensor([0.03, 0.01, 0.03], dtype=torch.float32)
    roi_x = torch.tensor([-1.0, 0.92], dtype=torch.float32)
    roi_z = torch.tensor([2.16, 7.08], dtype=torch.float32)
    horizontal = torch.zeros((164, 64, 2), dtype=torch.float32)
    horizontal[:, :, 0] = (torch.arange(64) * grid_res[0] + roi_x[0] + grid_res[0] / 2)[None].repeat(164, 1)
    horizontal[:, :, 1] = (-torch.arange(164) * grid_res[2] + roi_z[1] - grid_res[2] / 2)[:, None].repeat(1, 64)
    voxels = torch.zeros((164, 64, 40, 3), dtype=torch.float32)
    voxels[:, :, :, [0, 2]] = horizontal.unsqueeze(2).repeat(1, 1, 40, 1)
    voxels[:, :, :, 1] = (torch.arange(40) * grid_res[1] + 1.1 - 0.2 + grid_res[1] / 2)[None, None].repeat(164, 64, 1)
    camera = to_torch(np.asarray(rotation, dtype=np.float32)) @ voxels.reshape(-1, 3).T
    feature_k = to_torch(np.asarray(k, dtype=np.float32)) / 4.0
    feature_k[2, 2] = 1.0
    uvz = feature_k @ camera
    indices = torch.floor(uvz[:2] / uvz[2:]).long()
    indices[0].clamp_(0, 239)
    indices[1].clamp_(0, 131)
    return indices


class RSRDCondDataset(Dataset):
    def __init__(self, samples, gt_dir: Path, cond: dict, is_baseline: bool):
        self.samples = samples
        self.gt_dir = gt_dir
        self.cond = cond
        self.is_baseline = is_baseline

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i: int):
        s = self.samples[i]
        sid = s['sample_id']
        with Image.open(s['image_path']) as im:
            raw = np.asarray(im.convert('RGB')).copy()
        with np.load(self.gt_dir / f'{sid}.npz', allow_pickle=False) as f:
            gt = f['ele_gt'].astype(np.float32).copy()
            mask = f['ele_mask'].astype(bool).copy()
            r = f['r_vert2cam'].astype(np.float32).copy()
            k = f['K'].astype(np.float32).copy()
            centers = f['centers'].astype(np.float64).copy()

        if self.cond['family'] == 'rotation':
            delta = axis_rotation(self.cond['axis'], self.cond['deg'])
            img_arr, support = warp_image_a2_safe(raw, k, delta)
            xyz = np.c_[centers[:, 0], 1.1 - gt.reshape(-1) / 100.0, centers[:, 1]].T
            cam = delta @ r.astype(np.float64) @ xyz
            uv = project_points(k.astype(np.float64), cam)
            finite = np.isfinite(uv).all(0) & (cam[2] > 0)
            uv = np.where(np.isfinite(uv), uv, -9999.0)
            xx = np.floor(uv[0]).astype(int)
            yy = np.floor(uv[1]).astype(int)
            inside = finite & (xx >= 0) & (xx + 1 < 960) & (yy >= 0) & (yy + 1 < 528)
            x = np.clip(xx, 0, 958)
            y = np.clip(yy, 0, 526)
            vis = (inside & support[y, x] & support[y + 1, x] & support[y, x + 1] & support[y + 1, x + 1]).reshape(gt.shape)
            eval_mask = mask & vis & (np.abs(gt) < 20.0)
        else:
            img_arr = raw[:528, :960].copy()
            eval_mask = mask & (np.abs(gt) < 20.0)

        img_t = to_torch(img_arr, dtype=torch.float32).permute(2, 0, 1)
        if self.is_baseline:
            img_t = (img_t / 255.0 - 0.5) / 0.5
            idx_t = rsrd_indices_safe(k, r)
        else:
            img_t = img_t / 127.5 - 1.0
            idx_t = torch.empty(0, dtype=torch.long)

        bin_idx = encode_gt_bins(gt, 80, 20.0, 0.5)
        return {
            'image': img_t,
            'indices': idx_t,
            'gt_cm': to_torch(gt, dtype=torch.float32),
            'bin_idx': to_torch(bin_idx, dtype=torch.long),
            'eval_mask': to_torch(eval_mask, dtype=torch.bool),
            'sample_id': sid,
        }


def build_rsrd_conditions():
    conds = [{'name': 'clean', 'family': 'clean', 'axis': None, 'deg': 0}]
    for axis in ('pitch', 'roll'):
        for mag in (1, 2, 3, 5):
            for deg in (-mag, mag):
                conds.append({'name': f'rot_{axis}_{deg:+d}', 'family': 'rotation', 'axis': axis, 'deg': deg})
    return conds


def load_rsrd_model(method: str, seed: int, device: torch.device):
    if method == 'S_free':
        cfg = json.loads((ABC_ROOT / f'configs/S_free_s{seed}.json').read_text())['config']
        model = Exp29(cfg, initialize=False).to(device).eval()
        ckpt_path = RELEASE_CKPTS / f'S_free_s{seed}_final50.pt'
        payload = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        model.load_state_dict(payload['model'], strict=True)
        return model, 'bf16', 8
    if method == 'exp21':
        cfg = json.loads((ABC_ROOT / f'configs/S_free_s{seed}.json').read_text())['config']
        model = Improved(cfg, initialize=False).to(device).eval()
        if seed == 307:
            ckpt_path = EXP_ROOT / 'exp24_rsrd_dense_dataset_only_s307_20261014/runs/A_HF_light/checkpoints/final_epoch50.ckpt'
        else:
            ckpt_path = EXP_ROOT / f'exp28_rsrd_dense_multiseed_20261015/seeds/s{seed}/reo/runs/A_HF_light/checkpoints/final_epoch50.ckpt'
        payload = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        model.load_state_dict(payload['model'], strict=True)
        return model, 'bf16', 8
    if method in ('baseline', 'baseline_aug'):
        base_m = Elevation(False, [64, 40, 164], 0.2, 0.5).to(device).eval()
        if seed == 307:
            ckpt_path = EXP_ROOT / f'exp26_rsrd_dense_baseline_aug_s307_20261014/runs/{method}/checkpoints/final_epoch50.ckpt'
        else:
            ckpt_path = EXP_ROOT / f'exp28_rsrd_dense_multiseed_20261015/seeds/s{seed}/baseline/runs/{method}/checkpoints/final_epoch50.ckpt'
        payload = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        base_m.load_state_dict(payload['model'], strict=True)
        return RoadBEVModelLogitsAdapter(base_m).to(device).eval(), 'fp32', 1
    raise ValueError(method)


def run_rsrd(out_dir: Path, device: torch.device):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True

    man = json.loads((EXP_ROOT / 'exp24_rsrd_dense_dataset_only_s307_20261014/artifacts/manifest.json').read_text())
    samples = man['split']['test']
    assert len(samples) == 296
    gt_dir = EXP_ROOT / 'rsrd_dense_exact_cache_20261014/artifacts/gt/test'

    bin_centers_np = make_bin_centers(80, 20.0, 0.5)
    bin_centers_t = to_torch(bin_centers_np, dtype=torch.float32).to(device)
    # RSRD Z coords: [7.08..2.16) m, 164 rows -> 3 bands: [2.16,3.8), [3.8,5.4), [5.4,7.08]
    gz = 7.08 - (np.arange(164, dtype=np.float32) + 0.5) * 0.03
    z_grid = np.repeat(gz[:, None], 64, axis=1)
    z_edges = [2.16, 3.80, 5.40, 7.08]
    z_grid_t = to_torch(z_grid, dtype=torch.float32).to(device)

    methods = ['S_free', 'exp21', 'baseline_aug', 'baseline']
    expected_clean_mae = {'S_free': 1.184, 'exp21': 1.241, 'baseline_aug': 0.962, 'baseline': 1.102}
    seeds = [307, 1101, 2202]
    conds = build_rsrd_conditions()

    all_rows = []
    summary = {'dataset': 'RSRD-dense', 'frames': 296, 'conditions': len(conds), 'methods': {}}

    for method in methods:
        is_base = method.startswith('baseline')
        models = {}
        amp_mode = 'fp32'
        bs = 1
        for s in seeds:
            m, amp_mode, bs = load_rsrd_model(method, s, device)
            models[s] = m

        # Pass 1: clean condition -> verify Table I MAE parity + collect logits for 5-fold temperature fitting
        clean_ds = RSRDCondDataset(samples, gt_dir, conds[0], is_base)
        clean_loader = DataLoader(clean_ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)

        # Store per-frame subsampled (stride 2) logits per seed on CPU for 5-fold cross-fitting
        frame_logits = {s: [] for s in seeds}
        frame_targets = []
        frame_z = []
        clean_acc = {s: UncertaintyAccumulator(bin_centers_np, 0.5, seed=s) for s in seeds}

        autocast_ctx = torch.autocast('cuda', dtype=torch.bfloat16) if amp_mode == 'bf16' else nullcontext()
        with torch.inference_mode():
            for b in clean_loader:
                x = b['image'].to(device, non_blocking=True)
                gt = b['gt_cm'].to(device, non_blocking=True)
                bidx = b['bin_idx'].to(device, non_blocking=True)
                mask = b['eval_mask'].to(device, non_blocking=True)
                idx = b['indices'].to(device, non_blocking=True) if is_base else None

                for s in seeds:
                    with autocast_ctx:
                        out = models[s].components(x, idx) if is_base else models[s].components(x)
                    logits = out['logits'].float()
                    mom = logits_to_moments(logits, bin_centers_t, 1.0)
                    clean_acc[s].update_batch(mom['probs'], mom['mu'], mom['sigma'], mom['p_ovf'], gt, bidx, mask, sample_ids=b['sample_id'])

                    # Subsample pixels (every 4th valid pixel per frame) for fast 5-fold LBFGS
                    for fi in range(logits.shape[0]):
                        mf = mask[fi]
                        zf = logits[fi].permute(1, 2, 0)[mf][::4].cpu()
                        frame_logits[s].append(zf)
                        if s == seeds[0]:
                            frame_targets.append(bidx[fi][mf][::4].cpu())
                            frame_z.append(z_grid_t[mf][::4].cpu())

        clean_seed_maes = [clean_acc[s].summarize()['MAE_cm'] for s in seeds]
        mean_clean_mae = float(np.mean(clean_seed_maes))
        diff = abs(mean_clean_mae - expected_clean_mae[method])
        print(f'[RSRD Parity] {method}: clean MAE = {mean_clean_mae:.4f} (seeds={clean_seed_maes}), expected={expected_clean_mae[method]:.3f}, diff={diff:.4f}', flush=True)
        assert diff <= 0.02, f'RSRD parity failure for {method}: {mean_clean_mae} vs {expected_clean_mae[method]}'

        # 5-fold cross-fitting of scalar T and T(z) on clean frames, plus full clean T for OOD conditions
        n_frames = len(samples)
        fold_size = (n_frames + 4) // 5
        fold_t = {s: [] for s in seeds}
        fold_tz = {s: [] for s in seeds}
        full_t = {}
        full_tz = {}
        for s in seeds:
            all_z_s = torch.cat(frame_logits[s], dim=0).to(device)
            all_y = torch.cat(frame_targets, dim=0).to(device)
            all_zv = torch.cat(frame_z, dim=0).to(device)
            full_t[s] = fit_scalar_temperature(all_z_s, all_y)
            full_tz[s] = fit_distance_temperature(all_z_s, all_y, all_zv, z_edges)
            for kfold in range(5):
                a, b_idx = kfold * fold_size, min((kfold + 1) * fold_size, n_frames)
                tr_idx = [fi for fi in range(n_frames) if not (a <= fi < b_idx)]
                tr_z = torch.cat([frame_logits[s][fi] for fi in tr_idx], dim=0).to(device)
                tr_y = torch.cat([frame_targets[fi] for fi in tr_idx], dim=0).to(device)
                tr_zv = torch.cat([frame_z[fi] for fi in tr_idx], dim=0).to(device)
                fold_t[s].append(fit_scalar_temperature(tr_z, tr_y))
                fold_tz[s].append(fit_distance_temperature(tr_z, tr_y, tr_zv, z_edges))
            del all_z_s, all_y, all_zv

        del frame_logits, frame_targets, frame_z

        # Pass 2: Evaluate all 17 conditions (clean uses 5-fold out-of-fold T; OOD uses full clean T)
        method_res = {'clean_parity_mae': mean_clean_mae, 'full_clean_T': full_t, 'full_clean_Tz': full_tz, 'conditions': {}}
        for cond in conds:
            ds_c = RSRDCondDataset(samples, gt_dir, cond, is_base)
            loader_c = DataLoader(ds_c, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)

            acc_map = {}
            for cal in ('T1', 'T_scalar', 'T_dist'):
                for s in seeds:
                    acc_map[(cal, s)] = UncertaintyAccumulator(bin_centers_np, 0.5, seed=s)
                acc_map[(cal, 'ens')] = UncertaintyAccumulator(bin_centers_np, 0.5, seed=999)

            frame_offset = 0
            with torch.inference_mode():
                for b in loader_c:
                    x = b['image'].to(device, non_blocking=True)
                    gt = b['gt_cm'].to(device, non_blocking=True)
                    bidx = b['bin_idx'].to(device, non_blocking=True)
                    mask = b['eval_mask'].to(device, non_blocking=True)
                    idx = b['indices'].to(device, non_blocking=True) if is_base else None
                    bsz = x.shape[0]

                    ens_probs = {'T1': 0.0, 'T_scalar': 0.0, 'T_dist': 0.0}
                    for s in seeds:
                        with autocast_ctx:
                            out = models[s].components(x, idx) if is_base else models[s].components(x)
                        logits = out['logits'].float()

                        # Choose OOF temperature for clean, full clean T for rotation OOD
                        if cond['family'] == 'clean':
                            t_sc_list = [fold_t[s][min((frame_offset + fi) // fold_size, 4)] for fi in range(bsz)]
                            t_sc = torch.tensor(t_sc_list, device=device, dtype=torch.float32).view(bsz, 1, 1, 1)
                            tz_maps = [build_temperature_map(z_grid, z_edges, fold_tz[s][min((frame_offset + fi) // fold_size, 4)]) for fi in range(bsz)]
                            t_dz = torch.cat(tz_maps, dim=0).to(device)
                        else:
                            t_sc = full_t[s]
                            t_dz = build_temperature_map(z_grid, z_edges, full_tz[s]).to(device)

                        for cal_name, t_arg in (('T1', 1.0), ('T_scalar', t_sc), ('T_dist', t_dz)):
                            mom = logits_to_moments(logits, bin_centers_t, t_arg)
                            acc_map[(cal_name, s)].update_batch(mom['probs'], mom['mu'], mom['sigma'], mom['p_ovf'], gt, bidx, mask, sample_ids=b['sample_id'])
                            ens_probs[cal_name] = ens_probs[cal_name] + mom['probs'] / len(seeds)

                    for cal_name in ('T1', 'T_scalar', 'T_dist'):
                        p_ens = ens_probs[cal_name]
                        c_view = bin_centers_t.view(1, -1, 1, 1)
                        mu_e = (p_ens * c_view).sum(dim=1)
                        var_e = (p_ens * (c_view - mu_e.unsqueeze(1)) ** 2).sum(dim=1)
                        sig_e = torch.sqrt(var_e.clamp_min(1e-8))
                        povf_e = p_ens[:, 0] + p_ens[:, -1]
                        acc_map[(cal_name, 'ens')].update_batch(p_ens, mu_e, sig_e, povf_e, gt, bidx, mask, sample_ids=b['sample_id'])

                    frame_offset += bsz

            cond_out = {}
            for cal in ('T1', 'T_scalar', 'T_dist'):
                seed_stats = [acc_map[(cal, s)].summarize() for s in seeds]
                ens_stats = acc_map[(cal, 'ens')].summarize()
                mean_stats = {
                    k: float(np.mean([st[k] for st in seed_stats]))
                    for k in ('MAE_cm', 'RMSE_cm', 'GT0p5_pct', 'NLL', 'CRPS_cm', 'ECE_conf', 'ECE_cdf', 'ECE_gauss', 'AUSE_MAE', 'AUROC_err_gt1cm', 'AUROC_err_gt2cm')
                }
                sd_stats = {
                    f'{k}_sd': float(np.std([st[k] for st in seed_stats], ddof=1))
                    for k in ('MAE_cm', 'NLL', 'CRPS_cm', 'ECE_cdf', 'ECE_conf', 'AUSE_MAE')
                }
                cond_out[cal] = {'mean': mean_stats, 'sd': sd_stats, 'ensemble': ens_stats}
                all_rows.append({'method': method, 'condition': cond['name'], 'calibration': cal, 'agg': '3seed_mean', **mean_stats})
                all_rows.append({'method': method, 'condition': cond['name'], 'calibration': cal, 'agg': '3seed_ens', **{k: ens_stats[k] for k in mean_stats}})

            method_res['conditions'][cond['name']] = cond_out
            print(f"  [RSRD] {method} | {cond['name']} | T1 MAE={cond_out['T1']['mean']['MAE_cm']:.3f} NLL={cond_out['T1']['mean']['NLL']:.3f} ECE_cdf={cond_out['T1']['mean']['ECE_cdf']:.3f} | T_sc ECE_cdf={cond_out['T_scalar']['mean']['ECE_cdf']:.3f} NLL={cond_out['T_scalar']['mean']['NLL']:.3f}", flush=True)

        summary['methods'][method] = method_res
        del models
        torch.cuda.empty_cache()

    (out_dir / 'rsrd_uncertainty_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with (out_dir / 'rsrd_uncertainty_summary.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print('[RSRD] Saved rsrd_uncertainty_summary.json and .csv', flush=True)


class Data1EFFrames(Dataset):
    def __init__(self, split: str):
        base = EXP_ROOT / 'data1_ef_half_bump_20261025/data'
        self.meta = pickle.load((base / f'metadata/{split}/custom_{split}.pkl').open('rb'))
        self.gt_root = base / f'gt/{split}'
        self.image_root = Path('/data/lixl/my_data')

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i: int):
        s = self.meta[i]
        sid = str(s['time'])
        img_path = self.image_root / s['bag'] / 'left_camera' / f"{s['bag']}_left_camera_{sid}.png"
        with Image.open(img_path) as im:
            crop = im.convert('RGB').crop((424, 920, 2024, 1800)).resize((960, 528), Image.BILINEAR)
            arr = np.asarray(crop, dtype=np.float32)
        img_t = to_torch(arr, dtype=torch.float32).permute(2, 0, 1)
        img_t = (img_t / 255.0 - 0.5) / 0.5
        with (self.gt_root / f'{sid}.pkl').open('rb') as fp:
            f = pickle.load(fp)
            gt = np.asarray(f['ele_gt'], dtype=np.float32).copy()
            mask = np.asarray(f['ele_mask'], dtype=bool).copy()
        eval_mask = mask & (np.abs(gt) < 25.0)
        bin_idx = encode_gt_bins(gt, 100, 25.0, 0.5)
        return {
            'image': img_t,
            'gt_cm': to_torch(gt, dtype=torch.float32),
            'bin_idx': to_torch(bin_idx, dtype=torch.long),
            'eval_mask': to_torch(eval_mask, dtype=torch.bool),
            'sample_id': sid,
        }


def run_data1_ef(out_dir: Path, device: torch.device):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True

    seeds = [307, 1101, 2202]
    ckpt_map = {
        307: EXP_ROOT / 'data1_ef_half_bump_20261025/runs/EF_s307/checkpoints/best.ckpt',
        1101: Path('/data/lixl/roadbev_experiments/data1_ef_multiseed_20261201/runs/EF_s1101/checkpoints/best.ckpt'),
        2202: Path('/data/lixl/roadbev_experiments/data1_ef_multiseed_20261201/runs/EF_s2202/checkpoints/best.ckpt'),
    }
    cfg = json.loads((EXP_ROOT / 'data1_ef_half_bump_20261025/runs/EF_s307/run_config.json').read_text())

    models = {}
    for s in seeds:
        m = SelfSfree(cfg, initialize=False).to(device).eval()
        c = torch.load(ckpt_map[s], map_location='cpu', weights_only=False)
        m.load_state_dict(c['model'], strict=True)
        models[s] = m

    bin_centers_np = make_bin_centers(100, 25.0, 0.5)
    bin_centers_t = to_torch(bin_centers_np, dtype=torch.float32).to(device)
    # data1 ROI_Z=[4.0, 10.0), 200 rows @ 3 cm
    gz = 10.0 - (np.arange(200, dtype=np.float32) + 0.5) * 0.03
    z_grid = np.repeat(gz[:, None], 80, axis=1)
    z_edges = [4.0, 6.0, 8.0, 10.0]
    z_grid_t = to_torch(z_grid, dtype=torch.float32).to(device)

    val_ds = Data1EFFrames('val')
    test_ds = Data1EFFrames('test')
    assert len(val_ds) == 1205 and len(test_ds) == 988

    val_logits = {s: [] for s in seeds}
    val_targets = []
    val_z = []
    with torch.inference_mode():
        for b in DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True):
            x = b['image'].to(device, non_blocking=True)
            mask = b['eval_mask'].to(device, non_blocking=True)[0]
            bidx = b['bin_idx'].to(device, non_blocking=True)[0]
            for s in seeds:
                logits = models[s].components(x)['logits'].float()[0]
                val_logits[s].append(logits.permute(1, 2, 0)[mask][::4].cpu())
            val_targets.append(bidx[mask][::4].cpu())
            val_z.append(z_grid_t[mask][::4].cpu())

    val_y = torch.cat(val_targets, dim=0).to(device)
    val_zv = torch.cat(val_z, dim=0).to(device)
    t_scalar = {}
    t_dist = {}
    for s in seeds:
        vz = torch.cat(val_logits[s], dim=0).to(device)
        t_scalar[s] = fit_scalar_temperature(vz, val_y)
        t_dist[s] = fit_distance_temperature(vz, val_y, val_zv, z_edges)
        del vz
    del val_logits, val_targets, val_z, val_y, val_zv

    acc_map = {}
    for cal in ('T1', 'T_scalar', 'T_dist'):
        for s in seeds:
            acc_map[(cal, s)] = UncertaintyAccumulator(bin_centers_np, 0.5, seed=s)
        acc_map[(cal, 'ens')] = UncertaintyAccumulator(bin_centers_np, 0.5, seed=999)

    with torch.inference_mode():
        for b in DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True):
            x = b['image'].to(device, non_blocking=True)
            gt = b['gt_cm'].to(device, non_blocking=True)
            bidx = b['bin_idx'].to(device, non_blocking=True)
            mask = b['eval_mask'].to(device, non_blocking=True)

            ens_probs = {'T1': 0.0, 'T_scalar': 0.0, 'T_dist': 0.0}
            for s in seeds:
                logits = models[s].components(x)['logits'].float()
                t_dz = build_temperature_map(z_grid, z_edges, t_dist[s]).to(device)
                for cal_name, t_arg in (('T1', 1.0), ('T_scalar', t_scalar[s]), ('T_dist', t_dz)):
                    mom = logits_to_moments(logits, bin_centers_t, t_arg)
                    acc_map[(cal_name, s)].update_batch(mom['probs'], mom['mu'], mom['sigma'], mom['p_ovf'], gt, bidx, mask, sample_ids=b['sample_id'])
                    ens_probs[cal_name] = ens_probs[cal_name] + mom['probs'] / len(seeds)

            for cal_name in ('T1', 'T_scalar', 'T_dist'):
                p_ens = ens_probs[cal_name]
                c_view = bin_centers_t.view(1, -1, 1, 1)
                mu_e = (p_ens * c_view).sum(dim=1)
                var_e = (p_ens * (c_view - mu_e.unsqueeze(1)) ** 2).sum(dim=1)
                sig_e = torch.sqrt(var_e.clamp_min(1e-8))
                povf_e = p_ens[:, 0] + p_ens[:, -1]
                acc_map[(cal_name, 'ens')].update_batch(p_ens, mu_e, sig_e, povf_e, gt, bidx, mask, sample_ids=b['sample_id'])

    seed_maes = [acc_map[('T1', s)].summarize()['MAE_cm'] for s in seeds]
    mean_mae = float(np.mean(seed_maes))
    print(f'[data1 EF Parity] test MAE = {mean_mae:.4f} (seeds={seed_maes}), expected=2.0233', flush=True)
    assert abs(mean_mae - 2.0233) <= 0.015

    res = {'method': 'EF-Elev_mono', 'T_scalar': t_scalar, 'T_dist': t_dist, 'per_seed': {}, 'calibrations': {}}
    for cal in ('T1', 'T_scalar', 'T_dist'):
        ss = {str(s): acc_map[(cal, s)].summarize() for s in seeds}
        ens = acc_map[(cal, 'ens')].summarize()
        keys = ('MAE_cm', 'RMSE_cm', 'GT0p5_pct', 'NLL', 'CRPS_cm', 'ECE_conf', 'ECE_cdf', 'ECE_gauss', 'AUSE_MAE', 'AUROC_err_gt1cm', 'AUROC_err_gt2cm')
        res['calibrations'][cal] = {
            'per_seed': ss,
            'mean': {k: float(np.mean([ss[str(s)][k] for s in seeds])) for k in keys},
            'sd': {k: float(np.std([ss[str(s)][k] for s in seeds], ddof=1)) for k in keys},
            'ensemble': ens,
        }
    (out_dir / 'data1_ef_uncertainty.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
    print('[data1 EF] Saved data1_ef_uncertainty.json', flush=True)
    if (out_dir / 'data1_roadbev_uncertainty.json').exists():
        from protrav_ros.eval_data1_stereo import merge_data1_summaries
        merge_data1_summaries(out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=['rsrd', 'data1_ef', 'all'], required=True)
    ap.add_argument('--out-dir', type=Path, default=Path('/data/lixl/protrav_project/results/zero_retrain'))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0')
    t0 = time.time()
    if args.task in ('rsrd', 'all'):
        run_rsrd(args.out_dir, device)
    if args.task in ('data1_ef', 'all'):
        run_data1_ef(args.out_dir, device)
    print(f'Done in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
