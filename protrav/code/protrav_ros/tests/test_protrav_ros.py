"""Unit tests for protrav_ros package (runs inside sandbox without external datasets)."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
import yaml

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT.parent))

from protrav_ros.array_utils import to_numpy, to_torch  # noqa: E402
from protrav_ros.export_onnx_trt import ExportableProTravEFElev  # noqa: E402
from protrav_ros.losses import build_design_grid, ef_elev_overflow_loss, roadbev_overflow_ce_loss  # noqa: E402
from protrav_ros.model_factory import ProTravEFElev, RoadBEVRawLogitsWrapper, load_data1_transfer_weights  # noqa: E402
from protrav_ros.roscar_dataset import build_roscar_proj_index  # noqa: E402
from protrav_ros.uncertainty import (  # noqa: E402
    UncertaintyAccumulator,
    encode_gt_bins,
    fit_scalar_temperature,
    logits_to_moments,
    make_bin_centers,
)


def load_cfg():
    cfg_path = PKG_ROOT / 'configs/roscar_ef_elev.yaml'
    return yaml.safe_load(cfg_path.read_text(encoding='utf-8'))


class TestProTravROS(unittest.TestCase):
    def test_01_overflow_loss_inclusion_exclusion(self):
        cfg = load_cfg()
        design = build_design_grid()
        b, k, h, w = 2, 80, 96, 60
        logits = torch.randn(b, k, h, w, requires_grad=True)
        bin_centers = to_torch(make_bin_centers(k, 20.0, 0.5), dtype=torch.float32).view(1, k, 1, 1)
        pred_cm = (logits.softmax(1) * bin_centers).sum(1)

        gt_cm = torch.zeros(b, h, w)
        gt_cm[:, 10:20, 10:20] = 25.0  # overflow high -> bin 0
        gt_cm[:, 30:35, 10:20] = -25.0  # overflow low -> bin 79
        bin_idx = to_torch(encode_gt_bins(to_numpy(gt_cm), 80, 20.0, 0.5), dtype=torch.long)

        sup_mask = torch.ones(b, h, w, dtype=torch.bool)
        overflow_mask = torch.zeros(b, h, w, dtype=torch.bool)
        overflow_mask[:, 10:20, 10:20] = True
        overflow_mask[:, 30:35, 10:20] = True
        inrange_mask = sup_mask & (~overflow_mask)

        # Verify overflow cells contribute to CE gradient
        loss, stats = ef_elev_overflow_loss(
            logits, pred_cm, gt_cm, bin_idx, sup_mask, inrange_mask, overflow_mask, design, cfg['train_ef']['hf_loss']
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(logits.grad[:, 0, 15, 15].abs().sum().item(), 0.0)
        self.assertIn('ce_relief', stats)

        # Verify overflow gt_cm perturbations do NOT affect grad/deplane when excluded from inrange_mask
        gt_cm_pert = gt_cm.clone()
        gt_cm_pert[overflow_mask] = 999.0
        logits2 = logits.detach().clone().requires_grad_(True)
        pred_cm2 = (logits2.softmax(1) * bin_centers).sum(1)
        loss2, stats2 = ef_elev_overflow_loss(
            logits2, pred_cm2, gt_cm_pert, bin_idx, sup_mask, inrange_mask, overflow_mask, design, cfg['train_ef']['hf_loss']
        )
        self.assertAlmostEqual(float(loss.detach()), float(loss2.detach()), places=5)
        self.assertAlmostEqual(stats['grad'], stats2['grad'], places=5)
        self.assertAlmostEqual(stats['deplane'], stats2['deplane'], places=5)

        ce_rb, _ = roadbev_overflow_ce_loss(logits2, bin_idx, sup_mask)
        self.assertTrue(torch.isfinite(ce_rb))

    def test_02_ef_elev_forward_backward_and_chunk_parity(self):
        cfg = load_cfg()
        torch.manual_seed(0)
        model = ProTravEFElev(cfg, initialize=False).eval()
        x = torch.randn(2, 3, 256, 640)
        out = model.components(x)
        logits = out['logits']
        pred = out['prediction']
        self.assertEqual(tuple(logits.shape), (2, 80, 96, 60))
        self.assertEqual(tuple(pred.shape), (2, 96, 60))

        # Verify explicit 2-slice chunk unrolling [0:720] and [720:1440] vs chunk=1440 (self-attn is chunk-local!)
        # Wait: changing query_chunk changes self-attention scope; verify two runs with query_chunk=720 match exactly
        # AND manually run explicit [0:720] / [720:1440] slices to assert identical output.
        with torch.no_grad():
            H = model.height
            feat = model.backbone(x)
            tokens, _ = model._encode_tokens(feat)
            nz, nx = H.attn_grid
            from reo_core import nerf_positional_encoding
            coords = H.build_query_grid(2, x.device, x.dtype, (nz, nx))
            q = H.query_norm(H.query_embed(nerf_positional_encoding(coords, H.image_encoder.num_freqs, bounds=H.coord_bounds)))
            q = q + H.query_pos_embed[:, : q.shape[1]]
            p0, p1 = q[:, :720], q[:, 720:1440]
            for blk in H.blocks:
                p0, _ = blk(p0, tokens)
                p1, _ = blk(p1, tokens)
            q_manual = torch.cat([p0, p1], dim=1)
            bev = torch.nn.functional.interpolate(
                q_manual.transpose(1, 2).reshape(2, -1, nz, nx), size=(96, 60), mode='bilinear', align_corners=False
            )
            add, _ = model.sampler(bev.flatten(2).transpose(1, 2), tokens, model.sampler.fine_proj(feat))
            logits_manual = H.bev_head(H.bev_refine(bev + add.transpose(1, 2).reshape_as(bev)))
            max_diff = float((logits - logits_manual).abs().max())
            self.assertLess(max_diff, 1e-6)

        # Train backward check
        model.train()
        out_tr = model.components(x)
        loss = out_tr['logits'].square().mean()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(len(grads) > 0 and all(torch.isfinite(g).all() for g in grads))

    def test_03_roadbev_raw_logits_wrapper(self):
        cfg = load_cfg()
        model = RoadBEVRawLogitsWrapper(cfg, initialize=False)
        k_crop = np.array(cfg['camera']['K_crop'], dtype=np.float64)
        t_opt_base = np.eye(4, dtype=np.float64)
        t_opt_base[:3, :3] = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=np.float64)
        p_idx, p_val = build_roscar_proj_index(k_crop, t_opt_base, feat_hw=(64, 160))
        self.assertEqual(tuple(p_idx.shape), (2, 96 * 60 * 40))
        self.assertTrue(p_val.any())

        x = torch.randn(2, 3, 256, 640)
        idx_b = p_idx.unsqueeze(0).expand(2, -1, -1)
        val_b = p_val.unsqueeze(0).expand(2, -1)

        model.eval()
        out_eval = model.components(x, idx_b, val_b)
        self.assertEqual(tuple(out_eval['logits'].shape), (2, 80, 96, 60))
        self.assertEqual(tuple(out_eval['prediction'].shape), (2, 96, 60))

        model.train()
        out_tr = model.components(x, idx_b, val_b)
        self.assertEqual(tuple(out_tr['logits'].shape), (2, 80, 96, 60))
        loss = out_tr['logits'].square().mean()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(len(grads) > 0 and all(torch.isfinite(g).all() for g in grads))

    def test_04_uncertainty_temperature_recovery_and_metrics(self):
        rng = np.random.default_rng(42)
        n, k = 4000, 80
        centers = make_bin_centers(k, 20.0, 0.5)
        y_true = rng.uniform(-10.0, 10.0, size=n).astype(np.float32)
        sigma_true = 1.5
        # True Gaussian probabilities over bins
        log_p_true = -0.5 * ((centers[None, :] - y_true[:, None]) / sigma_true) ** 2
        log_p_true -= np.logaddexp.reduce(log_p_true, axis=1, keepdims=True)
        # Sample discrete y from true probs to test temperature calibration recovery
        p_true = np.exp(log_p_true)
        u = rng.random(n)
        cdf = np.cumsum(p_true, axis=1)
        y_bin = np.array([int(np.searchsorted(cdf[i], u[i])) for i in range(n)], dtype=np.int64)
        y_bin = np.clip(y_bin, 0, k - 1)
        y_sample = centers[y_bin]

        # Make logits overconfident by factor T_true = 2.5 (so z = 2.5 * log_p_true)
        t_true = 2.5
        logits = to_torch(t_true * log_p_true, dtype=torch.float32)
        t_fit = fit_scalar_temperature(logits, to_torch(y_bin, dtype=torch.long))
        self.assertAlmostEqual(t_fit, t_true, delta=0.15)

        # Accumulate before vs after calibration
        logits_4d = logits.view(4, 25, 40, k).permute(0, 3, 1, 2)
        gt_3d = to_torch(y_sample, dtype=torch.float32).view(4, 25, 40)
        bidx_3d = to_torch(y_bin, dtype=torch.long).view(4, 25, 40)
        mask_3d = torch.ones(4, 25, 40, dtype=torch.bool)

        acc1 = UncertaintyAccumulator(centers, 0.5)
        m1 = logits_to_moments(logits_4d, to_torch(centers, dtype=torch.float32), temperature=1.0)
        acc1.update_batch(m1['probs'], m1['mu'], m1['sigma'], m1['p_ovf'], gt_3d, bidx_3d, mask_3d)
        r1 = acc1.summarize()

        acc2 = UncertaintyAccumulator(centers, 0.5)
        m2 = logits_to_moments(logits_4d, to_torch(centers, dtype=torch.float32), temperature=t_fit)
        acc2.update_batch(m2['probs'], m2['mu'], m2['sigma'], m2['p_ovf'], gt_3d, bidx_3d, mask_3d)
        r2 = acc2.summarize()

        self.assertLess(r2['NLL'], r1['NLL'])
        self.assertLess(r2['ECE_cdf'], r1['ECE_cdf'])
        self.assertLess(r2['ECE_cdf'], 0.03)
        self.assertTrue(np.isfinite(r2['CRPS_cm']) and np.isfinite(r2['AUSE_MAE']))

    def test_05_ros1_occupancy_and_gridmap_mapping(self):
        # Verify PROJECT_RULES.md §7 ROS1 axis & OccupancyGrid / GridMap conventions
        h_bev, w_bev = 96, 60
        c = np.zeros((h_bev, w_bev), dtype=np.float32)
        # Mark row 0 (farthest z=4.065m), col 0 (leftmost x=-0.885m -> REP-103 Y=+0.885m)
        c[0, 0] = 100.0
        # Mark row 95 (nearest z=1.215m), col 59 (rightmost x=+0.885m -> REP-103 Y=-0.885m)
        c[95, 59] = 50.0

        occ = np.flip(c, (0, 1)).T  # shape (W_bev=60, H_bev=96) -> [iy_rep103, ix_rep103]
        self.assertEqual(occ.shape, (w_bev, h_bev))
        # In OccupancyGrid (origin (1.20, -0.90, 0)):
        # (z=4.065, x=-0.885) -> X=4.065 (ix=95), Y=+0.885 (iy=59)
        self.assertEqual(occ[59, 95], 100.0)
        # (z=1.215, x=+0.885) -> X=1.215 (ix=0), Y=-0.885 (iy=0)
        self.assertEqual(occ[0, 0], 50.0)

        # GridMap: column-major C.flatten(order='F'), dim[0]=60, dim[1]=96
        gm = c.flatten(order='F')
        self.assertEqual(gm[0], 100.0)  # row 0, col 0
        self.assertEqual(gm[-1], 50.0)  # row 95, col 59

    def test_06_stageB_transfer_strict_and_export(self):
        cfg = load_cfg()
        # 1. data1 transfer init adaptation check
        data1_ckpt = Path('/home/lixl/Project/roadbev_5mix/reo/experiments/data1_ef_half_bump_20261025/runs/EF_s307/checkpoints/best.ckpt')
        self.assertTrue(data1_ckpt.exists())
        m = ProTravEFElev(cfg, initialize=False).eval()
        info = load_data1_transfer_weights(m, str(data1_ckpt))
        self.assertEqual(info['loaded_tensors'], 585)
        self.assertEqual(tuple(m.height.bev_head[3].weight.shape), (80, 128, 1, 1))
        self.assertEqual(tuple(m.height.query_pos_embed.shape), (1, 1440, 128))
        self.assertEqual(tuple(m.height.image_encoder.token_pos_embed.shape), (1, 2560, 128))
        self.assertAlmostEqual(float(m.bin_centers[0]), 19.75, places=4)
        self.assertAlmostEqual(float(m.bin_centers[-1]), -19.75, places=4)

        # 2. strict_mask_only loss exclusion check (zero grad on overflow cells when sup_m=in_m)
        design = build_design_grid()
        logits = torch.randn(1, 80, 96, 60, requires_grad=True)
        bin_centers = to_torch(make_bin_centers(80, 20.0, 0.5), dtype=torch.float32).view(1, 80, 1, 1)
        pred_cm = (logits.softmax(1) * bin_centers).sum(1)
        gt_cm = torch.zeros(1, 96, 60)
        gt_cm[:, 10:15, 10:15] = 25.0
        bidx = to_torch(encode_gt_bins(to_numpy(gt_cm), 80, 20.0, 0.5), dtype=torch.long)
        inrange_m = torch.ones(1, 96, 60, dtype=torch.bool)
        inrange_m[:, 10:15, 10:15] = False
        ovf_zero = torch.zeros(1, 96, 60, dtype=torch.bool)
        loss_strict, _ = ef_elev_overflow_loss(
            logits, pred_cm, gt_cm, bidx, inrange_m, inrange_m, ovf_zero, design, cfg['train_ef']['hf_loss']
        )
        loss_strict.backward()
        self.assertEqual(float(logits.grad[:, :, 12, 12].abs().sum().item()), 0.0)

        # 3. ExportableProTravEFElev eager & TorchScript trace parity
        exp_m = ExportableProTravEFElev(m, temperature=1.05, fp16_body=False).eval()
        x = torch.randn(1, 3, 256, 640)
        with torch.inference_mode():
            ref = m.components(x)
            lg, mu, sig, povf, pt15 = exp_m(x)
            self.assertLess(float((ref['logits'] - lg).abs().max()), 1e-5)
            ref_p = torch.softmax(ref['logits'] / 1.05, dim=1)
            ref_mu = (ref_p * exp_m.bin_centers).sum(dim=1)
            self.assertLess(float((ref_mu - mu).abs().max()), 1e-5)
            self.assertTrue(torch.isfinite(sig).all() and torch.isfinite(povf).all() and torch.isfinite(pt15).all())
            traced = torch.jit.trace(exp_m, (x,))
            t_lg, t_mu, _, _, _ = traced(x)
            self.assertLess(float((lg - t_lg).abs().max()), 1e-5)
            self.assertLess(float((mu - t_mu).abs().max()), 1e-5)


if __name__ == '__main__':
    unittest.main()
