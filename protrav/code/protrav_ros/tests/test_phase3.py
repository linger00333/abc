"""Phase 3 unit tests for PIT spatial correlation, Gaussian Copula, and footprint traversability."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT.parent))

from protrav_ros.array_utils import to_numpy, to_torch  # noqa: E402
from protrav_ros.traversability import (  # noqa: E402
    TraversabilityConfig,
    compute_cost_from_geometry,
    compute_geometry_batch,
    compute_gt_traversability,
    propagate_traversability,
)
from protrav_ros.uncertainty import (  # noqa: E402
    GaussianCopulaSampler,
    SpatialCorrelationAccumulator,
    compute_pit_grid,
    inverse_cdf_elevation,
    make_bin_centers,
)


class TestPhase3Propagation(unittest.TestCase):
    def test_01_pit_and_spatial_correlation_recovery(self):
        torch.manual_seed(42)
        h, w = 96, 60
        ell_true = 3.5
        sampler = GaussianCopulaSampler(h, w, ell_true, ell_true, device=torch.device('cpu'))
        centers = to_torch(make_bin_centers(80, 20.0, 0.5), dtype=torch.float32)

        # Synthetic calibrated Gaussian predictive marginals N(mu_true, sigma_pred^2)
        sigma_pred = 2.0
        probs = torch.exp(-0.5 * ((centers.view(1, 80, 1, 1) - 0.0) / sigma_pred) ** 2)
        probs = (probs / probs.sum(dim=1, keepdim=True)).expand(1, 80, h, w)

        # Draw 40 correlated GT frames from the exact same marginal + copula
        u_gt = sampler.sample_uniform(40, antithetic=False)
        gt_frames = inverse_cdf_elevation(probs[0], u_gt, elev_min_cm=-20.0, cla_res_cm=0.5)
        valid = torch.ones((40, h, w), dtype=torch.bool)

        acc = SpatialCorrelationAccumulator(max_lag_cells=10, res_m=0.03)
        probs_b = probs.expand(40, -1, -1, -1)
        _, z_score = compute_pit_grid(probs_b, gt_frames, elev_min_cm=-20.0, cla_res_cm=0.5)
        acc.update(z_score, valid)
        fit = acc.fit()

        self.assertGreater(fit['r2'], 0.90)
        self.assertLess(abs(fit['ell_cells'] - ell_true), 0.5)
        self.assertLess(abs(fit['ell_z_cells'] - ell_true), 0.6)
        self.assertLess(abs(fit['ell_x_cells'] - ell_true), 0.6)

    def test_02_copula_sampler_marginals_and_correlation(self):
        torch.manual_seed(123)
        h, w = 48, 40
        ell_z, ell_x = 3.0, 2.5
        sampler = GaussianCopulaSampler(h, w, ell_z, ell_x, device=torch.device('cpu'))
        u = sampler.sample_uniform(128, antithetic=True)
        # Check marginal uniformity & lag-1 correlation along Z and X
        self.assertAlmostEqual(float(u.mean()), 0.5, delta=0.02)
        z_norm = math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)
        emp_rho_z1 = float((z_norm[:, 1:, :] * z_norm[:, :-1, :]).mean())
        emp_rho_x1 = float((z_norm[:, :, 1:] * z_norm[:, :, :-1]).mean())
        self.assertAlmostEqual(emp_rho_z1, math.exp(-0.5 / (ell_z ** 2)), delta=0.05)
        self.assertAlmostEqual(emp_rho_x1, math.exp(-0.5 / (ell_x ** 2)), delta=0.05)

        # Check inverse CDF preserves marginal mean & std
        centers = to_torch(make_bin_centers(80, 20.0, 0.5), dtype=torch.float32)
        logits = -0.5 * ((centers.view(80, 1, 1) - 1.25) / 1.8) ** 2
        probs = torch.softmax(logits.expand(80, h, w), dim=0)
        y_samp = sampler.sample_elevations(probs, num_samples=256, antithetic=True)
        mu_ref = float((probs * centers.view(80, 1, 1)).sum(dim=0).mean())
        var_ref = float((probs * (centers.view(80, 1, 1) - 1.25) ** 2).sum(dim=0).mean())
        self.assertAlmostEqual(float(y_samp.mean()), mu_ref, delta=0.15)
        self.assertAlmostEqual(float(y_samp.std()), math.sqrt(var_ref), delta=0.20)

    def test_03_traversability_geometry_exactness_and_gt_mask(self):
        cfg = TraversabilityConfig()
        h, w = 40, 40
        res_cm = cfg.res_m * 100.0
        slope_target_deg = 10.0
        dz = torch.arange(h, dtype=torch.float32)[:, None] * res_cm
        plane = -math.tan(math.radians(slope_target_deg)) * dz.expand(h, w) + 5.0

        step, slope, rough = compute_geometry_batch(plane, cfg.res_m, cfg.footprint_hw)
        # Interior away from replicate boundary
        self.assertAlmostEqual(float(slope[6:-6, 6:-6].mean()), slope_target_deg, delta=0.05)
        self.assertLess(float(rough[6:-6, 6:-6].max()), 0.02)

        # Isolated 4.0 cm step in center -> lethal
        step_field = torch.zeros((h, w), dtype=torch.float32)
        step_field[20, 20] = 4.0
        s2, sl2, r2 = compute_geometry_batch(step_field, cfg.res_m, cfg.footprint_hw)
        cost2, leth2 = compute_cost_from_geometry(s2, sl2, r2, cfg)
        self.assertAlmostEqual(float(s2[20, 20]), 4.0, delta=1e-4)
        self.assertTrue(bool(leth2[20, 20]))
        self.assertEqual(float(cost2[20, 20]), 1.0)

        # Masked GT plane with random zero-filled invalid holes must remain unaffected
        in_m = torch.ones((h, w), dtype=torch.bool)
        in_m[12:15, 12:15] = False  # 9 cells missing inside/near neighborhood
        ovf_m = torch.zeros((h, w), dtype=torch.bool)
        ovf_m[30, 30] = True
        gt_corrupted = plane.clone()
        gt_corrupted[~in_m] = 0.0  # typical zero-filled hole!
        gt_corrupted[ovf_m] = 25.0

        gt_res = compute_gt_traversability(gt_corrupted, in_m, ovf_m, cfg)
        # Near the hole, masked OLS still recovers exact 10 deg slope and ~0 roughness
        self.assertAlmostEqual(float(gt_res['slope_deg'][16, 16]), slope_target_deg, delta=0.1)
        self.assertLess(float(gt_res['rough_cm'][16, 16]), 0.03)
        self.assertTrue(bool(gt_res['lethal'][30, 30]))
        self.assertEqual(float(gt_res['cost'][30, 30]), 1.0)

    def test_04_propagation_ordering_and_copula_vs_indep(self):
        cfg = TraversabilityConfig()
        h, w = 48, 32
        centers = to_torch(make_bin_centers(80, 20.0, 0.5), dtype=torch.float32)
        # Smooth uncertain terrain (mu = 0, sigma = 2.0 cm)
        logits = -0.5 * (centers.view(80, 1, 1) / 2.0) ** 2
        probs = torch.softmax(logits.expand(80, h, w), dim=0)
        sampler = GaussianCopulaSampler(h, w, 3.0, 3.0, device=torch.device('cpu'))

        g1 = torch.Generator().manual_seed(7)
        cvar_125 = propagate_traversability(probs, centers, cfg, 'copula', 'cvar', 32, sampler, 3.0, 3.0, alpha=0.125, generator=g1)
        g2 = torch.Generator().manual_seed(7)
        cvar_25 = propagate_traversability(probs, centers, cfg, 'copula', 'cvar', 32, sampler, 3.0, 3.0, alpha=0.25, generator=g2)
        g3 = torch.Generator().manual_seed(7)
        mean_c = propagate_traversability(probs, centers, cfg, 'copula', 'mean', 32, sampler, 3.0, 3.0, generator=g3)
        g4 = torch.Generator().manual_seed(7)
        ucb_1 = propagate_traversability(probs, centers, cfg, 'copula', 'ucb', 32, sampler, 3.0, 3.0, beta=1.0, generator=g4)
        g5 = torch.Generator().manual_seed(7)
        ucb_2 = propagate_traversability(probs, centers, cfg, 'copula', 'ucb', 32, sampler, 3.0, 3.0, beta=2.0, generator=g5)

        self.assertTrue(bool((cvar_125['cost'] >= cvar_25['cost'] - 1e-5).all()))
        self.assertTrue(bool((cvar_25['cost'] >= mean_c['cost'] - 1e-5).all()))
        self.assertTrue(bool((ucb_2['cost'] >= ucb_1['cost'] - 1e-5).all()))
        self.assertTrue(bool((ucb_1['cost'] >= mean_c['cost'] - 1e-5).all()))

        # Independent sampling destroys spatial smoothness and blows up roughness & cost
        g6 = torch.Generator().manual_seed(7)
        indep = propagate_traversability(probs, centers, cfg, 'independent', 'cvar', 32, None, 0.0, 0.0, alpha=0.125, generator=g6)
        analytic = propagate_traversability(probs, centers, cfg, 'analytic_corr', 'cvar', 32, None, 3.0, 3.0, alpha=0.125)
        self.assertGreater(float(indep['rough_mean'].mean()), 1.5 * float(cvar_125['rough_mean'].mean()))
        self.assertGreater(float(indep['step_mean'].mean()), 1.5 * float(cvar_125['step_mean'].mean()))
        self.assertLess(abs(float(analytic['rough_mean'].mean()) - float(cvar_125['rough_mean'].mean())), 0.35)

    def test_05_numpy_traversability_parity_with_pytorch(self):
        from protrav_ros.ros1_deploy.numpy_traversability import (
            GaussianCopulaNumpy,
            aggregate_cost_numpy,
            compute_cost_numpy,
            compute_geometry_numpy,
            inverse_cdf_numpy,
        )
        from protrav_ros.traversability import aggregate_cost_samples

        np.random.seed(11)
        y_np = np.random.randn(8, 36, 28).astype(np.float32) * 1.5
        y_t = to_torch(y_np, dtype=torch.float32)

        s_np, sl_np, r_np = compute_geometry_numpy(y_np, 0.03, (9, 7))
        s_t, sl_t, r_t = compute_geometry_batch(y_t, 0.03, (9, 7))
        self.assertLess(float(np.max(np.abs(s_np - to_numpy(s_t)))), 1e-4)
        self.assertLess(float(np.max(np.abs(sl_np - to_numpy(sl_t)))), 5e-4)
        self.assertLess(float(np.max(np.abs(r_np - to_numpy(r_t)))), 5e-4)

        cfg = TraversabilityConfig()
        j_np, _ = compute_cost_numpy(s_np, sl_np, r_np)
        j_t, _ = compute_cost_from_geometry(s_t, sl_t, r_t, cfg)
        self.assertLess(float(np.max(np.abs(j_np - to_numpy(j_t)))), 1e-4)

        ag_np = aggregate_cost_numpy(j_np, mode='cvar', alpha=0.125)
        ag_t = aggregate_cost_samples(j_t, mode='cvar', alpha=0.125)
        self.assertLess(float(np.max(np.abs(ag_np['cost'] - to_numpy(ag_t['cost'])))), 1e-4)

        # Inverse CDF & Cholesky factor parity
        centers = make_bin_centers(80, 20.0, 0.5)
        logits = -0.5 * ((centers[:, None, None] - 0.5) / 2.0) ** 2
        probs_np = np.exp(logits) / np.sum(np.exp(logits), axis=0, keepdims=True)
        probs_np = np.broadcast_to(probs_np, (80, 24, 20)).copy()
        u_np = np.random.uniform(0.01, 0.99, size=(8, 24, 20)).astype(np.float32)
        ic_np = inverse_cdf_numpy(probs_np, u_np)
        ic_t = inverse_cdf_elevation(to_torch(probs_np), to_torch(u_np))
        self.assertLess(float(np.max(np.abs(ic_np - to_numpy(ic_t)))), 1e-3)

        cop_np = GaussianCopulaNumpy(24, 20, 3.0, 5.0)
        cop_t = GaussianCopulaSampler(24, 20, 3.0, 5.0)
        self.assertLess(float(np.max(np.abs(cop_np.lz - to_numpy(cop_t.lz)))), 1e-5)
        self.assertLess(float(np.max(np.abs(cop_np.lx - to_numpy(cop_t.lx)))), 1e-5)

    def test_06_rolling_map_fusion_and_ros_messages(self):
        from protrav_ros.ros1_deploy.rolling_map import RollingElevationMap, to_grid_map_array, to_occupancy_grid_array

        rmap = RollingElevationMap(size_m=5.01, res_m=0.03)
        mu1 = np.full((96, 60), 2.0, dtype=np.float32)
        sig1 = np.full((96, 60), 1.0, dtype=np.float32)
        rmap.update(0.0, 0.0, 0.0, mu1, sig1, stamp_s=0.0)

        # Move forward 1.2 m so [0.20, 1.47)m blind zone now overlaps previous [1.40, 2.67)m observation
        mu2 = np.full((96, 60), 4.0, dtype=np.float32)
        sig2 = np.full((96, 60), 1.0, dtype=np.float32)
        rmap.update(1.2, 0.0, 0.0, mu2, sig2, stamp_s=2.0)

        bz = rmap.extract_egocentric(1.2, 0.0, 0.0, roi_x=(-0.90, 0.90), roi_z=(0.20, 1.47), res_m=0.03)
        # Cells in [0.20, 1.20)m come strictly from step 1 (mu=2.0); [1.20, 1.47)m fused between 2.0 and 4.0
        self.assertGreater(float(np.mean(bz['valid'])), 0.85)
        self.assertAlmostEqual(float(np.mean(bz['mu'][-10:, :])), 2.0, delta=0.1)

        # Verify §3.6 OccupancyGrid & GridMap conventions
        c = np.zeros((96, 60), dtype=np.float32)
        c[0, 0] = 1.0     # far-left: X=4.065 (ix=95), Y=+0.885 (iy=59)
        c[95, 59] = 0.5   # near-right: X=1.215 (ix=0), Y=-0.885 (iy=0)
        occ = to_occupancy_grid_array(c)
        self.assertEqual(occ.shape, (60, 96))
        self.assertEqual(int(occ[59, 95]), 100)
        self.assertEqual(int(occ[0, 0]), 50)
        gm = to_grid_map_array(c)
        self.assertAlmostEqual(float(gm[0]), 1.0, places=5)
        self.assertAlmostEqual(float(gm[-1]), 0.5, places=5)

    def test_07_mppi_synthetic_obstacle_avoidance(self):
        from protrav_ros.replay_planner import mppi_plan_and_score

        cfg = TraversabilityConfig()
        h, w = 96, 60
        c_map = torch.zeros((h, w), dtype=torch.float32)
        # Place central lethal block at z in [2.3, 2.7]m, x in [-0.25, 0.25]m
        # row = floor((4.08 - z)/0.03), col = floor((x + 0.90)/0.03)
        c_map[46:60, 22:38] = 1.0
        gt_trav = {
            'cost': c_map.clone(),
            'lethal': c_map > 0.5,
            'eval_valid_mask': torch.ones((h, w), dtype=torch.bool),
        }
        p_map = (c_map > 0.5).float()
        gen = torch.Generator().manual_seed(123)
        rec = mppi_plan_and_score(
            c_map, p_map, gt_trav, (-0.90, 0.90), (1.20, 4.08), 0.03,
            (0.0, 1.28), 3.75, (0.35, 0.60), 65, (0.10, 0.13), gen
        )
        self.assertEqual(rec['lethal_hit'], 0.0)
        self.assertEqual(rec['safe_success'], 1.0)
        self.assertGreater(rec['detour_ratio'], 1.01)


if __name__ == '__main__':
    unittest.main()
