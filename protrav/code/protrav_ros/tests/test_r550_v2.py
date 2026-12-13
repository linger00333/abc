"""Unit tests for R550 v2 supplementary experiments (T0 projection consistency & T6a traversability v2)."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
import yaml

CODE_ROOT = Path('/data/lixl/protrav_project/code')
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from protrav_ros.array_utils import to_numpy  # noqa: E402
from protrav_ros.roscar_dataset import (  # noqa: E402
    RosCarDataset,
    _project_roscar_voxels_float,
    axis_rotation,
    build_roscar_proj_index,
    load_v5_calibration,
)
from protrav_ros.traversability_v2 import (  # noqa: E402
    TraversabilityV2Config,
    compute_gt_traversability_v2,
    compute_pred_traversability_v2,
)


class TestR550V2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg_path = CODE_ROOT / 'protrav_ros/configs/roscar_ef_elev.yaml'
        cls.cfg = yaml.safe_load(cls.cfg_path.read_text(encoding='utf-8'))
        cls.split_test = '/data/lixl/protrav_project/splits/block60_test.csv'
        cls.k_raw, cls.t_opt_base = load_v5_calibration(cls.cfg['paths']['calib_path'])
        cls.crop_v_min = int(cls.cfg['camera']['crop_v_min'])
        k_img = cls.k_raw.copy()
        k_img[1, 2] -= float(cls.crop_v_min)
        cls.k_img = k_img

    def test_proj_consistency(self):
        bev = self.cfg['bev']
        head = self.cfg['elevation_head']
        common = dict(
            t_opt_base=self.t_opt_base,
            roi_x=tuple(float(v) for v in bev['roi_x']),
            roi_z=tuple(float(v) for v in bev['roi_z']),
            res=float(bev['res']),
            h_bev=int(bev['H_bev']),
            w_bev=int(bev['W_bev']),
            num_y=int(bev['num_y']),
            y_range_m=float(head['elev_max_cm']) / 100.0,
            base_c_m=float(bev['base_c_m']),
        )

        # (a) delta_cam = I equals static proj_index and proj_valid element-wise
        idx_s, val_s = build_roscar_proj_index(k_img=self.k_img, downscale=4, feat_hw=(64, 160), delta_cam=None, **common)
        idx_i, val_i = build_roscar_proj_index(k_img=self.k_img, downscale=4, feat_hw=(64, 160), delta_cam=np.eye(3), **common)
        self.assertTrue(torch.equal(idx_s, idx_i))
        self.assertTrue(torch.equal(val_s, val_i))

        # (b) Float coordinate equivalence <= 1e-6 px across pitch +1 deg and roll -1 deg
        uv_raw_static, zc_static = _project_roscar_voxels_float(k_img=self.k_raw, downscale=1, delta_cam=None, **common)
        k_raw_inv = np.linalg.inv(self.k_raw)
        for delta_cam in (axis_rotation('pitch', +1.0), axis_rotation('roll', -1.0)):
            uv_path1, zc_rot = _project_roscar_voxels_float(k_img=self.k_img, downscale=4, delta_cam=delta_cam, **common)
            h_mat = self.k_raw @ delta_cam @ k_raw_inv
            pts_hom = np.vstack([uv_raw_static, np.ones((1, uv_raw_static.shape[1]), dtype=np.float64)])
            warped_hom = h_mat @ pts_hom
            uv_raw_path2 = warped_hom[:2] / warped_hom[2:3]
            u_path2 = uv_raw_path2[0] / 4.0
            v_path2 = (uv_raw_path2[1] - float(self.crop_v_min)) / 4.0
            uv_path2 = np.vstack([u_path2, v_path2])

            mask = (zc_static > 0.05) & (zc_rot > 0.05)
            self.assertGreater(int(mask.sum()), 10000)
            max_diff = float(np.max(np.abs(uv_path1[:, mask] - uv_path2[:, mask])))
            self.assertLessEqual(max_diff, 1e-6, f'Float projection mismatch {max_diff} px > 1e-6 px')

        # (c) When perturb is not None, dataset returns static proj_index and proj_valid
        for pert in (('pitch', 3.0), ('joint', 3.0, -3.0)):
            ds_pert = RosCarDataset(self.split_test, self.cfg, augment=False, perturb=pert)
            item = ds_pert[0]
            self.assertTrue(torch.equal(item['proj_index'], ds_pert.proj_index))
            self.assertTrue(torch.equal(item['proj_valid'], ds_pert.proj_valid))

        # (d) Joint perturbation ('joint', 0, 0) equals clean image
        ds_clean = RosCarDataset(self.split_test, self.cfg, augment=False, perturb=None)
        ds_zero = RosCarDataset(self.split_test, self.cfg, augment=False, perturb=('joint', 0.0, 0.0))
        self.assertTrue(torch.equal(ds_clean[0]['image'], ds_zero[0]['image']))
        self.assertTrue(torch.equal(ds_clean[0]['sup_mask'], ds_zero[0]['sup_mask']))

    def _run_t6a_four_checks(self, is_gt: bool, drop_frac: float = 0.0):
        cfg_v2 = TraversabilityV2Config()
        h, w = 96, 60
        res_cm = cfg_v2.res_m * 100.0
        rng = np.random.default_rng(12345)
        zeros_p = torch.zeros((h, w), dtype=torch.float32)
        zeros_m = torch.zeros((h, w), dtype=torch.bool)

        def _eval(elev_np: np.ndarray, tag: str):
            elev_t = torch.tensor(elev_np.astype(np.float32).tolist(), dtype=torch.float32)
            if is_gt:
                in_np = rng.random((h, w)) >= drop_frac
                in_t = torch.tensor(in_np.tolist(), dtype=torch.bool)
                out = compute_gt_traversability_v2(elev_t, in_t, zeros_m, cfg_v2)
                valid_int = out['eval_valid_mask'][5:-5, 5:-5]
                leth_int = out['lethal'][5:-5, 5:-5]
                return leth_int, valid_int, out['lethal'], out['eval_valid_mask']
            else:
                out = compute_pred_traversability_v2(elev_t, zeros_p, cfg_v2)
                valid_int = torch.ones((h - 10, w - 10), dtype=torch.bool)
                leth_int = out['lethal'][5:-5, 5:-5]
                return leth_int, valid_int, out['lethal'], torch.ones((h, w), dtype=torch.bool)

        # 1. Flat plane + sigma=0.5 cm noise -> lethal < 0.5%
        flat_noise = rng.normal(0.0, 0.5, size=(h, w))
        leth_int, valid_int, _, _ = _eval(flat_noise, 'noise')
        frac_noise = float(leth_int[valid_int].float().mean().item())
        self.assertLess(frac_noise, 0.005, f'Flat sigma=0.5cm lethal={frac_noise:.4f} >= 0.5%')

        # 2a. 4 cm X-step at col 29|30
        step_x = np.zeros((h, w), dtype=np.float32)
        step_x[:, 30:] = 4.0
        _, _, leth_full, val_full = _eval(step_x, 'step_x')
        for ec in (29, 30):
            m_edge = val_full[5:-5, ec]
            self.assertTrue(bool(m_edge.any()))
            self.assertTrue(bool(leth_full[5:-5, ec][m_edge].all()), f'X-step edge col {ec} missed lethal')
        far_x = leth_full[5:-5, 5:26][val_full[5:-5, 5:26]]
        self.assertEqual(int(far_x.sum().item()), 0, 'X-step leaked beyond half-width left')
        far_x_r = leth_full[5:-5, 34:-5][val_full[5:-5, 34:-5]]
        self.assertEqual(int(far_x_r.sum().item()), 0, 'X-step leaked beyond half-width right')

        # 2b. 4 cm Z-step at row 47|48
        step_z = np.zeros((h, w), dtype=np.float32)
        step_z[48:, :] = 4.0
        _, _, leth_full_z, val_full_z = _eval(step_z, 'step_z')
        for er in (47, 48):
            m_edge = val_full_z[er, 5:-5]
            self.assertTrue(bool(m_edge.any()))
            self.assertTrue(bool(leth_full_z[er, 5:-5][m_edge].all()), f'Z-step edge row {er} missed lethal')
        far_z_u = leth_full_z[5:43, 5:-5][val_full_z[5:43, 5:-5]]
        self.assertEqual(int(far_z_u.sum().item()), 0, 'Z-step leaked beyond half-width up')
        far_z_d = leth_full_z[53:-5, 5:-5][val_full_z[53:-5, 5:-5]]
        self.assertEqual(int(far_z_d.sum().item()), 0, 'Z-step leaked beyond half-width down')

        # 3. 20 deg inclined plane -> 100% lethal
        xs = np.arange(w, dtype=np.float32)[None, :] * res_cm
        plane20 = np.broadcast_to(np.tan(np.deg2rad(20.0)) * xs, (h, w))
        leth_20, valid_20, _, _ = _eval(plane20, 'slope20')
        self.assertTrue(bool(leth_20[valid_20].all()), '20 deg plane not 100% lethal')

        # 4. 10 deg inclined plane -> 0% lethal
        plane10 = np.broadcast_to(np.tan(np.deg2rad(10.0)) * xs, (h, w))
        leth_10, valid_10, _, _ = _eval(plane10, 'slope10')
        self.assertEqual(int(leth_10[valid_10].sum().item()), 0, '10 deg plane had lethal cells')

    def test_traversability_v2_pred_and_gt_masked(self):
        self._run_t6a_four_checks(is_gt=False, drop_frac=0.0)
        self._run_t6a_four_checks(is_gt=True, drop_frac=0.30)


if __name__ == '__main__':
    unittest.main()
