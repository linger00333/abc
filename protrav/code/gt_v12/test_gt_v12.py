"""Unit tests for V12.2 chassis-anchored road leveling, elevation core, and viewer curation."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

GT_V12_DIR = Path('/data/lixl/protrav_project/code/gt_v12')
if str(GT_V12_DIR) not in sys.path:
    sys.path.insert(0, str(GT_V12_DIR))

import gt_v12_core as v12  # noqa: E402
import serve_v12_viewer as viewer_srv  # noqa: E402


def _make_dense_plane_grid(a, b, c, extra_fn=None):
    """Build dense 3cm-grid points + multi-scan IDs covering Cand R1."""
    xs = np.linspace(-0.88, 0.88, 59)
    zs = np.linspace(1.22, 4.06, 95)
    gx, gz = np.meshgrid(xs, zs)
    rx = gx.ravel()
    rz = gz.ravel()
    ry = a * rx + b * rz + c
    if extra_fn is not None:
        ry = ry + extra_fn(rx, rz)
    # 2 scans per point
    pts = np.vstack([
        np.column_stack([rx, ry, rz]),
        np.column_stack([rx + 0.002, ry, rz + 0.002]),
    ])
    scans = np.concatenate([
        np.zeros(len(rx), dtype=np.int32),
        np.ones(len(rx), dtype=np.int32),
    ])
    return pts, scans


class TestGtV12Core(unittest.TestCase):
    def test_synthetic_pitched_rolled_flat_road(self):
        """2.0 deg pitch + -2.0 deg roll on flat road (c=0.195 m) -> recovered and leveled to 0.0 +- 0.1 cm."""
        a_true = float(np.tan(np.radians(-2.0)))
        b_true = float(np.tan(np.radians(2.0)))
        c_true = 0.195
        pts, scans = _make_dense_plane_grid(a_true, b_true, c_true)

        abc, diag = v12.fit_chassis_anchored_road_plane_v12(pts)
        self.assertAlmostEqual(float(abc[0]), a_true, delta=1e-3)
        self.assertAlmostEqual(float(abc[1]), b_true, delta=1e-3)
        self.assertAlmostEqual(float(abc[2]), c_true, delta=2e-3)
        self.assertLessEqual(diag['tilt_deg'], 4.5)

        res = v12.elevation_grid_v12(pts, scans, abc)
        vals = res['gt_cm'][res['valid_mask']]
        self.assertGreater(len(vals), 4000)
        self.assertLess(float(np.max(np.abs(vals))), 0.1)

    def test_hollow_and_bimodal_terrace_stay_anchored(self):
        """Deep grass hollow and bimodal terrace both keep c in [0.155, 0.205] and tilt <= 4.5 deg."""
        # Case A: deep hollow (like r01_000633)
        def hollow_fn(rx, rz):
            r2 = (rx / 0.50) ** 2 + ((rz - 2.8) / 0.55) ** 2
            return 0.16 * np.exp(-r2)  # larger y_down = lower hollow

        pts_h, _ = _make_dense_plane_grid(0.0, 0.02, 0.175, extra_fn=hollow_fn)
        abc_h, diag_h = v12.fit_chassis_anchored_road_plane_v12(pts_h)
        self.assertGreaterEqual(float(abc_h[2]), 0.155)
        self.assertLessEqual(float(abc_h[2]), 0.205)
        self.assertLessEqual(diag_h['tilt_deg'], 4.5)

        # Case B: bimodal terrace (left terrace +12 cm above right lower path)
        def terrace_fn(rx, rz):
            return np.where(rx < -0.1, -0.12, 0.0)

        pts_b, _ = _make_dense_plane_grid(0.01, 0.01, 0.180, extra_fn=terrace_fn)
        abc_b, diag_b = v12.fit_chassis_anchored_road_plane_v12(pts_b)
        self.assertGreaterEqual(float(abc_b[2]), 0.155)
        self.assertLessEqual(float(abc_b[2]), 0.205)
        self.assertLessEqual(diag_b['tilt_deg'], 4.5)

    def test_speed_bump_on_pitched_chassis(self):
        """+4.5 cm speed bump on a 2.0 deg pitched chassis: flat road = 0 cm, bump = +4.5 +- 0.2 cm."""
        b_true = float(np.tan(np.radians(2.0)))
        c_true = 0.178
        nf = float(np.sqrt(b_true * b_true + 1.0))

        # +4.5 cm normal bump along z in [2.40, 2.70] m -> dy_down = -0.045 * nf
        def bump_fn(rx, rz):
            return np.where((rz >= 2.40) & (rz <= 2.70), -0.045 * nf, 0.0)

        pts, scans = _make_dense_plane_grid(0.0, b_true, c_true, extra_fn=bump_fn)
        abc, _ = v12.fit_chassis_anchored_road_plane_v12(pts)
        res = v12.elevation_grid_v12(pts, scans, abc)
        gt = res['gt_cm']
        vm = res['valid_mask']

        gz = v12.ROI_Z[1] - (np.arange(v12.H_BEV) + 0.5) * v12.RES
        bump_rows = (gz >= 2.45) & (gz <= 2.65)
        flat_rows = (gz <= 2.25) | (gz >= 2.85)

        bump_med = float(np.median(gt[bump_rows][vm[bump_rows]]))
        flat_med = float(np.median(gt[flat_rows][vm[flat_rows]]))
        self.assertAlmostEqual(flat_med, 0.0, delta=0.2)
        self.assertAlmostEqual(bump_med, 4.5, delta=0.2)

    def test_c_bound_projection_resolves_slope(self):
        """When unconstrained c exceeds 0.205 m, _project_abc re-solves (a, b) with c fixed instead of shifting."""
        # Gently curving ramp where z in [1.2, 4.1] sits near y = 0.20 -> 0.135 m, giving unc c ~ 0.25 m
        pts, scans = _make_dense_plane_grid(
            -0.015, -0.025, 0.235, extra_fn=lambda rx, rz: -0.004 * ((rz - 1.2) ** 2)
        )
        abc, diag = v12.fit_chassis_anchored_road_plane_v12(pts)
        self.assertLessEqual(float(abc[2]), 0.205 + 1e-6)
        self.assertGreaterEqual(float(abc[2]), 0.155 - 1e-6)
        self.assertGreaterEqual(diag['inlier_cell_pct'], 50.0)

        res = v12.elevation_grid_v12(pts, scans, abc)
        vals = res['gt_cm'][res['valid_mask']]
        self.assertLessEqual(abs(float(np.median(vals))), 1.5)

    def test_viewer_delete_restore_and_empty_trash(self):
        """ViewerState delete/restore/empty_trash stay synced with disk files and manifest CSV."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec = 'rosbag2_2026_12_04-10_57_42'
            sids = ['r04_000001', 'r04_000002']
            rows = []
            for idx, sid in enumerate(sids):
                gt_rel = 'gt_npz/{}/{}_gt_v12.npz'.format(rec, sid)
                ap_rel = 'aligned_pts/{}/{}_aligned_body_pts_v.npz'.format(rec, sid)
                meta_rel = 'meta/{}/{}.json'.format(rec, sid)
                for rel, payload in [(gt_rel, b'npz'), (ap_rel, b'ap'), (meta_rel, b'{}')]:
                    p = root / rel
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(payload)
                row = {k: '0' for k in viewer_srv.ViewerState.MANIFEST_FIELDS}
                row.update(
                    sample_id=sid, recording=rec, rec_short='r04', rec_idx=str(idx),
                    image='{}/images/camera__color__image_raw/{}.png'.format(rec, sid),
                    gt_npz=gt_rel, aligned_pts=ap_rel, status='ok',
                )
                rows.append(row)

            with (root / 'gt_v12_manifest.csv').open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=viewer_srv.ViewerState.MANIFEST_FIELDS)
                w.writeheader()
                w.writerows(rows)
            (root / 'gt_v12_summary.json').write_text(json.dumps(dict(ok_count=2, retained_count=2, deleted_count=0)))

            st = viewer_srv.ViewerState(full_dir=root)
            dres = st.delete_samples(['r04_000001'], reason='bad')
            self.assertEqual(dres['deleted'], ['r04_000001'])
            self.assertEqual(dres['retained_count'], 1)
            self.assertEqual(dres['deleted_count'], 1)
            self.assertFalse((root / 'gt_npz' / rec / 'r04_000001_gt_v12.npz').exists())
            self.assertTrue((root / '_deleted' / 'gt_npz' / rec / 'r04_000001_gt_v12.npz').exists())
            self.assertTrue((root / '_deleted' / 'aligned_pts' / rec / 'r04_000001_aligned_body_pts_v.npz').exists())
            self.assertTrue((root / '_deleted' / 'meta' / rec / 'r04_000001.json').exists())

            with (root / 'gt_v12_manifest.csv').open() as f:
                cur_ids = [r['sample_id'] for r in csv.DictReader(f)]
            self.assertEqual(cur_ids, ['r04_000002'])

            rres = st.restore_samples(['r04_000001'])
            self.assertEqual(rres['restored'], ['r04_000001'])
            self.assertEqual(rres['retained_count'], 2)
            self.assertTrue((root / 'gt_npz' / rec / 'r04_000001_gt_v12.npz').exists())
            self.assertFalse((root / '_deleted' / 'gt_npz' / rec / 'r04_000001_gt_v12.npz').exists())
            with (root / 'gt_v12_manifest.csv').open() as f:
                cur_ids = [r['sample_id'] for r in csv.DictReader(f)]
            self.assertEqual(cur_ids, ['r04_000001', 'r04_000002'])

            st.delete_samples(['r04_000002'], reason='purge')
            eres = st.empty_trash()
            self.assertEqual(eres['purged'], 1)
            self.assertFalse((root / '_deleted').exists())


if __name__ == '__main__':
    unittest.main()
