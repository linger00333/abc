"""Package calibrated ProTrav deployment bundle & benchmark pure-NumPy Orin CPU propagation."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[2]
if str(PKG_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT.parent))

from protrav_ros.ros1_deploy.numpy_traversability import (  # noqa: E402
    GaussianCopulaNumpy,
    aggregate_cost_numpy,
    compute_cost_numpy,
    compute_geometry_numpy,
)
from protrav_ros.ros1_deploy.rolling_map import (  # noqa: E402
    RollingElevationMap,
    to_grid_map_array,
    to_occupancy_grid_array,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=Path, default=Path('/data/lixl/protrav_project/results/phase3_orin_bundle'))
    ap.add_argument('--prop-dir', type=Path, default=Path('/data/lixl/protrav_project/results/phase3_propagation'))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    e6_eval = json.loads(Path('/data/lixl/protrav_project/results/e6_roscar/ef_elev_eval.json').read_text(encoding='utf-8'))
    t_s307 = float(e6_eval['T_scalar']['307'])

    pit_path = args.prop_dir / 'pit_correlation_fits_roscar.json'
    if not pit_path.exists():
        pit_path = args.prop_dir / 'pit_correlation_fits.json'
    pit_data = json.loads(pit_path.read_text(encoding='utf-8'))
    pf = pit_data['roscar']['ef_elev']['307']
    ell_z = float(pf['ell_z_cells'])
    ell_x = float(pf['ell_x_cells'])

    tail_thresh = None
    ros_sum_path = args.prop_dir / 'roscar_e11_e12_summary.json'
    if ros_sum_path.exists():
        ros_sum = json.loads(ros_sum_path.read_text(encoding='utf-8'))
        tail_thresh = float(ros_sum['methods']['ef_elev']['tail15_cal']['307']['threshold'])

    copula = GaussianCopulaNumpy(96, 60, ell_z, ell_x)
    np.save(args.out_dir / 'Lz.npy', copula.lz)
    np.save(args.out_dir / 'Lx.npy', copula.lx)

    ts_src = Path('/data/lixl/protrav_project/results/stageB_ablations/export_e6_s307/protrav_ef_elev_256x640_ts.pt')
    if ts_src.exists():
        shutil.copy2(ts_src, args.out_dir / ts_src.name)

    meta = {
        'model_name': 'EF-Elev-ROS (e6_ef_elev_s307)',
        'torchscript_name': ts_src.name,
        'trt_engine_name': 'protrav_ef_elev_fp16.engine',
        'img_in_hw': [256, 640],
        'crop_v_min': 224,
        'H_bev': 96,
        'W_bev': 60,
        'res_m': 0.03,
        'num_bins': 80,
        'elev_min_cm': -20.0,
        'cla_res_cm': 0.5,
        'T_scalar': t_s307,
        'ell_z_cells': ell_z,
        'ell_x_cells': ell_x,
        'p_ovf_thresh': 0.50,
        'p_tail15_thresh_calibrated': tail_thresh,
        'p_tail15_thresh': None,  # set to calibrated threshold if conservative tail gate desired
        'h_clr_cm': 2.5,
        'theta_max_deg': 15.0,
        'r_max_cm': 1.2,
        'cvar_alpha': 0.125,
        'ucb_beta': 1.0,
    }
    (args.out_dir / 'orin_bundle_meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')

    # Pure-NumPy CPU latency benchmark (zero PyTorch imported in this script!)
    assert 'torch' not in sys.modules, 'Pure-NumPy bundle script must not import torch!'
    rng = np.random.default_rng(42)
    probs = np.full((80, 96, 60), 1.0 / 80.0, dtype=np.float32)
    ovf_gate = np.zeros((96, 60), dtype=bool)
    rmap = RollingElevationMap()
    mu_dummy = np.zeros((96, 60), dtype=np.float32)
    sig_dummy = np.ones((96, 60), dtype=np.float32)

    bench = {'torch_imported': 'torch' in sys.modules}
    for m_cnt in (16, 32):
        # Warmup
        _ = copula.sample_elevations(probs, num_samples=m_cnt, rng=rng)
        times_cop, times_geom, times_tot = [], [], []
        for step_i in range(25):
            t0 = time.perf_counter()
            y_s = copula.sample_elevations(probs, num_samples=m_cnt, rng=rng, antithetic=True)
            t1 = time.perf_counter()
            s_s, sl_s, r_s = compute_geometry_numpy(y_s)
            j_s, _ = compute_cost_numpy(s_s, sl_s, r_s, ovf_lethal_mask=np.broadcast_to(ovf_gate[None], s_s.shape))
            agg = aggregate_cost_numpy(j_s, mode='cvar', alpha=0.125)
            rmap.update(0.1 * step_i, 0.0, 0.0, mu_dummy, sig_dummy, stamp_s=0.1 * step_i)
            _ = to_occupancy_grid_array(agg['cost'])
            _ = to_grid_map_array(agg['cost'])
            t2 = time.perf_counter()
            times_cop.append((t1 - t0) * 1000.0)
            times_geom.append((t2 - t1) * 1000.0)
            times_tot.append((t2 - t0) * 1000.0)
        bench[f'numpy_copula_M{m_cnt}'] = {
            'copula_sample_ms': float(np.median(times_cop)),
            'geom_risk_rosmap_ms': float(np.median(times_geom)),
            'total_cpu_ms': float(np.median(times_tot)),
        }

    (args.out_dir / 'cpu_benchmark.json').write_text(json.dumps(bench, indent=2), encoding='utf-8')
    print('Orin bundle exported:', json.dumps(bench, indent=2), flush=True)


if __name__ == '__main__':
    main()
