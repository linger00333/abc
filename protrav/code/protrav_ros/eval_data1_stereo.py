"""Zero-retrain uncertainty re-evaluation for data1 Stereo RoadBEV+Aug (Table III).

Runs in /home/lixl/miniconda3/envs/roadbev/bin/python (PyTorch 1.10.0) so
CustomBEVHeightDataset & EleCla3D execute natively in FP32.
Also merges data1_ef_uncertainty.json + data1_roadbev_uncertainty.json into
data1_uncertainty_summary.json and .csv.
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROADBEV_REPO = Path('/home/lixl/Project/roadbev_5mix')
EXP_ROOT = ROADBEV_REPO / 'reo/experiments'
DATA1_BASE = EXP_ROOT / 'data1_train_half_bump_20261023'
PKG_PARENT = Path('/data/lixl/protrav_project/code')

for p in (str(PKG_PARENT), str(ROADBEV_REPO / 'scripts'), str(ROADBEV_REPO / 'bev_height_core')):
    if p not in sys.path:
        sys.path.insert(0, p)

import bev_height_dataset  # noqa: E402
from models.model import Elevation  # noqa: E402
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


def make_data1_stereo_ds(split: str):
    return bev_height_dataset.CustomBEVHeightDataset(
        metadata_pkl=str(DATA1_BASE / f'data/metadata/{split}/custom_{split}.pkl'),
        preprocessed_root=str(DATA1_BASE / f'data/gt/{split}'),
        image_root='/data/lixl/my_data',
        right_image_root='/data/lixl/my_data',
        calib_path=str(ROADBEV_REPO / 'bev_height_core/my_data/calib.pkl'),
        stereo=True,
        down_scale=2,
        input_size=(960, 528),
        crop_x=424,
        crop_y=920,
        crop_w=1600,
        crop_h=880,
        exclude_frames=str(DATA1_BASE / 'empty_exclusions.json'),
        geometry_mode='legacy_gather_calibrated',
        stereo_calib_path=str(DATA1_BASE / 'january_stereo_calibration.json'),
    )


def merge_data1_summaries(out_dir: Path):
    ef = json.loads((out_dir / 'data1_ef_uncertainty.json').read_text(encoding='utf-8'))
    rb = json.loads((out_dir / 'data1_roadbev_uncertainty.json').read_text(encoding='utf-8'))
    merged = {'dataset': 'data1', 'val_frames': 1205, 'test_frames': 988, 'methods': {'EF-Elev_mono': ef, 'RoadBEV+Aug_stereo': rb}}
    (out_dir / 'data1_uncertainty_summary.json').write_text(json.dumps(merged, indent=2), encoding='utf-8')

    rows = []
    for mname, mres in merged['methods'].items():
        for cal in ('T1', 'T_scalar', 'T_dist'):
            c = mres['calibrations'][cal]
            rows.append({'method': mname, 'calibration': cal, 'agg': '3seed_mean', **c['mean']})
            rows.append({'method': mname, 'calibration': cal, 'agg': '3seed_ens', **{k: c['ensemble'][k] for k in c['mean']}})
    with (out_dir / 'data1_uncertainty_summary.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('[data1] Merged data1_uncertainty_summary.json and .csv', flush=True)


def main():
    out_dir = Path('/data/lixl/protrav_project/results/zero_retrain')
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0')

    seeds = [307, 1101, 2202]
    ckpt_map = {
        307: EXP_ROOT / 'data1_train_half_bump_20261023/runs/RoadBEV+Aug_s307/best.ckpt',
        1101: Path('/data/lixl/roadbev_experiments/data1_roadbev_aug_multiseed_20261202/runs/RoadBEV+Aug_s1101/best.ckpt'),
        2202: Path('/data/lixl/roadbev_experiments/data1_roadbev_aug_multiseed_20261202/runs/RoadBEV+Aug_s2202/best.ckpt'),
    }

    val_ds = make_data1_stereo_ds('val')
    test_ds = make_data1_stereo_ds('test')
    assert len(val_ds) == 1205 and len(test_ds) == 988
    num_grids = [val_ds.num_grids_x, val_ds.num_grids_y, val_ds.num_grids_z]

    models = {}
    for s in seeds:
        base_m = Elevation(True, num_grids, val_ds.y_range, 0.5).to(device).eval()
        c = torch.load(ckpt_map[s], map_location='cpu')
        state = c['model_state'] if isinstance(c, dict) and 'model_state' in c else (c['model'] if isinstance(c, dict) and 'model' in c else c)
        base_m.load_state_dict(state, strict=True)
        models[s] = RoadBEVModelLogitsAdapter(base_m).to(device).eval()

    bin_centers_np = make_bin_centers(100, 25.0, 0.5)
    bin_centers_t = torch.from_numpy(bin_centers_np).to(device)
    gz = 10.0 - (np.arange(200, dtype=np.float32) + 0.5) * 0.03
    z_grid = np.repeat(gz[:, None], 80, axis=1)
    z_edges = [4.0, 6.0, 8.0, 10.0]
    z_grid_t = torch.from_numpy(z_grid).to(device)

    val_logits = {s: [] for s in seeds}
    val_targets = []
    val_z = []
    with torch.no_grad():
        for il, ir, gt, mask, uvl, uvr, _ in DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True):
            il = il.to(device, non_blocking=True)
            ir = ir.to(device, non_blocking=True)
            uvl = uvl.to(device, non_blocking=True)
            uvr = uvr.to(device, non_blocking=True)
            m0 = (mask[0].to(device) & (gt[0].to(device).abs() < 25.0))
            bidx0 = torch.from_numpy(encode_gt_bins(gt[0].numpy(), 100, 25.0, 0.5)).to(device)
            for s in seeds:
                logits = models[s].components(il, uvl, ir, uvr)['logits'].float()[0]
                val_logits[s].append(logits.permute(1, 2, 0)[m0][::4].cpu())
            val_targets.append(bidx0[m0][::4].cpu())
            val_z.append(z_grid_t[m0][::4].cpu())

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

    with torch.no_grad():
        for il, ir, gt, mask, uvl, uvr, sid in DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True):
            il = il.to(device, non_blocking=True)
            ir = ir.to(device, non_blocking=True)
            uvl = uvl.to(device, non_blocking=True)
            uvr = uvr.to(device, non_blocking=True)
            gt_d = gt.to(device, non_blocking=True)
            in_d = mask.to(device, non_blocking=True) & (gt_d.abs() < 25.0)
            bidx_d = torch.from_numpy(encode_gt_bins(gt.numpy(), 100, 25.0, 0.5)).to(device)

            ens_probs = {'T1': 0.0, 'T_scalar': 0.0, 'T_dist': 0.0}
            for s in seeds:
                logits = models[s].components(il, uvl, ir, uvr)['logits'].float()
                t_dz = build_temperature_map(z_grid, z_edges, t_dist[s]).to(device)
                for cal_name, t_arg in (('T1', 1.0), ('T_scalar', t_scalar[s]), ('T_dist', t_dz)):
                    mom = logits_to_moments(logits, bin_centers_t, t_arg)
                    acc_map[(cal_name, s)].update_batch(mom['probs'], mom['mu'], mom['sigma'], mom['p_ovf'], gt_d, bidx_d, in_d, sample_ids=list(sid))
                    ens_probs[cal_name] = ens_probs[cal_name] + mom['probs'] / len(seeds)

            for cal_name in ('T1', 'T_scalar', 'T_dist'):
                p_ens = ens_probs[cal_name]
                c_view = bin_centers_t.view(1, -1, 1, 1)
                mu_e = (p_ens * c_view).sum(dim=1)
                var_e = (p_ens * (c_view - mu_e.unsqueeze(1)) ** 2).sum(dim=1)
                sig_e = torch.sqrt(var_e.clamp_min(1e-8))
                povf_e = p_ens[:, 0] + p_ens[:, -1]
                acc_map[(cal_name, 'ens')].update_batch(p_ens, mu_e, sig_e, povf_e, gt_d, bidx_d, in_d, sample_ids=list(sid))

    seed_maes = [acc_map[('T1', s)].summarize()['MAE_cm'] for s in seeds]
    mean_mae = float(np.mean(seed_maes))
    print(f'[data1 RoadBEV+Aug Parity] test MAE = {mean_mae:.4f} (seeds={seed_maes}), expected=2.2443', flush=True)
    assert abs(mean_mae - 2.2443) <= 0.015

    res = {'method': 'RoadBEV+Aug_stereo', 'T_scalar': t_scalar, 'T_dist': t_dist, 'per_seed': {}, 'calibrations': {}}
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
    (out_dir / 'data1_roadbev_uncertainty.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
    print('[data1 RoadBEV+Aug] Saved data1_roadbev_uncertainty.json', flush=True)
    if (out_dir / 'data1_ef_uncertainty.json').exists():
        merge_data1_summaries(out_dir)


if __name__ == '__main__':
    main()
