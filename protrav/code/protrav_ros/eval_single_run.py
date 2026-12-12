"""Single-run evaluator for ROS car ablations (clean + T/T(z) + distance bands + key IAS perturbations)."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

PKG_ROOT = Path(__file__).resolve().parent
if str(PKG_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT.parent))

from protrav_ros.eval_roscar import load_trained_model, run_forward  # noqa: E402
from protrav_ros.roscar_dataset import RosCarDataset  # noqa: E402
from protrav_ros.uncertainty import (  # noqa: E402
    UncertaintyAccumulator,
    build_temperature_map,
    fit_distance_temperature,
    fit_scalar_temperature,
    logits_to_moments,
    make_bin_centers,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', choices=['ef_elev', 'roadbev_mono'], required=True)
    ap.add_argument('--run-dir', type=Path, required=True)
    ap.add_argument('--tag', type=str, required=True)
    ap.add_argument('--split', choices=['block60', 'loro_r03'], default='block60')
    ap.add_argument('--out-dir', type=Path, default=Path('/data/lixl/protrav_project/results/e6_lr_ablation'))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((PKG_ROOT / 'configs/roscar_ef_elev.yaml').read_text(encoding='utf-8'))
    device = torch.device('cuda:0')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True

    splits_dir = Path(cfg['paths']['splits_dir'])
    val_csv = splits_dir / f'{args.split}_val.csv'
    test_csv = splits_dir / f'{args.split}_test.csv'

    bin_centers_np = make_bin_centers(80, 20.0, 0.5)
    bin_centers_t = torch.tensor(bin_centers_np, dtype=torch.float32, device=device)
    gz = 4.08 - (np.arange(96, dtype=np.float32) + 0.5) * 0.03
    z_grid = np.repeat(gz[:, None], 60, axis=1)
    z_edges = [1.20, 2.00, 3.00, 4.08]
    z_grid_t = torch.tensor(z_grid, dtype=torch.float32, device=device)

    band_masks = {
        '1.2-2.0m': (z_grid_t >= 1.20) & (z_grid_t < 2.00),
        '2.0-3.0m': (z_grid_t >= 2.00) & (z_grid_t < 3.00),
        '3.0-4.08m': (z_grid_t >= 3.00) & (z_grid_t <= 4.081),
    }

    ckpt_meta = torch.load(args.run_dir / 'checkpoints/best.ckpt', map_location='cpu', weights_only=False)
    eval_cfg = ckpt_meta.get('config', cfg)
    eval_cfg['paths'] = cfg['paths']
    model, best_epoch, best_val_mae = load_trained_model(args.method, args.run_dir, eval_cfg, device)

    # 1. Fit scalar T and 3-band T(z) on validation set
    val_ds = RosCarDataset(str(val_csv), eval_cfg, augment=False)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
    val_logits, val_targets, val_z = [], [], []
    with torch.inference_mode():
        for b in val_loader:
            in_m = b['inrange_mask'].to(device, non_blocking=True)[0]
            bidx = b['bin_idx'].to(device, non_blocking=True)[0]
            lg = run_forward(model, args.method, b, device)[0]
            val_logits.append(lg.permute(1, 2, 0)[in_m][::2].cpu())
            val_targets.append(bidx[in_m][::2].cpu())
            val_z.append(z_grid_t[in_m][::2].cpu())
    vz = torch.cat(val_logits, dim=0).to(device)
    vy = torch.cat(val_targets, dim=0).to(device)
    vzv = torch.cat(val_z, dim=0).to(device)
    t_scalar = fit_scalar_temperature(vz, vy)
    t_dist = fit_distance_temperature(vz, vy, vzv, z_edges)
    del val_logits, val_targets, val_z, vz, vy, vzv

    # 2. Clean test evaluation
    test_ds = RosCarDataset(str(test_csv), eval_cfg, augment=False)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
    cal_accs = {cal: UncertaintyAccumulator(bin_centers_np, 0.5, seed=0) for cal in ('T1', 'T_scalar', 'T_dist')}
    band_accs = {bn: UncertaintyAccumulator(bin_centers_np, 0.5, seed=0) for bn in band_masks}
    rec_accs = {rc: UncertaintyAccumulator(bin_centers_np, 0.5, seed=0) for rc in ('r01', 'r03', 'r04')}
    t_dz_map = build_temperature_map(z_grid, z_edges, t_dist).to(device)

    with torch.inference_mode():
        for b in test_loader:
            gt = b['gt_cm'].to(device, non_blocking=True)
            bidx = b['bin_idx'].to(device, non_blocking=True)
            sup_m = b['sup_mask'].to(device, non_blocking=True)
            in_m = b['inrange_mask'].to(device, non_blocking=True)
            ovf_m = b['overflow_mask'].to(device, non_blocking=True)
            rec = b['rec_short'][0]
            sids = list(b['sample_id'])
            logits = run_forward(model, args.method, b, device)
            for cal_name, t_arg in (('T1', 1.0), ('T_scalar', t_scalar), ('T_dist', t_dz_map)):
                mom = logits_to_moments(logits, bin_centers_t, t_arg)
                cal_accs[cal_name].update_batch(
                    mom['probs'], mom['mu'], mom['sigma'], mom['p_ovf'],
                    gt, bidx, in_m, sup_mask=sup_m, overflow_mask=ovf_m, sample_ids=sids,
                )
                if cal_name == 'T_scalar':
                    for bn, bm in band_masks.items():
                        bm_in = in_m & bm.unsqueeze(0)
                        if bm_in.any():
                            band_accs[bn].update_batch(
                                mom['probs'], mom['mu'], mom['sigma'], mom['p_ovf'],
                                gt, bidx, bm_in, sample_ids=sids,
                            )
                    rec_accs[rec].update_batch(
                        mom['probs'], mom['mu'], mom['sigma'], mom['p_ovf'],
                        gt, bidx, in_m, sup_mask=sup_m, overflow_mask=ovf_m, sample_ids=sids,
                    )

    out = {
        'tag': args.tag,
        'method': args.method,
        'run_dir': str(args.run_dir),
        'split': args.split,
        'best_epoch': best_epoch,
        'best_val_MAE_cm': best_val_mae,
        'T_scalar': t_scalar,
        'T_dist': t_dist,
        'clean': {cal: cal_accs[cal].summarize() for cal in ('T1', 'T_scalar', 'T_dist')},
        'distance_bands_T_scalar': {bn: band_accs[bn].summarize() for bn in band_masks if band_accs[bn].n_in > 0},
        'per_recording_T_scalar': {rc: rec_accs[rc].summarize() for rc in ('r01', 'r03', 'r04') if rec_accs[rc].n_in > 0},
        'perturbations_T_scalar': {},
    }

    key_perts = [
        ('rot_pitch_-2', ('pitch', -2)),
        ('rot_pitch_+2', ('pitch', 2)),
        ('rot_pitch_-3', ('pitch', -3)),
        ('rot_pitch_+3', ('pitch', 3)),
        ('rot_pitch_-5', ('pitch', -5)),
        ('rot_pitch_+5', ('pitch', 5)),
        ('rot_roll_-5', ('roll', -5)),
        ('rot_roll_+5', ('roll', 5)),
    ]
    for cname, cpert in key_perts:
        ds_p = RosCarDataset(str(test_csv), eval_cfg, augment=False, perturb=cpert)
        ld_p = DataLoader(ds_p, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
        acc_p = UncertaintyAccumulator(bin_centers_np, 0.5, seed=0)
        with torch.inference_mode():
            for b in ld_p:
                gt = b['gt_cm'].to(device, non_blocking=True)
                bidx = b['bin_idx'].to(device, non_blocking=True)
                sup_m = b['sup_mask'].to(device, non_blocking=True)
                in_m = b['inrange_mask'].to(device, non_blocking=True)
                ovf_m = b['overflow_mask'].to(device, non_blocking=True)
                logits = run_forward(model, args.method, b, device)
                mom = logits_to_moments(logits, bin_centers_t, t_scalar)
                acc_p.update_batch(
                    mom['probs'], mom['mu'], mom['sigma'], mom['p_ovf'],
                    gt, bidx, in_m, sup_mask=sup_m, overflow_mask=ovf_m, sample_ids=list(b['sample_id']),
                )
        p_res = acc_p.summarize()
        out['perturbations_T_scalar'][cname] = p_res
        print(f"[{args.tag}] {cname}: MAE={p_res['MAE_cm']:.4f} NLL={p_res['NLL']:.4f} ECE_cdf={p_res['ECE_cdf']:.4f}", flush=True)

    out_path = args.out_dir / f'{args.tag}.json'
    out_path.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f"[{args.tag}] Saved {out_path} | clean T_scalar MAE={out['clean']['T_scalar']['MAE_cm']:.4f} NLL={out['clean']['T_scalar']['NLL']:.4f}", flush=True)


if __name__ == '__main__':
    main()
