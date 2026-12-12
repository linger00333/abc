"""Full test, uncertainty calibration (E10), attitude perturbation, and E13 evaluation for ROS car E6."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

PKG_ROOT = Path(__file__).resolve().parent
if str(PKG_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT.parent))

from protrav_ros.model_factory import ProTravEFElev, RoadBEVRawLogitsWrapper  # noqa: E402
from protrav_ros.roscar_dataset import RosCarDataset  # noqa: E402
from protrav_ros.uncertainty import (  # noqa: E402
    UncertaintyAccumulator,
    build_temperature_map,
    fit_distance_temperature,
    fit_scalar_temperature,
    logits_to_moments,
    make_bin_centers,
)


def load_trained_model(method: str, run_dir: Path, cfg: dict, device: torch.device):
    ckpt = torch.load(run_dir / 'checkpoints/best.ckpt', map_location='cpu', weights_only=False)
    if method == 'ef_elev':
        m = ProTravEFElev(cfg, initialize=False).to(device).eval()
    else:
        m = RoadBEVRawLogitsWrapper(cfg, initialize=False, freeze_pretrained_bn=True).to(device).eval()
    m.load_state_dict(ckpt['model'], strict=True)
    return m, int(ckpt['epoch']), float(ckpt['val_MAE_cm'])


def run_forward(model, method: str, b: dict, device: torch.device):
    x = b['image'].to(device, non_blocking=True)
    if method == 'ef_elev':
        return model.components(x)['logits'].float()
    return model.components(x, b['proj_index'].to(device, non_blocking=True), b['proj_valid'].to(device, non_blocking=True))['logits'].float()


def evaluate_subset_metrics(acc: UncertaintyAccumulator, bin_centers_t: torch.Tensor, probs, gt, bidx, in_m, sup_m, ovf_m, sids):
    c = bin_centers_t.view(1, -1, 1, 1)
    mu = (probs * c).sum(dim=1)
    var = (probs * (c - mu.unsqueeze(1)) ** 2).sum(dim=1)
    sig = torch.sqrt(var.clamp_min(1e-8))
    povf = probs[:, 0] + probs[:, -1]
    acc.update_batch(probs, mu, sig, povf, gt, bidx, in_m, sup_mask=sup_m, overflow_mask=ovf_m, sample_ids=sids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['block60', 'loro_r03'], default='block60')
    ap.add_argument('--methods', type=str, default='ef_elev,roadbev_mono')
    ap.add_argument('--out-dir', type=Path, default=Path('/data/lixl/protrav_project/results/e6_roscar'))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((PKG_ROOT / 'configs/roscar_ef_elev.yaml').read_text(encoding='utf-8'))
    device = torch.device('cuda:0')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True

    seeds = [307, 1101, 2202]
    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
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

    val_ds = RosCarDataset(str(val_csv), cfg, augment=False)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)

    perturb_conds = [('clean', None)]
    for axis in ('pitch', 'roll'):
        for mag in (1, 2, 3, 5):
            for deg in (-mag, mag):
                perturb_conds.append((f'rot_{axis}_{deg:+d}', (axis, deg)))

    summary = {'split': args.split, 'val_frames': len(val_ds), 'methods': {}}
    csv_rows = []
    perturb_rows = []

    for method in methods:
        models = {}
        best_epochs = {}
        best_vals = {}
        for s in seeds:
            rdir = Path(f'/data/lixl/protrav_project/runs/e6_{method}_s{s}')
            m, ep, vmae = load_trained_model(method, rdir, cfg, device)
            models[s] = m
            best_epochs[s] = ep
            best_vals[s] = vmae

        # 1. Fit scalar T and 3-band T(z) on validation set
        val_logits = {s: [] for s in seeds}
        val_targets = []
        val_z = []
        with torch.inference_mode():
            for b in val_loader:
                in_m = b['inrange_mask'].to(device, non_blocking=True)[0]
                bidx = b['bin_idx'].to(device, non_blocking=True)[0]
                for s in seeds:
                    lg = run_forward(models[s], method, b, device)[0]
                    val_logits[s].append(lg.permute(1, 2, 0)[in_m][::2].cpu())
                val_targets.append(bidx[in_m][::2].cpu())
                val_z.append(z_grid_t[in_m][::2].cpu())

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

        # 2. Clean test evaluation: overall, bands, per-rec, calibrations T1 / T_scalar / T_dist / ensemble
        test_ds = RosCarDataset(str(test_csv), cfg, augment=False)
        test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)

        cal_accs = {(cal, s): UncertaintyAccumulator(bin_centers_np, 0.5, seed=s) for cal in ('T1', 'T_scalar', 'T_dist') for s in seeds}
        for cal in ('T1', 'T_scalar', 'T_dist'):
            cal_accs[(cal, 'ens')] = UncertaintyAccumulator(bin_centers_np, 0.5, seed=999)
        band_accs = {(bn, s): UncertaintyAccumulator(bin_centers_np, 0.5, seed=s) for bn in band_masks for s in seeds}
        rec_accs = {(rc, s): UncertaintyAccumulator(bin_centers_np, 0.5, seed=s) for rc in ('r01', 'r03', 'r04') for s in seeds}

        with torch.inference_mode():
            for b in test_loader:
                gt = b['gt_cm'].to(device, non_blocking=True)
                bidx = b['bin_idx'].to(device, non_blocking=True)
                sup_m = b['sup_mask'].to(device, non_blocking=True)
                in_m = b['inrange_mask'].to(device, non_blocking=True)
                ovf_m = b['overflow_mask'].to(device, non_blocking=True)
                rec = b['rec_short'][0]
                sids = list(b['sample_id'])

                ens_probs = {'T1': 0.0, 'T_scalar': 0.0, 'T_dist': 0.0}
                for s in seeds:
                    logits = run_forward(models[s], method, b, device)
                    t_dz = build_temperature_map(z_grid, z_edges, t_dist[s]).to(device)
                    for cal_name, t_arg in (('T1', 1.0), ('T_scalar', t_scalar[s]), ('T_dist', t_dz)):
                        mom = logits_to_moments(logits, bin_centers_t, t_arg)
                        cal_accs[(cal_name, s)].update_batch(mom['probs'], mom['mu'], mom['sigma'], mom['p_ovf'], gt, bidx, in_m, sup_mask=sup_m, overflow_mask=ovf_m, sample_ids=sids)
                        ens_probs[cal_name] = ens_probs[cal_name] + mom['probs'] / len(seeds)
                        if cal_name == 'T_scalar':
                            for bn, bm in band_masks.items():
                                bm_in = in_m & bm.unsqueeze(0)
                                if bm_in.any():
                                    band_accs[(bn, s)].update_batch(mom['probs'], mom['mu'], mom['sigma'], mom['p_ovf'], gt, bidx, bm_in, sample_ids=sids)
                            rec_accs[(rec, s)].update_batch(mom['probs'], mom['mu'], mom['sigma'], mom['p_ovf'], gt, bidx, in_m, sup_mask=sup_m, overflow_mask=ovf_m, sample_ids=sids)

                for cal_name in ('T1', 'T_scalar', 'T_dist'):
                    evaluate_subset_metrics(cal_accs[(cal_name, 'ens')], bin_centers_t, ens_probs[cal_name], gt, bidx, in_m, sup_m, ovf_m, sids)

        m_out = {
            'best_epochs': best_epochs,
            'best_val_MAE_cm': best_vals,
            'T_scalar': t_scalar,
            'T_dist': t_dist,
            'clean_calibrations': {},
            'distance_bands_T_scalar': {},
            'per_recording_T_scalar': {},
            'perturbations_T_scalar': {},
        }
        metric_keys = (
            'MAE_cm', 'RMSE_cm', 'GT0p5_pct', 'NLL', 'CRPS_cm',
            'ECE_conf', 'ECE_cdf', 'ECE_gauss', 'AUSE_MAE',
            'AUROC_err_gt1cm', 'AUROC_err_gt2cm',
            'Overflow_Recall@0.5', 'Overflow_Recall@0.2', 'Overflow_AUROC',
        )
        for cal in ('T1', 'T_scalar', 'T_dist'):
            ss = {str(s): cal_accs[(cal, s)].summarize() for s in seeds}
            ens = cal_accs[(cal, 'ens')].summarize()
            mean_d = {k: float(np.mean([ss[str(s)][k] for s in seeds])) for k in metric_keys}
            sd_d = {k: float(np.std([ss[str(s)][k] for s in seeds], ddof=1)) for k in metric_keys}
            m_out['clean_calibrations'][cal] = {'per_seed': ss, 'mean': mean_d, 'sd': sd_d, 'ensemble': ens}
            csv_rows.append({'method': method, 'calibration': cal, 'agg': '3seed_mean', **mean_d})
            csv_rows.append({'method': method, 'calibration': cal, 'agg': '3seed_sd', **sd_d})
            csv_rows.append({'method': method, 'calibration': cal, 'agg': '3seed_ens', **{k: ens[k] for k in metric_keys}})

        for bn in band_masks:
            ss = [band_accs[(bn, s)].summarize() for s in seeds]
            m_out['distance_bands_T_scalar'][bn] = {
                'mean': {k: float(np.mean([r[k] for r in ss])) for k in ('MAE_cm', 'RMSE_cm', 'NLL', 'CRPS_cm', 'ECE_cdf')},
                'sd': {k: float(np.std([r[k] for r in ss], ddof=1)) for k in ('MAE_cm', 'RMSE_cm', 'NLL', 'CRPS_cm', 'ECE_cdf')},
            }
        for rc in ('r01', 'r03', 'r04'):
            ss = [rec_accs[(rc, s)].summarize() for s in seeds]
            m_out['per_recording_T_scalar'][rc] = {
                'mean': {k: float(np.mean([r[k] for r in ss])) for k in ('MAE_cm', 'RMSE_cm', 'NLL', 'ECE_cdf')},
                'sd': {k: float(np.std([r[k] for r in ss], ddof=1)) for k in ('MAE_cm', 'RMSE_cm', 'NLL', 'ECE_cdf')},
            }

        # 3. Attitude perturbation sweep (clean + 16 IAS conditions) + E13 calibration fx=570.34 check
        cond_list = list(perturb_conds) + [('e13_fx570', None)]
        for cname, c_pert in cond_list:
            if cname == 'clean':
                m_out['perturbations_T_scalar'][cname] = {
                    'mean': m_out['clean_calibrations']['T_scalar']['mean'],
                    'sd': {k: m_out['clean_calibrations']['T_scalar']['sd'][k] for k in ('MAE_cm', 'NLL', 'ECE_cdf')},
                }
                perturb_rows.append({'method': method, 'condition': cname, **m_out['clean_calibrations']['T_scalar']['mean']})
                continue
            fx_ov = 570.34 if cname == 'e13_fx570' else None
            ds_p = RosCarDataset(str(test_csv), cfg, augment=False, perturb=c_pert, fx_override=fx_ov)
            ld_p = DataLoader(ds_p, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
            accs_p = {s: UncertaintyAccumulator(bin_centers_np, 0.5, seed=s) for s in seeds}
            with torch.inference_mode():
                for b in ld_p:
                    gt = b['gt_cm'].to(device, non_blocking=True)
                    bidx = b['bin_idx'].to(device, non_blocking=True)
                    sup_m = b['sup_mask'].to(device, non_blocking=True)
                    in_m = b['inrange_mask'].to(device, non_blocking=True)
                    ovf_m = b['overflow_mask'].to(device, non_blocking=True)
                    sids = list(b['sample_id'])
                    for s in seeds:
                        logits = run_forward(models[s], method, b, device)
                        mom = logits_to_moments(logits, bin_centers_t, t_scalar[s])
                        accs_p[s].update_batch(mom['probs'], mom['mu'], mom['sigma'], mom['p_ovf'], gt, bidx, in_m, sup_mask=sup_m, overflow_mask=ovf_m, sample_ids=sids)
            ss = [accs_p[s].summarize() for s in seeds]
            mean_p = {k: float(np.mean([r[k] for r in ss])) for k in metric_keys}
            sd_p = {k: float(np.std([r[k] for r in ss], ddof=1)) for k in ('MAE_cm', 'NLL', 'ECE_cdf')}
            m_out['perturbations_T_scalar'][cname] = {'mean': mean_p, 'sd': sd_p}
            perturb_rows.append({'method': method, 'condition': cname, **mean_p})
            print(f"[E6 Eval] {method} | {cname}: MAE={mean_p['MAE_cm']:.3f} NLL={mean_p['NLL']:.3f} ECE_cdf={mean_p['ECE_cdf']:.3f}", flush=True)

        (args.out_dir / f'{method}_eval.json').write_text(json.dumps(m_out, indent=2), encoding='utf-8')
        summary['methods'][method] = m_out
        del models
        torch.cuda.empty_cache()

    # Merge any existing per-method results into unified summary & CSVs
    for m_all in ('ef_elev', 'roadbev_mono'):
        p_m = args.out_dir / f'{m_all}_eval.json'
        if m_all not in summary['methods'] and p_m.exists():
            summary['methods'][m_all] = json.loads(p_m.read_text(encoding='utf-8'))

    if set(summary['methods'].keys()) == {'ef_elev', 'roadbev_mono'}:
        merged_csv = []
        merged_pert = []
        for m_all in ('ef_elev', 'roadbev_mono'):
            md = summary['methods'][m_all]
            for cal in ('T1', 'T_scalar', 'T_dist'):
                c = md['clean_calibrations'][cal]
                merged_csv.append({'method': m_all, 'calibration': cal, 'agg': '3seed_mean', **c['mean']})
                merged_csv.append({'method': m_all, 'calibration': cal, 'agg': '3seed_sd', **c['sd']})
                merged_csv.append({'method': m_all, 'calibration': cal, 'agg': '3seed_ens', **{k: c['ensemble'][k] for k in c['mean']}})
            for cname, cdata in md['perturbations_T_scalar'].items():
                merged_pert.append({'method': m_all, 'condition': cname, **cdata['mean']})
        (args.out_dir / 'e6_roscar_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        with (args.out_dir / 'e6_clean_metrics.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(merged_csv[0].keys()))
            w.writeheader()
            w.writerows(merged_csv)
        with (args.out_dir / 'e6_perturbations.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(merged_pert[0].keys()))
            w.writeheader()
            w.writerows(merged_pert)
        print('[E6 Eval] Merged e6_roscar_summary.json, e6_clean_metrics.csv, e6_perturbations.csv', flush=True)


if __name__ == '__main__':
    main()
