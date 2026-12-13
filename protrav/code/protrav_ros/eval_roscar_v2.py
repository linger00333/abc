"""Unified v2 evaluation for R550 ROS car across single-axis, joint, and E13 perturbations (T=1 default)."""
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

from protrav_ros.array_utils import to_numpy  # noqa: E402
from protrav_ros.model_factory import ProTravEFElev, RoadBEVRawLogitsWrapper  # noqa: E402
from protrav_ros.roscar_dataset import RosCarDataset  # noqa: E402
from protrav_ros.traversability import compute_tail_overflow_probs  # noqa: E402
from protrav_ros.uncertainty import (  # noqa: E402
    fit_scalar_temperature,
    logits_to_moments,
    make_bin_centers,
)

RUNS_ROOT = Path('/data/lixl/protrav_project/runs')
CACHE_PREDS_DIR = Path('/data/lixl/protrav_project/cache/r550_v2/preds')

STAR_CONDS = {
    'clean',
    'rot_pitch_-3', 'rot_pitch_+3',
    'rot_pitch_-5', 'rot_pitch_+5',
    'joint_p-3_r-3', 'joint_p-3_r+3', 'joint_p+3_r-3', 'joint_p+3_r+3',
    'e13_fx570',
}


def resolve_run_dir(model_code: str, seed: int, split: str) -> tuple:
    """Return (run_dir, model_arch_method) for (model_code, seed, split)."""
    if split == 'block60':
        mapping = {
            'ef': (RUNS_ROOT / f'e6_ef_elev_s{seed}', 'ef_elev'),
            'rb_static': (RUNS_ROOT / f'e6_roadbev_mono_s{seed}', 'roadbev_mono'),
            'rb_dr': (RUNS_ROOT / f'e6v2_roadbev_mono_dr_s{seed}', 'roadbev_mono'),
            'ef_noafs': (RUNS_ROOT / f'e7v2_ef_elev_noafs_s{seed}', 'ef_elev'),
        }
    elif split == 'loro_r03':
        mapping = {
            'ef': (RUNS_ROOT / f'e14_ef_elev_loro_r03_s{seed}', 'ef_elev'),
            'rb_static': (RUNS_ROOT / f'e14_roadbev_mono_loro_r03_s{seed}', 'roadbev_mono'),
            'rb_dr': (RUNS_ROOT / f'e6v2_roadbev_mono_dr_s{seed}_loro', 'roadbev_mono'),
        }
    else:
        raise ValueError(f'Unknown split: {split}')
    if model_code not in mapping:
        raise ValueError(f'Model {model_code} not configured for split {split}')
    return mapping[model_code]


def load_run_model_and_cfg(model_code: str, seed: int, split: str, device: torch.device):
    """Load model strictly using its own run_config.json."""
    run_dir, method = resolve_run_dir(model_code, seed, split)
    run_cfg_path = run_dir / 'run_config.json'
    if not run_cfg_path.exists():
        raise FileNotFoundError(f'Missing run_config.json: {run_cfg_path}')
    run_meta = json.loads(run_cfg_path.read_text(encoding='utf-8'))
    cfg = run_meta['config']
    ckpt_path = run_dir / 'checkpoints/best.ckpt'
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    if method == 'ef_elev':
        model = ProTravEFElev(cfg, initialize=False).to(device).eval()
    else:
        model = RoadBEVRawLogitsWrapper(cfg, initialize=False, freeze_pretrained_bn=True).to(device).eval()
    model.load_state_dict(ckpt['model'], strict=True)
    return model, method, cfg, int(ckpt['epoch']), float(ckpt['val_MAE_cm'])


def build_all_conditions() -> list:
    """Return ordered list of (cond_name, perturb, fx_override, group_tag, mag_deg)."""
    conds = [('clean', None, None, 'clean', 0)]
    for axis in ('pitch', 'roll'):
        for mag in (1, 2, 3, 5):
            for deg in (-mag, mag):
                conds.append((f'rot_{axis}_{deg:+d}', (axis, deg), None, f'rot_{axis}', mag))
    for mag in (1, 2, 3, 5):
        for sp in (-1, 1):
            for sr in (-1, 1):
                p_deg = sp * mag
                r_deg = sr * mag
                conds.append((f'joint_p{p_deg:+d}_r{r_deg:+d}', ('joint', p_deg, r_deg), None, 'joint', mag))
    conds.append(('e13_fx570', None, 570.34, 'e13', 0))
    return conds


def parse_rec_idx(sample_id: str) -> int:
    return int(sample_id.split('_')[-1])


def cluster_bootstrap_ci(values: np.ndarray, cluster_ids: np.ndarray, n_boot: int = 10000, seed: int = 0):
    """Cluster bootstrap over unique block_id with uniform weights across sampled blocks."""
    uniq, inv = np.unique(cluster_ids, return_inverse=True)
    n_clusters = len(uniq)
    cluster_sums = np.bincount(inv, weights=values, minlength=n_clusters)
    cluster_cnts = np.bincount(inv, minlength=n_clusters).astype(np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    tot_sum = cluster_sums[idx].sum(axis=1)
    tot_cnt = cluster_cnts[idx].sum(axis=1)
    boot_means = tot_sum / np.maximum(tot_cnt, 1.0)
    ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])
    return float(np.mean(values)), float(ci_low), float(ci_high)


def run_forward(model, method: str, b: dict, device: torch.device) -> torch.Tensor:
    x = b['image'].to(device, non_blocking=True)
    if method == 'ef_elev':
        return model.components(x)['logits'].float()
    p_idx = b['proj_index'].to(device, non_blocking=True)
    p_val = b['proj_valid'].to(device, non_blocking=True)
    return model.components(x, p_idx, p_val)['logits'].float()


def fit_temperatures_for_models(loaded_models: dict, val_loader: DataLoader, device: torch.device) -> dict:
    """Fit scalar T on validation set identically to eval_roscar.py."""
    val_logits = {key: [] for key in loaded_models}
    val_targets = []
    with torch.inference_mode():
        for b in val_loader:
            in_m = b['inrange_mask'].to(device, non_blocking=True)[0]
            bidx = b['bin_idx'].to(device, non_blocking=True)[0]
            for key, info in loaded_models.items():
                lg = run_forward(info['model'], info['method'], b, device)[0]
                val_logits[key].append(lg.permute(1, 2, 0)[in_m][::2].cpu())
            val_targets.append(bidx[in_m][::2].cpu())

    val_y = torch.cat(val_targets, dim=0).to(device)
    temps = {}
    for key in loaded_models:
        vz = torch.cat(val_logits[key], dim=0).to(device)
        temps[key] = fit_scalar_temperature(vz, val_y)
        del vz
    return temps


def evaluate_condition(
    cname: str,
    perturb,
    fx_override,
    test_csv: str,
    base_cfg: dict,
    loaded_models: dict,
    temps: dict,
    bin_centers_t: torch.Tensor,
    band_masks_t: dict,
    device: torch.device,
    save_preds: bool,
    batch_size: int = 1,
):
    ds = RosCarDataset(str(test_csv), base_cfg, augment=False, perturb=perturb, fx_override=fx_override)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    n_frames = len(ds)
    pred_bufs = {}
    if save_preds and cname in STAR_CONDS:
        for key in loaded_models:
            pred_bufs[key] = {
                'mu': np.empty((n_frames, 96, 60), dtype=np.float16),
                'p_ovf': np.empty((n_frames, 96, 60), dtype=np.float16),
            }

    frame_rows = []
    sample_ids_all = []
    frame_offset = 0

    with torch.inference_mode():
        for b in loader:
            bs = int(b['image'].shape[0])
            gt = b['gt_cm'].to(device, non_blocking=True)
            in_m = b['inrange_mask'].to(device, non_blocking=True)
            sids = list(b['sample_id'])
            recs = list(b['rec_short'])
            sample_ids_all.extend(sids)

            b_masks = {bn: (in_m & bm.unsqueeze(0)) for bn, bm in band_masks_t.items()}
            n_cells_t = in_m.sum(dim=(1, 2))
            n_b1_t = b_masks['b1'].sum(dim=(1, 2))
            n_b2_t = b_masks['b2'].sum(dim=(1, 2))
            n_b3_t = b_masks['b3'].sum(dim=(1, 2))

            n_cells_np = to_numpy(n_cells_t).astype(np.int64)
            n_b1_np = to_numpy(n_b1_t).astype(np.int64)
            n_b2_np = to_numpy(n_b2_t).astype(np.int64)
            n_b3_np = to_numpy(n_b3_t).astype(np.int64)

            for (model_code, seed), info in loaded_models.items():
                logits = run_forward(info['model'], info['method'], b, device)
                t_val = temps[(model_code, seed)]
                mom = logits_to_moments(logits, bin_centers_t, temperature=t_val)
                mu = mom['mu']
                if save_preds and cname in STAR_CONDS:
                    p_ovf_t, _ = compute_tail_overflow_probs(mom['probs'], bin_centers_t, tail_cm=15.0)
                    pred_bufs[(model_code, seed)]['mu'][frame_offset:frame_offset + bs] = to_numpy(mu).astype(np.float16)
                    pred_bufs[(model_code, seed)]['p_ovf'][frame_offset:frame_offset + bs] = to_numpy(p_ovf_t).astype(np.float16)

                err = mu - gt
                abs_err = err.abs()
                sq_err = err * err
                gt05 = (abs_err > 0.5).float()

                abs_in = torch.where(in_m, abs_err, torch.zeros_like(abs_err))
                sq_in = torch.where(in_m, sq_err, torch.zeros_like(sq_err))
                gt05_in = torch.where(in_m, gt05, torch.zeros_like(gt05))

                sum_abs = to_numpy(abs_in.sum(dim=(1, 2))).astype(np.float64)
                sum_sq = to_numpy(sq_in.sum(dim=(1, 2))).astype(np.float64)
                sum_gt05 = to_numpy(gt05_in.sum(dim=(1, 2))).astype(np.float64)

                sum_b1 = to_numpy(torch.where(b_masks['b1'], abs_err, torch.zeros_like(abs_err)).sum(dim=(1, 2))).astype(np.float64)
                sum_b2 = to_numpy(torch.where(b_masks['b2'], abs_err, torch.zeros_like(abs_err)).sum(dim=(1, 2))).astype(np.float64)
                sum_b3 = to_numpy(torch.where(b_masks['b3'], abs_err, torch.zeros_like(abs_err)).sum(dim=(1, 2))).astype(np.float64)

                for i in range(bs):
                    nc = int(n_cells_np[i])
                    sid = sids[i]
                    rec_s = recs[i]
                    rec_idx = parse_rec_idx(sid)
                    block_id = f'{rec_s}_{rec_idx // 60}'
                    mae = sum_abs[i] / nc if nc > 0 else float('nan')
                    rmse_f = float(np.sqrt(sum_sq[i] / nc)) if nc > 0 else float('nan')
                    gt05_pct = (sum_gt05[i] / nc) * 100.0 if nc > 0 else float('nan')
                    mae_b1 = sum_b1[i] / n_b1_np[i] if n_b1_np[i] > 0 else float('nan')
                    mae_b2 = sum_b2[i] / n_b2_np[i] if n_b2_np[i] > 0 else float('nan')
                    mae_b3 = sum_b3[i] / n_b3_np[i] if n_b3_np[i] > 0 else float('nan')
                    frame_rows.append({
                        'model': model_code,
                        'seed': int(seed),
                        'cond': cname,
                        'sample_id': sid,
                        'rec_short': rec_s,
                        'rec_idx': rec_idx,
                        'block_id': block_id,
                        'n_cells': nc,
                        'MAE': mae,
                        'RMSE_frame': rmse_f,
                        'GT0p5': gt05_pct,
                        'MAE_b1': mae_b1,
                        'MAE_b2': mae_b2,
                        'MAE_b3': mae_b3,
                        'n_b1': int(n_b1_np[i]),
                        'n_b2': int(n_b2_np[i]),
                        'n_b3': int(n_b3_np[i]),
                        'sum_abs_err': sum_abs[i],
                        'sum_sq_err': sum_sq[i],
                        'sum_gt05': sum_gt05[i],
                        'sum_abs_b1': sum_b1[i],
                        'sum_abs_b2': sum_b2[i],
                        'sum_abs_b3': sum_b3[i],
                    })
            frame_offset += bs

    if save_preds and cname in STAR_CONDS:
        CACHE_PREDS_DIR.mkdir(parents=True, exist_ok=True)
        sid_arr = np.asarray(sample_ids_all)
        for (model_code, seed), bufs in pred_bufs.items():
            out_npz = CACHE_PREDS_DIR / f'{model_code}_s{seed}_{cname}.npz'
            np.savez_compressed(out_npz, sample_ids=sid_arr, mu=bufs['mu'], p_ovf=bufs['p_ovf'])

    return frame_rows


def summarize_seed_rows(rows: list) -> dict:
    """Compute UncertaintyAccumulator-equivalent frame-mean metrics plus pooled RMSE and rec/band breakdowns."""
    valid_rows = [r for r in rows if r['n_cells'] > 0]
    mae_frame = float(np.mean([r['MAE'] for r in valid_rows]))
    rmse_frame = float(np.mean([r['RMSE_frame'] for r in valid_rows]))
    gt05_frame = float(np.mean([r['GT0p5'] for r in valid_rows]))

    tot_cells = sum(r['n_cells'] for r in valid_rows)
    rmse_pooled = float(np.sqrt(sum(r['sum_sq_err'] for r in valid_rows) / max(tot_cells, 1)))
    mae_pooled = float(sum(r['sum_abs_err'] for r in valid_rows) / max(tot_cells, 1))

    out = {
        'MAE_cm': mae_frame,
        'RMSE_cm': rmse_frame,
        'RMSE_pooled_cm': rmse_pooled,
        'MAE_pooled_cm': mae_pooled,
        'GT0p5_pct': gt05_frame,
        'frames': len(valid_rows),
    }
    for bname, col, ncol in (('MAE_b1_cm', 'MAE_b1', 'n_b1'), ('MAE_b2_cm', 'MAE_b2', 'n_b2'), ('MAE_b3_cm', 'MAE_b3', 'n_b3')):
        b_rows = [r for r in rows if r[ncol] > 0]
        out[bname] = float(np.mean([r[col] for r in b_rows])) if b_rows else float('nan')

    for rc in ('r01', 'r03', 'r04'):
        r_rows = [r for r in valid_rows if r['rec_short'] == rc]
        out[f'MAE_{rc}_cm'] = float(np.mean([r['MAE'] for r in r_rows])) if r_rows else float('nan')
    return out


def aggregate_three_seeds(seed_dicts: list) -> dict:
    keys = [k for k in seed_dicts[0].keys() if k != 'frames']
    res = {'seeds': len(seed_dicts), 'frames': seed_dicts[0]['frames']}
    for k in keys:
        vals = [d[k] for d in seed_dicts]
        res[f'{k}_mean'] = float(np.mean(vals))
        res[f'{k}_sd'] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', type=str, default='ef,rb_static,rb_dr,ef_noafs')
    ap.add_argument('--split', choices=['block60', 'loro_r03'], default='block60')
    ap.add_argument('--seeds', type=str, default='307,1101,2202')
    ap.add_argument('--temperature-mode', choices=['t1', 'scalar'], default='t1')
    ap.add_argument('--conds', type=str, default=None, help='Optional comma-separated condition subset')
    ap.add_argument('--save-preds', action='store_true')
    ap.add_argument('--batch-size', type=int, default=1)
    ap.add_argument('--out-dir', type=Path, default=Path('/data/lixl/protrav_project/results/r550_v2/T3_eval'))
    args = ap.parse_args()

    t_start = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True

    model_codes = [m.strip() for m in args.models.split(',') if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]

    base_cfg = yaml.safe_load((PKG_ROOT / 'configs/roscar_ef_elev.yaml').read_text(encoding='utf-8'))
    splits_dir = Path(base_cfg['paths']['splits_dir'])
    val_csv = splits_dir / f'{args.split}_val.csv'
    test_csv = splits_dir / f'{args.split}_test.csv'

    loaded_models = {}
    run_meta_log = {}
    for mc in model_codes:
        for sd in seeds:
            model, method, run_cfg, ep, vmae = load_run_model_and_cfg(mc, sd, args.split, device)
            loaded_models[(mc, sd)] = {
                'model': model,
                'method': method,
                'cfg': run_cfg,
                'best_epoch': ep,
                'val_MAE_cm': vmae,
            }
            run_meta_log[f'{mc}_s{sd}'] = {
                'method': method,
                'use_afs': run_cfg['ef_elev']['use_afs'] if method == 'ef_elev' else None,
                'best_epoch': ep,
                'val_MAE_cm': vmae,
            }

    if args.temperature_mode == 't1':
        temps = {key: 1.0 for key in loaded_models}
    else:
        val_ds = RosCarDataset(str(val_csv), base_cfg, augment=False)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
        temps = fit_temperatures_for_models(loaded_models, val_loader, device)

    bin_centers_np = make_bin_centers(80, 20.0, 0.5)
    bin_centers_t = torch.tensor(bin_centers_np, dtype=torch.float32, device=device)
    gz = 4.08 - (np.arange(96, dtype=np.float32) + 0.5) * 0.03
    z_grid_t = torch.tensor(np.repeat(gz[:, None], 60, axis=1), dtype=torch.float32, device=device)
    band_masks_t = {
        'b1': (z_grid_t >= 1.20) & (z_grid_t < 2.00),
        'b2': (z_grid_t >= 2.00) & (z_grid_t < 3.00),
        'b3': (z_grid_t >= 3.00) & (z_grid_t <= 4.081),
    }

    all_conds = build_all_conditions()
    if args.conds:
        wanted = {c.strip() for c in args.conds.split(',') if c.strip()}
        cond_list = [c for c in all_conds if c[0] in wanted]
        missing = wanted - {c[0] for c in cond_list}
        if missing:
            raise ValueError(f'Unknown condition names: {sorted(missing)}')
    else:
        cond_list = all_conds

    all_per_frame = []
    for cname, perturb, fx_ov, _, _ in cond_list:
        tc0 = time.time()
        rows = evaluate_condition(
            cname, perturb, fx_ov, str(test_csv), base_cfg, loaded_models, temps,
            bin_centers_t, band_masks_t, device, save_preds=args.save_preds, batch_size=args.batch_size,
        )
        all_per_frame.extend(rows)
        print(f'[T3] {args.split} | {args.temperature_mode} | {cname} ({len(rows)} rows, {time.time() - tc0:.1f}s)', flush=True)

    # Save per_frame.csv (compact columns matching工单 + sum_sq_err for exact verification)
    pf_cols = [
        'model', 'seed', 'cond', 'sample_id', 'rec_short', 'rec_idx', 'block_id',
        'n_cells', 'MAE', 'RMSE_frame', 'GT0p5', 'MAE_b1', 'MAE_b2', 'MAE_b3',
        'n_b1', 'n_b2', 'n_b3', 'sum_sq_err',
    ]
    with (args.out_dir / 'per_frame.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=pf_cols)
        w.writeheader()
        for r in all_per_frame:
            w.writerow({k: r[k] for k in pf_cols})

    # Index rows by (model, cond, seed)
    grouped = {}
    for r in all_per_frame:
        grouped.setdefault((r['model'], r['cond'], r['seed']), []).append(r)

    summary_rows = []
    seed_stats_cache = {}
    for mc in model_codes:
        for cname, _, _, _, _ in cond_list:
            s_dicts = []
            for sd in seeds:
                st = summarize_seed_rows(grouped[(mc, cname, sd)])
                seed_stats_cache[(mc, cname, sd)] = st
                s_dicts.append(st)
            agg = aggregate_three_seeds(s_dicts)
            summary_rows.append({'model': mc, 'cond': cname, **agg})

    with (args.out_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    # Paired comparisons: ef vs {rb_dr, rb_static, ef_noafs}
    paired_rows = []
    if 'ef' in model_codes:
        baselines = [b for b in ('rb_dr', 'rb_static', 'ef_noafs') if b in model_codes]
        # Index frame rows by (model, cond, sample_id)
        by_frame = {}
        for r in all_per_frame:
            by_frame.setdefault((r['model'], r['cond'], r['sample_id']), []).append(r)
        sample_order = [r['sample_id'] for r in grouped[(model_codes[0], cond_list[0][0], seeds[0])]]
        block_arr = np.asarray([grouped[(model_codes[0], cond_list[0][0], seeds[0])][i]['block_id'] for i in range(len(sample_order))])

        for cname, _, _, _, _ in cond_list:
            for base in baselines:
                for metric in ('MAE', 'RMSE_frame', 'GT0p5', 'MAE_b3'):
                    diffs = []
                    for sid in sample_order:
                        v_ef = np.mean([x[metric] for x in by_frame[('ef', cname, sid)]])
                        v_bs = np.mean([x[metric] for x in by_frame[(base, cname, sid)]])
                        diffs.append(v_ef - v_bs)
                    diffs_arr = np.asarray(diffs, dtype=np.float64)
                    valid_idx = np.isfinite(diffs_arr)
                    mean_d, ci_lo, ci_hi = cluster_bootstrap_ci(diffs_arr[valid_idx], block_arr[valid_idx], n_boot=10000, seed=0)
                    paired_rows.append({
                        'contrast': f'ef_minus_{base}',
                        'cond': cname,
                        'metric': metric,
                        'n_frames': int(valid_idx.sum()),
                        'mean_diff': mean_d,
                        'ci95_low': ci_lo,
                        'ci95_high': ci_hi,
                    })

    if paired_rows:
        with (args.out_dir / 'paired.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()))
            w.writeheader()
            w.writerows(paired_rows)

    # sign_avg.csv
    sign_groups = []
    cond_names_set = {c[0] for c in cond_list}
    for axis in ('pitch', 'roll'):
        for mag in (1, 2, 3, 5):
            members = [f'rot_{axis}_{-mag:+d}', f'rot_{axis}_{mag:+d}']
            if all(m in cond_names_set for m in members):
                sign_groups.append((f'rot_{axis}', mag, members))
    for mag in (1, 2, 3, 5):
        members = [f'joint_p{sp * mag:+d}_r{sr * mag:+d}' for sp in (-1, 1) for sr in (-1, 1)]
        if all(m in cond_names_set for m in members):
            sign_groups.append(('joint', mag, members))

    sign_rows = []
    for mc in model_codes:
        for grp, mag, members in sign_groups:
            s_dicts = []
            for sd in seeds:
                sub = [seed_stats_cache[(mc, m, sd)] for m in members]
                keys = [k for k in sub[0].keys() if k != 'frames']
                avg_d = {'frames': sub[0]['frames']}
                for k in keys:
                    avg_d[k] = float(np.mean([d[k] for d in sub]))
                s_dicts.append(avg_d)
            agg = aggregate_three_seeds(s_dicts)
            sign_rows.append({'model': mc, 'group': grp, 'mag_deg': mag, 'n_conds': len(members), **agg})

    if sign_rows:
        with (args.out_dir / 'sign_avg.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(sign_rows[0].keys()))
            w.writeheader()
            w.writerows(sign_rows)

    meta_out = {
        'split': args.split,
        'temperature_mode': args.temperature_mode,
        'temperatures': {f'{k[0]}_s{k[1]}': v for k, v in temps.items()},
        'models': model_codes,
        'seeds': seeds,
        'n_conditions': len(cond_list),
        'per_frame_rows': len(all_per_frame),
        'summary_rows': len(summary_rows),
        'rmse_definition': 'RMSE_cm matches UncertaintyAccumulator (frame-level RMSE averaged across valid frames); RMSE_pooled_cm pools squared error over all valid pixels.',
        'runs': run_meta_log,
        'elapsed_s': round(time.time() - t_start, 2),
    }
    (args.out_dir / 'eval_meta.json').write_text(json.dumps(meta_out, indent=2), encoding='utf-8')
    print(f"[T3 Done] {len(all_per_frame)} per_frame rows, {len(summary_rows)} summary rows in {meta_out['elapsed_s']}s", flush=True)


if __name__ == '__main__':
    main()
