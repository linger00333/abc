"""Run T6b GT hazard gate checks (G1-G4) and export plot payloads for G3 and AC-T3-6."""
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

CODE_ROOT = Path('/data/lixl/protrav_project/code')
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from protrav_ros.array_utils import to_numpy  # noqa: E402
from protrav_ros.replay_planner import mppi_plan_and_score  # noqa: E402
from protrav_ros.roscar_dataset import RosCarDataset, load_v5_calibration  # noqa: E402
from protrav_ros.traversability import TraversabilityConfig, compute_gt_traversability  # noqa: E402
from protrav_ros.traversability_v2 import TraversabilityV2Config, compute_gt_traversability_v2  # noqa: E402


def eval_split_gt(
    split_csv: str,
    gt_root: Path,
    cfg_v1: TraversabilityConfig,
    cfg_v2: TraversabilityV2Config,
    device: torch.device,
    run_oracle: bool = False,
):
    with open(split_csv, 'r', newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    res_m = cfg_v2.res_m
    rx0, rx1 = -0.90, 0.90
    rz0, rz1 = 1.20, 4.08
    gx = rx0 + (np.arange(60, dtype=np.float32) + 0.5) * res_m
    gz = rz1 - (np.arange(96, dtype=np.float32) + 0.5) * res_m
    grid_z, grid_x = np.meshgrid(gz, gx, indexing='ij')
    swept_np = (np.abs(grid_x) <= 0.10 + 1e-6) & (grid_z >= 1.28 - 0.13 - 1e-6) & (grid_z <= 3.75 + 0.13 + 1e-6)
    swept_t = torch.tensor(swept_np.tolist(), device=device, dtype=torch.bool)

    stats = {'overall': _empty_acc(), 'by_rec': {}}
    per_frame_v2 = []

    for fi, row in enumerate(rows):
        sid = row['sample_id']
        rec = row['rec_short']
        rec_idx = int(row['rec_idx'])
        with np.load(gt_root / row['gt_npz'], allow_pickle=False) as d:
            gt_cm = torch.tensor(d['gt_cm'].astype(np.float32).tolist(), device=device, dtype=torch.float32)
            valid_mask = d['valid_mask'].astype(bool)
            vis_mask = d['vis_mask'].astype(bool)
            ovf_mask_np = d['overflow_mask'].astype(bool)
            in_m = torch.tensor((valid_mask & vis_mask & (~ovf_mask_np)).tolist(), device=device, dtype=torch.bool)
            ovf_m = torch.tensor((valid_mask & vis_mask & ovf_mask_np).tolist(), device=device, dtype=torch.bool)
            # Note: evaluate on exact dataset definition: sup_mask & ~overflow_mask vs overflow_mask
            ovf_all = torch.tensor(ovf_mask_np.tolist(), device=device, dtype=torch.bool)
            # Match RosCarDataset sup_mask & ~overflow_mask; compute_gt_traversability receives raw inrange_mask, overflow_mask
            # Wait: check replay_planner: Replay uses b['inrange_mask'] & b['overflow_mask'] directly!
            # In RosCarDataset: sup_mask = valid_mask & vis_mask; inrange_mask = sup_mask & (~overflow_mask); overflow_mask = raw d['overflow_mask']
            # Here match RosCarDataset identically:
        in_t = in_m
        ovf_t = ovf_all

        g1 = compute_gt_traversability(gt_cm, in_t, ovf_t, cfg_v1)
        g2 = compute_gt_traversability_v2(gt_cm, in_t, ovf_t, cfg_v2)

        v1_val = int(g1['eval_valid_mask'].sum().item())
        v1_ovf = int((ovf_t & g1['eval_valid_mask']).sum().item())
        v1_tot = int((g1['lethal'] & g1['eval_valid_mask']).sum().item())
        v1_non = v1_tot - v1_ovf

        v2_val = int(g2['eval_valid_mask'].sum().item())
        v2_ovf = int((g2['ovf_lethal'] & g2['eval_valid_mask']).sum().item())
        v2_non = int((g2['non_ovf_lethal'] & g2['eval_valid_mask']).sum().item())
        v2_tot = int((g2['lethal'] & g2['eval_valid_mask']).sum().item())

        for target in (stats['overall'], stats['by_rec'].setdefault(rec, _empty_acc())):
            target['frames'] += 1
            target['v1_valid'] += v1_val
            target['v1_non_ovf_lethal'] += v1_non
            target['v1_ovf_lethal'] += v1_ovf
            target['v1_total_lethal'] += v1_tot
            target['v2_valid'] += v2_val
            target['v2_non_ovf_lethal'] += v2_non
            target['v2_ovf_lethal'] += v2_ovf
            target['v2_total_lethal'] += v2_tot

        non_ovf_frac = float(v2_non) / max(v2_val, 1)
        rec_entry = {
            'fi': fi,
            'sample_id': sid,
            'rec_short': rec,
            'rec_idx': rec_idx,
            'row': row,
            'v2_valid': v2_val,
            'v2_non_ovf_lethal': v2_non,
            'v2_ovf_lethal': v2_ovf,
            'v2_non_ovf_frac': non_ovf_frac,
        }

        if run_oracle:
            c_oracle = torch.where(g2['eval_valid_mask'], g2['cost'], torch.zeros_like(g2['cost']))
            p_oracle = torch.where(g2['eval_valid_mask'], g2['lethal'].float(), torch.zeros_like(g2['cost']))
            mppi_gen = torch.Generator(device=device).manual_seed(900000 + fi)
            orec = mppi_plan_and_score(
                c_oracle, p_oracle, g2, (rx0, rx1), (rz0, rz1), res_m,
                (0.0, 1.28), 3.75, (0.35, 0.60), 65, (0.10, 0.13), mppi_gen, oracle_safe=True,
            )
            feasible = bool((orec['lethal_hit'] < 0.5) and (orec['goal_reach'] > 0.5))
            sw_valid = swept_t & g2['eval_valid_mask']
            sw_leth = bool((g2['lethal'] & sw_valid).any().item())
            sw_ovf = bool((g2['ovf_lethal'] & sw_valid).any().item())
            sw_non_ovf = bool((g2['non_ovf_lethal'] & sw_valid).any().item())
            hr = feasible and sw_leth
            rec_entry.update({
                'feasible': feasible,
                'hr': hr,
                'sw_leth': sw_leth,
                'sw_ovf': sw_ovf,
                'sw_non_ovf': sw_non_ovf,
                'sw_ovf_cells': int((g2['ovf_lethal'] & sw_valid).sum().item()),
                'sw_leth_cells': int((g2['lethal'] & sw_valid).sum().item()),
            })
        per_frame_v2.append(rec_entry)

    return _finalize_stats(stats), per_frame_v2


def _empty_acc():
    return {
        'frames': 0,
        'v1_valid': 0, 'v1_non_ovf_lethal': 0, 'v1_ovf_lethal': 0, 'v1_total_lethal': 0,
        'v2_valid': 0, 'v2_non_ovf_lethal': 0, 'v2_ovf_lethal': 0, 'v2_total_lethal': 0,
    }


def _ratios(d: dict) -> dict:
    out = dict(d)
    out['v1_non_ovf_pct'] = 100.0 * d['v1_non_ovf_lethal'] / max(d['v1_valid'], 1)
    out['v1_ovf_pct'] = 100.0 * d['v1_ovf_lethal'] / max(d['v1_valid'], 1)
    out['v1_total_pct'] = 100.0 * d['v1_total_lethal'] / max(d['v1_valid'], 1)
    out['v2_non_ovf_pct'] = 100.0 * d['v2_non_ovf_lethal'] / max(d['v2_valid'], 1)
    out['v2_ovf_pct'] = 100.0 * d['v2_ovf_lethal'] / max(d['v2_valid'], 1)
    out['v2_total_pct'] = 100.0 * d['v2_total_lethal'] / max(d['v2_valid'], 1)
    return out


def _finalize_stats(stats: dict) -> dict:
    return {
        'overall': _ratios(stats['overall']),
        'by_rec': {k: _ratios(v) for k, v in sorted(stats['by_rec'].items())},
    }


def main():
    t0 = time.time()
    cfg = yaml.safe_load((CODE_ROOT / 'protrav_ros/configs/roscar_ef_elev.yaml').read_text(encoding='utf-8'))
    gt_root = Path(cfg['paths']['gt_root'])
    splits_dir = Path(cfg['paths']['splits_dir'])
    out_dir = Path('/data/lixl/protrav_project/results/r550_v2/T6_planning')
    out_dir.mkdir(parents=True, exist_ok=True)
    panel_data_dir = out_dir / 'gt_hazard_panel_data'
    panel_data_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda:0')
    cfg_v1 = TraversabilityConfig()
    cfg_v2 = TraversabilityV2Config()

    print('[T6b] Running G1 on loro_r03_test (264 frames)...', flush=True)
    g1_stats, _ = eval_split_gt(str(splits_dir / 'loro_r03_test.csv'), gt_root, cfg_v1, cfg_v2, device, run_oracle=False)

    print('[T6b] Running G2 & G4 on block60_test (543 frames)...', flush=True)
    b_test_stats, pf_test = eval_split_gt(str(splits_dir / 'block60_test.csv'), gt_root, cfg_v1, cfg_v2, device, run_oracle=True)

    print('[T6b] Running G2 on block60_train & block60_val...', flush=True)
    b_train_stats, _ = eval_split_gt(str(splits_dir / 'block60_train.csv'), gt_root, cfg_v1, cfg_v2, device, run_oracle=False)
    b_val_stats, _ = eval_split_gt(str(splits_dir / 'block60_val.csv'), gt_root, cfg_v1, cfg_v2, device, run_oracle=False)

    # G4 Oracle summary
    feas_rows = [r for r in pf_test if r['feasible']]
    hr_rows = [r for r in pf_test if r['hr']]
    hr_with_ovf = [r for r in hr_rows if r['sw_ovf']]
    hr_only_ovf = [r for r in hr_rows if r['sw_ovf'] and (not r['sw_non_ovf'])]
    tot_sw_leth_cells = sum(r['sw_leth_cells'] for r in hr_rows)
    tot_sw_ovf_cells = sum(r['sw_ovf_cells'] for r in hr_rows)

    g4_summary = {
        'total_frames': len(pf_test),
        'feasible_frames': len(feas_rows),
        'hr_frames': len(hr_rows),
        'hr_frames_with_overflow': len(hr_with_ovf),
        'hr_frames_overflow_pct': 100.0 * len(hr_with_ovf) / max(len(hr_rows), 1),
        'hr_frames_only_overflow': len(hr_only_ovf),
        'hr_frames_only_overflow_pct': 100.0 * len(hr_only_ovf) / max(len(hr_rows), 1),
        'hr_swept_overflow_cell_share_pct': 100.0 * tot_sw_ovf_cells / max(tot_sw_leth_cells, 1),
    }

    # G3 Panel Selection: 10 equally spaced by rec_idx per recording in block60_test + 10 highest non-ovf lethal frames
    selected = []
    seen_sids = set()
    for rec in ('r01', 'r03', 'r04'):
        r_rows = sorted([r for r in pf_test if r['rec_short'] == rec], key=lambda x: x['rec_idx'])
        idxs = np.linspace(0, len(r_rows) - 1, 10).round().astype(int)
        for ix in idxs:
            rr = r_rows[int(ix)]
            selected.append(('uniform_' + rec, rr))
            seen_sids.add(rr['sample_id'])

    top_all = sorted(pf_test, key=lambda x: -x['v2_non_ovf_frac'])
    top10_global = [r['sample_id'] for r in top_all[:10]]
    added_top = 0
    for rr in top_all:
        if rr['sample_id'] not in seen_sids:
            selected.append(('top_hazard', rr))
            seen_sids.add(rr['sample_id'])
            added_top += 1
            if added_top == 10:
                break

    k_raw, t_opt_base = load_v5_calibration(cfg['paths']['calib_path'])
    crop_v_min = int(cfg['camera']['crop_v_min'])
    k_img = k_raw.copy()
    k_img[1, 2] -= float(crop_v_min)

    from PIL import Image
    data_root = Path(cfg['paths']['data_root'])
    panel_index = []
    for tag, rr in selected:
        row = rr['row']
        sid = rr['sample_id']
        with Image.open(data_root / row['image']) as im:
            raw_rgb = np.asarray(im.convert('RGB'))
        rgb_crop = raw_rgb[crop_v_min:, :, :].copy()

        with np.load(gt_root / row['gt_npz'], allow_pickle=False) as d:
            gt_cm_np = d['gt_cm'].astype(np.float32)
            valid_m = d['valid_mask'].astype(bool)
            vis_m = d['vis_mask'].astype(bool)
            ovf_m = d['overflow_mask'].astype(bool)
            plane_abc = d['plane_abc'].astype(np.float64)
            t_img_from_anchor = d['T_img_from_anchor'].astype(np.float64)

        in_t = torch.tensor((valid_m & vis_m & (~ovf_m)).tolist(), device=device, dtype=torch.bool)
        ovf_t = torch.tensor(ovf_m.tolist(), device=device, dtype=torch.bool)
        gt_t = torch.tensor(gt_cm_np.tolist(), device=device, dtype=torch.float32)
        g2 = compute_gt_traversability_v2(gt_t, in_t, ovf_t, cfg_v2)

        # Project ROI corners/perimeter on nominal plane y = a*x + b*z + c
        xs_perim = np.concatenate([
            np.linspace(-0.90, 0.90, 25),
            np.full(25, 0.90),
            np.linspace(0.90, -0.90, 25),
            np.full(25, -0.90),
        ])
        zs_perim = np.concatenate([
            np.full(25, 1.20),
            np.linspace(1.20, 4.08, 25),
            np.full(25, 4.08),
            np.linspace(4.08, 1.20, 25),
        ])
        ys_perim = plane_abc[0] * xs_perim + plane_abc[1] * zs_perim + plane_abc[2]
        pts_base = np.stack([zs_perim, -xs_perim, -ys_perim], axis=-1)
        pts_h = np.concatenate([pts_base, np.ones((len(pts_base), 1), dtype=np.float64)], axis=1)
        cam = (t_opt_base @ t_img_from_anchor @ pts_h.T)[:3]
        uvz = k_img @ cam
        zc = cam[2]
        uv = np.where(zc[None, :] > 0.05, uvz[:2] / np.where(zc[None, :] > 0.05, zc[None, :], 1.0), np.nan)

        # Hazard code: 0=invalid, 1=safe, 2=step_lethal, 3=slope_lethal, 4=both(step+slope), 5=overflow
        eval_v = to_numpy(g2['eval_valid_mask']).astype(bool)
        s_l = to_numpy(g2['step_lethal']).astype(bool)
        sl_l = to_numpy(g2['slope_lethal']).astype(bool)
        o_l = to_numpy(g2['ovf_lethal']).astype(bool)
        hcode = np.zeros((96, 60), dtype=np.uint8)
        hcode[eval_v] = 1
        hcode[s_l] = 2
        hcode[sl_l] = 3
        hcode[s_l & sl_l] = 4
        hcode[o_l] = 5

        gt_vis = np.where(valid_m & vis_m, gt_cm_np, np.nan).astype(np.float32)
        np.savez_compressed(
            panel_data_dir / f'{sid}.npz',
            rgb_crop=rgb_crop,
            roi_uv=uv.astype(np.float32),
            gt_vis=gt_vis,
            hcode=hcode,
            non_ovf_pct=np.float32(100.0 * rr['v2_non_ovf_frac']),
        )
        panel_index.append({
            'tag': tag,
            'sample_id': sid,
            'non_ovf_pct': round(100.0 * rr['v2_non_ovf_frac'], 3),
            'hr': rr['hr'],
            'feasible': rr['feasible'],
        })

    # Export AC-T3-6 payload (clear road frame with horizon)
    t3_dir = Path('/data/lixl/protrav_project/results/r550_v2/T3_eval')
    t3_dir.mkdir(parents=True, exist_ok=True)
    # Pick first r01 frame in block60_test (r01_000243)
    ds_clean = RosCarDataset(str(splits_dir / 'block60_test.csv'), cfg, augment=False, perturb=None)
    ds_p3 = RosCarDataset(str(splits_dir / 'block60_test.csv'), cfg, augment=False, perturb=('pitch', +3.0))
    ds_m3 = RosCarDataset(str(splits_dir / 'block60_test.csv'), cfg, augment=False, perturb=('pitch', -3.0))

    def _to_u8(img_t):
        arr = (to_numpy(img_t).transpose(1, 2, 0) + 1.0) * 127.5
        return np.clip(arr, 0, 255).astype(np.uint8)

    k_raw_inv = np.linalg.inv(k_raw)
    from protrav_ros.roscar_dataset import axis_rotation
    pt_nom = np.array([319.5, 368.0, 1.0], dtype=np.float64)
    v_warped = {}
    for nm, deg in (('p3', +3.0), ('m3', -3.0)):
        h_mat = k_raw @ axis_rotation('pitch', deg) @ k_raw_inv
        wp = h_mat @ pt_nom
        v_warped[nm] = float(wp[1] / wp[2]) - float(crop_v_min)

    np.savez_compressed(
        t3_dir / 'pitch_sign_payload.npz',
        sample_id=np.array(ds_clean[0]['sample_id']),
        img_clean=_to_u8(ds_clean[0]['image']),
        img_p3=_to_u8(ds_p3[0]['image']),
        img_m3=_to_u8(ds_m3[0]['image']),
        v_nom_crop=np.float32(368.0 - crop_v_min),
        v_p3_crop=np.float32(v_warped['p3']),
        v_m3_crop=np.float32(v_warped['m3']),
    )

    summary = {
        'G1_loro_r03_all_264': g1_stats,
        'G2_block60_test': b_test_stats,
        'G2_block60_train': b_train_stats,
        'G2_block60_val': b_val_stats,
        'G4_oracle_block60_test': g4_summary,
        'G3_panel_count': len(panel_index),
        'G3_top10_global': top10_global,
        'G3_panel_frames': panel_index,
        'pitch_sign_check': {
            'sample_id': str(ds_clean[0]['sample_id']),
            'v_nom_raw': 368.0,
            'v_nom_crop': 368.0 - crop_v_min,
            'v_warped_pitch_plus3_crop': v_warped['p3'],
            'v_warped_pitch_minus3_crop': v_warped['m3'],
        },
        'gates_pass': {
            'AC_T6_G1_r03_le_1pct': g1_stats['overall']['v2_non_ovf_pct'] <= 1.0,
            'AC_T6_G2_non_ovf_reduced': b_test_stats['overall']['v2_non_ovf_pct'] < b_test_stats['overall']['v1_non_ovf_pct'],
            'AC_T6_G4_hr_ge_50': g4_summary['hr_frames'] >= 50,
        },
        'elapsed_s': round(time.time() - t0, 2),
    }
    (out_dir / 'gt_gates_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    # Also write compact CSV table
    csv_rows = [
        {'scope': 'r03_all_264', **g1_stats['overall']},
        {'scope': 'block60_test_all', **b_test_stats['overall']},
        {'scope': 'block60_test_r01', **b_test_stats['by_rec']['r01']},
        {'scope': 'block60_test_r03', **b_test_stats['by_rec']['r03']},
        {'scope': 'block60_test_r04', **b_test_stats['by_rec']['r04']},
        {'scope': 'block60_train_all', **b_train_stats['overall']},
        {'scope': 'block60_val_all', **b_val_stats['overall']},
    ]
    with (out_dir / 'gt_gates_table.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    print(json.dumps({
        'G1': {k: round(g1_stats['overall'][k], 4) for k in ('v1_non_ovf_pct', 'v2_non_ovf_pct', 'v2_ovf_pct')},
        'G2_test': {k: round(b_test_stats['overall'][k], 4) for k in ('v1_non_ovf_pct', 'v1_ovf_pct', 'v1_total_pct', 'v2_non_ovf_pct', 'v2_ovf_pct', 'v2_total_pct')},
        'G4': g4_summary,
        'gates_pass': summary['gates_pass'],
    }, indent=2))


if __name__ == '__main__':
    main()
