"""Multiprocess, resumable, atomic V12.2 GT batch generator (all 3,950 frames).

Runs full V12.2 pipeline (v12.run_v12_sample: motion-aware scan unpacking + true ground
normals + 20m structure range + safe longitudinal guard + ground consistency check +
wheel-odom slip-resilient CT-6DoF ICP + fixed-c chassis-anchored road leveling + slope-safe
grid) on every frame.

Python 3.7 compatible; strictly uses /data/lixl/envs/isfusion/bin/python.
Read-only on /data/lixl/roscar_dataset_20261207 and /data/lixl/bags_extracted_20261206.
"""
import os

for _env_k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_env_k] = '1'

import argparse
from collections import OrderedDict
import csv
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path

import cv2
cv2.setNumThreads(1)
import numpy as np

GT_V12_DIR = Path('/data/lixl/protrav_project/code/gt_v12')
if str(GT_V12_DIR) not in sys.path:
    sys.path.insert(0, str(GT_V12_DIR))

import gt_base_ops as v10  # noqa: E402
import gt_v12_core as v12  # noqa: E402

DEFAULT_OUT_DIR = Path('/data/lixl/protrav_project/gt/roscar_v12')
REC_SHORT = {
    'rosbag2_1970_01_01-08_37_42': 'r01',
    'rosbag2_1970_01_01-08_53_57': 'r03',
    'rosbag2_2026_12_04-10_57_42': 'r04',
}

_WORKER_STATE = {}


def _init_worker(out_dir_str):
    for _env_k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[_env_k] = '1'
    cv2.setNumThreads(1)

    K_cal, D_cal, T_opt_base_cal, _ = v10.load_calibration()
    bag_dirs = {p.name: p for p in sorted(v10.ROOT.glob('rosbag2_*')) if p.is_dir()}
    bag_rows = {}
    bag_tbl = {}
    bag_series = {}
    for bname, bdir in bag_dirs.items():
        rows = [json.loads(line) for line in (bdir / 'samples.jsonl').open()]
        bag_rows[bname] = rows
        bag_tbl[bname] = v10.load_static_t_base_laser(bdir, rows[0])
        bag_series[bname] = v10.pose_series(bname)

    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        out_dir=Path(out_dir_str),
        K_cal=K_cal,
        D_cal=D_cal,
        T_opt_base_cal=T_opt_base_cal,
        bag_dirs=bag_dirs,
        bag_rows=bag_rows,
        bag_tbl=bag_tbl,
        bag_series=bag_series,
        pcd_cache=OrderedDict(),
    )


def _atomic_savez(path, **kwargs):
    tmp_path = path.parent / (path.stem + '.tmp.{}.npz'.format(os.getpid()))
    np.savez_compressed(str(tmp_path), **kwargs)
    os.replace(str(tmp_path), str(path))


def _atomic_write_json(path, obj):
    tmp_path = path.parent / (path.stem + '.tmp.{}.json'.format(os.getpid()))
    tmp_path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    os.replace(str(tmp_path), str(path))


def _compute_v12_metrics(v12_res, vis_v12):
    gt = v12_res['gt_cm']
    mask = v12_res['valid_mask']
    spread = v12_res['spread_cm']
    if mask.any():
        vals = gt[mask]
        p05, p50, p95 = [float(x) for x in np.percentile(vals, [5.0, 50.0, 95.0])]
        vmin = float(np.min(vals))
        vmax = float(np.max(vals))
        relief_span = p95 - p05
        sp_vals = spread[mask & np.isfinite(spread)]
        sp_p50 = float(np.percentile(sp_vals, 50.0)) if len(sp_vals) else 0.0
    else:
        p05 = p50 = p95 = vmin = vmax = relief_span = sp_p50 = 0.0

    vis_tot = int(vis_v12.sum())
    vis_val = int((mask & vis_v12).sum())
    vis_cov = round(100.0 * float(vis_val) / float(max(vis_tot, 1)), 1)
    r1_cov = round(100.0 * float(mask.mean()), 1)

    m_ovf_exp = mask & (np.abs(gt) >= v12.OVERFLOW_CLAMP_CM)
    ovf_bins_ok = True
    if m_ovf_exp.any():
        pos_ovf = mask & (gt >= v12.OVERFLOW_CLAMP_CM)
        neg_ovf = mask & (gt <= -v12.OVERFLOW_CLAMP_CM)
        ovf_bins_ok = (
            np.array_equal(m_ovf_exp, v12_res['overflow_mask'])
            and (not pos_ovf.any() or bool((v12_res['bin_idx'][pos_ovf] == 0).all()))
            and (not neg_ovf.any() or bool((v12_res['bin_idx'][neg_ovf] == 79).all()))
        )

    return dict(
        valid_cells=int(mask.sum()),
        vis_total_cells=vis_tot,
        vis_valid_cells=vis_val,
        vis_cov_pct=vis_cov,
        r1_cov_pct=r1_cov,
        p05_cm=round(p05, 2),
        p50_cm=round(p50, 2),
        p95_cm=round(p95, 2),
        relief_span_cm=round(relief_span, 2),
        min_cm=round(vmin, 2),
        max_cm=round(vmax, 2),
        spread_p50_cm=round(sp_p50, 3),
        overflow_cells=int(v12_res['overflow_mask'].sum()),
        overhang_cells=int(v12_res['overhang_mask'].sum()),
        obstacle_cells=int(v12_res['obstacle_mask'].sum()),
    ), bool(ovf_bins_ok)


def _process_chunk(task):
    bname, indices, resume = task
    st = _WORKER_STATE
    out_dir = st['out_dir']
    bdir = st['bag_dirs'][bname]
    rows = st['bag_rows'][bname]
    T_bl = st['bag_tbl'][bname]
    series = st['bag_series'][bname]

    gt_rec_dir = out_dir / 'gt_npz' / bname
    pts_rec_dir = out_dir / 'aligned_pts' / bname
    meta_rec_dir = out_dir / 'meta' / bname
    gt_rec_dir.mkdir(parents=True, exist_ok=True)
    pts_rec_dir.mkdir(parents=True, exist_ok=True)
    meta_rec_dir.mkdir(parents=True, exist_ok=True)

    done_ok = 0
    done_err = 0
    skipped = 0

    for idx in indices:
        rec = rows[idx]
        sid = rec['sample_id']
        gt_path = gt_rec_dir / '{}_gt_v12.npz'.format(sid)
        pts_path = pts_rec_dir / '{}_aligned_body_pts_v.npz'.format(sid)
        meta_path = meta_rec_dir / '{}.json'.format(sid)

        if resume and gt_path.exists() and pts_path.exists() and meta_path.exists():
            try:
                old_meta = json.loads(meta_path.read_text())
                if old_meta.get('status') == 'ok' and old_meta.get('version') == 'V12.2_LevelGuardClean':
                    skipped += 1
                    continue
            except Exception:
                pass

        t_s = time.time()
        try:
            res = v12.run_v12_sample(
                bdir, rec, rows, idx, T_bl, series,
                st['K_cal'], st['D_cal'], st['T_opt_base_cal'],
                pcd_cache=st['pcd_cache'],
            )
            v12_res = res['v12']
            aps = res['aligned_pts_save']
            plane_abc = np.asarray(res['plane_abc'], dtype=np.float64)

            _atomic_savez(
                gt_path,
                gt_cm=v12_res['gt_cm'],
                bin_idx=v12_res['bin_idx'],
                valid_mask=v12_res['valid_mask'],
                vis_mask=res['vis_v12'],
                vis_mask_full=res['vis_v12_full'],
                overflow_mask=v12_res['overflow_mask'],
                overhang_mask=v12_res['overhang_mask'],
                obstacle_mask=v12_res['obstacle_mask'],
                count=v12_res['count'],
                n_scans=v12_res['n_scans'],
                spread_cm=v12_res['spread_cm'],
                plane_abc=plane_abc,
                base_height_base_m=np.array(v12.CHASSIS_C_CENTER_M, dtype=np.float64),
                R_level=res['level_i'],
                T_img_from_anchor=res['T_img_from_anchor'],
                T_base_laser=T_bl,
                roi_x=np.array(v12.ROI_X, dtype=np.float64),
                roi_z=np.array(v12.ROI_Z, dtype=np.float64),
                resolution=np.array(v12.RES, dtype=np.float64),
            )
            _atomic_savez(
                pts_path,
                pts_body_v=aps['pts_body_v'],
                scan_ids=aps['scan_ids'],
                plane_abc=aps['plane_abc'],
            )
            v12m, g4_ok = _compute_v12_metrics(v12_res, res['vis_v12'])
            ct = res['ct_diag']
            is_parked = bool((ct['span_m'] < 0.05) and ct['used_stationary_fix'])
            meta_obj = dict(
                sample_id=sid,
                recording=bname,
                rec_short=REC_SHORT.get(bname, bname),
                rec_idx=int(idx),
                image=bname + '/' + rec['image'],
                status='ok',
                version='V12.2_LevelGuardClean',
                t_img_source=res['t_img_source'],
                plane_abc=[round(float(x), 6) for x in plane_abc],
                plane_diag=res['plane_diag'],
                ct_diag=ct,
                v12_metrics=v12m,
                filter_diag=dict(
                    n_dyn_filtered=v12_res['n_dyn_filtered'],
                    n_rm_1scan=v12_res['n_rm_1scan'],
                    n_rm_iso1=v12_res['n_rm_iso1'],
                    n_rm_spike2d=v12_res['n_rm_spike2d'],
                ),
                is_parked=is_parked,
                g4_overflow_ok=g4_ok,
                elapsed_s=round(time.time() - t_s, 3),
            )
            _atomic_write_json(meta_path, meta_obj)
            done_ok += 1
        except Exception as exc:
            meta_obj = dict(
                sample_id=sid,
                recording=bname,
                rec_short=REC_SHORT.get(bname, bname),
                rec_idx=int(idx),
                image=bname + '/' + rec['image'],
                status='error',
                version='V12.2_LevelGuardClean',
                error=str(exc),
                traceback=traceback.format_exc(),
                elapsed_s=round(time.time() - t_s, 3),
            )
            _atomic_write_json(meta_path, meta_obj)
            done_err += 1

    return bname, len(indices), done_ok, done_err, skipped


def _quantiles(arr):
    if not arr:
        return {}
    a = np.asarray(arr, dtype=np.float64)
    return {
        'p05': round(float(np.percentile(a, 5.0)), 3),
        'p25': round(float(np.percentile(a, 25.0)), 3),
        'p50': round(float(np.percentile(a, 50.0)), 3),
        'p75': round(float(np.percentile(a, 75.0)), 3),
        'p95': round(float(np.percentile(a, 95.0)), 3),
        'mean': round(float(np.mean(a)), 3),
    }


def aggregate_outputs(out_dir, bag_specs, total_elapsed_s):
    manifest_rows = []
    ok_metas = []
    err_metas = []

    for bname, rows, indices in bag_specs:
        for idx in indices:
            rec = rows[idx]
            sid = rec['sample_id']
            meta_path = out_dir / 'meta' / bname / '{}.json'.format(sid)
            if not meta_path.exists():
                continue
            m = json.loads(meta_path.read_text())
            gt_rel = 'gt_npz/{}/{}_gt_v12.npz'.format(bname, sid)
            pts_rel = 'aligned_pts/{}/{}_aligned_body_pts_v.npz'.format(bname, sid)
            if m.get('status') == 'ok':
                ok_metas.append(m)
                ct = m['ct_diag']
                vm = m['v12_metrics']
                pd = m['plane_diag']
                c_m = round(float(m['plane_abc'][2]), 4)
                manifest_rows.append([
                    sid, bname, m['rec_short'], idx, m['image'], gt_rel, pts_rel, 'ok',
                    ct['active_scans_v8'], ct['active_scans_v10'], ct['span_m'],
                    ct['icp_mean_fitness_15cm'], ct['icp_accept_rate'],
                    vm['vis_cov_pct'], vm['r1_cov_pct'],
                    vm['p05_cm'], vm['p50_cm'], vm['p95_cm'], vm['relief_span_cm'],
                    vm['min_cm'], vm['max_cm'], vm['spread_p50_cm'],
                    vm['overflow_cells'], vm['overhang_cells'], vm['obstacle_cells'],
                    c_m, pd['pitch_deg'], pd['roll_deg'], pd['tilt_deg'], pd['inlier_cell_pct'],
                    int(m['is_parked']), int(m['g4_overflow_ok']), m['elapsed_s'],
                ])
            else:
                err_metas.append(m)
                manifest_rows.append([
                    sid, bname, m.get('rec_short', REC_SHORT.get(bname, bname)),
                    idx, m.get('image', ''), gt_rel, pts_rel, 'error',
                    0, 0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    0, 0, m.get('elapsed_s', 0.0),
                ])

    csv_path = out_dir / 'gt_v12_manifest.csv'
    tmp_csv = out_dir / 'gt_v12_manifest.tmp.csv'
    header = [
        'sample_id', 'recording', 'rec_short', 'rec_idx', 'image', 'gt_npz', 'aligned_pts', 'status',
        'active_scans_v8', 'active_scans_v10', 'span_m', 'icp_fit', 'icp_acc',
        'vis_cov_pct', 'r1_cov_pct', 'p05_cm', 'p50_cm', 'p95_cm', 'relief_span_cm',
        'min_cm', 'max_cm', 'spread_p50_cm', 'overflow_cells', 'overhang_cells', 'obstacle_cells',
        'c_m', 'pitch_deg', 'roll_deg', 'tilt_deg', 'inlier_pct', 'is_parked', 'g4_ok', 'elapsed_s',
    ]
    with tmp_csv.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(manifest_rows)
    os.replace(str(tmp_csv), str(csv_path))

    def _rec_stats(metas):
        moving = [m for m in metas if not m['is_parked']]
        return dict(
            count=len(metas),
            parked_count=sum(1 for m in metas if m['is_parked']),
            g0_pass=sum(1 for m in metas if m['ct_diag']['active_scans_v10'] >= 8),
            g4_pass=sum(1 for m in metas if m['g4_overflow_ok']),
            overflow_frames=sum(1 for m in metas if m['v12_metrics']['overflow_cells'] > 0),
            obstacle_frames=sum(1 for m in metas if m['v12_metrics']['obstacle_cells'] > 0),
            vis_cov_all_pct=_quantiles([m['v12_metrics']['vis_cov_pct'] for m in metas]),
            vis_cov_moving_pct=_quantiles([m['v12_metrics']['vis_cov_pct'] for m in moving]),
            r1_cov_pct=_quantiles([m['v12_metrics']['r1_cov_pct'] for m in metas]),
            p50_cm=_quantiles([m['v12_metrics']['p50_cm'] for m in metas]),
            relief_span_cm=_quantiles([m['v12_metrics']['relief_span_cm'] for m in metas]),
            spread_p50_cm=_quantiles([m['v12_metrics']['spread_p50_cm'] for m in metas]),
            icp_fit=_quantiles([m['ct_diag']['icp_mean_fitness_15cm'] for m in metas]),
            span_m=_quantiles([m['ct_diag']['span_m'] for m in metas]),
            c_m=_quantiles([float(m['plane_abc'][2]) for m in metas]),
            tilt_deg=_quantiles([float(m['plane_diag']['tilt_deg']) for m in metas]),
        )

    by_rec = {}
    for bname, _, _ in bag_specs:
        by_rec[REC_SHORT.get(bname, bname)] = _rec_stats([m for m in ok_metas if m['recording'] == bname])

    summary = dict(
        version='V12.2_LevelGuardClean',
        chassis_c_center_m=v12.CHASSIS_C_CENTER_M,
        chassis_c_bounds_m=list(v12.CHASSIS_C_BOUNDS_M),
        chassis_max_tilt_deg=v12.CHASSIS_MAX_TILT_DEG,
        total_targeted=sum(len(indices) for _, _, indices in bag_specs),
        ok_count=len(ok_metas),
        error_count=len(err_metas),
        errors=[dict(sample_id=e['sample_id'], recording=e['recording'], error=e.get('error', '')) for e in err_metas],
        elapsed_s=round(total_elapsed_s, 1),
        overall=_rec_stats(ok_metas),
        by_recording=by_rec,
    )
    _atomic_write_json(out_dir / 'gt_v12_summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', default=str(DEFAULT_OUT_DIR))
    parser.add_argument('--workers', type=int, default=48)
    parser.add_argument('--chunk-size', type=int, default=12)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--no-resume', action='store_true')
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resume = not args.no_resume

    bag_dirs = sorted(p for p in v10.ROOT.glob('rosbag2_*') if p.is_dir())
    bag_specs = []
    remaining = args.limit if args.limit > 0 else None

    for bdir in bag_dirs:
        rows = [json.loads(line) for line in (bdir / 'samples.jsonl').open()]
        if remaining is not None:
            if remaining <= 0:
                continue
            take = min(len(rows), remaining)
            indices = list(range(take))
            remaining -= take
        else:
            indices = list(range(len(rows)))
        bag_specs.append((bdir.name, rows, indices))

    tasks = []
    for bname, _, indices in bag_specs:
        for s in range(0, len(indices), args.chunk_size):
            tasks.append((bname, indices[s:s + args.chunk_size], resume))

    total_frames = sum(len(indices) for _, _, indices in bag_specs)
    print(
        'Starting V12.2 full ICP+Level batch: {} frames across {} chunks (workers={}, resume={}) -> {}'.format(
            total_frames, len(tasks), args.workers, resume, out_dir
        ),
        flush=True,
    )

    ctx = mp.get_context('spawn')
    done_frames = 0
    total_ok = 0
    total_err = 0
    total_skip = 0

    with ctx.Pool(
        processes=args.workers,
        initializer=_init_worker,
        initargs=(str(out_dir),),
    ) as pool:
        for bname, n_chunk, n_ok, n_err, n_skip in pool.imap_unordered(_process_chunk, tasks):
            done_frames += n_chunk
            total_ok += n_ok
            total_err += n_err
            total_skip += n_skip
            elapsed = time.time() - t0
            rate = done_frames / max(elapsed, 1e-3)
            eta = (total_frames - done_frames) / max(rate, 1e-3)
            print(
                '  [{:4d}/{:4d}] {} | ok={} err={} skip={} | {:.1f} fps | elapsed={:.0f}s eta={:.0f}s'.format(
                    done_frames, total_frames, REC_SHORT.get(bname, bname),
                    total_ok, total_err, total_skip, rate, elapsed, eta
                ),
                flush=True,
            )

    summary = aggregate_outputs(out_dir, bag_specs, time.time() - t0)
    print(
        'V12.2 batch complete in {:.1f}s: ok={}/{} err={} -> {}'.format(
            summary['elapsed_s'], summary['ok_count'], summary['total_targeted'],
            summary['error_count'], out_dir / 'gt_v12_summary.json'
        ),
        flush=True,
    )


if __name__ == '__main__':
    main()
