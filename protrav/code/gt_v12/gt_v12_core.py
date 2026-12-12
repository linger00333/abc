"""V12 Chassis-Anchored Road Leveling + Odom-Slip-Resilient CT-6DoF ICP Core.

Combines:
  1. Slip-resilient CT-6DoF ICP so wheel-odom jumps on speed bumps do not truncate scans.
  2. Chassis-anchored road plane leveling in rigid body frame (c in [0.155, 0.205] m around 0.178 m,
     tilt <= 4.5 deg) to eliminate 25 cm wheelbase pitch amplification while preventing
     unconstrained plane drift / two-level flips and avoiding noisy IMU rotations.
  3. Slope-safe V10.1/V11 anti-floating cell aggregation & 80-bin [-20, 20) cm overflow encoding.

Python 3.7 compatible; strictly uses /data/lixl/envs/isfusion/bin/python.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

GT_V12_DIR = Path('/data/lixl/protrav_project/code/gt_v12')
if str(GT_V12_DIR) not in sys.path:
    sys.path.insert(0, str(GT_V12_DIR))

import gt_base_ops as v10  # noqa: E402

ROI_X = v10.ROI_X
ROI_Z = v10.ROI_Z
RES = v10.RES
H_BEV = v10.H_BEV
W_BEV = v10.W_BEV
IMG_W = v10.IMG_W
IMG_H = v10.IMG_H
CROP_V_MIN = v10.CROP_V_MIN
NUM_BINS = v10.NUM_BINS
ELEV_MIN_CM = v10.ELEV_MIN_CM
ELEV_MAX_CM = v10.ELEV_MAX_CM
ELEV_STEP_CM = v10.ELEV_STEP_CM
OVERFLOW_CLAMP_CM = v10.OVERFLOW_CLAMP_CM

CHASSIS_C_CENTER_M = 0.178
CHASSIS_C_BOUNDS_M = (0.155, 0.205)
CHASSIS_MAX_TILT_DEG = 4.5


def _extract_ground_pcd(pts_laser, T_bl, voxel_size=0.05):
    """Extract near-range ground points in laser frame for vertical consistency checks."""
    pts_b = v10.apply(pts_laser, T_bl)
    r = np.linalg.norm(pts_laser, axis=1)
    mg = (
        np.isfinite(pts_b).all(1)
        & (pts_b[:, 2] >= -0.45)
        & (pts_b[:, 2] <= 0.25)
        & (r >= 0.60)
        & (r <= 10.0)
    )
    if int(mg.sum()) < 30:
        return None
    return v10.make_pcd(pts_laser[mg], voxel_size=voxel_size, with_normals=False)


def unpack_single_scans_v12(
    bag_dir, rows, idx, T_bl, series,
    max_moving_samples=24, max_total_step=120, max_dist_m=3.8, pcd_cache=None
):
    """Collect and unpack 20Hz scans, walking past parked periods to gather moving sweeps."""
    rec_i = rows[idx]
    t_anc_i = int(rec_i['anchor_timestamp_ns'])
    pose_i_inv = np.linalg.inv(v10.pose(series, t_anc_i))

    selected_js = [idx]
    for sign in (1, -1):
        last_t = t_anc_i
        last_p = v10.pose(series, t_anc_i)
        moving_cnt = 0
        stat_kept = 0
        for step in range(1, max_total_step + 1):
            j = idx + sign * step
            if j < 0 or j >= len(rows):
                break
            rec_j = rows[j]
            t_j = int(rec_j['anchor_timestamp_ns'])
            if abs(t_j - last_t) / 1e9 > 2.0:
                break
            try:
                pose_j = v10.pose(series, t_j)
            except ValueError:
                break
            d_step = np.linalg.inv(last_p) @ pose_j
            step_m = float(np.linalg.norm(d_step[:3, 3]))
            dyaw = float(abs(Rotation.from_matrix(d_step[:3, :3]).as_euler('ZYX', degrees=True)[0]))
            if step_m > 0.85 or dyaw > 55.0:
                break
            dist_anc = float(np.linalg.norm((pose_i_inv @ pose_j)[:3, 3]))
            if dist_anc > max_dist_m:
                break
            is_mov = (step_m >= 0.015) or (dyaw >= 0.4)
            if is_mov:
                selected_js.append(j)
                moving_cnt += 1
                if moving_cnt >= max_moving_samples:
                    break
            elif stat_kept < 2:
                selected_js.append(j)
                stat_kept += 1
            last_t = t_j
            last_p = pose_j

    scans = []
    ego_removed = 0
    for j in sorted(set(selected_js)):
        rec_j = rows[j]
        arr = v10.cloud(bag_dir / rec_j['pointcloud'], cache=pcd_cache)
        t_src2anc = [np.asarray(m, dtype=np.float64) for m in rec_j['source_to_anchor_transforms']]
        for k in range(8):
            mk = arr['source_frame'] == k
            if not mk.any():
                continue
            sub = arr[mk]
            pts_anc_k = np.column_stack([sub['x'], sub['y'], sub['z']]).astype(np.float64)
            pts_raw_k = v10.apply(pts_anc_k, np.linalg.inv(t_src2anc[k]))
            rng_raw = np.linalg.norm(pts_raw_k, axis=1)
            ego_removed += int((rng_raw < 0.60).sum())
            keep = np.isfinite(pts_raw_k).all(1) & (rng_raw >= 0.60) & (rng_raw <= 40.0)
            if not keep.any():
                continue
            scans.append(
                dict(
                    t_start_ns=int(sub['source_timestamp_ns'][0]),
                    pts_raw=pts_raw_k[keep],
                    pt_time_s=sub['time'][keep].astype(np.float64),
                    sample_id=rec_j['sample_id'],
                    k=k,
                )
            )

    scans.sort(key=lambda s: s['t_start_ns'])
    dedup = []
    for s in scans:
        if not dedup or s['t_start_ns'] > dedup[-1]['t_start_ns']:
            dedup.append(s)

    anc_sid = rec_i['sample_id']
    m_anc = None
    for idx_s, s in enumerate(dedup):
        if s['sample_id'] == anc_sid and s['k'] == 7:
            m_anc = idx_s
            break
    if m_anc is None:
        m_anc = int(np.argmin([abs(s['t_start_ns'] - t_anc_i) for s in dedup]))
    return dedup, m_anc, ego_removed


def solve_ct6dof_trajectory_v12(scans, m_anc, T_bl, series, max_dist_m=3.8, max_moving_per_dir=80):
    """Solve 20Hz 6DoF trajectory via ICP with ground consistency, safe longitudinal guard & slip resilience."""
    T_bl_inv = np.linalg.inv(T_bl)
    t_anc_ns = scans[m_anc]['t_start_ns']
    pose_anc_inv = np.linalg.inv(v10.pose(series, t_anc_ns))

    pts_anc_dsk = v10.deskew_scan_with_local_odom(scans[m_anc], T_bl, T_bl_inv, series)
    submap_pts = [v10.filter_range(pts_anc_dsk, 0.60, 20.0)]
    tgt_pcd = v10.build_balanced_target_pcd(submap_pts[0], T_bl)
    tgt_gnd_pcd = _extract_ground_pcd(submap_pts[0], T_bl, voxel_size=0.05)

    if hasattr(v10.O3D_REG, 'TukeyLoss'):
        est_fine = v10.O3D_REG.TransformationEstimationPointToPlane(v10.O3D_REG.TukeyLoss(k=0.06))
    else:
        est_fine = v10.O3D_REG.TransformationEstimationPointToPlane()
    est_coarse = v10.O3D_REG.TransformationEstimationPointToPlane()

    T_solved = {m_anc: np.eye(4, dtype=np.float64)}
    is_moving_knot = {m_anc: True}
    icp_stats = []

    last_acc_m = {'pos': m_anc, 'neg': m_anc}
    last_acc_T = {'pos': np.eye(4, dtype=np.float64), 'neg': np.eye(4, dtype=np.float64)}
    last_visited_t = {'pos': t_anc_ns, 'neg': t_anc_ns}
    consec_reject = {'pos': 0, 'neg': 0}
    moving_per_dir = {'pos': 0, 'neg': 0}
    active_dirs = {'pos': True, 'neg': True}

    max_offset = max(m_anc, len(scans) - 1 - m_anc)
    submap_adds = 0

    for d in range(1, max_offset + 1):
        for dir_key, m in (('pos', m_anc + d), ('neg', m_anc - d)):
            if not active_dirs[dir_key]:
                continue
            if moving_per_dir[dir_key] >= max_moving_per_dir:
                active_dirs[dir_key] = False
                continue
            if m < 0 or m >= len(scans):
                active_dirs[dir_key] = False
                continue

            t_m = scans[m]['t_start_ns']
            t_prev_acc = scans[last_acc_m[dir_key]]['t_start_ns']
            dt_vis = abs(t_m - last_visited_t[dir_key]) / 1e9

            try:
                pose_m = v10.pose(series, t_m)
                pose_prev = v10.pose(series, t_prev_acc)
            except ValueError:
                active_dirs[dir_key] = False
                continue

            T_odom_step = np.linalg.inv(pose_prev) @ pose_m
            step_m = float(np.linalg.norm(T_odom_step[:3, 3]))
            dyaw = float(abs(Rotation.from_matrix(T_odom_step[:3, :3]).as_euler('ZYX', degrees=True)[0]))
            if dt_vis > 0.6 and step_m > 0.25:
                active_dirs[dir_key] = False
                continue
            last_visited_t[dir_key] = t_m

            dist_anc = float(np.linalg.norm((pose_anc_inv @ pose_m)[:3, 3]))
            if dist_anc > max_dist_m:
                active_dirs[dir_key] = False
                continue

            if step_m < 0.015 and dyaw < 0.4:
                T_solved[m] = last_acc_T[dir_key]
                is_moving_knot[m] = False
                continue

            dt_step = max(abs(t_m - t_prev_acc) / 1e9, 0.05)
            odom_spike = (
                (step_m > 0.45)
                or (dyaw > 25.0)
                or ((step_m / dt_step) > 2.2)
                or ((dyaw / dt_step) > 90.0)
            )

            if odom_spike:
                T_l_init = last_acc_T[dir_key]
                coarse_thr = 0.40
                T_l_step = None
            else:
                T_l_step = T_bl_inv @ T_odom_step @ T_bl
                T_l_init = last_acc_T[dir_key] @ T_l_step
                coarse_thr = 0.25

            pts_m_dsk = v10.deskew_scan_with_local_odom(scans[m], T_bl, T_bl_inv, series)
            src_pts = v10.filter_range(pts_m_dsk, 0.60, 20.0)
            if len(src_pts) < 250:
                continue
            src_pcd = v10.build_balanced_source_pcd(src_pts, T_bl)

            res1 = v10.O3D_REG.registration_icp(
                src_pcd, tgt_pcd, coarse_thr, T_l_init, est_coarse,
                v10.O3D_REG.ICPConvergenceCriteria(max_iteration=35),
            )
            res2 = v10.O3D_REG.registration_icp(
                src_pcd, tgt_pcd, 0.10, res1.transformation, est_fine,
                v10.O3D_REG.ICPConvergenceCriteria(max_iteration=35),
            )
            T_icp = np.asarray(res2.transformation, dtype=np.float64)
            eval_res = v10.O3D_REG.evaluate_registration(src_pcd, tgt_pcd, 0.15, T_icp)
            rmse_used = float(res2.inlier_rmse)

            # Longitudinal degeneracy guard for open roads (applied only if fitness & RMSE remain clean)
            guarded_long = False
            if (not odom_spike) and (step_m >= 0.02) and (T_l_step is not None):
                dT_raw = np.linalg.inv(T_l_init) @ T_icp
                corr_deg_raw = float(np.degrees(Rotation.from_matrix(dT_raw[:3, :3]).magnitude()))
                v_odom_l = T_l_step[:3, 3]
                odom_len = float(np.linalg.norm(v_odom_l))
                if odom_len >= 0.02 and corr_deg_raw <= 3.5:
                    d_from_last = np.linalg.inv(last_acc_T[dir_key]) @ T_icp
                    v_icp_l = d_from_last[:3, 3]
                    u_odom = v_odom_l / odom_len
                    icp_proj = float(np.dot(v_icp_l, u_odom))
                    if (icp_proj / odom_len) < 0.45:
                        d_corr = d_from_last.copy()
                        d_corr[:3, 3] = v_icp_l + (odom_len - icp_proj) * u_odom
                        T_cand = last_acc_T[dir_key] @ d_corr
                        eval_cand = v10.O3D_REG.evaluate_registration(src_pcd, tgt_pcd, 0.15, T_cand)
                        eval_cand_fine = v10.O3D_REG.evaluate_registration(src_pcd, tgt_pcd, 0.10, T_cand)
                        if (eval_cand.fitness >= eval_res.fitness - 0.03) and (
                            eval_cand_fine.inlier_rmse <= max(rmse_used + 0.008, 0.058)
                        ):
                            T_icp = T_cand
                            eval_res = eval_cand
                            rmse_used = float(eval_cand_fine.inlier_rmse)
                            guarded_long = True

            # Ground-only vertical consistency check against submap ground (blocks ramp floating ghost layers)
            gnd_ok = True
            if tgt_gnd_pcd is not None:
                src_gnd = _extract_ground_pcd(src_pts, T_bl, voxel_size=0.05)
                if src_gnd is not None and len(src_gnd.points) >= 30:
                    gev = v10.O3D_REG.evaluate_registration(src_gnd, tgt_gnd_pcd, 0.10, T_icp)
                    gnd_fit10 = float(gev.fitness)
                    gnd_rmse10 = float(gev.inlier_rmse)
                    if gnd_rmse10 > 0.058 or (submap_adds >= 3 and gnd_fit10 < 0.45 and gnd_rmse10 > 0.048):
                        gnd_ok = False

            d_last_l = np.linalg.inv(last_acc_T[dir_key]) @ T_icp
            d_last_b = T_bl @ d_last_l @ T_bl_inv
            d_eul = Rotation.from_matrix(d_last_b[:3, :3]).as_euler('ZYX', degrees=True)
            step_vert_ok = (
                (abs(float(d_eul[1])) <= 2.5)
                and (abs(float(d_eul[2])) <= 2.5)
                and (abs(float(d_last_b[2, 3])) <= 0.045)
            )

            dT = np.linalg.inv(T_l_init) @ T_icp
            corr_xy = float(np.hypot(dT[0, 3], dT[1, 3]))
            corr_z = float(abs(dT[2, 3]))
            corr_deg = float(np.degrees(Rotation.from_matrix(dT[:3, :3]).magnitude()))

            if odom_spike:
                mv_xy = float(np.hypot(d_last_l[0, 3], d_last_l[1, 3]))
                mv_z = float(abs(d_last_l[2, 3]))
                mv_deg = float(np.degrees(Rotation.from_matrix(d_last_l[:3, :3]).magnitude()))
                accepted = (
                    eval_res.fitness >= 0.78
                    and rmse_used <= 0.068
                    and mv_xy <= 0.45
                    and mv_z <= 0.08
                    and mv_deg <= 25.0
                    and step_vert_ok
                    and gnd_ok
                )
            else:
                accepted_std = (
                    corr_xy <= 0.25
                    and corr_z <= 0.08
                    and corr_deg <= 5.0
                    and step_vert_ok
                    and gnd_ok
                    and (
                        (eval_res.fitness >= 0.55 and rmse_used <= 0.062)
                        or (eval_res.fitness >= 0.78 and rmse_used <= 0.068)
                    )
                )
                accepted_open = (
                    corr_xy <= 0.08
                    and corr_z <= 0.025
                    and corr_deg <= 3.0
                    and step_vert_ok
                    and gnd_ok
                    and eval_res.fitness >= 0.42
                    and rmse_used <= 0.060
                )
                accepted_slip = (
                    eval_res.fitness >= 0.78
                    and rmse_used <= 0.068
                    and corr_xy <= 0.35
                    and corr_z <= 0.06
                    and corr_deg <= 20.0
                    and step_vert_ok
                    and gnd_ok
                )
                accepted = accepted_std or accepted_open or accepted_slip

            icp_stats.append(
                dict(
                    scan_idx=m,
                    sample_id=scans[m]['sample_id'],
                    k=scans[m]['k'],
                    dir=dir_key,
                    dt_s=round((t_m - t_anc_ns) / 1e9, 3),
                    dist_m=round(dist_anc, 2),
                    fitness_12cm=round(float(eval_res.fitness), 4),
                    rmse_8cm_m=round(rmse_used, 4),
                    corr_xy_m=round(corr_xy, 4),
                    corr_z_m=round(corr_z, 4),
                    corr_deg=round(corr_deg, 2),
                    odom_spike=bool(odom_spike),
                    guarded_long=bool(guarded_long),
                    accepted=bool(accepted),
                )
            )
            if not accepted:
                consec_reject[dir_key] += 1
                if consec_reject[dir_key] >= 6:
                    active_dirs[dir_key] = False
                continue

            consec_reject[dir_key] = 0
            T_solved[m] = T_icp
            is_moving_knot[m] = True
            moving_per_dir[dir_key] += 1
            last_acc_m[dir_key] = m
            last_acc_T[dir_key] = T_icp

            submap_pts.append(v10.apply(src_pts, T_icp))
            submap_adds += 1
            if submap_adds % 4 == 0 and len(submap_pts) > 4:
                merged = np.vstack(submap_pts)
                submap_pts = [np.asarray(v10.make_pcd(merged, voxel_size=0.04, with_normals=False).points)]
            all_sub = np.vstack(submap_pts)
            tgt_pcd = v10.build_balanced_target_pcd(all_sub, T_bl)
            tgt_gnd_pcd = _extract_ground_pcd(all_sub, T_bl, voxel_size=0.05)

    return T_solved, is_moving_knot, icp_stats


def fit_chassis_anchored_road_plane_v12(
    v_body,
    roi_x=ROI_X,
    roi_z=ROI_Z,
    res=RES,
    c_center=CHASSIS_C_CENTER_M,
    c_bounds=CHASSIS_C_BOUNDS_M,
    max_tilt_deg=CHASSIS_MAX_TILT_DEG,
    tau_m=0.025,
    lam_below=0.15,
    w_c_prior=40.0,
    n_iter=2000,
    seed=42,
):
    """Fit road plane y_down = a*x + b*z + c in rigid chassis frame anchored around wheel-ground c."""
    try:
        reps = v10.extract_cell_ground_reps_v10(v_body, roi_x=roi_x, roi_z=roi_z, res=res)
        used_fallback_roi = False
    except ValueError:
        reps = v10.extract_cell_ground_reps_v10(v_body, roi_x=roi_x, roi_z=(0.90, roi_z[1]), res=res)
        used_fallback_roi = True

    if len(reps) < 150:
        try:
            reps_wide = v10.extract_cell_ground_reps_v10(v_body, roi_x=roi_x, roi_z=(0.90, roi_z[1]), res=res)
            if len(reps_wide) > len(reps):
                reps = reps_wide
                used_fallback_roi = True
        except ValueError:
            pass

    n_reps = len(reps)
    if n_reps < 50:
        raise ValueError('insufficient_cell_reps')

    max_slope = float(np.tan(np.radians(max_tilt_deg)))
    c_lo, c_hi = float(c_bounds[0]), float(c_bounds[1])
    rng = np.random.RandomState(seed)
    rx, ry, rz = reps[:, 0], reps[:, 1], reps[:, 2]
    Axz_all = np.column_stack([rx, rz])

    def _project_abc(abc_in, inl_mask):
        sel = inl_mask if (inl_mask is not None and int(inl_mask.sum()) >= 20) else slice(None)
        a, b, c = float(abc_in[0]), float(abc_in[1]), float(abc_in[2])
        c_clipped = float(np.clip(c, c_lo, c_hi))
        if abs(c_clipped - c) > 1e-9:
            c = c_clipped
            ab = np.linalg.lstsq(Axz_all[sel], ry[sel] - c, rcond=None)[0]
            a, b = float(ab[0]), float(ab[1])
        slope = float(np.hypot(a, b))
        if slope > max_slope:
            scale = max_slope / slope
            a *= scale
            b *= scale
            c = float(np.clip(np.median(ry[sel] - a * rx[sel] - b * rz[sel]), c_lo, c_hi))
        return np.array([a, b, c], dtype=np.float64)

    best_score = -1e18
    best_abc = None
    valid_hypotheses = 0

    for _ in range(n_iter):
        idx = rng.choice(n_reps, size=3, replace=False)
        x0, x1, x2 = rx[idx[0]], rx[idx[1]], rx[idx[2]]
        z0, z1, z2 = rz[idx[0]], rz[idx[1]], rz[idx[2]]
        area2 = abs((x1 - x0) * (z2 - z0) - (x2 - x0) * (z1 - z0))
        if area2 < 0.40:
            continue

        A3 = np.array([[x0, z0, 1.0], [x1, z1, 1.0], [x2, z2, 1.0]], dtype=np.float64)
        try:
            abc_h = np.linalg.solve(A3, ry[idx])
        except np.linalg.LinAlgError:
            continue

        a, b, c = float(abc_h[0]), float(abc_h[1]), float(abc_h[2])
        if c < c_lo or c > c_hi or np.hypot(a, b) > max_slope:
            continue

        valid_hypotheses += 1
        nf = float(np.sqrt(a * a + b * b + 1.0))
        d = (a * rx + b * rz + c - ry) / nf
        inl = np.abs(d) < tau_m
        if not inl.any():
            continue
        below = (d <= -tau_m) & (d > -0.15)
        score = float(np.sum(1.0 - (d[inl] / tau_m) ** 2))
        if below.any():
            score -= float(lam_below) * float(np.sum(np.minimum((-d[below] - tau_m) / tau_m, 2.0)))
        score -= float(w_c_prior) * (((c - float(c_center)) / 0.02) ** 2)
        if score > best_score:
            best_score = score
            best_abc = np.array([a, b, c], dtype=np.float64)

    used_fixed_c_fallback = False
    if best_abc is None:
        used_fixed_c_fallback = True
        Axz = np.column_stack([rx, rz])
        ab = np.linalg.lstsq(Axz, ry - float(c_center), rcond=None)[0]
        a_fb, b_fb = float(ab[0]), float(ab[1])
        slope_fb = float(np.hypot(a_fb, b_fb))
        if slope_fb > max_slope:
            scale = max_slope / slope_fb
            a_fb *= scale
            b_fb *= scale
        c_fb = float(np.clip(np.median(ry - a_fb * rx - b_fb * rz), c_lo, c_hi))
        best_abc = np.array([a_fb, b_fb, c_fb], dtype=np.float64)

    abc = _project_abc(best_abc, None)
    tau_used = float(tau_m)
    A_all = np.column_stack([rx, rz, np.ones(n_reps, dtype=np.float64)])
    for _ in range(3):
        nf = float(np.sqrt(abc[0] ** 2 + abc[1] ** 2 + 1.0))
        d = (abc[0] * rx + abc[1] * rz + abc[2] - ry) / nf
        inl = np.abs(d) < tau_used
        if int(inl.sum()) < 150:
            tau_used = 0.035
            inl = np.abs(d) < tau_used
        if int(inl.sum()) < 30:
            break
        abc_new = np.linalg.lstsq(A_all[inl], ry[inl], rcond=None)[0]
        abc_new = _project_abc(abc_new, inl)
        if float(np.max(np.abs(abc_new - abc))) < 1e-9:
            abc = abc_new
            break
        abc = abc_new

    nf = float(np.sqrt(abc[0] ** 2 + abc[1] ** 2 + 1.0))
    d_final = (abc[0] * rx + abc[1] * rz + abc[2] - ry) / nf
    inl = np.abs(d_final) < tau_used
    roll_deg = float(np.degrees(np.arctan(abc[0])))
    pitch_deg = float(np.degrees(np.arctan(abc[1])))
    tilt_deg = float(np.degrees(np.arctan(np.hypot(abc[0], abc[1]))))
    inlier_pct = 100.0 * float(inl.sum()) / float(n_reps)

    diag = dict(
        n_cell_reps=int(n_reps),
        n_inlier_cells=int(inl.sum()),
        inlier_cell_pct=round(inlier_pct, 1),
        roll_deg=round(roll_deg, 2),
        pitch_deg=round(pitch_deg, 2),
        tilt_deg=round(tilt_deg, 2),
        msac_score=round(float(best_score), 1) if not used_fixed_c_fallback else 0.0,
        tau_cm=round(tau_used * 100.0, 2),
        valid_hypotheses=int(valid_hypotheses),
        used_fallback_roi=bool(used_fallback_roi),
        used_fixed_c_fallback=bool(used_fixed_c_fallback),
    )
    return abc, diag


def _rasterize_and_filter_v12(
    v_arr, s_arr, elevation_cm, abc_v12, roi_x, roi_z, resolution, threshold_m
):
    """Aggregate cell lower-surface elevations and apply V11 slope-safe anti-floating filters."""
    nx = int(round((roi_x[1] - roi_x[0]) / resolution))
    nz = int(round((roi_z[1] - roi_z[0]) / resolution))

    in_xy = (
        np.isfinite(v_arr).all(1)
        & (v_arr[:, 0] >= roi_x[0])
        & (v_arr[:, 0] < roi_x[1])
        & (v_arr[:, 2] >= roi_z[0])
        & (v_arr[:, 2] < roi_z[1])
    )

    obstacle_mask = np.zeros((nz, nx), dtype=bool)
    tall_mask = in_xy & (elevation_cm >= 100.0 * threshold_m) & (elevation_cm < 250.0)
    if tall_mask.any():
        pts_t = v_arr[tall_mask]
        s_t = s_arr[tall_mask]
        ix_t = np.floor((pts_t[:, 0] - roi_x[0]) / resolution).astype(int)
        iz_t = nz - 1 - np.floor((pts_t[:, 2] - roi_z[0]) / resolution).astype(int)
        flat_t = iz_t * nx + ix_t
        ord_t = np.argsort(flat_t)
        u_t, st_t, cnt_t = np.unique(flat_t[ord_t], return_index=True, return_counts=True)
        s_t_ord = s_t[ord_t]
        for cid, si, ni in zip(u_t, st_t, cnt_t):
            if ni >= 2 and len(np.unique(s_t_ord[si:si + ni])) >= 2:
                obstacle_mask[int(cid) // nx, int(cid) % nx] = True

    keep = in_xy & (np.abs(elevation_cm) < 100.0 * threshold_m)
    pts = v_arr[keep]
    res_k = elevation_cm[keep]
    s_k = s_arr[keep]

    gt = np.zeros((nz, nx), dtype=np.float32)
    count = np.zeros((nz, nx), dtype=np.int32)
    n_scans = np.zeros((nz, nx), dtype=np.int16)
    spread = np.full((nz, nx), np.nan, dtype=np.float32)
    overhang_mask = np.zeros((nz, nx), dtype=bool)
    drop_reason = np.zeros((nz, nx), dtype=np.uint8)
    n_dyn_filtered = 0
    cell_scans = {}

    if len(pts) > 0:
        ix = np.floor((pts[:, 0] - roi_x[0]) / resolution).astype(int)
        iz = nz - 1 - np.floor((pts[:, 2] - roi_z[0]) / resolution).astype(int)
        flat = iz * nx + ix

        order = np.argsort(flat)
        flat_s = flat[order]
        h_s = res_k[order]
        sc_s = s_k[order]
        uniq_cells, start_idx, raw_counts = np.unique(flat_s, return_index=True, return_counts=True)

        for cid, s_i, n_i in zip(uniq_cells, start_idx, raw_counts):
            hc = h_s[s_i:s_i + n_i]
            sc = sc_s[s_i:s_i + n_i]
            rr = int(cid) // nx
            cc = int(cid) % nx

            if n_i >= 2 and float(hc.max() - hc.min()) > 8.0:
                overhang_mask[rr, cc] = True
                p15 = float(np.percentile(hc, 15.0))
                m_low = hc <= (p15 + 3.5)
                if m_low.any():
                    hc = hc[m_low]
                    sc = sc[m_low]

            m_len = len(hc)
            if m_len >= 5:
                p20 = float(np.percentile(hc, 20.0))
                m1 = hc <= (p20 + 4.0)
                hc1, sc1 = (hc[m1], sc[m1]) if m1.any() else (hc, sc)
                if len(hc1) >= 4:
                    med = float(np.median(hc1))
                    m2 = np.abs(hc1 - med) <= 4.0
                    hc_final, sc_final = (hc1[m2], sc1[m2]) if int(m2.sum()) >= 2 else (hc1, sc1)
                else:
                    hc_final, sc_final = hc1, sc1
                val = float(np.mean(hc_final))
            elif m_len >= 2:
                h_min = float(np.min(hc))
                m1 = hc <= (h_min + 4.0)
                hc_final = hc[m1] if m1.any() else hc
                sc_final = sc[m1] if m1.any() else sc
                val = float(np.median(hc_final))
            else:
                hc_final, sc_final = hc, sc
                val = float(hc_final[0])

            n_dyn_filtered += int(n_i - len(hc_final))
            gt[rr, cc] = val
            count[rr, cc] = int(len(hc_final))
            scan_set = set(sc_final.tolist())
            cell_scans[(rr, cc)] = scan_set
            n_scans[rr, cc] = int(len(scan_set))
            if len(hc_final) >= 2:
                spread[rr, cc] = float(np.std(hc_final))

    valid = count > 0
    pers_candidates = np.argwhere(valid & (n_scans < 2))
    drop_1scan = np.zeros((nz, nx), dtype=bool)
    for rr, cc in pers_candidates:
        h_self = float(gt[rr, cc])
        r0_5, r1_5 = max(0, rr - 2), min(nz, rr + 3)
        c0_5, c1_5 = max(0, cc - 2), min(nx, cc + 3)
        sub_v5 = valid[r0_5:r1_5, c0_5:c1_5].copy()
        sub_h5 = gt[r0_5:r1_5, c0_5:c1_5]
        sub_v5[rr - r0_5, cc - c0_5] = False
        if int(sub_v5.sum()) >= 2:
            triggered = h_self > (float(np.median(sub_h5[sub_v5])) + 3.0)
        else:
            triggered = h_self > 8.0
        if not triggered:
            continue

        r0_3, r1_3 = max(0, rr - 1), min(nz, rr + 2)
        c0_3, c1_3 = max(0, cc - 1), min(nx, cc + 2)
        sub_v3 = valid[r0_3:r1_3, c0_3:c1_3].copy()
        sub_h3 = gt[r0_3:r1_3, c0_3:c1_3]
        sub_v3[rr - r0_3, cc - c0_3] = False
        n_cons_3x3 = int((np.abs(sub_h3[sub_v3] - h_self) <= 2.5).sum()) if sub_v3.any() else 0

        union_scans = set()
        if n_cons_3x3 >= 2:
            for nr in range(r0_5, r1_5):
                for nc in range(c0_5, c1_5):
                    if valid[nr, nc] and abs(float(gt[nr, nc]) - h_self) <= 2.0:
                        union_scans.update(cell_scans[(nr, nc)])
        if not (n_cons_3x3 >= 2 and len(union_scans) >= 2):
            drop_1scan[rr, cc] = True

    n_rm_1scan = int(drop_1scan.sum())
    if n_rm_1scan > 0:
        drop_reason[drop_1scan] = 2
        valid[drop_1scan] = False
        gt[drop_1scan] = 0.0
        count[drop_1scan] = 0
        n_scans[drop_1scan] = 0
        spread[drop_1scan] = np.nan

    iso_candidates = np.argwhere(valid & (count == 1))
    drop_iso = np.zeros((nz, nx), dtype=bool)
    for rr, cc in iso_candidates:
        r0, r1 = max(0, rr - 1), min(nz, rr + 2)
        c0, c1 = max(0, cc - 1), min(nx, cc + 2)
        sub_v = valid[r0:r1, c0:c1].copy()
        sub_h = gt[r0:r1, c0:c1]
        sub_v[rr - r0, cc - c0] = False
        h_self = float(gt[rr, cc])
        n_cons = int((np.abs(sub_h[sub_v] - h_self) <= 3.0).sum()) if sub_v.any() else 0
        req = 2 if (sub_v.any() and abs(h_self - float(np.median(sub_h[sub_v]))) <= 2.5) else 3
        if n_cons < req:
            drop_iso[rr, cc] = True

    n_rm_iso = int(drop_iso.sum())
    if n_rm_iso > 0:
        drop_reason[drop_iso] = 3
        valid[drop_iso] = False
        gt[drop_iso] = 0.0
        count[drop_iso] = 0
        n_scans[drop_iso] = 0
        spread[drop_iso] = np.nan

    spike_candidates = np.argwhere(valid & (count < 5))
    drop_spike = np.zeros((nz, nx), dtype=bool)
    for rr, cc in spike_candidates:
        r0, r1 = max(0, rr - 1), min(nz, rr + 2)
        c0, c1 = max(0, cc - 1), min(nx, cc + 2)
        sub_v = valid[r0:r1, c0:c1].copy()
        sub_h = gt[r0:r1, c0:c1]
        sub_v[rr - r0, cc - c0] = False
        if int(sub_v.sum()) >= 2:
            nbr_h = sub_h[sub_v]
            nbr_med = float(np.median(nbr_h))
            h_self = float(gt[rr, cc])
            n_agree = int((np.abs(nbr_h - h_self) <= 3.0).sum())
            up_spike = (h_self - nbr_med > 3.5) and (n_agree <= 1)
            down_spike = (int(count[rr, cc]) < 4) and (nbr_med - h_self > 3.5) and (n_agree == 0)
            if up_spike or down_spike:
                drop_spike[rr, cc] = True

    n_rm_spike = int(drop_spike.sum())
    if n_rm_spike > 0:
        drop_reason[drop_spike] = 4
        valid[drop_spike] = False
        gt[drop_spike] = 0.0
        count[drop_spike] = 0
        n_scans[drop_spike] = 0
        spread[drop_spike] = np.nan

    bin_idx, overflow_mask = v10.encode_80bins_with_overflow(gt, valid)

    gx = roi_x[0] + (np.arange(nx, dtype=np.float64) + 0.5) * resolution
    gz = roi_z[1] - (np.arange(nz, dtype=np.float64) + 0.5) * resolution
    grid_x, grid_z = np.meshgrid(gx, gz)
    nf = float(np.sqrt(abc_v12[0] ** 2 + abc_v12[1] ** 2 + 1.0))
    h_for_proj = np.where(valid, gt.astype(np.float64), 0.0)
    grid_y = abc_v12[0] * grid_x + abc_v12[1] * grid_z + abc_v12[2] - (h_for_proj / 100.0) * nf
    all_centers = np.column_stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()])

    return dict(
        gt_cm=gt,
        bin_idx=bin_idx,
        valid_mask=valid,
        overflow_mask=overflow_mask,
        overhang_mask=overhang_mask,
        obstacle_mask=obstacle_mask,
        count=count,
        n_scans=n_scans,
        spread_cm=spread,
        drop_reason=drop_reason,
        all_centers_v=all_centers,
        n_dyn_filtered=int(n_dyn_filtered),
        n_roi_pts=int(keep.sum()),
        n_rm_1scan=n_rm_1scan,
        n_rm_iso1=n_rm_iso,
        n_rm_spike2d=n_rm_spike,
    )


def elevation_grid_v12(
    v_body, scan_ids, abc_v12, roi_x=ROI_X, roi_z=ROI_Z, resolution=RES, threshold_m=0.50
):
    """Compute signed perpendicular elevation relative to chassis-anchored plane abc_v12."""
    v_arr = np.asarray(v_body, dtype=np.float64)
    s_arr = np.asarray(scan_ids, dtype=np.int32)
    abc = np.asarray(abc_v12, dtype=np.float64)
    nf = float(np.sqrt(abc[0] ** 2 + abc[1] ** 2 + 1.0))
    elevation_cm = (abc[0] * v_arr[:, 0] + abc[1] * v_arr[:, 2] + abc[2] - v_arr[:, 1]) / nf * 100.0
    return _rasterize_and_filter_v12(
        v_arr, s_arr, elevation_cm, abc, roi_x, roi_z, resolution, threshold_m
    )


def compute_grid_visibility_v12(
    all_centers_v, R_level_or_eye, T_opt_base_cal, T_img_from_anchor, K_cal, D_cal
):
    """Project (H_bev*W_bev, 3) RoadBEV centers to image uv and compute crop + full vis masks."""
    centers_base = v10.to_leveled_base(all_centers_v) @ np.asarray(R_level_or_eye, dtype=np.float64)
    centers_cam = v10.apply(centers_base, T_opt_base_cal @ T_img_from_anchor)
    uv_crop, vis_crop = v10.project_cam(
        centers_cam, K_cal, D_cal, v_min=float(CROP_V_MIN), v_max=float(IMG_H)
    )
    _, vis_full = v10.project_cam(centers_cam, K_cal, D_cal, v_min=0.0, v_max=float(IMG_H))
    return (
        uv_crop.reshape(H_BEV, W_BEV, 2),
        vis_crop.reshape(H_BEV, W_BEV),
        vis_full.reshape(H_BEV, W_BEV),
    )


def roi_corridor_uv_r1_plane_body(abc_v12, T_opt_base_cal, T_img_from_anchor, K_cal, D_cal):
    """Project Cand R1 h=0 perimeter on chassis-anchored plane abc_v12 (zero IMU rotation)."""
    return v10.roi_corridor_uv_r1(
        abc_v12, np.eye(3, dtype=np.float64), T_opt_base_cal, T_img_from_anchor, K_cal, D_cal
    )


def run_v12_sample(bag_dir, rec, rows, idx, T_bl, series, K_cal, D_cal, T_opt_base_cal, pcd_cache=None):
    """Run full V12 pipeline (slip-resilient ICP + chassis-anchored leveling + slope-safe grid)."""
    t_anchor = int(rec['anchor_timestamp_ns'])
    t_img = int(rec['image_header_timestamp_ns'])
    level_i = v10.imu_level_matrix(bag_dir, rec)

    scans, m_anc, ego_rm = unpack_single_scans_v12(
        bag_dir, rows, idx, T_bl, series, max_moving_samples=24, max_total_step=120, max_dist_m=3.8, pcd_cache=pcd_cache
    )
    T_solved, is_moving_knot, icp_stats = solve_ct6dof_trajectory_v12(scans, m_anc, T_bl, series)

    ct_res = v10.transform_points_ct6dof_v10(
        scans, T_solved, is_moving_knot, m_anc, T_bl, level_i, t_anchor, t_img, series,
        bag_dir=bag_dir, rec=rec, pcd_cache=pcd_cache
    )
    pts_aligned = ct_res['pts_aligned']
    pt_scan_ids = ct_res['pt_scan_ids']
    T_img_from_anchor = ct_res['T_img_from_anchor']

    acc_stats = [s for s in icp_stats if s['accepted']]
    if acc_stats:
        mean_fit = round(float(np.mean([s['fitness_12cm'] for s in acc_stats])), 4)
        mean_rmse = round(float(np.mean([s['rmse_8cm_m'] for s in acc_stats])), 4)
        icp_accept_rate = round(float(len(acc_stats)) / float(len(icp_stats)), 4)
    else:
        mean_fit, mean_rmse = v10.evaluate_stationary_fitness(scans, m_anc, ct_res['keep_ms'], T_solved, T_bl)
        icp_accept_rate = 1.0 if mean_fit >= 0.75 else 0.0

    # Rigid chassis RoadBEV coordinates (no IMU rotation)
    base_ct = v10.apply(pts_aligned, T_bl)
    v_body_raw = v10.plane_level(base_ct)

    v_sor, scan_ids_sor, n_sor_removed = v10.sor_prefilter_roi(v_body_raw, pt_scan_ids)
    abc_v12, pdiag = fit_chassis_anchored_road_plane_v12(v_sor)
    v12_res = elevation_grid_v12(v_sor, scan_ids_sor, abc_v12)

    uv_v12, vis_v12, vis_v12_full = compute_grid_visibility_v12(
        v12_res['all_centers_v'], np.eye(3, dtype=np.float64), T_opt_base_cal, T_img_from_anchor, K_cal, D_cal
    )

    nf = float(np.sqrt(abc_v12[0] ** 2 + abc_v12[1] ** 2 + 1.0))
    res_sor = (abc_v12[0] * v_sor[:, 0] + abc_v12[1] * v_sor[:, 2] + abc_v12[2] - v_sor[:, 1]) / nf * 100.0
    m_save = (
        (v_sor[:, 0] >= -1.20)
        & (v_sor[:, 0] < 1.20)
        & (v_sor[:, 2] >= 0.90)
        & (v_sor[:, 2] < 4.40)
        & (np.abs(res_sor) < 60.0)
    )

    return dict(
        v12=v12_res,
        plane_abc=abc_v12,
        plane_diag=pdiag,
        level_i=level_i,
        T_img_from_anchor=T_img_from_anchor,
        t_img_source=ct_res['t_img_source'],
        uv_v12=uv_v12,
        vis_v12=vis_v12,
        vis_v12_full=vis_v12_full,
        ct_diag=dict(
            unpacked_scans=len(scans),
            solved_knots=ct_res['n_knots'],
            active_scans_v8=ct_res['n_active_scans_v8'],
            active_scans_v10=ct_res['n_active_scans'],
            span_m=ct_res['span_m'],
            used_stationary_fix=ct_res['used_stationary_fix'],
            used_pcd8_fallback=ct_res['used_pcd8_fallback'],
            ego_removed=int(ego_rm),
            sor_removed=int(n_sor_removed),
            icp_attempted=len(icp_stats),
            icp_accepted=len(acc_stats),
            icp_accept_rate=icp_accept_rate,
            icp_mean_fitness_15cm=mean_fit,
            icp_mean_rmse_m=mean_rmse,
        ),
        aligned_pts_save=dict(
            pts_body_v=v_sor[m_save].astype(np.float32),
            scan_ids=scan_ids_sor[m_save].astype(np.int16),
            plane_abc=abc_v12.astype(np.float64),
        ),
    )
