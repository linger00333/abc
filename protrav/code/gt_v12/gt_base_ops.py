"""V10 Anti-Floating Elevation GT Core for R550 ROS Car (Cand R1 + 80-bin Overflow Clamping).

Python 3.7 compatible; strictly uses /data/lixl/envs/isfusion/bin/python (no deps PYTHONPATH).
Read-only on /data/lixl/roscar_dataset_20261207, /data/lixl/bags_extracted_20261206, and /data/lixl/bag_extract_tools.
"""
from collections import OrderedDict
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path('/data/lixl/roscar_dataset_20261207')
SOURCE = Path('/data/lixl/bags_extracted_20261206')
CALIB_PATH = ROOT / 'gt_preview/calibration_planb_v5/best_calibration.json'

# Locked R550 Cand R1 BEV grid specification
ROI_X = (-0.90, 0.90)
ROI_Z = (1.20, 4.08)
RES = 0.03
H_BEV = 96
W_BEV = 60

# Locked sky-cropped 256x640 camera input specification
IMG_W = 640
IMG_H = 480
CROP_V_MIN = 224

# Locked 80-bin [-20, 20) cm elevation head specification
NUM_BINS = 80
ELEV_MIN_CM = -20.0
ELEV_MAX_CM = 20.0
ELEV_STEP_CM = 0.5
OVERFLOW_CLAMP_CM = 19.75

O3D_REG = o3d.pipelines.registration if hasattr(o3d, 'pipelines') else o3d.registration


def matrix(p, q):
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = Rotation.from_quat(q).as_matrix()
    out[:3, 3] = p
    return out


def tf_matrix(tf):
    t = tf['transform']
    return matrix(
        [t['translation'][k] for k in ('x', 'y', 'z')],
        [t['rotation'][k] for k in ('x', 'y', 'z', 'w')],
    )


def cloud(path, cache=None, max_cache=64):
    key = str(path)
    if cache is not None and key in cache:
        cache.move_to_end(key)
        return cache[key]
    with Path(path).open('rb') as stream:
        props = {}
        while True:
            line = stream.readline().decode().strip()
            if line == 'DATA binary':
                break
            if line and not line.startswith('#'):
                parts = line.split()
                props[parts[0]] = parts[1:]
        kinds = {'F': 'f', 'I': 'i', 'U': 'u'}
        dtype = np.dtype([(n, '<' + kinds[t] + s) for n, s, t in zip(props['FIELDS'], props['SIZE'], props['TYPE'])])
        arr = np.frombuffer(stream.read(), dtype=dtype)
        assert len(arr) == int(props['POINTS'][0])
    if cache is not None:
        cache[key] = arr
        cache.move_to_end(key)
        while len(cache) > max_cache:
            cache.popitem(last=False)
    return arr


def apply(points, tf):
    return points @ tf[:3, :3].T + tf[:3, 3]


def plane_level(points):
    """ROS gravity-aligned base (forward, left, up) -> RoadBEV (right, down, forward)."""
    return np.column_stack([-points[:, 1], -points[:, 2], points[:, 0]])


def to_leveled_base(v):
    """RoadBEV (right, down, forward) -> ROS base (forward, left, up)."""
    return np.column_stack([v[:, 2], -v[:, 0], -v[:, 1]])


def plane_unit_normal(abc):
    """Unit normal pointing upward (-y_down direction) in RoadBEV (x_right, y_down, z_fwd)."""
    n = np.array([abc[0], -1.0, abc[1]], dtype=np.float64)
    return n / np.linalg.norm(n)


def pose_series(bag):
    csv_path = SOURCE / bag / 'odometry/odom_combined/data.csv'
    with csv_path.open() as stream:
        rows = list(csv.DictReader(stream))
    ts = np.array([int(r['header_timestamp_ns']) for r in rows], dtype=np.int64)
    positions = np.array(
        [[float(r['message.pose.pose.position.' + k]) for k in ('x', 'y', 'z')] for r in rows],
        dtype=np.float64,
    )
    quats = np.array(
        [[float(r['message.pose.pose.orientation.' + k]) for k in ('x', 'y', 'z', 'w')] for r in rows],
        dtype=np.float64,
    )
    unique = np.r_[True, np.diff(ts) > 0]
    return ts[unique], positions[unique], quats[unique]


def pose(series, t):
    ts, p, q = series
    i = int(np.searchsorted(ts, t))
    if i < len(ts) and ts[i] == t:
        return matrix(p[i], q[i])
    if i == 0 or i == len(ts) or ts[i] - ts[i - 1] > 200_000_000:
        raise ValueError('Pose coverage unavailable at {}'.format(t))
    fraction = float(t - ts[i - 1]) / float(ts[i] - ts[i - 1])
    rot = Slerp([0.0, 1.0], Rotation.from_quat(q[i - 1:i + 1]))([fraction]).as_matrix()[0]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rot
    out[:3, 3] = p[i - 1] * (1.0 - fraction) + p[i] * fraction
    return out


def imu_level_matrix(bag_dir, rec):
    imu = json.loads((bag_dir / rec['imu']).read_text())['topics']['/imu/data']
    q = [float(imu['nearest']['message.orientation.' + k]) for k in ('x', 'y', 'z', 'w')]
    ori = Rotation.from_quat(q)
    yaw = ori.as_euler('ZYX')[0]
    return Rotation.from_euler('z', -yaw).as_matrix() @ ori.as_matrix()


def load_static_t_base_laser(bag_dir, rec):
    trans = [
        tf
        for row in json.loads((bag_dir / rec['tf']).read_text())['topics']['/tf_static']['window']
        for tf in row['message']['transforms']
    ]
    lookup = {(t['header']['frame_id'], t['child_frame_id']): t for t in trans}
    return tf_matrix(lookup[('base_footprint', 'laser')])


def load_calibration(calib_path=CALIB_PATH):
    best = json.loads(Path(calib_path).read_text())
    K_cal = np.asarray(best['K'], dtype=np.float64)
    D_cal = np.asarray(best['D'], dtype=np.float64)
    T_opt_base_cal = np.asarray(best['T_camera_optical_from_base'], dtype=np.float64)
    return K_cal, D_cal, T_opt_base_cal, best


def rodrigues_rotate(rotvecs, pts):
    """Vectorized Rodrigues rotation of N points by N rotation vectors."""
    theta = np.linalg.norm(rotvecs, axis=1, keepdims=True)
    small = theta[:, 0] < 1e-8
    safe_theta = np.where(small, 1.0, theta[:, 0])[:, None]
    k = rotvecs / safe_theta
    k[small] = 0.0
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    k_dot_p = np.sum(k * pts, axis=1, keepdims=True)
    k_cross_p = np.cross(k, pts)
    return pts * cos_t + k_cross_p * sin_t + k * k_dot_p * (1.0 - cos_t)


def project_cam(pts_cam, K, D, v_min=CROP_V_MIN, v_max=float(IMG_H), u_max=float(IMG_W)):
    front = np.isfinite(pts_cam).all(1) & (pts_cam[:, 2] > 0.1)
    uv = np.full((len(pts_cam), 2), np.nan, dtype=np.float64)
    if front.any():
        uv[front] = cv2.projectPoints(pts_cam[front], np.zeros(3), np.zeros(3), K, D)[0][:, 0, :]
    vis = front & (uv[:, 0] >= 0.0) & (uv[:, 0] < u_max) & (uv[:, 1] >= v_min) & (uv[:, 1] < v_max)
    return uv, vis


def make_pcd(pts, voxel_size=0.05, with_normals=False):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(pts, dtype=np.float64))
    if voxel_size and voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size)
    if with_normals and len(pcd.points) >= 10:
        pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.35, max_nn=30))
        pcd.orient_normals_towards_camera_location(np.zeros(3))
    return pcd


def subsample_pts_norms(pts, nrms, max_n, rng):
    if len(pts) <= max_n:
        return pts, nrms
    sel = rng.choice(len(pts), size=max_n, replace=False)
    return pts[sel], (nrms[sel] if nrms is not None else None)


def build_balanced_target_pcd(pts_laser, T_bl, max_each=3500):
    """Build 50/50 ground-structure target cloud with multi-ring 0.85m ground normals."""
    rng = np.random.RandomState(0)
    pts_b = apply(pts_laser, T_bl)
    r = np.linalg.norm(pts_laser, axis=1)
    up_laser = (T_bl[:3, :3].T @ np.array([0.0, 0.0, 1.0])).astype(np.float64)

    mg = np.isfinite(pts_b).all(1) & (pts_b[:, 2] >= -0.45) & (pts_b[:, 2] <= 0.20) & (r >= 0.60) & (r <= 12.0)
    ms = np.isfinite(pts_b).all(1) & (pts_b[:, 2] >= 0.15) & (r >= 0.60) & (r <= 20.0)
    if mg.sum() < 50 or ms.sum() < 50:
        return make_pcd(pts_laser, voxel_size=0.05, with_normals=True)

    gnd_pcd = make_pcd(pts_laser[mg], voxel_size=0.04, with_normals=False)
    if len(gnd_pcd.points) < 30:
        return make_pcd(pts_laser, voxel_size=0.05, with_normals=True)
    gnd_pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.85, max_nn=60))
    gn = np.asarray(gnd_pcd.normals)
    gp = np.asarray(gnd_pcd.points)
    dots = gn @ up_laser
    gn = np.where(dots[:, None] < 0.0, -gn, gn)
    planar = (gn @ up_laser) >= 0.80
    if planar.sum() < 30:
        return make_pcd(pts_laser, voxel_size=0.05, with_normals=True)
    gp, gn = subsample_pts_norms(gp[planar], gn[planar], max_each, rng)

    str_pcd = make_pcd(pts_laser[ms], voxel_size=0.06, with_normals=False)
    if len(str_pcd.points) < 30:
        return make_pcd(pts_laser, voxel_size=0.05, with_normals=True)
    str_pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.35, max_nn=30))
    str_pcd.orient_normals_towards_camera_location(np.zeros(3))
    sp, sn = subsample_pts_norms(np.asarray(str_pcd.points), np.asarray(str_pcd.normals), max_each, rng)

    tgt = o3d.geometry.PointCloud()
    tgt.points = o3d.utility.Vector3dVector(np.vstack([gp, sp]))
    tgt.normals = o3d.utility.Vector3dVector(np.vstack([gn, sn]))
    return tgt


def build_balanced_source_pcd(pts_laser, T_bl, max_each=2500):
    """Build 50/50 ground-structure source cloud in scan's local base_footprint."""
    rng = np.random.RandomState(0)
    pts_b = apply(pts_laser, T_bl)
    r = np.linalg.norm(pts_laser, axis=1)

    mg = np.isfinite(pts_b).all(1) & (pts_b[:, 2] >= -0.45) & (pts_b[:, 2] <= 0.20) & (r >= 0.60) & (r <= 12.0)
    ms = np.isfinite(pts_b).all(1) & (pts_b[:, 2] >= 0.15) & (r >= 0.60) & (r <= 20.0)
    if mg.sum() < 50 or ms.sum() < 50:
        return make_pcd(pts_laser, voxel_size=0.05, with_normals=False)

    gp = np.asarray(make_pcd(pts_laser[mg], voxel_size=0.04, with_normals=False).points)
    sp = np.asarray(make_pcd(pts_laser[ms], voxel_size=0.06, with_normals=False).points)
    if len(gp) < 30 or len(sp) < 30:
        return make_pcd(pts_laser, voxel_size=0.05, with_normals=False)
    gp, _ = subsample_pts_norms(gp, None, max_each, rng)
    sp, _ = subsample_pts_norms(sp, None, max_each, rng)

    src = o3d.geometry.PointCloud()
    src.points = o3d.utility.Vector3dVector(np.vstack([gp, sp]))
    return src


def filter_range(xyz, rmin=0.60, rmax=20.0):
    rng = np.linalg.norm(xyz, axis=1)
    keep = np.isfinite(xyz).all(1) & (rng >= rmin) & (rng <= rmax)
    return xyz[keep]


def unpack_single_scans(bag_dir, rows, idx, T_bl, series, max_sample_step=12, max_dist_m=3.8, pcd_cache=None):
    """Collect and unpack contiguous 20Hz individual LiDAR scans around anchor idx."""
    rec_i = rows[idx]
    t_anc_i = int(rec_i['anchor_timestamp_ns'])
    pose_i_inv = np.linalg.inv(pose(series, t_anc_i))

    selected_js = [idx]
    for sign in (1, -1):
        last_t = t_anc_i
        last_p = pose(series, t_anc_i)
        for step in range(1, max_sample_step + 1):
            j = idx + sign * step
            if j < 0 or j >= len(rows):
                break
            rec_j = rows[j]
            t_j = int(rec_j['anchor_timestamp_ns'])
            if abs(t_j - last_t) / 1e9 > 2.0:
                break
            try:
                pose_j = pose(series, t_j)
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
            selected_js.append(j)
            last_t = t_j
            last_p = pose_j

    scans = []
    ego_removed = 0
    for j in selected_js:
        rec_j = rows[j]
        arr = cloud(bag_dir / rec_j['pointcloud'], cache=pcd_cache)
        t_src2anc = [np.asarray(m, dtype=np.float64) for m in rec_j['source_to_anchor_transforms']]
        for k in range(8):
            mk = arr['source_frame'] == k
            if not mk.any():
                continue
            sub = arr[mk]
            pts_anc_k = np.column_stack([sub['x'], sub['y'], sub['z']]).astype(np.float64)
            pts_raw_k = apply(pts_anc_k, np.linalg.inv(t_src2anc[k]))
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


def deskew_scan_with_local_odom(scan, T_bl, T_bl_inv, series):
    """Per-point axis-angle + linear deskew within a single 50ms scan using smooth odom velocity."""
    t_s = scan['t_start_ns']
    dt_ns = 50_000_000
    try:
        p0 = pose(series, t_s)
        p1 = pose(series, t_s + dt_ns)
        dP = np.linalg.inv(p0) @ p1
        step_m = float(np.linalg.norm(dP[:3, 3]))
        dyaw = float(abs(Rotation.from_matrix(dP[:3, :3]).as_euler('ZYX', degrees=True)[0]))
        if step_m >= 0.25 or dyaw >= 12.0:
            return scan['pts_raw']
        T_l_step = T_bl_inv @ dP @ T_bl
        rotvec = Rotation.from_matrix(T_l_step[:3, :3]).as_rotvec()
        trans = T_l_step[:3, 3]
        alpha = np.clip(scan['pt_time_s'] / 0.050, 0.0, 1.5)[:, None]
        return rodrigues_rotate(alpha * rotvec[None, :], scan['pts_raw']) + alpha * trans[None, :]
    except ValueError:
        return scan['pts_raw']


def solve_ct6dof_trajectory(scans, m_anc, T_bl, series, max_dist_m=3.8):
    """Pass 1: Solve smooth 20Hz 6DoF trajectory via Scan-to-LocalMap Point-to-Plane ICP."""
    T_bl_inv = np.linalg.inv(T_bl)
    t_anc_ns = scans[m_anc]['t_start_ns']
    pose_anc_inv = np.linalg.inv(pose(series, t_anc_ns))

    pts_anc_dsk = deskew_scan_with_local_odom(scans[m_anc], T_bl, T_bl_inv, series)
    submap_pts = [filter_range(pts_anc_dsk, 0.60, 20.0)]
    tgt_pcd = build_balanced_target_pcd(submap_pts[0], T_bl)

    if hasattr(O3D_REG, 'TukeyLoss'):
        est_fine = O3D_REG.TransformationEstimationPointToPlane(O3D_REG.TukeyLoss(k=0.06))
    else:
        est_fine = O3D_REG.TransformationEstimationPointToPlane()
    est_coarse = O3D_REG.TransformationEstimationPointToPlane()

    T_solved = {m_anc: np.eye(4, dtype=np.float64)}
    is_moving_knot = {m_anc: True}
    icp_stats = []

    last_acc_m = {'pos': m_anc, 'neg': m_anc}
    last_acc_T = {'pos': np.eye(4, dtype=np.float64), 'neg': np.eye(4, dtype=np.float64)}
    last_visited_t = {'pos': t_anc_ns, 'neg': t_anc_ns}
    consec_reject = {'pos': 0, 'neg': 0}
    active_dirs = {'pos': True, 'neg': True}

    max_offset = max(m_anc, len(scans) - 1 - m_anc)
    submap_adds = 0

    for d in range(1, max_offset + 1):
        for dir_key, m in (('pos', m_anc + d), ('neg', m_anc - d)):
            if not active_dirs[dir_key]:
                continue
            if m < 0 or m >= len(scans):
                active_dirs[dir_key] = False
                continue

            t_m = scans[m]['t_start_ns']
            if abs(t_m - last_visited_t[dir_key]) / 1e9 > 0.6:
                active_dirs[dir_key] = False
                continue
            last_visited_t[dir_key] = t_m

            try:
                pose_m = pose(series, t_m)
                pose_prev = pose(series, scans[last_acc_m[dir_key]]['t_start_ns'])
            except ValueError:
                active_dirs[dir_key] = False
                continue

            T_odom_step = np.linalg.inv(pose_prev) @ pose_m
            step_m = float(np.linalg.norm(T_odom_step[:3, 3]))
            dyaw = float(abs(Rotation.from_matrix(T_odom_step[:3, :3]).as_euler('ZYX', degrees=True)[0]))
            if step_m > 0.45 or dyaw > 25.0:
                active_dirs[dir_key] = False
                continue

            dist_anc = float(np.linalg.norm((pose_anc_inv @ pose_m)[:3, 3]))
            if dist_anc > max_dist_m:
                active_dirs[dir_key] = False
                continue

            if step_m < 0.015 and dyaw < 0.4:
                T_solved[m] = last_acc_T[dir_key]
                is_moving_knot[m] = False
                continue

            T_l_step = T_bl_inv @ T_odom_step @ T_bl
            T_l_init = last_acc_T[dir_key] @ T_l_step

            pts_m_dsk = deskew_scan_with_local_odom(scans[m], T_bl, T_bl_inv, series)
            src_pts = filter_range(pts_m_dsk, 0.60, 20.0)
            if len(src_pts) < 250:
                continue
            src_pcd = build_balanced_source_pcd(src_pts, T_bl)

            res1 = O3D_REG.registration_icp(
                src_pcd, tgt_pcd, 0.25, T_l_init, est_coarse,
                O3D_REG.ICPConvergenceCriteria(max_iteration=30),
            )
            res2 = O3D_REG.registration_icp(
                src_pcd, tgt_pcd, 0.10, res1.transformation, est_fine,
                O3D_REG.ICPConvergenceCriteria(max_iteration=35),
            )
            T_icp = np.asarray(res2.transformation, dtype=np.float64)
            eval_res = O3D_REG.evaluate_registration(src_pcd, tgt_pcd, 0.15, T_icp)

            dT = np.linalg.inv(T_l_init) @ T_icp
            corr_xy = float(np.hypot(dT[0, 3], dT[1, 3]))
            corr_z = float(abs(dT[2, 3]))
            corr_deg = float(np.degrees(Rotation.from_matrix(dT[:3, :3]).magnitude()))
            accepted = (
                eval_res.fitness >= 0.55
                and res2.inlier_rmse <= 0.060
                and corr_xy <= 0.25
                and corr_z <= 0.12
                and corr_deg <= 5.0
            )
            icp_stats.append(
                dict(
                    scan_idx=m,
                    sample_id=scans[m]['sample_id'],
                    k=scans[m]['k'],
                    dir=dir_key,
                    dt_s=round((t_m - t_anc_ns) / 1e9, 3),
                    dist_m=round(dist_anc, 2),
                    fitness_12cm=round(float(eval_res.fitness), 4),
                    rmse_8cm_m=round(float(res2.inlier_rmse), 4),
                    corr_xy_m=round(corr_xy, 4),
                    corr_z_m=round(corr_z, 4),
                    corr_deg=round(corr_deg, 2),
                    accepted=bool(accepted),
                )
            )
            if not accepted:
                consec_reject[dir_key] += 1
                if consec_reject[dir_key] >= 4:
                    active_dirs[dir_key] = False
                continue

            consec_reject[dir_key] = 0
            T_solved[m] = T_icp
            is_moving_knot[m] = True
            last_acc_m[dir_key] = m
            last_acc_T[dir_key] = T_icp

            submap_pts.append(apply(src_pts, T_icp))
            submap_adds += 1
            if submap_adds % 4 == 0 and len(submap_pts) > 4:
                merged = np.vstack(submap_pts)
                submap_pts = [np.asarray(make_pcd(merged, voxel_size=0.04, with_normals=False).points)]
            tgt_pcd = build_balanced_target_pcd(np.vstack(submap_pts), T_bl)

    return T_solved, is_moving_knot, icp_stats


def evaluate_stationary_fitness(scans, m_anc, keep_ms, T_solved, T_bl):
    """Evaluate 15cm registration fitness on stationary scans when icp_stats is empty."""
    tgt_pts = filter_range(scans[m_anc]['pts_raw'], 0.60, 20.0)
    tgt_pcd = build_balanced_target_pcd(tgt_pts, T_bl)
    others = [m for m in keep_ms if m != m_anc]
    if not others:
        src_pcd = build_balanced_source_pcd(tgt_pts, T_bl)
        ev = O3D_REG.evaluate_registration(src_pcd, tgt_pcd, 0.15, np.eye(4, dtype=np.float64))
        return round(float(ev.fitness), 4), round(float(ev.inlier_rmse), 4)
    fits = []
    rmses = []
    for m in others[:4]:
        s_pts = filter_range(scans[m]['pts_raw'], 0.60, 20.0)
        if len(s_pts) < 100:
            continue
        src_pcd = build_balanced_source_pcd(s_pts, T_bl)
        ev = O3D_REG.evaluate_registration(src_pcd, tgt_pcd, 0.15, T_solved[m])
        fits.append(float(ev.fitness))
        rmses.append(float(ev.inlier_rmse))
    if not fits:
        return 0.0, 0.0
    return round(float(np.mean(fits)), 4), round(float(np.mean(rmses)), 4)


def select_active_scans_v10(scans, T_solved, is_moving_knot, m_anc, min_scans=8, max_stationary_total=16):
    """V10 Fix 1: Keep moving knots; retain stationary knots up to max_stationary_total if < min_scans."""
    knot_ms = sorted(T_solved.keys())
    t_anc_ns = scans[m_anc]['t_start_ns']
    moving_ms = [m for m in knot_ms if is_moving_knot.get(m, False) or m == m_anc]
    n_active_v8 = len(moving_ms)
    used_stationary_fix = False
    if len(moving_ms) >= min_scans:
        keep_ms = moving_ms
    else:
        used_stationary_fix = True
        moving_set = set(moving_ms)
        stat_ms = [m for m in knot_ms if m not in moving_set]
        stat_ms.sort(key=lambda m: (abs(scans[m]['t_start_ns'] - t_anc_ns), m))
        need = max(0, max_stationary_total - len(moving_ms))
        keep_ms = sorted(moving_ms + stat_ms[:need])
    return knot_ms, keep_ms, n_active_v8, used_stationary_fix


def build_pcd8_anchor_fallback(bag_dir, rec, pcd_cache=None):
    """Build ego-filtered 8-scan anchor cloud directly from rec['pointcloud'] & source_to_anchor_transforms."""
    arr = cloud(bag_dir / rec['pointcloud'], cache=pcd_cache)
    t_src2anc = [np.asarray(m, dtype=np.float64) for m in rec['source_to_anchor_transforms']]
    pts_list = []
    scan_id_list = []
    for k in range(8):
        mk = arr['source_frame'] == k
        if not mk.any():
            continue
        sub = arr[mk]
        pts_anc_k = np.column_stack([sub['x'], sub['y'], sub['z']]).astype(np.float64)
        pts_raw_k = apply(pts_anc_k, np.linalg.inv(t_src2anc[k]))
        rng_raw = np.linalg.norm(pts_raw_k, axis=1)
        keep = np.isfinite(pts_raw_k).all(1) & (rng_raw >= 0.60) & (rng_raw <= 40.0)
        if not keep.any():
            continue
        pts_list.append(pts_anc_k[keep])
        scan_id_list.append(np.full(int(keep.sum()), k, dtype=np.int32))
    if not pts_list:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.int32), 0
    return np.vstack(pts_list), np.concatenate(scan_id_list), len(pts_list)


def _count_r1_occupied_cells(pts_laser, T_bl, level_i):
    if len(pts_laser) == 0:
        return 0
    v = plane_level(apply(pts_laser, T_bl) @ level_i.T)
    m = (
        np.isfinite(v).all(1)
        & (v[:, 0] >= ROI_X[0])
        & (v[:, 0] < ROI_X[1])
        & (v[:, 2] >= ROI_Z[0])
        & (v[:, 2] < ROI_Z[1])
    )
    if not m.any():
        return 0
    ix = np.floor((v[m, 0] - ROI_X[0]) / RES).astype(np.int32)
    iz = np.floor((v[m, 2] - ROI_Z[0]) / RES).astype(np.int32)
    return int(len(np.unique(iz * W_BEV + ix)))


def interpolate_t_img_from_anchor_ct6dof(
    knot_t_s, knot_R, knot_pos, rotvec_rel, t_anc_ns, t_img_ns, T_bl, series
):
    """V10 Fix 5b: Interpolate 6DoF T_img_from_anchor in base frame via CT-SLERP."""
    t_rel_img = float(t_img_ns - t_anc_ns) / 1e9
    if len(knot_t_s) >= 2 and (knot_t_s[0] - 0.06 <= t_rel_img <= knot_t_s[-1] + 0.06):
        seg = int(np.clip(np.searchsorted(knot_t_s, t_rel_img, side='right') - 1, 0, len(knot_t_s) - 2))
        dt_seg = max(float(knot_t_s[seg + 1] - knot_t_s[seg]), 1e-6)
        alpha = float(np.clip((t_rel_img - knot_t_s[seg]) / dt_seg, -1.2, 2.2))

        R_rel_step = Rotation.from_rotvec(alpha * rotvec_rel[seg]).as_matrix()
        R_l = knot_R[seg] @ R_rel_step
        t_l = (1.0 - alpha) * knot_pos[seg] + alpha * knot_pos[seg + 1]

        T_l_anc_from_img = np.eye(4, dtype=np.float64)
        T_l_anc_from_img[:3, :3] = R_l
        T_l_anc_from_img[:3, 3] = t_l

        T_b_anc_from_img = T_bl @ T_l_anc_from_img @ np.linalg.inv(T_bl)
        return np.linalg.inv(T_b_anc_from_img), 'ct6dof_slerp'

    T_odom = np.linalg.inv(pose(series, t_img_ns)) @ pose(series, t_anc_ns)
    return T_odom, 'odom_fallback'


def transform_points_ct6dof_v10(
    scans, T_solved, is_moving_knot, m_anc, T_bl, level_i, t_anc_ns, t_img_ns, series,
    bag_dir=None, rec=None, pcd_cache=None, min_scans=8, max_stationary_total=16
):
    """Pass 2 (V10): Transform every point at t_pt, retain stationary scans, track scan_ids, and SLERP T_img."""
    knot_ms, keep_ms, n_active_v8, used_stationary_fix = select_active_scans_v10(
        scans, T_solved, is_moving_knot, m_anc, min_scans=min_scans, max_stationary_total=max_stationary_total
    )

    if len(knot_ms) < 2:
        pts_ct = apply(scans[m_anc]['pts_raw'], T_solved[m_anc])
        scan_ids_ct = np.full(len(pts_ct), m_anc, dtype=np.int32)
        T_img_from_anchor = np.linalg.inv(pose(series, t_img_ns)) @ pose(series, t_anc_ns)
        t_img_src = 'odom_fallback'
        span_m = 0.0
    else:
        t_anc_scan_ns = scans[m_anc]['t_start_ns']
        knot_t_s = np.array([(scans[m]['t_start_ns'] - t_anc_scan_ns) / 1e9 for m in knot_ms], dtype=np.float64)
        knot_pos = np.array([T_solved[m][:3, 3] for m in knot_ms], dtype=np.float64)
        knot_R = np.array([T_solved[m][:3, :3] for m in knot_ms], dtype=np.float64)

        R_rel = np.einsum('kji,kjl->kil', knot_R[:-1], knot_R[1:])
        rotvec_rel = Rotation.from_matrix(R_rel).as_rotvec()

        pts_list = []
        t_pt_list = []
        sid_list = []
        for m in keep_ms:
            s = scans[m]
            pts_list.append(s['pts_raw'])
            t_pt_list.append((s['t_start_ns'] - t_anc_scan_ns) / 1e9 + s['pt_time_s'])
            sid_list.append(np.full(len(s['pts_raw']), m, dtype=np.int32))

        all_pts_raw = np.vstack(pts_list)
        all_t_pt_s = np.concatenate(t_pt_list)
        all_scan_ids = np.concatenate(sid_list)

        in_span = (all_t_pt_s >= knot_t_s[0] - 0.005) & (all_t_pt_s <= knot_t_s[-1] + 0.055)
        all_pts_raw = all_pts_raw[in_span]
        all_t_pt_s = all_t_pt_s[in_span]
        all_scan_ids = all_scan_ids[in_span]

        seg = np.clip(np.searchsorted(knot_t_s, all_t_pt_s, side='right') - 1, 0, len(knot_t_s) - 2)
        dt_seg = np.maximum(knot_t_s[seg + 1] - knot_t_s[seg], 1e-6)
        alpha = np.clip((all_t_pt_s - knot_t_s[seg]) / dt_seg, 0.0, 2.2)

        pos_pt = (1.0 - alpha[:, None]) * knot_pos[seg] + alpha[:, None] * knot_pos[seg + 1]
        pts_rel = rodrigues_rotate(alpha[:, None] * rotvec_rel[seg], all_pts_raw)
        pts_ct = np.einsum('nij,nj->ni', knot_R[seg], pts_rel) + pos_pt
        scan_ids_ct = all_scan_ids
        span_m = float(np.linalg.norm(knot_pos.max(axis=0) - knot_pos.min(axis=0)))

        T_img_from_anchor, t_img_src = interpolate_t_img_from_anchor_ct6dof(
            knot_t_s, knot_R, knot_pos, rotvec_rel, t_anc_ns, t_img_ns, T_bl, series
        )

    n_active_scans = len(keep_ms)
    used_pcd8_fallback = False
    if n_active_scans < min_scans and bag_dir is not None and rec is not None:
        pts_fb, sids_fb, n_fb = build_pcd8_anchor_fallback(bag_dir, rec, pcd_cache=pcd_cache)
        if n_fb >= min_scans:
            occ_ct = _count_r1_occupied_cells(pts_ct, T_bl, level_i)
            occ_fb = _count_r1_occupied_cells(pts_fb, T_bl, level_i)
            if occ_fb >= occ_ct or n_active_scans < min_scans:
                pts_ct = pts_fb
                scan_ids_ct = sids_fb
                n_active_scans = n_fb
                used_pcd8_fallback = True

    return dict(
        pts_aligned=pts_ct,
        pt_scan_ids=scan_ids_ct,
        n_knots=len(knot_ms),
        n_active_scans=int(n_active_scans),
        n_active_scans_v8=int(n_active_v8),
        keep_ms=keep_ms,
        span_m=round(span_m, 2),
        used_stationary_fix=bool(used_stationary_fix),
        used_pcd8_fallback=bool(used_pcd8_fallback),
        T_img_from_anchor=T_img_from_anchor,
        t_img_source=t_img_src,
    )


def sor_prefilter_roi(
    v_ct, scan_ids, pad_x=(-1.20, 1.20), pad_z=(0.90, 4.40),
    k_nn=6, std_ratio=2.5, y_weight=2.5
):
    """V10.1 Fix 4a: 7-band (0.5m) height-emphasized anisotropic 6-NN SOR with range-adaptive floor."""
    in_pad = (
        np.isfinite(v_ct).all(1)
        & (v_ct[:, 0] >= pad_x[0])
        & (v_ct[:, 0] < pad_x[1])
        & (v_ct[:, 2] >= pad_z[0])
        & (v_ct[:, 2] < pad_z[1])
    )
    v_pad = v_ct[in_pad]
    s_pad = scan_ids[in_pad]
    if len(v_pad) < 20:
        return v_pad, s_pad, 0

    z = v_pad[:, 2]
    z_edges = (0.90, 1.40, 1.90, 2.40, 2.90, 3.40, 3.90, 4.40)
    keep_mask = np.zeros(len(v_pad), dtype=bool)
    for z_lo, z_hi in zip(z_edges[:-1], z_edges[1:]):
        bmask = (z >= z_lo) & (z < z_hi)
        n_b = int(bmask.sum())
        if n_b == 0:
            continue
        if n_b < max(k_nn + 1, 20):
            keep_mask[bmask] = True
            continue
        pts_b = v_pad[bmask]
        pts_scaled = np.column_stack([pts_b[:, 0], y_weight * pts_b[:, 1], pts_b[:, 2]])
        dists, _ = cKDTree(pts_scaled).query(pts_scaled, k=k_nn + 1)
        d_mean = dists[:, 1:].mean(axis=1)
        z_mid = 0.5 * (z_lo + z_hi)
        min_thr_m = 0.020 + 0.016 * z_mid
        thr = max(float(np.mean(d_mean) + std_ratio * np.std(d_mean)), float(min_thr_m))
        b_idx = np.flatnonzero(bmask)
        keep_mask[b_idx[d_mean <= thr]] = True

    n_removed = int(len(v_pad) - keep_mask.sum())
    return v_pad[keep_mask], s_pad[keep_mask], n_removed


def extract_cell_ground_reps_v10(v, roi_x=ROI_X, roi_z=ROI_Z, res=RES):
    """Equal-weight 3cm x 3cm cell lower-surface representatives (including sparse lower-surface)."""
    nx = int(round((roi_x[1] - roi_x[0]) / res))
    nz = int(round((roi_z[1] - roi_z[0]) / res))
    m_roi = (
        np.isfinite(v).all(1)
        & (v[:, 0] >= roi_x[0])
        & (v[:, 0] < roi_x[1])
        & (v[:, 2] >= roi_z[0])
        & (v[:, 2] < roi_z[1])
    )
    pts = v[m_roi]
    if len(pts) < 100:
        raise ValueError('insufficient_roi_points_for_reps')

    y_med_all = float(np.median(pts[:, 1]))
    pts = pts[np.abs(pts[:, 1] - y_med_all) < 0.60]
    if len(pts) < 100:
        raise ValueError('insufficient_coarse_ground_points')

    ix = np.clip(np.floor((pts[:, 0] - roi_x[0]) / res).astype(int), 0, nx - 1)
    iz = np.clip(nz - 1 - np.floor((pts[:, 2] - roi_z[0]) / res).astype(int), 0, nz - 1)
    flat = iz * nx + ix

    order = np.argsort(flat)
    flat_s = flat[order]
    y_s = pts[order, 1]
    uniq_cells, start_idx, counts = np.unique(flat_s, return_index=True, return_counts=True)

    reps = np.empty((len(uniq_cells), 3), dtype=np.float64)
    for k, (cid, s_i, n_i) in enumerate(zip(uniq_cells, start_idx, counts)):
        yc = y_s[s_i:s_i + n_i]
        if n_i >= 5:
            # y_down points downward: larger y_down = lower ground surface
            p80 = float(np.percentile(yc, 80.0))
            yc_low = yc[yc >= p80 - 0.05]
            if len(yc_low) == 0:
                yc_low = yc
            y_rep = float(np.median(yc_low))
        elif n_i >= 2:
            ymax = float(np.max(yc))
            yc_low = yc[yc >= ymax - 0.04]
            y_rep = float(np.median(yc_low))
        else:
            y_rep = float(yc[0])
        rr = int(cid) // nx
        cc = int(cid) % nx
        reps[k, 0] = roi_x[0] + (cc + 0.5) * res
        reps[k, 1] = y_rep
        reps[k, 2] = roi_z[1] - (rr + 0.5) * res
    return reps


def fit_robust_road_plane_v10(
    v_sor, roi_x=ROI_X, roi_z=ROI_Z, res=RES, tau_m=0.025, lam_below=0.6, max_tilt_deg=12.0, n_iter=2000, seed=42
):
    """V10 Asymmetric Lower-Envelope MSAC dominant road-plane fit on Cand R1 (with wide-z fallback)."""
    try:
        reps = extract_cell_ground_reps_v10(v_sor, roi_x=roi_x, roi_z=roi_z, res=res)
        used_fallback_roi = False
    except ValueError:
        reps = extract_cell_ground_reps_v10(v_sor, roi_x=roi_x, roi_z=(0.90, roi_z[1]), res=res)
        used_fallback_roi = True

    if len(reps) < 150:
        try:
            reps_wide = extract_cell_ground_reps_v10(v_sor, roi_x=roi_x, roi_z=(0.90, roi_z[1]), res=res)
            if len(reps_wide) > len(reps):
                reps = reps_wide
                used_fallback_roi = True
        except ValueError:
            pass

    n_reps = len(reps)
    if n_reps < 50:
        raise ValueError('insufficient_cell_reps')

    max_slope = float(np.tan(np.radians(max_tilt_deg)))
    rng = np.random.RandomState(seed)
    rx, ry, rz = reps[:, 0], reps[:, 1], reps[:, 2]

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
            abc = np.linalg.solve(A3, ry[idx])
        except np.linalg.LinAlgError:
            continue

        a, b, c = float(abc[0]), float(abc[1]), float(abc[2])
        if np.hypot(a, b) > max_slope:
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
            score -= lam_below * float(np.sum(np.minimum((-d[below] - tau_m) / tau_m, 2.0)))
        if score > best_score:
            best_score = score
            best_abc = np.array([a, b, c], dtype=np.float64)

    if best_abc is None:
        raise ValueError('msac_no_valid_plane')

    abc = best_abc.copy()
    tau_used = float(tau_m)
    inl = None
    A_all = np.column_stack([rx, rz, np.ones(n_reps, dtype=np.float64)])
    for _ in range(3):
        nf = float(np.sqrt(abc[0] ** 2 + abc[1] ** 2 + 1.0))
        d = (abc[0] * rx + abc[1] * rz + abc[2] - ry) / nf
        inl = np.abs(d) < tau_used
        if int(inl.sum()) < 150:
            tau_used = 0.035
            inl = np.abs(d) < tau_used
        if int(inl.sum()) < 50:
            raise ValueError('insufficient_inlier_cells')
        abc_new = np.linalg.lstsq(A_all[inl], ry[inl], rcond=None)[0]
        if float(np.max(np.abs(abc_new - abc))) < 1e-9:
            abc = abc_new
            break
        abc = abc_new

    nf = float(np.sqrt(abc[0] ** 2 + abc[1] ** 2 + 1.0))
    d_final = (abc[0] * rx + abc[1] * rz + abc[2] - ry) / nf
    inl = np.abs(d_final) < tau_used
    tilt_deg = float(np.degrees(np.arctan(np.hypot(abc[0], abc[1]))))
    inlier_pct = 100.0 * float(inl.sum()) / float(n_reps)

    diag = dict(
        n_cell_reps=int(n_reps),
        n_inlier_cells=int(inl.sum()),
        inlier_cell_pct=round(inlier_pct, 1),
        tilt_deg=round(tilt_deg, 2),
        msac_score=round(best_score, 1),
        tau_cm=round(tau_used * 100.0, 2),
        lam_below=round(float(lam_below), 2),
        valid_hypotheses=int(valid_hypotheses),
        used_fallback_roi=bool(used_fallback_roi),
    )
    return abc, diag, reps, inl


def encode_80bins_with_overflow(gt_cm, valid_mask):
    """Encode elevation (cm) into 80 bins [-20, 20) cm @ 0.5 cm with edge overflow clamping."""
    bin_idx = np.full(gt_cm.shape, -1, dtype=np.int16)
    overflow_mask = valid_mask & (np.abs(gt_cm) >= OVERFLOW_CLAMP_CM)
    if valid_mask.any():
        clipped = np.clip(gt_cm[valid_mask], -19.999, 19.999)
        idx = 79 - np.floor((clipped - ELEV_MIN_CM) / ELEV_STEP_CM).astype(np.int16)
        bin_idx[valid_mask] = np.clip(idx, 0, NUM_BINS - 1)
    return bin_idx, overflow_mask


def decode_80bins(bin_idx):
    """Decode bin indices 0..79 back to bin center heights in cm."""
    return 19.75 - 0.5 * bin_idx.astype(np.float32)


def elevation_grid_v10(
    v_sor, scan_ids_sor, abc, roi_x=ROI_X, roi_z=ROI_Z, resolution=RES, threshold=0.50
):
    """V10 Anti-Floating Elevation Grid on Cand R1 (96x60 @ 3cm) with 50cm cap and overhang split."""
    nx = int(round((roi_x[1] - roi_x[0]) / resolution))
    nz = int(round((roi_z[1] - roi_z[0]) / resolution))
    nf = float(np.sqrt(abc[0] ** 2 + abc[1] ** 2 + 1.0))
    residual = (abc[0] * v_sor[:, 0] + abc[1] * v_sor[:, 2] + abc[2] - v_sor[:, 1]) / nf * 100.0

    in_xy = (
        np.isfinite(v_sor).all(1)
        & (v_sor[:, 0] >= roi_x[0])
        & (v_sor[:, 0] < roi_x[1])
        & (v_sor[:, 2] >= roi_z[0])
        & (v_sor[:, 2] < roi_z[1])
    )

    # Track tall (>0.50m) obstacles requiring >=2 points and >=2 scans
    obstacle_mask = np.zeros((nz, nx), dtype=bool)
    tall_mask = in_xy & (residual >= 100.0 * threshold) & (residual < 250.0)
    if tall_mask.any():
        pts_t = v_sor[tall_mask]
        s_t = scan_ids_sor[tall_mask]
        ix_t = np.floor((pts_t[:, 0] - roi_x[0]) / resolution).astype(int)
        iz_t = nz - 1 - np.floor((pts_t[:, 2] - roi_z[0]) / resolution).astype(int)
        flat_t = iz_t * nx + ix_t
        ord_t = np.argsort(flat_t)
        u_t, st_t, cnt_t = np.unique(flat_t[ord_t], return_index=True, return_counts=True)
        s_t_ord = s_t[ord_t]
        for cid, si, ni in zip(u_t, st_t, cnt_t):
            if ni >= 2 and len(np.unique(s_t_ord[si:si + ni])) >= 2:
                obstacle_mask[int(cid) // nx, int(cid) % nx] = True

    keep = in_xy & (np.abs(residual) < 100.0 * threshold)
    pts = v_sor[keep]
    res_k = residual[keep]
    s_k = scan_ids_sor[keep]

    gt = np.zeros((nz, nx), dtype=np.float32)
    count = np.zeros((nz, nx), dtype=np.int32)
    n_scans = np.zeros((nz, nx), dtype=np.int16)
    spread = np.full((nz, nx), np.nan, dtype=np.float32)
    overhang_mask = np.zeros((nz, nx), dtype=bool)
    # drop_reason codes: 0=kept/empty, 2=single_scan_high, 3=isolated_n1, 4=spike_2d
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

            # V10 Fix 5a: Overhang separation when vertical span > 8.0 cm
            if n_i >= 2 and float(hc.max() - hc.min()) > 8.0:
                overhang_mask[rr, cc] = True
                p15 = float(np.percentile(hc, 15.0))
                m_low = hc <= (p15 + 3.5)
                if m_low.any():
                    hc = hc[m_low]
                    sc = sc[m_low]

            # V10.1 Fix 2a: Density-aware lower-surface filtering
            m_len = len(hc)
            if m_len >= 5:
                p20 = float(np.percentile(hc, 20.0))
                m1 = hc <= (p20 + 4.0)
                if m1.any():
                    hc1, sc1 = hc[m1], sc[m1]
                else:
                    hc1, sc1 = hc, sc
                if len(hc1) >= 4:
                    med = float(np.median(hc1))
                    m2 = np.abs(hc1 - med) <= 4.0
                    if int(m2.sum()) >= 2:
                        hc_final, sc_final = hc1[m2], sc1[m2]
                    else:
                        hc_final, sc_final = hc1, sc1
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

    # V10.1 Fix 3: Neighborhood-aware multi-scan persistence for h > 3.0 cm
    valid = count > 0
    pers_candidates = np.argwhere(valid & (gt > 3.0) & (n_scans < 2))
    drop_1scan = np.zeros((nz, nx), dtype=bool)
    for rr, cc in pers_candidates:
        h_self = float(gt[rr, cc])
        r0_3, r1_3 = max(0, rr - 1), min(nz, rr + 2)
        c0_3, c1_3 = max(0, cc - 1), min(nx, cc + 2)
        sub_v3 = valid[r0_3:r1_3, c0_3:c1_3].copy()
        sub_h3 = gt[r0_3:r1_3, c0_3:c1_3]
        sub_v3[rr - r0_3, cc - c0_3] = False
        n_cons_3x3 = int((np.abs(sub_h3[sub_v3] - h_self) <= 2.5).sum()) if sub_v3.any() else 0

        union_scans = set()
        if n_cons_3x3 >= 2:
            r0_5, r1_5 = max(0, rr - 2), min(nz, rr + 3)
            c0_5, c1_5 = max(0, cc - 2), min(nx, cc + 3)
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

    # V10.1 Fix 2b: Ring-aware isolated n == 1 filter
    iso_candidates = np.argwhere(valid & (count == 1))
    drop_iso = np.zeros((nz, nx), dtype=bool)
    for rr, cc in iso_candidates:
        r0, r1 = max(0, rr - 1), min(nz, rr + 2)
        c0, c1 = max(0, cc - 1), min(nx, cc + 2)
        sub_v = valid[r0:r1, c0:c1].copy()
        sub_h = gt[r0:r1, c0:c1]
        sub_v[rr - r0, cc - c0] = False
        n_cons = int((np.abs(sub_h[sub_v] - gt[rr, cc]) <= 3.0).sum()) if sub_v.any() else 0
        req = 2 if abs(float(gt[rr, cc])) <= 2.5 else 3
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

    # V10.1 Fix 4b: Edge-preserving 2D local spike filter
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

    bin_idx, overflow_mask = encode_80bins_with_overflow(gt, valid)

    # Full-grid 3D centers (valid cells use gt height; invalid cells use h=0 on road plane)
    gx = roi_x[0] + (np.arange(nx, dtype=np.float64) + 0.5) * resolution
    gz = roi_z[1] - (np.arange(nz, dtype=np.float64) + 0.5) * resolution
    grid_x, grid_z = np.meshgrid(gx, gz)
    h_for_proj = np.where(valid, gt.astype(np.float64), 0.0)
    grid_y = abc[0] * grid_x + abc[1] * grid_z + abc[2] - (h_for_proj / 100.0) * nf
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


def elevation_grid_v9_on_r1(v_raw, abc, roi_x=ROI_X, roi_z=ROI_Z, resolution=RES, threshold=0.25):
    """Exact V9 light-static signed elevation grid evaluated on Cand R1 (pre-SOR) for diff comparison."""
    nx = int(round((roi_x[1] - roi_x[0]) / resolution))
    nz = int(round((roi_z[1] - roi_z[0]) / resolution))
    nf = float(np.sqrt(abc[0] ** 2 + abc[1] ** 2 + 1.0))
    residual = (abc[0] * v_raw[:, 0] + abc[1] * v_raw[:, 2] + abc[2] - v_raw[:, 1]) / nf * 100.0

    keep = (
        np.isfinite(v_raw).all(1)
        & (v_raw[:, 0] >= roi_x[0])
        & (v_raw[:, 0] < roi_x[1])
        & (v_raw[:, 2] >= roi_z[0])
        & (v_raw[:, 2] < roi_z[1])
        & (np.abs(residual) < 100.0 * threshold)
    )
    pts = v_raw[keep]
    res_k = residual[keep]

    gt = np.zeros((nz, nx), dtype=np.float32)
    count = np.zeros((nz, nx), dtype=np.int32)
    spread = np.full((nz, nx), np.nan, dtype=np.float32)

    if len(pts) > 0:
        ix = np.floor((pts[:, 0] - roi_x[0]) / resolution).astype(int)
        iz = nz - 1 - np.floor((pts[:, 2] - roi_z[0]) / resolution).astype(int)
        flat = iz * nx + ix

        order = np.argsort(flat)
        flat_s = flat[order]
        h_s = res_k[order]
        uniq_cells, start_idx, raw_counts = np.unique(flat_s, return_index=True, return_counts=True)

        for cid, s_i, n_i in zip(uniq_cells, start_idx, raw_counts):
            hc = h_s[s_i:s_i + n_i]
            if n_i >= 5:
                p20 = float(np.percentile(hc, 20.0))
                hc1 = hc[hc <= p20 + 5.0]
                if len(hc1) == 0:
                    hc1 = hc
                if len(hc1) >= 4:
                    med = float(np.median(hc1))
                    hc2 = hc1[np.abs(hc1 - med) <= 4.0]
                    hc_final = hc2 if len(hc2) >= 2 else hc1
                else:
                    hc_final = hc1
            else:
                hc_final = hc

            rr = int(cid) // nx
            cc = int(cid) % nx
            gt[rr, cc] = float(np.mean(hc_final))
            count[rr, cc] = int(len(hc_final))
            if len(hc_final) >= 2:
                spread[rr, cc] = float(np.std(hc_final))

    mask = count > 0
    gx = roi_x[0] + (np.arange(nx, dtype=np.float64) + 0.5) * resolution
    gz = roi_z[1] - (np.arange(nz, dtype=np.float64) + 0.5) * resolution
    grid_x, grid_z = np.meshgrid(gx, gz)
    h_for_proj = np.where(mask, gt.astype(np.float64), 0.0)
    grid_y = abc[0] * grid_x + abc[1] * grid_z + abc[2] - (h_for_proj / 100.0) * nf
    all_centers = np.column_stack([grid_x.ravel(), grid_y.ravel(), grid_z.ravel()])

    return dict(
        gt_cm=gt,
        valid_mask=mask,
        count=count,
        spread_cm=spread,
        all_centers_v=all_centers,
    )


def compute_v9_vs_v10_diff(v9_res, v10_res):
    """Build categorical V9 vs V10 diff map (96x60).

    Codes:
      0: both invalid
      1: kept in both (|diff| <= 1.5 cm)
      2: removed by SOR (not present in V10 after SOR)
      3: removed by multi-scan persistence (h > 3cm, n_scans < 2)
      4: removed by isolated n==1 check
      5: removed by 2D local spike filter
      6: lowered > 1.5 cm (overhang split or sparse lower-surface trim)
      7: newly captured high relief (25..50 cm) or raised > 1.5 cm
    """
    m9 = v9_res['valid_mask']
    m10 = v10_res['valid_mask']
    gt9 = v9_res['gt_cm']
    gt10 = v10_res['gt_cm']
    dr = v10_res['drop_reason']

    diff = np.zeros(m9.shape, dtype=np.uint8)
    both = m9 & m10
    diff[both] = 1
    diff[both & ((gt9 - gt10) > 1.5)] = 6
    diff[both & ((gt10 - gt9) > 1.5)] = 7
    diff[(~m9) & m10] = 7

    removed = m9 & (~m10)
    diff[removed & (dr == 0)] = 2
    diff[removed & (dr == 2)] = 3
    diff[removed & (dr == 3)] = 4
    diff[removed & (dr == 4)] = 5
    return diff


def compute_grid_visibility(all_centers_v, level_i, T_opt_base_cal, T_img_from_anchor, K_cal, D_cal):
    """Project (H_bev*W_bev, 3) RoadBEV centers to image uv and compute crop + full vis masks."""
    centers_base = to_leveled_base(all_centers_v) @ level_i
    centers_cam = apply(centers_base, T_opt_base_cal @ T_img_from_anchor)
    uv_crop, vis_crop = project_cam(centers_cam, K_cal, D_cal, v_min=float(CROP_V_MIN), v_max=float(IMG_H))
    _, vis_full = project_cam(centers_cam, K_cal, D_cal, v_min=0.0, v_max=float(IMG_H))
    return (
        uv_crop.reshape(H_BEV, W_BEV, 2),
        vis_crop.reshape(H_BEV, W_BEV),
        vis_full.reshape(H_BEV, W_BEV),
    )


def roi_corridor_uv_r1(abc, level_i, T_opt_base_cal, T_img_from_anchor, K_cal, D_cal):
    """Project Cand R1 perimeter [-0.90, 0.90) x [1.20, 4.08) on plane abc into full 640x480 image."""
    z_rail = np.linspace(ROI_Z[0], ROI_Z[1], 32)
    x_edge = np.linspace(ROI_X[0], ROI_X[1], 24)
    seg_x = np.concatenate([np.full_like(z_rail, ROI_X[0]), x_edge, np.full_like(z_rail, ROI_X[1]), x_edge[::-1]])
    seg_z = np.concatenate([z_rail, np.full_like(x_edge, ROI_Z[1]), z_rail[::-1], np.full_like(x_edge, ROI_Z[0])])
    seg_y = abc[0] * seg_x + abc[1] * seg_z + abc[2]
    poly_v = np.column_stack([seg_x, seg_y, seg_z])
    poly_b = to_leveled_base(poly_v) @ level_i
    poly_c = apply(poly_b, T_opt_base_cal @ T_img_from_anchor)
    uv, _ = project_cam(poly_c, K_cal, D_cal, v_min=0.0, v_max=float(IMG_H))
    ok = np.isfinite(uv).all(1) & (poly_c[:, 2] > 0.1)
    return uv, ok


def row_profile_band_r1(gt, mask):
    nz, nx = gt.shape
    z_m = ROI_Z[1] - (np.arange(nz) + 0.5) * RES
    p10 = np.full(nz, np.nan, dtype=np.float64)
    med = np.full(nz, np.nan, dtype=np.float64)
    p90 = np.full(nz, np.nan, dtype=np.float64)
    p95 = np.full(nz, np.nan, dtype=np.float64)
    cov = 100.0 * mask.sum(axis=1) / float(nx)
    for iz in range(nz):
        mr = mask[iz]
        if mr.sum() >= 3:
            p10[iz], med[iz], p90[iz], p95[iz] = np.percentile(gt[iz, mr], [10.0, 50.0, 90.0, 95.0])
    return z_m, p10, med, p90, p95, cov


def run_v10_sample(
    bag_dir, rec, rows, idx, T_bl, series, K_cal, D_cal, T_opt_base_cal,
    pcd_cache=None, include_v9_comparison=True
):
    """Run full V10 GT (and optional V9-on-R1 comparison) pipeline on one sample."""
    t_anchor = int(rec['anchor_timestamp_ns'])
    t_img = int(rec['image_header_timestamp_ns'])
    level_i = imu_level_matrix(bag_dir, rec)

    scans, m_anc, ego_rm = unpack_single_scans(
        bag_dir, rows, idx, T_bl, series, pcd_cache=pcd_cache
    )
    T_solved, is_moving_knot, icp_stats = solve_ct6dof_trajectory(scans, m_anc, T_bl, series)

    ct_res = transform_points_ct6dof_v10(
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
        mean_fit, mean_rmse = evaluate_stationary_fitness(scans, m_anc, ct_res['keep_ms'], T_solved, T_bl)
        icp_accept_rate = 1.0 if mean_fit >= 0.75 else 0.0

    base_ct = apply(pts_aligned, T_bl)
    v_ct = plane_level(base_ct @ level_i.T)

    v_sor, scan_ids_sor, n_sor_removed = sor_prefilter_roi(v_ct, pt_scan_ids)
    abc_v10, pdiag, _, _ = fit_robust_road_plane_v10(v_sor)

    v10_res = elevation_grid_v10(v_sor, scan_ids_sor, abc_v10)
    uv_v10, vis_v10, vis_v10_full = compute_grid_visibility(
        v10_res['all_centers_v'], level_i, T_opt_base_cal, T_img_from_anchor, K_cal, D_cal
    )

    if include_v9_comparison:
        v9_res = elevation_grid_v9_on_r1(v_ct, abc_v10)
        diff_map = compute_v9_vs_v10_diff(v9_res, v10_res)
        uv_v9, vis_v9, _ = compute_grid_visibility(
            v9_res['all_centers_v'], level_i, T_opt_base_cal, T_img_from_anchor, K_cal, D_cal
        )
    else:
        v9_res = None
        diff_map = None
        uv_v9 = None
        vis_v9 = None

    # Extract padded aligned ground points for cheap future re-gridding
    nf = float(np.sqrt(abc_v10[0] ** 2 + abc_v10[1] ** 2 + 1.0))
    res_sor = (abc_v10[0] * v_sor[:, 0] + abc_v10[1] * v_sor[:, 2] + abc_v10[2] - v_sor[:, 1]) / nf * 100.0
    m_save = (
        (v_sor[:, 0] >= -1.20)
        & (v_sor[:, 0] < 1.20)
        & (v_sor[:, 2] >= 0.90)
        & (v_sor[:, 2] < 4.40)
        & (np.abs(res_sor) < 60.0)
    )

    return dict(
        v10=v10_res,
        v9=v9_res,
        diff_map=diff_map,
        plane_abc=abc_v10,
        plane_diag=pdiag,
        level_i=level_i,
        T_img_from_anchor=T_img_from_anchor,
        t_img_source=ct_res['t_img_source'],
        uv_v10=uv_v10,
        vis_v10=vis_v10,
        vis_v10_full=vis_v10_full,
        uv_v9=uv_v9,
        vis_v9=vis_v9,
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
            pts_v=v_sor[m_save].astype(np.float32),
            scan_ids=scan_ids_sor[m_save].astype(np.int16),
            plane_abc=abc_v10.astype(np.float64),
        ),
    )
