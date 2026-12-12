"""ROS1 Noetic onboard node for ProTrav (pure TRT FP16 + NumPy Copula + odom rolling memory)."""
import json
import math
from pathlib import Path
import resource
import sys
import time

import numpy as np

PKG_DIR = Path(__file__).resolve().parent
if str(PKG_DIR.parent.parent) not in sys.path:
    sys.path.insert(0, str(PKG_DIR.parent.parent))

from protrav_ros.ros1_deploy.numpy_traversability import (  # noqa: E402
    GaussianCopulaNumpy,
    aggregate_cost_numpy,
    compute_cost_numpy,
    compute_geometry_numpy,
    propagate_gaussian_moments_copula,
)
from protrav_ros.ros1_deploy.rolling_map import (  # noqa: E402
    RollingElevationMap,
    to_grid_map_array,
    to_occupancy_grid_array,
)
from protrav_ros.ros1_deploy.trt_infer import (  # noqa: E402
    MockTorchScriptBackend,
    TensorRTProTravEngine,
    crop_and_normalize_bgr,
)


class ProTravPipeline:
    """Framework-agnostic pipeline core (testable without ROS1 master, wired directly into rospy)."""

    def __init__(self, bundle_dir: str, backend: str = 'trt', mode: str = 'copula_cvar', num_samples: int = 16):
        bdir = Path(bundle_dir)
        meta = json.loads((bdir / 'orin_bundle_meta.json').read_text(encoding='utf-8'))
        self.meta = meta
        self.mode = mode.lower()
        self.num_samples = int(num_samples)
        self.temperature = float(meta['T_scalar'])
        self.p_ovf_thresh = float(meta.get('p_ovf_thresh', 0.50))
        self.p_tail_thresh = meta.get('p_tail15_thresh', None)
        self.h_clr_cm = float(meta.get('h_clr_cm', 2.5))
        self.theta_max_deg = float(meta.get('theta_max_deg', 15.0))
        self.r_max_cm = float(meta.get('r_max_cm', 1.2))
        self.alpha = float(meta.get('cvar_alpha', 0.125))
        self.beta = float(meta.get('ucb_beta', 1.0))

        self.copula = GaussianCopulaNumpy(
            h_bev=int(meta['H_bev']),
            w_bev=int(meta['W_bev']),
            ell_z_cells=float(meta['ell_z_cells']),
            ell_x_cells=float(meta['ell_x_cells']),
        )
        if (bdir / 'Lz.npy').exists() and (bdir / 'Lx.npy').exists():
            self.copula.lz = np.load(bdir / 'Lz.npy').astype(np.float32)
            self.copula.lx = np.load(bdir / 'Lx.npy').astype(np.float32)

        self.rolling = RollingElevationMap(size_m=5.01, res_m=float(meta.get('res_m', 0.03)))
        self.rng = np.random.default_rng(307)
        self.last_pose = None
        self.last_stamp = None

        if backend == 'trt':
            engine_path = bdir / meta.get('trt_engine_name', 'protrav_ef_elev_fp16.engine')
            self.engine = TensorRTProTravEngine(str(engine_path))
        elif backend == 'torchscript':
            ts_path = bdir / meta.get('torchscript_name', 'protrav_ef_elev_256x640_ts.pt')
            self.engine = MockTorchScriptBackend(str(ts_path), device='cuda:0')
        else:
            self.engine = None

        # Precompute camera geometric FOV mask (z >= 1.47 m) for clean rolling-map fusion
        gz = 4.08 - (np.arange(int(meta['H_bev']), dtype=np.float32) + 0.5) * 0.03
        self.obs_mask = np.repeat((gz >= 1.47)[:, None], int(meta['W_bev']), axis=1)

    def _softmax_calibrated(self, logits_khw: np.ndarray) -> np.ndarray:
        z = logits_khw.astype(np.float32) / self.temperature
        z -= np.max(z, axis=0, keepdims=True)
        e = np.exp(z)
        return e / np.sum(e, axis=0, keepdims=True)

    def _check_odom_glitch(self, x: float, y: float, yaw: float, stamp_s: float) -> bool:
        if self.last_pose is None or self.last_stamp is None:
            return False
        ds = math.hypot(x - self.last_pose[0], y - self.last_pose[1])
        dyaw = abs(math.degrees(math.atan2(math.sin(yaw - self.last_pose[2]), math.cos(yaw - self.last_pose[2]))))
        dt = max(stamp_s - self.last_stamp, 1e-3)
        return (ds > 0.45) or (dyaw > 25.0) or ((ds / dt) > 2.2) or ((dyaw / dt) > 90.0)

    def process_frame(self, bgr_480x640: np.ndarray, ego_pose_xyyaw=None, stamp_s: float = None) -> dict:
        t0 = time.perf_counter()
        x_in = crop_and_normalize_bgr(bgr_480x640, crop_v_min=int(self.meta.get('crop_v_min', 224)))
        out = self.engine.infer(x_in)
        t_infer = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        mu = out['mu']
        sigma = out['sigma']
        p_ovf = out['p_ovf']
        p_tail15 = out['p_tail15']

        ovf_gate = p_ovf > self.p_ovf_thresh
        if self.p_tail_thresh is not None:
            ovf_gate = ovf_gate | (p_tail15 > float(self.p_tail_thresh))

        if self.mode == 'det':
            step, slope, rough = compute_geometry_numpy(mu)
            cost, lethal = compute_cost_numpy(
                step, slope, rough, self.h_clr_cm, self.theta_max_deg, self.r_max_cm, ovf_lethal_mask=ovf_gate
            )
            p_lethal = lethal.astype(np.float32)
        else:
            probs = self._softmax_calibrated(out['logits'])
            y_s = self.copula.sample_elevations(probs, num_samples=self.num_samples, rng=self.rng, antithetic=True)
            step_s, slope_s, rough_s = compute_geometry_numpy(y_s)
            j_s, _ = compute_cost_numpy(
                step_s, slope_s, rough_s, self.h_clr_cm, self.theta_max_deg, self.r_max_cm,
                ovf_lethal_mask=np.broadcast_to(ovf_gate[None, :, :], step_s.shape),
            )
            rmode = 'ucb' if 'ucb' in self.mode else 'cvar'
            agg = aggregate_cost_numpy(j_s, mode=rmode, alpha=self.alpha, beta=self.beta)
            cost = agg['cost']
            p_lethal = agg['p_lethal']
        t_prop = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        bz_cov = 0.0
        if ego_pose_xyyaw is not None and stamp_s is not None:
            ex, ey, eyaw = ego_pose_xyyaw
            if self._check_odom_glitch(ex, ey, eyaw, stamp_s):
                self.rolling.reset()
            self.rolling.update(ex, ey, eyaw, mu, sigma, p_ovf_bev=p_ovf, p_tail_bev=p_tail15, obs_mask=self.obs_mask, stamp_s=stamp_s)
            self.last_pose = (ex, ey, eyaw)
            self.last_stamp = stamp_s
            bz = self.rolling.extract_egocentric(ex, ey, eyaw, roi_x=(-0.90, 0.90), roi_z=(0.20, 1.47), res_m=0.03)
            bz_cov = float(np.mean(bz['valid']))

        occ_arr = to_occupancy_grid_array(cost)
        gm_arr = to_grid_map_array(cost)
        t_map = (time.perf_counter() - t2) * 1000.0
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

        return {
            'cost': cost,
            'p_lethal': p_lethal,
            'occ_grid': occ_arr,
            'grid_map': gm_arr,
            'timing_ms': {'infer': t_infer, 'propagate': t_prop, 'ros_map': t_map, 'total': t_infer + t_prop + t_map},
            'rss_mb': rss_mb,
            'blindzone_cov': bz_cov,
        }


def run_ros1_node():
    import rospy
    from nav_msgs.msg import OccupancyGrid, Odometry
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    from grid_map_msgs.msg import GridMap
    from std_msgs.msg import Float32MultiArray, MultiArrayDimension

    rospy.init_node('protrav_ros1_node', anonymous=False)
    bundle_dir = rospy.get_param('~bundle_dir', '/opt/protrav/phase3_orin_bundle')
    backend = rospy.get_param('~backend', 'trt')
    mode = rospy.get_param('~mode', 'copula_cvar')
    num_samples = int(rospy.get_param('~num_samples', 16))
    frame_id = rospy.get_param('~base_frame', 'base_footprint')

    pipe = ProTravPipeline(bundle_dir=bundle_dir, backend=backend, mode=mode, num_samples=num_samples)
    pub_occ = rospy.Publisher('/protrav/costmap', OccupancyGrid, queue_size=1)
    pub_gm = rospy.Publisher('/protrav/grid_map', GridMap, queue_size=1)
    pub_diag = rospy.Publisher('/protrav/diagnostics', String, queue_size=5)

    latest_odom = {'pose': None, 'stamp': None}

    def odom_cb(msg: Odometry):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = 2.0 * math.atan2(q.z, q.w)
        latest_odom['pose'] = (float(p.x), float(p.y), yaw)
        latest_odom['stamp'] = msg.header.stamp.to_sec()

    def img_cb(msg: Image):
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
        if msg.encoding.lower().startswith('rgb'):
            arr = arr[:, :, ::-1]
        res = pipe.process_frame(arr, latest_odom['pose'], latest_odom['stamp'])

        occ = OccupancyGrid()
        occ.header.stamp = msg.header.stamp
        occ.header.frame_id = frame_id
        occ.info.resolution = 0.03
        occ.info.width = 96
        occ.info.height = 60
        occ.info.origin.position.x = 1.20
        occ.info.origin.position.y = -0.90
        occ.info.origin.position.z = 0.0
        occ.info.origin.orientation.w = 1.0
        occ.data = res['occ_grid'].ravel().tolist()
        pub_occ.publish(occ)

        gm = GridMap()
        gm.info.header.stamp = msg.header.stamp
        gm.info.header.frame_id = frame_id
        gm.info.resolution = 0.03
        gm.info.length_x = 2.88
        gm.info.length_y = 1.80
        gm.info.pose.position.x = 2.64
        gm.info.pose.position.y = 0.0
        gm.info.pose.orientation.w = 1.0
        gm.layers = ['traversability', 'p_lethal']

        for mat in (res['cost'], res['p_lethal']):
            m = Float32MultiArray()
            d0 = MultiArrayDimension(label='column_index', size=60, stride=96 * 60)
            d1 = MultiArrayDimension(label='row_index', size=96, stride=96)
            m.layout.dim = [d0, d1]
            m.data = to_grid_map_array(mat).tolist()
            gm.data.append(m)
        pub_gm.publish(gm)

        pub_diag.publish(String(data=json.dumps({'mode': mode, 'rss_mb': round(res['rss_mb'], 1), **res['timing_ms']})))

    rospy.Subscriber('/odom', Odometry, odom_cb, queue_size=10)
    rospy.Subscriber('/camera/color/image_raw', Image, img_cb, queue_size=1, buff_size=2**23)
    rospy.loginfo('ProTrav ROS1 TRT node initialized (%s, mode=%s, M=%d)', backend, mode, num_samples)
    rospy.spin()


if __name__ == '__main__':
    run_ros1_node()
