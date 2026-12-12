"""Pure-NumPy odom-frame rolling elevation memory & ROS1 OccupancyGrid/GridMap converters (zero PyTorch)."""
import math
from typing import Dict, Optional, Tuple

import numpy as np


def to_occupancy_grid_array(
    cost_hw: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Convert BEV cost [H_bev, W_bev] (0..1) to ROS1 nav_msgs/OccupancyGrid int8 array [W_bev, H_bev].

    Matches PROJECT_RULES.md §7:
      occ = np.flip(C, (0, 1)).T, width = H_bev = 96 (+X), height = W_bev = 60 (+Y),
      origin = (1.20, -0.90, 0). Values: 0..100 (lethal=100, unknown=-1).
    """
    c = np.clip(np.asarray(cost_hw, dtype=np.float32), 0.0, 1.0)
    scaled = np.rint(c * 100.0).astype(np.int16)
    scaled = np.where(c >= 1.0 - 1e-4, 100, scaled)
    if valid_mask is not None:
        scaled = np.where(np.asarray(valid_mask, dtype=bool), scaled, -1)
    occ = np.flip(scaled, (0, 1)).T
    return occ.astype(np.int8)


def to_grid_map_array(cost_hw: np.ndarray) -> np.ndarray:
    """Convert BEV cost [H_bev, W_bev] to ROS1 grid_map_msgs/GridMap column-major float32 vector.

    Matches PROJECT_RULES.md §7: no flip, C.flatten(order='F'), length=(2.88, 1.80), position=(2.64, 0.0).
    """
    return np.asarray(cost_hw, dtype=np.float32).flatten(order='F')


class RollingElevationMap:
    """Odometry-anchored 5m x 5m @ 3cm rolling Bayesian elevation grid for blind-zone [0.20, 1.47)m memory."""

    def __init__(
        self,
        size_m: float = 5.01,
        res_m: float = 0.03,
        q_dist_cm2_per_m: float = 0.35,
        q_time_cm2_per_s: float = 0.08,
        max_var_cm2: float = 25.0,
        min_var_cm2: float = 0.09,
    ):
        self.res_m = float(res_m)
        self.n_cells = int(round(float(size_m) / self.res_m))
        if self.n_cells % 2 == 0:
            self.n_cells += 1
        self.size_m = self.n_cells * self.res_m
        self.q_dist = float(q_dist_cm2_per_m)
        self.q_time = float(q_time_cm2_per_s)
        self.max_var = float(max_var_cm2)
        self.min_var = float(min_var_cm2)

        self.initialized = False
        self.origin_x = 0.0  # world odom coordinate of cell (0, 0) center
        self.origin_y = 0.0
        self.last_x = 0.0
        self.last_y = 0.0
        self.last_stamp = None

        shape = (self.n_cells, self.n_cells)
        self.mu = np.zeros(shape, dtype=np.float32)
        self.var = np.full(shape, np.inf, dtype=np.float32)
        self.p_ovf = np.zeros(shape, dtype=np.float32)
        self.p_tail = np.zeros(shape, dtype=np.float32)
        self.valid = np.zeros(shape, dtype=bool)

    def reset(self):
        self.initialized = False
        self.last_stamp = None
        self.mu.fill(0.0)
        self.var.fill(np.inf)
        self.p_ovf.fill(0.0)
        self.p_tail.fill(0.0)
        self.valid.fill(False)

    def _recenter(self, ego_x: float, ego_y: float):
        """Shift rolling grid by integer cells so robot stays near grid center without resampling blur."""
        half = 0.5 * (self.n_cells - 1) * self.res_m
        desired_ox = ego_x - half
        desired_oy = ego_y - half

        if not self.initialized:
            self.origin_x = desired_ox
            self.origin_y = desired_oy
            self.initialized = True
            return

        shift_x = int(round((desired_ox - self.origin_x) / self.res_m))
        shift_y = int(round((desired_oy - self.origin_y) / self.res_m))
        if shift_x == 0 and shift_y == 0:
            return

        if abs(shift_x) >= self.n_cells or abs(shift_y) >= self.n_cells:
            self.reset()
            self.origin_x = desired_ox
            self.origin_y = desired_oy
            self.initialized = True
            return

        self.origin_x += shift_x * self.res_m
        self.origin_y += shift_y * self.res_m

        def _shift_arr(arr: np.ndarray, fill_val):
            out = np.full_like(arr, fill_val)
            src_x0 = max(0, shift_x)
            src_x1 = min(self.n_cells, self.n_cells + shift_x)
            dst_x0 = max(0, -shift_x)
            dst_x1 = dst_x0 + (src_x1 - src_x0)

            src_y0 = max(0, shift_y)
            src_y1 = min(self.n_cells, self.n_cells + shift_y)
            dst_y0 = max(0, -shift_y)
            dst_y1 = dst_y0 + (src_y1 - src_y0)

            if src_x1 > src_x0 and src_y1 > src_y0:
                out[dst_x0:dst_x1, dst_y0:dst_y1] = arr[src_x0:src_x1, src_y0:src_y1]
            return out

        self.mu = _shift_arr(self.mu, 0.0)
        self.var = _shift_arr(self.var, np.inf)
        self.p_ovf = _shift_arr(self.p_ovf, 0.0)
        self.p_tail = _shift_arr(self.p_tail, 0.0)
        self.valid = _shift_arr(self.valid, False)

    def inflate_motion(self, ego_x: float, ego_y: float, stamp_s: Optional[float] = None):
        if not self.initialized:
            return
        ds = math.hypot(ego_x - self.last_x, ego_y - self.last_y)
        dt = max(0.0, float(stamp_s) - float(self.last_stamp)) if (stamp_s is not None and self.last_stamp is not None) else 0.0
        dv = self.q_dist * ds + self.q_time * dt
        if dv > 0.0:
            self.var[self.valid] = np.minimum(self.var[self.valid] + dv, self.max_var)

    def update(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        mu_bev: np.ndarray,
        sigma_bev: np.ndarray,
        p_ovf_bev: Optional[np.ndarray] = None,
        p_tail_bev: Optional[np.ndarray] = None,
        obs_mask: Optional[np.ndarray] = None,
        roi_x: Tuple[float, float] = (-0.90, 0.90),
        roi_z: Tuple[float, float] = (1.20, 4.08),
        stamp_s: Optional[float] = None,
    ):
        """Fuse new single-frame BEV predictions into the odom rolling grid via precision weighting."""
        if self.initialized:
            self.inflate_motion(ego_x, ego_y, stamp_s=stamp_s)
        self._recenter(ego_x, ego_y)
        self.last_x = float(ego_x)
        self.last_y = float(ego_y)
        if stamp_s is not None:
            self.last_stamp = float(stamp_s)

        h_bev, w_bev = mu_bev.shape
        # Inverse-map rolling grid cell centers into current base_footprint frame:
        # X_base = z_bev, Y_base = -x_bev
        gx = self.origin_x + np.arange(self.n_cells, dtype=np.float64) * self.res_m
        gy = self.origin_y + np.arange(self.n_cells, dtype=np.float64) * self.res_m
        wx, wy = np.meshgrid(gx, gy, indexing='ij')

        dx = wx - float(ego_x)
        dy = wy - float(ego_y)
        c = math.cos(float(ego_yaw))
        s = math.sin(float(ego_yaw))
        x_base = c * dx + s * dy   # z_bev
        y_base = -s * dx + c * dy  # -x_bev
        z_bev = x_base
        x_bev = -y_base

        col = np.floor((x_bev - float(roi_x[0])) / self.res_m).astype(np.int64)
        row = np.floor((float(roi_z[1]) - z_bev) / self.res_m).astype(np.int64)
        in_fov = (col >= 0) & (col < w_bev) & (row >= 0) & (row < h_bev)
        if not np.any(in_fov):
            return

        r_idx = row[in_fov]
        c_idx = col[in_fov]
        if obs_mask is not None:
            m_obs = np.asarray(obs_mask, dtype=bool)[r_idx, c_idx]
            if not np.any(m_obs):
                return
            fov_pos = np.argwhere(in_fov)[m_obs]
            gx_i, gy_i = fov_pos[:, 0], fov_pos[:, 1]
            r_idx = r_idx[m_obs]
            c_idx = c_idx[m_obs]
        else:
            gx_i, gy_i = np.where(in_fov)

        mu_new = np.asarray(mu_bev, dtype=np.float32)[r_idx, c_idx]
        sig_new = np.asarray(sigma_bev, dtype=np.float32)[r_idx, c_idx]
        var_new = np.maximum(sig_new * sig_new, self.min_var)

        tau_old = np.where(self.valid[gx_i, gy_i], 1.0 / np.maximum(self.var[gx_i, gy_i], self.min_var), 0.0)
        tau_obs = 1.0 / var_new
        tau_sum = tau_old + tau_obs

        self.mu[gx_i, gy_i] = (tau_old * self.mu[gx_i, gy_i] + tau_obs * mu_new) / tau_sum
        self.var[gx_i, gy_i] = np.maximum(1.0 / tau_sum, self.min_var)
        self.valid[gx_i, gy_i] = True

        w_obs = tau_obs / tau_sum
        if p_ovf_bev is not None:
            povf_new = np.asarray(p_ovf_bev, dtype=np.float32)[r_idx, c_idx]
            self.p_ovf[gx_i, gy_i] = np.where(tau_old > 0.0, (1.0 - w_obs) * self.p_ovf[gx_i, gy_i] + w_obs * povf_new, povf_new)
        if p_tail_bev is not None:
            ptail_new = np.asarray(p_tail_bev, dtype=np.float32)[r_idx, c_idx]
            self.p_tail[gx_i, gy_i] = np.where(tau_old > 0.0, (1.0 - w_obs) * self.p_tail[gx_i, gy_i] + w_obs * ptail_new, ptail_new)

    def extract_egocentric(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        roi_x: Tuple[float, float] = (-0.90, 0.90),
        roi_z: Tuple[float, float] = (0.20, 4.08),
        res_m: float = 0.03,
    ) -> Dict[str, np.ndarray]:
        """Sample egocentric BEV grid [H_out, W_out] from the rolling odom map (includes blind zone!)."""
        w_out = int(round((float(roi_x[1]) - float(roi_x[0])) / float(res_m)))
        h_out = int(round((float(roi_z[1]) - float(roi_z[0])) / float(res_m)))
        gx = float(roi_x[0]) + (np.arange(w_out, dtype=np.float64) + 0.5) * float(res_m)
        gz = float(roi_z[1]) - (np.arange(h_out, dtype=np.float64) + 0.5) * float(res_m)
        grid_z, grid_x = np.meshgrid(gz, gx, indexing='ij')

        # base_footprint -> odom
        x_base = grid_z
        y_base = -grid_x
        c = math.cos(float(ego_yaw))
        s = math.sin(float(ego_yaw))
        wx = float(ego_x) + c * x_base - s * y_base
        wy = float(ego_y) + s * x_base + c * y_base

        ix = np.rint((wx - self.origin_x) / self.res_m).astype(np.int64)
        iy = np.rint((wy - self.origin_y) / self.res_m).astype(np.int64)
        in_grid = (ix >= 0) & (ix < self.n_cells) & (iy >= 0) & (iy < self.n_cells)
        ix_c = np.clip(ix, 0, self.n_cells - 1)
        iy_c = np.clip(iy, 0, self.n_cells - 1)

        valid_out = in_grid & self.valid[ix_c, iy_c]
        mu_out = np.where(valid_out, self.mu[ix_c, iy_c], 0.0).astype(np.float32)
        var_out = np.where(valid_out, self.var[ix_c, iy_c], self.max_var).astype(np.float32)
        sig_out = np.sqrt(np.maximum(var_out, 1e-8)).astype(np.float32)
        povf_out = np.where(valid_out, self.p_ovf[ix_c, iy_c], 0.0).astype(np.float32)
        ptail_out = np.where(valid_out, self.p_tail[ix_c, iy_c], 0.0).astype(np.float32)
        return {
            'mu': mu_out,
            'sigma': sig_out,
            'var': var_out,
            'p_ovf': povf_out,
            'p_tail': ptail_out,
            'valid': valid_out,
        }
