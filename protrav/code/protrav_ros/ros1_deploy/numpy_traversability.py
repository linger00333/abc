"""Pure-NumPy spatial propagation & R550 traversability engine for Orin Nano ROS1 runtime (zero PyTorch)."""
import math
from typing import Dict, Optional, Tuple

import numpy as np


def _erf_vec(x: np.ndarray) -> np.ndarray:
    """Fast Abramowitz & Stegun 7.1.26 erf approximation (< 1.5e-7 error, zero scipy/torch)."""
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-ax * ax)
    return sign * y


def _norm_cdf_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + _erf_vec(x / math.sqrt(2.0)))


def _norm_ppf_scalar(p: float) -> float:
    p = min(max(float(p), 1e-9), 1.0 - 1e-9)
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    if p < 0.02425:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p > 1.0 - 0.02425:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)


def _box_separable_conv(arr: np.ndarray, fh: int, fw: int, weights_z: Optional[np.ndarray] = None, weights_x: Optional[np.ndarray] = None) -> np.ndarray:
    """Fast separable 2D correlation with edge-replicate padding for [..., H, W] arrays."""
    pt, pb = fh // 2, fh - 1 - fh // 2
    pl, pr = fw // 2, fw - 1 - fw // 2
    pad_w = [(0, 0)] * (arr.ndim - 2) + [(pt, pb), (pl, pr)]
    p = np.pad(arr, pad_w, mode='edge')
    wz = np.full(fh, 1.0 / fh, dtype=np.float32) if weights_z is None else weights_z.astype(np.float32)
    wx = np.full(fw, 1.0 / fw, dtype=np.float32) if weights_x is None else weights_x.astype(np.float32)

    h, w = arr.shape[-2], arr.shape[-1]
    # Convolve along Z (height)
    tmp = np.zeros((*arr.shape[:-2], h, w + pl + pr), dtype=np.float32)
    for k in range(fh):
        tmp += wz[k] * p[..., k : k + h, :]
    # Convolve along X (width)
    out = np.zeros(arr.shape, dtype=np.float32)
    for k in range(fw):
        out += wx[k] * tmp[..., :, k : k + w]
    return out


def compute_geometry_numpy(
    elev_cm: np.ndarray,
    res_m: float = 0.03,
    footprint_hw: Tuple[int, int] = (9, 7),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """NumPy equivalent of traversability.compute_geometry_batch for [M, H, W] or [H, W]."""
    squeeze_out = elev_cm.ndim == 2
    y = elev_cm[None, ...].astype(np.float32) if squeeze_out else elev_cm.astype(np.float32)
    y = y - np.mean(y, axis=(-2, -1), keepdims=True)
    m_cnt, h, w = y.shape

    # 3x3 step
    yp3 = np.pad(y, ((0, 0), (1, 1), (1, 1)), mode='edge')
    step = np.zeros_like(y)
    for dr in range(3):
        for dc in range(3):
            if dr == 1 and dc == 1:
                continue
            diff = np.abs(yp3[:, dr : dr + h, dc : dc + w] - y)
            step = np.maximum(step, diff)

    fh, fw = int(footprint_hw[0]), int(footprint_hw[1])
    res_cm = float(res_m) * 100.0
    dz = (np.arange(fh, dtype=np.float32) - 0.5 * (fh - 1)) * res_cm
    dx = (np.arange(fw, dtype=np.float32) - 0.5 * (fw - 1)) * res_cm
    var_dz = float(np.mean(dz * dz))
    var_dx = float(np.mean(dx * dx))

    y_mean = _box_separable_conv(y, fh, fw)
    g_z = _box_separable_conv(y, fh, fw, weights_z=dz / max(float(np.sum(dz * dz)), 1e-12), weights_x=np.full(fw, 1.0 / fw, dtype=np.float32))
    g_x = _box_separable_conv(y, fh, fw, weights_z=np.full(fh, 1.0 / fh, dtype=np.float32), weights_x=dx / max(float(np.sum(dx * dx)), 1e-12))
    y2_mean = _box_separable_conv(y * y, fh, fw)

    slope_deg = np.arctan(np.sqrt(np.maximum(g_z * g_z + g_x * g_x, 0.0))) * (180.0 / math.pi)
    var_tot = y2_mean - y_mean * y_mean
    var_plane = (g_z * g_z) * var_dz + (g_x * g_x) * var_dx
    rough_cm = np.sqrt(np.maximum(var_tot - var_plane, 0.0))

    if squeeze_out:
        return step[0], slope_deg[0], rough_cm[0]
    return step, slope_deg, rough_cm


def compute_cost_numpy(
    step_cm: np.ndarray,
    slope_deg: np.ndarray,
    rough_cm: np.ndarray,
    h_clr_cm: float = 2.5,
    theta_max_deg: float = 15.0,
    r_max_cm: float = 1.2,
    weights: Tuple[float, float, float] = (0.5, 0.3, 0.2),
    ovf_lethal_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    ws, wt, wr = [float(v) for v in weights]
    phi_s = np.clip(step_cm / float(h_clr_cm), 0.0, 1.0) ** 2
    phi_t = np.clip(slope_deg / float(theta_max_deg), 0.0, 1.0) ** 2
    phi_r = np.clip(rough_cm / float(r_max_cm), 0.0, 1.0) ** 2
    j_cont = np.clip(ws * phi_s + wt * phi_t + wr * phi_r, 0.0, 1.0).astype(np.float32)

    lethal = (step_cm > float(h_clr_cm)) | (slope_deg > float(theta_max_deg))
    if ovf_lethal_mask is not None:
        lethal = lethal | np.asarray(ovf_lethal_mask, dtype=bool)
    cost = np.where(lethal, 1.0, j_cont).astype(np.float32)
    return cost, lethal


def inverse_cdf_numpy(
    probs_khw: np.ndarray,
    u_mhw: np.ndarray,
    elev_min_cm: float = -20.0,
    cla_res_cm: float = 0.5,
) -> np.ndarray:
    """Pure-NumPy piecewise-linear inverse CDF mapping U [M, H, W] -> elevation [M, H, W] (cm)."""
    p_asc = probs_khw[::-1].astype(np.float32)
    k_bins, h, w = p_asc.shape
    m_cnt = u_mhw.shape[0]
    n_cells = h * w

    p_flat = p_asc.reshape(k_bins, n_cells).T  # [N, K]
    cdf_hi = np.cumsum(p_flat, axis=1)
    cdf_hi[:, -1] = 1.0
    cdf_lo = cdf_hi - p_flat

    u_flat = np.clip(u_mhw.astype(np.float32), 1e-6, 1.0 - 1e-6).reshape(m_cnt, n_cells).T  # [N, M]
    # Vectorized searchsorted per cell: argmax(cdf_hi >= u)
    idx = np.argmax(cdf_hi[:, None, :] >= u_flat[:, :, None], axis=2)  # [N, M]
    row_idx = np.arange(n_cells)[:, None]
    lo_val = cdf_lo[row_idx, idx]
    pk_val = np.maximum(p_flat[row_idx, idx], 1e-8)
    frac = np.clip((u_flat - lo_val) / pk_val, 0.0, 1.0)
    y_flat = float(elev_min_cm) + (idx.astype(np.float32) + frac) * float(cla_res_cm)
    return y_flat.T.reshape(m_cnt, h, w)


class GaussianCopulaNumpy:
    """Pure-NumPy separable Kronecker-Cholesky Gaussian Copula sampler for Orin Nano deployment."""

    def __init__(self, h_bev: int, w_bev: int, ell_z_cells: float, ell_x_cells: float, jitter: float = 1e-5):
        self.h_bev = int(h_bev)
        self.w_bev = int(w_bev)
        self.ell_z = float(ell_z_cells)
        self.ell_x = float(ell_x_cells)
        self.lz = self._chol_1d(self.h_bev, self.ell_z, jitter) if self.ell_z > 1e-6 else None
        self.lx = self._chol_1d(self.w_bev, self.ell_x, jitter) if self.ell_x > 1e-6 else None

    @staticmethod
    def _chol_1d(n: int, ell: float, jitter: float) -> np.ndarray:
        idx = np.arange(n, dtype=np.float64)
        d2 = (idx[:, None] - idx[None, :]) ** 2
        cov = np.exp(-0.5 * d2 / (ell * ell)) + float(jitter) * np.eye(n, dtype=np.float64)
        chol = np.linalg.cholesky(cov)
        norms = np.maximum(np.linalg.norm(chol, axis=1, keepdims=True), 1e-12)
        return (chol / norms).astype(np.float32)

    def sample_uniform(self, num_samples: int, rng: Optional[np.random.Generator] = None, antithetic: bool = True) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng()
        m = int(num_samples)
        if antithetic and m >= 2 and (m % 2 == 0):
            half = m // 2
            eh = rng.standard_normal((half, self.h_bev, self.w_bev), dtype=np.float32)
            e = np.concatenate([eh, -eh], axis=0)
        else:
            e = rng.standard_normal((m, self.h_bev, self.w_bev), dtype=np.float32)

        z = e
        if self.lz is not None:
            z = np.einsum('ij,mjk->mik', self.lz, z)
        if self.lx is not None:
            z = np.einsum('mik,lk->mil', z, self.lx)
        u = _norm_cdf_np(z)
        return np.clip(u, 1e-6, 1.0 - 1e-6).astype(np.float32)

    def sample_elevations(
        self,
        probs_khw: np.ndarray,
        num_samples: int = 16,
        elev_min_cm: float = -20.0,
        cla_res_cm: float = 0.5,
        rng: Optional[np.random.Generator] = None,
        antithetic: bool = True,
    ) -> np.ndarray:
        u = self.sample_uniform(num_samples, rng=rng, antithetic=antithetic)
        return inverse_cdf_numpy(probs_khw, u, elev_min_cm=elev_min_cm, cla_res_cm=cla_res_cm)


def aggregate_cost_numpy(
    j_samples: np.ndarray,
    mode: str = 'cvar',
    alpha: float = 0.125,
    beta: float = 1.0,
    lethal_prob_thresh: float = 0.20,
    use_lethal_gate: bool = True,
) -> Dict[str, np.ndarray]:
    m_cnt = j_samples.shape[0]
    j_mean = np.mean(j_samples, axis=0)
    j_std = np.std(j_samples, axis=0) if m_cnt > 1 else np.zeros_like(j_mean)
    p_lethal = np.mean(j_samples >= 1.0 - 1e-6, axis=0, dtype=np.float32)

    mode_l = mode.lower()
    if mode_l == 'cvar':
        k_top = max(1, int(math.ceil(float(alpha) * m_cnt)))
        sorted_j = np.sort(j_samples, axis=0)[::-1]
        cost = np.mean(sorted_j[:k_top], axis=0)
    elif mode_l == 'ucb':
        cost = np.clip(j_mean + float(beta) * j_std, 0.0, 1.0)
    elif mode_l == 'mean':
        cost = np.clip(j_mean, 0.0, 1.0)
    else:
        raise ValueError(f'Unknown mode: {mode}')

    if use_lethal_gate:
        cost = np.where(p_lethal > float(lethal_prob_thresh), 1.0, cost)
    return {
        'cost': np.clip(cost, 0.0, 1.0).astype(np.float32),
        'p_lethal': p_lethal.astype(np.float32),
        'cost_mean': j_mean.astype(np.float32),
        'cost_std': j_std.astype(np.float32),
    }


def propagate_gaussian_moments_copula(
    mu_hw: np.ndarray,
    sigma_hw: np.ndarray,
    copula: GaussianCopulaNumpy,
    num_samples: int = 16,
    p_ovf_hw: Optional[np.ndarray] = None,
    p_tail_hw: Optional[np.ndarray] = None,
    p_ovf_thresh: float = 0.50,
    p_tail_thresh: Optional[float] = None,
    risk_mode: str = 'cvar',
    alpha: float = 0.125,
    beta: float = 1.0,
    h_clr_cm: float = 2.5,
    theta_max_deg: float = 15.0,
    r_max_cm: float = 1.2,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, np.ndarray]:
    """Sample correlated realizations from fused rolling Gaussian moments (mu, sigma) -> costmap."""
    if rng is None:
        rng = np.random.default_rng()
    m = int(num_samples)
    h, w = mu_hw.shape
    if m >= 2 and (m % 2 == 0):
        eh = rng.standard_normal((m // 2, h, w), dtype=np.float32)
        e = np.concatenate([eh, -eh], axis=0)
    else:
        e = rng.standard_normal((m, h, w), dtype=np.float32)
    z = e
    if copula.lz is not None:
        z = np.einsum('ij,mjk->mik', copula.lz, z)
    if copula.lx is not None:
        z = np.einsum('mik,lk->mil', z, copula.lx)
    y_samples = mu_hw[None, :, :] + sigma_hw[None, :, :] * z

    ovf_gate = np.zeros((h, w), dtype=bool)
    if p_ovf_hw is not None:
        ovf_gate |= (p_ovf_hw > float(p_ovf_thresh))
    if p_tail_hw is not None and p_tail_thresh is not None:
        ovf_gate |= (p_tail_hw > float(p_tail_thresh))

    step_s, slope_s, rough_s = compute_geometry_numpy(y_samples)
    j_s, _ = compute_cost_numpy(
        step_s, slope_s, rough_s,
        h_clr_cm=h_clr_cm, theta_max_deg=theta_max_deg, r_max_cm=r_max_cm,
        ovf_lethal_mask=np.broadcast_to(ovf_gate[None, :, :], step_s.shape),
    )
    return aggregate_cost_numpy(j_s, mode=risk_mode, alpha=alpha, beta=beta)
