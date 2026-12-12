"""Spatial uncertainty propagation and R550 footprint-level traversability cost (Phase 3, §3.5)."""
from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from protrav_ros.array_utils import to_numpy, to_torch
from protrav_ros.uncertainty import GaussianCopulaSampler, inverse_cdf_elevation


@dataclass
class TraversabilityConfig:
    """Locked §3.5 traversability geometry and risk-aggregation configuration."""

    res_m: float = 0.03
    footprint_hw: Tuple[int, int] = (9, 7)  # (H_fp along Z, W_fp along X) -> 27 x 21 cm for R550
    h_clr_cm: float = 2.5
    theta_max_deg: float = 15.0
    r_max_cm: float = 1.2
    weights: Tuple[float, float, float] = (0.5, 0.3, 0.2)
    cvar_alpha: float = 0.125
    lethal_prob_thresh: float = 0.20
    p_ovf_thresh: float = 0.50
    tail_cm: float = 15.0
    p_tail_thresh: Optional[float] = None
    use_lethal_gate: bool = True
    elev_min_cm: float = -20.0
    cla_res_cm: float = 0.5
    num_bins: int = 80


def _norm_cdf_t(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def _norm_pdf_np(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _norm_ppf_scalar(p: float) -> float:
    """Inverse standard normal CDF via Beasley-Springer-Moro approximation (no scipy)."""
    p = min(max(float(p), 1e-9), 1.0 - 1e-9)
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    p_low, p_high = 0.02425, 1.0 - 0.02425
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p > p_high:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)


def compute_tail_overflow_probs(
    probs: torch.Tensor,
    bin_centers: torch.Tensor,
    tail_cm: float = 15.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute single-edge overflow prob P_ovf = p_0 + p_{K-1} and tail exceedance P(|h| >= tail_cm).

    Args:
        probs: [..., K, H, W] calibrated probabilities (B optional, K at dim=-3).
        bin_centers: [K] descending elevation bin centers in cm.
    Returns:
        p_ovf, p_tail: [..., H, W] float32 tensors.
    """
    k_dim = -3
    if probs.ndim == 3:
        p_ovf = probs[0] + probs[-1]
        tail_mask = (bin_centers.to(device=probs.device, dtype=probs.dtype).abs() >= float(tail_cm)).view(-1, 1, 1)
        p_tail = (probs * tail_mask).sum(dim=0)
    else:
        p_ovf = probs[:, 0] + probs[:, -1]
        tail_mask = (bin_centers.to(device=probs.device, dtype=probs.dtype).abs() >= float(tail_cm)).view(1, -1, 1, 1)
        p_tail = (probs * tail_mask).sum(dim=k_dim)
    return p_ovf, p_tail


def _build_plane_kernels(fh: int, fw: int, res_m: float, device: torch.device, dtype: torch.dtype):
    res_cm = float(res_m) * 100.0
    n_fp = float(fh * fw)
    dz = (torch.arange(fh, device=device, dtype=dtype) - 0.5 * (fh - 1)) * res_cm
    dx = (torch.arange(fw, device=device, dtype=dtype) - 0.5 * (fw - 1)) * res_cm
    zz = dz[:, None].expand(fh, fw)
    xx = dx[None, :].expand(fh, fw)
    szz = float((zz * zz).sum().item())
    sxx = float((xx * xx).sum().item())
    k_mean = torch.full((1, 1, fh, fw), 1.0 / n_fp, device=device, dtype=dtype)
    k_gz = (zz / max(szz, 1e-12)).view(1, 1, fh, fw)
    k_gx = (xx / max(sxx, 1e-12)).view(1, 1, fh, fw)
    kernels = torch.cat([k_mean, k_gz, k_gx], dim=0)  # [3, 1, fh, fw]
    return kernels, szz / n_fp, sxx / n_fp


def compute_geometry_batch(
    elev_cm: torch.Tensor,
    res_m: float = 0.03,
    footprint_hw: Tuple[int, int] = (9, 7),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute dense 3x3 step height, footprint OLS slope (deg), and plane residual RMS (cm).

    Args:
        elev_cm: [M, H, W] or [H, W] continuous elevation field (cm).
    Returns:
        step_cm, slope_deg, rough_cm with the same shape as elev_cm.
    """
    squeeze_out = elev_cm.ndim == 2
    y = elev_cm.unsqueeze(0).float() if squeeze_out else elev_cm.float()
    # Subtract per-map mean to preserve shift-invariance and minimize float32 squaring cancellation
    y = y - y.mean(dim=(-2, -1), keepdim=True)
    y4 = y.unsqueeze(1)  # [M, 1, H, W]

    # 3x3 max step height with replicate borders
    y_pad3 = F.pad(y4, (1, 1, 1, 1), mode='replicate')
    y_max3 = F.max_pool2d(y_pad3, kernel_size=3, stride=1, padding=0).squeeze(1)
    y_min3 = (-F.max_pool2d(-y_pad3, kernel_size=3, stride=1, padding=0)).squeeze(1)
    step_cm = torch.maximum(y_max3 - y, y - y_min3)

    fh, fw = int(footprint_hw[0]), int(footprint_hw[1])
    pt = fh // 2
    pb = fh - 1 - pt
    pl = fw // 2
    pr = fw - 1 - pl
    y_pad = F.pad(y4, (pl, pr, pt, pb), mode='replicate')
    kernels, var_dz, var_dx = _build_plane_kernels(fh, fw, res_m, y.device, y.dtype)

    moments = F.conv2d(y_pad, kernels)  # [M, 3, H, W]
    y_mean = moments[:, 0]
    g_z = moments[:, 1]
    g_x = moments[:, 2]
    y2_mean = F.conv2d(y_pad * y_pad, kernels[:1])[:, 0]

    slope_deg = torch.atan(torch.sqrt((g_z * g_z + g_x * g_x).clamp_min(0.0))) * (180.0 / math.pi)
    var_tot = y2_mean - y_mean * y_mean
    var_plane = (g_z * g_z) * var_dz + (g_x * g_x) * var_dx
    rough_cm = torch.sqrt((var_tot - var_plane).clamp_min(0.0))

    if squeeze_out:
        return step_cm[0], slope_deg[0], rough_cm[0]
    return step_cm, slope_deg, rough_cm


def compute_cost_from_geometry(
    step_cm: torch.Tensor,
    slope_deg: torch.Tensor,
    rough_cm: torch.Tensor,
    cfg: TraversabilityConfig,
    ovf_lethal_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Map dense geometry features to §3.5 traversability cost in [0, 1] and lethal boolean mask."""
    ws, wt, wr = [float(v) for v in cfg.weights]
    phi_s = (step_cm / float(cfg.h_clr_cm)).clamp(0.0, 1.0) ** 2
    phi_t = (slope_deg / float(cfg.theta_max_deg)).clamp(0.0, 1.0) ** 2
    phi_r = (rough_cm / float(cfg.r_max_cm)).clamp(0.0, 1.0) ** 2
    j_cont = (ws * phi_s + wt * phi_t + wr * phi_r).clamp(0.0, 1.0)

    lethal = (step_cm > float(cfg.h_clr_cm)) | (slope_deg > float(cfg.theta_max_deg))
    if ovf_lethal_mask is not None:
        lethal = lethal | ovf_lethal_mask.bool()
    cost = torch.where(lethal, torch.ones_like(j_cont), j_cont)
    return cost, lethal


def compute_gt_traversability(
    gt_cm: torch.Tensor,
    inrange_mask: torch.Tensor,
    overflow_mask: torch.Tensor,
    cfg: TraversabilityConfig,
    min_valid_frac: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """Masked GT traversability computation immune to unobserved LiDAR holes.

    - 3x3 step height checks all visible supervised neighbors (inrange | overflow).
    - (fh, fw) OLS plane solves exact 3x3 normal equations over inrange_mask cells,
      requiring valid center and >= min_valid_frac valid cells in the footprint.
    - Any cell with overflow_mask == True is unconditionally lethal (cost = 1.0).
    """
    squeeze_out = gt_cm.ndim == 2
    y = gt_cm.unsqueeze(0).float() if squeeze_out else gt_cm.float()
    in_m = inrange_mask.unsqueeze(0).bool() if squeeze_out else inrange_mask.bool()
    ovf_m = overflow_mask.unsqueeze(0).bool() if squeeze_out else overflow_mask.bool()
    sup_m = in_m | ovf_m
    bsz, h, w = y.shape

    # 1. Masked 3x3 step height over visible supervised neighbors
    y_sup = torch.where(sup_m, y, torch.zeros_like(y))
    sup_f = sup_m.float()
    nb_y = F.unfold(y_sup.unsqueeze(1), kernel_size=3, padding=1)  # [B, 9, H*W]
    nb_m = F.unfold(sup_f.unsqueeze(1), kernel_size=3, padding=1) > 0.5  # [B, 9, H*W]
    yc = y_sup.view(bsz, 1, h * w)
    diff = torch.abs(nb_y - yc)
    diff = torch.where(nb_m & sup_m.view(bsz, 1, h * w), diff, torch.zeros_like(diff))
    step_cm = diff.max(dim=1).values.view(bsz, h, w)

    # 2. Masked (fh, fw) 3x3 normal equations over inrange_mask
    fh, fw = int(cfg.footprint_hw[0]), int(cfg.footprint_hw[1])
    pt = fh // 2
    pb = fh - 1 - pt
    pl = fw // 2
    pr = fw - 1 - pl
    res_cm = float(cfg.res_m) * 100.0
    dz = (torch.arange(fh, device=y.device, dtype=torch.float32) - 0.5 * (fh - 1)) * res_cm
    dx = (torch.arange(fw, device=y.device, dtype=torch.float32) - 0.5 * (fw - 1)) * res_cm
    zz = dz[:, None].expand(fh, fw)
    xx = dx[None, :].expand(fh, fw)
    ones = torch.ones((fh, fw), device=y.device, dtype=torch.float32)

    k_geom = torch.stack([ones, zz, xx, zz * zz, zz * xx, xx * xx], dim=0).unsqueeze(1)  # [6, 1, fh, fw]
    k_rhs = torch.stack([ones, zz, xx], dim=0).unsqueeze(1)  # [3, 1, fh, fw]

    in_f = in_m.float().unsqueeze(1)
    y_in = torch.where(in_m, y, torch.zeros_like(y)).unsqueeze(1)
    y2_in = torch.where(in_m, y * y, torch.zeros_like(y)).unsqueeze(1)

    in_pad = F.pad(in_f, (pl, pr, pt, pb), mode='constant', value=0.0)
    y_pad = F.pad(y_in, (pl, pr, pt, pb), mode='constant', value=0.0)
    y2_pad = F.pad(y2_in, (pl, pr, pt, pb), mode='constant', value=0.0)

    g_stats = F.conv2d(in_pad, k_geom)  # [B, 6, H, W]: n, sz, sx, szz, szx, sxx
    r_stats = F.conv2d(y_pad, k_rhs)    # [B, 3, H, W]: sy, szy, sxy
    syy = F.conv2d(y2_pad, ones.view(1, 1, fh, fw))[:, 0]  # [B, H, W]

    n_cnt = g_stats[:, 0]
    sz, sx = g_stats[:, 1], g_stats[:, 2]
    szz, szx, sxx = g_stats[:, 3], g_stats[:, 4], g_stats[:, 5]

    mat = torch.zeros((bsz, h, w, 3, 3), device=y.device, dtype=torch.float32)
    mat[..., 0, 0] = n_cnt
    mat[..., 0, 1] = sz
    mat[..., 0, 2] = sx
    mat[..., 1, 0] = sz
    mat[..., 1, 1] = szz
    mat[..., 1, 2] = szx
    mat[..., 2, 0] = sx
    mat[..., 2, 1] = szx
    mat[..., 2, 2] = sxx
    rhs = r_stats.permute(0, 2, 3, 1).contiguous()  # [B, H, W, 3]

    min_cnt = max(4.0, float(min_valid_frac) * float(fh * fw))
    det = torch.linalg.det(mat)
    plane_ok = in_m & (n_cnt >= min_cnt) & (det.abs() > 1e-4)

    # Regularize singular matrices before batch solve so invalid cells don't raise
    eye3 = torch.eye(3, device=y.device, dtype=torch.float32).view(1, 1, 1, 3, 3)
    mat_safe = torch.where(plane_ok[..., None, None], mat, eye3)
    rhs_safe = torch.where(plane_ok[..., None], rhs, torch.zeros_like(rhs))
    beta = torch.linalg.solve(mat_safe, rhs_safe.unsqueeze(-1)).squeeze(-1)  # [B, H, W, 3]

    g_z = torch.where(plane_ok, beta[..., 1], torch.zeros_like(n_cnt))
    g_x = torch.where(plane_ok, beta[..., 2], torch.zeros_like(n_cnt))
    slope_deg = torch.atan(torch.sqrt((g_z * g_z + g_x * g_x).clamp_min(0.0))) * (180.0 / math.pi)

    fit_ss = (beta * rhs_safe).sum(dim=-1)
    sse = (syy - fit_ss).clamp_min(0.0)
    rough_cm = torch.where(plane_ok, torch.sqrt(sse / n_cnt.clamp_min(1.0)), torch.zeros_like(n_cnt))

    cost, lethal = compute_cost_from_geometry(step_cm, slope_deg, rough_cm, cfg, ovf_lethal_mask=ovf_m)
    eval_valid = plane_ok | ovf_m

    out = {
        'step_cm': step_cm,
        'slope_deg': slope_deg,
        'rough_cm': rough_cm,
        'cost': cost,
        'lethal': lethal,
        'eval_valid_mask': eval_valid,
    }
    if squeeze_out:
        return {k: v[0] for k, v in out.items()}
    return out


def aggregate_cost_samples(
    j_samples: torch.Tensor,
    mode: str = 'cvar',
    alpha: float = 0.125,
    beta: float = 1.0,
    lethal_prob_thresh: float = 0.20,
    use_lethal_gate: bool = True,
) -> Dict[str, torch.Tensor]:
    """Aggregate [M, H, W] realization costs via CVaR_alpha, UCB_beta, or Mean + lethal gate."""
    m_cnt = j_samples.shape[0]
    j_mean = j_samples.mean(dim=0)
    j_std = j_samples.std(dim=0, unbiased=False) if m_cnt > 1 else torch.zeros_like(j_mean)
    p_lethal = (j_samples >= 1.0 - 1e-6).float().mean(dim=0)

    mode_l = mode.lower()
    if mode_l == 'cvar':
        k_top = max(1, int(math.ceil(float(alpha) * m_cnt)))
        sorted_j, _ = torch.sort(j_samples, dim=0, descending=True)
        cost = sorted_j[:k_top].mean(dim=0)
    elif mode_l == 'ucb':
        cost = (j_mean + float(beta) * j_std).clamp(0.0, 1.0)
    elif mode_l == 'mean':
        cost = j_mean.clamp(0.0, 1.0)
    else:
        raise ValueError(f'Unknown risk aggregation mode: {mode}')

    if use_lethal_gate:
        cost = torch.where(p_lethal > float(lethal_prob_thresh), torch.ones_like(cost), cost)

    return {
        'cost': cost.clamp(0.0, 1.0),
        'p_lethal': p_lethal,
        'cost_mean': j_mean,
        'cost_std': j_std,
    }


_ANALYTIC_FACTOR_CACHE = {}


def _compute_analytic_kernel_factors(
    fh: int,
    fw: int,
    res_m: float,
    ell_z_cells: float,
    ell_x_cells: float,
    device: torch.device,
) -> Dict[str, object]:
    """Precompute exact spatial-correlation reduction factors for 3x3 step and (fh, fw) plane."""
    cache_key = (int(fh), int(fw), round(float(res_m), 6), round(float(ell_z_cells), 6), round(float(ell_x_cells), 6), str(device))
    if cache_key in _ANALYTIC_FACTOR_CACHE:
        return _ANALYTIC_FACTOR_CACHE[cache_key]
    # 3x3 neighbor correlations rho_j = exp(-dr^2/(2*lz^2) - dc^2/(2*lx^2))
    lz = max(float(ell_z_cells), 1e-6)
    lx = max(float(ell_x_cells), 1e-6)
    offsets = []
    rhos = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            rho = math.exp(-0.5 * ((dr / lz) ** 2 + (dc / lx) ** 2)) if (ell_z_cells > 1e-6 or ell_x_cells > 1e-6) else 0.0
            offsets.append((dr, dc))
            rhos.append(rho)

    # (fh, fw) window correlation matrix R
    n_fp = fh * fw
    res_cm = float(res_m) * 100.0
    dz = (np.arange(fh, dtype=np.float64) - 0.5 * (fh - 1)) * res_cm
    dx = (np.arange(fw, dtype=np.float64) - 0.5 * (fw - 1)) * res_cm
    iz = np.arange(fh, dtype=np.float64)
    ix = np.arange(fw, dtype=np.float64)
    gz_i, gx_i = np.meshgrid(iz, ix, indexing='ij')
    pts_i = np.stack([gz_i.ravel(), gx_i.ravel()], axis=1)  # [N, 2]
    d2_z = (pts_i[:, 0:1] - pts_i[None, :, 0]) ** 2
    d2_x = (pts_i[:, 1:2] - pts_i[None, :, 1]) ** 2
    if ell_z_cells > 1e-6 and ell_x_cells > 1e-6:
        r_mat = np.exp(-0.5 * (d2_z / (lz * lz) + d2_x / (lx * lx)))
    elif ell_z_cells > 1e-6:
        r_mat = np.where(d2_x < 1e-9, np.exp(-0.5 * d2_z / (lz * lz)), 0.0)
    else:
        r_mat = np.eye(n_fp, dtype=np.float64)

    zz = np.repeat(dz[:, None], fw, axis=1).ravel()
    xx = np.repeat(dx[None, :], fh, axis=0).ravel()
    x_des = np.stack([np.ones(n_fp), zz, xx], axis=1)  # [N, 3]
    xtx_inv = np.linalg.inv(x_des.T @ x_des)
    h_ols = x_des @ xtx_inv @ x_des.T
    p_perp = np.eye(n_fp, dtype=np.float64) - h_ols
    a_z = zz / np.sum(zz * zz)
    a_x = xx / np.sum(xx * xx)

    kappa_z = float(a_z @ r_mat @ a_z)
    kappa_x = float(a_x @ r_mat @ a_x)
    pr_mat = p_perp @ r_mat
    kappa_r = float(np.trace(pr_mat @ p_perp) / n_fp)
    kappa_r2 = float(np.trace(pr_mat @ pr_mat) / (n_fp * n_fp))

    out_factors = {
        'offsets': offsets,
        'rhos': rhos,
        'kappa_z': max(kappa_z, 0.0),
        'kappa_x': max(kappa_x, 0.0),
        'kappa_r': max(kappa_r, 0.0),
        'kappa_r2': max(kappa_r2, 0.0),
        'kernel_box': torch.full((1, 1, fh, fw), 1.0 / n_fp, device=device, dtype=torch.float32),
    }
    _ANALYTIC_FACTOR_CACHE[cache_key] = out_factors
    return out_factors


def propagate_analytic_correlated(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    ell_z_cells: float,
    ell_x_cells: float,
    cfg: TraversabilityConfig,
    ovf_lethal_mask: Optional[torch.Tensor] = None,
    p_ovf_prob: Optional[torch.Tensor] = None,
    risk_mode: str = 'cvar',
    alpha: float = 0.125,
    beta: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Analytical spatial-correlation fallback propagation (§3.5)."""
    squeeze_out = mu.ndim == 2
    mu_b = mu.unsqueeze(0).float() if squeeze_out else mu.float()
    sig_b = sigma.unsqueeze(0).float() if squeeze_out else sigma.float()
    bsz, h, w = mu_b.shape
    fh, fw = int(cfg.footprint_hw[0]), int(cfg.footprint_hw[1])

    factors = _compute_analytic_kernel_factors(fh, fw, cfg.res_m, ell_z_cells, ell_x_cells, mu_b.device)

    # 1. Step height analytical distribution over 8 neighbors
    mu_pad = F.pad(mu_b.unsqueeze(1), (1, 1, 1, 1), mode='replicate').squeeze(1)
    sig_pad = F.pad(sig_b.unsqueeze(1), (1, 1, 1, 1), mode='replicate').squeeze(1)
    surv_step = torch.ones_like(mu_b)
    s_mean = torch.zeros_like(mu_b)
    s_var_max = torch.zeros_like(mu_b)
    h_clr = float(cfg.h_clr_cm)

    for (dr, dc), rho in zip(factors['offsets'], factors['rhos']):
        r0, r1 = 1 + dr, 1 + dr + h
        c0, c1 = 1 + dc, 1 + dc + w
        mu_n = mu_pad[:, r0:r1, c0:c1]
        sig_n = sig_pad[:, r0:r1, c0:c1]
        m_diff = mu_b - mu_n
        v_diff = (sig_b * sig_b + sig_n * sig_n - 2.0 * float(rho) * sig_b * sig_n).clamp_min(1e-6)
        std_diff = torch.sqrt(v_diff)

        p_gt = 1.0 - _norm_cdf_t((h_clr - m_diff) / std_diff)
        p_lt = _norm_cdf_t((-h_clr - m_diff) / std_diff)
        p_exc = (p_gt + p_lt).clamp(0.0, 1.0)
        surv_step = surv_step * (1.0 - p_exc)

        # Folded normal mean and variance
        e_abs = std_diff * math.sqrt(2.0 / math.pi) * torch.exp(-0.5 * (m_diff * m_diff) / v_diff) + m_diff * torch.erf(m_diff / (math.sqrt(2.0) * std_diff))
        v_abs = (m_diff * m_diff + v_diff - e_abs * e_abs).clamp_min(0.0)
        better = e_abs > s_mean
        s_mean = torch.where(better, e_abs, s_mean)
        s_var_max = torch.where(better, v_abs, s_var_max)

    p_step_leth = (1.0 - surv_step).clamp(0.0, 1.0)
    s_std = torch.sqrt(s_var_max)

    # 2. Footprint OLS slope & roughness moments from correlation factors
    _, slope_det, rough_det = compute_geometry_batch(mu_b, cfg.res_m, cfg.footprint_hw)
    pt = fh // 2
    pb = fh - 1 - pt
    pl = fw // 2
    pr = fw - 1 - pl
    sig2_pad = F.pad((sig_b * sig_b).unsqueeze(1), (pl, pr, pt, pb), mode='replicate')
    sig2_bar = F.conv2d(sig2_pad, factors['kernel_box'])[:, 0]

    var_gz = float(factors['kappa_z']) * sig2_bar
    var_gx = float(factors['kappa_x']) * sig2_bar
    var_g = var_gz + var_gx
    g_det = torch.tan(slope_det * (math.pi / 180.0))
    g_mean = torch.sqrt((g_det * g_det + var_g).clamp_min(0.0))
    g_std = torch.sqrt((0.5 * var_g).clamp_min(0.0))
    dtheta_dg = (180.0 / math.pi) / (1.0 + g_mean * g_mean)
    theta_mean = torch.atan(g_mean) * (180.0 / math.pi)
    theta_std = g_std * dtheta_dg
    g_max = math.tan(float(cfg.theta_max_deg) * (math.pi / 180.0))
    p_slope_leth = (1.0 - _norm_cdf_t((g_max - g_mean) / g_std.clamp_min(1e-5))).clamp(0.0, 1.0)

    r2_mean = rough_det * rough_det + float(factors['kappa_r']) * sig2_bar
    r_mean = torch.sqrt(r2_mean.clamp_min(0.0))
    n_fp = float(fh * fw)
    var_r2 = 2.0 * float(factors['kappa_r2']) * (sig2_bar * sig2_bar) + (4.0 * rough_det * rough_det * float(factors['kappa_r']) * sig2_bar) / n_fp
    r_std = torch.sqrt(var_r2.clamp_min(0.0)) / (2.0 * r_mean.clamp_min(0.05))

    # 3. Continuous cost moments via first-order delta propagation
    ws, wt, wr = [float(v) for v in cfg.weights]
    us = (s_mean / h_clr).clamp(0.0, 1.0)
    ut = (theta_mean / float(cfg.theta_max_deg)).clamp(0.0, 1.0)
    ur = (r_mean / float(cfg.r_max_cm)).clamp(0.0, 1.0)
    j_cont_mean = (ws * us * us + wt * ut * ut + wr * ur * ur).clamp(0.0, 1.0)

    dj_ds = (2.0 * ws * us / h_clr) * (s_mean < h_clr).float()
    dj_dt = (2.0 * wt * ut / float(cfg.theta_max_deg)) * (theta_mean < float(cfg.theta_max_deg)).float()
    dj_dr = (2.0 * wr * ur / float(cfg.r_max_cm)) * (r_mean < float(cfg.r_max_cm)).float()
    j_cont_std = torch.sqrt(((dj_ds * s_std) ** 2 + (dj_dt * theta_std) ** 2 + (dj_dr * r_std) ** 2).clamp_min(0.0))

    p_ovf_l = torch.zeros_like(mu_b)
    if ovf_lethal_mask is not None:
        om = ovf_lethal_mask.unsqueeze(0).float() if squeeze_out else ovf_lethal_mask.float()
        p_ovf_l = torch.maximum(p_ovf_l, om)
    if p_ovf_prob is not None:
        po = p_ovf_prob.unsqueeze(0).float() if squeeze_out else p_ovf_prob.float()
        p_ovf_l = torch.maximum(p_ovf_l, po)

    p_lethal = (1.0 - (1.0 - p_step_leth) * (1.0 - p_slope_leth) * (1.0 - p_ovf_l.clamp(0.0, 1.0))).clamp(0.0, 1.0)
    cost_mean = (p_lethal * 1.0 + (1.0 - p_lethal) * j_cont_mean).clamp(0.0, 1.0)
    cost_std = torch.sqrt(
        ((1.0 - p_lethal) * (j_cont_std ** 2 + (j_cont_mean - cost_mean) ** 2) + p_lethal * (1.0 - cost_mean) ** 2).clamp_min(0.0)
    )

    mode_l = risk_mode.lower()
    if mode_l == 'cvar':
        a = max(float(alpha), 1e-4)
        # Exact mixture CVaR of (p_lethal * delta(1) + (1-p_lethal) * Normal) on GPU
        rem_frac = (a - p_lethal).clamp_min(0.0)
        rem_ratio = (rem_frac / (1.0 - p_lethal).clamp_min(1e-5)).clamp(1e-5, 1.0 - 1e-6)
        z_q = math.sqrt(2.0) * torch.erfinv((2.0 * (1.0 - rem_ratio) - 1.0).clamp(-1.0 + 1e-6, 1.0 - 1e-6))
        c_q = torch.exp(-0.5 * z_q * z_q) / (math.sqrt(2.0 * math.pi) * rem_ratio)
        j_tail_cont = (j_cont_mean + c_q * j_cont_std).clamp(0.0, 1.0)
        cost = ((p_lethal.clamp(max=a) * 1.0 + rem_frac * j_tail_cont) / a).clamp(0.0, 1.0)
    elif mode_l == 'ucb':
        cost = (cost_mean + float(beta) * cost_std).clamp(0.0, 1.0)
    elif mode_l == 'mean':
        cost = cost_mean
    else:
        raise ValueError(f'Unknown risk_mode: {risk_mode}')

    if cfg.use_lethal_gate:
        cost = torch.where(p_lethal > float(cfg.lethal_prob_thresh), torch.ones_like(cost), cost)

    out = {
        'cost': cost.clamp(0.0, 1.0),
        'p_lethal': p_lethal,
        'cost_mean': cost_mean,
        'cost_std': cost_std,
        'step_mean': s_mean,
        'slope_mean': theta_mean,
        'rough_mean': r_mean,
    }
    if squeeze_out:
        return {k: v[0] for k, v in out.items()}
    return out


def propagate_traversability(
    probs: torch.Tensor,
    bin_centers: torch.Tensor,
    cfg: TraversabilityConfig,
    method: str = 'copula',
    risk_mode: str = 'cvar',
    num_samples: int = 32,
    copula_sampler: Optional[GaussianCopulaSampler] = None,
    ell_z_cells: float = 0.0,
    ell_x_cells: float = 0.0,
    alpha: Optional[float] = None,
    beta: float = 1.0,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, torch.Tensor]:
    """Unified single-frame spatial propagation entry point for E11 & E12.

    Args:
        probs: [K, H, W] calibrated probabilities in descending elevation order.
        bin_centers: [K] bin centers in cm.
        method: 'deterministic' | 'independent' | 'analytic_corr' | 'copula'.
        risk_mode: 'cvar' | 'ucb' | 'mean'.
    """
    alpha_val = cfg.cvar_alpha if alpha is None else float(alpha)
    c = bin_centers.to(device=probs.device, dtype=torch.float32).view(-1, 1, 1)
    p = probs.float()
    mu = (p * c).sum(dim=0)
    var = (p * (c - mu.unsqueeze(0)) ** 2).sum(dim=0)
    sigma = torch.sqrt(var.clamp_min(1e-8))
    p_ovf, p_tail = compute_tail_overflow_probs(p, bin_centers, tail_cm=cfg.tail_cm)

    ovf_gate = p_ovf > float(cfg.p_ovf_thresh)
    if cfg.p_tail_thresh is not None:
        ovf_gate = ovf_gate | (p_tail > float(cfg.p_tail_thresh))

    m_l = method.lower()
    if m_l == 'deterministic':
        step, slope, rough = compute_geometry_batch(mu, cfg.res_m, cfg.footprint_hw)
        cost, lethal = compute_cost_from_geometry(step, slope, rough, cfg, ovf_lethal_mask=ovf_gate)
        return {
            'cost': cost,
            'p_lethal': lethal.float(),
            'cost_mean': cost,
            'cost_std': torch.zeros_like(cost),
            'step_mean': step,
            'slope_mean': slope,
            'rough_mean': rough,
        }

    if m_l == 'analytic_corr':
        p_ovf_eff = torch.maximum(p_ovf, p_tail) if cfg.p_tail_thresh is not None else p_ovf
        # Scale p_ovf_eff so threshold matches calibrated gate softly
        p_ovf_soft = ovf_gate.float()
        p_ovf_comb = torch.maximum(p_ovf_soft, p_ovf)
        return propagate_analytic_correlated(
            mu=mu,
            sigma=sigma,
            ell_z_cells=ell_z_cells,
            ell_x_cells=ell_x_cells,
            cfg=cfg,
            ovf_lethal_mask=ovf_gate,
            p_ovf_prob=p_ovf_comb,
            risk_mode=risk_mode,
            alpha=alpha_val,
            beta=beta,
        )

    _, h_bev, w_bev = p.shape
    if m_l == 'independent':
        u = torch.rand((int(num_samples), h_bev, w_bev), generator=generator, device=p.device, dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6)
        samples_cm = inverse_cdf_elevation(p, u, elev_min_cm=cfg.elev_min_cm, cla_res_cm=cfg.cla_res_cm)
    elif m_l == 'copula':
        if copula_sampler is None:
            copula_sampler = GaussianCopulaSampler(h_bev, w_bev, ell_z_cells, ell_x_cells, device=p.device)
        samples_cm = copula_sampler.sample_elevations(
            p,
            num_samples=int(num_samples),
            elev_min_cm=cfg.elev_min_cm,
            cla_res_cm=cfg.cla_res_cm,
            generator=generator,
            antithetic=True,
        )
    else:
        raise ValueError(f'Unknown propagation method: {method}')

    step_s, slope_s, rough_s = compute_geometry_batch(samples_cm, cfg.res_m, cfg.footprint_hw)
    j_samples, _ = compute_cost_from_geometry(
        step_s, slope_s, rough_s, cfg, ovf_lethal_mask=ovf_gate.unsqueeze(0).expand_as(step_s)
    )
    agg = aggregate_cost_samples(
        j_samples,
        mode=risk_mode,
        alpha=alpha_val,
        beta=beta,
        lethal_prob_thresh=cfg.lethal_prob_thresh,
        use_lethal_gate=cfg.use_lethal_gate,
    )
    agg['step_mean'] = step_s.mean(dim=0)
    agg['slope_mean'] = slope_s.mean(dim=0)
    agg['rough_mean'] = rough_s.mean(dim=0)
    return agg


def calibrate_tail_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    max_fpr: float = 0.02,
) -> Dict[str, float]:
    """Select threshold maximizing F1 under FPR <= max_fpr on validation overflow/lethal pixels."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return {'threshold': 0.20, 'f1': 0.0, 'precision': 0.0, 'recall': 0.0, 'fpr': 0.0}

    grid = np.unique(np.concatenate([np.linspace(0.005, 0.50, 100), np.quantile(s[y], np.linspace(0.05, 0.95, 19))]))
    best = None
    best_fallback = None
    for thr in grid:
        pred = s >= float(thr)
        tp = float(np.sum(pred & y))
        fp = float(np.sum(pred & (~y)))
        fn = float(n_pos) - tp
        prec = tp / max(tp + fp, 1e-12)
        rec = tp / max(float(n_pos), 1e-12)
        fpr = fp / max(float(n_neg), 1e-12)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-12) if (tp > 0) else 0.0
        cand = {'threshold': float(thr), 'f1': float(f1), 'precision': float(prec), 'recall': float(rec), 'fpr': float(fpr)}
        if best_fallback is None or f1 > best_fallback['f1']:
            best_fallback = cand
        if fpr <= float(max_fpr):
            if best is None or (f1 > best['f1'] + 1e-9) or (abs(f1 - best['f1']) <= 1e-9 and rec > best['recall']):
                best = cand
    return best if best is not None else best_fallback
