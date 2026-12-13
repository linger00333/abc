"""Traversability v2 hazard operator (3x3 median denoising + 9x7 footprint trimmed step)."""
from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from protrav_ros.traversability import TraversabilityConfig, compute_cost_from_geometry


@dataclass
class TraversabilityV2Config:
    """Locked §6a traversability v2 thresholds and weights."""

    res_m: float = 0.03
    footprint_hw: Tuple[int, int] = (9, 7)
    h_clr_cm: float = 2.5
    theta_max_deg: float = 15.0
    r_max_cm: float = 1.2
    weights: Tuple[float, float, float] = (0.5, 0.3, 0.2)
    p_ovf_thresh: float = 0.50
    min_valid_frac: float = 0.5

    def to_base_cfg(self) -> TraversabilityConfig:
        return TraversabilityConfig(
            res_m=self.res_m,
            footprint_hw=self.footprint_hw,
            h_clr_cm=self.h_clr_cm,
            theta_max_deg=self.theta_max_deg,
            r_max_cm=self.r_max_cm,
            weights=self.weights,
            p_ovf_thresh=self.p_ovf_thresh,
        )


def median_filter_3x3_pred(mu: torch.Tensor) -> torch.Tensor:
    """Apply dense 3x3 median filter with replicate padding on predicted elevation maps."""
    squeeze_out = mu.ndim == 2
    y = mu.unsqueeze(0).float() if squeeze_out else mu.float()
    bsz, h, w = y.shape
    y_pad = F.pad(y.unsqueeze(1), (1, 1, 1, 1), mode='replicate')
    win = F.unfold(y_pad, kernel_size=3, padding=0)  # [B, 9, H*W]
    med = torch.median(win, dim=1).values.view(bsz, h, w)
    return med[0] if squeeze_out else med


def median_filter_3x3_gt(gt_cm: torch.Tensor, inrange_mask: torch.Tensor) -> torch.Tensor:
    """Apply masked 3x3 median filter over inrange_mask; preserve original value when <3 valid neighbors."""
    squeeze_out = gt_cm.ndim == 2
    y = gt_cm.unsqueeze(0).float() if squeeze_out else gt_cm.float()
    in_m = inrange_mask.unsqueeze(0).bool() if squeeze_out else inrange_mask.bool()
    bsz, h, w = y.shape

    y_clean = torch.where(in_m, y, torch.zeros_like(y)).unsqueeze(1)
    m_f = in_m.float().unsqueeze(1)
    y_pad = F.pad(y_clean, (1, 1, 1, 1), mode='constant', value=0.0)
    m_pad = F.pad(m_f, (1, 1, 1, 1), mode='constant', value=0.0)

    win_y = F.unfold(y_pad, kernel_size=3, padding=0)  # [B, 9, H*W]
    win_m = F.unfold(m_pad, kernel_size=3, padding=0) > 0.5  # [B, 9, H*W]
    n_win = win_m.sum(dim=1, dtype=torch.long)  # [B, H*W]

    win_inf = torch.where(win_m, win_y, torch.full_like(win_y, 1e9))
    sorted_y, _ = torch.sort(win_inf, dim=1)
    lo = ((n_win - 1) // 2).clamp(0, 8).unsqueeze(1)
    hi = (n_win // 2).clamp(0, 8).unsqueeze(1)
    med = 0.5 * (sorted_y.gather(1, lo).squeeze(1) + sorted_y.gather(1, hi).squeeze(1))

    replace_mask = in_m & (n_win.view(bsz, h, w) >= 3)
    out = torch.where(replace_mask, med.view(bsz, h, w), y)
    return out[0] if squeeze_out else out


def compute_pred_traversability_v2(
    mu: torch.Tensor,
    p_ovf: torch.Tensor,
    cfg: Optional[TraversabilityV2Config] = None,
) -> Dict[str, torch.Tensor]:
    """Compute prediction traversability under §6a v2 hazard definition (deterministic T=1 inputs)."""
    if cfg is None:
        cfg = TraversabilityV2Config()
    squeeze_out = mu.ndim == 2
    y_med = median_filter_3x3_pred(mu)
    y = y_med.unsqueeze(0) if y_med.ndim == 2 else y_med
    povf = p_ovf.unsqueeze(0).float() if squeeze_out else p_ovf.float()
    bsz, h, w = y.shape

    # Shift per-map mean to preserve shift invariance and reduce float32 cancellation
    y = y - y.mean(dim=(-2, -1), keepdim=True)
    fh, fw = int(cfg.footprint_hw[0]), int(cfg.footprint_hw[1])
    pt = fh // 2
    pb = fh - 1 - pt
    pl = fw // 2
    pr = fw - 1 - pl

    y_pad = F.pad(y.unsqueeze(1), (pl, pr, pt, pb), mode='replicate')
    y_win = F.unfold(y_pad, kernel_size=(fh, fw), padding=0)  # [B, fh*fw, H*W]

    res_cm = float(cfg.res_m) * 100.0
    dz = (torch.arange(fh, device=y.device, dtype=torch.float32) - 0.5 * (fh - 1)) * res_cm
    dx = (torch.arange(fw, device=y.device, dtype=torch.float32) - 0.5 * (fw - 1)) * res_cm
    zz = dz[:, None].expand(fh, fw).reshape(1, fh * fw, 1)
    xx = dx[None, :].expand(fh, fw).reshape(1, fh * fw, 1)
    szz = float((zz * zz).sum().item())
    sxx = float((xx * xx).sum().item())

    c0 = y_win.mean(dim=1, keepdim=True)
    gz = (y_win * zz).sum(dim=1, keepdim=True) / max(szz, 1e-12)
    gx = (y_win * xx).sum(dim=1, keepdim=True) / max(sxx, 1e-12)

    res = y_win - (c0 + gz * zz + gx * xx)  # [B, fh*fw, H*W]
    rough_cm = torch.sqrt((res * res).mean(dim=1).clamp_min(0.0)).view(bsz, h, w)
    gz_map = gz.squeeze(1).view(bsz, h, w)
    gx_map = gx.squeeze(1).view(bsz, h, w)
    slope_deg = torch.atan(torch.sqrt((gz_map * gz_map + gx_map * gx_map).clamp_min(0.0))) * (180.0 / math.pi)

    top2 = torch.topk(res, k=2, dim=1, largest=True).values[:, 1]
    bot2 = torch.topk(res, k=2, dim=1, largest=False).values[:, 1]
    step_fp = (top2 - bot2).view(bsz, h, w)

    ovf_lethal = povf > float(cfg.p_ovf_thresh)
    base_cfg = cfg.to_base_cfg()
    cost, lethal = compute_cost_from_geometry(step_fp, slope_deg, rough_cm, base_cfg, ovf_lethal_mask=ovf_lethal)
    step_lethal = step_fp > float(cfg.h_clr_cm)
    slope_lethal = slope_deg > float(cfg.theta_max_deg)

    out = {
        'cost': cost,
        'lethal': lethal,
        'step_fp': step_fp,
        'slope_deg': slope_deg,
        'rough_cm': rough_cm,
        'ovf_lethal': ovf_lethal,
        'step_lethal': step_lethal,
        'slope_lethal': slope_lethal,
        'non_ovf_lethal': step_lethal | slope_lethal,
    }
    if squeeze_out:
        return {k: v[0] for k, v in out.items()}
    return out


def compute_gt_traversability_v2(
    gt_cm: torch.Tensor,
    inrange_mask: torch.Tensor,
    overflow_mask: torch.Tensor,
    cfg: Optional[TraversabilityV2Config] = None,
) -> Dict[str, torch.Tensor]:
    """Compute masked GT traversability under §6a v2 hazard definition."""
    if cfg is None:
        cfg = TraversabilityV2Config()
    squeeze_out = gt_cm.ndim == 2
    y_med = median_filter_3x3_gt(gt_cm, inrange_mask)
    y = y_med.unsqueeze(0) if y_med.ndim == 2 else y_med
    in_m = inrange_mask.unsqueeze(0).bool() if squeeze_out else inrange_mask.bool()
    ovf_m = overflow_mask.unsqueeze(0).bool() if squeeze_out else overflow_mask.bool()
    bsz, h, w = y.shape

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

    k_geom = torch.stack([ones, zz, xx, zz * zz, zz * xx, xx * xx], dim=0).unsqueeze(1)
    k_rhs = torch.stack([ones, zz, xx], dim=0).unsqueeze(1)

    in_f = in_m.float().unsqueeze(1)
    y_in = torch.where(in_m, y, torch.zeros_like(y)).unsqueeze(1)
    in_pad = F.pad(in_f, (pl, pr, pt, pb), mode='constant', value=0.0)
    y_pad = F.pad(y_in, (pl, pr, pt, pb), mode='constant', value=0.0)

    g_stats = F.conv2d(in_pad, k_geom)  # [B, 6, H, W]
    r_stats = F.conv2d(y_pad, k_rhs)    # [B, 3, H, W]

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
    rhs = r_stats.permute(0, 2, 3, 1).contiguous()

    min_cnt = max(4.0, float(cfg.min_valid_frac) * float(fh * fw))
    det = torch.linalg.det(mat)
    plane_ok = in_m & (n_cnt >= min_cnt) & (det.abs() > 1e-4)

    eye3 = torch.eye(3, device=y.device, dtype=torch.float32).view(1, 1, 1, 3, 3)
    mat_safe = torch.where(plane_ok[..., None, None], mat, eye3)
    rhs_safe = torch.where(plane_ok[..., None], rhs, torch.zeros_like(rhs))
    beta = torch.linalg.solve(mat_safe, rhs_safe.unsqueeze(-1)).squeeze(-1)  # [B, H, W, 3]

    c0 = torch.where(plane_ok, beta[..., 0], torch.zeros_like(n_cnt))
    gz = torch.where(plane_ok, beta[..., 1], torch.zeros_like(n_cnt))
    gx = torch.where(plane_ok, beta[..., 2], torch.zeros_like(n_cnt))
    slope_deg = torch.atan(torch.sqrt((gz * gz + gx * gx).clamp_min(0.0))) * (180.0 / math.pi)

    win_y = F.unfold(y_pad, kernel_size=(fh, fw), padding=0)  # [B, K, H*W]
    win_m = F.unfold(in_pad, kernel_size=(fh, fw), padding=0) > 0.5  # [B, K, H*W]
    zz_flat = zz.reshape(1, fh * fw, 1)
    xx_flat = xx.reshape(1, fh * fw, 1)
    y_hat = c0.view(bsz, 1, h * w) + gz.view(bsz, 1, h * w) * zz_flat + gx.view(bsz, 1, h * w) * xx_flat
    res = win_y - y_hat

    n_safe = n_cnt.view(bsz, h * w).clamp_min(1.0)
    res_sq = torch.where(win_m, res * res, torch.zeros_like(res)).sum(dim=1)
    rough_cm = torch.where(plane_ok, torch.sqrt((res_sq / n_safe).clamp_min(0.0)).view(bsz, h, w), torch.zeros_like(n_cnt))

    res_for_max = torch.where(win_m, res, torch.full_like(res, -1e9))
    res_for_min = torch.where(win_m, res, torch.full_like(res, 1e9))
    top2 = torch.topk(res_for_max, k=2, dim=1, largest=True).values[:, 1]
    bot2 = torch.topk(res_for_min, k=2, dim=1, largest=False).values[:, 1]
    step_fp = torch.where(plane_ok, (top2 - bot2).view(bsz, h, w), torch.zeros_like(n_cnt))

    base_cfg = cfg.to_base_cfg()
    cost_raw, _ = compute_cost_from_geometry(step_fp, slope_deg, rough_cm, base_cfg, ovf_lethal_mask=ovf_m)

    step_lethal = plane_ok & (step_fp > float(cfg.h_clr_cm))
    slope_lethal = plane_ok & (slope_deg > float(cfg.theta_max_deg))
    non_ovf_lethal = step_lethal | slope_lethal
    ovf_lethal = ovf_m
    lethal = non_ovf_lethal | ovf_lethal
    eval_valid = plane_ok | ovf_m
    cost = torch.where(eval_valid, cost_raw, torch.zeros_like(cost_raw))

    out = {
        'cost': cost,
        'lethal': lethal,
        'eval_valid_mask': eval_valid,
        'plane_valid': plane_ok,
        'step_fp': step_fp,
        'slope_deg': slope_deg,
        'rough_cm': rough_cm,
        'step_lethal': step_lethal,
        'slope_lethal': slope_lethal,
        'ovf_lethal': ovf_lethal,
        'non_ovf_lethal': non_ovf_lethal,
    }
    if squeeze_out:
        return {k: v[0] for k, v in out.items()}
    return out
