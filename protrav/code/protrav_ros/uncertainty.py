"""FP32 uncertainty extraction, LBFGS temperature calibration, and probabilistic metrics."""
import math
import numpy as np
import torch
import torch.nn.functional as F

from protrav_ros.array_utils import to_numpy, to_torch


def make_bin_centers(num_bins: int = 80, elev_max_cm: float = 20.0, cla_res_cm: float = 0.5) -> np.ndarray:
    """Ordered descending bin centers matching RoadBEV/EF-Elev convention: k=0 highest, k=K-1 lowest."""
    return (elev_max_cm - 0.5 * cla_res_cm - np.arange(num_bins, dtype=np.float32) * cla_res_cm)


def encode_gt_bins(gt_cm: np.ndarray, num_bins: int = 80, elev_max_cm: float = 20.0, cla_res_cm: float = 0.5) -> np.ndarray:
    """Encode continuous elevation in cm into descending categorical bin indices [0, K-1]."""
    eps = 1e-4
    clipped = np.clip(gt_cm, -elev_max_cm + eps, elev_max_cm - eps)
    idx_asc = np.floor((clipped + elev_max_cm) / cla_res_cm).astype(np.int64)
    return np.clip(num_bins - 1 - idx_asc, 0, num_bins - 1)


def logits_to_moments(logits: torch.Tensor, bin_centers: torch.Tensor, temperature=1.0):
    """Compute calibrated probabilities, expectation mu, std sigma, entropy H, and overflow prob."""
    z = logits.float()
    if isinstance(temperature, torch.Tensor):
        t = temperature.to(device=z.device, dtype=torch.float32)
    else:
        t = float(temperature)
    probs = F.softmax(z / t, dim=1)
    c = bin_centers.to(device=z.device, dtype=torch.float32).view(1, -1, 1, 1)
    mu = (probs * c).sum(dim=1)
    var = (probs * (c - mu.unsqueeze(1)) ** 2).sum(dim=1)
    sigma = torch.sqrt(var.clamp_min(1e-8))
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=1)
    p_ovf = probs[:, 0] + probs[:, -1]
    return {'probs': probs, 'mu': mu, 'sigma': sigma, 'entropy': entropy, 'p_ovf': p_ovf}


def fit_scalar_temperature(logits_flat: torch.Tensor, targets_flat: torch.Tensor, init_t: float = 1.0) -> float:
    """Fit scalar temperature T > 0 on flattened [N, K] logits and [N] int64 targets using LBFGS."""
    if logits_flat.numel() == 0:
        return 1.0
    z = logits_flat.float()
    y = targets_flat.long()
    device = z.device
    log_t = torch.nn.Parameter(torch.tensor([math.log(init_t)], device=device, dtype=torch.float32))
    opt = torch.optim.LBFGS([log_t], lr=0.25, max_iter=60, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        t = log_t.clamp(math.log(0.1), math.log(10.0)).exp()
        loss = F.cross_entropy(z / t, y, reduction='mean')
        loss.backward()
        return loss

    opt.step(closure)
    t_val = float(log_t.detach().clamp(math.log(0.1), math.log(10.0)).exp().item())
    return t_val


def fit_distance_temperature(
    logits_flat: torch.Tensor,
    targets_flat: torch.Tensor,
    z_flat: torch.Tensor,
    z_edges,
):
    """Fit separate scalar temperature T_b for each distance band [z_edges[b], z_edges[b+1])."""
    temps = []
    for i in range(len(z_edges) - 1):
        z0, z1 = float(z_edges[i]), float(z_edges[i + 1])
        if i == len(z_edges) - 2:
            m = (z_flat >= z0) & (z_flat <= z1 + 1e-6)
        else:
            m = (z_flat >= z0) & (z_flat < z1)
        if int(m.sum()) < 50:
            temps.append(1.0)
        else:
            temps.append(fit_scalar_temperature(logits_flat[m], targets_flat[m]))
    return temps


def build_temperature_map(z_coords: np.ndarray, z_edges, temps) -> torch.Tensor:
    """Build [1, 1, H_bev, W_bev] temperature tensor from distance edges and fitted T_b."""
    t_map = np.ones_like(z_coords, dtype=np.float32)
    for i in range(len(z_edges) - 1):
        z0, z1 = float(z_edges[i]), float(z_edges[i + 1])
        if i == len(z_edges) - 2:
            m = (z_coords >= z0) & (z_coords <= z1 + 1e-6)
        else:
            m = (z_coords >= z0) & (z_coords < z1)
        t_map[m] = float(temps[i])
    return to_torch(t_map, dtype=torch.float32)[None, None, :, :]


def binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact Mann-Whitney AUROC without sklearn/scipy dependency (handles ties via average ranks)."""
    labels = labels.astype(bool)
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(scores, kind='mergesort')
    s_sorted = scores[order]
    l_sorted = labels[order]

    n = len(scores)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = ranks[l_sorted].sum()
    return float((sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def _norm_cdf_np(x: np.ndarray) -> np.ndarray:
    # Fast Abramowitz & Stegun / vector erf fallback via torch.erf on CPU
    return to_numpy(torch.erf(to_torch(x / math.sqrt(2.0), dtype=torch.float32))) * 0.5 + 0.5


def compute_discrete_crps(probs_nk: np.ndarray, gt_n: np.ndarray, bin_centers: np.ndarray, cla_res_cm: float = 0.5) -> float:
    """Exact discrete CRPS for ordered descending bin centers using CDF integral.

    Note: bin_centers are descending (+19.75 .. -19.75). Reversing along K gives ascending order.
    CRPS = sum_{k=0}^{K-2} (F_asc(k) - 1[y <= c_asc(k)])^2 * cla_res_cm.
    """
    p_asc = probs_nk[:, ::-1].astype(np.float64)
    c_asc = bin_centers[::-1].astype(np.float64)
    cdf = np.cumsum(p_asc, axis=1)[:, :-1]  # [N, K-1]
    ind = (gt_n[:, None] <= c_asc[None, :-1]).astype(np.float64)
    crps = np.sum((cdf - ind) ** 2, axis=1) * float(cla_res_cm)
    return float(np.mean(crps))


def compute_ece_cdf(probs_nk: np.ndarray, gt_n: np.ndarray, bin_centers: np.ndarray, cla_res_cm: float = 0.5, n_quantiles: int = 9) -> float:
    """Continuous PIT calibration error using smoothed bin-CDF interpolation."""
    p_asc = probs_nk[:, ::-1].astype(np.float64)
    c_asc = bin_centers[::-1].astype(np.float64)
    half = 0.5 * float(cla_res_cm)
    edges = np.concatenate([[c_asc[0] - half], c_asc + half])  # K+1 ascending edges
    cdf_nodes = np.concatenate([np.zeros((len(gt_n), 1), dtype=np.float64), np.cumsum(p_asc, axis=1)], axis=1)

    # Locate bin k containing gt_n and linearly interpolate PIT within bin [edges[k], edges[k+1]]
    k = np.clip(np.floor((gt_n - edges[0]) / cla_res_cm).astype(np.int64), 0, len(c_asc) - 1)
    idx = np.arange(len(gt_n))
    frac = np.clip((gt_n - edges[k]) / cla_res_cm, 0.0, 1.0)
    pit = cdf_nodes[idx, k] + frac * p_asc[idx, k]

    qs = np.linspace(0.1, 0.9, n_quantiles)
    errs = [abs(float(np.mean(pit <= q)) - q) for q in qs]
    return float(np.mean(errs))


def compute_ece_conf(probs_nk: np.ndarray, bin_idx_n: np.ndarray, n_bins: int = 15) -> float:
    """Standard 15-bin top-1 classification Expected Calibration Error (ECE)."""
    conf = np.max(probs_nk, axis=1)
    pred = np.argmax(probs_nk, axis=1)
    acc = (pred == bin_idx_n).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(conf)
    for i in range(n_bins):
        if i == n_bins - 1:
            m = (conf >= edges[i]) & (conf <= edges[i + 1])
        else:
            m = (conf >= edges[i]) & (conf < edges[i + 1])
        if np.any(m):
            ece += (float(np.sum(m)) / n) * abs(float(np.mean(acc[m])) - float(np.mean(conf[m])))
    return float(ece)


def compute_ece_gauss(mu_n: np.ndarray, sigma_n: np.ndarray, gt_n: np.ndarray, n_quantiles: int = 9) -> float:
    """Regression Gaussian-interval calibration error across nominal confidence levels q in 0.1..0.9."""
    z = (gt_n - mu_n) / np.maximum(sigma_n, 1e-6)
    pit = _norm_cdf_np(z)
    qs = np.linspace(0.1, 0.9, n_quantiles)
    errs = [abs(float(np.mean(pit <= q)) - q) for q in qs]
    return float(np.mean(errs))


def compute_ause_mae(mu_n: np.ndarray, sigma_n: np.ndarray, gt_n: np.ndarray, n_steps: int = 20) -> float:
    """Area Under Sparsification Error (AUSE) using MAE as base error metric."""
    err = np.abs(mu_n - gt_n).astype(np.float64)
    n = len(err)
    order_unc = np.argsort(-sigma_n, kind='mergesort')
    order_ora = np.argsort(-err, kind='mergesort')
    err_unc = err[order_unc]
    err_ora = err[order_ora]

    # Prefix sums from the end (remaining pixels after removing top f fraction)
    cs_unc = np.cumsum(err_unc[::-1])[::-1]
    cs_ora = np.cumsum(err_ora[::-1])[::-1]
    base_mae = float(err.mean())
    if base_mae <= 1e-9:
        return 0.0

    fracs = np.linspace(0.0, 0.95, n_steps)
    diffs = []
    for f in fracs:
        drop = min(int(round(f * n)), n - 1)
        rem = n - drop
        mae_u = float(cs_unc[drop]) / rem
        mae_o = float(cs_ora[drop]) / rem
        diffs.append((mae_u - mae_o) / base_mae)
    return float(np.mean(diffs))


class UncertaintyAccumulator:
    """Streaming accumulator for pixel-level probabilistic metrics and frame-level accuracy."""

    def __init__(self, bin_centers: np.ndarray, cla_res_cm: float = 0.5, max_pixels_for_auroc: int = 500000, seed: int = 0):
        self.bin_centers = np.asarray(bin_centers, dtype=np.float32)
        self.cla_res_cm = float(cla_res_cm)
        self.max_pixels = int(max_pixels_for_auroc)
        self.rng = np.random.default_rng(seed)

        self.frame_rows = []
        self.n_in = 0
        self.nll_sum = 0.0
        self.crps_sum = 0.0

        self.conf_sum = np.zeros(15, dtype=np.float64)
        self.acc_sum = np.zeros(15, dtype=np.float64)
        self.conf_cnt = np.zeros(15, dtype=np.int64)

        self.qs = np.linspace(0.1, 0.9, 9)
        self.pit_cdf_cnt = np.zeros(9, dtype=np.int64)
        self.pit_gauss_cnt = np.zeros(9, dtype=np.int64)

        # Reservoir sample for AUSE and AUROC
        self.err_buf = []
        self.sig_buf = []
        self.ovf_p_buf = []
        self.ovf_y_buf = []
        self.ovf_t15_buf = []
        self.ovf_t18_buf = []
        self.tail15_mask = np.abs(self.bin_centers) >= 15.0
        self.tail18_mask = np.abs(self.bin_centers) >= 18.0

    def update_batch(
        self,
        probs: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        p_ovf: torch.Tensor,
        gt_cm: torch.Tensor,
        bin_idx: torch.Tensor,
        inrange_mask: torch.Tensor,
        sup_mask: torch.Tensor = None,
        overflow_mask: torch.Tensor = None,
        sample_ids=None,
    ):
        probs_np = to_numpy(probs)
        mu_np = to_numpy(mu)
        sig_np = to_numpy(sigma)
        povf_np = to_numpy(p_ovf)
        gt_np = to_numpy(gt_cm)
        bidx_np = to_numpy(bin_idx)
        in_np = to_numpy(inrange_mask).astype(bool)

        b = probs_np.shape[0]
        for i in range(b):
            m = in_np[i]
            if np.any(m):
                e = mu_np[i][m].astype(np.float64) - gt_np[i][m].astype(np.float64)
                self.frame_rows.append({
                    'sample_id': sample_ids[i] if sample_ids is not None else str(len(self.frame_rows)),
                    'MAE_cm': float(np.abs(e).mean()),
                    'RMSE_cm': float(np.sqrt((e * e).mean())),
                    'GT0p5_pct': float((np.abs(e) > 0.5).mean() * 100.0),
                    'inrange_cells': int(m.sum()),
                })

        # Pixel-level in-range metrics
        if np.any(in_np):
            p_flat = probs_np.transpose(0, 2, 3, 1)[in_np]  # [N, K]
            y_flat = gt_np[in_np].astype(np.float64)
            y_bin = bidx_np[in_np].astype(np.int64)
            mu_flat = mu_np[in_np].astype(np.float64)
            sig_flat = sig_np[in_np].astype(np.float64)
            n = len(y_flat)
            self.n_in += n

            # NLL
            p_true = np.clip(p_flat[np.arange(n), y_bin], 1e-12, 1.0)
            self.nll_sum += float(-np.log(p_true).sum())

            # CRPS
            p_asc = p_flat[:, ::-1].astype(np.float64)
            c_asc = self.bin_centers[::-1].astype(np.float64)
            cdf = np.cumsum(p_asc, axis=1)[:, :-1]
            ind = (y_flat[:, None] <= c_asc[None, :-1]).astype(np.float64)
            self.crps_sum += float((np.sum((cdf - ind) ** 2, axis=1) * self.cla_res_cm).sum())

            # ECE_conf bins
            conf = np.max(p_flat, axis=1)
            pred_b = np.argmax(p_flat, axis=1)
            acc = (pred_b == y_bin).astype(np.float64)
            b_ids = np.clip(np.floor(conf * 15.0).astype(np.int64), 0, 14)
            for bi in range(15):
                mb = b_ids == bi
                if np.any(mb):
                    self.conf_cnt[bi] += int(mb.sum())
                    self.conf_sum[bi] += float(conf[mb].sum())
                    self.acc_sum[bi] += float(acc[mb].sum())

            # PIT CDF & Gauss ECE
            half = 0.5 * self.cla_res_cm
            edges0 = c_asc[0] - half
            cdf_nodes = np.concatenate([np.zeros((n, 1), dtype=np.float64), np.cumsum(p_asc, axis=1)], axis=1)
            kk = np.clip(np.floor((y_flat - edges0) / self.cla_res_cm).astype(np.int64), 0, len(c_asc) - 1)
            frac = np.clip((y_flat - (edges0 + kk * self.cla_res_cm)) / self.cla_res_cm, 0.0, 1.0)
            pit_cdf = cdf_nodes[np.arange(n), kk] + frac * p_asc[np.arange(n), kk]
            pit_gauss = _norm_cdf_np((y_flat - mu_flat) / np.maximum(sig_flat, 1e-6))
            for qi, q in enumerate(self.qs):
                self.pit_cdf_cnt[qi] += int((pit_cdf <= q).sum())
                self.pit_gauss_cnt[qi] += int((pit_gauss <= q).sum())

            self.err_buf.append(np.abs(mu_flat - y_flat).astype(np.float32))
            self.sig_buf.append(sig_flat.astype(np.float32))

        if sup_mask is not None and overflow_mask is not None:
            sup_np = to_numpy(sup_mask).astype(bool)
            ovf_np = to_numpy(overflow_mask).astype(bool)
            if np.any(sup_np):
                self.ovf_p_buf.append(povf_np[sup_np].astype(np.float32))
                self.ovf_y_buf.append(ovf_np[sup_np].astype(np.uint8))
                self.ovf_t15_buf.append(probs_np[:, self.tail15_mask].sum(axis=1)[sup_np].astype(np.float32))
                self.ovf_t18_buf.append(probs_np[:, self.tail18_mask].sum(axis=1)[sup_np].astype(np.float32))

    def summarize(self) -> dict:
        assert self.n_in > 0 and self.frame_rows, 'No valid samples accumulated'
        out = {
            'frames': len(self.frame_rows),
            'inrange_pixels': self.n_in,
            'MAE_cm': float(np.mean([r['MAE_cm'] for r in self.frame_rows])),
            'RMSE_cm': float(np.mean([r['RMSE_cm'] for r in self.frame_rows])),
            'GT0p5_pct': float(np.mean([r['GT0p5_pct'] for r in self.frame_rows])),
            'NLL': self.nll_sum / self.n_in,
            'CRPS_cm': self.crps_sum / self.n_in,
        }

        ece_conf = 0.0
        for bi in range(15):
            if self.conf_cnt[bi] > 0:
                ece_conf += (self.conf_cnt[bi] / self.n_in) * abs(
                    (self.acc_sum[bi] / self.conf_cnt[bi]) - (self.conf_sum[bi] / self.conf_cnt[bi])
                )
        out['ECE_conf'] = float(ece_conf)
        out['ECE_cdf'] = float(np.mean(np.abs(self.pit_cdf_cnt / self.n_in - self.qs)))
        out['ECE_gauss'] = float(np.mean(np.abs(self.pit_gauss_cnt / self.n_in - self.qs)))

        err_all = np.concatenate(self.err_buf)
        sig_all = np.concatenate(self.sig_buf)
        if len(err_all) > self.max_pixels:
            idx = self.rng.choice(len(err_all), size=self.max_pixels, replace=False)
            err_s = err_all[idx]
            sig_s = sig_all[idx]
        else:
            err_s = err_all
            sig_s = sig_all

        out['AUSE_MAE'] = compute_ause_mae(err_s, sig_s, np.zeros_like(err_s))
        out['AUROC_err_gt1cm'] = binary_auroc(sig_s, err_s > 1.0)
        out['AUROC_err_gt2cm'] = binary_auroc(sig_s, err_s > 2.0)

        if self.ovf_p_buf:
            ovf_p = np.concatenate(self.ovf_p_buf)
            ovf_y = np.concatenate(self.ovf_y_buf).astype(bool)
            ovf_t15 = np.concatenate(self.ovf_t15_buf)
            ovf_t18 = np.concatenate(self.ovf_t18_buf)
            n_ovf = int(ovf_y.sum())
            out['overflow_pixels'] = n_ovf
            if n_ovf > 0:
                out['Overflow_Recall@0.5'] = float((ovf_p[ovf_y] > 0.5).mean())
                out['Overflow_Recall@0.2'] = float((ovf_p[ovf_y] > 0.2).mean())
                out['Overflow_Recall@0.10'] = float((ovf_p[ovf_y] > 0.10).mean())
                out['Overflow_Recall@0.05'] = float((ovf_p[ovf_y] > 0.05).mean())
                out['Tail15_Recall@0.5'] = float((ovf_t15[ovf_y] > 0.5).mean())
                out['Tail15_Recall@0.2'] = float((ovf_t15[ovf_y] > 0.2).mean())
                out['Tail18_Recall@0.5'] = float((ovf_t18[ovf_y] > 0.5).mean())
                out['Tail18_Recall@0.2'] = float((ovf_t18[ovf_y] > 0.2).mean())
                if len(ovf_p) > self.max_pixels:
                    pos_idx = np.flatnonzero(ovf_y)
                    neg_idx = np.flatnonzero(~ovf_y)
                    n_neg_keep = min(len(neg_idx), max(1, self.max_pixels - len(pos_idx)))
                    neg_keep = self.rng.choice(neg_idx, size=n_neg_keep, replace=False)
                    keep = np.concatenate([pos_idx, neg_keep])
                    out['Overflow_AUROC'] = binary_auroc(ovf_p[keep], ovf_y[keep])
                    out['Tail15_AUROC'] = binary_auroc(ovf_t15[keep], ovf_y[keep])
                    out['Tail18_AUROC'] = binary_auroc(ovf_t18[keep], ovf_y[keep])
                else:
                    out['Overflow_AUROC'] = binary_auroc(ovf_p, ovf_y)
                    out['Tail15_AUROC'] = binary_auroc(ovf_t15, ovf_y)
                    out['Tail18_AUROC'] = binary_auroc(ovf_t18, ovf_y)
            else:
                out['Overflow_Recall@0.5'] = float('nan')
                out['Overflow_Recall@0.2'] = float('nan')
                out['Overflow_Recall@0.10'] = float('nan')
                out['Overflow_Recall@0.05'] = float('nan')
                out['Overflow_AUROC'] = float('nan')
                out['Tail15_Recall@0.5'] = float('nan')
                out['Tail15_Recall@0.2'] = float('nan')
                out['Tail15_AUROC'] = float('nan')
                out['Tail18_Recall@0.5'] = float('nan')
                out['Tail18_Recall@0.2'] = float('nan')
                out['Tail18_AUROC'] = float('nan')

        return out


# ---------------------------------------------------------------------------
# Phase 3: PIT Spatial Correlation Fitting & Gaussian Copula Propagation
# ---------------------------------------------------------------------------

def compute_pit_grid(
    probs: torch.Tensor,
    gt_cm: torch.Tensor,
    elev_min_cm: float = -20.0,
    cla_res_cm: float = 0.5,
    eps: float = 1e-5,
):
    """Compute continuous PIT U in (0, 1) and Gaussian normal scores Z = Phi^{-1}(U) on a 2D BEV grid.

    Args:
        probs: [B, K, H, W] or [K, H, W] calibrated probabilities in descending elevation order.
        gt_cm: [B, H, W] or [H, W] continuous ground-truth elevations in cm.
    Returns:
        pit: [B, H, W] (or [H, W]) float32 in [eps, 1 - eps]
        z_score: same shape float32 Gaussian normal scores
    """
    single = probs.ndim == 3
    if single:
        probs = probs.unsqueeze(0)
        gt_cm = gt_cm.unsqueeze(0)

    p_asc = torch.flip(probs.float(), dims=[1])  # [B, K, H, W] ascending
    k_bins = p_asc.shape[1]
    cdf_hi = torch.cumsum(p_asc, dim=1)
    cdf_lo = cdf_hi - p_asc

    idx = torch.floor((gt_cm.float() - float(elev_min_cm)) / float(cla_res_cm)).long().clamp(0, k_bins - 1)
    idx_u = idx.unsqueeze(1)
    lo_val = torch.gather(cdf_lo, 1, idx_u).squeeze(1)
    pk_val = torch.gather(p_asc, 1, idx_u).squeeze(1)

    edge_lo = float(elev_min_cm) + idx.float() * float(cla_res_cm)
    frac = ((gt_cm.float() - edge_lo) / float(cla_res_cm)).clamp(0.0, 1.0)
    pit = (lo_val + frac * pk_val).clamp(float(eps), 1.0 - float(eps))
    z_score = math.sqrt(2.0) * torch.erfinv(2.0 * pit - 1.0)

    if single:
        return pit[0], z_score[0]
    return pit, z_score


class SpatialCorrelationAccumulator:
    """Accumulates empirical spatial lag correlations of PIT normal scores across validation frames."""

    def __init__(self, max_lag_cells: int = 10, res_m: float = 0.03):
        self.max_lag = int(max_lag_cells)
        self.res_m = float(res_m)
        # Canonical half-plane lags (dr, dc) to avoid double counting
        self.lags = []
        for dr in range(0, self.max_lag + 1):
            c_start = 1 if dr == 0 else -self.max_lag
            for dc in range(c_start, self.max_lag + 1):
                d = math.hypot(dr, dc)
                if 0.0 < d <= self.max_lag + 1e-6:
                    self.lags.append((dr, dc, d))
        self.stats = {
            (dr, dc): {'n': 0, 'sx': 0.0, 'sy': 0.0, 'sxx': 0.0, 'syy': 0.0, 'sxy': 0.0}
            for dr, dc, _ in self.lags
        }

    def update(self, z_score: torch.Tensor, valid_mask: torch.Tensor):
        """Update with [B, H, W] or [H, W] PIT normal-score tensor and boolean in-range valid mask."""
        if z_score.ndim == 2:
            z_score = z_score.unsqueeze(0)
            valid_mask = valid_mask.unsqueeze(0)
        z_f = z_score.detach().float()
        m_b = valid_mask.detach().bool()
        _, h, w = z_f.shape

        for dr, dc, _ in self.lags:
            r0_a, r1_a = 0, h - dr
            r0_b, r1_b = dr, h
            if dc >= 0:
                c0_a, c1_a = 0, w - dc
                c0_b, c1_b = dc, w
            else:
                c0_a, c1_a = -dc, w
                c0_b, c1_b = 0, w + dc
            if r1_a <= r0_a or c1_a <= c0_a:
                continue

            ma = m_b[:, r0_a:r1_a, c0_a:c1_a]
            mb = m_b[:, r0_b:r1_b, c0_b:c1_b]
            both = ma & mb
            cnt = int(both.sum().item())
            if cnt == 0:
                continue
            xa = z_f[:, r0_a:r1_a, c0_a:c1_a][both].double()
            xb = z_f[:, r0_b:r1_b, c0_b:c1_b][both].double()
            st = self.stats[(dr, dc)]
            st['n'] += cnt
            st['sx'] += float(xa.sum().item())
            st['sy'] += float(xb.sum().item())
            st['sxx'] += float((xa * xa).sum().item())
            st['syy'] += float((xb * xb).sum().item())
            st['sxy'] += float((xa * xb).sum().item())

    @staticmethod
    def _fit_rbf_length(dist_arr: np.ndarray, rho_arr: np.ndarray, w_arr: np.ndarray):
        """Fit rho(d) = exp(-d^2 / (2 * ell^2)) via global grid + golden-section search."""
        if len(dist_arr) == 0:
            return 2.0, float('nan')
        d2 = dist_arr * dist_arr
        w = w_arr / np.maximum(w_arr.sum(), 1e-12)

        def loss(ell: float) -> float:
            pred = np.exp(-0.5 * d2 / (ell * ell))
            return float(np.sum(w * (pred - rho_arr) ** 2))

        grid = np.geomspace(0.25, 30.0, 240)
        losses = np.array([loss(float(e)) for e in grid])
        best_i = int(np.argmin(losses))
        lo = float(grid[max(0, best_i - 1)])
        hi = float(grid[min(len(grid) - 1, best_i + 1)])
        phi = 0.5 * (math.sqrt(5.0) - 1.0)
        for _ in range(40):
            m1 = hi - phi * (hi - lo)
            m2 = lo + phi * (hi - lo)
            if loss(m1) < loss(m2):
                hi = m2
            else:
                lo = m1
        ell_best = 0.5 * (lo + hi)
        pred_best = np.exp(-0.5 * d2 / (ell_best * ell_best))
        ss_res = float(np.sum(w * (rho_arr - pred_best) ** 2))
        rho_mean = float(np.sum(w * rho_arr))
        ss_tot = float(np.sum(w * (rho_arr - rho_mean) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12) if ss_tot > 1e-12 else 1.0
        return float(ell_best), float(r2)

    def fit(self) -> dict:
        """Compute empirical correlation curve and fit isotropic + axis-aligned RBF length scales."""
        # Group by rounded Euclidean distance (cells)
        by_dist = {}
        z_dists, z_rhos, z_ws = [], [], []
        x_dists, x_rhos, x_ws = [], [], []

        for (dr, dc), st in self.stats.items():
            n = st['n']
            if n < 50:
                continue
            mx = st['sx'] / n
            my = st['sy'] / n
            vx = max(st['sxx'] / n - mx * mx, 1e-12)
            vy = max(st['syy'] / n - my * my, 1e-12)
            cov = st['sxy'] / n - mx * my
            rho = max(-1.0, min(1.0, cov / math.sqrt(vx * vy)))
            d = math.hypot(dr, dc)
            d_key = round(d, 4)
            if d_key not in by_dist:
                by_dist[d_key] = {'w': 0.0, 'wr': 0.0}
            by_dist[d_key]['w'] += float(n)
            by_dist[d_key]['wr'] += float(n) * rho
            if dc == 0 and dr > 0:
                z_dists.append(float(dr))
                z_rhos.append(rho)
                z_ws.append(float(n))
            elif dr == 0 and dc > 0:
                x_dists.append(float(dc))
                x_rhos.append(rho)
                x_ws.append(float(n))

        d_keys = sorted(by_dist.keys())
        dist_arr = np.array(d_keys, dtype=np.float64)
        rho_arr = np.array([by_dist[k]['wr'] / by_dist[k]['w'] for k in d_keys], dtype=np.float64)
        w_arr = np.array([by_dist[k]['w'] for k in d_keys], dtype=np.float64)

        # Weight equally across distance bins (capped by log(n)) so far lags aren't drowned out by lag-1 count
        w_fit = np.sqrt(np.maximum(w_arr, 1.0))
        ell_cells, r2 = self._fit_rbf_length(dist_arr, rho_arr, w_fit)
        ell_z_cells, r2_z = self._fit_rbf_length(
            np.array(z_dists, dtype=np.float64),
            np.array(z_rhos, dtype=np.float64),
            np.sqrt(np.maximum(np.array(z_ws, dtype=np.float64), 1.0)),
        )
        ell_x_cells, r2_x = self._fit_rbf_length(
            np.array(x_dists, dtype=np.float64),
            np.array(x_rhos, dtype=np.float64),
            np.sqrt(np.maximum(np.array(x_ws, dtype=np.float64), 1.0)),
        )

        # Summarize integer-cell lag curve for reporting
        curve = []
        for k_d, r_v, n_v in zip(dist_arr, rho_arr, w_arr):
            if abs(k_d - round(k_d)) < 0.06 or k_d <= 3.0:
                curve.append({
                    'dist_cells': float(k_d),
                    'dist_m': float(k_d * self.res_m),
                    'emp_rho': float(r_v),
                    'fit_rho': float(math.exp(-0.5 * (k_d / ell_cells) ** 2)),
                    'pairs': int(n_v),
                })

        return {
            'ell_cells': float(ell_cells),
            'ell_m': float(ell_cells * self.res_m),
            'r2': float(r2),
            'ell_z_cells': float(ell_z_cells),
            'ell_z_m': float(ell_z_cells * self.res_m),
            'r2_z': float(r2_z),
            'ell_x_cells': float(ell_x_cells),
            'ell_x_m': float(ell_x_cells * self.res_m),
            'r2_x': float(r2_x),
            'res_m': float(self.res_m),
            'curve': curve,
        }


def inverse_cdf_elevation(
    probs: torch.Tensor,
    u: torch.Tensor,
    elev_min_cm: float = -20.0,
    cla_res_cm: float = 0.5,
) -> torch.Tensor:
    """Piecewise-linear inverse CDF mapping U in (0, 1) to continuous elevation realizations (cm).

    Args:
        probs: [K, H, W] calibrated probabilities in descending bin order.
        u: [M, H, W] uniform quantiles in (0, 1).
    Returns:
        samples_cm: [M, H, W] float32 elevation realizations in cm.
    """
    p_asc = torch.flip(probs.float(), dims=[0])  # [K, H, W]
    k_bins, h, w = p_asc.shape
    m_cnt = u.shape[0]
    n_cells = h * w

    p_flat = p_asc.reshape(k_bins, n_cells).transpose(0, 1).contiguous()  # [N, K]
    cdf_hi = torch.cumsum(p_flat, dim=1)
    cdf_hi[:, -1] = 1.0
    cdf_lo = cdf_hi - p_flat

    u_flat = u.float().clamp(1e-6, 1.0 - 1e-6).reshape(m_cnt, n_cells).transpose(0, 1).contiguous()  # [N, M]
    idx = torch.searchsorted(cdf_hi, u_flat, right=False).clamp(0, k_bins - 1)  # [N, M]

    lo_val = torch.gather(cdf_lo, 1, idx)
    pk_val = torch.gather(p_flat, 1, idx).clamp_min(1e-8)
    frac = ((u_flat - lo_val) / pk_val).clamp(0.0, 1.0)
    y_flat = float(elev_min_cm) + (idx.float() + frac) * float(cla_res_cm)  # [N, M]
    return y_flat.transpose(0, 1).reshape(m_cnt, h, w)


class GaussianCopulaSampler:
    """Exact separable Kronecker-Cholesky Gaussian Copula sampler on a 2D BEV grid.

    Because the 2D RBF correlation kernel rho(dz, dx) = exp(-dz^2/(2*ell_z^2)) * exp(-dx^2/(2*ell_x^2))
    factorizes as Sigma = Sigma_z (x) Sigma_x, its exact Cholesky factor is L = L_z (x) L_x,
    giving exact marginal variance 1.0 everywhere (zero boundary artifacts) in O(M*(H^2*W + H*W^2)).
    """

    def __init__(
        self,
        h_bev: int,
        w_bev: int,
        ell_cells: float,
        ell_x_cells: float = None,
        device: torch.device = None,
        jitter: float = 1e-5,
    ):
        self.h_bev = int(h_bev)
        self.w_bev = int(w_bev)
        self.ell_z = float(ell_cells)
        self.ell_x = float(ell_cells if ell_x_cells is None else ell_x_cells)
        self.device = torch.device('cpu') if device is None else device

        if self.ell_z > 1e-6:
            self.lz = self._chol_1d(self.h_bev, self.ell_z, jitter).to(self.device)
        else:
            self.lz = None
        if self.ell_x > 1e-6:
            self.lx = self._chol_1d(self.w_bev, self.ell_x, jitter).to(self.device)
        else:
            self.lx = None

    @staticmethod
    def _chol_1d(n: int, ell: float, jitter: float) -> torch.Tensor:
        idx = torch.arange(n, dtype=torch.float64)
        d2 = (idx[:, None] - idx[None, :]) ** 2
        cov = torch.exp(-0.5 * d2 / (ell * ell)) + float(jitter) * torch.eye(n, dtype=torch.float64)
        chol = torch.linalg.cholesky(cov)
        # Normalize rows to exact unit L2 norm so marginal variance is exactly 1.000000
        chol = chol / chol.norm(dim=1, keepdim=True).clamp_min(1e-12)
        return chol.float()

    def sample_uniform(
        self,
        num_samples: int,
        generator: torch.Generator = None,
        antithetic: bool = True,
    ) -> torch.Tensor:
        """Sample [M, H, W] spatially correlated Uniform(0, 1) copula quantiles."""
        m = int(num_samples)
        if antithetic and m >= 2 and (m % 2 == 0):
            half = m // 2
            e_half = torch.randn((half, self.h_bev, self.w_bev), generator=generator, device=self.device, dtype=torch.float32)
            e = torch.cat([e_half, -e_half], dim=0)
        else:
            e = torch.randn((m, self.h_bev, self.w_bev), generator=generator, device=self.device, dtype=torch.float32)

        z = e
        if self.lz is not None:
            z = torch.einsum('ij,mjk->mik', self.lz, z)
        if self.lx is not None:
            z = torch.einsum('mik,lk->mil', z, self.lx)
        u = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
        return u.clamp(1e-6, 1.0 - 1e-6)

    def sample_elevations(
        self,
        probs: torch.Tensor,
        num_samples: int = 32,
        elev_min_cm: float = -20.0,
        cla_res_cm: float = 0.5,
        generator: torch.Generator = None,
        antithetic: bool = True,
    ) -> torch.Tensor:
        """Draw M spatially correlated elevation realizations [M, H, W] (cm) from calibrated probs [K, H, W]."""
        u = self.sample_uniform(num_samples, generator=generator, antithetic=antithetic)
        return inverse_cdf_elevation(probs.to(self.device), u, elev_min_cm=elev_min_cm, cla_res_cm=cla_res_cm)

