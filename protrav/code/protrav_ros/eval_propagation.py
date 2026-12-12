"""Offline E11 (spatial propagation) & E12 (risk metric) evaluation across ROS V12.2, data1, and RSRD-dense."""
import argparse
from contextlib import nullcontext
import csv
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

PKG_ROOT = Path(__file__).resolve().parent
if str(PKG_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT.parent))

from protrav_ros.array_utils import to_numpy, to_torch  # noqa: E402
from protrav_ros.eval_roscar import load_trained_model, run_forward  # noqa: E402
from protrav_ros.eval_zero_retrain import (  # noqa: E402
    Data1EFFrames,
    EXP_ROOT,
    RSRDCondDataset,
    build_rsrd_conditions,
    load_rsrd_model,
    SelfSfree,
)
from protrav_ros.roscar_dataset import RosCarDataset  # noqa: E402
from protrav_ros.traversability import (  # noqa: E402
    TraversabilityConfig,
    aggregate_cost_samples,
    calibrate_tail_threshold,
    compute_cost_from_geometry,
    compute_geometry_batch,
    compute_gt_traversability,
    compute_tail_overflow_probs,
    propagate_analytic_correlated,
)
from protrav_ros.uncertainty import (  # noqa: E402
    GaussianCopulaSampler,
    SpatialCorrelationAccumulator,
    compute_pit_grid,
    fit_scalar_temperature,
    inverse_cdf_elevation,
    logits_to_moments,
    make_bin_centers,
)


class PropagationMetricAccumulator:
    """Zero-sync GPU-histogrammed probabilistic & hazard-classification accumulator for E11/E12."""

    def __init__(self, n_bins: int = 2000):
        self.n_bins = int(n_bins)
        self.total_bins = self.n_bins + 2
        self._init = False
        self.scalars = None  # [19] float64 on GPU
        self.hist_cost = None  # [2 * total_bins] int64 on GPU (even=neg, odd=pos)
        self.hist_pleth = None  # [2 * total_bins] int64 on GPU
        self.total_ms = 0.0
        self.n_frames = 0

    def _ensure_device(self, device: torch.device):
        if not self._init:
            self.scalars = torch.zeros(19, dtype=torch.float64, device=device)
            self.hist_cost = torch.zeros(2 * self.total_bins, dtype=torch.int64, device=device)
            self.hist_pleth = torch.zeros(2 * self.total_bins, dtype=torch.int64, device=device)
            self._init = True

    def _bin_scores(self, scores: torch.Tensor) -> torch.Tensor:
        idx = torch.clamp((scores * float(self.n_bins)).long(), 1, self.n_bins)
        idx = torch.where(scores <= 1e-6, torch.zeros_like(idx), idx)
        idx = torch.where(scores >= 1.0 - 1e-6, torch.full_like(idx, self.total_bins - 1), idx)
        return idx

    def update(
        self,
        pred_cost: torch.Tensor,
        p_lethal: torch.Tensor,
        step_pred: torch.Tensor,
        slope_pred: torch.Tensor,
        rough_pred: torch.Tensor,
        gt_trav: dict,
        elapsed_ms: float = 0.0,
    ):
        self._ensure_device(pred_cost.device)
        self.total_ms += float(elapsed_ms)
        self.n_frames += int(pred_cost.shape[0]) if pred_cost.ndim == 3 else 1

        mask = gt_trav['eval_valid_mask'].bool()
        pc = pred_cost[mask].float()
        if pc.numel() == 0:
            return
        pl = p_lethal[mask].float()
        gc = gt_trav['cost'][mask].float()
        gl = gt_trav['lethal'][mask].bool()
        gl_f = gl.float()
        gl_i = gl.long()

        err = gc - pc
        pin = torch.where(err >= 0.0, 0.875 * err, -0.125 * err)
        pred_l = pc >= 1.0 - 1e-4
        pred_c05 = pc >= 0.5

        vals = torch.stack([
            torch.tensor(float(pc.numel()), dtype=torch.float64, device=pc.device),
            err.abs().sum(dtype=torch.float64),
            pin.sum(dtype=torch.float64),
            ((pl - gl_f) ** 2).sum(dtype=torch.float64),
            pc.sum(dtype=torch.float64),
            gc.sum(dtype=torch.float64),
            step_pred[mask].sum(dtype=torch.float64),
            gt_trav['step_cm'][mask].sum(dtype=torch.float64),
            slope_pred[mask].sum(dtype=torch.float64),
            gt_trav['slope_deg'][mask].sum(dtype=torch.float64),
            rough_pred[mask].sum(dtype=torch.float64),
            gt_trav['rough_cm'][mask].sum(dtype=torch.float64),
            (pred_l & gl).sum(dtype=torch.float64),
            (pred_l & (~gl)).sum(dtype=torch.float64),
            ((~pred_l) & (~gl)).sum(dtype=torch.float64),
            ((~pred_l) & gl).sum(dtype=torch.float64),
            (pred_c05 & gl).sum(dtype=torch.float64),
            (pred_c05 & (~gl)).sum(dtype=torch.float64),
            ((~pred_c05) & (~gl)).sum(dtype=torch.float64),
        ])
        self.scalars += vals

        idx_c = self._bin_scores(pc) * 2 + gl_i
        idx_p = self._bin_scores(pl) * 2 + gl_i
        self.hist_cost += torch.bincount(idx_c, minlength=2 * self.total_bins)
        self.hist_pleth += torch.bincount(idx_p, minlength=2 * self.total_bins)

    @staticmethod
    def _auroc_auprc_from_hist(pos_h: np.ndarray, neg_h: np.ndarray):
        n_pos = float(pos_h.sum())
        n_neg = float(neg_h.sum())
        if n_pos <= 0.0 or n_neg <= 0.0:
            return float('nan'), float('nan')
        cum_neg_below = np.concatenate([[0.0], np.cumsum(neg_h[:-1], dtype=np.float64)])
        auroc = float(np.sum(pos_h * (cum_neg_below + 0.5 * neg_h)) / (n_pos * n_neg))

        pos_d = pos_h[::-1].astype(np.float64)
        neg_d = neg_h[::-1].astype(np.float64)
        tp_c = np.cumsum(pos_d)
        fp_c = np.cumsum(neg_d)
        denom = tp_c + fp_c
        prec = np.where(denom > 0, tp_c / np.maximum(denom, 1.0), 0.0)
        auprc = float(np.sum(prec * (pos_d / n_pos)))
        return auroc, auprc

    def summarize(self) -> dict:
        if not self._init:
            return {'n_valid_pixels': 0}
        sc = to_numpy(self.scalars)
        hc = to_numpy(self.hist_cost)
        hp = to_numpy(self.hist_pleth)
        neg_c, pos_c = hc[0::2], hc[1::2]
        neg_p, pos_p = hp[0::2], hp[1::2]
        auroc_c, auprc_c = self._auroc_auprc_from_hist(pos_c, neg_c)
        auroc_p, auprc_p = self._auroc_auprc_from_hist(pos_p, neg_p)

        n_valid = int(round(sc[0]))
        n = max(n_valid, 1)
        tp_l, fp_l, tn_l, fn_l = sc[12], sc[13], sc[14], sc[15]
        tp_5, fp_5, tn_5 = sc[16], sc[17], sc[18]
        n_pos = max(tp_l + fn_l, 1.0)
        n_neg = max(fp_l + tn_l, 1.0)
        fn_5 = max(n_pos - tp_5, 0.0)

        return {
            'n_valid_pixels': n_valid,
            'n_lethal_pixels': int(round(tp_l + fn_l)),
            'lethal_rate_pct': 100.0 * float(tp_l + fn_l) / n,
            'Cost_MAE': float(sc[1] / n),
            'Pinball_0.875': float(sc[2] / n),
            'Brier_Lethal': float(sc[3] / n),
            'Cost_Lethal_AUROC': auroc_c,
            'Cost_Lethal_AUPRC': auprc_c,
            'P_Lethal_AUROC': auroc_p,
            'P_Lethal_AUPRC': auprc_p,
            'Lethal_Recall@gate': float(tp_l / n_pos),
            'False_Safe_Rate@gate': float(fn_l / n_pos),
            'False_Alarm_Rate@gate': float(fp_l / n_neg),
            'Lethal_Recall@0.5': float(tp_5 / n_pos),
            'False_Safe_Rate@0.5': float(fn_5 / n_pos),
            'False_Alarm_Rate@0.5': float(fp_5 / n_neg),
            'Mean_Pred_Cost': float(sc[4] / n),
            'Mean_GT_Cost': float(sc[5] / n),
            'Mean_Pred_Step_cm': float(sc[6] / n),
            'Mean_GT_Step_cm': float(sc[7] / n),
            'Mean_Pred_Slope_deg': float(sc[8] / n),
            'Mean_GT_Slope_deg': float(sc[9] / n),
            'Mean_Pred_Rough_cm': float(sc[10] / n),
            'Mean_GT_Rough_cm': float(sc[11] / n),
            'Latency_ms': self.total_ms / max(self.n_frames, 1),
        }


def evaluate_all_variants_on_frame(
    probs: torch.Tensor,
    bin_centers_t: torch.Tensor,
    cfg: TraversabilityConfig,
    copula_sampler: GaussianCopulaSampler,
    ell_z: float,
    ell_x: float,
    gt_trav: dict,
    accs: dict,
    rng_gen: torch.Generator,
    cal_tail_thresh: float = None,
):
    """Run all E11/E12 variants efficiently by sharing Copula M=32 & Independent M=32 samples."""
    c = bin_centers_t.view(-1, 1, 1)
    p = probs.float()
    mu = (p * c).sum(dim=0)
    var = (p * (c - mu.unsqueeze(0)) ** 2).sum(dim=0)
    sigma = torch.sqrt(var.clamp_min(1e-8))
    p_ovf, p_tail = compute_tail_overflow_probs(p, bin_centers_t, tail_cm=cfg.tail_cm)
    ovf_nom = p_ovf > float(cfg.p_ovf_thresh)
    ovf_cal = ovf_nom | (p_tail > float(cal_tail_thresh)) if cal_tail_thresh is not None else ovf_nom

    # 1. Deterministic
    t0 = time.perf_counter()
    s_d, sl_d, r_d = compute_geometry_batch(mu, cfg.res_m, cfg.footprint_hw)
    c_d, l_d = compute_cost_from_geometry(s_d, sl_d, r_d, cfg, ovf_lethal_mask=ovf_nom)
    dt_d = (time.perf_counter() - t0) * 1000.0
    accs['det'].update(c_d, l_d.float(), s_d, sl_d, r_d, gt_trav, dt_d)
    if cal_tail_thresh is not None and 'det_caltail' in accs:
        c_dc, l_dc = compute_cost_from_geometry(s_d, sl_d, r_d, cfg, ovf_lethal_mask=ovf_cal)
        accs['det_caltail'].update(c_dc, l_dc.float(), s_d, sl_d, r_d, gt_trav, dt_d)

    # 2. Independent M=32
    _, h, w = p.shape
    t0 = time.perf_counter()
    u_ind = torch.rand((32, h, w), generator=rng_gen, device=p.device, dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6)
    y_ind = inverse_cdf_elevation(p, u_ind, elev_min_cm=cfg.elev_min_cm, cla_res_cm=cfg.cla_res_cm)
    si, sli, ri = compute_geometry_batch(y_ind, cfg.res_m, cfg.footprint_hw)
    ji, _ = compute_cost_from_geometry(si, sli, ri, cfg, ovf_lethal_mask=ovf_nom.unsqueeze(0).expand_as(si))
    dt_ind_base = (time.perf_counter() - t0) * 1000.0
    si_m, sli_m, ri_m = si.mean(0), sli.mean(0), ri.mean(0)
    for rname, rmode, a_v, b_v in (('cvar125', 'cvar', 0.125, 1.0), ('ucb1', 'ucb', 0.125, 1.0), ('mean', 'mean', 0.125, 1.0)):
        key = f'indep_M32_{rname}'
        if key in accs:
            t1 = time.perf_counter()
            ag = aggregate_cost_samples(ji, rmode, a_v, b_v, cfg.lethal_prob_thresh, cfg.use_lethal_gate)
            dt_tot = dt_ind_base + (time.perf_counter() - t1) * 1000.0
            accs[key].update(ag['cost'], ag['p_lethal'], si_m, sli_m, ri_m, gt_trav, dt_tot)

    # 3. Analytic Correlated
    for rname, rmode, a_v, b_v in (
        ('cvar125', 'cvar', 0.125, 1.0),
        ('cvar25', 'cvar', 0.25, 1.0),
        ('ucb1', 'ucb', 0.125, 1.0),
        ('ucb2', 'ucb', 0.125, 2.0),
        ('mean', 'mean', 0.125, 1.0),
    ):
        key = f'analytic_{rname}'
        if key in accs:
            t0 = time.perf_counter()
            an = propagate_analytic_correlated(
                mu, sigma, ell_z, ell_x, cfg, ovf_lethal_mask=ovf_nom, p_ovf_prob=p_ovf, risk_mode=rmode, alpha=a_v, beta=b_v
            )
            dt_an = (time.perf_counter() - t0) * 1000.0
            accs[key].update(an['cost'], an['p_lethal'], an['step_mean'], an['slope_mean'], an['rough_mean'], gt_trav, dt_an)

    # 4. Gaussian Copula M=32 (and slice M=16 from first 16 antithetic pairs)
    t0 = time.perf_counter()
    y_cop = copula_sampler.sample_elevations(
        p, num_samples=32, elev_min_cm=cfg.elev_min_cm, cla_res_cm=cfg.cla_res_cm, generator=rng_gen, antithetic=True
    )
    sc, slc, rc = compute_geometry_batch(y_cop, cfg.res_m, cfg.footprint_hw)
    jc, _ = compute_cost_from_geometry(sc, slc, rc, cfg, ovf_lethal_mask=ovf_nom.unsqueeze(0).expand_as(sc))
    dt_cop_base = (time.perf_counter() - t0) * 1000.0
    sc_m, slc_m, rc_m = sc.mean(0), slc.mean(0), rc.mean(0)

    if 'copula_M16_cvar125' in accs:
        # Take first 8 positive + first 8 negative antithetic draws ([0:8] and [16:24])
        idx16 = torch.cat([torch.arange(8, device=p.device), torch.arange(16, 24, device=p.device)])
        t1 = time.perf_counter()
        ag16 = aggregate_cost_samples(jc[idx16], 'cvar', 0.125, 1.0, cfg.lethal_prob_thresh, cfg.use_lethal_gate)
        dt_16 = 0.5 * dt_cop_base + (time.perf_counter() - t1) * 1000.0
        accs['copula_M16_cvar125'].update(ag16['cost'], ag16['p_lethal'], sc[idx16].mean(0), slc[idx16].mean(0), rc[idx16].mean(0), gt_trav, dt_16)

    for rname, rmode, a_v, b_v in (
        ('cvar125', 'cvar', 0.125, 1.0),
        ('cvar25', 'cvar', 0.25, 1.0),
        ('ucb1', 'ucb', 0.125, 1.0),
        ('ucb2', 'ucb', 0.125, 2.0),
        ('mean', 'mean', 0.125, 1.0),
    ):
        key = f'copula_M32_{rname}'
        if key in accs:
            t1 = time.perf_counter()
            ag = aggregate_cost_samples(jc, rmode, a_v, b_v, cfg.lethal_prob_thresh, cfg.use_lethal_gate)
            dt_tot = dt_cop_base + (time.perf_counter() - t1) * 1000.0
            accs[key].update(ag['cost'], ag['p_lethal'], sc_m, slc_m, rc_m, gt_trav, dt_tot)

    if cal_tail_thresh is not None and 'copula_M32_cvar125_caltail' in accs:
        t1 = time.perf_counter()
        jc_cal, _ = compute_cost_from_geometry(sc, slc, rc, cfg, ovf_lethal_mask=ovf_cal.unsqueeze(0).expand_as(sc))
        ag_cal = aggregate_cost_samples(jc_cal, 'cvar', 0.125, 1.0, cfg.lethal_prob_thresh, cfg.use_lethal_gate)
        dt_tot = dt_cop_base + (time.perf_counter() - t1) * 1000.0
        accs['copula_M32_cvar125_caltail'].update(ag_cal['cost'], ag_cal['p_lethal'], sc_m, slc_m, rc_m, gt_trav, dt_tot)


VARIANT_KEYS_ROSCAR = [
    'det', 'det_caltail',
    'indep_M32_cvar125', 'indep_M32_ucb1', 'indep_M32_mean',
    'analytic_cvar125', 'analytic_cvar25', 'analytic_ucb1', 'analytic_ucb2', 'analytic_mean',
    'copula_M16_cvar125',
    'copula_M32_cvar125', 'copula_M32_cvar25', 'copula_M32_ucb1', 'copula_M32_ucb2', 'copula_M32_mean',
    'copula_M32_cvar125_caltail',
]

VARIANT_KEYS_STD = [
    'det',
    'indep_M32_cvar125', 'indep_M32_ucb1',
    'analytic_cvar125', 'analytic_ucb1',
    'copula_M16_cvar125',
    'copula_M32_cvar125', 'copula_M32_cvar25', 'copula_M32_ucb1', 'copula_M32_ucb2', 'copula_M32_mean',
]


def _aggregate_seed_dicts(per_seed_list: list) -> dict:
    keys = list(per_seed_list[0].keys())
    mean_d = {}
    sd_d = {}
    for k in keys:
        vals = [float(d[k]) for d in per_seed_list]
        mean_d[k] = float(np.nanmean(vals))
        sd_d[k] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0
    return {'mean': mean_d, 'sd': sd_d}


def run_roscar_propagation(out_dir: Path, device: torch.device, pit_fits: dict):
    cfg_yaml = yaml.safe_load((PKG_ROOT / 'configs/roscar_ef_elev.yaml').read_text(encoding='utf-8'))
    trav_cfg = TraversabilityConfig()
    seeds = [307, 1101, 2202]
    methods = ['ef_elev', 'roadbev_mono']
    splits_dir = Path(cfg_yaml['paths']['splits_dir'])
    bin_centers_t = to_torch(make_bin_centers(80, 20.0, 0.5), dtype=torch.float32).to(device)

    # Load fitted T_scalar from Stage A JSON
    t_lookup = {}
    for m in methods:
        ev = json.loads(Path(f'/data/lixl/protrav_project/results/e6_roscar/{m}_eval.json').read_text(encoding='utf-8'))
        t_lookup[m] = {int(s): float(v) for s, v in ev['T_scalar'].items()}

    val_ds = RosCarDataset(str(splits_dir / 'block60_val.csv'), cfg_yaml, augment=False)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)

    # Conditions matching Phase 2
    conds = [
        ('clean', None, None),
        ('rot_pitch_-2', ('pitch', -2), None),
        ('rot_pitch_+2', ('pitch', 2), None),
        ('rot_pitch_-3', ('pitch', -3), None),
        ('rot_pitch_+3', ('pitch', 3), None),
        ('rot_pitch_-5', ('pitch', -5), None),
        ('rot_pitch_+5', ('pitch', 5), None),
        ('rot_roll_-5', ('roll', -5), None),
        ('rot_roll_+5', ('roll', 5), None),
        ('e13_fx570', None, 570.34),
    ]

    summary = {'dataset': 'ROS_V12.2_block60', 'config': vars(trav_cfg), 'methods': {}}
    csv_rows = []
    pit_fits['roscar'] = {}

    for method in methods:
        models = {}
        ell_map = {}
        tail_cal = {}
        pit_fits['roscar'][method] = {}

        for s in seeds:
            rdir = Path(f'/data/lixl/protrav_project/runs/e6_{method}_s{s}')
            m, _, _ = load_trained_model(method, rdir, cfg_yaml, device)
            models[s] = m

        # Pass 1: Val PIT spatial correlation + P_tail(15cm) overflow threshold calibration
        corr_accs = {s: SpatialCorrelationAccumulator(max_lag_cells=10, res_m=0.03) for s in seeds}
        z_buf = {s: [] for s in seeds}
        m_buf = []
        tail_scores = {s: [] for s in seeds}
        tail_labels = []
        with torch.inference_mode():
            for idx_b, b in enumerate(val_loader):
                gt = b['gt_cm'].to(device, non_blocking=True)
                in_m = b['inrange_mask'].to(device, non_blocking=True)
                ovf_m = b['overflow_mask'].to(device, non_blocking=True)
                sup_m = b['sup_mask'].to(device, non_blocking=True)
                tail_labels.append(to_numpy(ovf_m[sup_m]))
                m_buf.append(in_m)
                for s in seeds:
                    logits = run_forward(models[s], method, b, device)
                    mom = logits_to_moments(logits, bin_centers_t, t_lookup[method][s])
                    _, z_sc = compute_pit_grid(mom['probs'], gt, elev_min_cm=-20.0, cla_res_cm=0.5)
                    z_buf[s].append(z_sc)
                    _, pt15 = compute_tail_overflow_probs(mom['probs'], bin_centers_t, tail_cm=15.0)
                    tail_scores[s].append(to_numpy(pt15[sup_m]))
                if len(m_buf) >= 64 or (idx_b + 1) == len(val_loader):
                    mb = torch.cat(m_buf, dim=0)
                    for s in seeds:
                        corr_accs[s].update(torch.cat(z_buf[s], dim=0), mb)
                        z_buf[s].clear()
                    m_buf.clear()

        y_ovf_val = np.concatenate(tail_labels, axis=0)
        for s in seeds:
            fit = corr_accs[s].fit()
            pit_fits['roscar'][method][str(s)] = fit
            ell_map[s] = (fit['ell_z_cells'], fit['ell_x_cells'])
            cal_res = calibrate_tail_threshold(np.concatenate(tail_scores[s], axis=0), y_ovf_val, max_fpr=0.02)
            tail_cal[s] = cal_res
            print(f"[ROS val] {method} s{s}: ell=({fit['ell_z_cells']:.2f}, {fit['ell_x_cells']:.2f}) R2={fit['r2']:.3f} | cal_tail15 thr={cal_res['threshold']:.3f} F1={cal_res['f1']:.3f} R={cal_res['recall']:.3f}", flush=True)
        del tail_scores, tail_labels

        # Pass 2: Test conditions
        m_out = {'T_scalar': t_lookup[method], 'pit_fit': pit_fits['roscar'][method], 'tail15_cal': tail_cal, 'conditions': {}}
        for cname, perturb, fx_ov in conds:
            test_ds = RosCarDataset(str(splits_dir / 'block60_test.csv'), cfg_yaml, augment=False, perturb=perturb, fx_override=fx_ov)
            test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)

            samplers = {s: GaussianCopulaSampler(96, 60, ell_map[s][0], ell_map[s][1], device=device) for s in seeds}
            rng_gens = {s: torch.Generator(device=device).manual_seed(10000 + s) for s in seeds}
            accs = {(s, vk): PropagationMetricAccumulator() for s in seeds for vk in VARIANT_KEYS_ROSCAR}

            with torch.inference_mode():
                for b in test_loader:
                    gt = b['gt_cm'].to(device, non_blocking=True)[0]
                    in_m = b['inrange_mask'].to(device, non_blocking=True)[0]
                    ovf_m = b['overflow_mask'].to(device, non_blocking=True)[0]
                    gt_trav = compute_gt_traversability(gt, in_m, ovf_m, trav_cfg)

                    for s in seeds:
                        logits = run_forward(models[s], method, b, device)
                        mom = logits_to_moments(logits, bin_centers_t, t_lookup[method][s])
                        evaluate_all_variants_on_frame(
                            mom['probs'][0],
                            bin_centers_t,
                            trav_cfg,
                            samplers[s],
                            ell_map[s][0],
                            ell_map[s][1],
                            gt_trav,
                            {vk: accs[(s, vk)] for vk in VARIANT_KEYS_ROSCAR},
                            rng_gens[s],
                            cal_tail_thresh=tail_cal[s]['threshold'],
                        )

            cond_res = {}
            for vk in VARIANT_KEYS_ROSCAR:
                per_s = [accs[(s, vk)].summarize() for s in seeds]
                agg = _aggregate_seed_dicts(per_s)
                cond_res[vk] = {'per_seed': {str(s): per_s[i] for i, s in enumerate(seeds)}, **agg}
                csv_rows.append({'dataset': 'roscar', 'method': method, 'condition': cname, 'variant': vk, 'agg': '3seed_mean', **agg['mean']})
                csv_rows.append({'dataset': 'roscar', 'method': method, 'condition': cname, 'variant': vk, 'agg': '3seed_sd', **agg['sd']})
            m_out['conditions'][cname] = cond_res
            c_m32 = cond_res['copula_M32_cvar125']['mean']
            d_m = cond_res['det']['mean']
            print(f"[ROS test] {method} | {cname} | det: AUROC={d_m['Cost_Lethal_AUROC']:.3f} FSR={d_m['False_Safe_Rate@0.5']:.3f} rough={d_m['Mean_Pred_Rough_cm']:.3f} | copula_cvar125: AUROC={c_m32['Cost_Lethal_AUROC']:.3f} FSR={c_m32['False_Safe_Rate@0.5']:.3f} rough={c_m32['Mean_Pred_Rough_cm']:.3f} (GT={c_m32['Mean_GT_Rough_cm']:.3f})", flush=True)

        summary['methods'][method] = m_out
        del models
        torch.cuda.empty_cache()

    (out_dir / 'roscar_e11_e12_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with (out_dir / 'roscar_e11_e12_summary.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)


def run_data1_propagation(out_dir: Path, device: torch.device, pit_fits: dict):
    seeds = [307, 1101, 2202]
    ckpt_map = {
        307: EXP_ROOT / 'data1_ef_half_bump_20261025/runs/EF_s307/checkpoints/best.ckpt',
        1101: Path('/data/lixl/roadbev_experiments/data1_ef_multiseed_20261201/runs/EF_s1101/checkpoints/best.ckpt'),
        2202: Path('/data/lixl/roadbev_experiments/data1_ef_multiseed_20261201/runs/EF_s2202/checkpoints/best.ckpt'),
    }
    cfg_m = json.loads((EXP_ROOT / 'data1_ef_half_bump_20261025/runs/EF_s307/run_config.json').read_text())
    t_json = json.loads(Path('/data/lixl/protrav_project/results/zero_retrain/data1_ef_uncertainty.json').read_text())
    t_scalar = {int(s): float(v) for s, v in t_json['T_scalar'].items()}

    # Full-size vehicle scale on data1 (200x64 @ 3cm, 45cm patch -> 15x15, h_clr=5.0 cm, r_max=2.0 cm)
    trav_cfg = TraversabilityConfig(
        res_m=0.03,
        footprint_hw=(15, 15),
        h_clr_cm=5.0,
        theta_max_deg=15.0,
        r_max_cm=2.0,
        elev_min_cm=-25.0,
        cla_res_cm=0.5,
        num_bins=100,
    )
    bin_centers_t = to_torch(make_bin_centers(100, 25.0, 0.5), dtype=torch.float32).to(device)

    models = {}
    for s in seeds:
        m = SelfSfree(cfg_m, initialize=False).to(device).eval()
        c = torch.load(ckpt_map[s], map_location='cpu', weights_only=False)
        m.load_state_dict(c['model'], strict=True)
        models[s] = m

    val_ds = Data1EFFrames('val')
    test_ds = Data1EFFrames('test')
    corr_accs = {s: SpatialCorrelationAccumulator(max_lag_cells=10, res_m=0.03) for s in seeds}
    z_buf = {s: [] for s in seeds}
    m_buf = []
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)

    with torch.inference_mode():
        for idx_b, b in enumerate(val_loader):
            x = b['image'].to(device, non_blocking=True)
            gt = b['gt_cm'].to(device, non_blocking=True)
            mask = b['eval_mask'].to(device, non_blocking=True)
            m_buf.append(mask)
            for s in seeds:
                lg = models[s].components(x)['logits'].float()
                mom = logits_to_moments(lg, bin_centers_t, t_scalar[s])
                _, z_sc = compute_pit_grid(mom['probs'], gt, elev_min_cm=-25.0, cla_res_cm=0.5)
                z_buf[s].append(z_sc)
            if len(m_buf) >= 64 or (idx_b + 1) == len(val_loader):
                mb = torch.cat(m_buf, dim=0)
                for s in seeds:
                    corr_accs[s].update(torch.cat(z_buf[s], dim=0), mb)
                    z_buf[s].clear()
                m_buf.clear()

    pit_fits['data1'] = {'EF-Elev_mono': {}}
    ell_map = {}
    for s in seeds:
        fit = corr_accs[s].fit()
        pit_fits['data1']['EF-Elev_mono'][str(s)] = fit
        ell_map[s] = (fit['ell_z_cells'], fit['ell_x_cells'])
        print(f"[data1 val] s{s}: ell=({fit['ell_z_cells']:.2f}, {fit['ell_x_cells']:.2f}) R2={fit['r2']:.3f}", flush=True)

    h_d1, w_d1 = int(test_ds[0]['gt_cm'].shape[0]), int(test_ds[0]['gt_cm'].shape[1])
    samplers = {s: GaussianCopulaSampler(h_d1, w_d1, ell_map[s][0], ell_map[s][1], device=device) for s in seeds}
    rng_gens = {s: torch.Generator(device=device).manual_seed(20000 + s) for s in seeds}
    accs = {(s, vk): PropagationMetricAccumulator() for s in seeds for vk in VARIANT_KEYS_STD}
    zero_ovf = torch.zeros((h_d1, w_d1), dtype=torch.bool, device=device)

    with torch.inference_mode():
        for b in DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True):
            x = b['image'].to(device, non_blocking=True)
            gt = b['gt_cm'].to(device, non_blocking=True)[0]
            mask = b['eval_mask'].to(device, non_blocking=True)[0]
            gt_trav = compute_gt_traversability(gt, mask, zero_ovf, trav_cfg)

            for s in seeds:
                lg = models[s].components(x)['logits'].float()
                mom = logits_to_moments(lg, bin_centers_t, t_scalar[s])
                evaluate_all_variants_on_frame(
                    mom['probs'][0],
                    bin_centers_t,
                    trav_cfg,
                    samplers[s],
                    ell_map[s][0],
                    ell_map[s][1],
                    gt_trav,
                    {vk: accs[(s, vk)] for vk in VARIANT_KEYS_STD},
                    rng_gens[s],
                )

    summary = {'dataset': 'data1', 'config': vars(trav_cfg), 'T_scalar': t_scalar, 'pit_fit': pit_fits['data1']['EF-Elev_mono'], 'variants': {}}
    csv_rows = []
    for vk in VARIANT_KEYS_STD:
        per_s = [accs[(s, vk)].summarize() for s in seeds]
        agg = _aggregate_seed_dicts(per_s)
        summary['variants'][vk] = {'per_seed': {str(s): per_s[i] for i, s in enumerate(seeds)}, **agg}
        csv_rows.append({'dataset': 'data1', 'method': 'EF-Elev_mono', 'variant': vk, 'agg': '3seed_mean', **agg['mean']})
        csv_rows.append({'dataset': 'data1', 'method': 'EF-Elev_mono', 'variant': vk, 'agg': '3seed_sd', **agg['sd']})

    (out_dir / 'data1_e11_e12_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with (out_dir / 'data1_e11_e12_summary.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    del models
    torch.cuda.empty_cache()


def run_rsrd_propagation(out_dir: Path, device: torch.device, pit_fits: dict):
    man = json.loads((EXP_ROOT / 'exp24_rsrd_dense_dataset_only_s307_20261014/artifacts/manifest.json').read_text())
    samples = man['split']['test']
    gt_dir = EXP_ROOT / 'rsrd_dense_exact_cache_20261014/artifacts/gt/test'
    rsrd_sum = json.loads(Path('/data/lixl/protrav_project/results/zero_retrain/rsrd_uncertainty_summary.json').read_text())

    trav_cfg = TraversabilityConfig(res_m=0.03, footprint_hw=(9, 7), h_clr_cm=2.5, theta_max_deg=15.0, r_max_cm=1.2)
    bin_centers_t = to_torch(make_bin_centers(80, 20.0, 0.5), dtype=torch.float32).to(device)
    conds_all = build_rsrd_conditions()
    cond_names = ['clean', 'rot_pitch_-5', 'rot_pitch_+5']
    conds = [c for c in conds_all if c['name'] in cond_names]
    seeds = [307, 1101, 2202]
    methods = ['S_free', 'baseline_aug']

    summary = {'dataset': 'RSRD-dense', 'config': vars(trav_cfg), 'methods': {}}
    csv_rows = []
    pit_fits['rsrd'] = {}

    for method in methods:
        is_base = method.startswith('baseline')
        t_scalar = {int(s): float(v) for s, v in rsrd_sum['methods'][method]['full_clean_T'].items()}
        models = {}
        amp_mode, bs = 'fp32', 1
        for s in seeds:
            m, amp_mode, bs = load_rsrd_model(method, s, device)
            models[s] = m
        amp_ctx = torch.amp.autocast('cuda', dtype=torch.bfloat16) if amp_mode == 'bf16' else nullcontext()

        # Pass 1: clean condition -> fit PIT spatial correlation (full clean, matching full_clean_T)
        clean_ds = RSRDCondDataset(samples, gt_dir, conds_all[0], is_base)
        corr_accs = {s: SpatialCorrelationAccumulator(max_lag_cells=10, res_m=0.03) for s in seeds}
        z_buf = {s: [] for s in seeds}
        m_buf = []
        clean_loader = DataLoader(clean_ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
        with torch.inference_mode():
            for idx_b, b in enumerate(clean_loader):
                x = b['image'].to(device, non_blocking=True)
                gt = b['gt_cm'].to(device, non_blocking=True)
                mask = b['eval_mask'].to(device, non_blocking=True)
                idx = b['indices'].to(device, non_blocking=True) if is_base else None
                m_buf.append(mask)
                for s in seeds:
                    with amp_ctx:
                        out = models[s].components(x, idx) if is_base else models[s].components(x)
                    lg = out['logits'].float()
                    mom = logits_to_moments(lg, bin_centers_t, t_scalar[s])
                    _, z_sc = compute_pit_grid(mom['probs'], gt, elev_min_cm=-20.0, cla_res_cm=0.5)
                    z_buf[s].append(z_sc)
                if len(m_buf) >= 32 or (idx_b + 1) == len(clean_loader):
                    mb = torch.cat(m_buf, dim=0)
                    for s in seeds:
                        corr_accs[s].update(torch.cat(z_buf[s], dim=0), mb)
                        z_buf[s].clear()
                    m_buf.clear()

        pit_fits['rsrd'][method] = {}
        ell_map = {}
        for s in seeds:
            fit = corr_accs[s].fit()
            pit_fits['rsrd'][method][str(s)] = fit
            ell_map[s] = (fit['ell_z_cells'], fit['ell_x_cells'])
            print(f"[RSRD clean] {method} s{s}: ell=({fit['ell_z_cells']:.2f}, {fit['ell_x_cells']:.2f}) R2={fit['r2']:.3f}", flush=True)

        # Pass 2: test
        h_rs, w_rs = int(clean_ds[0]['gt_cm'].shape[0]), int(clean_ds[0]['gt_cm'].shape[1])
        m_out = {'T_scalar': t_scalar, 'pit_fit': pit_fits['rsrd'][method], 'conditions': {}}
        zero_ovf = torch.zeros((h_rs, w_rs), dtype=torch.bool, device=device)

        for cond in conds:
            ds_c = RSRDCondDataset(samples, gt_dir, cond, is_base)
            loader_c = DataLoader(ds_c, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
            samplers = {s: GaussianCopulaSampler(h_rs, w_rs, ell_map[s][0], ell_map[s][1], device=device) for s in seeds}
            rng_gens = {s: torch.Generator(device=device).manual_seed(30000 + s) for s in seeds}
            accs = {(s, vk): PropagationMetricAccumulator() for s in seeds for vk in VARIANT_KEYS_STD}

            with torch.inference_mode():
                for b in loader_c:
                    x = b['image'].to(device, non_blocking=True)
                    gt = b['gt_cm'].to(device, non_blocking=True)
                    mask = b['eval_mask'].to(device, non_blocking=True)
                    idx = b['indices'].to(device, non_blocking=True) if is_base else None

                    gt_travs = [compute_gt_traversability(gt[fi], mask[fi], zero_ovf, trav_cfg) for fi in range(x.shape[0])]
                    for s in seeds:
                        with amp_ctx:
                            out = models[s].components(x, idx) if is_base else models[s].components(x)
                        lg = out['logits'].float()
                        mom = logits_to_moments(lg, bin_centers_t, t_scalar[s])
                        for fi in range(x.shape[0]):
                            evaluate_all_variants_on_frame(
                                mom['probs'][fi],
                                bin_centers_t,
                                trav_cfg,
                                samplers[s],
                                ell_map[s][0],
                                ell_map[s][1],
                                gt_travs[fi],
                                {vk: accs[(s, vk)] for vk in VARIANT_KEYS_STD},
                                rng_gens[s],
                            )

            cond_res = {}
            for vk in VARIANT_KEYS_STD:
                per_s = [accs[(s, vk)].summarize() for s in seeds]
                agg = _aggregate_seed_dicts(per_s)
                cond_res[vk] = {'per_seed': {str(s): per_s[i] for i, s in enumerate(seeds)}, **agg}
                csv_rows.append({'dataset': 'rsrd', 'method': method, 'condition': cond['name'], 'variant': vk, 'agg': '3seed_mean', **agg['mean']})
                csv_rows.append({'dataset': 'rsrd', 'method': method, 'condition': cond['name'], 'variant': vk, 'agg': '3seed_sd', **agg['sd']})
            m_out['conditions'][cond['name']] = cond_res
            print(f"[RSRD test] {method} | {cond['name']} | det_AUROC={cond_res['det']['mean']['Cost_Lethal_AUROC']:.3f} copula_cvar125_AUROC={cond_res['copula_M32_cvar125']['mean']['Cost_Lethal_AUROC']:.3f}", flush=True)

        summary['methods'][method] = m_out
        del models
        torch.cuda.empty_cache()

    (out_dir / 'rsrd_e11_e12_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with (out_dir / 'rsrd_e11_e12_summary.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['roscar', 'data1', 'rsrd', 'all'], default='all')
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--out-dir', type=Path, default=Path('/data/lixl/protrav_project/results/phase3_propagation'))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f'cuda:{args.gpu}')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True

    pit_fits = {}

    t0 = time.perf_counter()
    if args.dataset in ('roscar', 'all'):
        run_roscar_propagation(args.out_dir, device, pit_fits)
    if args.dataset in ('data1', 'all'):
        run_data1_propagation(args.out_dir, device, pit_fits)
    if args.dataset in ('rsrd', 'all'):
        run_rsrd_propagation(args.out_dir, device, pit_fits)

    (args.out_dir / f'pit_correlation_fits_{args.dataset}.json').write_text(json.dumps(pit_fits, indent=2), encoding='utf-8')
    pit_path = args.out_dir / 'pit_correlation_fits.json'
    merged = json.loads(pit_path.read_text(encoding='utf-8')) if pit_path.exists() else {}
    merged.update(pit_fits)
    tmp = args.out_dir / f'pit_correlation_fits.{args.dataset}.tmp'
    tmp.write_text(json.dumps(merged, indent=2), encoding='utf-8')
    tmp.replace(pit_path)
    print(f'[Done] dataset={args.dataset} finished in {time.perf_counter() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
