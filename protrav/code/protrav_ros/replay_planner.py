"""Offline counterfactual MPPI local planning & odom rolling blind-zone replay (Phase 3, P3.2)."""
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
from protrav_ros.ros1_deploy.rolling_map import RollingElevationMap  # noqa: E402
from protrav_ros.traversability import (  # noqa: E402
    TraversabilityConfig,
    aggregate_cost_samples,
    compute_cost_from_geometry,
    compute_geometry_batch,
    compute_gt_traversability,
    compute_tail_overflow_probs,
    propagate_analytic_correlated,
)
from protrav_ros.uncertainty import (  # noqa: E402
    GaussianCopulaSampler,
    inverse_cdf_elevation,
    logits_to_moments,
    make_bin_centers,
)


def mppi_plan_and_score(
    pred_cost: torch.Tensor,
    pred_pleth: torch.Tensor,
    gt_trav: dict,
    roi_x: tuple,
    roi_z: tuple,
    res_m: float,
    start_xz: tuple,
    z_target: float,
    v_bounds: tuple,
    t_steps: int,
    fp_half_xz: tuple,
    generator: torch.Generator,
    oracle_safe: bool = True,
    k_rollouts: int = 256,
    n_iters: int = 3,
    dt: float = 0.1,
    lam: float = 0.25,
) -> dict:
    """Run vectorized GPU corridor-traversal MPPI on (pred_cost, pred_pleth) and score counterfactually."""
    t0 = time.perf_counter()
    device = pred_cost.device
    h, w = pred_cost.shape
    x0, z0 = float(start_xz[0]), float(start_xz[1])
    zt = float(z_target)
    v_min, v_max = float(v_bounds[0]), float(v_bounds[1])
    v_mid = 0.5 * (v_min + v_max)
    rx0, rx1 = float(roi_x[0]), float(roi_x[1])
    rz0, rz1 = float(roi_z[0]), float(roi_z[1])

    hx, hz = float(fp_half_xz[0]), float(fp_half_xz[1])
    off_x = torch.tensor([0.0, hx, hx, -hx, -hx], device=device, dtype=torch.float32).view(1, 1, 5)
    off_z = torch.tensor([0.0, hz, -hz, hz, -hz], device=device, dtype=torch.float32).view(1, 1, 5)

    u_v = torch.full((t_steps,), v_mid, device=device, dtype=torch.float32)
    u_w = torch.zeros((t_steps,), device=device, dtype=torch.float32)
    x_lim = max(abs(rx0), abs(rx1)) - hx - 0.02

    def _rollout(v_seq: torch.Tensor, w_seq: torch.Tensor):
        dyaw = w_seq * dt
        yaw_end = torch.cumsum(dyaw, dim=1)
        yaw = torch.cat([torch.zeros((v_seq.shape[0], 1), device=device), yaw_end[:, :-1]], dim=1)
        dx = v_seq * torch.sin(yaw) * dt
        dz = v_seq * torch.cos(yaw) * dt
        xs = x0 + torch.cumsum(dx, dim=1)
        zs = z0 + torch.cumsum(dz, dim=1)
        z_prev = torch.cat([torch.full((v_seq.shape[0], 1), z0, device=device), zs[:, :-1]], dim=1)
        act = (z_prev < zt).float()
        return xs, zs, yaw, act

    for _ in range(n_iters):
        dv = torch.randn((k_rollouts, t_steps), generator=generator, device=device, dtype=torch.float32) * 0.12
        dw = torch.randn((k_rollouts, t_steps), generator=generator, device=device, dtype=torch.float32) * 0.65
        v_k = (u_v.unsqueeze(0) + dv).clamp(v_min, v_max)
        w_k = (u_w.unsqueeze(0) + dw).clamp(-1.3, 1.3)
        xs, zs, yaw, act = _rollout(v_k, w_k)

        cy = torch.cos(yaw).unsqueeze(-1)
        sy = torch.sin(yaw).unsqueeze(-1)
        fx = xs.unsqueeze(-1) + cy * off_x + sy * off_z
        fz = zs.unsqueeze(-1) - sy * off_x + cy * off_z

        col = torch.floor((fx - rx0) / res_m).long().clamp(0, w - 1)
        row = torch.floor((rz1 - fz) / res_m).long().clamp(0, h - 1)
        step_cost = pred_cost[row, col].max(dim=-1).values
        step_pleth = pred_pleth[row, col].max(dim=-1).values

        out_x = (xs.abs() - x_lim).clamp_min(0.0)
        out_z = (rz0 - zs).clamp_min(0.0) + (zs - rz1).clamp_min(0.0)

        traj_cost = (
            (8.0 * step_cost * act).sum(dim=1)
            + (20.0 * step_pleth * act).sum(dim=1)
            + (30.0 * (out_x + out_z) * act).sum(dim=1)
            + (0.4 * (xs * xs) * act).sum(dim=1)
            + (0.05 * (w_k * w_k) * act).sum(dim=1)
            + 40.0 * (zt - zs.max(dim=1).values).clamp_min(0.0)
        )
        wts = torch.softmax(-(traj_cost - traj_cost.min()) / lam, dim=0)
        u_v = (wts.unsqueeze(1) * v_k).sum(dim=0).clamp(v_min, v_max)
        u_w = (wts.unsqueeze(1) * w_k).sum(dim=0).clamp(-1.3, 1.3)

    x_ex, z_ex, yaw_ex, act_ex = _rollout(u_v.unsqueeze(0), u_w.unsqueeze(0))
    plan_ms = (time.perf_counter() - t0) * 1000.0
    act_b = act_ex[0] > 0.5
    if not act_b.any():
        act_b[0] = True

    cy = torch.cos(yaw_ex).unsqueeze(-1)
    sy = torch.sin(yaw_ex).unsqueeze(-1)
    fx = x_ex.unsqueeze(-1) + cy * off_x + sy * off_z
    fz = z_ex.unsqueeze(-1) - sy * off_x + cy * off_z
    in_roi = (fx >= rx0) & (fx < rx1) & (fz >= rz0) & (fz < rz1)
    col = torch.floor((fx - rx0) / res_m).long().clamp(0, w - 1)
    row = torch.floor((rz1 - fz) / res_m).long().clamp(0, h - 1)

    gt_valid = gt_trav['eval_valid_mask'][row, col] & in_roi & act_b.view(1, t_steps, 1)
    gt_cost_fp = torch.where(gt_valid, gt_trav['cost'][row, col], torch.zeros_like(fx))
    gt_leth_fp = gt_trav['lethal'][row, col] & gt_valid

    step_valid = gt_valid.any(dim=-1)[0]
    step_gt_cost = gt_cost_fp.max(dim=-1).values[0]
    lethal_hit = bool(gt_leth_fp.any().item())
    severe_hit = bool((gt_cost_fp >= 0.80).any().item())

    if step_valid.any():
        vc = step_gt_cost[step_valid]
        mean_gt_cost = float(vc.mean().item())
        p95_gt_cost = float(torch.quantile(vc, 0.95).item())
    else:
        mean_gt_cost = 0.0
        p95_gt_cost = 0.0

    x_act = x_ex[0][act_b]
    z_act = z_ex[0][act_b]
    leth_mask = gt_trav['lethal'] & gt_trav['eval_valid_mask']
    if bool(leth_mask.any().item()):
        lr, lc = torch.where(leth_mask)
        lx = rx0 + (lc.float() + 0.5) * res_m
        lz = rz1 - (lr.float() + 0.5) * res_m
        d2 = (x_act[:, None] - lx[None, :]) ** 2 + (z_act[:, None] - lz[None, :]) ** 2
        min_clr_m = float(torch.sqrt(d2.min().clamp_min(0.0)).item())
    else:
        min_clr_m = float('nan')

    px = torch.cat([torch.tensor([x0], device=device), x_act])
    pz = torch.cat([torch.tensor([z0], device=device), z_act])
    path_len = float(torch.sqrt((px[1:] - px[:-1]) ** 2 + (pz[1:] - pz[:-1]) ** 2).sum().item())
    disp_len = math.hypot(float(x_act[-1].item()) - x0, float(z_act[-1].item()) - z0)
    detour = path_len / max(disp_len, 1e-6)
    in_corridor = bool((x_act.abs() <= x_lim + 0.05).all().item())
    goal_reach = (float(z_ex[0].max().item()) >= zt - 0.15) and in_corridor
    safe_success = goal_reach and (not lethal_hit)

    return {
        'lethal_hit': 1.0 if lethal_hit else 0.0,
        'severe_hit': 1.0 if severe_hit else 0.0,
        'mean_gt_cost': mean_gt_cost,
        'p95_gt_cost': p95_gt_cost,
        'min_clearance_m': min_clr_m,
        'detour_ratio': detour,
        'goal_reach': 1.0 if goal_reach else 0.0,
        'safe_success': 1.0 if safe_success else 0.0,
        'oracle_safe': 1.0 if oracle_safe else 0.0,
        'plan_ms': plan_ms,
    }


class ReplayStatsAccumulator:
    def __init__(self):
        self.rows = []

    def update(self, rec: dict):
        self.rows.append(rec)

    def summarize(self) -> dict:
        clr = [r['min_clearance_m'] for r in self.rows if math.isfinite(r['min_clearance_m'])]
        feas = [r for r in self.rows if r.get('oracle_safe', 1.0) > 0.5]
        return {
            'frames': len(self.rows),
            'feasible_frames': len(feas),
            'hazard_frames': len(clr),
            'Lethal_Hit_Rate_pct': 100.0 * float(np.mean([r['lethal_hit'] for r in self.rows])),
            'Feasible_Lethal_Hit_Rate_pct': 100.0 * float(np.mean([r['lethal_hit'] for r in feas])) if feas else float('nan'),
            'Severe_Hazard_Rate_pct': 100.0 * float(np.mean([r['severe_hit'] for r in self.rows])),
            'Mean_GT_Cost': float(np.mean([r['mean_gt_cost'] for r in self.rows])),
            'P95_GT_Cost': float(np.mean([r['p95_gt_cost'] for r in self.rows])),
            'Min_Clearance_m': float(np.mean(clr)) if clr else float('nan'),
            'Detour_Ratio': float(np.mean([r['detour_ratio'] for r in self.rows])),
            'Goal_Reach_Rate_pct': 100.0 * float(np.mean([r['goal_reach'] for r in self.rows])),
            'Safe_Success_Rate_pct': 100.0 * float(np.mean([r['safe_success'] for r in self.rows])),
            'Plan_Time_ms': float(np.mean([r['plan_ms'] for r in self.rows])),
        }


def build_planner_costmaps(
    probs: torch.Tensor,
    bin_centers_t: torch.Tensor,
    trav_cfg: TraversabilityConfig,
    sampler: GaussianCopulaSampler,
    ell_z: float,
    ell_x: float,
    rng_gen: torch.Generator,
) -> dict:
    """Compute continuous (cost, p_lethal) pairs without hard lethal-gate plateaus."""
    c = bin_centers_t.view(-1, 1, 1)
    p = probs.float()
    mu = (p * c).sum(dim=0)
    var = (p * (c - mu.unsqueeze(0)) ** 2).sum(dim=0)
    sigma = torch.sqrt(var.clamp_min(1e-8))
    p_ovf, _ = compute_tail_overflow_probs(p, bin_centers_t, tail_cm=trav_cfg.tail_cm)
    ovf_gate = p_ovf > float(trav_cfg.p_ovf_thresh)

    s_d, sl_d, r_d = compute_geometry_batch(mu, trav_cfg.res_m, trav_cfg.footprint_hw)
    c_det, l_det = compute_cost_from_geometry(s_d, sl_d, r_d, trav_cfg, ovf_lethal_mask=ovf_gate)

    _, h, w = p.shape
    u_ind = torch.rand((32, h, w), generator=rng_gen, device=p.device, dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6)
    y_ind = inverse_cdf_elevation(p, u_ind, elev_min_cm=trav_cfg.elev_min_cm, cla_res_cm=trav_cfg.cla_res_cm)
    si, sli, ri = compute_geometry_batch(y_ind, trav_cfg.res_m, trav_cfg.footprint_hw)
    ji, _ = compute_cost_from_geometry(si, sli, ri, trav_cfg, ovf_lethal_mask=ovf_gate.unsqueeze(0).expand_as(si))
    ag_ind = aggregate_cost_samples(ji, 'ucb', 0.125, 1.0, trav_cfg.lethal_prob_thresh, use_lethal_gate=False)

    an_cfg = TraversabilityConfig(
        res_m=trav_cfg.res_m,
        footprint_hw=trav_cfg.footprint_hw,
        h_clr_cm=trav_cfg.h_clr_cm,
        theta_max_deg=trav_cfg.theta_max_deg,
        r_max_cm=trav_cfg.r_max_cm,
        weights=trav_cfg.weights,
        cvar_alpha=trav_cfg.cvar_alpha,
        lethal_prob_thresh=trav_cfg.lethal_prob_thresh,
        p_ovf_thresh=trav_cfg.p_ovf_thresh,
        tail_cm=trav_cfg.tail_cm,
        use_lethal_gate=False,
    )
    ag_an = propagate_analytic_correlated(
        mu, sigma, ell_z, ell_x, an_cfg, ovf_lethal_mask=ovf_gate, p_ovf_prob=p_ovf, risk_mode='cvar', alpha=0.125
    )

    y_cop = sampler.sample_elevations(
        p, num_samples=32, elev_min_cm=trav_cfg.elev_min_cm, cla_res_cm=trav_cfg.cla_res_cm, generator=rng_gen, antithetic=True
    )
    sc, slc, rc = compute_geometry_batch(y_cop, trav_cfg.res_m, trav_cfg.footprint_hw)
    jc, _ = compute_cost_from_geometry(sc, slc, rc, trav_cfg, ovf_lethal_mask=ovf_gate.unsqueeze(0).expand_as(sc))
    ag_cop_ucb = aggregate_cost_samples(jc, 'ucb', 0.125, 1.0, trav_cfg.lethal_prob_thresh, use_lethal_gate=False)
    ag_cop_cvar = aggregate_cost_samples(jc, 'cvar', 0.125, 1.0, trav_cfg.lethal_prob_thresh, use_lethal_gate=False)

    return {
        'det_ef_elev': (c_det, l_det.float()),
        'indep_ucb': (ag_ind['cost'], ag_ind['p_lethal']),
        'analytic_cvar': (ag_an['cost'], ag_an['p_lethal']),
        'copula_ucb': (ag_cop_ucb['cost'], ag_cop_ucb['p_lethal']),
        'copula_cvar': (ag_cop_cvar['cost'], ag_cop_cvar['p_lethal']),
    }


def _agg_seed_stats(per_seed_list: list) -> dict:
    keys = list(per_seed_list[0].keys())
    return {
        'mean': {k: float(np.nanmean([d[k] for d in per_seed_list])) for k in keys},
        'sd': {k: float(np.nanstd([d[k] for d in per_seed_list], ddof=1)) if len(per_seed_list) > 1 else 0.0 for k in keys},
    }


def run_roscar_replay(out_dir: Path, device: torch.device, pit_fits: dict):
    cfg_yaml = yaml.safe_load((PKG_ROOT / 'configs/roscar_ef_elev.yaml').read_text(encoding='utf-8'))
    trav_cfg = TraversabilityConfig()
    seeds = [307, 1101, 2202]
    splits_dir = Path(cfg_yaml['paths']['splits_dir'])
    bin_centers_t = to_torch(make_bin_centers(80, 20.0, 0.5), dtype=torch.float32).to(device)

    ef_models, rb_models = {}, {}
    t_ef = {int(s): float(v) for s, v in json.loads(Path('/data/lixl/protrav_project/results/e6_roscar/ef_elev_eval.json').read_text())['T_scalar'].items()}
    t_rb = {int(s): float(v) for s, v in json.loads(Path('/data/lixl/protrav_project/results/e6_roscar/roadbev_mono_eval.json').read_text())['T_scalar'].items()}
    for s in seeds:
        ef_models[s], _, _ = load_trained_model('ef_elev', Path(f'/data/lixl/protrav_project/runs/e6_ef_elev_s{s}'), cfg_yaml, device)
        rb_models[s], _, _ = load_trained_model('roadbev_mono', Path(f'/data/lixl/protrav_project/runs/e6_roadbev_mono_s{s}'), cfg_yaml, device)

    conds = [
        ('clean', None, None),
        ('rot_pitch_-3', ('pitch', -3), None),
        ('rot_pitch_+3', ('pitch', 3), None),
        ('rot_pitch_-5', ('pitch', -5), None),
        ('rot_pitch_+5', ('pitch', 5), None),
        ('e13_fx570', None, 570.34),
    ]
    planners = ['oracle_gt', 'det_roadbev', 'det_ef_elev', 'indep_ucb', 'analytic_cvar', 'copula_ucb', 'copula_cvar']
    summary = {'dataset': 'ROS_V12.2_block60', 'conditions': {}}
    csv_rows = []

    for cname, perturb, fx_ov in conds:
        ds = RosCarDataset(str(splits_dir / 'block60_test.csv'), cfg_yaml, augment=False, perturb=perturb, fx_override=fx_ov)
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)

        samplers = {}
        ells = {}
        for s in seeds:
            pf = pit_fits['roscar']['ef_elev'][str(s)]
            ells[s] = (float(pf['ell_z_cells']), float(pf['ell_x_cells']))
            samplers[s] = GaussianCopulaSampler(96, 60, ells[s][0], ells[s][1], device=device)

        rng_gens = {s: torch.Generator(device=device).manual_seed(50000 + s) for s in seeds}
        accs = {(s, pl): ReplayStatsAccumulator() for s in seeds for pl in planners}
        oracle_acc = ReplayStatsAccumulator()

        with torch.inference_mode():
            for fi, b in enumerate(loader):
                gt = b['gt_cm'].to(device, non_blocking=True)[0]
                in_m = b['inrange_mask'].to(device, non_blocking=True)[0]
                ovf_m = b['overflow_mask'].to(device, non_blocking=True)[0]
                gt_trav = compute_gt_traversability(gt, in_m, ovf_m, trav_cfg)

                c_oracle = torch.where(gt_trav['eval_valid_mask'], gt_trav['cost'], torch.zeros_like(gt_trav['cost']))
                p_oracle = torch.where(gt_trav['eval_valid_mask'], gt_trav['lethal'].float(), torch.zeros_like(gt_trav['cost']))
                mppi_gen = torch.Generator(device=device).manual_seed(900000 + fi)
                oracle_rec = mppi_plan_and_score(
                    c_oracle, p_oracle, gt_trav, (-0.90, 0.90), (1.20, 4.08), 0.03,
                    (0.0, 1.28), 3.75, (0.35, 0.60), 65, (0.10, 0.13), mppi_gen, oracle_safe=True
                )
                is_oracle_safe = (oracle_rec['lethal_hit'] < 0.5) and (oracle_rec['goal_reach'] > 0.5)
                oracle_rec['oracle_safe'] = 1.0 if is_oracle_safe else 0.0
                oracle_acc.update(oracle_rec)

                for s in seeds:
                    lg_rb = run_forward(rb_models[s], 'roadbev_mono', b, device)
                    mom_rb = logits_to_moments(lg_rb, bin_centers_t, t_rb[s])
                    p_ovf_rb, _ = compute_tail_overflow_probs(mom_rb['probs'][0], bin_centers_t, 15.0)
                    sr, slr, rr = compute_geometry_batch(mom_rb['mu'][0], trav_cfg.res_m, trav_cfg.footprint_hw)
                    c_rb, l_rb = compute_cost_from_geometry(sr, slr, rr, trav_cfg, ovf_lethal_mask=(p_ovf_rb > trav_cfg.p_ovf_thresh))

                    lg_ef = run_forward(ef_models[s], 'ef_elev', b, device)
                    mom_ef = logits_to_moments(lg_ef, bin_centers_t, t_ef[s])
                    cmaps = build_planner_costmaps(
                        mom_ef['probs'][0], bin_centers_t, trav_cfg, samplers[s], ells[s][0], ells[s][1], rng_gens[s]
                    )
                    cmaps['det_roadbev'] = (c_rb, l_rb.float())

                    for pl in planners:
                        if pl == 'oracle_gt':
                            accs[(s, pl)].update(oracle_rec)
                        else:
                            mppi_gen_p = torch.Generator(device=device).manual_seed(900000 + fi)
                            rec = mppi_plan_and_score(
                                cmaps[pl][0], cmaps[pl][1], gt_trav, (-0.90, 0.90), (1.20, 4.08), 0.03,
                                (0.0, 1.28), 3.75, (0.35, 0.60), 65, (0.10, 0.13), mppi_gen_p, oracle_safe=is_oracle_safe
                            )
                            accs[(s, pl)].update(rec)

        cond_out = {}
        for pl in planners:
            per_s = [accs[(s, pl)].summarize() for s in seeds]
            agg = _agg_seed_stats(per_s)
            cond_out[pl] = {'per_seed': {str(s): per_s[i] for i, s in enumerate(seeds)}, **agg}
            csv_rows.append({'dataset': 'roscar', 'condition': cname, 'planner': pl, 'agg': '3seed_mean', **agg['mean']})
            csv_rows.append({'dataset': 'roscar', 'condition': cname, 'planner': pl, 'agg': '3seed_sd', **agg['sd']})
        summary['conditions'][cname] = cond_out
        print(
            f"[ROS Replay] {cname} | oracle LHR={cond_out['oracle_gt']['mean']['Lethal_Hit_Rate_pct']:.2f}% | "
            f"det_rb={cond_out['det_roadbev']['mean']['Lethal_Hit_Rate_pct']:.2f}% | "
            f"det_ef={cond_out['det_ef_elev']['mean']['Lethal_Hit_Rate_pct']:.2f}% | "
            f"copula_cvar={cond_out['copula_cvar']['mean']['Lethal_Hit_Rate_pct']:.2f}% "
            f"(SafeSucc={cond_out['copula_cvar']['mean']['Safe_Success_Rate_pct']:.1f}%)",
            flush=True,
        )

    (out_dir / 'roscar_replay_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with (out_dir / 'roscar_replay_summary.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)


def run_blindzone_memory_replay(out_dir: Path, device: torch.device):
    """Evaluate RollingElevationMap on contiguous ROS V12.2 clips for [0.20, 1.47)m blind-zone recovery."""
    cfg_yaml = yaml.safe_load((PKG_ROOT / 'configs/roscar_ef_elev.yaml').read_text(encoding='utf-8'))
    data_root = Path(cfg_yaml['paths']['data_root'])
    gt_root = Path(cfg_yaml['paths']['gt_root'])
    ev = json.loads(Path('/data/lixl/protrav_project/results/e6_roscar/ef_elev_eval.json').read_text(encoding='utf-8'))
    t_s307 = float(ev['T_scalar']['307'])
    model, _, _ = load_trained_model('ef_elev', Path('/data/lixl/protrav_project/runs/e6_ef_elev_s307'), cfg_yaml, device)
    bin_centers_t = to_torch(make_bin_centers(80, 20.0, 0.5), dtype=torch.float32).to(device)

    split_results = {}
    for split_name in ('block60_test', 'loro_r03_test'):
        ds = RosCarDataset(str(Path(cfg_yaml['paths']['splits_dir']) / f'{split_name}.csv'), cfg_yaml, augment=False)
        # Sort by recording + rec_idx so clips run chronologically
        order = sorted(range(len(ds.rows)), key=lambda i: (ds.rows[i]['rec_short'], int(ds.rows[i]['rec_idx'])))

        pred_map = RollingElevationMap(size_m=5.01, res_m=0.03, q_dist_cm2_per_m=0.35, q_time_cm2_per_s=0.08)
        gt_map = RollingElevationMap(size_m=5.01, res_m=0.03, q_dist_cm2_per_m=0.01, q_time_cm2_per_s=0.005)

        last_rec = None
        last_idx = None
        last_pose = None
        last_t = None
        resets_glitch = 0
        resets_gap = 0

        all_bz_cov_single = []
        all_bz_cov_roll = []
        moving_bz_cov_roll = []
        bz_abs_errs = []
        bz_gt_valid_cnt = 0

        with torch.inference_mode():
            for ds_i in order:
                row = ds.rows[ds_i]
                rec = row['recording']
                rec_short = row['rec_short']
                rec_idx = int(row['rec_idx'])
                sid = row['sample_id']

                od = json.loads((data_root / rec / 'odometry' / f'{sid}.json').read_text(encoding='utf-8'))
                oc = od['topics']['/odom_combined']['nearest']
                px = float(oc['message.pose.pose.position.x'])
                py = float(oc['message.pose.pose.position.y'])
                qz = float(oc['message.pose.pose.orientation.z'])
                qw = float(oc['message.pose.pose.orientation.w'])
                yaw = 2.0 * math.atan2(qz, qw)
                stamp_s = float(od['anchor_timestamp_ns']) * 1e-9

                gap_reset = (last_rec != rec_short) or (last_idx is None) or ((rec_idx - last_idx) > 2)
                glitch_reset = False
                if not gap_reset and last_pose is not None:
                    ds_m = math.hypot(px - last_pose[0], py - last_pose[1])
                    dyaw_deg = abs(math.degrees(math.atan2(math.sin(yaw - last_pose[2]), math.cos(yaw - last_pose[2]))))
                    dt_s = max(stamp_s - last_t, 1e-3)
                    if ds_m > 0.45 or dyaw_deg > 25.0 or (ds_m / dt_s) > 2.2 or (dyaw_deg / dt_s) > 90.0:
                        glitch_reset = True

                if gap_reset or glitch_reset:
                    pred_map.reset()
                    gt_map.reset()
                    if gap_reset and last_rec is not None:
                        resets_gap += 1
                    if glitch_reset:
                        resets_glitch += 1
                    steps_in_clip = 0
                    clip_start_pose = (px, py)
                else:
                    steps_in_clip += 1

                item = ds[ds_i]
                x = item['image'].unsqueeze(0).to(device)
                lg = model.components(x)['logits'].float()
                mom = logits_to_moments(lg, bin_centers_t, t_s307)
                mu_np = to_numpy(mom['mu'][0])
                sig_np = to_numpy(mom['sigma'][0])
                povf_np = to_numpy(mom['p_ovf'][0])

                with np.load(gt_root / row['gt_npz'], allow_pickle=False) as d:
                    vis_crop = d['vis_mask'].astype(bool)
                    gt_cm = d['gt_cm'].astype(np.float32)
                    in_m = d['valid_mask'].astype(bool) & vis_crop & (~d['overflow_mask'].astype(bool))

                # Evaluate rolling blind-zone [0.20, 1.47)m PRIOR to fusing frame t (past observations only)
                # Note: single-frame camera FOV in [0.20, 1.47)m has ~0% coverage (z_min=1.467m)
                bz_pred = pred_map.extract_egocentric(px, py, yaw, roi_x=(-0.90, 0.90), roi_z=(0.20, 1.47), res_m=0.03)
                bz_gt = gt_map.extract_egocentric(px, py, yaw, roi_x=(-0.90, 0.90), roi_z=(0.20, 1.47), res_m=0.03)

                # Single-frame visibility in [1.20, 1.47)m inside [0.20, 1.47)m
                # [1.20, 1.47)m corresponds to bottom 9 rows of 96x60 vis_crop -> out of 42 blind-zone rows!
                sf_cov_pct = 100.0 * float(np.sum(vis_crop[-9:, :])) / float(bz_pred['valid'].size)
                roll_cov_pct = 100.0 * float(np.mean(bz_pred['valid']))
                all_bz_cov_single.append(sf_cov_pct)
                all_bz_cov_roll.append(roll_cov_pct)

                disp_from_start = math.hypot(px - clip_start_pose[0], py - clip_start_pose[1])
                if steps_in_clip >= 4 and disp_from_start >= 0.30:
                    moving_bz_cov_roll.append(roll_cov_pct)
                    both_v = bz_pred['valid'] & bz_gt['valid']
                    if np.any(both_v):
                        err = np.abs(bz_pred['mu'][both_v] - bz_gt['mu'][both_v])
                        bz_abs_errs.append(float(np.mean(err)))
                        bz_gt_valid_cnt += int(np.sum(both_v))

                # Now fuse frame t's camera-visible [1.47, 4.08)m observations into rolling maps
                pred_map.update(px, py, yaw, mu_np, sig_np, p_ovf_bev=povf_np, obs_mask=vis_crop, stamp_s=stamp_s)
                gt_map.update(px, py, yaw, gt_cm, np.full_like(gt_cm, 0.3), obs_mask=in_m, stamp_s=stamp_s)

                last_rec = rec_short
                last_idx = rec_idx
                last_pose = (px, py, yaw)
                last_t = stamp_s

        split_results[split_name] = {
            'frames': len(order),
            'resets_gap': resets_gap,
            'resets_odom_glitch': resets_glitch,
            'single_frame_bz_coverage_pct': float(np.mean(all_bz_cov_single)),
            'rolling_bz_coverage_all_pct': float(np.mean(all_bz_cov_roll)),
            'moving_frames': len(moving_bz_cov_roll),
            'rolling_bz_coverage_moving_pct': float(np.mean(moving_bz_cov_roll)) if moving_bz_cov_roll else 0.0,
            'rolling_bz_mae_cm': float(np.mean(bz_abs_errs)) if bz_abs_errs else float('nan'),
            'rolling_bz_eval_cells': int(bz_gt_valid_cnt),
        }
        print(f"[BlindZone {split_name}] single={split_results[split_name]['single_frame_bz_coverage_pct']:.2f}% -> rolling_all={split_results[split_name]['rolling_bz_coverage_all_pct']:.1f}%, moving={split_results[split_name]['rolling_bz_coverage_moving_pct']:.1f}%, MAE={split_results[split_name]['rolling_bz_mae_cm']:.2f} cm (glitches={resets_glitch})", flush=True)

    (out_dir / 'blindzone_memory_summary.json').write_text(json.dumps(split_results, indent=2), encoding='utf-8')


def run_data1_replay(out_dir: Path, device: torch.device, pit_fits: dict):
    seeds = [307, 1101, 2202]
    ckpt_map = {
        307: EXP_ROOT / 'data1_ef_half_bump_20261025/runs/EF_s307/checkpoints/best.ckpt',
        1101: Path('/data/lixl/roadbev_experiments/data1_ef_multiseed_20261201/runs/EF_s1101/checkpoints/best.ckpt'),
        2202: Path('/data/lixl/roadbev_experiments/data1_ef_multiseed_20261201/runs/EF_s2202/checkpoints/best.ckpt'),
    }
    cfg_m = json.loads((EXP_ROOT / 'data1_ef_half_bump_20261025/runs/EF_s307/run_config.json').read_text())
    t_json = json.loads(Path('/data/lixl/protrav_project/results/zero_retrain/data1_ef_uncertainty.json').read_text())
    t_scalar = {int(s): float(v) for s, v in t_json['T_scalar'].items()}

    trav_cfg = TraversabilityConfig(
        res_m=0.03, footprint_hw=(15, 15), h_clr_cm=5.0, theta_max_deg=15.0, r_max_cm=2.0, elev_min_cm=-25.0, cla_res_cm=0.5, num_bins=100
    )
    bin_centers_t = to_torch(make_bin_centers(100, 25.0, 0.5), dtype=torch.float32).to(device)
    test_ds = Data1EFFrames('test')
    h_d1, w_d1 = int(test_ds[0]['gt_cm'].shape[0]), int(test_ds[0]['gt_cm'].shape[1])
    zero_ovf = torch.zeros((h_d1, w_d1), dtype=torch.bool, device=device)

    models, samplers, ells = {}, {}, {}
    for s in seeds:
        m = SelfSfree(cfg_m, initialize=False).to(device).eval()
        c = torch.load(ckpt_map[s], map_location='cpu', weights_only=False)
        m.load_state_dict(c['model'], strict=True)
        models[s] = m
        pf = pit_fits['data1']['EF-Elev_mono'][str(s)]
        ells[s] = (float(pf['ell_z_cells']), float(pf['ell_x_cells']))
        samplers[s] = GaussianCopulaSampler(h_d1, w_d1, ells[s][0], ells[s][1], device=device)

    planners = ['oracle_gt', 'det_ef_elev', 'indep_ucb', 'analytic_cvar', 'copula_ucb', 'copula_cvar']
    rng_gens = {s: torch.Generator(device=device).manual_seed(60000 + s) for s in seeds}
    accs = {(s, pl): ReplayStatsAccumulator() for s in seeds for pl in planners}

    with torch.inference_mode():
        for fi, b in enumerate(DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)):
            x = b['image'].to(device, non_blocking=True)
            gt = b['gt_cm'].to(device, non_blocking=True)[0]
            mask = b['eval_mask'].to(device, non_blocking=True)[0]
            gt_trav = compute_gt_traversability(gt, mask, zero_ovf, trav_cfg)

            c_oracle = torch.where(gt_trav['eval_valid_mask'], gt_trav['cost'], torch.zeros_like(gt_trav['cost']))
            p_oracle = torch.where(gt_trav['eval_valid_mask'], gt_trav['lethal'].float(), torch.zeros_like(gt_trav['cost']))
            mppi_gen = torch.Generator(device=device).manual_seed(950000 + fi)
            oracle_rec = mppi_plan_and_score(
                c_oracle, p_oracle, gt_trav, (-1.20, 1.20), (4.00, 10.00), 0.03,
                (0.0, 4.20), 9.20, (0.65, 1.20), 75, (0.20, 0.20), mppi_gen, oracle_safe=True
            )
            is_oracle_safe = (oracle_rec['lethal_hit'] < 0.5) and (oracle_rec['goal_reach'] > 0.5)
            oracle_rec['oracle_safe'] = 1.0 if is_oracle_safe else 0.0

            for s in seeds:
                lg = models[s].components(x)['logits'].float()
                mom = logits_to_moments(lg, bin_centers_t, t_scalar[s])
                cmaps = build_planner_costmaps(mom['probs'][0], bin_centers_t, trav_cfg, samplers[s], ells[s][0], ells[s][1], rng_gens[s])
                for pl in planners:
                    if pl == 'oracle_gt':
                        accs[(s, pl)].update(oracle_rec)
                    else:
                        mppi_gen_p = torch.Generator(device=device).manual_seed(950000 + fi)
                        rec = mppi_plan_and_score(
                            cmaps[pl][0], cmaps[pl][1], gt_trav, (-1.20, 1.20), (4.00, 10.00), 0.03,
                            (0.0, 4.20), 9.20, (0.65, 1.20), 75, (0.20, 0.20), mppi_gen_p, oracle_safe=is_oracle_safe
                        )
                        accs[(s, pl)].update(rec)

    summary = {'dataset': 'data1', 'planners': {}}
    csv_rows = []
    for pl in planners:
        per_s = [accs[(s, pl)].summarize() for s in seeds]
        agg = _agg_seed_stats(per_s)
        summary['planners'][pl] = {'per_seed': {str(s): per_s[i] for i, s in enumerate(seeds)}, **agg}
        csv_rows.append({'dataset': 'data1', 'planner': pl, 'agg': '3seed_mean', **agg['mean']})
        csv_rows.append({'dataset': 'data1', 'planner': pl, 'agg': '3seed_sd', **agg['sd']})

    (out_dir / 'data1_replay_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with (out_dir / 'data1_replay_summary.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)


def run_rsrd_replay(out_dir: Path, device: torch.device, pit_fits: dict):
    man = json.loads((EXP_ROOT / 'exp24_rsrd_dense_dataset_only_s307_20261014/artifacts/manifest.json').read_text())
    samples = man['split']['test']
    gt_dir = EXP_ROOT / 'rsrd_dense_exact_cache_20261014/artifacts/gt/test'
    rsrd_sum = json.loads(Path('/data/lixl/protrav_project/results/zero_retrain/rsrd_uncertainty_summary.json').read_text())

    trav_cfg = TraversabilityConfig(res_m=0.03, footprint_hw=(9, 7), h_clr_cm=2.5, theta_max_deg=15.0, r_max_cm=1.2)
    bin_centers_t = to_torch(make_bin_centers(80, 20.0, 0.5), dtype=torch.float32).to(device)
    conds = [c for c in build_rsrd_conditions() if c['name'] in ('clean', 'rot_pitch_-5', 'rot_pitch_+5')]
    seeds = [307, 1101, 2202]

    sfree_m, base_m = {}, {}
    t_sf = {int(s): float(v) for s, v in rsrd_sum['methods']['S_free']['full_clean_T'].items()}
    t_ba = {int(s): float(v) for s, v in rsrd_sum['methods']['baseline_aug']['full_clean_T'].items()}
    for s in seeds:
        sfree_m[s], _, _ = load_rsrd_model('S_free', s, device)
        base_m[s], _, _ = load_rsrd_model('baseline_aug', s, device)

    planners = ['oracle_gt', 'det_roadbev', 'det_ef_elev', 'indep_ucb', 'analytic_cvar', 'copula_ucb', 'copula_cvar']
    summary = {'dataset': 'RSRD-dense', 'conditions': {}}
    csv_rows = []
    zero_ovf = torch.zeros((164, 64), dtype=torch.bool, device=device)

    for cond in conds:
        ds_sf = RSRDCondDataset(samples, gt_dir, cond, is_baseline=False)
        ds_ba = RSRDCondDataset(samples, gt_dir, cond, is_baseline=True)
        samplers, ells = {}, {}
        for s in seeds:
            pf = pit_fits['rsrd']['S_free'][str(s)]
            ells[s] = (float(pf['ell_z_cells']), float(pf['ell_x_cells']))
            samplers[s] = GaussianCopulaSampler(164, 64, ells[s][0], ells[s][1], device=device)

        rng_gens = {s: torch.Generator(device=device).manual_seed(70000 + s) for s in seeds}
        accs = {(s, pl): ReplayStatsAccumulator() for s in seeds for pl in planners}

        with torch.inference_mode():
            for fi in range(len(ds_sf)):
                b_sf = ds_sf[fi]
                b_ba = ds_ba[fi]
                gt = b_sf['gt_cm'].to(device)
                mask = b_sf['eval_mask'].to(device)
                gt_trav = compute_gt_traversability(gt, mask, zero_ovf, trav_cfg)

                c_oracle = torch.where(gt_trav['eval_valid_mask'], gt_trav['cost'], torch.zeros_like(gt_trav['cost']))
                p_oracle = torch.where(gt_trav['eval_valid_mask'], gt_trav['lethal'].float(), torch.zeros_like(gt_trav['cost']))
                mppi_gen = torch.Generator(device=device).manual_seed(980000 + fi)
                oracle_rec = mppi_plan_and_score(
                    c_oracle, p_oracle, gt_trav, (-1.00, 0.92), (2.16, 7.08), 0.03,
                    (0.0, 2.30), 6.50, (0.55, 0.90), 75, (0.10, 0.13), mppi_gen, oracle_safe=True
                )
                is_oracle_safe = (oracle_rec['lethal_hit'] < 0.5) and (oracle_rec['goal_reach'] > 0.5)
                oracle_rec['oracle_safe'] = 1.0 if is_oracle_safe else 0.0

                x_sf = b_sf['image'].unsqueeze(0).to(device)
                x_ba = b_ba['image'].unsqueeze(0).to(device)
                idx_ba = b_ba['indices'].unsqueeze(0).to(device)

                for s in seeds:
                    lg_ba = base_m[s].components(x_ba, idx_ba)['logits'].float()
                    mom_ba = logits_to_moments(lg_ba, bin_centers_t, t_ba[s])
                    p_ovf_ba, _ = compute_tail_overflow_probs(mom_ba['probs'][0], bin_centers_t, 15.0)
                    sr, slr, rr = compute_geometry_batch(mom_ba['mu'][0], trav_cfg.res_m, trav_cfg.footprint_hw)
                    c_ba, l_ba = compute_cost_from_geometry(sr, slr, rr, trav_cfg, ovf_lethal_mask=(p_ovf_ba > trav_cfg.p_ovf_thresh))

                    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                        lg_sf = sfree_m[s].components(x_sf)['logits']
                    mom_sf = logits_to_moments(lg_sf.float(), bin_centers_t, t_sf[s])
                    cmaps = build_planner_costmaps(mom_sf['probs'][0], bin_centers_t, trav_cfg, samplers[s], ells[s][0], ells[s][1], rng_gens[s])
                    cmaps['det_roadbev'] = (c_ba, l_ba.float())

                    for pl in planners:
                        if pl == 'oracle_gt':
                            accs[(s, pl)].update(oracle_rec)
                        else:
                            mppi_gen_p = torch.Generator(device=device).manual_seed(980000 + fi)
                            rec = mppi_plan_and_score(
                                cmaps[pl][0], cmaps[pl][1], gt_trav, (-1.00, 0.92), (2.16, 7.08), 0.03,
                                (0.0, 2.30), 6.50, (0.55, 0.90), 75, (0.10, 0.13), mppi_gen_p, oracle_safe=is_oracle_safe
                            )
                            accs[(s, pl)].update(rec)

        cond_out = {}
        for pl in planners:
            per_s = [accs[(s, pl)].summarize() for s in seeds]
            agg = _agg_seed_stats(per_s)
            cond_out[pl] = {'per_seed': {str(s): per_s[i] for i, s in enumerate(seeds)}, **agg}
            csv_rows.append({'dataset': 'rsrd', 'condition': cond['name'], 'planner': pl, 'agg': '3seed_mean', **agg['mean']})
            csv_rows.append({'dataset': 'rsrd', 'condition': cond['name'], 'planner': pl, 'agg': '3seed_sd', **agg['sd']})
        summary['conditions'][cond['name']] = cond_out
        print(f"[RSRD Replay] {cond['name']} | oracle LHR={cond_out['oracle_gt']['mean']['Lethal_Hit_Rate_pct']:.2f}% | det_ef={cond_out['det_ef_elev']['mean']['Lethal_Hit_Rate_pct']:.2f}% | copula_cvar={cond_out['copula_cvar']['mean']['Lethal_Hit_Rate_pct']:.2f}%", flush=True)

    (out_dir / 'rsrd_replay_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    with (out_dir / 'rsrd_replay_summary.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['roscar', 'blindzone', 'data1', 'rsrd', 'all'], default='all')
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--prop-dir', type=Path, default=Path('/data/lixl/protrav_project/results/phase3_propagation'))
    ap.add_argument('--out-dir', type=Path, default=Path('/data/lixl/protrav_project/results/phase3_replay'))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f'cuda:{args.gpu}')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True

    pit_fits = {}
    for pfile in ('pit_correlation_fits_roscar.json', 'pit_correlation_fits_data1.json', 'pit_correlation_fits_rsrd.json', 'pit_correlation_fits.json'):
        fp = args.prop_dir / pfile
        if fp.exists():
            pit_fits.update(json.loads(fp.read_text(encoding='utf-8')))

    if args.mode in ('roscar', 'all'):
        run_roscar_replay(args.out_dir, device, pit_fits)
    if args.mode in ('blindzone', 'all'):
        run_blindzone_memory_replay(args.out_dir, device)
    if args.mode in ('data1', 'all'):
        run_data1_replay(args.out_dir, device, pit_fits)
    if args.mode in ('rsrd', 'all'):
        run_rsrd_replay(args.out_dir, device, pit_fits)


if __name__ == '__main__':
    main()
