"""Generate English publication-ready Phase 3 summary figures (Python 3.7 compatible)."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_pit_correlation(prop_dir, out_path):
    pit = {}
    for fn in ('pit_correlation_fits.json', 'pit_correlation_fits_roscar.json', 'pit_correlation_fits_data1.json', 'pit_correlation_fits_rsrd.json'):
        p = prop_dir / fn
        if p.exists():
            pit.update(json.loads(p.read_text(encoding='utf-8')))

    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=180)
    specs = [
        ('ROS V12.2 (EF-Elev)', pit.get('roscar', {}).get('ef_elev', {}).get('307'), '#1f77b4', '-o'),
        ('ROS V12.2 (RoadBEV-mono)', pit.get('roscar', {}).get('roadbev_mono', {}).get('307'), '#ff7f0e', '--s'),
        ('data1 (EF-Elev mono)', pit.get('data1', {}).get('EF-Elev_mono', {}).get('307'), '#2ca02c', '-^'),
        ('RSRD-dense (S_free)', pit.get('rsrd', {}).get('S_free', {}).get('307'), '#d62728', '-D'),
    ]
    for label, entry, col, fmt in specs:
        if not entry or 'curve' not in entry:
            continue
        curve = entry['curve']
        d_m = [c['dist_m'] * 100.0 for c in curve]
        rho = [c['emp_rho'] for c in curve]
        lz = entry.get('ell_z_m', entry.get('ell_m', 0.0)) * 100.0
        lx = entry.get('ell_x_m', entry.get('ell_m', 0.0)) * 100.0
        ax.plot(d_m, rho, fmt, color=col, markersize=4, linewidth=1.6, label='{} (lz={:.1f}cm, lx={:.1f}cm)'.format(label, lz, lx))

    ax.set_xlabel('Spatial Lag Distance (cm)', fontsize=11)
    ax.set_ylabel('Empirical PIT Normal-Score Correlation', fontsize=11)
    ax.set_title('Empirical Spatial Correlation of Calibrated PIT Residuals (Seed 307)', fontsize=12, fontweight='bold')
    ax.set_xlim(0.0, 32.0)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend(fontsize=8.5, loc='lower left')
    fig.tight_layout()
    fig.savefig(str(out_path))
    plt.close(fig)


def _mean_pair(cond_dict, c1, c2, variant, key):
    v1 = cond_dict[c1][variant]['mean'][key]
    v2 = cond_dict[c2][variant]['mean'][key]
    return 0.5 * (v1 + v2)


def plot_e11_e12_propagation(prop_dir, out_path):
    ros = json.loads((prop_dir / 'roscar_e11_e12_summary.json').read_text(encoding='utf-8'))
    conds = ros['methods']['ef_elev']['conditions']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180)

    # Panel A: Terrain Roughness Realism on Clean
    variants_r = ['det', 'analytic_cvar125', 'copula_M32_cvar125', 'indep_M32_cvar125']
    labels_r = ['Deterministic', 'Analytic Corr', 'Copula (M=32)', 'Independent (M=32)']
    vals_r = [conds['clean'][v]['mean']['Mean_Pred_Rough_cm'] for v in variants_r]
    gt_r = conds['clean']['det']['mean']['Mean_GT_Rough_cm']
    colors_r = ['#7f7f7f', '#17becf', '#1f77b4', '#d62728']

    bars = ax1.bar(range(len(variants_r)), vals_r, color=colors_r, width=0.58)
    ax1.axhline(gt_r, color='#2ca02c', linestyle='--', linewidth=2.0, label='GT Roughness ({:.3f} cm)'.format(gt_r))
    ax1.set_xticks(range(len(variants_r)))
    ax1.set_xticklabels(labels_r, fontsize=9, rotation=12)
    ax1.set_ylabel('Mean Footprint Roughness (cm)', fontsize=10.5)
    ax1.set_title('(a) Terrain Roughness Realism (ROS V12.2 Clean)', fontsize=11, fontweight='bold')
    for b, v in zip(bars, vals_r):
        ax1.text(b.get_x() + b.get_width() * 0.5, v + 0.05, '{:.3f}'.format(v), ha='center', va='bottom', fontsize=8.5)
    ax1.legend(fontsize=9, loc='upper left')
    ax1.grid(True, axis='y', linestyle='--', alpha=0.35)

    # Panel B: False-Safe Rate (@0.5) across conditions
    cond_labels = ['Clean', 'Pitch +/-3 deg', 'Pitch +/-5 deg', 'E13 fx=570']
    plot_specs = [
        ('Det (EF-Elev)', 'det', '#7f7f7f', '--o'),
        ('Analytic CVaR', 'analytic_cvar125', '#17becf', '-.^'),
        ('Copula UCB(1)', 'copula_M32_ucb1', '#ff7f0e', '-s'),
        ('Copula CVaR(0.125)', 'copula_M32_cvar125', '#1f77b4', '-D'),
    ]
    x_idx = np.arange(len(cond_labels))
    for lbl, vkey, col, fmt in plot_specs:
        ys = [
            conds['clean'][vkey]['mean']['False_Safe_Rate@0.5'] * 100.0,
            _mean_pair(conds, 'rot_pitch_-3', 'rot_pitch_+3', vkey, 'False_Safe_Rate@0.5') * 100.0,
            _mean_pair(conds, 'rot_pitch_-5', 'rot_pitch_+5', vkey, 'False_Safe_Rate@0.5') * 100.0,
            conds['e13_fx570'][vkey]['mean']['False_Safe_Rate@0.5'] * 100.0,
        ]
        ax2.plot(x_idx, ys, fmt, color=col, linewidth=1.8, markersize=5, label=lbl)

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(cond_labels, fontsize=9.5)
    ax2.set_ylabel('False-Safe Rate on Lethal Hazards (%)', fontsize=10.5)
    ax2.set_title('(b) Missed Lethal Hazard Rate Across Perturbations', fontsize=11, fontweight='bold')
    ax2.set_ylim(0.0, 105.0)
    ax2.grid(True, linestyle='--', alpha=0.35)
    ax2.legend(fontsize=8.5, loc='center right')

    fig.tight_layout()
    fig.savefig(str(out_path))
    plt.close(fig)


def plot_counterfactual_replay(replay_dir, out_path):
    ros = json.loads((replay_dir / 'roscar_replay_summary.json').read_text(encoding='utf-8'))
    conds = ros['conditions']
    cond_labels = ['Clean', 'Pitch +/-3 deg', 'Pitch +/-5 deg', 'E13 fx=570']
    planners = [
        ('Oracle GT', 'oracle_gt', '#2ca02c', '--*'),
        ('Det RoadBEV', 'det_roadbev', '#d62728', '-o'),
        ('Det EF-Elev', 'det_ef_elev', '#7f7f7f', '-^'),
        ('Indep UCB', 'indep_ucb', '#9467bd', ':x'),
        ('Analytic CVaR', 'analytic_cvar', '#17becf', '-.v'),
        ('Copula UCB', 'copula_ucb', '#ff7f0e', '-s'),
        ('Copula CVaR (ProTrav)', 'copula_cvar', '#1f77b4', '-D'),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5), dpi=180)
    x_idx = np.arange(len(cond_labels))

    for lbl, pk, col, fmt in planners:
        lhr = [
            conds['clean'][pk]['mean']['Lethal_Hit_Rate_pct'],
            0.5 * (conds['rot_pitch_-3'][pk]['mean']['Lethal_Hit_Rate_pct'] + conds['rot_pitch_+3'][pk]['mean']['Lethal_Hit_Rate_pct']),
            0.5 * (conds['rot_pitch_-5'][pk]['mean']['Lethal_Hit_Rate_pct'] + conds['rot_pitch_+5'][pk]['mean']['Lethal_Hit_Rate_pct']),
            conds['e13_fx570'][pk]['mean']['Lethal_Hit_Rate_pct'],
        ]
        ssr = [
            conds['clean'][pk]['mean']['Safe_Success_Rate_pct'],
            0.5 * (conds['rot_pitch_-3'][pk]['mean']['Safe_Success_Rate_pct'] + conds['rot_pitch_+3'][pk]['mean']['Safe_Success_Rate_pct']),
            0.5 * (conds['rot_pitch_-5'][pk]['mean']['Safe_Success_Rate_pct'] + conds['rot_pitch_+5'][pk]['mean']['Safe_Success_Rate_pct']),
            conds['e13_fx570'][pk]['mean']['Safe_Success_Rate_pct'],
        ]
        ax1.plot(x_idx, lhr, fmt, color=col, linewidth=1.8, markersize=5, label=lbl)
        ax2.plot(x_idx, ssr, fmt, color=col, linewidth=1.8, markersize=5, label=lbl)

    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(cond_labels, fontsize=9.5)
    ax1.set_ylabel('Counterfactual Lethal Hit Rate (%)', fontsize=10.5)
    ax1.set_title('(a) MPPI Lethal Collision Rate (Lower is Safer)', fontsize=11, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.35)
    ax1.legend(fontsize=8.0, loc='upper left')

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(cond_labels, fontsize=9.5)
    ax2.set_ylabel('Safe Goal-Reach Success Rate (%)', fontsize=10.5)
    ax2.set_title('(b) Safe Navigation Success Rate (Higher is Better)', fontsize=11, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.35)
    ax2.legend(fontsize=8.0, loc='lower left')

    fig.tight_layout()
    fig.savefig(str(out_path))
    plt.close(fig)


def plot_blindzone_memory(replay_dir, out_path):
    bz = json.loads((replay_dir / 'blindzone_memory_summary.json').read_text(encoding='utf-8'))
    splits = ['block60_test', 'loro_r03_test']
    split_names = ['block60 Test (543 frames)', 'LORO r03 Test (264 frames)']

    sf_cov = [bz[s]['single_frame_bz_coverage_pct'] for s in splits]
    all_cov = [bz[s]['rolling_bz_coverage_all_pct'] for s in splits]
    mov_cov = [bz[s]['rolling_bz_coverage_moving_pct'] for s in splits]
    maes = [bz[s]['rolling_bz_mae_cm'] for s in splits]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2), dpi=180)
    x = np.arange(len(splits))
    w = 0.25
    b1 = ax1.bar(x - w, sf_cov, width=w, color='#7f7f7f', label='Single-Frame FOV')
    b2 = ax1.bar(x, all_cov, width=w, color='#17becf', label='Odom Rolling (All Frames)')
    b3 = ax1.bar(x + w, mov_cov, width=w, color='#1f77b4', label='Odom Rolling (Moving >=0.3m)')

    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() * 0.5, v + 1.5, '{:.1f}%'.format(v), ha='center', va='bottom', fontsize=8.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels(split_names, fontsize=9.5)
    ax1.set_ylabel('Blind-Zone [0.20, 1.47)m Coverage (%)', fontsize=10)
    ax1.set_title('(a) Ego Blind-Zone Coverage Recovery', fontsize=11, fontweight='bold')
    ax1.set_ylim(0.0, 110.0)
    ax1.grid(True, axis='y', linestyle='--', alpha=0.35)
    ax1.legend(fontsize=8.5, loc='upper left')

    b4 = ax2.bar(x, maes, width=0.42, color=['#1f77b4', '#2ca02c'])
    for bar, v in zip(b4, maes):
        ax2.text(bar.get_x() + bar.get_width() * 0.5, v + 0.05, '{:.2f} cm'.format(v), ha='center', va='bottom', fontsize=9.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(split_names, fontsize=9.5)
    ax2.set_ylabel('Blind-Zone Elevation MAE (cm)', fontsize=10)
    ax2.set_title('(b) Rolling Memory Blind-Zone Accuracy', fontsize=11, fontweight='bold')
    ax2.set_ylim(0.0, max(maes) * 1.35 + 0.2)
    ax2.grid(True, axis='y', linestyle='--', alpha=0.35)

    fig.tight_layout()
    fig.savefig(str(out_path))
    plt.close(fig)


def main():
    prop_dir = Path('/data/lixl/protrav_project/results/phase3_propagation')
    replay_dir = Path('/data/lixl/protrav_project/results/phase3_replay')
    out_dir = Path('/data/lixl/protrav_project/results/phase3_figures')
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_pit_correlation(prop_dir, out_dir / 'pit_spatial_correlation.png')
    plot_e11_e12_propagation(prop_dir, out_dir / 'e11_e12_propagation_comparison.png')
    plot_counterfactual_replay(replay_dir, out_dir / 'p32_counterfactual_replay.png')
    plot_blindzone_memory(replay_dir, out_dir / 'p32_blindzone_rolling_memory.png')
    print('Saved 4 Phase 3 figures to', out_dir)


if __name__ == '__main__':
    main()
