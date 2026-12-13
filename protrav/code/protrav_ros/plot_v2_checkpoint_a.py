"""Render AC-T3-6 pitch sign verification figure and 40 T6b G3 GT hazard panel PNGs (Python 3.7 isfusion)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


def render_pitch_sign():
    t3_dir = Path('/data/lixl/protrav_project/results/r550_v2/T3_eval')
    d = np.load(t3_dir / 'pitch_sign_payload.npz')
    sid = str(d['sample_id'])
    v_nom = float(d['v_nom_crop'])
    v_p3 = float(d['v_p3_crop'])
    v_m3 = float(d['v_m3_crop'])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=140)
    panels = [
        ('Clean (delta_cam = I)', d['img_clean'], v_nom, None),
        ('rot_pitch_+3 (horizon moves UP -> camera pitches DOWN)', d['img_p3'], v_nom, v_p3),
        ('rot_pitch_-3 (horizon moves DOWN -> camera pitches UP)', d['img_m3'], v_nom, v_m3),
    ]
    for ax, (title, img, vn, vw) in zip(axes, panels):
        ax.imshow(img)
        ax.axhline(vn, color='cyan', linestyle='--', linewidth=1.6, label='Nominal horizon v={:.1f}'.format(vn))
        if vw is not None:
            ax.axhline(vw, color='yellow', linestyle='-', linewidth=1.6, label='Warped horizon v={:.1f}'.format(vw))
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel('u (px)')
        ax.set_ylabel('v_crop (px)')
        ax.legend(loc='upper right', fontsize=8)
    fig.suptitle('AC-T3-6 Attitude Perturbation Sign Check ({})'.format(sid), fontsize=11)
    fig.tight_layout()
    fig.savefig(t3_dir / 'pitch_sign_check.png', bbox_inches='tight')
    plt.close(fig)


def render_g3_panels():
    t6_dir = Path('/data/lixl/protrav_project/results/r550_v2/T6_planning')
    summary = json.loads((t6_dir / 'gt_gates_summary.json').read_text(encoding='utf-8'))
    panel_dir = t6_dir / 'gt_hazard_panel'
    data_dir = t6_dir / 'gt_hazard_panel_data'
    panel_dir.mkdir(parents=True, exist_ok=True)

    cmap_haz = mcolors.ListedColormap(['#2b2b2b', '#b8c0c8', '#e41a1c', '#ff7f00', '#a65628', '#984ea3'])
    norm_haz = mcolors.BoundaryNorm([0, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5], cmap_haz.N)
    legend_patches = [
        mpatches.Patch(color='#2b2b2b', label='Unobserved'),
        mpatches.Patch(color='#b8c0c8', label='Safe'),
        mpatches.Patch(color='#e41a1c', label='Step > 2.5cm'),
        mpatches.Patch(color='#ff7f00', label='Slope > 15deg'),
        mpatches.Patch(color='#a65628', label='Step + Slope'),
        mpatches.Patch(color='#984ea3', label='Overflow'),
    ]

    for idx, item in enumerate(summary['G3_panel_frames']):
        sid = item['sample_id']
        tag = item['tag']
        d = np.load(data_dir / '{}.npz'.format(sid))
        rgb = d['rgb_crop']
        roi_uv = d['roi_uv']
        gt_vis = d['gt_vis']
        hcode = d['hcode']

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=120)
        axes[0].imshow(rgb)
        ok = np.isfinite(roi_uv[0]) & np.isfinite(roi_uv[1])
        axes[0].plot(roi_uv[0, ok], roi_uv[1, ok], color='lime', linewidth=1.8)
        axes[0].set_xlim(0, 639)
        axes[0].set_ylim(255, 0)
        axes[0].set_title('Cropped RGB + Nominal ROI')

        gt_cmap = plt.cm.coolwarm.copy()
        gt_cmap.set_bad('#2b2b2b')
        im1 = axes[1].imshow(np.ma.masked_invalid(gt_vis), cmap=gt_cmap, vmin=-15.0, vmax=15.0, extent=[-0.90, 0.90, 1.20, 4.08])
        axes[1].set_title('GT Elevation (cm)')
        axes[1].set_xlabel('x (m)')
        axes[1].set_ylabel('z (m)')
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        axes[2].imshow(hcode, cmap=cmap_haz, norm=norm_haz, extent=[-0.90, 0.90, 1.20, 4.08], interpolation='nearest')
        axes[2].set_title('GT Hazard v2 (non-ovf={:.2f}%)'.format(item['non_ovf_pct']))
        axes[2].set_xlabel('x (m)')
        axes[2].legend(handles=legend_patches, loc='upper right', fontsize=7, framealpha=0.9)

        fig.suptitle('[{:02d}] {} | {} | feasible={} | HR={}'.format(idx + 1, tag, sid, item['feasible'], item['hr']), fontsize=10.5)
        fig.tight_layout()
        fig.savefig(panel_dir / '{:02d}_{}_{}.png'.format(idx + 1, tag, sid), bbox_inches='tight')
        plt.close(fig)

    print('Rendered pitch_sign_check.png and {} GT hazard panels'.format(len(summary['G3_panel_frames'])))


if __name__ == '__main__':
    render_pitch_sign()
    render_g3_panels()
