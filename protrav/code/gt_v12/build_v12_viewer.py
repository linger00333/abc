"""Build relief-visible V12.2 3-panel sample cards, QC distributions, and offline/HTTP HTML viewers.

Each card (1480x480 JPEG) renders:
  1. Left (640x480): RGB + zero-anchored adaptive V12.2 GT projection (using plane_abc)
  2. Middle: Relief-Stretched BEV (96x60 @ 3cm, centered at p50 + iso-contours)
  3. Right: Full-Range BEV [-20, +20] cm (+ 4cm contours + overflow/overhang markers) + V12.2 stats

Python 3.7 compatible; strictly uses /data/lixl/envs/isfusion/bin/python.
"""
import argparse
import base64
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

GT_V12_DIR = Path('/data/lixl/protrav_project/code/gt_v12')
if str(GT_V12_DIR) not in sys.path:
    sys.path.insert(0, str(GT_V12_DIR))

import gt_base_ops as v10  # noqa: E402
import gt_v12_core as v12  # noqa: E402

FULL_DIR = Path('/data/lixl/protrav_project/gt/roscar_v12')

_COOLWARM_CMAP = plt.get_cmap('coolwarm')
_COOLWARM_BGR_LUT = np.array(
    [
        [
            int(round(_COOLWARM_CMAP(i / 255.0)[2] * 255)),
            int(round(_COOLWARM_CMAP(i / 255.0)[1] * 255)),
            int(round(_COOLWARM_CMAP(i / 255.0)[0] * 255)),
        ]
        for i in range(256)
    ],
    dtype=np.uint8,
)


def _two_slope_bgr(vals, vmin, vcenter, vmax):
    """Map vals to BGR coolwarm with vcenter anchored strictly at LUT midpoint (white)."""
    v = np.asarray(vals, dtype=np.float64)
    t = np.empty_like(v, dtype=np.float64)
    low = v <= vcenter
    d_lo = max(float(vcenter) - float(vmin), 1e-6)
    d_hi = max(float(vmax) - float(vcenter), 1e-6)
    t[low] = 0.5 * np.clip((v[low] - float(vmin)) / d_lo, 0.0, 1.0)
    t[~low] = 0.5 + 0.5 * np.clip((v[~low] - float(vcenter)) / d_hi, 0.0, 1.0)
    idx = np.clip(np.round(t * 255.0).astype(np.int32), 0, 255)
    return _COOLWARM_BGR_LUT[idx]


def _smooth_grid_for_contours(gt_cm, valid_mask, out_w, out_h):
    """Smooth gt_cm over valid cells via normalized Gaussian blur and upsample for crisp contours."""
    w = valid_mask.astype(np.float32)
    v_sum = cv2.GaussianBlur(np.where(valid_mask, gt_cm, 0.0).astype(np.float32), (5, 5), 1.0)
    w_sum = cv2.GaussianBlur(w, (5, 5), 1.0)
    v_up = cv2.resize(v_sum, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    w_up = cv2.resize(w_sum, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    v_mask_up = cv2.resize(w, (out_w, out_h), interpolation=cv2.INTER_LINEAR) > 0.72
    valid_up = v_mask_up & (w_up > 0.25)
    gt_up = np.where(valid_up, v_up / np.maximum(w_up, 1e-5), 0.0)
    return gt_up, valid_up


def _draw_iso_contours(panel_img, x0, y0, gt_up, valid_up, levels, color=(45, 52, 62)):
    """Draw 1px topographic iso-elevation lines inside valid regions only."""
    bev_h, bev_w = gt_up.shape
    cross = np.zeros((bev_h, bev_w), dtype=bool)
    for lvl in levels:
        hi = gt_up >= float(lvl)
        cross[:-1, :] |= valid_up[:-1, :] & valid_up[1:, :] & (hi[:-1, :] != hi[1:, :])
        cross[:, :-1] |= valid_up[:, :-1] & valid_up[:, 1:] & (hi[:, :-1] != hi[:, 1:])
    roi = panel_img[y0:y0 + bev_h, x0:x0 + bev_w]
    roi[cross] = color


def _draw_bev_panel(
    right, x0, y0, cell_px, gt_cm, valid_mask, gt_up, valid_up,
    vmin, vcenter, vmax, levels, title1, title2, cb_labels,
    overhang_mask=None, overflow_mask=None
):
    bev_w = v12.W_BEV * cell_px
    bev_h = v12.H_BEV * cell_px
    bev_bgr = np.full((v12.H_BEV, v12.W_BEV, 3), 214, dtype=np.uint8)
    if valid_mask.any():
        bev_bgr[valid_mask] = _two_slope_bgr(gt_cm[valid_mask], vmin, vcenter, vmax)
    bev_img = cv2.resize(bev_bgr, (bev_w, bev_h), interpolation=cv2.INTER_NEAREST)
    right[y0:y0 + bev_h, x0:x0 + bev_w] = bev_img
    _draw_iso_contours(right, x0, y0, gt_up, valid_up, levels, color=(48, 54, 62))
    cv2.rectangle(right, (x0 - 1, y0 - 1), (x0 + bev_w, y0 + bev_h), (80, 80, 80), 1)

    if overhang_mask is not None and overhang_mask.any():
        hy, hx = np.nonzero(overhang_mask)
        for r_i, c_i in zip(hy, hx):
            cv2.circle(right, (x0 + int(c_i) * cell_px + 1, y0 + int(r_i) * cell_px + 1), 1, (20, 20, 20), -1)
    if overflow_mask is not None and overflow_mask.any():
        oy, ox = np.nonzero(overflow_mask)
        for r_i, c_i in zip(oy, ox):
            px0 = x0 + int(c_i) * cell_px
            py0 = y0 + int(r_i) * cell_px
            cv2.rectangle(right, (px0, py0), (px0 + cell_px - 1, py0 + cell_px - 1), (255, 0, 255), 1)

    cb_x = x0 + bev_w + 8
    cb_w = 14
    cb_vals = np.linspace(vmax, vmin, bev_h)
    cb_cols = _two_slope_bgr(cb_vals, vmin, vcenter, vmax)[:, None, :]
    right[y0:y0 + bev_h, cb_x:cb_x + cb_w] = np.repeat(cb_cols, cb_w, axis=1)
    cv2.rectangle(right, (cb_x - 1, y0 - 1), (cb_x + cb_w, y0 + bev_h), (90, 90, 90), 1)
    for lbl, frac in cb_labels:
        dy = int(round(frac * (bev_h - 10))) + 8
        cv2.putText(right, lbl, (cb_x + cb_w + 4, y0 + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (40, 40, 40), 1, cv2.LINE_AA)

    cv2.putText(right, title1, (x0 - 24, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (18, 52, 40), 1, cv2.LINE_AA)
    cv2.putText(right, title2, (x0 - 24, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (60, 70, 65), 1, cv2.LINE_AA)
    cv2.putText(right, '4.08m', (x0 - 42, y0 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (55, 55, 55), 1, cv2.LINE_AA)
    cv2.putText(right, '2.64m', (x0 - 42, y0 + bev_h // 2 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (55, 55, 55), 1, cv2.LINE_AA)
    cv2.putText(right, '1.20m', (x0 - 42, y0 + bev_h - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (55, 55, 55), 1, cv2.LINE_AA)
    cv2.putText(right, '-0.9m', (x0 - 6, y0 + bev_h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (55, 55, 55), 1, cv2.LINE_AA)
    cv2.putText(right, '0m', (x0 + bev_w // 2 - 8, y0 + bev_h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (55, 55, 55), 1, cv2.LINE_AA)
    cv2.putText(right, '+0.9m', (x0 + bev_w - 26, y0 + bev_h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (55, 55, 55), 1, cv2.LINE_AA)


def _file_to_b64_jpeg(img_path, max_width=1560, quality=84):
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        return ''
    h, w = bgr.shape[:2]
    if w > max_width:
        scale = float(max_width) / float(w)
        bgr = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return ''
    return base64.b64encode(enc.tobytes()).decode('ascii')


def _bytes_to_b64_jpeg(raw_bytes):
    return base64.b64encode(raw_bytes).decode('ascii')


_LIGHTBOX_CSS_JS = """
<style>
  body{max-width:1760px;margin:18px auto;padding:0 18px;background:#f4f5f2;color:#182420;font:14px/1.55 system-ui,-apple-system,sans-serif}
  h1,h2,h3{color:#12382c}
  .banner{padding:12px 16px;background:#e5f2ec;border-left:5px solid #166049;margin-bottom:14px;border-radius:4px}
  .toolbar{position:sticky;top:0;z-index:10;background:#fff;border:1px solid #d2dad4;padding:10px 14px;margin-bottom:16px;display:flex;flex-wrap:wrap;gap:8px;align-items:center;border-radius:6px;box-shadow:0 2px 8px rgba(0,0,0,0.06)}
  .btn{padding:5px 11px;border:1px solid #b9c5bd;background:#f7faf8;color:#163329;border-radius:4px;cursor:pointer;font-size:13px;text-decoration:none}
  .btn.active{background:#166049;color:#fff;border-color:#166049;font-weight:600}
  .btn-danger{padding:4px 9px;border:1px solid #c53030;background:#fff5f5;color:#9b2c2c;border-radius:4px;cursor:pointer;font-size:12px;font-weight:600}
  .btn-danger:hover{background:#c53030;color:#fff}
  .btn-danger-solid{padding:5px 11px;border:1px solid #9b2c2c;background:#c53030;color:#fff;border-radius:4px;cursor:pointer;font-size:13px;font-weight:600}
  .btn-warn{padding:5px 11px;border:1px solid #b7791f;background:#fefcbf;color:#744210;border-radius:4px;cursor:pointer;font-size:13px;font-weight:600}
  input[type=text],input[type=number],select{padding:5px 9px;border:1px solid #b9c5bd;border-radius:4px;font-size:13px}
  .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(620px,1fr));gap:14px}
  .card{background:#fff;border:1px solid #d4dcd6;border-radius:6px;overflow:hidden;box-shadow:0 1px 4px rgba(0,0,0,0.04)}
  .card-hd{padding:8px 12px;background:#edf2ee;display:flex;justify-content:space-between;align-items:center;font-size:13px;border-bottom:1px solid #d4dcd6;gap:8px;flex-wrap:wrap}
  .card img{width:100%;height:auto;display:block;cursor:zoom-in}
  .tag{background:#e2e8f0;color:#2d3748;padding:1px 6px;border-radius:4px;font-size:11px;margin-left:4px}
  table{border-collapse:collapse;width:100%;margin-bottom:18px;background:#fff;font-size:13px}
  th,td{border:1px solid #d4dcd6;padding:6px 8px;text-align:left}
  th{background:#edf2ee}
  #lightbox{display:none;position:fixed;inset:0;background:rgba(0,0,0,0.92);z-index:999;justify-content:center;align-items:center;flex-direction:column;padding:16px}
  #lightbox.open{display:flex}
  #lightbox img{max-width:96vw;max-height:85vh;border:2px solid #fff;background:#000}
  #lb-cap{color:#fff;margin-top:10px;font-size:14px;text-align:center}
  #lb-nav{margin-top:8px;display:flex;gap:12px;align-items:center}
  #toast{display:none;position:fixed;bottom:22px;right:22px;background:#182420;color:#fff;padding:10px 16px;border-radius:6px;z-index:1000;box-shadow:0 4px 16px rgba(0,0,0,0.28);font-size:13px}
</style>
<div id="lightbox" onclick="if(event.target===this)closeLB()">
  <img id="lb-img" src="">
  <div id="lb-cap"></div>
  <div id="lb-nav">
    <button class="btn" onclick="stepLB(-1)">&#9664; Prev (Left)</button>
    <button class="btn-danger-solid" id="lb-del-btn" style="display:none" onclick="deleteFromLB()">删除此帧 (D)</button>
    <button class="btn" onclick="closeLB()">Close (Esc)</button>
    <button class="btn" onclick="stepLB(1)">Next (Right) &#9654;</button>
  </div>
</div>
<div id="toast"></div>
<script>
let activeRec='ALL', activeCat='ALL', visibleCards=[], lbIdx=-1;
function setRec(r, el){
  activeRec=r;
  document.querySelectorAll('.rec-btn').forEach(b=>b.classList.remove('active'));
  el.classList.add('active'); applyFilters();
}
function setCat(c, el){
  activeCat=c;
  document.querySelectorAll('.cat-btn').forEach(b=>b.classList.remove('active'));
  el.classList.add('active'); applyFilters();
}
function applyFilters(){
  const box=document.getElementById('searchBox');
  const q=box ? (box.value||'').trim().toLowerCase() : '';
  const cards=document.querySelectorAll('.filter-card');
  visibleCards=[];
  let shown=0;
  cards.forEach(c=>{
    const rec=c.dataset.rec||'', cats=(c.dataset.cats||'').split(','), sid=(c.dataset.sid||'').toLowerCase();
    const ok=(activeRec==='ALL'||rec===activeRec) && (activeCat==='ALL'||cats.indexOf(activeCat)>=0) && (!q||sid.indexOf(q)>=0);
    c.style.display=ok?'':'none';
    if(ok){ shown++; visibleCards.push(c); }
  });
  const cnt=document.getElementById('shownCount');
  if(cnt) cnt.textContent=shown;
}
function openLB(card){
  applyFilters();
  lbIdx=visibleCards.indexOf(card);
  if(lbIdx<0) return;
  showLB(lbIdx);
  const delBtn=document.getElementById('lb-del-btn');
  if(delBtn) delBtn.style.display=(typeof window.deleteSampleIds==='function' && card.dataset.deletable==='1')?'':'none';
  document.getElementById('lightbox').classList.add('open');
}
function showLB(i){
  if(!visibleCards.length){ closeLB(); return; }
  lbIdx=(i+visibleCards.length)%visibleCards.length;
  const c=visibleCards[lbIdx];
  document.getElementById('lb-img').src=c.querySelector('img').src;
  document.getElementById('lb-cap').textContent=c.dataset.caption||c.dataset.sid;
}
function stepLB(d){ showLB(lbIdx+d); }
function closeLB(){ document.getElementById('lightbox').classList.remove('open'); }
document.addEventListener('keydown', e=>{
  if(!document.getElementById('lightbox').classList.contains('open')) return;
  if(e.key==='Escape') closeLB();
  if(e.key==='ArrowLeft') stepLB(-1);
  if(e.key==='ArrowRight') stepLB(1);
  if((e.key==='d'||e.key==='D') && typeof window.deleteFromLB==='function') window.deleteFromLB();
});
window.addEventListener('DOMContentLoaded', applyFilters);
</script>
"""


def _fmt_f(val, fmt_str, fallback='?'):
    try:
        if val is None or val == '' or val == '?':
            return fallback
        return fmt_str.format(float(val))
    except Exception:
        return fallback


def render_v12_card_jpeg(sid, meta_row, npz_path, img_path, calib, quality=86):
    """Render 1480x480 relief-visible 3-panel JPEG: RGB | Relief-Stretched BEV | Full [-20,20]cm BEV."""
    K_cal, D_cal, T_opt_base_cal, _ = calib
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    elif bgr.shape[:2] != (480, 640):
        bgr = cv2.resize(bgr, (640, 480))

    npz = np.load(str(npz_path))
    gt_cm = npz['gt_cm'].astype(np.float32)
    valid_mask = npz['valid_mask'].astype(bool)
    overflow_mask = npz['overflow_mask'].astype(bool)
    overhang_mask = npz['overhang_mask'].astype(bool)
    plane_abc = (
        npz['plane_abc'].astype(np.float64)
        if 'plane_abc' in npz
        else np.array([0.0, 0.0, v12.CHASSIS_C_CENTER_M], dtype=np.float64)
    )
    a, b, c = float(plane_abc[0]), float(plane_abc[1]), float(plane_abc[2])
    nf = float(np.sqrt(a * a + b * b + 1.0))
    T_img_from_anchor = npz['T_img_from_anchor'].astype(np.float64)

    if valid_mask.any():
        vals = gt_cm[valid_mask].astype(np.float64)
        p02, p50, p98 = [float(x) for x in np.percentile(vals, [2.0, 50.0, 98.0])]
    else:
        p02, p50, p98 = -5.0, 0.0, 5.0

    v_neg = max(-20.0, min(-4.0, float(np.floor(p02)) - 1.0))
    v_pos = min(20.0, max(4.0, float(np.ceil(p98)) + 1.0))

    left = bgr.copy()
    poly_uv, poly_ok = v12.roi_corridor_uv_r1_plane_body(
        plane_abc, T_opt_base_cal, T_img_from_anchor, K_cal, D_cal
    )
    if poly_ok.sum() >= 3:
        pts_poly = np.round(poly_uv[poly_ok]).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(left, [pts_poly], isClosed=False, color=(255, 229, 0), thickness=1, lineType=cv2.LINE_AA)
    cv2.line(left, (0, v12.CROP_V_MIN), (639, v12.CROP_V_MIN), (0, 214, 255), 1, cv2.LINE_AA)

    if valid_mask.any():
        yy, xx = np.nonzero(valid_mask)
        gx = v12.ROI_X[0] + (xx.astype(np.float64) + 0.5) * v12.RES
        gz = v12.ROI_Z[1] - (yy.astype(np.float64) + 0.5) * v12.RES
        gh = gt_cm[yy, xx].astype(np.float64)
        gy = a * gx + b * gz + c - (gh / 100.0) * nf
        centers_v = np.column_stack([gx, gy, gz])
        centers_b = v10.to_leveled_base(centers_v)
        centers_c = v10.apply(centers_b, T_opt_base_cal @ T_img_from_anchor)
        uv, vis = v10.project_cam(centers_c, K_cal, D_cal, v_min=0.0, v_max=float(v12.IMG_H))
        if vis.any():
            u_vis = np.round(uv[vis, 0]).astype(np.int32)
            v_vis = np.round(uv[vis, 1]).astype(np.int32)
            cols = _two_slope_bgr(gh[vis], v_neg, 0.0, v_pos)
            ovf_vis = overflow_mask[yy, xx][vis]
            for px, py, col, is_ovf in zip(u_vis, v_vis, cols, ovf_vis):
                c_tup = (int(col[0]), int(col[1]), int(col[2]))
                cv2.circle(left, (int(px), int(py)), 2, c_tup, -1, cv2.LINE_AA)
                if is_ovf:
                    cv2.circle(left, (int(px), int(py)), 4, (255, 0, 255), 1, cv2.LINE_AA)

    rgb_lbl = '{} | V12.2 GT [{:.0f}, 0, {:+.0f}] cm'.format(sid, v_neg, v_pos)
    cv2.putText(left, rgb_lbl, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(left, rgb_lbl, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)

    right = np.full((480, 840, 3), 248, dtype=np.uint8)
    cell_px = 3
    bev_w = v12.W_BEV * cell_px  # 180
    bev_h = v12.H_BEV * cell_px  # 288
    gt_up, valid_up = _smooth_grid_for_contours(gt_cm, valid_mask, bev_w, bev_h)

    span = float(np.clip(max(p98 - p50, p50 - p02, 3.0), 3.0, 20.0))
    lo_a = p50 - span
    hi_a = p50 + span
    step_a = 1.0 if span <= 4.5 else (2.0 if span <= 9.0 else 4.0)
    k0 = int(np.ceil(lo_a / step_a))
    k1 = int(np.floor(hi_a / step_a))
    levels_a = [round(k * step_a, 2) for k in range(k0, k1 + 1)]
    _draw_bev_panel(
        right, x0=48, y0=64, cell_px=cell_px,
        gt_cm=gt_cm, valid_mask=valid_mask, gt_up=gt_up, valid_up=valid_up,
        vmin=lo_a, vcenter=p50, vmax=hi_a, levels=levels_a,
        title1='Relief BEV [{:+.1f},{:+.1f}]cm'.format(lo_a, hi_a),
        title2='ctr={:+.1f}cm | step={:.0f}cm'.format(p50, step_a),
        cb_labels=[('{:+.1f}'.format(hi_a), 0.0), ('{:+.1f}'.format(p50), 0.5), ('{:+.1f}'.format(lo_a), 1.0)],
    )

    levels_b = [-16.0, -12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0, 16.0]
    _draw_bev_panel(
        right, x0=356, y0=64, cell_px=cell_px,
        gt_cm=gt_cm, valid_mask=valid_mask, gt_up=gt_up, valid_up=valid_up,
        vmin=-20.0, vcenter=0.0, vmax=20.0, levels=levels_b,
        title1='Full BEV [-20, +20] cm',
        title2='80-bin ref | step=4cm',
        cb_labels=[('+20', 0.0), ('+10', 0.25), ('0', 0.5), ('-10', 0.75), ('-20', 1.0)],
        overhang_mask=overhang_mask, overflow_mask=overflow_mask,
    )

    roll_d = np.degrees(np.arctan(a))
    pitch_d = np.degrees(np.arctan(b))
    tilt_d = np.degrees(np.arctan(np.hypot(a, b)))

    tx = 612
    cv2.putText(right, 'V12.2 Level+Guard Stats', (tx, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (18, 52, 40), 1, cv2.LINE_AA)
    info_lines = [
        'Sample: {}'.format(sid),
        'Rec: {}'.format(meta_row.get('rec_short', '')),
        'c={:.3f}m | tilt={:.2f}deg'.format(c, tilt_d),
        'p={:+.2f} r={:+.2f} inl={}%'.format(pitch_d, roll_d, _fmt_f(meta_row.get('inlier_pct'), '{:.0f}')),
        'Scans: {} -> {}'.format(meta_row.get('active_scans_v8', '?'), meta_row.get('active_scans_v10', '?')),
        'Span: {}m | Fit: {}'.format(meta_row.get('span_m', '?'), meta_row.get('icp_fit', '?')),
        'Vis cov: {}%'.format(meta_row.get('vis_cov_pct', '?')),
        'R1 cov: {}%'.format(meta_row.get('r1_cov_pct', '?')),
        'p05 / p50: {} / {}'.format(meta_row.get('p05_cm', '?'), meta_row.get('p50_cm', '?')),
        'p95 / span: {} / {}'.format(meta_row.get('p95_cm', '?'), meta_row.get('relief_span_cm', '?')),
        'min / max: {} / {}'.format(meta_row.get('min_cm', '?'), meta_row.get('max_cm', '?')),
        'Spread p50: {} cm'.format(meta_row.get('spread_p50_cm', '?')),
        'Overflow: {} cells'.format(meta_row.get('overflow_cells', 0)),
        'Overhang: {} cells'.format(meta_row.get('overhang_cells', 0)),
        'Obstacles: {} | Pk: {}'.format(
            meta_row.get('obstacle_cells', 0), 'YES' if int(meta_row.get('is_parked', 0) or 0) else 'NO'
        ),
    ]
    for k_i, txt in enumerate(info_lines):
        cv2.putText(right, txt, (tx, 64 + k_i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 34, 32), 1, cv2.LINE_AA)

    cv2.putText(
        right,
        'Legend: Contours = iso-elevation | Magenta = |h|>=19.75cm overflow | Black dot = overhang trimmed',
        (24, 442),
        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (70, 78, 74), 1, cv2.LINE_AA,
    )

    canvas = np.hstack([left, right])
    ok, enc = cv2.imencode('.jpg', canvas, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError('Failed to encode V12.1 card for {}'.format(sid))
    return enc.tobytes()


def _plot_qc_distributions(rows_ok, out_png):
    recs = ('r01', 'r03', 'r04')
    colors = {'r01': '#1f77b4', 'r03': '#2ca02c', 'r04': '#d95f02'}

    fig, ax = plt.subplots(2, 3, figsize=(15.6, 8.8), constrained_layout=True)

    for r in recs:
        vals = [float(x['vis_cov_pct']) for x in rows_ok if x['rec_short'] == r and int(x['is_parked']) == 0]
        if vals:
            ax[0, 0].hist(vals, bins=25, range=(0, 100), alpha=0.45, density=True, label='{} (n={})'.format(r, len(vals)), color=colors[r])
    ax[0, 0].axvline(45.0, color='r', linestyle='--', linewidth=1.0, label='45% / 60%')
    ax[0, 0].axvline(60.0, color='k', linestyle=':', linewidth=1.0)
    ax[0, 0].set(xlabel='256x640 Visible Coverage (%)', ylabel='Density', title='Moving-Frame Visible Coverage')
    ax[0, 0].legend(fontsize=8)

    for r in recs:
        vals = [float(x['p50_cm']) for x in rows_ok if x['rec_short'] == r]
        if vals:
            ax[0, 1].hist(np.clip(vals, -10.0, 10.0), bins=32, range=(-10.0, 10.0), alpha=0.45, density=True, label=r, color=colors[r])
    ax[0, 1].axvline(0.0, color='k', linestyle=':', linewidth=1.0, label='0 cm (leveled road)')
    ax[0, 1].set(xlabel='Leveled Frame Elevation p50 (cm)', ylabel='Density', title='Chassis-Anchored Leveled Road p50')
    ax[0, 1].legend(fontsize=8)

    for r in recs:
        vals = [float(x['relief_span_cm']) for x in rows_ok if x['rec_short'] == r]
        if vals:
            ax[0, 2].hist(np.clip(vals, 0.0, 25.0), bins=25, range=(0.0, 25.0), alpha=0.45, density=True, label=r, color=colors[r])
    ax[0, 2].axvline(8.0, color='r', linestyle='--', linewidth=1.0, label='8 cm high-relief')
    ax[0, 2].set(xlabel='Within-Frame Relief Span p95-p05 (cm)', ylabel='Density', title='Terrain Relief Span per Frame')
    ax[0, 2].legend(fontsize=8)

    for r in recs:
        vals = [float(x['spread_p50_cm']) for x in rows_ok if x['rec_short'] == r]
        if vals:
            ax[1, 0].hist(np.clip(vals, 0.0, 1.8), bins=30, range=(0.0, 1.8), alpha=0.45, density=True, label=r, color=colors[r])
    ax[1, 0].axvline(0.8, color='k', linestyle=':', linewidth=1.0, label='0.8 / 1.2 cm')
    ax[1, 0].axvline(1.2, color='r', linestyle='--', linewidth=1.0)
    ax[1, 0].set(xlabel='Within-Cell Spread p50 (cm)', ylabel='Density', title='CT-6DoF Alignment Spread')
    ax[1, 0].legend(fontsize=8)

    for r in recs:
        vals = [float(x['tilt_deg']) for x in rows_ok if x['rec_short'] == r]
        if vals:
            ax[1, 1].hist(np.clip(vals, 0.0, 4.6), bins=23, range=(0.0, 4.6), alpha=0.45, density=True, label=r, color=colors[r])
    ax[1, 1].axvline(4.5, color='r', linestyle='--', linewidth=1.0, label='4.5 deg bound')
    ax[1, 1].set(xlabel='Estimated Chassis-Road Tilt (deg)', ylabel='Density', title='Anchored Plane Tilt (c in [0.155, 0.205] m)')
    ax[1, 1].legend(fontsize=8)

    ovf_vals = [int(x['overflow_cells']) for x in rows_ok if int(x['overflow_cells']) > 0]
    if ovf_vals:
        ax[1, 2].hist(np.clip(ovf_vals, 0, 200), bins=25, range=(0, 200), color='#9b59b6', alpha=0.75)
    ax[1, 2].set(
        xlabel='Overflow Cells per Frame (clipped 200)', ylabel='Frame Count',
        title='Overflow |h|>=19.75cm Clamping ({} frames > 0)'.format(len(ovf_vals)),
    )

    fig.suptitle(
        'V12.2 GT Quality Distributions ({} frames, 96x60 @ 3cm, MotionUnpack + GndConsist + Fixed-c Level)'.format(len(rows_ok)),
        fontsize=13,
    )
    fig.savefig(str(out_png), dpi=135)
    plt.close(fig)


def _select_qc_samples(rows):
    picked = {}

    def add(row, cat):
        sid = row['sample_id']
        if sid not in picked:
            picked[sid] = dict(row=row, cats=set())
        picked[sid]['cats'].add(cat)

    by_sid = {r['sample_id']: r for r in rows}
    key_sids = [
        'r04_000014', 'r04_000025', 'r04_001882', 'r04_001886', 'r04_001502',
        'r04_000544', 'r04_000545', 'r04_000546', 'r04_000547',
        'r04_000452', 'r04_000453', 'r04_000454', 'r04_000455',
        'r03_000363', 'r03_000364', 'r03_000365', 'r03_000366',
        'r01_000014', 'r01_000633', 'r03_000128', 'r03_000141',
        'r01_000561', 'r01_000562', 'r01_000563', 'r04_000486', 'r04_000541',
    ]
    for ks in key_sids:
        if ks in by_sid:
            add(by_sid[ks], 'Key-Check')

    quotas = {'r01': 33, 'r03': 9, 'r04': 33}
    for rec_s, q in quotas.items():
        sub = [r for r in rows if r['rec_short'] == rec_s]
        if not sub:
            continue
        idxs = np.unique(np.linspace(0, len(sub) - 1, min(q, len(sub)), dtype=int))
        for i in idxs:
            add(sub[int(i)], 'Timeline')

    ok_rows = [r for r in rows if r['status'] == 'ok']
    for r in sorted([x for x in ok_rows if int(x['overflow_cells']) > 0], key=lambda x: int(x['overflow_cells']), reverse=True)[:15]:
        add(r, 'Overflow')
    for r in sorted(ok_rows, key=lambda x: float(x['relief_span_cm']), reverse=True)[:15]:
        add(r, 'High-Relief')

    for r in [x for x in rows if x['status'] != 'ok']:
        add(r, 'Tail-Check')
    moving = [r for r in ok_rows if int(r['is_parked']) == 0]
    for r in sorted(moving, key=lambda x: float(x['vis_cov_pct']))[:6]:
        add(r, 'Tail-Check')
    for r in sorted(ok_rows, key=lambda x: float(x['spread_p50_cm']), reverse=True)[:5]:
        add(r, 'Tail-Check')
    for r in sorted(ok_rows, key=lambda x: float(x['icp_fit']))[:5]:
        add(r, 'Tail-Check')

    return sorted(picked.values(), key=lambda x: (x['row']['rec_short'], int(x['row']['rec_idx'])))


def build_full_qc_report(full_dir=FULL_DIR):
    t0 = time.time()
    manifest_csv = full_dir / 'gt_v12_manifest.csv'
    summary_json = full_dir / 'gt_v12_summary.json'
    with manifest_csv.open() as f:
        rows = list(csv.DictReader(f))
    summary = json.loads(summary_json.read_text())

    qc_dir = full_dir / 'qc_report'
    samples_dir = qc_dir / 'samples'
    samples_dir.mkdir(parents=True, exist_ok=True)

    ok_rows = [r for r in rows if r['status'] == 'ok']
    dist_png = qc_dir / 'qc_distributions.png'
    _plot_qc_distributions(ok_rows, dist_png)

    calib = v10.load_calibration()
    qc_items = _select_qc_samples(rows)

    cards_http = []
    cards_offline = []
    for item in qc_items:
        r = item['row']
        sid = r['sample_id']
        cats = sorted(item['cats'])
        cat_str = ','.join(cats)
        jpg_path = samples_dir / '{}.jpg'.format(sid)
        if r['status'] == 'ok':
            jpg_bytes = render_v12_card_jpeg(
                sid, r, full_dir / r['gt_npz'], v10.ROOT / r['image'], calib, quality=86
            )
            jpg_path.write_bytes(jpg_bytes)
            b64 = _bytes_to_b64_jpeg(jpg_bytes)
            img_tag_http = '<img src="samples/{}.jpg" loading="lazy">'.format(sid)
            img_tag_off = '<img src="data:image/jpeg;base64,{}" loading="lazy">'.format(b64)
        else:
            img_tag_http = '<div style="padding:20px;color:#b00">ERROR FRAME</div>'
            img_tag_off = img_tag_http

        tags_html = ''.join('<span class="tag">{}</span>'.format(c) for c in cats)
        cap = '{} ({}) | p50={}cm | span={}cm | vis={}% | sp={}cm | tilt={}deg | ovf={}'.format(
            sid, cat_str, r['p50_cm'], r['relief_span_cm'], r['vis_cov_pct'],
            r['spread_p50_cm'], r['tilt_deg'], r['overflow_cells'],
        )
        card_tpl = (
            '<div class="card filter-card" data-rec="{rec}" data-cats="{cat_str}" data-sid="{sid}" data-caption="{cap}" onclick="openLB(this)">'
            '<div class="card-hd"><span><b>{sid}</b> <span class="tag">{rec}</span>{tags}</span>'
            '<span>p50={p50}cm | span={span}cm | vis={vis}% | tilt={tilt}&deg; | ovf={ovf}</span></div>'
            '{img_tag}'
            '</div>'
        )
        cards_http.append(card_tpl.format(
            rec=r['rec_short'], cat_str=cat_str, sid=sid, cap=cap, tags=tags_html,
            p50=r['p50_cm'], span=r['relief_span_cm'], vis=r['vis_cov_pct'],
            tilt=r['tilt_deg'], ovf=r['overflow_cells'], img_tag=img_tag_http,
        ))
        cards_offline.append(card_tpl.format(
            rec=r['rec_short'], cat_str=cat_str, sid=sid, cap=cap, tags=tags_html,
            p50=r['p50_cm'], span=r['relief_span_cm'], vis=r['vis_cov_pct'],
            tilt=r['tilt_deg'], ovf=r['overflow_cells'], img_tag=img_tag_off,
        ))

    tbl_rows = []
    for key, label in [('overall', 'All'), ('r01', 'r01 (08_37_42)'), ('r03', 'r03 (08_53_57)'), ('r04', 'r04 (10_57_42)')]:
        st = summary['overall'] if key == 'overall' else summary['by_recording'].get(key, {})
        if not st or st.get('count', 0) == 0:
            continue
        tbl_rows.append(
            '<tr><td><b>{lbl}</b></td><td>{cnt} (parked={pk})</td><td>{g0}/{cnt}</td>'
            '<td>{g4}/{cnt} ({ovf_f} ovf)</td>'
            '<td>p50={vm50}% (p05={vm05}%)</td><td>p50={p50:+.2f}cm [{p05:+.2f}, {p95:+.2f}]</td>'
            '<td>p50={rs50:.2f}cm (p95={rs95:.2f}cm)</td>'
            '<td>c={cm50:.3f}m | tilt={t50:.2f}&deg; | sp={sp50:.2f}cm | fit={fit50:.3f}</td></tr>'.format(
                lbl=label, cnt=st['count'], pk=st['parked_count'],
                g0=st['g0_pass'], g4=st['g4_pass'], ovf_f=st['overflow_frames'],
                vm50=st['vis_cov_moving_pct'].get('p50', 0), vm05=st['vis_cov_moving_pct'].get('p05', 0),
                p50=st['p50_cm'].get('p50', 0), p05=st['p50_cm'].get('p05', 0), p95=st['p50_cm'].get('p95', 0),
                rs50=st['relief_span_cm'].get('p50', 0), rs95=st['relief_span_cm'].get('p95', 0),
                cm50=st['c_m'].get('p50', 0), t50=st['tilt_deg'].get('p50', 0),
                sp50=st['spread_p50_cm'].get('p50', 0), fit50=st['icp_fit'].get('p50', 0),
            )
        )

    dist_b64 = _file_to_b64_jpeg(dist_png, max_width=1560, quality=86)
    body_tpl = (
        '<h1>V12.2 全量 {ok}/{tot} 帧高程 GT 质检报告（{mode_title}）</h1>'
        '<div class="banner"><b>核心改进（V12.2）：</b>运动感知解包（跳过停泊空区补全起步扫掠）+ 物理速度跳变过滤 &amp; 安全纵向守护 + 地面 10cm 垂直一致性门槛 + 固定 <code>c</code> 重解坡度 <code>(a,b)</code> + 高速开阔广场低 fitness 豁免。<br>'
        '全量成功 <b>{ok}/{tot}</b> 帧（错误 <b>{err}</b>），耗时 <b>{el}s</b>。左图：自适应 0cm 锚定投影；中图：Relief BEV 居中拉伸 + 加密等高线；右图：Full BEV <code>[-20, +20] cm</code> + 4cm 等高线。</div>'
        '<table><tr><th>子集</th><th>样本数</th><th>G0 (scans&ge;8)</th><th>G4 (80-bin钳位)</th>'
        '<th>运动帧可见覆盖</th><th>调平后 p50 分位</th><th>帧内起伏 (p95-p05)</th><th>平面锚定 &amp; ICP 质量</th></tr>'
        '{tbl}</table>'
        '<div class="card" style="margin-bottom:16px" onclick="openLB(this)" data-caption="V12.2 GT Quality Distributions">'
        '<div class="card-hd"><b>V12.2 质量指标分布图（点击放大）</b></div>'
        '{dist_tag}</div>'
        '<div class="toolbar">'
        '<b>录制：</b>'
        '<button class="btn rec-btn active" onclick="setRec(\'ALL\',this)">All</button>'
        '<button class="btn rec-btn" onclick="setRec(\'r01\',this)">r01</button>'
        '<button class="btn rec-btn" onclick="setRec(\'r03\',this)">r03</button>'
        '<button class="btn rec-btn" onclick="setRec(\'r04\',this)">r04</button>'
        '<b style="margin-left:8px">抽检类别：</b>'
        '<button class="btn cat-btn active" onclick="setCat(\'ALL\',this)">All</button>'
        '<button class="btn cat-btn" onclick="setCat(\'Key-Check\',this)">Key-Check</button>'
        '<button class="btn cat-btn" onclick="setCat(\'Timeline\',this)">Timeline</button>'
        '<button class="btn cat-btn" onclick="setCat(\'High-Relief\',this)">High-Relief</button>'
        '<button class="btn cat-btn" onclick="setCat(\'Overflow\',this)">Overflow</button>'
        '<button class="btn cat-btn" onclick="setCat(\'Tail-Check\',this)">Tail-Check</button>'
        '<input id="searchBox" type="text" placeholder="搜索 sample_id..." oninput="applyFilters()">'
        '<span style="margin-left:auto">当前显示 <b id="shownCount">{nq}</b> / {nq} 帧（点击放大，左右键切换）</span>'
        '</div>'
        '<div class="grid">{cards}</div></html>'
    )

    http_head = (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>V12.2 全量 GT 质检报告</title>' + _LIGHTBOX_CSS_JS
    )
    http_html = http_head + body_tpl.format(
        ok=summary['ok_count'], tot=summary['total_targeted'], err=summary['error_count'],
        el=summary['elapsed_s'], mode_title='HTTP 实时版', nq=len(qc_items), tbl=''.join(tbl_rows),
        dist_tag='<img src="qc_distributions.png" style="width:100%;height:auto;cursor:zoom-in">',
        cards=''.join(cards_http),
    )

    offline_head = (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>V12.2 全量 GT 离线本地验收包</title>' + _LIGHTBOX_CSS_JS
    )
    offline_html = offline_head + body_tpl.format(
        ok=summary['ok_count'], tot=summary['total_targeted'], err=summary['error_count'],
        el=summary['elapsed_s'], mode_title='单文件离线本地浏览版', nq=len(qc_items), tbl=''.join(tbl_rows),
        dist_tag='<img src="data:image/jpeg;base64,{}" style="width:100%;height:auto;cursor:zoom-in">'.format(dist_b64),
        cards=''.join(cards_offline),
    )

    (qc_dir / 'index.html').write_text(http_html)
    off_path = qc_dir / 'v12_full_qc_local.html'
    off_path.write_text(offline_html)
    print(
        'Saved V12.2 full QC report ({} cards, offline {:.2f} MB) in {:.1f}s -> {}'.format(
            len(qc_items), off_path.stat().st_size / 1e6, time.time() - t0, off_path
        ),
        flush=True,
    )
    return off_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--full-dir', default=str(FULL_DIR))
    args = parser.parse_args()
    build_full_qc_report(Path(args.full_dir))


if __name__ == '__main__':
    main()
