"""Interactive HTTP viewer & GT curation server on 127.0.0.1:18879 for V12.2 GT.

Supports browsing, filtering/sorting low-quality frames, single/batch/lightbox deletion
synced directly to /data/lixl/protrav_project/gt/roscar_v12/ (moves files to _deleted/
and rewrites gt_v12_manifest.csv & gt_v12_summary.json), restore from /trash, and
permanent purge to reclaim disk space.

Python 3.7 compatible; strictly uses /data/lixl/envs/isfusion/bin/python.
Read-only on /data/lixl/roscar_dataset_20261207 and /data/lixl/bags_extracted_20261206.
Does NOT touch gallery.py (18876).
"""
import argparse
from collections import OrderedDict
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
import urllib.parse

GT_V12_DIR = Path('/data/lixl/protrav_project/code/gt_v12')
if str(GT_V12_DIR) not in sys.path:
    sys.path.insert(0, str(GT_V12_DIR))

import gt_base_ops as v10  # noqa: E402
from build_v12_viewer import _LIGHTBOX_CSS_JS, render_v12_card_jpeg  # noqa: E402

GT_ROOT = Path('/data/lixl/protrav_project/gt').resolve()
FULL_DIR = GT_ROOT / 'roscar_v12'
_VALID_SID_RE = re.compile(r'^[A-Za-z0-9_]+$')


def _atomic_write_json(path, obj):
    tmp = path.parent / (path.stem + '.tmp.{}.json'.format(os.getpid()))
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    os.replace(str(tmp), str(path))


def _atomic_write_csv(path, fieldnames, rows):
    tmp = path.parent / (path.stem + '.tmp.{}.csv'.format(os.getpid()))
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    os.replace(str(tmp), str(path))


def _safe_move(src, dst):
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.replace(str(src), str(dst))
        return True
    return False


class ViewerState:
    MANIFEST_FIELDS = [
        'sample_id', 'recording', 'rec_short', 'rec_idx', 'image', 'gt_npz', 'aligned_pts', 'status',
        'active_scans_v8', 'active_scans_v10', 'span_m', 'icp_fit', 'icp_acc',
        'vis_cov_pct', 'r1_cov_pct', 'p05_cm', 'p50_cm', 'p95_cm', 'relief_span_cm',
        'min_cm', 'max_cm', 'spread_p50_cm', 'overflow_cells', 'overhang_cells', 'obstacle_cells',
        'c_m', 'pitch_deg', 'roll_deg', 'tilt_deg', 'inlier_pct', 'is_parked', 'g4_ok', 'elapsed_s',
    ]

    def __init__(self, full_dir=FULL_DIR):
        self.full_dir = Path(full_dir)
        self.deleted_dir = self.full_dir / '_deleted'
        self.deleted_json = self.full_dir / 'gt_v12_deleted.json'
        self.calib = v10.load_calibration()
        self._lock = threading.Lock()
        self._jpeg_cache = OrderedDict()
        self._trash_jpeg_cache = OrderedDict()
        self._max_cache = 256
        self._manifest_mtime = None
        self._fieldnames = list(self.MANIFEST_FIELDS)
        self._rows = []
        self._by_sid = {}
        self._bag_rows_cache = None

    def _load_deleted_unlocked(self):
        if not self.deleted_json.exists():
            return {}
        try:
            data = json.loads(self.deleted_json.read_text())
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_deleted_unlocked(self, deleted_map):
        _atomic_write_json(self.deleted_json, deleted_map)

    def _update_summary_counts_unlocked(self, retained_cnt, deleted_cnt, purged_delta=0):
        spath = self.full_dir / 'gt_v12_summary.json'
        if not spath.exists():
            return
        try:
            summary = json.loads(spath.read_text())
            summary['retained_count'] = int(retained_cnt)
            summary['deleted_count'] = int(deleted_cnt)
            summary['ok_count'] = int(sum(1 for r in self._rows if r.get('status') == 'ok'))
            if purged_delta:
                summary['permanently_purged_count'] = int(summary.get('permanently_purged_count', 0)) + int(purged_delta)
            _atomic_write_json(spath, summary)
        except Exception:
            pass

    def _load_manifest_unlocked(self):
        mpath = self.full_dir / 'gt_v12_manifest.csv'
        if not mpath.exists():
            return False
        mt = mpath.stat().st_mtime
        if mt != self._manifest_mtime:
            with mpath.open() as f:
                reader = csv.DictReader(f)
                if reader.fieldnames:
                    self._fieldnames = list(reader.fieldnames)
                self._rows = list(reader)
            self._by_sid = {r['sample_id']: r for r in self._rows}
            self._manifest_mtime = mt
            self._jpeg_cache.clear()
        return True

    def _load_bag_rows_fallback(self):
        if self._bag_rows_cache is not None:
            return self._bag_rows_cache
        out = []
        for bdir in sorted(v10.ROOT.glob('rosbag2_*')):
            if not bdir.is_dir():
                continue
            bname = bdir.name
            rec_s = 'r01' if '08_37_42' in bname else ('r03' if '08_53_57' in bname else 'r04')
            rows = [json.loads(line) for line in (bdir / 'samples.jsonl').open()]
            for idx, r in enumerate(rows):
                sid = r['sample_id']
                out.append(dict(
                    sample_id=sid, recording=bname, rec_short=rec_s, rec_idx=str(idx),
                    image=bname + '/' + r['image'],
                    gt_npz='gt_npz/{}/{}_gt_v12.npz'.format(bname, sid),
                    aligned_pts='aligned_pts/{}/{}_aligned_body_pts_v.npz'.format(bname, sid),
                    status='pending',
                    active_scans_v8='?', active_scans_v10='?', span_m='?', icp_fit='?', icp_acc='?',
                    vis_cov_pct='?', r1_cov_pct='?',
                    p05_cm='?', p50_cm='?', p95_cm='?', relief_span_cm='?',
                    min_cm='?', max_cm='?', spread_p50_cm='?',
                    overflow_cells='0', overhang_cells='0', obstacle_cells='0',
                    c_m='0.178', pitch_deg='0', roll_deg='0', tilt_deg='0', inlier_pct='?',
                    is_parked='0', g4_ok='1', elapsed_s='0',
                ))
        self._bag_rows_cache = out
        return out

    def get_rows(self):
        with self._lock:
            if self._load_manifest_unlocked():
                return list(self._rows), dict(self._by_sid)
            deleted_map = self._load_deleted_unlocked()
            rows = [r for r in self._load_bag_rows_fallback() if r['sample_id'] not in deleted_map]
            by_sid = {r['sample_id']: r for r in rows}
            return rows, by_sid

    def get_deleted_map(self):
        with self._lock:
            return dict(self._load_deleted_unlocked())

    def _validate_sid(self, sid):
        return bool(isinstance(sid, str) and _VALID_SID_RE.match(sid) and '..' not in sid)

    def delete_samples(self, sample_ids, reason=''):
        clean_ids = [s for s in sample_ids if self._validate_sid(s)]
        if not clean_ids:
            return dict(deleted=[], skipped=[], retained_count=len(self._rows), deleted_count=0)

        with self._lock:
            if not self._load_manifest_unlocked():
                return dict(error='manifest_not_ready', deleted=[], skipped=clean_ids)
            deleted_map = self._load_deleted_unlocked()
            actually_deleted = []
            skipped = []
            now_str = time.strftime('%Y-%m-%d %H:%M:%S')

            for sid in clean_ids:
                row = self._by_sid.get(sid)
                if row is None:
                    skipped.append(sid)
                    continue
                bname = row['recording']
                _safe_move(
                    self.full_dir / 'gt_npz' / bname / '{}_gt_v12.npz'.format(sid),
                    self.deleted_dir / 'gt_npz' / bname / '{}_gt_v12.npz'.format(sid),
                )
                _safe_move(
                    self.full_dir / 'aligned_pts' / bname / '{}_aligned_body_pts_v.npz'.format(sid),
                    self.deleted_dir / 'aligned_pts' / bname / '{}_aligned_body_pts_v.npz'.format(sid),
                )
                _safe_move(
                    self.full_dir / 'meta' / bname / '{}.json'.format(sid),
                    self.deleted_dir / 'meta' / bname / '{}.json'.format(sid),
                )
                _safe_move(
                    self.full_dir / 'qc_report' / 'samples' / '{}.jpg'.format(sid),
                    self.deleted_dir / 'qc_samples' / '{}.jpg'.format(sid),
                )
                deleted_map[sid] = dict(deleted_at=now_str, reason=str(reason or ''), row=dict(row))
                del self._by_sid[sid]
                self._jpeg_cache.pop(sid, None)
                actually_deleted.append(sid)

            if actually_deleted:
                del_set = set(actually_deleted)
                self._rows = [r for r in self._rows if r['sample_id'] not in del_set]
                mpath = self.full_dir / 'gt_v12_manifest.csv'
                _atomic_write_csv(mpath, self._fieldnames, self._rows)
                self._manifest_mtime = mpath.stat().st_mtime
                self._save_deleted_unlocked(deleted_map)
                self._update_summary_counts_unlocked(len(self._rows), len(deleted_map))

            return dict(
                deleted=actually_deleted,
                skipped=skipped,
                retained_count=len(self._rows),
                deleted_count=len(deleted_map),
            )

    def restore_samples(self, sample_ids):
        clean_ids = [s for s in sample_ids if self._validate_sid(s)]
        if not clean_ids:
            return dict(restored=[], skipped=[], retained_count=len(self._rows), deleted_count=0)

        with self._lock:
            if not self._load_manifest_unlocked():
                return dict(error='manifest_not_ready', restored=[], skipped=clean_ids)
            deleted_map = self._load_deleted_unlocked()
            restored = []
            skipped = []

            for sid in clean_ids:
                entry = deleted_map.get(sid)
                if not entry or 'row' not in entry:
                    skipped.append(sid)
                    continue
                row = dict(entry['row'])
                bname = row['recording']
                _safe_move(
                    self.deleted_dir / 'gt_npz' / bname / '{}_gt_v12.npz'.format(sid),
                    self.full_dir / 'gt_npz' / bname / '{}_gt_v12.npz'.format(sid),
                )
                _safe_move(
                    self.deleted_dir / 'aligned_pts' / bname / '{}_aligned_body_pts_v.npz'.format(sid),
                    self.full_dir / 'aligned_pts' / bname / '{}_aligned_body_pts_v.npz'.format(sid),
                )
                _safe_move(
                    self.deleted_dir / 'meta' / bname / '{}.json'.format(sid),
                    self.full_dir / 'meta' / bname / '{}.json'.format(sid),
                )
                _safe_move(
                    self.deleted_dir / 'qc_samples' / '{}.jpg'.format(sid),
                    self.full_dir / 'qc_report' / 'samples' / '{}.jpg'.format(sid),
                )
                if sid not in self._by_sid:
                    self._rows.append(row)
                    self._by_sid[sid] = row
                del deleted_map[sid]
                self._trash_jpeg_cache.pop(sid, None)
                restored.append(sid)

            if restored:
                self._rows.sort(key=lambda r: (r.get('recording', ''), int(r.get('rec_idx', 0) or 0)))
                self._by_sid = {r['sample_id']: r for r in self._rows}
                mpath = self.full_dir / 'gt_v12_manifest.csv'
                _atomic_write_csv(mpath, self._fieldnames, self._rows)
                self._manifest_mtime = mpath.stat().st_mtime
                self._save_deleted_unlocked(deleted_map)
                self._update_summary_counts_unlocked(len(self._rows), len(deleted_map))

            return dict(
                restored=restored,
                skipped=skipped,
                retained_count=len(self._rows),
                deleted_count=len(deleted_map),
            )

    def empty_trash(self):
        with self._lock:
            self._load_manifest_unlocked()
            deleted_map = self._load_deleted_unlocked()
            purged = len(deleted_map)
            if self.deleted_dir.exists():
                shutil.rmtree(str(self.deleted_dir), ignore_errors=True)
            self._save_deleted_unlocked({})
            self._trash_jpeg_cache.clear()
            self._update_summary_counts_unlocked(len(self._rows), 0, purged_delta=purged)
            return dict(purged=purged, retained_count=len(self._rows), deleted_count=0)

    def render_sid_jpeg(self, sid, from_trash=False):
        if not self._validate_sid(sid):
            return None, 'invalid_sid'
        cache = self._trash_jpeg_cache if from_trash else self._jpeg_cache

        if from_trash:
            deleted_map = self.get_deleted_map()
            entry = deleted_map.get(sid)
            if not entry:
                return None, 'not_found'
            row = entry['row']
            base_dir = self.deleted_dir
        else:
            _, by_sid = self.get_rows()
            row = by_sid.get(sid)
            if row is None:
                return None, 'not_found'
            base_dir = self.full_dir

        with self._lock:
            if sid in cache:
                cache.move_to_end(sid)
                return cache[sid], 'ok'

        npz_path = base_dir / row['gt_npz']
        if not npz_path.exists():
            return None, 'not_ready'
        img_path = v10.ROOT / row['image']

        meta_path = base_dir / 'meta' / row['recording'] / '{}.json'.format(sid)
        meta_row = dict(row)
        if meta_row.get('status') == 'pending' and meta_path.exists():
            try:
                m = json.loads(meta_path.read_text())
                if m.get('status') == 'ok':
                    ct = m['ct_diag']
                    vm = m['v12_metrics']
                    pd = m['plane_diag']
                    meta_row.update(
                        status='ok',
                        active_scans_v8=ct['active_scans_v8'],
                        active_scans_v10=ct['active_scans_v10'],
                        span_m=ct['span_m'],
                        icp_fit=ct['icp_mean_fitness_15cm'],
                        vis_cov_pct=vm['vis_cov_pct'],
                        r1_cov_pct=vm['r1_cov_pct'],
                        p05_cm=vm['p05_cm'],
                        p50_cm=vm['p50_cm'],
                        p95_cm=vm['p95_cm'],
                        relief_span_cm=vm['relief_span_cm'],
                        min_cm=vm['min_cm'],
                        max_cm=vm['max_cm'],
                        spread_p50_cm=vm['spread_p50_cm'],
                        overflow_cells=vm['overflow_cells'],
                        overhang_cells=vm['overhang_cells'],
                        obstacle_cells=vm['obstacle_cells'],
                        c_m=round(float(m['plane_abc'][2]), 4),
                        pitch_deg=pd['pitch_deg'],
                        roll_deg=pd['roll_deg'],
                        tilt_deg=pd['tilt_deg'],
                        inlier_pct=pd['inlier_cell_pct'],
                        is_parked=int(m['is_parked']),
                    )
            except Exception:
                pass

        jpg_bytes = render_v12_card_jpeg(sid, meta_row, npz_path, img_path, self.calib, quality=86)
        with self._lock:
            cache[sid] = jpg_bytes
            cache.move_to_end(sid)
            while len(cache) > self._max_cache:
                cache.popitem(last=False)
        return jpg_bytes, 'ok'


def _fval(row, key, default=0.0):
    try:
        v = row.get(key, '')
        return default if v in ('', '?', None) else float(v)
    except Exception:
        return default


def _ival(row, key, default=0):
    try:
        v = row.get(key, '')
        return default if v in ('', '?', None) else int(float(v))
    except Exception:
        return default


def make_handler(state):
    gt_root_real = os.path.realpath(str(GT_ROOT))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_bytes(self, code, ctype, data):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, code, obj):
            self._send_bytes(code, 'application/json; charset=utf-8', json.dumps(obj, indent=2, ensure_ascii=False).encode('utf-8'))

        def _send_html(self, code, html_str):
            self._send_bytes(code, 'text/html; charset=utf-8', html_str.encode('utf-8'))

        def _read_json_body(self):
            try:
                clen = int(self.headers.get('Content-Length', '0') or '0')
            except ValueError:
                return None
            if clen <= 0 or clen > 2_000_000:
                return {}
            raw = self.rfile.read(clen)
            try:
                return json.loads(raw.decode('utf-8'))
            except Exception:
                return None

        def do_POST(self):
            path = urllib.parse.urlparse(self.path).path
            body = self._read_json_body()
            if body is None:
                self._send_json(400, dict(error='invalid_json'))
                return

            if path == '/api/delete':
                sids = body.get('sample_ids', [])
                if not isinstance(sids, list):
                    self._send_json(400, dict(error='sample_ids_must_be_list'))
                    return
                res = state.delete_samples(sids, reason=body.get('reason', 'manual_curation'))
                self._send_json(200 if 'error' not in res else 409, res)
                return

            if path == '/api/restore':
                sids = body.get('sample_ids', [])
                if not isinstance(sids, list):
                    self._send_json(400, dict(error='sample_ids_must_be_list'))
                    return
                res = state.restore_samples(sids)
                self._send_json(200 if 'error' not in res else 409, res)
                return

            if path == '/api/empty_trash':
                res = state.empty_trash()
                self._send_json(200, res)
                return

            self._send_json(404, dict(error='not_found'))

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path == '/health':
                rows, _ = state.get_rows()
                del_map = state.get_deleted_map()
                ok_cnt = sum(1 for r in rows if r.get('status') == 'ok')
                self._send_json(200, dict(
                    status='ok',
                    version='V12.2_LevelGuardClean',
                    total_frames=len(rows),
                    ok_frames=ok_cnt,
                    deleted_frames=len(del_map),
                    full_qc_ready=(state.full_dir / 'qc_report/index.html').exists(),
                    cache_size=len(state._jpeg_cache),
                ))
                return

            if path == '/':
                rows, _ = state.get_rows()
                del_map = state.get_deleted_map()
                ok_cnt = sum(1 for r in rows if r.get('status') == 'ok')
                html_head = (
                    '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
                    '<title>V12.2 高程 GT 清洗与验收中心</title>' + _LIGHTBOX_CSS_JS
                )
                html_body = (
                    '<h1>V12.2 高程 GT 清洗与验收中心（端口 18879）</h1>'
                    '<div class="banner"><b>数据同步状态：</b>当前保留有效 GT <b>{ok}</b> / {tot} 帧，回收站已删 <b>{del_cnt}</b> 帧（网页删除实时移动 <code>gt_npz / aligned_pts / meta</code> 至 <code>_deleted/</code> 并更新 <code>gt_v12_manifest.csv</code>，与 <code>gallery.py (18876)</code> 及原始数据集完全隔离）。<br>'
                    '采用<b>运动感知解包 + 地面 10cm 一致性校验 + 安全纵向守护 + 固定 <code>c</code> 重解坡度</b>：兼顾稠密路面、减速带/井盖与斜坡一致性。</div>'
                    '<div class="grid">'
                    '<div class="card" style="padding:16px"><h3>1. 全量帧筛选浏览与删除清洗</h3>'
                    '<p>按录制、低覆盖（&lt;50%）、高悬垂（&ge;500）、高散布（&ge;0.8cm）、高起伏、高倾角筛选排序，支持单帧/勾选批量/放大灯箱按 <code>D</code> 键删除。</p>'
                    '<p><a class="btn active" href="/browse">进入筛选与清洗界面 &rarr;</a></p></div>'
                    '<div class="card" style="padding:16px"><h3>2. 已删除回收站（{del_cnt} 帧）</h3>'
                    '<p>支持逐帧回看、单帧/全量误删恢复，或确认后“彻底清空回收站”永久删除释放磁盘。</p>'
                    '<p><a class="btn" href="/trash">打开回收站（{del_cnt} 帧） &rarr;</a></p></div>'
                    '<div class="card" style="padding:16px"><h3>3. 全量 V12.2 质检与抽检报告</h3>'
                    '<p>全量指标分布图 + 关键样本（含起步、跳变、斜坡、井盖、减速带、草坑）/ 时间轴 / 尾部抽检（含单文件离线 HTML）。</p>'
                    '<p><a class="btn active" href="/static/roscar_v12/qc_report/index.html">查看全量 QC 报告 &rarr;</a> '
                    '<a class="btn" href="/static/roscar_v12/qc_report/v12_full_qc_local.html">下载单文件离线版</a></p></div>'
                    '</div></html>'
                ).format(tot=len(rows), ok=ok_cnt, del_cnt=len(del_map))
                self._send_html(200, html_head + html_body)
                return

            if path == '/browse':
                rows, _ = state.get_rows()
                del_map = state.get_deleted_map()
                rec = qs.get('rec', ['ALL'])[0]
                flt = qs.get('filter', ['all'])[0]
                srt = qs.get('sort', ['default'])[0]
                q = qs.get('q', [''])[0].strip().lower()
                page = max(1, int(qs.get('page', ['1'])[0]))
                per_page = min(48, max(6, int(qs.get('per_page', ['24'])[0])))

                filtered = []
                for r in rows:
                    if rec != 'ALL' and r.get('rec_short') != rec:
                        continue
                    if q and q not in r.get('sample_id', '').lower():
                        continue
                    st_val = r.get('status', '')
                    if flt == 'low_cov' and _fval(r, 'vis_cov_pct', 100.0) >= 50.0:
                        continue
                    elif flt == 'high_overhang' and _ival(r, 'overhang_cells', 0) < 500:
                        continue
                    elif flt == 'high_spread' and _fval(r, 'spread_p50_cm', 0.0) < 0.8:
                        continue
                    elif flt == 'high_relief' and _fval(r, 'relief_span_cm', 0.0) < 8.0:
                        continue
                    elif flt == 'high_tilt' and _fval(r, 'tilt_deg', 0.0) < 2.5:
                        continue
                    elif flt == 'overflow' and _ival(r, 'overflow_cells', 0) <= 0:
                        continue
                    elif flt == 'parked' and _ival(r, 'is_parked', 0) != 1:
                        continue
                    elif flt == 'tail':
                        if st_val == 'ok':
                            is_pk = _ival(r, 'is_parked', 0) == 1
                            cov = _fval(r, 'vis_cov_pct', 100.0)
                            sp = _fval(r, 'spread_p50_cm', 0.0)
                            fit = _fval(r, 'icp_fit', 1.0)
                            if not ((not is_pk and cov < 55.0) or sp > 1.2 or fit < 0.72):
                                continue
                    elif flt == 'error' and st_val == 'ok':
                        continue
                    filtered.append(r)

                if srt == 'cov_asc':
                    filtered.sort(key=lambda r: _fval(r, 'vis_cov_pct', 999.0))
                elif srt == 'ovh_desc':
                    filtered.sort(key=lambda r: _ival(r, 'overhang_cells', 0), reverse=True)
                elif srt == 'spread_desc':
                    filtered.sort(key=lambda r: _fval(r, 'spread_p50_cm', 0.0), reverse=True)
                elif srt == 'ovf_desc':
                    filtered.sort(key=lambda r: _ival(r, 'overflow_cells', 0), reverse=True)
                elif srt == 'tilt_desc':
                    filtered.sort(key=lambda r: _fval(r, 'tilt_deg', 0.0), reverse=True)
                elif srt == 'p50_abs_desc':
                    filtered.sort(key=lambda r: abs(_fval(r, 'p50_cm', 0.0)), reverse=True)

                total_m = len(filtered)
                total_pages = max(1, (total_m + per_page - 1) // per_page)
                page = min(page, total_pages)
                chunk = filtered[(page - 1) * per_page:page * per_page]

                cards = []
                for r in chunk:
                    sid = r['sample_id']
                    cap = '{} ({}) | p50={}cm | span={}cm | vis={}% | sp={}cm | ovh={} | ovf={}'.format(
                        sid, r.get('rec_short', ''), r.get('p50_cm', '?'), r.get('relief_span_cm', '?'),
                        r.get('vis_cov_pct', '?'), r.get('spread_p50_cm', '?'),
                        r.get('overhang_cells', 0), r.get('overflow_cells', 0),
                    )
                    cards.append(
                        '<div class="card filter-card" data-rec="{rec}" data-cats="ALL" data-sid="{sid}" data-deletable="1" data-caption="{cap}" onclick="openLB(this)">'
                        '<div class="card-hd">'
                        '<span><input type="checkbox" class="sel-cb" value="{sid}" onclick="event.stopPropagation();updateSelCount()" title="选中用于批量删除"> '
                        '<b>{sid}</b> <span class="tag">{rec}</span> <span class="tag">#{idx}</span></span>'
                        '<span style="display:flex;align-items:center;gap:8px">p50={p50}cm | vis={vis}% | sp={sp}cm | ovh={ovh} | ovf={ovf} '
                        '<button type="button" class="btn-danger" onclick="event.stopPropagation();deleteSampleIds([\'{sid}\'])">删除此帧</button></span>'
                        '</div>'
                        '<img src="/render/{sid}.jpg" loading="lazy">'
                        '</div>'.format(
                            rec=r.get('rec_short', ''), sid=sid, cap=cap, idx=r.get('rec_idx', ''),
                            p50=r.get('p50_cm', '?'), vis=r.get('vis_cov_pct', '?'),
                            sp=r.get('spread_p50_cm', '?'), ovh=r.get('overhang_cells', 0),
                            ovf=r.get('overflow_cells', 0),
                        )
                    )

                def _url(p):
                    return '/browse?' + urllib.parse.urlencode(dict(rec=rec, filter=flt, sort=srt, q=q, page=p, per_page=per_page))

                browse_js = """
<script>
function showToast(msg, undoIds){
  const t=document.getElementById('toast');
  if(!t) return;
  let html='<span>'+msg+'</span>';
  if(undoIds && undoIds.length){
    html+=' <button class="btn" style="margin-left:10px" onclick="restoreIds('+JSON.stringify(undoIds)+')">撤销</button>';
  }
  t.innerHTML=html; t.style.display='block';
  clearTimeout(window._toastTimer);
  window._toastTimer=setTimeout(()=>{ t.style.display='none'; }, 6000);
}
function updateSelCount(){
  const n=document.querySelectorAll('.sel-cb:checked').length;
  const el=document.getElementById('selCount');
  if(el) el.textContent=n;
}
function toggleSelectAll(checked){
  document.querySelectorAll('.filter-card').forEach(c=>{
    if(c.style.display!=='none'){
      const cb=c.querySelector('.sel-cb');
      if(cb) cb.checked=checked;
    }
  });
  updateSelCount();
}
function batchDeleteSelected(){
  const ids=Array.from(document.querySelectorAll('.sel-cb:checked')).map(x=>x.value);
  if(!ids.length){ showToast('请先勾选要删除的帧'); return; }
  if(ids.length>=10 && !confirm('确定删除选中的 '+ids.length+' 帧吗？（会同步移入 _deleted 回收站并更新 manifest）')) return;
  deleteSampleIds(ids);
}
async function deleteSampleIds(ids){
  const resp=await fetch('/api/delete', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify({sample_ids:ids, reason:'web_curation'})
  });
  const data=await resp.json();
  if(!resp.ok || data.error){ showToast('删除失败: '+(data.error||resp.status)); return; }
  const wasLB=document.getElementById('lightbox').classList.contains('open');
  const prevIdx=lbIdx;
  (data.deleted||[]).forEach(sid=>{
    const card=document.querySelector('.filter-card[data-sid="'+sid+'"]');
    if(card) card.remove();
  });
  applyFilters(); updateSelCount();
  const rc=document.getElementById('matchTotal'), dc=document.getElementById('trashBadge');
  if(rc) rc.textContent=Math.max(0, parseInt(rc.textContent||'0')-(data.deleted||[]).length);
  if(dc) dc.textContent=data.deleted_count;
  if(wasLB){
    if(visibleCards.length){ showLB(Math.min(prevIdx, visibleCards.length-1)); }
    else { closeLB(); }
  }
  showToast('已删除 '+data.deleted.length+' 帧（剩余保留 '+data.retained_count+' 帧）', data.deleted);
}
window.deleteFromLB=function(){
  if(lbIdx<0 || !visibleCards[lbIdx]) return;
  deleteSampleIds([visibleCards[lbIdx].dataset.sid]);
};
async function restoreIds(ids){
  const resp=await fetch('/api/restore', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify({sample_ids:ids})
  });
  const data=await resp.json();
  if(resp.ok && !data.error){ location.reload(); }
}
</script>
"""
                html_head = (
                    '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
                    '<title>V12.2 浏览与删除清洗</title>' + _LIGHTBOX_CSS_JS
                )
                html_body = (
                    '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">'
                    '<h1>V12.2 全量浏览与删除清洗（同步至 roscar_v12）</h1>'
                    '<span style="display:flex;gap:8px">'
                    '<a class="btn" href="/trash">回收站 (<b id="trashBadge">{del_cnt}</b>)</a>'
                    '<a class="btn" href="/">&larr; 返回首页</a>'
                    '</span></div>'
                    '<form method="get" action="/browse" class="toolbar">'
                    '录制：<select name="rec">'
                    + ''.join('<option value="{v}"{sel}>{v}</option>'.format(v=v, sel=' selected' if rec == v else '') for v in ('ALL', 'r01', 'r03', 'r04')) +
                    '</select> 筛选：<select name="filter">'
                    + ''.join('<option value="{k}"{sel}>{lbl}</option>'.format(k=k, lbl=lbl, sel=' selected' if flt == k else '') for k, lbl in [
                        ('all', '全部保留帧'),
                        ('low_cov', '稀疏覆盖 (<50%)'),
                        ('high_overhang', '高悬垂伪影 (>=500 cells)'),
                        ('high_spread', '高散布 (>=0.8 cm)'),
                        ('high_relief', '高起伏 (>=8 cm)'),
                        ('high_tilt', '高倾角 (>=2.5 deg)'),
                        ('overflow', '含溢出 (>0 cells)'),
                        ('parked', '静止停泊帧'),
                        ('tail', '尾部告警帧'),
                        ('error', '错误帧'),
                    ]) +
                    '</select> 排序：<select name="sort">'
                    + ''.join('<option value="{k}"{sel}>{lbl}</option>'.format(k=k, lbl=lbl, sel=' selected' if srt == k else '') for k, lbl in [
                        ('default', '按时间顺序'),
                        ('cov_asc', '覆盖率最低优先'),
                        ('ovh_desc', '悬垂数最多优先'),
                        ('spread_desc', '厚度散布最大优先'),
                        ('ovf_desc', '溢出数最多优先'),
                        ('tilt_desc', '倾角最大优先'),
                        ('p50_abs_desc', 'p50 偏离最大优先'),
                    ]) +
                    '</select> 搜索：<input type="text" name="q" value="{q}" placeholder="如 r04_000546">'
                    ' 每页：<input type="number" name="per_page" value="{pp}" min="6" max="48" style="width:60px">'
                    '<button class="btn active" type="submit">应用</button>'
                    '<button type="button" class="btn" onclick="toggleSelectAll(true)">全选本页</button>'
                    '<button type="button" class="btn" onclick="toggleSelectAll(false)">取消全选</button>'
                    '<button type="button" class="btn-danger-solid" onclick="batchDeleteSelected()">批量删除已选 (<span id="selCount">0</span>)</button>'
                    '<span style="margin-left:auto">匹配 <b id="matchTotal">{tot}</b> 帧 | 第 <b>{pg}/{tp}</b> 页 '
                    '<a class="btn" href="{prev_u}">&laquo; 上一页</a> <a class="btn" href="{next_u}">下一页 &raquo;</a></span>'
                    '</form>'
                    '<div class="grid">{cards}</div>'
                    '<div class="toolbar" style="margin-top:16px;justify-content:center">'
                    '<a class="btn" href="{prev_u}">&laquo; 上一页</a>'
                    '<span>第 {pg} / {tp} 页（共 {tot} 帧）</span>'
                    '<a class="btn" href="{next_u}">下一页 &raquo;</a>'
                    '</div>{js}</html>'
                ).format(
                    del_cnt=len(del_map), q=q.replace('"', '&quot;'),
                    pp=per_page, tot=total_m, pg=page, tp=total_pages,
                    prev_u=_url(max(1, page - 1)), next_u=_url(min(total_pages, page + 1)),
                    cards=''.join(cards), js=browse_js,
                )
                self._send_html(200, html_head + html_body)
                return

            if path == '/trash':
                del_map = state.get_deleted_map()
                items = sorted(
                    del_map.values(),
                    key=lambda e: (e['row'].get('recording', ''), int(e['row'].get('rec_idx', 0) or 0)),
                )
                all_sids = [e['row']['sample_id'] for e in items]
                cards = []
                for e in items:
                    r = e['row']
                    sid = r['sample_id']
                    cap = '{} (已删除 @ {}) | vis={}% | ovh={}'.format(
                        sid, e.get('deleted_at', ''), r.get('vis_cov_pct', '?'), r.get('overhang_cells', 0)
                    )
                    cards.append(
                        '<div class="card filter-card" data-rec="{rec}" data-cats="ALL" data-sid="{sid}" data-caption="{cap}" onclick="openLB(this)">'
                        '<div class="card-hd">'
                        '<span><b>{sid}</b> <span class="tag">{rec}</span> <span class="tag">{ts}</span></span>'
                        '<span><button type="button" class="btn active" onclick="event.stopPropagation();restoreSids([\'{sid}\'])">恢复到正式 GT</button></span>'
                        '</div>'
                        '<img src="/render_deleted/{sid}.jpg" loading="lazy">'
                        '</div>'.format(
                            rec=r.get('rec_short', ''), sid=sid, cap=cap, ts=e.get('deleted_at', ''),
                        )
                    )
                trash_js = """
<script>
async function restoreSids(ids){
  const resp=await fetch('/api/restore',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({sample_ids:ids})});
  const d=await resp.json();
  if(resp.ok && !d.error) location.reload();
}
async function emptyTrash(){
  if(!confirm('警告：此操作将彻底从磁盘删除回收站内的所有样本文件并无法恢复！确定继续吗？')) return;
  const resp=await fetch('/api/empty_trash',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});
  const d=await resp.json();
  if(resp.ok && !d.error) location.reload();
}
</script>
"""
                html_head = (
                    '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
                    '<title>V12.2 回收站</title>' + _LIGHTBOX_CSS_JS
                )
                html_body = (
                    '<div style="display:flex;justify-content:space-between;align-items:center">'
                    '<h1>V12.2 已删除帧回收站（共 {cnt} 帧）</h1>'
                    '<span style="display:flex;gap:8px">'
                    '<a class="btn active" href="/browse">返回浏览清洗</a>'
                    '<a class="btn" href="/">首页</a></span></div>'
                    '<div class="toolbar">'
                    '<span>删除的帧已从 <code>gt_npz / aligned_pts / meta / gt_v12_manifest.csv</code> 移除，暂存于 <code>_deleted/</code>。</span>'
                    '<button type="button" class="btn active" style="margin-left:auto" onclick=\'restoreSids({all_json})\'>全部恢复</button>'
                    '<button type="button" class="btn-danger-solid" onclick="emptyTrash()">彻底清空回收站（释放磁盘空间）</button>'
                    '</div>'
                    '<div class="grid">{cards}</div>{js}</html>'
                ).format(cnt=len(items), all_json=json.dumps(all_sids), cards=''.join(cards), js=trash_js)
                self._send_html(200, html_head + html_body)
                return

            if path.startswith('/render/') and path.endswith('.jpg'):
                sid = path[len('/render/'):-len('.jpg')]
                jpg, status = state.render_sid_jpeg(sid, from_trash=False)
                if jpg is None:
                    self._send_bytes(404, 'text/plain', status.encode('utf-8'))
                else:
                    self._send_bytes(200, 'image/jpeg', jpg)
                return

            if path.startswith('/render_deleted/') and path.endswith('.jpg'):
                sid = path[len('/render_deleted/'):-len('.jpg')]
                jpg, status = state.render_sid_jpeg(sid, from_trash=True)
                if jpg is None:
                    self._send_bytes(404, 'text/plain', status.encode('utf-8'))
                else:
                    self._send_bytes(200, 'image/jpeg', jpg)
                return

            if path.startswith('/static/'):
                rel = urllib.parse.unquote(path[len('/static/'):])
                target = os.path.realpath(os.path.join(gt_root_real, rel))
                if not (target == gt_root_real or target.startswith(gt_root_real + os.sep)):
                    self._send_bytes(403, 'text/plain', b'Forbidden')
                    return
                if os.path.isdir(target):
                    target = os.path.join(target, 'index.html')
                if not os.path.isfile(target):
                    self._send_bytes(404, 'text/plain', b'Not found')
                    return
                ctype, _ = mimetypes.guess_type(target)
                with open(target, 'rb') as f:
                    self._send_bytes(200, ctype or 'application/octet-stream', f.read())
                return

            self._send_bytes(404, 'text/plain', b'Not found')

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=18879)
    args = parser.parse_args()

    state = ViewerState()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print('Read/Curate V12.2 GT viewer listening on http://{}:{}'.format(args.host, args.port), flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
