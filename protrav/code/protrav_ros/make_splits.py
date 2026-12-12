"""Freeze Phase 2 temporal-block and LORO-r03 splits from active gt_v12_manifest.csv.

Strictly reads /data/lixl/protrav_project/gt/roscar_v12/gt_v12_manifest.csv
(never scans _deleted/). Writes fixed splits and split_summary.json under
/data/lixl/protrav_project/splits/.
"""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random

MANIFEST_PATH = Path('/data/lixl/protrav_project/gt/roscar_v12/gt_v12_manifest.csv')
SPLITS_DIR = Path('/data/lixl/protrav_project/splits')
SEED = 20261210
BLOCK_SIZE = 60
GUARD_FRAMES = 5


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_active_manifest(path: Path):
    with path.open('r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames)
        rows = list(reader)
    assert len(rows) == 3708, f'Expected 3708 active rows, got {len(rows)}'
    assert all(r['status'] == 'ok' for r in rows), 'All manifest rows must have status == ok'
    for r in rows:
        assert '_deleted' not in r['gt_npz'], f'Unexpected _deleted path in {r["sample_id"]}'
    by_rec = defaultdict(list)
    for r in rows:
        by_rec[r['rec_short']].append(r)
    assert len(by_rec['r01']) == 1641, len(by_rec['r01'])
    assert len(by_rec['r03']) == 264, len(by_rec['r03'])
    assert len(by_rec['r04']) == 1803, len(by_rec['r04'])
    return fieldnames, rows, by_rec


def assign_blocks_balanced(blocks_dict, n_val_blk, n_test_blk, rng, min_blk_frames=1):
    """Deterministically pick val and test blocks keeping frame & overflow balance."""
    blk_ids = sorted(blocks_dict.keys())
    eligible = [b for b in blk_ids if len(blocks_dict[b]) >= min_blk_frames]
    total_frames = sum(len(blocks_dict[b]) for b in blk_ids)
    total_ovf = sum(sum(1 for r in blocks_dict[b] if int(r['overflow_cells']) > 0) for b in blk_ids)
    target_val_f = 0.15 * total_frames
    target_test_f = 0.15 * total_frames
    target_val_o = 0.15 * total_ovf
    target_test_o = 0.15 * total_ovf

    best_score = None
    best_assign = None
    for _ in range(2000):
        cand = list(eligible)
        rng.shuffle(cand)
        val_b = set(cand[:n_val_blk])
        test_b = set(cand[n_val_blk:n_val_blk + n_test_blk])
        val_f = sum(len(blocks_dict[b]) for b in val_b)
        test_f = sum(len(blocks_dict[b]) for b in test_b)
        val_o = sum(sum(1 for r in blocks_dict[b] if int(r['overflow_cells']) > 0) for b in val_b)
        test_o = sum(sum(1 for r in blocks_dict[b] if int(r['overflow_cells']) > 0) for b in test_b)
        # Encourage non-adjacent val/test blocks if possible, plus balanced frames & overflow
        score = (
            abs(val_f - target_val_f) / max(total_frames, 1)
            + abs(test_f - target_test_f) / max(total_frames, 1)
            + 0.5 * abs(val_o - target_val_o) / max(total_ovf, 1)
            + 0.5 * abs(test_o - target_test_o) / max(total_ovf, 1)
        )
        if best_score is None or score < best_score:
            best_score = score
            best_assign = (val_b, test_b)

    val_b, test_b = best_assign
    out = {}
    for b in blk_ids:
        if b in val_b:
            out[b] = 'val'
        elif b in test_b:
            out[b] = 'test'
        else:
            out[b] = 'train'
    return out


def apply_guard_band(rows_rec, block_assign, guard=GUARD_FRAMES):
    """Drop frames within guard band across adjacent blocks with different split labels."""
    kept = {'train': [], 'val': [], 'test': []}
    dropped = []
    # Check boundary B = (b + 1) * BLOCK_SIZE between b and b + 1
    blk_ids = sorted(block_assign.keys())
    blk_set = set(blk_ids)
    # Also handle any pair of rows across different splits: enforce exact >= guard rec_idx gap
    # Standard boundary rule: for b in blk_ids, if b+1 in blk_set and split(b) != split(b+1):
    # drop b frames with rec_idx >= B - 3 and b+1 frames with rec_idx < B + 2 (total gap >= 5).
    drop_ids = set()
    for b in blk_ids:
        if (b + 1) in blk_set and block_assign[b] != block_assign[b + 1]:
            boundary = (b + 1) * BLOCK_SIZE
            for r in rows_rec:
                idx = int(r['rec_idx'])
                rb = idx // BLOCK_SIZE
                if rb == b and idx >= boundary - 3:
                    drop_ids.add(r['sample_id'])
                elif rb == b + 1 and idx < boundary + 2:
                    drop_ids.add(r['sample_id'])

    # Double-check all cross-split pairs even if there was a missing empty block or anything
    surv = []
    for r in sorted(rows_rec, key=lambda x: int(x['rec_idx'])):
        if r['sample_id'] in drop_ids:
            dropped.append(r)
        else:
            surv.append(r)

    # Extra safety: if any remaining cross-split pair has |idx_i - idx_j| < guard, drop the val/test edge or train edge
    changed = True
    while changed:
        changed = False
        for i in range(len(surv)):
            for j in range(i + 1, len(surv)):
                idx_i = int(surv[i]['rec_idx'])
                idx_j = int(surv[j]['rec_idx'])
                if idx_j - idx_i >= guard:
                    break
                si = block_assign[idx_i // BLOCK_SIZE]
                sj = block_assign[idx_j // BLOCK_SIZE]
                if si != sj:
                    # Drop the train frame preferentially, else j
                    drop_idx = i if si == 'train' else j
                    dropped.append(surv.pop(drop_idx))
                    changed = True
                    break
            if changed:
                break

    for r in surv:
        sp = block_assign[int(r['rec_idx']) // BLOCK_SIZE]
        kept[sp].append(r)
    return kept, dropped


def dedup_train_parked(train_rows):
    """Within train split only, stride-5 deduplicate consecutive parked runs per recording."""
    by_rec = defaultdict(list)
    for r in train_rows:
        by_rec[r['rec_short']].append(r)

    kept = []
    dropped = []
    for rec in sorted(by_rec.keys()):
        rs = sorted(by_rec[rec], key=lambda x: int(x['rec_idx']))
        run_pos = 0
        prev_parked_idx = None
        for r in rs:
            idx = int(r['rec_idx'])
            if int(r['is_parked']) == 1:
                if prev_parked_idx is not None and (idx - prev_parked_idx) <= 2:
                    run_pos += 1
                else:
                    run_pos = 0
                prev_parked_idx = idx
                if run_pos % 5 == 0:
                    kept.append(r)
                else:
                    dropped.append(r)
            else:
                run_pos = 0
                prev_parked_idx = None
                kept.append(r)
    return kept, dropped


def verify_split(split_dict):
    all_ids = []
    by_rec_items = defaultdict(list)
    for sp, rows in split_dict.items():
        ids = [r['sample_id'] for r in rows]
        assert len(ids) == len(set(ids)), f'Duplicate ids in {sp}'
        all_ids.extend(ids)
        for r in rows:
            by_rec_items[r['rec_short']].append((int(r['rec_idx']), sp))
    assert len(all_ids) == len(set(all_ids)), 'Overlap across splits!'

    min_gap = None
    for rec, items in by_rec_items.items():
        items.sort(key=lambda x: x[0])
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                idx_i, si = items[i]
                idx_j, sj = items[j]
                if si != sj:
                    gap = idx_j - idx_i
                    assert gap >= GUARD_FRAMES, f'Guard violation in {rec}: {idx_i}({si}) vs {idx_j}({sj})'
                    if min_gap is None or gap < min_gap:
                        min_gap = gap
                    break
    return min_gap


def write_split_csv(path: Path, fieldnames, rows):
    rows_sorted = sorted(rows, key=lambda r: (r['rec_short'], int(r['rec_idx'])))
    tmp = path.with_suffix('.tmp.csv')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_sorted)
    tmp.replace(path)


def summarize_split(split_dict):
    out = {}
    for sp, rows in split_dict.items():
        by_rec = defaultdict(int)
        ovf = 0
        parked = 0
        for r in rows:
            by_rec[r['rec_short']] += 1
            if int(r['overflow_cells']) > 0:
                ovf += 1
            if int(r['is_parked']) == 1:
                parked += 1
        out[sp] = {
            'total': len(rows),
            'by_rec': dict(sorted(by_rec.items())),
            'overflow_frames': ovf,
            'parked_frames': parked,
        }
    return out


def main():
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_sha = sha256_file(MANIFEST_PATH)
    fieldnames, all_rows, by_rec = load_active_manifest(MANIFEST_PATH)
    rng = random.Random(SEED)

    # 1. Primary block60 split (70/15/15)
    b60_raw = {'train': [], 'val': [], 'test': []}
    b60_guard_dropped = []
    b60_block_assign = {}

    rec_specs = {
        'r01': (4, 5, 30),
        'r03': (1, 1, 30),
        'r04': (5, 5, 30),
    }
    for rec in sorted(by_rec.keys()):
        rs = by_rec[rec]
        blocks = defaultdict(list)
        for r in rs:
            blocks[int(r['rec_idx']) // BLOCK_SIZE].append(r)
        n_val_b, n_test_b, min_f = rec_specs[rec]
        assign = assign_blocks_balanced(blocks, n_val_b, n_test_b, rng, min_blk_frames=min_f)
        b60_block_assign[rec] = {str(k): v for k, v in sorted(assign.items())}
        kept, dropped = apply_guard_band(rs, assign)
        for sp in ('train', 'val', 'test'):
            b60_raw[sp].extend(kept[sp])
        b60_guard_dropped.extend(dropped)

    b60_train_dedup, b60_parked_dropped = dedup_train_parked(b60_raw['train'])
    b60_final = {
        'train': b60_train_dedup,
        'val': b60_raw['val'],
        'test': b60_raw['test'],
    }
    b60_min_gap = verify_split(b60_final)

    # 2. LORO-r03 split
    loro_raw = {'train': [], 'val': [], 'test': list(by_rec['r03'])}
    loro_guard_dropped = []
    loro_block_assign = {}
    loro_specs = {'r01': 5, 'r04': 5}
    for rec in ('r01', 'r04'):
        rs = by_rec[rec]
        blocks = defaultdict(list)
        for r in rs:
            blocks[int(r['rec_idx']) // BLOCK_SIZE].append(r)
        assign = assign_blocks_balanced(blocks, loro_specs[rec], 0, rng, min_blk_frames=30)
        loro_block_assign[rec] = {str(k): v for k, v in sorted(assign.items())}
        kept, dropped = apply_guard_band(rs, assign)
        loro_raw['train'].extend(kept['train'])
        loro_raw['val'].extend(kept['val'])
        assert len(kept['test']) == 0
        loro_guard_dropped.extend(dropped)

    loro_train_dedup, loro_parked_dropped = dedup_train_parked(loro_raw['train'])
    loro_final = {
        'train': loro_train_dedup,
        'val': loro_raw['val'],
        'test': loro_raw['test'],
    }
    loro_min_gap = verify_split(loro_final)

    for sp in ('train', 'val', 'test'):
        write_split_csv(SPLITS_DIR / f'block60_{sp}.csv', fieldnames, b60_final[sp])
        write_split_csv(SPLITS_DIR / f'loro_r03_{sp}.csv', fieldnames, loro_final[sp])

    summary = {
        'manifest_path': str(MANIFEST_PATH),
        'manifest_sha256': manifest_sha,
        'total_active_frames': len(all_rows),
        'seed': SEED,
        'block_size': BLOCK_SIZE,
        'guard_frames': GUARD_FRAMES,
        'block60': {
            'splits': summarize_split(b60_final),
            'guard_band_dropped': len(b60_guard_dropped),
            'parked_dedup_dropped': len(b60_parked_dropped),
            'min_cross_split_rec_idx_gap': b60_min_gap,
            'block_assign': b60_block_assign,
        },
        'loro_r03': {
            'splits': summarize_split(loro_final),
            'guard_band_dropped': len(loro_guard_dropped),
            'parked_dedup_dropped': len(loro_parked_dropped),
            'min_cross_split_rec_idx_gap': loro_min_gap,
            'block_assign': loro_block_assign,
        },
    }
    tmp_json = SPLITS_DIR / 'split_summary.tmp.json'
    tmp_json.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    tmp_json.replace(SPLITS_DIR / 'split_summary.json')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
