"""A100 FP32 trainer for R550 ROS car (EF-Elev-ROS and RoadBEV-mono+Aug)."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

PKG_ROOT = Path(__file__).resolve().parent
if str(PKG_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT.parent))

from protrav_ros.losses import build_design_grid, ef_elev_overflow_loss, roadbev_overflow_ce_loss  # noqa: E402
from protrav_ros.model_factory import ProTravEFElev, RoadBEVRawLogitsWrapper, load_data1_transfer_weights  # noqa: E402
from protrav_ros.roscar_dataset import RosCarDataset  # noqa: E402
from protrav_ros.uncertainty import UncertaintyAccumulator, logits_to_moments, make_bin_centers  # noqa: E402


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.tmp.{os.getpid()}.json')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    os.replace(str(tmp), str(path))


def atomic_torch_save(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.tmp.{os.getpid()}.ckpt')
    torch.save(payload, str(tmp))
    os.replace(str(tmp), str(path))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def fingerprint_params(model: torch.nn.Module) -> dict:
    return {
        name: hashlib.sha256(p.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        for name, p in model.named_parameters()
    }


def evaluate_val(model, method: str, val_loader: DataLoader, bin_centers_np: np.ndarray, bin_centers_t: torch.Tensor, device: torch.device):
    model.eval()
    acc = UncertaintyAccumulator(bin_centers_np, 0.5, seed=0)
    with torch.inference_mode():
        for b in val_loader:
            x = b['image'].to(device, non_blocking=True)
            gt = b['gt_cm'].to(device, non_blocking=True)
            bidx = b['bin_idx'].to(device, non_blocking=True)
            sup_m = b['sup_mask'].to(device, non_blocking=True)
            in_m = b['inrange_mask'].to(device, non_blocking=True)
            ovf_m = b['overflow_mask'].to(device, non_blocking=True)
            if method == 'ef_elev':
                out = model.components(x)
            else:
                p_idx = b['proj_index'].to(device, non_blocking=True)
                p_val = b['proj_valid'].to(device, non_blocking=True)
                out = model.components(x, p_idx, p_val)
            mom = logits_to_moments(out['logits'].float(), bin_centers_t, temperature=1.0)
            acc.update_batch(
                mom['probs'], mom['mu'], mom['sigma'], mom['p_ovf'],
                gt, bidx, in_m, sup_mask=sup_m, overflow_mask=ovf_m, sample_ids=list(b['sample_id']),
            )
    return acc.summarize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', choices=['ef_elev', 'roadbev_mono'], required=True)
    ap.add_argument('--seed', type=int, default=307)
    ap.add_argument('--split', choices=['block60', 'loro_r03'], default='block60')
    ap.add_argument('--run-dir', type=Path, default=None)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--no-afs', action='store_true')
    ap.add_argument('--init-data1', type=str, default=None)
    ap.add_argument('--strict-mask-only', action='store_true')
    ap.add_argument('--full-res', action='store_true')
    ap.add_argument('--sampler-max-px', type=int, default=None)
    ap.add_argument('--scheduler', choices=['constant', 'cosine', 'onecycle'], default=None)
    ap.add_argument('--weight-decay', type=float, default=None)
    ap.add_argument('--rb-aug-proj', choices=['static', 'consistent'], default='static')
    args = ap.parse_args()

    cfg = yaml.safe_load((PKG_ROOT / 'configs/roscar_ef_elev.yaml').read_text(encoding='utf-8'))
    if args.no_afs:
        cfg['ef_elev']['use_afs'] = False
    if args.full_res:
        cfg['camera']['crop_v_min'] = 0
        cfg['camera']['img_in_hw'] = [480, 640]
        cfg['camera']['K_crop'] = [list(r) for r in cfg['camera']['K_raw']]
        cfg['ef_elev']['fine_hw'] = [120, 160]
        cfg['ef_elev']['pool_size'] = [60, 80]
    if args.sampler_max_px is not None:
        cfg['ef_elev']['sampler_max_px'] = int(args.sampler_max_px)

    run_dir = args.run_dir or Path(f'/data/lixl/protrav_project/runs/e6_{args.method}_s{args.seed}')
    if args.smoke:
        run_dir = run_dir / 'smoke'
    (run_dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
    (run_dir / 'reports').mkdir(parents=True, exist_ok=True)

    if (run_dir / 'reports/training_complete.json').exists() and not args.smoke:
        print(f'[Skip] {run_dir} already complete', flush=True)
        return

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    seed_all(args.seed)
    device = torch.device('cuda:0')

    splits_dir = Path(cfg['paths']['splits_dir'])
    train_csv = splits_dir / f'{args.split}_train.csv'
    val_csv = splits_dir / f'{args.split}_val.csv'
    train_ds = RosCarDataset(str(train_csv), cfg, augment=True, seed=args.seed, aug_proj=args.rb_aug_proj)
    val_ds = RosCarDataset(str(val_csv), cfg, augment=False, seed=args.seed)

    tr_cfg = cfg['train_ef'] if args.method == 'ef_elev' else cfg['train_roadbev']
    epochs = int(tr_cfg['epochs'])
    batch_size = int(tr_cfg['batch_size'])
    wd = float(args.weight_decay if args.weight_decay is not None else tr_cfg['weight_decay'])
    sched_name = args.scheduler or ('constant' if args.method == 'ef_elev' else 'onecycle')
    steps_per_epoch = max(1, len(train_ds) // batch_size + (1 if len(train_ds) % batch_size else 0))

    if args.method == 'ef_elev':
        if args.init_data1:
            model = ProTravEFElev(cfg, initialize=False)
            load_data1_transfer_weights(model, args.init_data1)
            model = model.to(device)
        else:
            model = ProTravEFElev(cfg, initialize=True).to(device)
        bb_lr = float(tr_cfg['backbone_lr'])
        head_lr = float(tr_cfg['lr'])
        opt = torch.optim.AdamW(
            [
                {'params': model.backbone.parameters(), 'lr': bb_lr},
                {'params': [p for n, p in model.named_parameters() if not n.startswith('backbone.')], 'lr': head_lr},
            ],
            weight_decay=wd,
        )
        if sched_name == 'constant':
            sched = None
        elif sched_name == 'cosine':
            warmup_steps = steps_per_epoch
            total_steps = epochs * steps_per_epoch

            def _cos_lambda(step: int) -> float:
                if step < warmup_steps:
                    return 0.1 + 0.9 * (float(step) / float(max(warmup_steps, 1)))
                progress = min(1.0, float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1)))
                return 0.01 + 0.5 * (1.0 - 0.01) * (1.0 + math.cos(math.pi * progress))

            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_cos_lambda)
        elif sched_name == 'onecycle':
            sched = torch.optim.lr_scheduler.OneCycleLR(
                opt,
                max_lr=[bb_lr, head_lr],
                epochs=epochs,
                steps_per_epoch=steps_per_epoch,
                pct_start=0.05,
                div_factor=10.0,
                final_div_factor=100.0,
                anneal_strategy='cos',
            )
        else:
            raise ValueError(f'Unsupported scheduler: {sched_name}')
    else:
        model = RoadBEVRawLogitsWrapper(cfg, initialize=True, freeze_pretrained_bn=True).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=float(tr_cfg['max_lr']), weight_decay=wd)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt,
            max_lr=float(tr_cfg['max_lr']),
            epochs=epochs,
            pct_start=float(tr_cfg['pct_start']),
            div_factor=float(tr_cfg['div_factor']),
            anneal_strategy=str(tr_cfg['anneal_strategy']),
            steps_per_epoch=steps_per_epoch,
        )

    bev = cfg['bev']
    head = cfg['elevation_head']
    design = build_design_grid(
        roi_x=tuple(float(v) for v in bev['roi_x']),
        roi_z=tuple(float(v) for v in bev['roi_z']),
        res=float(bev['res']),
        h_bev=int(bev['H_bev']),
        w_bev=int(bev['W_bev']),
        device=device,
    )
    bin_centers_np = make_bin_centers(int(head['num_bins']), float(head['elev_max_cm']), float(head['cla_res_cm']))
    bin_centers_t = torch.tensor(bin_centers_np, dtype=torch.float32, device=device)

    run_meta = {
        'method': args.method,
        'seed': args.seed,
        'split': args.split,
        'scheduler': sched_name,
        'weight_decay': wd,
        'no_afs': bool(args.no_afs),
        'init_data1': args.init_data1,
        'strict_mask_only': bool(args.strict_mask_only),
        'full_res': bool(args.full_res),
        'rb_aug_proj': args.rb_aug_proj,
        'train_frames': len(train_ds),
        'val_frames': len(val_ds),
        'precision': 'FP32',
        'num_params': sum(p.numel() for p in model.parameters()),
        'config': cfg,
        'init_info': model.init_info,
    }
    atomic_json(run_dir / 'run_config.json', run_meta)

    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)

    if args.smoke:
        initial_fp = fingerprint_params(model)
        model.train()
        train_ds.epoch = 1
        smoke_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
        torch.cuda.reset_peak_memory_stats()
        losses = []
        grad_norm = 0.0
        for step, b in enumerate(smoke_loader):
            if step >= 2:
                break
            x = b['image'].to(device)
            gt = b['gt_cm'].to(device)
            bidx = b['bin_idx'].to(device)
            sup_m = b['sup_mask'].to(device)
            in_m = b['inrange_mask'].to(device)
            ovf_m = b['overflow_mask'].to(device)
            opt.zero_grad(set_to_none=True)
            sup_m_loss = in_m if args.strict_mask_only else sup_m
            ovf_m_loss = torch.zeros_like(ovf_m) if args.strict_mask_only else ovf_m
            if args.method == 'ef_elev':
                out = model.components(x)
                loss, _ = ef_elev_overflow_loss(out['logits'], out['prediction'], gt, bidx, sup_m_loss, in_m, ovf_m_loss, design, tr_cfg['hf_loss'])
            else:
                out = model.components(x, b['proj_index'].to(device), b['proj_valid'].to(device))
                loss, _ = roadbev_overflow_ce_loss(out['logits'], bidx, sup_m_loss)
            assert torch.isfinite(loss), f'Non-finite smoke loss: {loss}'
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr_cfg['grad_clip']), error_if_nonfinite=True))
            opt.step()
            if sched is not None:
                sched.step()
            losses.append(float(loss.detach()))

        after_fp = fingerprint_params(model)
        changed = [k for k, v in after_fp.items() if initial_fp.get(k) != v]
        val_sub = DataLoader(torch.utils.data.Subset(val_ds, [0, 1]), batch_size=1, shuffle=False)
        val_m = evaluate_val(model, args.method, val_sub, bin_centers_np, bin_centers_t, device)
        smoke_rep = {
            'passed': True,
            'method': args.method,
            'seed': args.seed,
            'batches': len(losses),
            'losses': losses,
            'grad_norm': grad_norm,
            'params_changed': len(changed),
            'peak_vram_gb': float(torch.cuda.max_memory_allocated() / (1024 ** 3)),
            'val_smoke_mae': val_m['MAE_cm'],
        }
        atomic_json(run_dir / 'reports/preflight.json', smoke_rep)
        print(json.dumps(smoke_rep, indent=2), flush=True)
        return

    start_epoch = 1
    history = []
    best_mae = float('inf')
    best_epoch = -1
    latest_path = run_dir / 'checkpoints/latest.ckpt'
    if latest_path.exists():
        c = torch.load(latest_path, map_location='cpu', weights_only=False)
        model.load_state_dict(c['model'])
        opt.load_state_dict(c['optimizer'])
        if sched is not None and c.get('scheduler') is not None:
            sched.load_state_dict(c['scheduler'])
        history = c['history']
        best_mae = float(c['best_mae'])
        best_epoch = int(c['best_epoch'])
        start_epoch = int(c['epoch']) + 1
        torch.set_rng_state(c['torch_rng'])
        torch.cuda.set_rng_state_all(c['cuda_rng'])
        np.random.set_state(c['numpy_rng'])
        random.setstate(c['python_rng'])
        print(f'[Resume] {args.method} s{args.seed} from epoch {start_epoch}', flush=True)

    t_all = time.time()
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        train_ds.epoch = epoch
        gen = torch.Generator().manual_seed(args.seed + epoch)
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            generator=gen,
            num_workers=4,
            pin_memory=True,
            drop_last=False,
        )
        t0 = time.time()
        loss_sum = 0.0
        seen = 0
        torch.cuda.reset_peak_memory_stats()

        for b in train_loader:
            x = b['image'].to(device, non_blocking=True)
            gt = b['gt_cm'].to(device, non_blocking=True)
            bidx = b['bin_idx'].to(device, non_blocking=True)
            sup_m = b['sup_mask'].to(device, non_blocking=True)
            in_m = b['inrange_mask'].to(device, non_blocking=True)
            ovf_m = b['overflow_mask'].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            sup_m_loss = in_m if args.strict_mask_only else sup_m
            ovf_m_loss = torch.zeros_like(ovf_m) if args.strict_mask_only else ovf_m
            if args.method == 'ef_elev':
                out = model.components(x)
                loss, _ = ef_elev_overflow_loss(
                    out['logits'], out['prediction'], gt, bidx, sup_m_loss, in_m, ovf_m_loss, design, tr_cfg['hf_loss']
                )
            else:
                p_idx = b['proj_index'].to(device, non_blocking=True)
                p_val = b['proj_valid'].to(device, non_blocking=True)
                out = model.components(x, p_idx, p_val)
                loss, _ = roadbev_overflow_ce_loss(out['logits'], bidx, sup_m_loss)

            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at epoch {epoch}: {loss}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr_cfg['grad_clip']), error_if_nonfinite=True)
            opt.step()
            if sched is not None:
                sched.step()
            loss_sum += float(loss.detach()) * len(x)
            seen += len(x)

        val_metrics = evaluate_val(model, args.method, val_loader, bin_centers_np, bin_centers_t, device)
        row = {
            'epoch': epoch,
            'train_loss': loss_sum / max(seen, 1),
            'lr': float(opt.param_groups[-1]['lr']),
            'frames_seen': seen,
            'val_MAE_cm': val_metrics['MAE_cm'],
            'val_RMSE_cm': val_metrics['RMSE_cm'],
            'val_GT0p5_pct': val_metrics['GT0p5_pct'],
            'val_NLL': val_metrics['NLL'],
            'val_Overflow_Recall_05': val_metrics.get('Overflow_Recall@0.5', float('nan')),
            'val_Overflow_AUROC': val_metrics.get('Overflow_AUROC', float('nan')),
            'seconds': round(time.time() - t0, 2),
            'peak_vram_gb': round(float(torch.cuda.max_memory_allocated() / (1024 ** 3)), 3),
        }
        history.append(row)

        if val_metrics['MAE_cm'] < best_mae:
            best_mae = float(val_metrics['MAE_cm'])
            best_epoch = epoch
            atomic_torch_save(
                run_dir / 'checkpoints/best.ckpt',
                {'model': model.state_dict(), 'epoch': epoch, 'val_MAE_cm': best_mae, 'method': args.method, 'seed': args.seed, 'config': cfg},
            )

        atomic_torch_save(
            latest_path,
            {
                'model': model.state_dict(),
                'optimizer': opt.state_dict(),
                'scheduler': sched.state_dict() if sched is not None else None,
                'epoch': epoch,
                'history': history,
                'best_mae': best_mae,
                'best_epoch': best_epoch,
                'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state_all(),
                'numpy_rng': np.random.get_state(),
                'python_rng': random.getstate(),
            },
        )
        atomic_json(run_dir / 'history.json', history)
        print(f"[{args.method} s{args.seed}] ep={epoch:02d}/{epochs} train={row['train_loss']:.4f} val_MAE={row['val_MAE_cm']:.4f} best={best_mae:.4f}(ep{best_epoch}) {row['seconds']}s", flush=True)

    atomic_json(
        run_dir / 'reports/training_complete.json',
        {
            'complete': True,
            'method': args.method,
            'seed': args.seed,
            'split': args.split,
            'epochs': epochs,
            'best_epoch': best_epoch,
            'best_val_MAE_cm': best_mae,
            'best_ckpt_sha256': sha256_file(run_dir / 'checkpoints/best.ckpt'),
            'elapsed_s': round(time.time() - t_all, 1),
        },
    )


if __name__ == '__main__':
    main()
