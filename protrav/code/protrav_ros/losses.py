"""FP32 losses for R550 ROS car with 80-bin [-20, 20) cm overflow clamping."""
import torch
import torch.nn.functional as F


def build_design_grid(
    roi_x=(-0.90, 0.90),
    roi_z=(1.20, 4.08),
    res: float = 0.03,
    h_bev: int = 96,
    w_bev: int = 60,
    device=None,
    dtype=torch.float32,
):
    """Centered planar design matrix [H_bev, W_bev, 3] with [1, x - mean_x, z - mean_z]."""
    gx = roi_x[0] + (torch.arange(w_bev, device=device, dtype=dtype) + 0.5) * res
    gz = roi_z[1] - (torch.arange(h_bev, device=device, dtype=dtype) + 0.5) * res
    zz, xx = torch.meshgrid(gz, gx, indexing='ij')
    mx = 0.5 * (roi_x[0] + roi_x[1])
    mz = 0.5 * (roi_z[0] + roi_z[1])
    return torch.stack([torch.ones_like(xx), xx - mx, zz - mz], dim=-1)


def deplane(values: torch.Tensor, mask: torch.Tensor, design: torch.Tensor):
    """Subtract each frame's masked least-squares plane."""
    mw = mask.float()
    gram = torch.einsum('bzx,zxi,zxj->bij', mw, design, design)
    rhs = torch.einsum('bzx,bzx,zxi->bi', mw, values.masked_fill(~mask, 0.0), design)
    eye = 1.0e-4 * torch.eye(3, device=values.device, dtype=values.dtype)[None]
    coef = torch.linalg.solve(gram + eye, rhs)
    return values - torch.einsum('bc,zxc->bzx', coef, design)


def ef_elev_overflow_loss(
    logits: torch.Tensor,
    pred_cm: torch.Tensor,
    gt_cm: torch.Tensor,
    bin_idx: torch.Tensor,
    sup_mask: torch.Tensor,
    inrange_mask: torch.Tensor,
    overflow_mask: torch.Tensor,
    design: torch.Tensor,
    hf_cfg: dict,
):
    """Relief-weighted CE (including overflow cells) + grad & deplaned shape (in-range cells only)."""
    with torch.autocast(device_type=logits.device.type, enabled=False):
        logits_f = logits.float()
        pred_f = pred_cm.float()
        gt_f = gt_cm.float()

        assert sup_mask.any(), 'No supervised cells in batch'
        labels = bin_idx[sup_mask].long()
        assert (labels >= 0).all() and (labels < logits_f.shape[1]).all(), 'Invalid bin_idx in sup_mask'

        if inrange_mask.any():
            gres = deplane(gt_f, inrange_mask, design)
        else:
            gres = torch.zeros_like(gt_f)

        rel_thr = float(hf_cfg['relief_threshold_cm'])
        rel_w = float(hf_cfg['relief_weight'])
        beta = float(hf_cfg['beta_cm'])

        high_relief = (gres.abs() > rel_thr) & inrange_mask
        weight = 1.0 + rel_w * (high_relief | (overflow_mask & sup_mask)).float()
        ce_per = F.cross_entropy(logits_f.permute(0, 2, 3, 1)[sup_mask], labels, reduction='none')
        w_sup = weight[sup_mask]
        ce = (ce_per * w_sup).sum() / w_sup.sum().clamp_min(1.0)

        mz = inrange_mask[:, 1:] & inrange_mask[:, :-1]
        mx = inrange_mask[:, :, 1:] & inrange_mask[:, :, :-1]
        grad = torch.tensor(0.0, device=logits.device, dtype=torch.float32)
        if mz.any():
            grad = grad + F.smooth_l1_loss(
                (pred_f[:, 1:] - pred_f[:, :-1])[mz], (gt_f[:, 1:] - gt_f[:, :-1])[mz], beta=beta
            )
        if mx.any():
            grad = grad + F.smooth_l1_loss(
                (pred_f[:, :, 1:] - pred_f[:, :, :-1])[mx], (gt_f[:, :, 1:] - gt_f[:, :, :-1])[mx], beta=beta
            )

        shape = torch.tensor(0.0, device=logits.device, dtype=torch.float32)
        if inrange_mask.any():
            pres = deplane(pred_f, inrange_mask, design)
            shape = F.smooth_l1_loss(pres[inrange_mask], gres[inrange_mask], beta=beta)

        total = ce + float(hf_cfg['grad']) * grad + float(hf_cfg['deplane']) * shape
        stats = {
            'ce_relief': float(ce.detach()),
            'grad': float(grad.detach()),
            'deplane': float(shape.detach()),
        }
        return total, stats


def roadbev_overflow_ce_loss(logits: torch.Tensor, bin_idx: torch.Tensor, sup_mask: torch.Tensor):
    """Standard categorical CE loss including clamped overflow cells for RoadBEV baseline."""
    with torch.autocast(device_type=logits.device.type, enabled=False):
        assert sup_mask.any(), 'No supervised cells in batch'
        labels = bin_idx[sup_mask].long()
        assert (labels >= 0).all() and (labels < logits.shape[1]).all(), 'Invalid bin_idx in sup_mask'
        loss = F.cross_entropy(logits.float().permute(0, 2, 3, 1)[sup_mask], labels, reduction='mean')
        return loss, {'ce': float(loss.detach())}
