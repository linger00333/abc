"""Dataset, geometry projection, and augmentation pipeline for R550 ROS car V12.2 GT."""
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from pathlib import Path as _Path
import sys as _sys

_EF_SRC = str(_Path('/data/lixl/protrav_project/code/abc/src/ef_elev'))
if _EF_SRC not in _sys.path:
    _sys.path.insert(0, _EF_SRC)

from protrav_ros.array_utils import to_torch  # noqa: E402
from geometry import axis_rotation  # noqa: E402


def load_v5_calibration(calib_path: str):
    cal = json.loads(Path(calib_path).read_text(encoding='utf-8'))
    k_raw = np.asarray(cal['K'], dtype=np.float64)
    t_opt_base = np.asarray(cal['T_camera_optical_from_base'], dtype=np.float64)
    return k_raw, t_opt_base


def _project_roscar_voxels_float(
    k_img: np.ndarray,
    t_opt_base: np.ndarray,
    roi_x=(-0.90, 0.90),
    roi_z=(1.20, 4.08),
    res: float = 0.03,
    h_bev: int = 96,
    w_bev: int = 60,
    num_y: int = 40,
    y_range_m: float = 0.20,
    base_c_m: float = 0.178,
    downscale: int = 4,
    delta_cam: np.ndarray = None,
):
    """Compute floating-point feature-map coordinates uv [2, N] and camera depth zc [N]."""
    gx = roi_x[0] + (np.arange(w_bev, dtype=np.float64) + 0.5) * res
    gz = roi_z[1] - (np.arange(h_bev, dtype=np.float64) + 0.5) * res
    grid_z, grid_x = np.meshgrid(gz, gx, indexing='ij')  # (h_bev, w_bev)

    y_res = (2.0 * y_range_m) / float(num_y)
    # y_down = base_c_m - y_range_m + (iy + 0.5)*y_res -> covers [base_c_m - 0.20, base_c_m + 0.20)
    y_vals = base_c_m - y_range_m + (np.arange(num_y, dtype=np.float64) + 0.5) * y_res

    vx = np.repeat(grid_x[:, :, None], num_y, axis=2)
    vz = np.repeat(grid_z[:, :, None], num_y, axis=2)
    vy = np.broadcast_to(y_vals[None, None, :], (h_bev, w_bev, num_y))

    # RoadBEV (x_right, y_down, z_fwd) -> ROS base (X=z_fwd, Y=-x_right, Z=-y_down)
    pts_base = np.stack([vz, -vx, -vy], axis=-1).reshape(-1, 3)  # [N, 3]
    pts_h = np.concatenate([pts_base, np.ones((pts_base.shape[0], 1), dtype=np.float64)], axis=1)

    t_cam = np.asarray(t_opt_base, dtype=np.float64)
    if delta_cam is not None:
        d4 = np.eye(4, dtype=np.float64)
        d4[:3, :3] = np.asarray(delta_cam, dtype=np.float64)
        t_cam = d4 @ t_cam

    cam = (t_cam @ pts_h.T)[:3]  # [3, N]
    k_feat = np.asarray(k_img, dtype=np.float64).copy() / float(downscale)
    k_feat[2, 2] = 1.0
    uvz = k_feat @ cam
    zc = cam[2]
    uv = np.where(zc[None, :] > 1e-6, uvz[:2] / np.where(zc[None, :] > 1e-6, zc[None, :], 1.0), -9999.0)
    return uv, zc


def build_roscar_proj_index(
    k_img: np.ndarray,
    t_opt_base: np.ndarray,
    roi_x=(-0.90, 0.90),
    roi_z=(1.20, 4.08),
    res: float = 0.03,
    h_bev: int = 96,
    w_bev: int = 60,
    num_y: int = 40,
    y_range_m: float = 0.20,
    base_c_m: float = 0.178,
    downscale: int = 4,
    feat_hw=(64, 160),
    delta_cam: np.ndarray = None,
):
    """Build RoadBEV gather indices [2, h_bev*w_bev*num_y] & validity mask on cropped/full feature map.

    Grid order matches Elevation.forward(): (Z, X, Y) flattened, with Z from far->near, X left->right.
    RoadBEV body coords (x_right, y_down, z_fwd) convert to ROS base (z_fwd, -x_right, -y_down).
    """
    uv, zc = _project_roscar_voxels_float(
        k_img=k_img,
        t_opt_base=t_opt_base,
        roi_x=roi_x,
        roi_z=roi_z,
        res=res,
        h_bev=h_bev,
        w_bev=w_bev,
        num_y=num_y,
        y_range_m=y_range_m,
        base_c_m=base_c_m,
        downscale=downscale,
        delta_cam=delta_cam,
    )

    fh, fw = int(feat_hw[0]), int(feat_hw[1])
    u_idx = np.floor(uv[0]).astype(np.int64)
    v_idx = np.floor(uv[1]).astype(np.int64)
    valid = (zc > 0.05) & np.isfinite(uv).all(axis=0) & (u_idx >= 0) & (u_idx < fw) & (v_idx >= 0) & (v_idx < fh)

    u_clamped = np.clip(u_idx, 0, fw - 1)
    v_clamped = np.clip(v_idx, 0, fh - 1)
    proj_index = np.stack([u_clamped, v_clamped], axis=0)  # [2, N]
    return to_torch(proj_index, dtype=torch.long), to_torch(valid, dtype=torch.bool)


def warp_roscar_image_and_vis(
    raw_rgb: np.ndarray,
    k_raw: np.ndarray,
    t_opt_base: np.ndarray,
    t_img_from_anchor: np.ndarray,
    plane_abc: np.ndarray,
    gt_cm: np.ndarray,
    valid_mask: np.ndarray,
    delta_cam: np.ndarray,
    crop_v_min: int = 224,
    roi_x=(-0.90, 0.90),
    roi_z=(1.20, 4.08),
    res: float = 0.03,
):
    """Warp full 480x640 RGB with BORDER_REFLECT_101, crop [crop_v_min:480], and recompute strict vis_mask."""
    raw_h, raw_w = raw_rgb.shape[:2]
    if np.array_equal(delta_cam, np.eye(3)):
        cropped = raw_rgb[crop_v_min:raw_h, :raw_w].copy()
        h_inv = np.eye(3, dtype=np.float64)
    else:
        homography = k_raw @ delta_cam @ np.linalg.inv(k_raw)
        warped = cv2.warpPerspective(
            raw_rgb,
            homography,
            (raw_w, raw_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        cropped = warped[crop_v_min:raw_h, :raw_w].copy()
        h_inv = np.linalg.inv(homography)

    nz, nx = gt_cm.shape
    gx = roi_x[0] + (np.arange(nx, dtype=np.float64) + 0.5) * res
    gz = roi_z[1] - (np.arange(nz, dtype=np.float64) + 0.5) * res
    grid_x, grid_z = np.meshgrid(gx, gz)
    abc = np.asarray(plane_abc, dtype=np.float64)
    nf = float(np.sqrt(abc[0] ** 2 + abc[1] ** 2 + 1.0))
    h_proj = np.where(valid_mask, gt_cm.astype(np.float64), 0.0)
    grid_y = abc[0] * grid_x + abc[1] * grid_z + abc[2] - (h_proj / 100.0) * nf

    # RoadBEV -> ROS base -> camera optical
    pts_base = np.stack([grid_z, -grid_x, -grid_y], axis=-1).reshape(-1, 3)
    pts_h = np.concatenate([pts_base, np.ones((pts_base.shape[0], 1), dtype=np.float64)], axis=1)
    d4 = np.eye(4, dtype=np.float64)
    d4[:3, :3] = delta_cam
    cam = (d4 @ t_opt_base @ t_img_from_anchor @ pts_h.T)[:3]

    zc = cam[2]
    uvz = k_raw @ cam
    safe_z = np.where(zc > 1e-6, zc, 1.0)
    uv = uvz[:2] / safe_z[None, :]
    u = uv[0]
    v = uv[1]
    inside_crop = (zc > 0.05) & np.isfinite(u) & np.isfinite(v) & (u >= 0.0) & (u < raw_w) & (v >= crop_v_min) & (v < raw_h)

    # Strict support: back-project destination (u, v) to source image and require it lies inside [0, raw_w) x [0, raw_h)
    if not np.array_equal(delta_cam, np.eye(3)):
        dest_h = np.stack([u, v, np.ones_like(u)], axis=0)
        src_h = h_inv @ dest_h
        src_z = np.where(np.abs(src_h[2]) > 1e-8, src_h[2], 1.0)
        src_u = src_h[0] / src_z
        src_v = src_h[1] / src_z
        strict_src = (src_u >= 0.0) & (src_u <= raw_w - 1.0) & (src_v >= 0.0) & (src_v <= raw_h - 1.0)
        inside_crop = inside_crop & strict_src

    return cropped, inside_crop.reshape(nz, nx)


def apply_color_jitter(img: np.ndarray, rng: np.random.Generator, prob: float = 0.5, crange=(0.9, 1.1)):
    if rng.random() >= prob:
        return img
    br, ct, sa = rng.uniform(crange[0], crange[1], size=3)
    arr = img.astype(np.float32) * float(br)
    mean = arr.mean(axis=(0, 1), keepdims=True)
    arr = (arr - mean) * float(ct) + mean
    gray = arr @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    arr = gray[..., None] + (arr - gray[..., None]) * float(sa)
    return np.clip(arr, 0.0, 255.0).astype(np.uint8)


class RosCarDataset(Dataset):
    """PyTorch Dataset for V12.2 R550 ROS car elevation estimation & uncertainty evaluation."""

    def __init__(
        self,
        split_csv: str,
        cfg: dict,
        augment: bool = False,
        seed: int = 307,
        crop_v_min: int = None,
        perturb=None,
        fx_override: float = None,
        aug_proj: str = 'static',
    ):
        if aug_proj not in ('static', 'consistent'):
            raise ValueError(f'Unsupported aug_proj={aug_proj}; expected static or consistent')
        self.cfg = cfg
        self.data_root = Path(cfg['paths']['data_root'])
        self.gt_root = Path(cfg['paths']['gt_root'])
        self.augment = bool(augment)
        self.seed = int(seed)
        self.epoch = 0
        self.perturb = perturb  # None, (axis, deg), or ('joint', pitch_deg, roll_deg)
        self.aug_proj = str(aug_proj)

        with open(split_csv, 'r', newline='', encoding='utf-8') as f:
            self.rows = list(csv.DictReader(f))

        self.k_raw, self.t_opt_base = load_v5_calibration(cfg['paths']['calib_path'])
        self.crop_v_min = int(cfg['camera']['crop_v_min'] if crop_v_min is None else crop_v_min)

        raw_h, raw_w = [int(v) for v in cfg['camera']['img_raw_hw']]
        in_h = raw_h - self.crop_v_min
        in_w = raw_w
        assert in_h % 16 == 0 and in_w % 16 == 0, f'Input size {(in_h, in_w)} must be divisible by 16'
        self.feat_hw = (in_h // 4, in_w // 4)

        k_img = self.k_raw.copy()
        if fx_override is not None:
            k_img[0, 0] = float(fx_override)
            k_img[1, 1] = float(fx_override)
        k_img[1, 2] -= float(self.crop_v_min)
        self.k_img = k_img

        bev = cfg['bev']
        head = cfg['elevation_head']
        self._proj_kwargs = {
            'k_img': self.k_img,
            't_opt_base': self.t_opt_base,
            'roi_x': tuple(float(v) for v in bev['roi_x']),
            'roi_z': tuple(float(v) for v in bev['roi_z']),
            'res': float(bev['res']),
            'h_bev': int(bev['H_bev']),
            'w_bev': int(bev['W_bev']),
            'num_y': int(bev['num_y']),
            'y_range_m': float(head['elev_max_cm']) / 100.0,
            'base_c_m': float(bev['base_c_m']),
            'downscale': 4,
            'feat_hw': self.feat_hw,
        }
        self.proj_index, self.proj_valid = build_roscar_proj_index(**self._proj_kwargs)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        sid = row['sample_id']
        with Image.open(self.data_root / row['image']) as im:
            raw_rgb = np.asarray(im.convert('RGB')).copy()

        with np.load(self.gt_root / row['gt_npz'], allow_pickle=False) as d:
            gt_cm = d['gt_cm'].astype(np.float32).copy()
            bin_idx = d['bin_idx'].astype(np.int64).copy()
            valid_mask = d['valid_mask'].astype(bool).copy()
            overflow_mask = d['overflow_mask'].astype(bool).copy()
            plane_abc = d['plane_abc'].astype(np.float64).copy()
            t_img_from_anchor = d['T_img_from_anchor'].astype(np.float64).copy()
            vis_mask_crop = d['vis_mask'].astype(bool).copy()
            vis_mask_full = d['vis_mask_full'].astype(bool).copy()

        delta_cam = np.eye(3, dtype=np.float64)
        proj_index, proj_valid = self.proj_index, self.proj_valid
        if self.perturb is not None:
            if len(self.perturb) == 3 and self.perturb[0] == 'joint':
                _, pitch_deg, roll_deg = self.perturb
                if float(pitch_deg) != 0.0 or float(roll_deg) != 0.0:
                    delta_cam = axis_rotation('roll', float(roll_deg)) @ axis_rotation('pitch', float(pitch_deg))
            else:
                axis, deg = self.perturb
                if float(deg) != 0.0:
                    delta_cam = axis_rotation(axis, float(deg))
            img_in, vis_mask = warp_roscar_image_and_vis(
                raw_rgb,
                self.k_raw,
                self.t_opt_base,
                t_img_from_anchor,
                plane_abc,
                gt_cm,
                valid_mask,
                delta_cam,
                crop_v_min=self.crop_v_min,
            )
            # Test-time attitude perturbations are unknown to the deployed model, so projection stays static.
            assert proj_index is self.proj_index and proj_valid is self.proj_valid
        elif self.augment:
            tr_cfg = self.cfg['train_ef']
            s_hash = int(hashlib.sha256(f'{self.seed}:{self.epoch}:{sid}'.encode()).hexdigest()[:16], 16)
            rng = np.random.default_rng(s_hash)
            if rng.random() < float(tr_cfg['rot_prob']):
                max_d = float(tr_cfg['rot_max_deg'])
                pitch, roll = rng.uniform(-max_d, max_d, size=2)
                delta_cam = axis_rotation('roll', roll) @ axis_rotation('pitch', pitch)
                img_in, vis_mask = warp_roscar_image_and_vis(
                    raw_rgb,
                    self.k_raw,
                    self.t_opt_base,
                    t_img_from_anchor,
                    plane_abc,
                    gt_cm,
                    valid_mask,
                    delta_cam,
                    crop_v_min=self.crop_v_min,
                )
                if self.aug_proj == 'consistent':
                    proj_index, proj_valid = build_roscar_proj_index(delta_cam=delta_cam, **self._proj_kwargs)
            else:
                img_in = raw_rgb[self.crop_v_min :, :].copy()
                vis_mask = vis_mask_crop if self.crop_v_min == 224 else vis_mask_full

            img_in = apply_color_jitter(
                img_in, rng, prob=float(tr_cfg['color_prob']), crange=tuple(tr_cfg['color_range'])
            )
        else:
            img_in = raw_rgb[self.crop_v_min :, :].copy()
            vis_mask = vis_mask_crop if self.crop_v_min == 224 else vis_mask_full

        sup_mask = valid_mask & vis_mask
        inrange_mask = sup_mask & (~overflow_mask)
        image_t = to_torch(img_in, dtype=torch.float32).permute(2, 0, 1) / 127.5 - 1.0

        return {
            'image': image_t,
            'gt_cm': to_torch(gt_cm, dtype=torch.float32),
            'bin_idx': to_torch(bin_idx, dtype=torch.long),
            'sup_mask': to_torch(sup_mask, dtype=torch.bool),
            'inrange_mask': to_torch(inrange_mask, dtype=torch.bool),
            'overflow_mask': to_torch(overflow_mask, dtype=torch.bool),
            'proj_index': proj_index,
            'proj_valid': proj_valid,
            'sample_id': sid,
            'rec_short': row['rec_short'],
        }
