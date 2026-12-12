"""Configuration-driven model factory for ProTrav EF-Elev and RoadBEV raw-logits baselines.

Imports read-only upstream components from /data/lixl/protrav_project/code/abc/src/
without modifying abc/.
"""
import math
from pathlib import Path
import sys

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ABC_ROOT = Path('/data/lixl/protrav_project/code/abc')
EF_ELEV_SRC = ABC_ROOT / 'src/ef_elev'
ROADBEV_SRC = ABC_ROOT / 'src/roadbev'
for _p in (str(EF_ELEV_SRC), str(ROADBEV_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models.efficientnet import efficientnet_feature  # noqa: E402
from models.ele_head import EleCla2D  # noqa: E402
from reo_core import ReoHeightNet, nerf_positional_encoding  # noqa: E402
from sampler import AttnGuidedSampler  # noqa: E402


def _load_efficientnet_b6_backbone(backbone: nn.Module, ckpt_path: str):
    state = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    remapped = {
        k.replace('features.', 'l'): v
        for k, v in state.items()
        if any(k.startswith(f'features.{i}.') for i in range(5))
    }
    missing, unexpected = backbone.load_state_dict(remapped, strict=False)
    assert remapped and not unexpected and all(k.startswith('final_conv.') for k in missing), (
        f'Backbone load mismatch: missing={missing}, unexpected={unexpected}'
    )
    return len(remapped)


def _freeze_backbone_bn(backbone: nn.Module):
    for name, m in backbone.named_modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not name.startswith('final_conv'):
            m.eval()


class ProTravEFElev(nn.Module):
    """Calibration-free monocular BEV elevation model for R550 ROS car (and configurable ROIs)."""

    def __init__(self, cfg: dict, initialize: bool = True):
        super().__init__()
        bev = cfg['bev']
        head = cfg['elevation_head']
        ef = cfg['ef_elev']

        self.num_grids_x, self.num_grids_y, self.num_grids_z = [int(v) for v in bev['num_grids']]
        self.num_classes = int(head['num_bins'])
        self.elev_min_cm = float(head['elev_min_cm'])
        self.cla_res_cm = float(head['cla_res_cm'])
        self.use_afs = bool(ef.get('use_afs', True))

        self.backbone = efficientnet_feature(stereo=False)
        self.height = ReoHeightNet(
            in_channels=64,
            num_grids=(self.num_grids_x, self.num_grids_y, self.num_grids_z),
            num_classes=self.num_classes,
            dim=int(ef['dim']),
            num_heads=int(ef['num_heads']),
            num_layers=int(ef['num_layers']),
            query_chunk=int(ef['query_chunk']),
            pool_size=tuple(int(v) for v in ef['pool_size']),
            attn_grid=tuple(int(v) for v in ef['attn_grid']),
            roi_x=tuple(float(v) for v in bev['roi_x']),
            roi_z=tuple(float(v) for v in bev['roi_z']),
            grid_res=(float(bev['res']), float(bev['res'])),
            num_cams=1,
            grad_ckpt=bool(ef.get('grad_ckpt', False)),
            use_self_attn=bool(ef.get('use_self_attn', True)),
        )
        self.height.aux_depth = None
        self.height.aux_rgb = None

        n_q = self.height.attn_grid[0] * self.height.attn_grid[1]
        assert n_q % self.height.query_chunk == 0, (
            f'N_Q={n_q} must be divisible by query_chunk={self.height.query_chunk}'
        )

        if self.use_afs:
            self.sampler = AttnGuidedSampler(
                dim=int(ef['dim']),
                in_ch=64,
                pool_size=tuple(int(v) for v in ef['pool_size']),
                fine_hw=tuple(int(v) for v in ef['fine_hw']),
                heads=int(ef['sampler_heads']),
                points=int(ef['sampler_points']),
                max_px=int(ef['sampler_max_px']),
            )
        else:
            self.sampler = None

        bin_centers = (
            float(head['elev_max_cm'])
            - 0.5 * self.cla_res_cm
            - torch.arange(self.num_classes, dtype=torch.float32) * self.cla_res_cm
        )
        self.register_buffer('bin_centers', bin_centers, persistent=False)

        self.init_info = {}
        if initialize:
            ckpt_path = cfg['paths']['pretrained_backbone']
            n_loaded = _load_efficientnet_b6_backbone(self.backbone, ckpt_path)
            self.init_info = {'pretrained_backbone': ckpt_path, 'loaded_tensors': n_loaded}

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            _freeze_backbone_bn(self.backbone)
        return self

    def _encode_tokens(self, feature: torch.Tensor):
        enc = self.height.image_encoder
        projected = enc.proj(feature)
        ph, pw = enc.pool_size
        if projected.shape[-2] == 2 * ph and projected.shape[-1] == 2 * pw:
            projected = F.avg_pool2d(projected, kernel_size=2, stride=2)
        else:
            projected = F.adaptive_avg_pool2d(projected, enc.pool_size)

        _, _, height, width = projected.shape
        ys = torch.linspace(-1.0, 1.0, height, device=feature.device, dtype=feature.dtype)
        xs = torch.linspace(-1.0, 1.0, width, device=feature.device, dtype=feature.dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
        coords = torch.stack((grid_x, grid_y), dim=-1).reshape(1, height * width, 2)
        freq = (2.0 ** torch.arange(enc.num_freqs, device=feature.device, dtype=feature.dtype)) * math.pi
        scaled = coords.unsqueeze(-1) * freq
        pos = torch.cat((scaled.sin(), scaled.cos()), dim=-1).reshape(1, height * width, -1)
        tokens = projected.flatten(2).transpose(1, 2)
        tokens = enc.norm(tokens) + enc.pos_proj(pos) + enc.token_pos_embed
        return tokens, pos

    def components(self, image: torch.Tensor, return_ref: bool = False):
        H = self.height
        feature = self.backbone(image)
        b = feature.shape[0]
        tokens, _ = self._encode_tokens(feature)

        nz, nx = H.attn_grid
        coords = H.build_query_grid(b, feature.device, feature.dtype, (nz, nx))
        encoded = nerf_positional_encoding(coords, H.image_encoder.num_freqs, bounds=H.coord_bounds)
        query = H.query_norm(H.query_embed(encoded))
        query = query + H.query_pos_embed[:, : query.shape[1]]

        chunk = H.query_chunk
        n_chunks = query.shape[1] // chunk
        outs = []
        for idx in range(n_chunks):
            s0 = idx * chunk
            piece = query[:, s0 : s0 + chunk]
            for block in H.blocks:
                if H.grad_ckpt and self.training and torch.is_grad_enabled():
                    piece = checkpoint(lambda q, m, bl=block: bl(q, m)[0], piece, tokens, use_reentrant=False)
                else:
                    piece, _ = block(piece, tokens)
            outs.append(piece)
        query = torch.cat(outs, dim=1)

        bev = F.interpolate(
            query.transpose(1, 2).reshape(b, -1, nz, nx),
            size=(H.num_grids_z, H.num_grids_x),
            mode='bilinear',
            align_corners=False,
        )

        ref = None
        if self.sampler is not None:
            cell = bev.flatten(2).transpose(1, 2)
            fine = self.sampler.fine_proj(feature)
            if H.grad_ckpt and self.training and torch.is_grad_enabled():
                add, ref = checkpoint(self.sampler, cell, tokens, fine, use_reentrant=False)
            else:
                add, ref = self.sampler(cell, tokens, fine)
            bev = bev + add.transpose(1, 2).reshape_as(bev)

        logits = H.bev_head(H.bev_refine(bev))
        probs = logits.float().softmax(dim=1)
        prediction = (probs * self.bin_centers.view(1, -1, 1, 1)).sum(dim=1)
        out = {'logits': logits, 'prediction': prediction}
        if return_ref and ref is not None:
            out['ref'] = ref
        return out

    def forward(self, image: torch.Tensor):
        return self.components(image)['prediction']


def load_data1_transfer_weights(model: ProTravEFElev, ckpt_path: str) -> dict:
    """Initialize ProTravEFElev from a data1 EF_Elev checkpoint by adapting head & pos embeddings."""
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = dict(ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt)

    attn_h, attn_w = model.height.attn_grid
    pool_h, pool_w = model.height.image_encoder.pool_size

    q_src = sd['height.query_pos_embed']  # [1, 100*40, D]
    assert q_src.shape[1] == 100 * 40, f'Unexpected data1 query_pos_embed shape: {tuple(q_src.shape)}'
    q_grid = q_src.reshape(1, 100, 40, -1).permute(0, 3, 1, 2).float()
    q_res = F.interpolate(q_grid, size=(attn_h, attn_w), mode='bilinear', align_corners=False)
    sd['height.query_pos_embed'] = q_res.permute(0, 2, 3, 1).reshape(1, attn_h * attn_w, -1).to(q_src.dtype)

    t_src = sd['height.image_encoder.token_pos_embed']  # [1, 66*120, D]
    assert t_src.shape[1] == 66 * 120, f'Unexpected data1 token_pos_embed shape: {tuple(t_src.shape)}'
    t_grid = t_src.reshape(1, 66, 120, -1).permute(0, 3, 1, 2).float()
    t_res = F.interpolate(t_grid, size=(pool_h, pool_w), mode='bilinear', align_corners=False)
    sd['height.image_encoder.token_pos_embed'] = (
        t_res.permute(0, 2, 3, 1).reshape(1, pool_h * pool_w, -1).to(t_src.dtype)
    )

    assert model.num_classes == 80, f'Expected 80 ROS car bins for center-slicing, got {model.num_classes}'
    w_src = sd['height.bev_head.3.weight']
    b_src = sd['height.bev_head.3.bias']
    assert w_src.shape[0] == 100 and b_src.shape[0] == 100, (
        f'Unexpected data1 bev_head shapes: {tuple(w_src.shape)}, {tuple(b_src.shape)}'
    )
    sd['height.bev_head.3.weight'] = w_src[10:90].clone()
    sd['height.bev_head.3.bias'] = b_src[10:90].clone()

    if not model.use_afs:
        sd = {k: v for k, v in sd.items() if not k.startswith('sampler.')}

    model.load_state_dict(sd, strict=True)
    info = {
        'data1_transfer_ckpt': str(ckpt_path),
        'loaded_tensors': len(sd),
        'adapted_keys': [
            'height.query_pos_embed',
            'height.image_encoder.token_pos_embed',
            'height.bev_head.3.weight',
            'height.bev_head.3.bias',
        ],
    }
    model.init_info = info
    return info


class RoadBEVRawLogitsWrapper(nn.Module):
    """Monocular RoadBEV (EleCla2D) baseline returning raw uncollapsed logits in train & eval."""

    def __init__(self, cfg: dict, initialize: bool = True, freeze_pretrained_bn: bool = True):
        super().__init__()
        bev = cfg['bev']
        head = cfg['elevation_head']
        self.num_grids_x, self.num_grids_y, self.num_grids_z = [int(v) for v in bev['num_grids']]
        self.num_classes = int(head['num_bins'])
        self.cla_res_cm = float(head['cla_res_cm'])
        self.freeze_pretrained_bn = bool(freeze_pretrained_bn)

        self.feature_extraction = efficientnet_feature(stereo=False)
        self.ele_head = EleCla2D(
            self.feature_extraction.feat_channel,
            (self.num_grids_x, self.num_grids_y, self.num_grids_z),
            self.num_classes,
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear) and m.bias is not None:
                m.bias.data.zero_()

        bin_centers = (
            float(head['elev_max_cm'])
            - 0.5 * self.cla_res_cm
            - torch.arange(self.num_classes, dtype=torch.float32) * self.cla_res_cm
        )
        self.register_buffer('bin_centers', bin_centers, persistent=False)

        self.init_info = {}
        if initialize:
            ckpt_path = cfg['paths']['pretrained_backbone']
            n_loaded = _load_efficientnet_b6_backbone(self.feature_extraction, ckpt_path)
            self.init_info = {'pretrained_backbone': ckpt_path, 'loaded_tensors': n_loaded}

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.freeze_pretrained_bn:
            _freeze_backbone_bn(self.feature_extraction)
        return self

    def components(self, image: torch.Tensor, proj_index: torch.Tensor, proj_valid: torch.Tensor = None):
        feat = self.feature_extraction(image)
        b, c, _, w = feat.shape
        feat_flat = feat.reshape(b, c, -1)
        linear_indices = proj_index[:, 1, :] * w + proj_index[:, 0, :]
        voxel_feat = feat_flat.gather(dim=2, index=linear_indices.unsqueeze(1).expand(-1, c, -1))
        if proj_valid is not None:
            voxel_feat = voxel_feat * proj_valid.unsqueeze(1).to(voxel_feat.dtype)
        voxel_feat = voxel_feat.reshape(b, c, self.num_grids_z, self.num_grids_x, self.num_grids_y)

        logits = self.ele_head(voxel_feat)
        probs = logits.float().softmax(dim=1)
        prediction = (probs * self.bin_centers.view(1, -1, 1, 1)).sum(dim=1)
        return {'logits': logits, 'prediction': prediction}

    def forward(self, image: torch.Tensor, proj_index: torch.Tensor, proj_valid: torch.Tensor = None):
        return self.components(image, proj_index, proj_valid)['prediction']


class RoadBEVModelLogitsAdapter(nn.Module):
    """Non-invasive wrapper around an existing RoadBEV Elevation model to extract raw logits in eval()."""

    def __init__(self, elevation_model: nn.Module):
        super().__init__()
        self.model = elevation_model
        self.stereo = bool(elevation_model.stereo)
        self.num_grids_x = int(elevation_model.num_grids_x)
        self.num_grids_y = int(elevation_model.num_grids_y)
        self.num_grids_z = int(elevation_model.num_grids_z)
        self.register_buffer('bin_centers', elevation_model.ele_values.detach().float().reshape(-1), persistent=False)

    def components(self, imgs_left: torch.Tensor, proj_index_left: torch.Tensor, *args):
        m = self.model
        features_left = m.feature_extraction(imgs_left)
        b, c, _, w = features_left.shape
        features_left = features_left.reshape(b, c, -1)
        linear_indices = proj_index_left[:, 1, :] * w + proj_index_left[:, 0, :]
        voxel_feat_left = features_left.gather(dim=2, index=linear_indices.unsqueeze(1).expand(-1, c, -1))
        voxel_feat_left = voxel_feat_left.reshape(b, c, self.num_grids_z, self.num_grids_x, self.num_grids_y)

        if self.stereo:
            imgs_right, proj_index_right = args[0], args[1]
            features_right = m.feature_extraction(imgs_right)
            features_right = features_right.reshape(b, c, -1)
            linear_indices_r = proj_index_right[:, 1, :] * w + proj_index_right[:, 0, :]
            voxel_feat_right = features_right.gather(dim=2, index=linear_indices_r.unsqueeze(1).expand(-1, c, -1))
            voxel_feat_right = voxel_feat_right.reshape(b, c, self.num_grids_z, self.num_grids_x, self.num_grids_y)
            voxel_feature = (voxel_feat_left * voxel_feat_right).permute(0, 1, 4, 2, 3)
        else:
            voxel_feature = voxel_feat_left

        logits = m.ele_head(voxel_feature)
        probs = logits.float().softmax(dim=1)
        prediction = (probs * self.bin_centers.view(1, -1, 1, 1)).sum(dim=1)
        return {'logits': logits, 'prediction': prediction}
