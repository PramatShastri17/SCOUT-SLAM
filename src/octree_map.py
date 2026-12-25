import math
import os
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from plyfile import PlyData, PlyElement

from thirdparty.gaussian_splatting.utils.general_utils import (
    build_scaling_rotation,
    quaternion_multiply,
    rotation_matrix_to_quaternion,
    strip_symmetric,
)
from thirdparty.gaussian_splatting.utils.graphics_utils import getWorld2View2
from thirdparty.gaussian_splatting.utils.sh_utils import RGB2SH
from thirdparty.gaussian_splatting.utils.system_utils import mkdir_p


_KEY_OFFSET = 1 << 18
_KEY_MAX_COORD = (1 << 19) - 1


def _safe_rotmat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """Convert [B, 3, 3] rotation matrices to unit [B, 4] (w, x, y, z) quaternions."""
    q = rotation_matrix_to_quaternion(R)
    norms = q.norm(dim=-1)
    degen = norms < 1e-4
    if degen.any():
        # Shepperd fallback for exact 180-deg rotations where R is symmetric and sign(0) == 0
        Rd = R[degen]
        diag = torch.stack([Rd[:, 0, 0], Rd[:, 1, 1], Rd[:, 2, 2]], dim=-1)
        dom = diag.argmax(dim=-1)
        qd = torch.zeros((Rd.shape[0], 4), dtype=R.dtype, device=R.device)
        m0, m1, m2 = (dom == 0), (dom == 1), (dom == 2)
        if m0.any():
            s = torch.sqrt(torch.clamp(1.0 + Rd[m0, 0, 0] - Rd[m0, 1, 1] - Rd[m0, 2, 2], min=1e-8)) * 2.0
            qd[m0, 0] = (Rd[m0, 2, 1] - Rd[m0, 1, 2]) / s
            qd[m0, 1] = 0.25 * s
            qd[m0, 2] = (Rd[m0, 0, 1] + Rd[m0, 1, 0]) / s
            qd[m0, 3] = (Rd[m0, 0, 2] + Rd[m0, 2, 0]) / s
        if m1.any():
            s = torch.sqrt(torch.clamp(1.0 + Rd[m1, 1, 1] - Rd[m1, 0, 0] - Rd[m1, 2, 2], min=1e-8)) * 2.0
            qd[m1, 0] = (Rd[m1, 0, 2] - Rd[m1, 2, 0]) / s
            qd[m1, 1] = (Rd[m1, 0, 1] + Rd[m1, 1, 0]) / s
            qd[m1, 2] = 0.25 * s
            qd[m1, 3] = (Rd[m1, 1, 2] + Rd[m1, 2, 1]) / s
        if m2.any():
            s = torch.sqrt(torch.clamp(1.0 + Rd[m2, 2, 2] - Rd[m2, 0, 0] - Rd[m2, 1, 1], min=1e-8)) * 2.0
            qd[m2, 0] = (Rd[m2, 1, 0] - Rd[m2, 0, 1]) / s
            qd[m2, 1] = (Rd[m2, 0, 2] + Rd[m2, 2, 0]) / s
            qd[m2, 2] = (Rd[m2, 1, 2] + Rd[m2, 2, 1]) / s
            qd[m2, 3] = 0.25 * s
        q[degen] = qd
    return F.normalize(q, p=2, dim=-1, eps=1e-6)


def _quat_to_normal(q: torch.Tensor) -> torch.Tensor:
    """Map unit [..., 4] (w, x, y, z) quaternions to surfel world normals R(q) @ [0, 0, -1]^T."""
    q_u = F.normalize(q, p=2, dim=-1, eps=1e-6)
    w, x, y, z = q_u[..., 0], q_u[..., 1], q_u[..., 2], q_u[..., 3]
    nx = -2.0 * (x * z + w * y)
    ny = -2.0 * (y * z - w * x)
    nz = -1.0 + 2.0 * (x * x + y * y)
    return F.normalize(torch.stack([nx, ny, nz], dim=-1), p=2, dim=-1, eps=1e-6)


class OctreeFeatureMap:
    """Unbounded Multi-Resolution 3D Feature & Free-Space Sparse Octree + S^2 Sky Shell."""

    def __init__(self, config: dict, device: Union[str, torch.device] = "cuda:0"):
        self.config = config or {}
        self.device = torch.device(device)

        oct_cfg = self.config.get("mapping", {}).get("octree_params", {})
        self.base_voxel_size = float(oct_cfg.get("base_voxel_size", 0.02))
        self.num_levels = min(int(oct_cfg.get("num_levels", 9)), 16)
        self.feat_dim = max(3, int(oct_cfg.get("feat_dim", 32)))
        self.dynamic_coarsen = bool(oct_cfg.get("dynamic_coarsen", True))
        self.coarsen_every_n_kfs = max(1, int(oct_cfg.get("coarsen_every_n_kfs", 4)))
        self.coarsen_min_kf_age = max(1, int(oct_cfg.get("coarsen_min_kf_age", 12)))
        self.coarsen_min_siblings = max(2, int(oct_cfg.get("coarsen_min_siblings", 3)))
        self.far_depth = float(oct_cfg.get("far_depth", 80.0))
        self.insert_thresh = float(oct_cfg.get("insert_thresh", 0.25))
        self.hit_log_odds = float(oct_cfg.get("hit_log_odds", 0.80))
        self.min_log_odds = float(oct_cfg.get("min_log_odds", -4.0))
        self.max_log_odds = float(oct_cfg.get("max_log_odds", 4.0))
        self.pixel_stride = max(1, int(oct_cfg.get("pixel_stride", 1)))
        self.rgb_lr = float(oct_cfg.get("rgb_lr", 0.005))
        self.xyz_lr = float(oct_cfg.get("xyz_lr", 0.00015))
        self.scale_lr = float(oct_cfg.get("scale_lr", 0.0015))
        self.rot_lr = float(oct_cfg.get("rot_lr", 0.001))
        self.opacity_lr = float(oct_cfg.get("opacity_lr", 0.05))

        self.active_sh_degree = 0
        self.max_sh_degree = 0
        self.sky_H = 180
        self.sky_W = 360

        self.pca_mean: Optional[torch.Tensor] = None
        self.pca_proj: Optional[torch.Tensor] = None
        self.pca_vis_min: Optional[torch.Tensor] = None
        self.pca_vis_max: Optional[torch.Tensor] = None
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.kf_c2w: Dict[int, torch.Tensor] = {}
        self.reset()

    @torch.no_grad()
    def reset(self) -> None:
        self.keys = torch.empty((0,), dtype=torch.int64, device=self.device)
        self._xyz = torch.empty((0, 3), dtype=torch.float32, device=self.device)
        self._rotation = torch.empty((0, 4), dtype=torch.float32, device=self.device)
        self._scaling = torch.empty((0, 3), dtype=torch.float32, device=self.device)
        self.log_odds = torch.empty((0, 1), dtype=torch.float32, device=self.device)
        self._features_dc = nn.Parameter(
            torch.empty((0, 1, 3), dtype=torch.float32, device=self.device), requires_grad=True
        )
        self._features_rest = torch.empty((0, 0, 3), dtype=torch.float32, device=self.device)
        self.feat_16 = torch.empty((0, self.feat_dim), dtype=torch.float32, device=self.device)
        self.weight_sum = torch.empty((0, 1), dtype=torch.float32, device=self.device)
        self.anchor_kf_id = torch.empty((0,), dtype=torch.int32, device=self.device)
        self.anchor_level = torch.empty((0,), dtype=torch.int64, device=self.device)
        self.pos_local = torch.empty((0, 3), dtype=torch.float32, device=self.device)
        self.rot_local = torch.empty((0, 4), dtype=torch.float32, device=self.device)
        self.n_obs = torch.empty((0,), dtype=torch.int32, device=self.device)

        self.sky_feat = torch.zeros((self.feat_dim, self.sky_H, self.sky_W), dtype=torch.float32, device=self.device)
        self.sky_rgb = torch.zeros((3, self.sky_H, self.sky_W), dtype=torch.float32, device=self.device)
        self.sky_weight = torch.zeros((1, self.sky_H, self.sky_W), dtype=torch.float32, device=self.device)

        self.pca_mean = None
        self.pca_proj = None
        self.pca_vis_min = None
        self.pca_vis_max = None
        self.optimizer = None
        self.kf_c2w = {}

    # ── GaussianModel / GUI / Eval Compatibility Properties ──

    @property
    def get_xyz(self) -> torch.Tensor:
        return self._xyz

    @property
    def get_rotation(self) -> torch.Tensor:
        return F.normalize(self._rotation, p=2, dim=-1, eps=1e-6)

    @property
    def get_scaling(self) -> torch.Tensor:
        return torch.exp(self._scaling)

    @property
    def get_opacity(self) -> torch.Tensor:
        return torch.sigmoid(self.log_odds)

    @property
    def _opacity(self) -> torch.Tensor:
        return self.log_odds

    @property
    def get_features(self) -> torch.Tensor:
        return self._features_dc

    @property
    def unique_kfIDs(self) -> torch.Tensor:
        return self.anchor_kf_id

    def get_covariance(self, scaling_modifier: float = 1.0) -> torch.Tensor:
        L = build_scaling_rotation(scaling_modifier * self.get_scaling, self.get_rotation)
        return strip_symmetric(L @ L.transpose(1, 2))

    def step_optimizer(self) -> None:
        if self.optimizer is not None:
            self.optimizer.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=set_to_none)

    def _refresh_optimizer(self, f_dc_data: Optional[torch.Tensor] = None) -> None:
        if f_dc_data is None:
            f_dc_data = self._features_dc.detach()
        m = self._xyz.shape[0]
        self._features_rest = torch.empty((m, 0, 3), dtype=torch.float32, device=self.device)
        self._xyz = nn.Parameter(self._xyz.detach().contiguous().requires_grad_(True))
        self._rotation = nn.Parameter(self._rotation.detach().contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(self._scaling.detach().contiguous().requires_grad_(True))
        self.log_odds = nn.Parameter(self.log_odds.detach().contiguous().requires_grad_(True))
        self._features_dc = nn.Parameter(f_dc_data.detach().contiguous().requires_grad_(True))
        if m > 0:
            self.optimizer = torch.optim.Adam(
                [
                    {"params": [self._xyz], "lr": self.xyz_lr, "name": "xyz"},
                    {"params": [self._features_dc], "lr": self.rgb_lr, "name": "f_dc"},
                    {"params": [self.log_odds], "lr": self.opacity_lr, "name": "opacity"},
                    {"params": [self._scaling], "lr": self.scale_lr, "name": "scaling"},
                    {"params": [self._rotation], "lr": self.rot_lr, "name": "rotation"},
                ]
            )
        else:
            self.optimizer = None

    def update_learning_rate(self, progress: float) -> None:
        """Smooth exponential LR decay across final_refine (progress in [0.0, 1.0])."""
        if self.optimizer is None:
            return
        p = min(max(float(progress), 0.0), 1.0)
        lr_table = {
            "xyz": self.xyz_lr * (0.01 ** p),
            "f_dc": self.rgb_lr * (0.10 ** p),
            "opacity": self.opacity_lr * (0.20 ** p),
            "scaling": self.scale_lr * (0.20 ** p),
            "rotation": self.rot_lr * (0.20 ** p),
        }
        for group in self.optimizer.param_groups:
            name = group.get("name", "")
            if name in lr_table:
                group["lr"] = lr_table[name]

    @torch.no_grad()
    def clamp_params(
        self,
        xyz_anchor: Optional[torch.Tensor] = None,
        refine_mode: bool = False,
    ) -> None:
        if self._xyz.shape[0] == 0:
            return
        self.log_odds.data.clamp_(self.min_log_odds, self.max_log_odds)
        delta_v = self.base_voxel_size * torch.pow(2.0, self.anchor_level.float()).unsqueeze(-1)
        # Keep tangent axes (s_x, s_y) able to shrink onto fine edges/corners while keeping
        # the surfel normal axis (s_z) strictly flat (also 2DGS-compatible, where s_xy are tangent).
        min_xy_mult = 0.10 if refine_mode else 0.12
        min_xy = torch.log(torch.clamp(min_xy_mult * delta_v, min=1e-5))
        max_xy = torch.log(torch.clamp(1.50 * delta_v, min=1e-4))
        min_z = torch.log(torch.clamp(0.05 * delta_v, min=1e-5))
        max_z = torch.log(torch.clamp(0.25 * delta_v, min=1e-4))
        self._scaling.data[:, :2].clamp_(min=min_xy, max=max_xy)
        self._scaling.data[:, 2:3].clamp_(min=min_z, max=max_z)
        if xyz_anchor is not None and xyz_anchor.shape == self._xyz.shape:
            max_disp = 1.50 * delta_v
            self._xyz.data.copy_(torch.clamp(self._xyz.data, xyz_anchor - max_disp, xyz_anchor + max_disp))

    @torch.no_grad()
    def prune_low_opacity(self, min_logit: float = -2.2) -> int:
        """Prune transient ghosts whose opacity was driven near zero by multi-view photometric optimization."""
        if self._xyz.shape[0] == 0:
            return 0
        dead = self.log_odds.detach().squeeze(-1) < float(min_logit)
        n_pruned = int(dead.sum().item())
        if n_pruned > 0 and n_pruned < self._xyz.shape[0]:
            fdc = self._filter_anchors(~dead)
            self._refresh_optimizer(fdc)
        return n_pruned

    @torch.no_grad()
    def sync_local_from_world(self) -> None:
        """Write micro-polished world _xyz and _rotation back into keyframe-local coordinates."""
        if self._xyz.shape[0] == 0 or len(self.kf_c2w) == 0:
            return
        max_id = max(int(self.anchor_kf_id.max().item()), max(self.kf_c2w.keys(), default=0)) + 1
        c2w_table = torch.eye(4, dtype=torch.float32, device=self.device).unsqueeze(0).repeat(max_id, 1, 1)
        for k, v in self.kf_c2w.items():
            if 0 <= k < max_id:
                c2w_table[k] = v
        kf_ids = self.anchor_kf_id.long()
        R_c2w = c2w_table[kf_ids, :3, :3]
        t_c2w = c2w_table[kf_ids, :3, 3]
        R_w2c = R_c2w.transpose(1, 2)
        self.pos_local = torch.bmm(R_w2c, (self._xyz.detach() - t_c2w).unsqueeze(-1)).squeeze(-1)
        q_w2c = _safe_rotmat_to_quat(R_w2c)
        self.rot_local = F.normalize(
            quaternion_multiply(q_w2c, self.get_rotation.detach()), p=2, dim=-1, eps=1e-6
        )

    # ── Frozen Mean-Centered 384 -> feat_dim Orthonormal PCA ──

    @torch.no_grad()
    def fit_pca(self, dino_feats: torch.Tensor) -> None:
        in_dim = dino_feats.shape[-1]
        d = self.feat_dim
        samples = dino_feats.reshape(-1, in_dim).to(device=self.device, dtype=torch.float32)
        valid = samples.norm(dim=-1) > 1e-6
        if valid.sum() >= d:
            samples = samples[valid]
        samples = F.normalize(samples, p=2, dim=-1, eps=1e-6)
        if samples.shape[0] > 20000:
            perm = torch.randperm(samples.shape[0], device=self.device)[:20000]
            samples = samples[perm]
        self.pca_mean = samples.mean(dim=0, keepdim=True).detach().contiguous()
        centered = samples - self.pca_mean
        if centered.shape[0] < d:
            q_mat, _ = torch.linalg.qr(torch.randn(in_dim, d, device=self.device, dtype=torch.float32))
            self.pca_proj = q_mat[:, :d].contiguous()
            return
        _, _, V = torch.pca_lowrank(centered.float(), q=d, center=False)
        self.pca_proj = V[:, :d].detach().contiguous().to(self.device)
        proj_vis = F.normalize(centered.float() @ self.pca_proj, p=2, dim=-1, eps=1e-6)[:, :3]
        q_lo = torch.quantile(proj_vis, 0.02, dim=0)
        q_hi = torch.quantile(proj_vis, 0.98, dim=0)
        span = torch.clamp(q_hi - q_lo, min=0.1)
        self.pca_vis_min = q_lo.detach().contiguous()
        self.pca_vis_max = (q_lo + span).detach().contiguous()

    @torch.no_grad()
    def feature_to_rgb(self, feat: torch.Tensor, channel_dim: int = -1) -> torch.Tensor:
        """Map top-3 PCA feature channels to temporally-consistent RGB in [0, 1]."""
        if channel_dim == 0:
            pc3 = feat[:3]
            view_shape = (3, 1, 1)
        else:
            pc3 = feat[..., :3]
            view_shape = (1,) * (pc3.ndim - 1) + (3,)
        if self.pca_vis_min is not None and self.pca_vis_max is not None:
            lo = self.pca_vis_min.to(device=pc3.device, dtype=pc3.dtype).view(*view_shape)
            hi = self.pca_vis_max.to(device=pc3.device, dtype=pc3.dtype).view(*view_shape)
        else:
            lo = -0.45
            hi = 0.45
        return torch.clamp((pc3 - lo) / (hi - lo + 1e-6), 0.0, 1.0)

    @torch.no_grad()
    def project_features(self, dino_feat: torch.Tensor) -> torch.Tensor:
        x = F.normalize(dino_feat.to(device=self.device, dtype=torch.float32), p=2, dim=-1, eps=1e-6)
        if self.pca_mean is not None:
            x = x - self.pca_mean
        d = self.feat_dim
        if self.pca_proj is None:
            q_mat, _ = torch.linalg.qr(torch.randn(x.shape[-1], d, device=self.device, dtype=torch.float32))
            self.pca_proj = q_mat[:, :d].contiguous()
        proj = x @ self.pca_proj
        return F.normalize(proj, p=2, dim=-1, eps=1e-6)

    # ── 64-bit Multi-Resolution Octree Key Packing & Tensor Maintenance ──

    def _encode_keys(self, xyz: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        lvl = torch.clamp(level.to(torch.int64), 0, self.num_levels - 1)
        voxel_size = self.base_voxel_size * torch.pow(2.0, lvl.float()).unsqueeze(-1)
        coords_f = torch.floor(xyz / voxel_size) + float(_KEY_OFFSET)
        coords = torch.clamp(coords_f, 0.0, float(_KEY_MAX_COORD)).to(torch.int64)
        return (lvl << 57) | (coords[:, 0] << 38) | (coords[:, 1] << 19) | coords[:, 2]

    def _filter_anchors(self, keep: torch.Tensor, f_dc_data: Optional[torch.Tensor] = None) -> torch.Tensor:
        fdc = (f_dc_data if f_dc_data is not None else self._features_dc.detach())[keep]
        self.keys = self.keys[keep]
        self._xyz = self._xyz.detach()[keep]
        self._rotation = self._rotation.detach()[keep]
        self._scaling = self._scaling.detach()[keep]
        self.log_odds = self.log_odds.detach()[keep]
        self.feat_16 = self.feat_16[keep]
        self.weight_sum = self.weight_sum[keep]
        self.anchor_kf_id = self.anchor_kf_id[keep]
        self.anchor_level = self.anchor_level[keep]
        self.pos_local = self.pos_local[keep]
        self.rot_local = self.rot_local[keep]
        self.n_obs = self.n_obs[keep]
        return fdc

    @torch.no_grad()
    def prune_points(self, mask: torch.Tensor) -> None:
        if self._xyz.shape[0] == 0 or mask.numel() == 0:
            return
        keep = ~mask.to(device=self.device, dtype=torch.bool)
        fdc = self._filter_anchors(keep)
        self._refresh_optimizer(fdc)

    # ── S^2 Equirectangular Sky Shell ──

    @torch.no_grad()
    def query_sky(self, viewpoint) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        H = int(viewpoint.image_height)
        W = int(viewpoint.image_width)
        v, u = torch.meshgrid(
            torch.arange(H, device=self.device, dtype=torch.float32),
            torch.arange(W, device=self.device, dtype=torch.float32),
            indexing="ij",
        )
        dirs_cam = F.normalize(
            torch.stack([(u - viewpoint.cx) / viewpoint.fx, (v - viewpoint.cy) / viewpoint.fy, torch.ones_like(u)], dim=-1),
            p=2,
            dim=-1,
            eps=1e-6,
        )
        # In MonoGS/WildGS Camera, getWorld2View2(R, T) puts R directly into W2C[:3,:3], so R_c2w = W2C[:3,:3]^T.
        w2c = getWorld2View2(viewpoint.R, viewpoint.T).to(device=self.device, dtype=torch.float32)
        R_c2w = w2c[:3, :3].transpose(0, 1)
        d_w = F.normalize(dirs_cam @ R_c2w.transpose(0, 1), p=2, dim=-1, eps=1e-6)

        lon = torch.atan2(d_w[..., 0], d_w[..., 2]) / math.pi
        lat = torch.asin(torch.clamp(d_w[..., 1], -1.0, 1.0)) / (0.5 * math.pi)
        grid = torch.stack([lon, lat], dim=-1).unsqueeze(0)  # [1, H, W, 2]

        sky_op_bin = (self.sky_weight > 0.05).float()
        sky_stack = torch.cat([self.sky_feat, self.sky_rgb, sky_op_bin], dim=0).unsqueeze(0)
        sampled = F.grid_sample(
            sky_stack, grid, mode="bilinear", padding_mode="border", align_corners=False
        ).squeeze(0)
        d = self.feat_dim
        return sampled[:d], sampled[d : d + 3], sampled[d + 3 : d + 4]

    # ── Bayesian Fusion & Free-Space Carving ──

    @torch.no_grad()
    def _retire_subdivided_parents(self, f_dc_work: torch.Tensor) -> torch.Tensor:
        """Retire coarse ancestor cells once >=75% of their surface area is populated by finer children."""
        if self.keys.shape[0] <= 1:
            return f_dc_work
        for dL, min_children in ((1, 3), (2, 12)):
            if self.keys.shape[0] <= 1:
                break
            fine_mask = self.anchor_level < (self.num_levels - dL)
            if not fine_mask.any():
                continue
            anc_keys = self._encode_keys(
                self._xyz.detach()[fine_mask], self.anchor_level[fine_mask] + dL
            )
            uniq_anc, cnt_anc = torch.unique(anc_keys, sorted=True, return_counts=True)
            covered_anc = uniq_anc[cnt_anc >= min_children]
            if covered_anc.numel() == 0:
                continue
            M_cur = self.keys.shape[0]
            idx = torch.searchsorted(self.keys, covered_anc)
            idx_c = torch.clamp(idx, 0, M_cur - 1)
            hit = (idx < M_cur) & (self.keys[idx_c] == covered_anc)
            if hit.any():
                keep = torch.ones(M_cur, dtype=torch.bool, device=self.device)
                keep[idx_c[hit]] = False
                f_dc_work = self._filter_anchors(keep, f_dc_work)
        return f_dc_work

    @torch.no_grad()
    def _coarsen_far_octree(
        self,
        t_c2w: torch.Tensor,
        focal: float,
        kf_id: int,
        f_dc_work: torch.Tensor,
    ) -> torch.Tensor:
        """Merge distant fine sibling leaves (>=3 siblings in a 2x2x2 parent cell) into their L+1 octree parent."""
        if self.keys.shape[0] < self.coarsen_min_siblings:
            return f_dc_work

        dist = torch.norm(self._xyz.detach() - t_c2w.unsqueeze(0), dim=-1)
        desired_lvl = torch.clamp(
            torch.floor(
                torch.log2(torch.clamp(1.1 * (dist / focal) / self.base_voxel_size, min=1e-6))
            ).to(torch.int64),
            0,
            self.num_levels - 1,
        )
        kf_age = int(kf_id) - self.anchor_kf_id.to(torch.int64)
        cand_mask = (
            (kf_age >= self.coarsen_min_kf_age)
            & (self.anchor_level < desired_lvl)
            & (self.anchor_level < (self.num_levels - 1))
        )
        if not cand_mask.any():
            return f_dc_work

        cand_idx = torch.where(cand_mask)[0]
        p_keys = self._encode_keys(self._xyz.detach()[cand_idx], self.anchor_level[cand_idx] + 1)
        uniq_p, inv_p, cnt_p = torch.unique(p_keys, sorted=True, return_inverse=True, return_counts=True)

        # Preserve sharp corners & fine 3D edges: only coarsen sibling groups that are nearly coplanar
        cand_normals = _quat_to_normal(self.get_rotation.detach()[cand_idx])
        cand_w = self.weight_sum[cand_idx].clamp_min(1e-4)
        n_grp = uniq_p.shape[0]
        n_sum = torch.zeros((n_grp, 3), dtype=torch.float32, device=self.device).index_add_(
            0, inv_p, cand_normals * cand_w
        )
        w_sum = torch.zeros((n_grp, 1), dtype=torch.float32, device=self.device).index_add_(
            0, inv_p, cand_w
        )
        coherence = n_sum.norm(dim=-1) / w_sum.squeeze(-1).clamp_min(1e-6)
        merge_grp = (cnt_p >= self.coarsen_min_siblings) & (coherence >= 0.92)
        if not merge_grp.any():
            return f_dc_work

        in_merge = merge_grp[inv_p]
        m_idx = cand_idx[in_merge]
        m_pkeys = p_keys[in_merge]

        # Sort merged candidates by descending weight, then stable-sort by parent key to pick group representatives
        w_m_all = self.weight_sum[m_idx].squeeze(-1)
        w_ord = torch.argsort(w_m_all, descending=True)
        k_ord = torch.argsort(m_pkeys[w_ord], stable=True)
        ord_m = w_ord[k_ord]
        m_idx = m_idx[ord_m]
        m_pkeys = m_pkeys[ord_m]

        uniq_m, inv_m = torch.unique_consecutive(m_pkeys, return_inverse=True)
        G = uniq_m.shape[0]
        is_first = torch.ones(m_pkeys.shape[0], dtype=torch.bool, device=self.device)
        if m_pkeys.shape[0] > 1:
            is_first[1:] = m_pkeys[1:] != m_pkeys[:-1]
        rep_local = torch.where(is_first)[0]
        rep_global = m_idx[rep_local]

        w = self.weight_sum[m_idx]
        W_g = torch.zeros((G, 1), dtype=torch.float32, device=self.device).index_add_(0, inv_m, w)
        W_safe = W_g.clamp_min(1e-6)

        xyz_g = (
            torch.zeros((G, 3), dtype=torch.float32, device=self.device).index_add_(
                0, inv_m, self._xyz.detach()[m_idx] * w
            )
            / W_safe
        )
        rot_all = self.get_rotation.detach()
        rot_m = rot_all[m_idx]
        rot_rep = rot_all[rep_global]
        sign = torch.where((rot_m * rot_rep[inv_m]).sum(dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
        rot_g = F.normalize(
            torch.zeros((G, 4), dtype=torch.float32, device=self.device).index_add_(
                0, inv_m, rot_m * sign * w
            ),
            p=2,
            dim=-1,
            eps=1e-6,
        )

        lvl_g = uniq_m >> 57
        delta_g = self.base_voxel_size * torch.pow(2.0, lvl_g.float()).unsqueeze(-1)
        scale_g = torch.log(
            torch.clamp(torch.cat([1.15 * delta_g, 1.15 * delta_g, 0.15 * delta_g], dim=-1), min=1e-6)
        )
        lo_g = torch.clamp(
            torch.zeros((G, 1), dtype=torch.float32, device=self.device).index_add_(
                0, inv_m, self.log_odds.detach()[m_idx] * w
            )
            / W_safe,
            self.min_log_odds,
            self.max_log_odds,
        )
        fdc_g = (
            torch.zeros((G, 3), dtype=torch.float32, device=self.device).index_add_(
                0, inv_m, f_dc_work[m_idx].squeeze(1) * w
            )
            / W_safe
        ).unsqueeze(1)
        feat_g = F.normalize(
            torch.zeros((G, self.feat_dim), dtype=torch.float32, device=self.device).index_add_(
                0, inv_m, self.feat_16[m_idx] * w
            ),
            p=2,
            dim=-1,
            eps=1e-6,
        )
        nobs_g = torch.zeros((G,), dtype=torch.int32, device=self.device).index_add_(
            0, inv_m, self.n_obs[m_idx]
        )
        kfid_g = self.anchor_kf_id[rep_global]
        pos_loc_g = self.pos_local[rep_global]
        rot_loc_g = self.rot_local[rep_global]

        # Remove merged fine children
        keep = torch.ones(self.keys.shape[0], dtype=torch.bool, device=self.device)
        keep[m_idx] = False
        f_dc_work = self._filter_anchors(keep, f_dc_work)

        # Fold into any already-existing parent cells, and insert new parent cells
        M_rem = self.keys.shape[0]
        if M_rem > 0:
            idx = torch.searchsorted(self.keys, uniq_m)
            idx_c = torch.clamp(idx, 0, M_rem - 1)
            exists = (idx < M_rem) & (self.keys[idx_c] == uniq_m)
        else:
            idx_c = torch.empty((0,), dtype=torch.int64, device=self.device)
            exists = torch.zeros(G, dtype=torch.bool, device=self.device)

        if exists.any():
            dst = idx_c[exists]
            W_old = self.weight_sum[dst]
            W_add = W_g[exists]
            W_tot = (W_old + W_add).clamp_min(1e-6)
            xyz_work = self._xyz.detach().clone()
            xyz_work[dst] = (W_old * xyz_work[dst] + W_add * xyz_g[exists]) / W_tot
            self._xyz = xyz_work
            lo_work = self.log_odds.detach().clone()
            lo_work[dst] = torch.clamp(
                (W_old * lo_work[dst] + W_add * lo_g[exists]) / W_tot,
                self.min_log_odds,
                self.max_log_odds,
            )
            self.log_odds = lo_work
            f_dc_work[dst] = (
                W_old.unsqueeze(-1) * f_dc_work[dst] + W_add.unsqueeze(-1) * fdc_g[exists]
            ) / W_tot.unsqueeze(-1)
            self.feat_16[dst] = F.normalize(
                W_old * self.feat_16[dst] + W_add * feat_g[exists], p=2, dim=-1, eps=1e-6
            )
            self.weight_sum[dst] = torch.clamp(W_tot, max=20.0)
            self.n_obs[dst] = self.n_obs[dst] + nobs_g[exists]

        new_p = ~exists
        if new_p.any():
            self.keys = torch.cat([self.keys, uniq_m[new_p]], dim=0)
            self._xyz = torch.cat([self._xyz.detach(), xyz_g[new_p]], dim=0)
            self._rotation = torch.cat([self._rotation.detach(), rot_g[new_p]], dim=0)
            self._scaling = torch.cat([self._scaling.detach(), scale_g[new_p]], dim=0)
            self.log_odds = torch.cat([self.log_odds.detach(), lo_g[new_p]], dim=0)
            f_dc_work = torch.cat([f_dc_work, fdc_g[new_p]], dim=0)
            self.feat_16 = torch.cat([self.feat_16, feat_g[new_p]], dim=0)
            self.weight_sum = torch.cat([self.weight_sum, torch.clamp(W_g[new_p], max=20.0)], dim=0)
            self.anchor_kf_id = torch.cat([self.anchor_kf_id, kfid_g[new_p]], dim=0)
            self.anchor_level = torch.cat([self.anchor_level, lvl_g[new_p]], dim=0)
            self.pos_local = torch.cat([self.pos_local, pos_loc_g[new_p]], dim=0)
            self.rot_local = torch.cat([self.rot_local, rot_loc_g[new_p]], dim=0)
            self.n_obs = torch.cat([self.n_obs, nobs_g[new_p]], dim=0)

            order = torch.argsort(self.keys)
            f_dc_work = self._filter_anchors(order, f_dc_work)

        return f_dc_work

    @torch.no_grad()
    def fuse_keyframe(
        self,
        viewpoint,
        kf_id: int,
        c2w: torch.Tensor,
        w_static: torch.Tensor,
        feat_16_hwc: torch.Tensor,
        allow_coarsen: bool = True,
        init_mode: bool = False,
    ) -> int:
        H = int(viewpoint.image_height)
        W = int(viewpoint.image_width)
        c2w = c2w.to(device=self.device, dtype=torch.float32)
        self.kf_c2w[int(kf_id)] = c2w.detach().clone()

        depth = torch.as_tensor(viewpoint.depth, dtype=torch.float32, device=self.device)
        if depth.dim() == 3:
            depth = depth.squeeze(0)
        if depth.shape != (H, W):
            depth = F.interpolate(depth.unsqueeze(0).unsqueeze(0), size=(H, W), mode="nearest").squeeze(0).squeeze(0)

        w_map = torch.as_tensor(w_static, dtype=torch.float32, device=self.device)
        if w_map.dim() == 3:
            w_map = w_map.squeeze(0)
        if w_map.shape != (H, W):
            w_map = F.interpolate(
                w_map.unsqueeze(0).unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False
            ).squeeze(0).squeeze(0)
        w_map = torch.clamp(w_map, 0.0, 1.0)

        feat_in = feat_16_hwc.to(device=self.device, dtype=torch.float32)
        if feat_in.shape[-1] == self.feat_dim:
            feat_in = feat_in.permute(2, 0, 1)
        feat_16_chw = F.interpolate(
            feat_in.unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False
        ).squeeze(0)
        feat_16_chw = F.normalize(feat_16_chw, p=2, dim=0, eps=1e-6)

        gt_rgb = torch.clamp(viewpoint.original_image.to(device=self.device, dtype=torch.float32), 0.0, 1.0)
        R_c2w = c2w[:3, :3]
        t_c2w = c2w[:3, 3]
        f_dc_work = self._features_dc.detach().clone()

        # 1) Sky shell EMA update for invalid/far depth rays
        sky_mask = ((depth <= 0.0) | (depth > self.far_depth)) & (w_map > self.insert_thresh)
        if sky_mask.any():
            v_sky, u_sky = torch.where(sky_mask)
            d_cam = F.normalize(
                torch.stack(
                    [
                        (u_sky.float() - viewpoint.cx) / viewpoint.fx,
                        (v_sky.float() - viewpoint.cy) / viewpoint.fy,
                        torch.ones_like(u_sky, dtype=torch.float32),
                    ],
                    dim=-1,
                ),
                p=2,
                dim=-1,
                eps=1e-6,
            )
            d_w = F.normalize(d_cam @ R_c2w.transpose(0, 1), p=2, dim=-1, eps=1e-6)
            lon = torch.atan2(d_w[:, 0], d_w[:, 2]) / math.pi
            lat = torch.asin(torch.clamp(d_w[:, 1], -1.0, 1.0)) / (0.5 * math.pi)
            lon_idx = torch.clamp((0.5 * (lon + 1.0) * self.sky_W).long(), 0, self.sky_W - 1)
            lat_idx = torch.clamp((0.5 * (lat + 1.0) * self.sky_H).long(), 0, self.sky_H - 1)
            bin_idx = lat_idx * self.sky_W + lon_idx

            num_bins = self.sky_H * self.sky_W
            w_s = w_map[v_sky, u_sky]
            w_bin = torch.zeros(num_bins, dtype=torch.float32, device=self.device).index_add_(0, bin_idx, w_s)
            hit_bins = w_bin > 1e-6
            if hit_bins.any():
                rgb_bin = torch.zeros((3, num_bins), dtype=torch.float32, device=self.device).index_add_(
                    1, bin_idx, gt_rgb[:, v_sky, u_sky] * w_s.unsqueeze(0)
                )
                feat_bin = torch.zeros((self.feat_dim, num_bins), dtype=torch.float32, device=self.device).index_add_(
                    1, bin_idx, feat_16_chw[:, v_sky, u_sky] * w_s.unsqueeze(0)
                )
                sky_w_flat = self.sky_weight.view(1, num_bins)
                sky_rgb_flat = self.sky_rgb.view(3, num_bins)
                sky_feat_flat = self.sky_feat.view(self.feat_dim, num_bins)

                old_w = sky_w_flat[:, hit_bins]
                new_w = old_w + w_bin[hit_bins].unsqueeze(0)
                sky_rgb_flat[:, hit_bins] = (sky_rgb_flat[:, hit_bins] * old_w + rgb_bin[:, hit_bins]) / new_w
                sky_feat_flat[:, hit_bins] = F.normalize(
                    sky_feat_flat[:, hit_bins] * old_w + feat_bin[:, hit_bins], p=2, dim=0, eps=1e-6
                )
                sky_w_flat[:, hit_bins] = torch.clamp(new_w, max=50.0)

        # 2) Surface insertion & Bayesian EMA fusion (no free-space carving heuristics;
        # multi-view photometric optimization naturally drives any transient ghost opacity to 0)
        if self._xyz.shape[0] > 0:
            self.sync_local_from_world()
        v_grid, u_grid = torch.meshgrid(
            torch.arange(H, device=self.device, dtype=torch.float32),
            torch.arange(W, device=self.device, dtype=torch.float32),
            indexing="ij",
        )
        P_cam = torch.stack(
            [(u_grid - viewpoint.cx) / viewpoint.fx * depth, (v_grid - viewpoint.cy) / viewpoint.fy * depth, depth],
            dim=-1,
        )
        P_pad = F.pad(P_cam.permute(2, 0, 1).unsqueeze(0), (1, 1, 1, 1), mode="replicate").squeeze(0).permute(1, 2, 0)
        d_pad = F.pad(depth.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate").squeeze(0).squeeze(0)
        P_c = P_pad[1:-1, 1:-1]
        d_c = d_pad[1:-1, 1:-1]

        # One-sided minimum-jump finite differences preserve true normals right up to corners & edges
        # instead of differentiating across depth jumps or snapping edge pixels to [0, 0, -1] billboards.
        dP_uL = P_c - P_pad[1:-1, :-2]
        dP_uR = P_pad[1:-1, 2:] - P_c
        dP_vU = P_c - P_pad[:-2, 1:-1]
        dP_vD = P_pad[2:, 1:-1] - P_c

        jump_uL = torch.abs(d_c - d_pad[1:-1, :-2])
        jump_uR = torch.abs(d_pad[1:-1, 2:] - d_c)
        jump_vU = torch.abs(d_c - d_pad[:-2, 1:-1])
        jump_vD = torch.abs(d_pad[2:, 1:-1] - d_c)

        ok_uL = (d_pad[1:-1, :-2] > 0.1) & (jump_uL < 0.15 * d_c)
        ok_uR = (d_pad[1:-1, 2:] > 0.1) & (jump_uR < 0.15 * d_c)
        ok_vU = (d_pad[:-2, 1:-1] > 0.1) & (jump_vU < 0.15 * d_c)
        ok_vD = (d_pad[2:, 1:-1] > 0.1) & (jump_vD < 0.15 * d_c)

        dP_du = torch.where(
            (ok_uL & ok_uR).unsqueeze(-1),
            0.5 * (dP_uL + dP_uR),
            torch.where((jump_uL <= jump_uR).unsqueeze(-1), dP_uL, dP_uR),
        )
        dP_dv = torch.where(
            (ok_vU & ok_vD).unsqueeze(-1),
            0.5 * (dP_vU + dP_vD),
            torch.where((jump_vU <= jump_vD).unsqueeze(-1), dP_vU, dP_vD),
        )
        n_raw = torch.linalg.cross(dP_dv, dP_du, dim=-1)
        n_raw = torch.where(n_raw[..., 2:3] > 0.0, -n_raw, n_raw)
        n_norm = n_raw.norm(dim=-1, keepdim=True)
        valid_n = (ok_uL | ok_uR) & (ok_vU | ok_vD) & (n_norm.squeeze(-1) > 1e-7)
        fallback_n = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=self.device)
        normals_cam = torch.where(valid_n.unsqueeze(-1), n_raw / n_norm.clamp_min(1e-7), fallback_n)

        # Detect geometric creases / corners / fine edges (normal bend > ~28 deg or depth curvature spike)
        n_pad = F.pad(
            normals_cam.permute(2, 0, 1).unsqueeze(0), (1, 1, 1, 1), mode="replicate"
        ).squeeze(0).permute(1, 2, 0)
        min_nb_cos = torch.minimum(
            torch.minimum(
                (normals_cam * n_pad[1:-1, :-2]).sum(dim=-1),
                (normals_cam * n_pad[1:-1, 2:]).sum(dim=-1),
            ),
            torch.minimum(
                (normals_cam * n_pad[:-2, 1:-1]).sum(dim=-1),
                (normals_cam * n_pad[2:, 1:-1]).sum(dim=-1),
            ),
        )
        curv_u = torch.abs(d_pad[1:-1, 2:] + d_pad[1:-1, :-2] - 2.0 * d_c)
        curv_v = torch.abs(d_pad[2:, 1:-1] + d_pad[:-2, 1:-1] - 2.0 * d_c)
        is_crease_map = (min_nb_cos < 0.88) | (curv_u > 0.04 * d_c) | (curv_v > 0.04 * d_c)

        stride_mask = torch.zeros((H, W), dtype=torch.bool, device=self.device)
        stride_mask[:: self.pixel_stride, :: self.pixel_stride] = True
        surf_mask = stride_mask & (depth > 0.1) & (depth <= self.far_depth) & (w_map > self.insert_thresh)
        if not surf_mask.any():
            self._refresh_optimizer(f_dc_work)
            return 0

        v_s, u_s = torch.where(surf_mask)
        p_local = P_cam[v_s, u_s]
        n_local = normals_cam[v_s, u_s]
        w_s = w_map[v_s, u_s]
        rgb_s = gt_rgb[:, v_s, u_s].transpose(0, 1)
        feat_s = feat_16_chw[:, v_s, u_s].transpose(0, 1)

        # Shortest-arc quaternion rotating canonical normal [0, 0, -1] -> n_local (n_z <= 0 => qw >= 1.0)
        qw = 1.0 - n_local[:, 2]
        rot_local = F.normalize(
            torch.stack([qw, n_local[:, 1], -n_local[:, 0], torch.zeros_like(qw)], dim=-1), p=2, dim=-1, eps=1e-6
        )
        x_world = p_local @ R_c2w.transpose(0, 1) + t_c2w
        q_c2w = _safe_rotmat_to_quat(R_c2w.unsqueeze(0))

        focal = max(math.sqrt(float(viewpoint.fx) * float(viewpoint.fy)), 1e-6)
        delta_p = p_local[:, 2] / focal
        base_lvl = torch.floor(torch.log2(torch.clamp(1.0 * delta_p / self.base_voxel_size, min=1e-6))).to(
            torch.int64
        )
        crease_s = is_crease_map[v_s, u_s].to(torch.int64)
        level_s = torch.clamp(base_lvl - crease_s, 0, self.num_levels - 1)
        keys_s = self._encode_keys(x_world, level_s)

        # Within-frame deduplication by sorted unique octree keys
        uniq_keys, inv = torch.unique(keys_s, sorted=True, return_inverse=True)
        K = uniq_keys.shape[0]
        w_acc = torch.zeros(K, dtype=torch.float32, device=self.device).index_add_(0, inv, w_s)
        cnt_acc = torch.zeros(K, dtype=torch.float32, device=self.device).index_add_(0, inv, torch.ones_like(w_s))
        w_mean = w_acc / cnt_acc.clamp_min(1.0)
        w_denom = w_acc.unsqueeze(-1).clamp_min(1e-6)

        pos_local_u = (
            torch.zeros((K, 3), dtype=torch.float32, device=self.device).index_add_(0, inv, p_local * w_s.unsqueeze(-1))
            / w_denom
        )
        rot_local_u = F.normalize(
            torch.zeros((K, 4), dtype=torch.float32, device=self.device).index_add_(
                0, inv, rot_local * w_s.unsqueeze(-1)
            ),
            p=2,
            dim=-1,
            eps=1e-6,
        )
        x_world_u = pos_local_u @ R_c2w.transpose(0, 1) + t_c2w
        rot_world_u = F.normalize(quaternion_multiply(q_c2w.expand(K, -1), rot_local_u), p=2, dim=-1, eps=1e-6)
        rgb_u = (
            torch.zeros((K, 3), dtype=torch.float32, device=self.device).index_add_(0, inv, rgb_s * w_s.unsqueeze(-1))
            / w_denom
        )
        feat_u = F.normalize(
            torch.zeros((K, self.feat_dim), dtype=torch.float32, device=self.device).index_add_(
                0, inv, feat_s * w_s.unsqueeze(-1)
            ),
            p=2,
            dim=-1,
            eps=1e-6,
        )
        level_u = uniq_keys >> 57

        # Match against sorted self.keys via searchsorted, gating cross-frame fusion by normal
        # compatibility so orthogonal walls meeting at a corner never average into a 45-deg blob.
        M_cur = self.keys.shape[0]
        if M_cur > 0:
            idx = torch.searchsorted(self.keys, uniq_keys)
            idx_c = torch.clamp(idx, 0, M_cur - 1)
            key_hit = (idx < M_cur) & (self.keys[idx_c] == uniq_keys)
        else:
            idx_c = torch.empty((0,), dtype=torch.int64, device=self.device)
            key_hit = torch.zeros(K, dtype=torch.bool, device=self.device)

        conflict = torch.zeros(K, dtype=torch.bool, device=self.device)
        if key_hit.any():
            hit_dst = idx_c[key_hit]
            n_old = _quat_to_normal(self.get_rotation.detach()[hit_dst])
            n_new = _quat_to_normal(rot_world_u[key_hit])
            normal_ok = (n_old * n_new).sum(dim=-1) >= 0.55
            conflict_idx = torch.where(key_hit)[0][~normal_ok]
            conflict[conflict_idx] = True

        matched = key_hit & (~conflict)
        if matched.any():
            dst = idx_c[matched]
            w_m = w_mean[matched].unsqueeze(-1)
            W_old = self.weight_sum[dst]
            W_new = W_old + w_m
            lo_work = self.log_odds.detach().clone()
            lo_work[dst] = torch.clamp(
                lo_work[dst] + w_m * self.hit_log_odds, min=self.min_log_odds, max=self.max_log_odds
            )
            self.log_odds = lo_work
            # Gently refine early anchor positions & orientations toward multi-view consensus
            settle = W_old.squeeze(-1) < 6.0
            if settle.any():
                dst_s = dst[settle]
                w_old_s = W_old[settle]
                w_m_s = w_m[settle]
                w_new_s = W_new[settle].clamp_min(1e-6)

                xyz_work = self._xyz.detach().clone()
                xyz_work[dst_s] = (w_old_s * xyz_work[dst_s] + w_m_s * x_world_u[matched][settle]) / w_new_s
                self._xyz = xyz_work

                rot_work = self.get_rotation.detach().clone()
                rot_inc = rot_world_u[matched][settle]
                sign_r = torch.where((rot_work[dst_s] * rot_inc).sum(dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
                rot_work[dst_s] = F.normalize(
                    w_old_s * rot_work[dst_s] + w_m_s * (rot_inc * sign_r), p=2, dim=-1, eps=1e-6
                )
                self._rotation = rot_work
            self.feat_16[dst] = F.normalize(
                W_old * self.feat_16[dst] + w_m * feat_u[matched], p=2, dim=-1, eps=1e-6
            )
            fdc_new = RGB2SH(rgb_u[matched]).unsqueeze(1)
            f_dc_work[dst] = (W_old.unsqueeze(-1) * f_dc_work[dst] + w_m.unsqueeze(-1) * fdc_new) / W_new.unsqueeze(
                -1
            ).clamp_min(1e-6)
            self.weight_sum[dst] = torch.clamp(W_new, max=20.0)
            self.n_obs[dst] = self.n_obs[dst] + 1

        # Subdivide normal-conflicted corner voxels 1 octave finer when level > 0
        unm = ~key_hit
        sub_mask = conflict & (level_u > 0)
        ins_keys = uniq_keys[unm]
        ins_lvl = level_u[unm]
        ins_w = w_mean[unm]
        ins_rgb = rgb_u[unm]
        ins_xyz = x_world_u[unm]
        ins_rot = rot_world_u[unm]
        ins_feat = feat_u[unm]
        ins_ploc = pos_local_u[unm]
        ins_rloc = rot_local_u[unm]

        if sub_mask.any():
            sub_lvl = level_u[sub_mask] - 1
            sub_keys = self._encode_keys(x_world_u[sub_mask], sub_lvl)
            # Keep only child keys not already present in self.keys or ins_keys
            valid_sub = torch.ones(sub_keys.shape[0], dtype=torch.bool, device=self.device)
            if self.keys.shape[0] > 0:
                s_idx = torch.searchsorted(self.keys, sub_keys)
                s_idx_c = torch.clamp(s_idx, 0, self.keys.shape[0] - 1)
                valid_sub &= ~((s_idx < self.keys.shape[0]) & (self.keys[s_idx_c] == sub_keys))
            if ins_keys.shape[0] > 0:
                i_idx = torch.searchsorted(ins_keys, sub_keys)
                i_idx_c = torch.clamp(i_idx, 0, ins_keys.shape[0] - 1)
                valid_sub &= ~((i_idx < ins_keys.shape[0]) & (ins_keys[i_idx_c] == sub_keys))
            if valid_sub.any():
                sk = sub_keys[valid_sub]
                # Deduplicate within sk (preserve first representative)
                sk_ord = torch.argsort(sk)
                sk_sorted = sk[sk_ord]
                uniq_first = torch.ones(sk_sorted.shape[0], dtype=torch.bool, device=self.device)
                if sk_sorted.shape[0] > 1:
                    uniq_first[1:] = sk_sorted[1:] != sk_sorted[:-1]
                pick = torch.where(sub_mask)[0][valid_sub][sk_ord[uniq_first]]
                ins_keys = torch.cat([ins_keys, sk_sorted[uniq_first]], dim=0)
                ins_lvl = torch.cat([ins_lvl, level_u[pick] - 1], dim=0)
                ins_w = torch.cat([ins_w, w_mean[pick]], dim=0)
                ins_rgb = torch.cat([ins_rgb, rgb_u[pick]], dim=0)
                ins_xyz = torch.cat([ins_xyz, x_world_u[pick]], dim=0)
                ins_rot = torch.cat([ins_rot, rot_world_u[pick]], dim=0)
                ins_feat = torch.cat([ins_feat, feat_u[pick]], dim=0)
                ins_ploc = torch.cat([ins_ploc, pos_local_u[pick]], dim=0)
                ins_rloc = torch.cat([ins_rloc, rot_local_u[pick]], dim=0)

        n_inserted = int(ins_keys.shape[0])
        if n_inserted > 0:
            lvl_new = ins_lvl
            delta_v = self.base_voxel_size * torch.pow(2.0, lvl_new.float()).unsqueeze(-1)
            scales_new = torch.log(
                torch.clamp(torch.cat([1.10 * delta_v, 1.10 * delta_v, 0.15 * delta_v], dim=-1), min=1e-6)
            )
            w_new = ins_w.unsqueeze(-1)
            # Start init anchors at opacity=0.5 (logit=0) so multi-view photometric consensus cleanly
            # separates static walls (opacity->0.95) from Frame-0 moving actors (opacity->0).
            if init_mode:
                lo_new = torch.zeros_like(w_new)
            else:
                lo_new = torch.clamp(0.4 + w_new * self.hit_log_odds, min=self.min_log_odds, max=self.max_log_odds)
            fdc_new = RGB2SH(ins_rgb).unsqueeze(1)

            self.keys = torch.cat([self.keys, ins_keys], dim=0)
            self._xyz = torch.cat([self._xyz.detach(), ins_xyz], dim=0)
            self._rotation = torch.cat([self._rotation.detach(), ins_rot], dim=0)
            self._scaling = torch.cat([self._scaling.detach(), scales_new], dim=0)
            self.log_odds = torch.cat([self.log_odds.detach(), lo_new], dim=0)
            f_dc_work = torch.cat([f_dc_work, fdc_new], dim=0)
            self.feat_16 = torch.cat([self.feat_16, ins_feat], dim=0)
            self.weight_sum = torch.cat([self.weight_sum, w_new], dim=0)
            self.anchor_kf_id = torch.cat(
                [self.anchor_kf_id, torch.full((n_inserted,), int(kf_id), dtype=torch.int32, device=self.device)],
                dim=0,
            )
            self.anchor_level = torch.cat([self.anchor_level, lvl_new], dim=0)
            self.pos_local = torch.cat([self.pos_local, ins_ploc], dim=0)
            self.rot_local = torch.cat([self.rot_local, ins_rloc], dim=0)
            self.n_obs = torch.cat(
                [self.n_obs, torch.ones((n_inserted,), dtype=torch.int32, device=self.device)], dim=0
            )

            order = torch.argsort(self.keys)
            f_dc_work = self._filter_anchors(order, f_dc_work)
            # Dynamic Coarse->Fine refinement: retire coarse parent cells now covered by new fine children
            f_dc_work = self._retire_subdivided_parents(f_dc_work)

        # Dynamic Fine->Coarse LOD merging on the fly (never deletes history; merges distant fine siblings into parent cell)
        if (
            allow_coarsen
            and self.dynamic_coarsen
            and (int(kf_id) % self.coarsen_every_n_kfs == 0)
        ):
            f_dc_work = self._coarsen_far_octree(t_c2w, focal, kf_id, f_dc_work)

        self.sync_local_from_world()
        self._refresh_optimizer(f_dc_work)
        return n_inserted

    # ── BA Pose Deformation ──

    @torch.no_grad()
    def deform_from_poses(self, c2w_map: Union[Dict[int, torch.Tensor], torch.Tensor]) -> None:
        if isinstance(c2w_map, dict):
            for k, v in c2w_map.items():
                self.kf_c2w[int(k)] = v.detach().to(device=self.device, dtype=torch.float32)
            if self._xyz.shape[0] == 0:
                return
            max_id = max(int(self.anchor_kf_id.max().item()), max(self.kf_c2w.keys(), default=0)) + 1
            c2w_table = torch.eye(4, dtype=torch.float32, device=self.device).unsqueeze(0).repeat(max_id, 1, 1)
            for k, v in self.kf_c2w.items():
                if 0 <= k < max_id:
                    c2w_table[k] = v
        else:
            t_in = c2w_map.detach().to(device=self.device, dtype=torch.float32)
            for k in range(t_in.shape[0]):
                self.kf_c2w[k] = t_in[k]
            if self._xyz.shape[0] == 0:
                return
            max_id = max(int(self.anchor_kf_id.max().item()) + 1, t_in.shape[0])
            c2w_table = torch.eye(4, dtype=torch.float32, device=self.device).unsqueeze(0).repeat(max_id, 1, 1)
            c2w_table[: t_in.shape[0]] = t_in

        q_table = _safe_rotmat_to_quat(c2w_table[:, :3, :3])
        kf_ids = self.anchor_kf_id.long()
        R_anc = c2w_table[kf_ids, :3, :3]
        t_anc = c2w_table[kf_ids, :3, 3]

        self._xyz = torch.bmm(R_anc, self.pos_local.unsqueeze(-1)).squeeze(-1) + t_anc
        self._rotation = F.normalize(quaternion_multiply(q_table[kf_ids], self.rot_local), p=2, dim=-1, eps=1e-6)
        new_keys = self._encode_keys(self._xyz, self.anchor_level)

        # Sort by descending weight first, then stable-sort by key so group representative has max weight
        w_order = torch.argsort(self.weight_sum.squeeze(-1), descending=True)
        k_order = torch.argsort(new_keys[w_order], stable=True)
        order = w_order[k_order]
        self.keys = new_keys
        f_dc_work = self._filter_anchors(order, self._features_dc.detach())

        if self.keys.shape[0] > 1 and bool((self.keys[1:] == self.keys[:-1]).any().item()):
            uniq_keys, inv = torch.unique_consecutive(self.keys, return_inverse=True)
            M_u = uniq_keys.shape[0]
            is_first = torch.ones(self.keys.shape[0], dtype=torch.bool, device=self.device)
            is_first[1:] = self.keys[1:] != self.keys[:-1]
            rep = torch.where(is_first)[0]

            w = self.weight_sum
            W_u = torch.zeros((M_u, 1), dtype=torch.float32, device=self.device).index_add_(0, inv, w)
            W_safe = W_u.clamp_min(1e-6)
            feat_u = F.normalize(
                torch.zeros((M_u, self.feat_dim), dtype=torch.float32, device=self.device).index_add_(0, inv, self.feat_16 * w),
                p=2,
                dim=-1,
                eps=1e-6,
            )
            fdc_u = (
                torch.zeros((M_u, 3), dtype=torch.float32, device=self.device).index_add_(
                    0, inv, f_dc_work.squeeze(1) * w
                )
                / W_safe
            ).unsqueeze(1)
            lo_u = torch.clamp(
                torch.zeros((M_u, 1), dtype=torch.float32, device=self.device).index_add_(0, inv, self.log_odds * w)
                / W_safe,
                self.min_log_odds,
                self.max_log_odds,
            )
            n_obs_u = torch.zeros((M_u,), dtype=torch.int32, device=self.device).index_add_(0, inv, self.n_obs)

            self._filter_anchors(rep, f_dc_work)
            self.keys = uniq_keys
            self.feat_16 = feat_u
            self.log_odds = lo_u
            self.weight_sum = torch.clamp(W_u, max=20.0)
            self.n_obs = n_obs_u
            f_dc_work = fdc_u

        self._refresh_optimizer(f_dc_work)

    # ── PLY Export (GaussianModel-compatible) ──

    @torch.no_grad()
    def save_ply(self, path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            mkdir_p(parent)

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self.log_odds.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self.get_rotation.detach().cpu().numpy()

        attr_names = [
            "x", "y", "z", "nx", "ny", "nz",
            "f_dc_0", "f_dc_1", "f_dc_2",
            "opacity",
            "scale_0", "scale_1", "scale_2",
            "rot_0", "rot_1", "rot_2", "rot_3",
        ]
        dtype_full = [(name, "f4") for name in attr_names]
        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        if xyz.shape[0] > 0:
            attributes = np.concatenate((xyz, normals, f_dc, opacities, scale, rotation), axis=1)
            elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, "vertex")
        PlyData([el]).write(path)
