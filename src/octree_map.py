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
        self.hit_log_odds = float(oct_cfg.get("hit_log_odds", 1.20))
        self.free_log_odds = float(oct_cfg.get("free_log_odds", 1.50))
        self.evict_log_odds = float(oct_cfg.get("evict_log_odds", -1.5))
        self.min_log_odds = float(oct_cfg.get("min_log_odds", -2.0))
        self.max_log_odds = float(oct_cfg.get("max_log_odds", 4.0))
        self.pixel_stride = max(1, int(oct_cfg.get("pixel_stride", 1)))
        self.rgb_lr = float(oct_cfg.get("rgb_lr", 0.005))
        self.xyz_lr = float(oct_cfg.get("xyz_lr", 0.00015))
        self.scale_lr = float(oct_cfg.get("scale_lr", 0.0015))
        self.rot_lr = float(oct_cfg.get("rot_lr", 0.001))
        self.opacity_lr = float(oct_cfg.get("opacity_lr", 0.01))

        self.active_sh_degree = 0
        self.max_sh_degree = 0
        self.sky_H = 180
        self.sky_W = 360

        self.pca_proj: Optional[torch.Tensor] = None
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

        self.pca_proj = None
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
        static_keep = self.n_obs >= 1
        if static_keep.any():
            self.log_odds.data[static_keep] = torch.clamp(self.log_odds.data[static_keep], min=0.6)
        delta_v = self.base_voxel_size * torch.pow(2.0, self.anchor_level.float()).unsqueeze(-1)
        min_mult = 0.30 if refine_mode else 0.45
        min_s = torch.log(torch.clamp(min_mult * delta_v, min=1e-5))
        max_s = torch.log(torch.clamp(1.50 * delta_v, min=1e-4))
        self._scaling.data.clamp_(min=min_s, max=max_s)
        if xyz_anchor is not None and xyz_anchor.shape == self._xyz.shape:
            max_disp = 1.50 * delta_v
            self._xyz.data.copy_(torch.clamp(self._xyz.data, xyz_anchor - max_disp, xyz_anchor + max_disp))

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

    # ── Frozen 384 -> feat_dim Orthonormal PCA ──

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
        if samples.shape[0] < d:
            q_mat, _ = torch.linalg.qr(torch.randn(in_dim, d, device=self.device, dtype=torch.float32))
            self.pca_proj = q_mat[:, :d].contiguous()
            return
        _, _, V = torch.pca_lowrank(samples.float(), q=d, center=False)
        self.pca_proj = V[:, :d].detach().contiguous().to(self.device)

    @torch.no_grad()
    def project_features(self, dino_feat: torch.Tensor) -> torch.Tensor:
        x = dino_feat.to(device=self.device, dtype=torch.float32)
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
        _, inv_p, cnt_p = torch.unique(p_keys, sorted=True, return_inverse=True, return_counts=True)
        merge_grp = cnt_p >= self.coarsen_min_siblings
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
            torch.clamp(torch.cat([1.15 * delta_g, 1.15 * delta_g, 0.25 * delta_g], dim=-1), min=1e-6)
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

        # 2) Edge-safe, monocular-jitter-tolerant free-space carving on transient anchors
        if self._xyz.shape[0] > 0:
            self.sync_local_from_world()
            w2c = torch.linalg.inv(c2w)
            p_cam = self._xyz.detach() @ w2c[:3, :3].transpose(0, 1) + w2c[:3, 3]
            front_idx = torch.where(p_cam[:, 2] > 0.1)[0]
            if front_idx.numel() > 0:
                pf = p_cam[front_idx]
                zf = pf[:, 2]
                u_px = torch.round(pf[:, 0] / zf * viewpoint.fx + viewpoint.cx).long()
                v_px = torch.round(pf[:, 1] / zf * viewpoint.fy + viewpoint.cy).long()
                in_img = (u_px >= 0) & (u_px < W) & (v_px >= 0) & (v_px < H)
                if in_img.any():
                    vis_idx = front_idx[in_img]
                    uv_v, uv_u = v_px[in_img], u_px[in_img]
                    z_vis = zf[in_img]
                    # 7x7 min-pool protects foreground object/table edges from adjacent background depth
                    valid_depth_for_min = torch.where(depth > 0.1, depth, torch.full_like(depth, 1e6))
                    d_obs_min = -F.max_pool2d(
                        -valid_depth_for_min.unsqueeze(0).unsqueeze(0), kernel_size=7, stride=1, padding=3
                    ).squeeze(0).squeeze(0)
                    d_min_v = d_obs_min[uv_v, uv_u]
                    d_raw_v = depth[uv_v, uv_u]
                    w_obs = w_map[uv_v, uv_u]
                    # DINO-verified free-space carving: NEVER delete a static surface whose DINO feature
                    # matches the new view (even under monocular depth jitter). Only carve genuine near/mid
                    # dynamic actor ghosts whose 16D DINO feature disagrees (cos_sim < 0.50) with the background.
                    obs_feat_v = feat_16_chw[:, uv_v, uv_u].transpose(0, 1)
                    feat_cos = (self.feat_16[vis_idx] * obs_feat_v).sum(dim=-1)
                    margin = torch.clamp(0.20 * d_min_v, min=0.35)
                    carve = (
                        (z_vis < 15.0)
                        & (w_obs > 0.75)
                        & (feat_cos < 0.50)
                        & (d_min_v < 1e5)
                        & (z_vis < d_min_v - margin)
                    )
                    if carve.any():
                        c_idx = vis_idx[carve]
                        new_lo = torch.clamp(
                            self.log_odds.detach()[c_idx] - (w_obs[carve] * self.free_log_odds).unsqueeze(-1),
                            min=self.min_log_odds,
                        )
                        lo_work = self.log_odds.detach().clone()
                        lo_work[c_idx] = new_lo
                        self.log_odds = lo_work
                        # Clear static_keep protection on DINO-verified carved ghosts so clamp_params doesn't hold them opaque
                        self.n_obs[c_idx] = 0
                        evict = self.log_odds.squeeze(-1) < self.evict_log_odds
                        if evict.any():
                            f_dc_work = self._filter_anchors(~evict, f_dc_work)

        # 3) Surface insertion & Bayesian EMA fusion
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
        dP_du = P_pad[1:-1, 2:] - P_pad[1:-1, :-2]
        dP_dv = P_pad[2:, 1:-1] - P_pad[:-2, 1:-1]
        n_raw = torch.linalg.cross(dP_dv, dP_du, dim=-1)
        n_raw = torch.where(n_raw[..., 2:3] > 0.0, -n_raw, n_raw)
        n_norm = n_raw.norm(dim=-1, keepdim=True)
        valid_n = (
            (d_pad[1:-1, 2:] > 0.1)
            & (d_pad[1:-1, :-2] > 0.1)
            & (d_pad[2:, 1:-1] > 0.1)
            & (d_pad[:-2, 1:-1] > 0.1)
            & (torch.abs(d_pad[1:-1, 2:] - d_pad[1:-1, :-2]) < 0.25 * depth)
            & (torch.abs(d_pad[2:, 1:-1] - d_pad[:-2, 1:-1]) < 0.25 * depth)
            & (n_norm.squeeze(-1) > 1e-7)
        )
        fallback_n = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=self.device)
        normals_cam = torch.where(valid_n.unsqueeze(-1), n_raw / n_norm.clamp_min(1e-7), fallback_n)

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
        level_s = torch.clamp(
            torch.floor(torch.log2(torch.clamp(1.5 * delta_p / self.base_voxel_size, min=1e-6))).to(torch.int64),
            0,
            self.num_levels - 1,
        )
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

        # Match against sorted self.keys via searchsorted
        M_cur = self.keys.shape[0]
        if M_cur > 0:
            idx = torch.searchsorted(self.keys, uniq_keys)
            idx_c = torch.clamp(idx, 0, M_cur - 1)
            matched = (idx < M_cur) & (self.keys[idx_c] == uniq_keys)
        else:
            idx_c = torch.empty((0,), dtype=torch.int64, device=self.device)
            matched = torch.zeros(K, dtype=torch.bool, device=self.device)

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
            # Gently refine early anchor positions toward the multi-view weighted average
            xyz_work = self._xyz.detach().clone()
            settle = W_old.squeeze(-1) < 6.0
            if settle.any():
                dst_s = dst[settle]
                xyz_work[dst_s] = (
                    W_old[settle] * xyz_work[dst_s] + w_m[settle] * x_world_u[matched][settle]
                ) / W_new[settle].clamp_min(1e-6)
                self._xyz = xyz_work
            self.feat_16[dst] = F.normalize(
                W_old * self.feat_16[dst] + w_m * feat_u[matched], p=2, dim=-1, eps=1e-6
            )
            fdc_new = RGB2SH(rgb_u[matched]).unsqueeze(1)
            f_dc_work[dst] = (W_old.unsqueeze(-1) * f_dc_work[dst] + w_m.unsqueeze(-1) * fdc_new) / W_new.unsqueeze(
                -1
            ).clamp_min(1e-6)
            self.weight_sum[dst] = torch.clamp(W_new, max=20.0)
            self.n_obs[dst] = self.n_obs[dst] + 1

        unm = ~matched
        n_inserted = int(unm.sum().item())
        if n_inserted > 0:
            lvl_new = level_u[unm]
            delta_v = self.base_voxel_size * torch.pow(2.0, lvl_new.float()).unsqueeze(-1)
            scales_new = torch.log(
                torch.clamp(torch.cat([1.10 * delta_v, 1.10 * delta_v, 0.25 * delta_v], dim=-1), min=1e-6)
            )
            w_new = w_mean[unm].unsqueeze(-1)
            # High initial opacity (~0.90-0.92) on static surfaces prevents background bleed & pinholes
            lo_new = torch.clamp(1.2 + w_new * self.hit_log_odds, min=self.min_log_odds, max=self.max_log_odds)
            fdc_new = RGB2SH(rgb_u[unm]).unsqueeze(1)

            self.keys = torch.cat([self.keys, uniq_keys[unm]], dim=0)
            self._xyz = torch.cat([self._xyz.detach(), x_world_u[unm]], dim=0)
            self._rotation = torch.cat([self._rotation.detach(), rot_world_u[unm]], dim=0)
            self._scaling = torch.cat([self._scaling.detach(), scales_new], dim=0)
            self.log_odds = torch.cat([self.log_odds.detach(), lo_new], dim=0)
            f_dc_work = torch.cat([f_dc_work, fdc_new], dim=0)
            self.feat_16 = torch.cat([self.feat_16, feat_u[unm]], dim=0)
            self.weight_sum = torch.cat([self.weight_sum, w_new], dim=0)
            self.anchor_kf_id = torch.cat(
                [self.anchor_kf_id, torch.full((n_inserted,), int(kf_id), dtype=torch.int32, device=self.device)],
                dim=0,
            )
            self.anchor_level = torch.cat([self.anchor_level, lvl_new], dim=0)
            self.pos_local = torch.cat([self.pos_local, pos_local_u[unm]], dim=0)
            self.rot_local = torch.cat([self.rot_local, rot_local_u[unm]], dim=0)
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
