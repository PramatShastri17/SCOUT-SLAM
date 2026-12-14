import math

import torch
import torch.nn.functional as F
from diff_gaussian_rasterization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)

from src.octree_map import OctreeFeatureMap
from thirdparty.gaussian_splatting.utils.sh_utils import eval_sh


def render_octree(
    viewpoint_camera,
    pc: OctreeFeatureMap,
    pipe,
    bg_color: torch.Tensor,
    scaling_modifier: float = 1.0,
    render_features: bool = True,
) -> dict:
    """
    Render RGB (with autograd) + 16-channel PCA DINO features (no_grad) from OctreeFeatureMap
    composited over the S^2 equirectangular sky shell. Never returns None.
    """
    sky_feat, sky_rgb, sky_op = pc.query_sky(viewpoint_camera)
    H = int(viewpoint_camera.image_height)
    W = int(viewpoint_camera.image_width)
    dev = pc.get_xyz.device
    bg_color = bg_color.to(device=dev, dtype=torch.float32)

    if pc.get_xyz.shape[0] == 0:
        empty_render = torch.where(sky_op > 0.0, sky_rgb, bg_color.view(3, 1, 1))
        return {
            "render": empty_render,
            "feat_16": sky_feat if render_features else None,
            "depth": torch.zeros((1, H, W), dtype=torch.float32, device=dev),
            "opacity": torch.zeros((1, H, W), dtype=torch.float32, device=dev),
            "total_opacity": sky_op,
            "viewspace_points": torch.zeros((0, 3), dtype=torch.float32, device=dev),
            "visibility_filter": torch.zeros((0,), dtype=torch.bool, device=dev),
            "radii": torch.zeros((0,), dtype=torch.int32, device=dev),
            "n_touched": torch.zeros((0,), dtype=torch.int32, device=dev),
        }

    screenspace_points = (
        torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device=dev) + 0
    )
    if screenspace_points.requires_grad:
        try:
            screenspace_points.retain_grad()
        except Exception:
            pass

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=H,
        image_width=W,
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        projmatrix_raw=viewpoint_camera.projection_matrix,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=False,
    )
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacities = pc.get_opacity

    scales = None
    rotations = None
    cov3D_precomp = None
    if getattr(pipe, "compute_cov3D_python", False):
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        raw_scales = pc.get_scaling
        scales = raw_scales.repeat(1, 3) if raw_scales.shape[-1] == 1 else raw_scales
        rotations = pc.get_rotation

    shs = None
    colors_precomp = None
    if getattr(pipe, "convert_SHs_python", False):
        shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1) ** 2)
        dir_pp = pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1)
        dir_pp_norm = dir_pp / dir_pp.norm(dim=1, keepdim=True).clamp_min(1e-6)
        colors_precomp = torch.clamp_min(eval_sh(pc.active_sh_degree, shs_view, dir_pp_norm) + 0.5, 0.0)
    else:
        shs = pc.get_features

    # Pass 1 (with autograd): RGB, depth, foreground opacity
    rendered_rgb, radii, depth, opacity, n_touched = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacities,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
        theta=viewpoint_camera.cam_rot_delta,
        rho=viewpoint_camera.cam_trans_delta,
    )

    # Pass 2 (no_grad): D-channel PCA feature splatting at 1/4 resolution (still ~3.5x finer than DINO
    # patch grid H/14 x W/14, making 32-channel splatting ~8x faster than full-res 16-channel splatting).
    comp_feat = None
    if render_features:
        with torch.no_grad():
            H_f = max(32, H // 4)
            W_f = max(32, W // 4)
            zero_bg = torch.zeros(3, dtype=torch.float32, device=dev)
            feat_settings = GaussianRasterizationSettings(
                image_height=H_f,
                image_width=W_f,
                tanfovx=tanfovx,
                tanfovy=tanfovy,
                bg=zero_bg,
                scale_modifier=scaling_modifier,
                viewmatrix=viewpoint_camera.world_view_transform,
                projmatrix=viewpoint_camera.full_proj_transform,
                projmatrix_raw=viewpoint_camera.projection_matrix,
                sh_degree=0,
                campos=viewpoint_camera.camera_center,
                prefiltered=False,
                debug=False,
            )
            feat_rasterizer = GaussianRasterizer(raster_settings=feat_settings)

            means3D_d = means3D.detach()
            means2D_d = torch.zeros_like(means3D_d)
            opacities_d = opacities.detach()
            scales_d = scales.detach() if scales is not None else None
            rotations_d = rotations.detach() if rotations is not None else None
            cov3D_d = cov3D_precomp.detach() if cov3D_precomp is not None else None
            theta_d = (
                viewpoint_camera.cam_rot_delta.detach()
                if viewpoint_camera.cam_rot_delta is not None
                else None
            )
            rho_d = (
                viewpoint_camera.cam_trans_delta.detach()
                if viewpoint_camera.cam_trans_delta is not None
                else None
            )

            feat_dim = pc.feat_16.shape[1]
            pad_c = (3 - (feat_dim % 3)) % 3
            total_c = feat_dim + pad_c
            feat_pad = F.pad(pc.feat_16.detach(), (0, pad_c), mode="constant", value=0.0) if pad_c > 0 else pc.feat_16.detach()
            feat_chunks = []
            feat_op = None
            for c in range(0, total_c, 3):
                chunk_img, _, _, chunk_op, _ = feat_rasterizer(
                    means3D=means3D_d,
                    means2D=means2D_d,
                    shs=None,
                    colors_precomp=feat_pad[:, c : c + 3].contiguous(),
                    opacities=opacities_d,
                    scales=scales_d,
                    rotations=rotations_d,
                    cov3D_precomp=cov3D_d,
                    theta=theta_d,
                    rho=rho_d,
                )
                feat_chunks.append(chunk_img)
                if feat_op is None:
                    feat_op = chunk_op
            splat_feat = torch.cat(feat_chunks, dim=0)[:feat_dim, :, :]
            sky_feat_low = F.interpolate(
                sky_feat.unsqueeze(0), size=(H_f, W_f), mode="bilinear", align_corners=False
            ).squeeze(0)
            comp_feat = splat_feat + (1.0 - feat_op) * sky_feat_low

    # Composite foreground RGB over sky shell where sky_op > 0 (bg_color is already blended by Pass 1)
    op_det = opacity.detach()
    sky_delta = sky_op * (sky_rgb - bg_color.view(3, 1, 1))
    comp_rgb = rendered_rgb + (1.0 - op_det) * sky_delta
    total_opacity = torch.clamp(op_det + (1.0 - op_det) * sky_op, 0.0, 1.0)

    return {
        "render": comp_rgb,
        "feat_16": comp_feat,
        "depth": depth,
        "opacity": opacity,
        "total_opacity": total_opacity,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,
        "n_touched": n_touched,
    }
