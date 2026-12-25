from typing import Dict, Optional, Tuple
import torch
from torch import Tensor
from torch.nn import Module
import torch.nn.functional as F
from thirdparty.gaussian_splatting.utils.loss_utils import ssim
from src.utils.dyn_uncertainty import mapping_utils as map_utils


def image_gradient(image):
    # Compute image gradient using Scharr Filter
    c = image.shape[0]
    conv_y = torch.tensor(
        [[3, 0, -3], [10, 0, -10], [3, 0, -3]], dtype=torch.float32, device="cuda"
    )
    conv_x = torch.tensor(
        [[3, 10, 3], [0, 0, 0], [-3, -10, -3]], dtype=torch.float32, device="cuda"
    )
    normalizer = 1.0 / torch.abs(conv_y).sum()
    p_img = torch.nn.functional.pad(image, (1, 1, 1, 1), mode="reflect")[None]
    img_grad_v = normalizer * torch.nn.functional.conv2d(
        p_img, conv_x.view(1, 1, 3, 3).repeat(c, 1, 1, 1), groups=c
    )
    img_grad_h = normalizer * torch.nn.functional.conv2d(
        p_img, conv_y.view(1, 1, 3, 3).repeat(c, 1, 1, 1), groups=c
    )
    return img_grad_v[0], img_grad_h[0]


def image_gradient_mask(image, eps=0.01):
    # Compute image gradient mask
    c = image.shape[0]
    conv_y = torch.ones((1, 1, 3, 3), dtype=torch.float32, device="cuda")
    conv_x = torch.ones((1, 1, 3, 3), dtype=torch.float32, device="cuda")
    p_img = torch.nn.functional.pad(image, (1, 1, 1, 1), mode="reflect")[None]
    p_img = torch.abs(p_img) > eps
    img_grad_v = torch.nn.functional.conv2d(
        p_img.float(), conv_x.repeat(c, 1, 1, 1), groups=c
    )
    img_grad_h = torch.nn.functional.conv2d(
        p_img.float(), conv_y.repeat(c, 1, 1, 1), groups=c
    )

    return img_grad_v[0] == torch.sum(conv_x), img_grad_h[0] == torch.sum(conv_y)


def get_loss_tracking(config, image, depth, opacity, viewpoint, monocular=True, uncertainty=None):
    image_ab = (torch.exp(viewpoint.exposure_a)) * image + viewpoint.exposure_b
    if monocular:
        return get_loss_tracking_rgb(config, image_ab, opacity, viewpoint, uncertainty)
    else:
        raise NotImplementedError(f"Only implemented monocular, not rgbd for uncertainty-aware tracking")
        # return get_loss_tracking_rgbd(config, image_ab, depth, opacity, viewpoint, uncertainty)

def get_loss_tracking_rgb(config, image, opacity, viewpoint, uncertainty=None):
    """Compute RGB tracking loss between rendered and ground truth images.
    This function adds uncertainty mask on the original function from MonoGS
    
    Args:
        config: Configuration dictionary containing training parameters
        image: Rendered RGB image tensor (3, H, W)
        opacity: Opacity tensor (1, H, W) 
        viewpoint: Camera object containing ground truth image and gradient mask
        uncertainty: Optional uncertainty estimates (H, W)
    
    Returns:
        Scalar loss tensor
    """
    gt_image = viewpoint.original_image.cuda()
    _, h, w = gt_image.shape
    mask_shape = (1, h, w)

    # Create mask for valid RGB pixels above intensity threshold
    rgb_boundary_threshold = config["Training"]["rgb_boundary_threshold"]
    rgb_pixel_mask = (gt_image.sum(dim=0) > rgb_boundary_threshold).view(*mask_shape)
    rgb_pixel_mask = rgb_pixel_mask * viewpoint.grad_mask

    # Compute L1 loss weighted by opacity
    l1 = opacity * torch.abs(image * rgb_pixel_mask - gt_image * rgb_pixel_mask)
    if uncertainty is not None:
        # Weight loss inversely proportional to uncertainty
        # Higher uncertainty -> lower weight 
        # Zero out weights below 0.1 to ignore highly uncertain regions (Todo: verify this is useful)
        weights = 0.5 / (uncertainty.unsqueeze(0))**2
        weights = torch.where(weights < 0.1, 0.0, weights)
        l1 *= weights
    return l1.mean()

# Not used, but kept for reference
def get_loss_tracking_rgbd(
    config, image, depth, opacity, viewpoint, uncertainty=None
):
    alpha = config["Training"]["alpha"] if "alpha" in config["Training"] else 0.95

    gt_depth = torch.from_numpy(viewpoint.depth).to(
        dtype=torch.float32, device=image.device
    )[None]
    depth_pixel_mask = (gt_depth > 0.01).view(*depth.shape)
    opacity_mask = (opacity > 0.95).view(*depth.shape)

    l1_rgb = get_loss_tracking_rgb(config, image, depth, opacity, viewpoint)
    depth_mask = depth_pixel_mask * opacity_mask
    l1_depth = torch.abs(depth * depth_mask - gt_depth * depth_mask)
    return alpha * l1_rgb + (1 - alpha) * l1_depth.mean()


def get_loss_mapping(config, image, depth, viewpoint, opacity=None, initialization=False):
    if initialization:
        image_ab = image
    else:
        image_ab = (torch.exp(viewpoint.exposure_a)) * image + viewpoint.exposure_b

    return get_loss_mapping_rgbd(config, image_ab, depth, viewpoint)


def get_loss_mapping_rgbd(config, image, depth, viewpoint):
    alpha = config["Training"]["alpha"] if "alpha" in config["Training"] else 0.95
    rgb_boundary_threshold = config["Training"]["rgb_boundary_threshold"]
    gt_image = viewpoint.original_image.cuda()
    _, h, w = gt_image.shape
    mask_shape = (1, h, w)

    gt_depth = torch.from_numpy(viewpoint.depth).to(
        dtype=torch.float32, device=image.device
    )[
        None
    ]
    loss = 0
    if config["Training"]["ssim_loss"]:
        ssim_loss = 1.0 - ssim(image, gt_image)

    rgb_pixel_mask = (gt_image.sum(dim=0) > rgb_boundary_threshold).view(*mask_shape)
    l1_rgb = torch.abs(image * rgb_pixel_mask - gt_image * rgb_pixel_mask)
    if config["Training"]["ssim_loss"]:
        hyperparameter = config["opt_params"]["lambda_dssim"]
        loss += (1.0 - hyperparameter) * l1_rgb + hyperparameter * ssim_loss
    else:
        loss += l1_rgb

    depth_pixel_mask = (gt_depth > 0.01).view(*depth.shape)
    l1_depth = torch.abs(depth * depth_pixel_mask - gt_depth * depth_pixel_mask)

    if not config.get("use_metric_depth", True):
        return loss.mean()
    return alpha * loss.mean() + (1 - alpha) * l1_depth.mean()


def get_loss_mapping_uncertainty(
    config: Dict,
    rendered_img: Tensor,
    rendered_depth: Tensor,
    viewpoint, # from src.utils.camera_utils import Camera, to avoid loop import
    opacity: Tensor,
    uncertainty_network: Module,
    train_frac: float,
    ssim_frac: float,
    initialization: bool = False,
    freeze_uncertainty_loss: bool = False,
    tracker_weight: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """Compute mapping loss with uncertainty estimation for SLAM system.
    
    Estimates per-pixel uncertainty and combines RGB + depth losses with uncertainty 
    weighting to handle dynamic objects.

    Args:
        config: Configuration parameters
        rendered_img: Rendered RGB image (3, H, W)
        rendered_depth: Rendered depth map (1, H, W)
        viewpoint: Camera containing ground truth image and reference depth
        opacity: Rendering opacity mask (1, H, W)
        uncertainty_network: MLP for uncertainty prediction
        train_frac: Training progress (0-1) for adaptive weighting
        ssim_frac: SSIM loss weight fraction
        initialization: If True, skip exposure compensation
        freeze_uncertainty_loss: If True, stops gradient flow through uncertainty loss

    Returns:
        uncertainty: Per-pixel uncertainty estimates (H, W)
        total_loss: Combined mapping and uncertainty loss (scalar)
    """
    # Apply exposure compensation if not initialization
    rendered_img = rendered_img if initialization else (
        torch.exp(viewpoint.exposure_a) * rendered_img + viewpoint.exposure_b
    )

    # Get config parameters
    alpha = config["Training"].get("alpha", 0.95)
    rgb_boundary_threshold = config["Training"]["rgb_boundary_threshold"]
    
    # Get reference data
    gt_img = viewpoint.original_image.cuda()
    ref_depth = torch.from_numpy(viewpoint.depth).to(
        dtype=torch.float32, device=rendered_img.device
    )[None]

    # Create valid pixel mask
    _, h, w = gt_img.shape
    mask_shape = (1, h, w)
    rgb_pixel_mask = (gt_img.sum(dim=0) > rgb_boundary_threshold).view(*mask_shape)

    # Compute SSIM loss if enabled
    ssim_loss = 1.0 - ssim(rendered_img, gt_img) if config["Training"]["ssim_loss"] else 0.0

    # Note: uncertainty_network takes DINOv2 features and outputs the mapping uncertainty.
    features = viewpoint.features.to(device=rendered_img.device)
    u_fast, _ = uncertainty_network(features)

    # Compute mapping losses with uncertainty
    use_prior = config["uncertainty_params"].get("use_spatial_prior", True)
    uncer_loss, uncer_resized, l1_rgb, l1_depth = map_utils.compute_mapping_loss_components(
        gt_img,
        rendered_img,
        ref_depth,
        rendered_depth,
        u_fast,
        u_fast,
        opacity.view(*mask_shape),
        train_fraction=train_frac,
        ssim_fraction=ssim_frac,
        uncertainty_config=config["uncertainty_params"],
        mask=rgb_pixel_mask,
        tracker_weight=tracker_weight if use_prior else None,
    )

    # Combine RGB losses
    if config["Training"]["ssim_loss"]:
        lambda_dssim = config["opt_params"]["lambda_dssim"]
        rgb_loss = (1.0 - lambda_dssim) * l1_rgb + lambda_dssim * ssim_loss
    else:
        rgb_loss = l1_rgb

    # Apply uncertainty weighting
    weights = 0.5 / (uncer_resized.unsqueeze(0))**2
    # Zero out weights below 0.1 to ignore highly uncertain regions (Todo: verify this is useful)
    weights = torch.where(weights < 0.1, 0.0, weights)
    
    rgb_loss = weights * rgb_loss

    # Handle full resolution option
    if config['full_resolution']:
        weights = F.interpolate(
            weights.unsqueeze(0), 
            l1_depth.shape[-2:], 
            mode='bilinear'
        ).squeeze(0)

    # only add uncertainty on pixels where gt_depth < rendered_depth (add 1.0m buffer)
    # if you see a moving distractor, it must be closer to the camera than the static region
    # adding this can effectively remove some floater
    uncer_depth_mask = ref_depth < rendered_depth.detach() + 1.0
    l1_depth[uncer_depth_mask] = weights[uncer_depth_mask] * l1_depth[uncer_depth_mask]

    if freeze_uncertainty_loss:
        uncer_loss = uncer_loss.detach()

    if not config.get("use_metric_depth", True):
        # Completely ignore the depth loss component
        total_loss = (
            rgb_loss.mean() +
            config["uncertainty_params"]["ssim_mult"] * uncer_loss.mean()
        )
    else:
        # Combine all losses
        total_loss = (
            alpha * rgb_loss.mean() +
            (1 - alpha) * l1_depth.mean() +
            config["uncertainty_params"]["ssim_mult"] * uncer_loss.mean()
        )

    return u_fast, total_loss


def get_loss_octree_mapping(
    config: Dict,
    render_pkg: Dict,
    viewpoint,
    feat_16_obs_hwc: Optional[Tensor],
    uncertainty_network: Optional[Module],
    initialization: bool = False,
    polish_rgb: bool = True,
    freeze_uncertainty: bool = False,
    cached_weights: Optional[Tensor] = None,
    cached_ref_depth: Optional[Tensor] = None,
    tracker_weight: Optional[Tensor] = None,
) -> Tuple[Optional[Tensor], Tensor]:
    """Compute octree mapping loss using pure textbook NLL on 3D feature + asymmetric free-space residuals."""
    raw_render = render_pkg["render"]
    device = raw_render.device
    rendered_img = (
        raw_render
        if initialization
        else (torch.exp(viewpoint.exposure_a) * raw_render + viewpoint.exposure_b)
    )
    gt_img = viewpoint.original_image.to(device)
    _, h, w = gt_img.shape

    oct_cfg = config.get(
        "octree_params", config.get("mapping", {}).get("octree_params", {})
    )
    uncer_cfg = config.get("uncertainty_params", {})
    uncertainty_active = (uncertainty_network is not None) and bool(
        uncer_cfg.get("activate", False)
    )

    u_map: Optional[Tensor] = None
    u_proc: Optional[Tensor] = None
    total_loss: Optional[Tensor] = None

    if uncertainty_active and not freeze_uncertainty:
        u_map, _ = uncertainty_network(viewpoint.features.to(device))
        u_proc = torch.clamp(u_map, min=0.1) + 1e-3

        # Match observed PCA features to rendered feature spatial resolution (H/4 x W/4) and L2-normalize
        feat_pred = F.normalize(render_pkg["feat_16"].detach(), p=2, dim=0, eps=1e-6)
        hf, wf = feat_pred.shape[-2:]
        feat_obs_chw = feat_16_obs_hwc.to(device).permute(2, 0, 1).unsqueeze(0)
        feat_obs = F.interpolate(
            feat_obs_chw, size=(hf, wf), mode="bilinear", align_corners=False
        ).squeeze(0)
        feat_obs = F.normalize(feat_obs, p=2, dim=0, eps=1e-6)

        # 3D centered-PCA DINO Feature Residual + Median-Filtered SSIM Residual calibrated to [0.0, 5.0]
        # (matching w = 0.5 / u^2 so dynamic objects reach u >= 3.0 -> w = 0.0 and appear red in [0, 5] GUI)
        r_feat = torch.clamp(1.0 - (feat_pred * feat_obs).sum(dim=0), 0.0, 2.0)

        # Never blame a newly revealed static background pixel if a stale foreground ghost sits in front of it:
        # mask out pixels where map_depth < 0.80 * ref_depth (stale map ghost blocking newly exposed wall)
        ref_depth = torch.as_tensor(viewpoint.depth, dtype=torch.float32, device=device)
        if ref_depth.ndim == 3:
            ref_depth = ref_depth.squeeze(0)
        map_depth = render_pkg["depth"].squeeze(0).detach()
        if ref_depth.shape != map_depth.shape:
            ref_depth = map_utils.resample_tensor_to_shape(
                ref_depth, map_depth.shape, "bilinear"
            )
        stale_ghost_in_front = (
            (map_depth > 0.1) & (ref_depth > 0.1) & (map_depth < 0.80 * ref_depth)
        )
        tot_op = render_pkg["total_opacity"].squeeze(0).detach()

        r_feat_small = map_utils.resample_tensor_to_shape(r_feat.detach(), u_proc.shape)
        r_feat_scaled = torch.clamp(6.5 * torch.relu(r_feat_small - 0.15), 0.0, 5.0)

        train_frac_u = uncer_cfg.get("train_frac_fix", 0.3)
        ssim_w = 100.0 + 900.0 * map_utils.compute_bias_factor(train_frac_u, 0.8)
        lum, con, stru = map_utils.compute_ssim_components(
            gt_img,
            rendered_img.detach(),
            window_size=uncer_cfg.get("ssim_window_size", 7),
        )
        ssim_err = torch.clamp(
            tot_op * ssim_w * (1.0 - lum) * (1.0 - stru) * (1.0 - con),
            min=0.0,
            max=5.0,
        )
        small_ssim = map_utils.resample_tensor_to_shape(ssim_err.detach(), u_proc.shape)
        med_filter = map_utils.MedianPool2d(
            kernel_size=uncer_cfg.get("ssim_median_filter_size", 5),
            stride=1,
            padding=0,
            same=True,
        )
        filtered_ssim = med_filter(small_ssim.unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)

        r_target = torch.maximum(r_feat_scaled, filtered_ssim).detach()
        tot_op_small = map_utils.resample_tensor_to_shape(tot_op, u_proc.shape)
        stale_small = (
            map_utils.resample_tensor_to_shape(stale_ghost_in_front.float(), u_proc.shape) > 0.25
        )

        # Spatially Adaptive Prior from mature LoRA-TUA geometric weights
        w_resampled = None
        gamma = float(uncer_cfg.get("gamma", 2.0))
        if tracker_weight is not None and uncer_cfg.get("use_spatial_prior", True):
            w_resampled = map_utils.resample_tensor_to_shape(
                tracker_weight.detach().to(device), u_proc.shape, "bilinear"
            )
            alpha_gate = float(uncer_cfg.get("residual_gate_alpha", 0.6))
            residual_gate = torch.exp(-alpha_gate * r_target)
            log_sigma_weight = 0.98 + gamma * w_resampled * residual_gate
        else:
            log_sigma_weight = 1.0

        # NLL on [0, 5.0] 3D feature + SSIM residual with spatially adaptive log(u) penalty
        uncer_loss = r_target / (u_proc ** 2) + log_sigma_weight * torch.log(u_proc)
        invalid_map = (tot_op_small < 0.7) | stale_small
        if w_resampled is not None:
            # Break unmapped-hole deadlock: where octree has no surfels yet (tot_op < 0.7)
            # but Tracker multi-view geometry proved static (W > 0.5), pull u_map down so
            # subsequent keyframes / backfill can fuse static surfels into the hole.
            hole_prior = torch.where(
                (w_resampled > 0.5) & (~stale_small),
                0.5 * gamma * w_resampled * torch.log(u_proc),
                torch.zeros_like(uncer_loss),
            )
            uncer_loss = torch.where(invalid_map, hole_prior, uncer_loss)
        else:
            uncer_loss = torch.where(
                invalid_map, torch.zeros_like(uncer_loss), uncer_loss
            )
        total_loss = uncer_loss.mean()

    if polish_rgb:
        rgb_boundary_threshold = config["Training"]["rgb_boundary_threshold"]
        rgb_pixel_mask = (gt_img.sum(dim=0) > rgb_boundary_threshold).view(1, h, w)
        l1_rgb = torch.abs(rendered_img * rgb_pixel_mask - gt_img * rgb_pixel_mask)

        if config["Training"]["ssim_loss"]:
            lambda_dssim = config["opt_params"]["lambda_dssim"]
            dssim_map = 1.0 - ssim(
                rendered_img.unsqueeze(0), gt_img.unsqueeze(0), size_average=False
            )
            rgb_loss = (1.0 - lambda_dssim) * l1_rgb + lambda_dssim * dssim_map
        else:
            rgb_loss = l1_rgb

        weights = None
        if cached_weights is not None:
            weights = cached_weights.to(device=device, dtype=torch.float32)
            rgb_loss = weights * rgb_loss
        elif uncertainty_active:
            if u_proc is None:
                with torch.no_grad():
                    u_map, _ = uncertainty_network(viewpoint.features.to(device))
                    u_proc = torch.clamp(u_map, min=0.1) + 1e-3
            train_frac = uncer_cfg.get("train_frac_fix", 0.3)
            data_rate = 1.0 + map_utils.compute_bias_factor(train_frac, 0.8)
            u_resized = map_utils.resample_tensor_to_shape(u_proc.detach(), (h, w))
            u_resized = (u_resized - 0.1) * data_rate + 0.1
            raw_weights = torch.clamp(0.5 / (u_resized.unsqueeze(0) ** 2), max=1.0)
            weights = torch.where(
                raw_weights < 0.1, torch.zeros_like(raw_weights), raw_weights
            )
            rgb_loss = weights * rgb_loss

        # Jointly polish 3D surface geometry & opacity strictly on occupied static pixels
        rendered_depth = render_pkg["depth"]
        if cached_ref_depth is not None:
            ref_d = cached_ref_depth.to(device=device, dtype=torch.float32)
        else:
            ref_d = torch.as_tensor(viewpoint.depth, dtype=torch.float32, device=device)
        if ref_d.ndim == 2:
            ref_d = ref_d.unsqueeze(0)
        if ref_d.shape != rendered_depth.shape:
            ref_d = F.interpolate(
                ref_d.unsqueeze(0), size=rendered_depth.shape[-2:], mode="nearest"
            ).squeeze(0)
        far_d = oct_cfg.get("far_depth", 80.0)
        valid_op = render_pkg["opacity"].detach() > 0.25
        d_mask = (ref_d > 0.05) & (ref_d <= far_d) & valid_op
        l1_depth = torch.abs(rendered_depth * d_mask - ref_d * d_mask)
        if weights is not None:
            l1_depth = weights * l1_depth

        if initialization and freeze_uncertainty:
            alpha = 0.50
        else:
            alpha = max(float(config["Training"].get("alpha", 0.85)), 0.80)
        polish_term = (
            alpha * rgb_loss.mean() + (1.0 - alpha) * l1_depth.mean()
            if config.get("use_metric_depth", True)
            else rgb_loss.mean()
        )
        total_loss = (total_loss + polish_term) if total_loss is not None else polish_term

    if total_loss is None:
        total_loss = rendered_img.sum() * 0.0

    return u_map, total_loss

def get_median_depth(depth, opacity=None, mask=None, return_std=False):
    depth = depth.detach().clone()
    opacity = opacity.detach()
    valid = depth > 0
    if opacity is not None:
        valid = torch.logical_and(valid, opacity > 0.95)
    if mask is not None:
        valid = torch.logical_and(valid, mask)
    valid_depth = depth[valid]
    if return_std:
        return valid_depth.median(), valid_depth.std(), valid
    return valid_depth.median()