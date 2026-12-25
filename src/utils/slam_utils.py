from typing import Dict, Tuple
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


def get_loss_mapping(config, image, depth, viewpoint, initialization=False):
    if initialization:
        image_ab = image
    else:
        image_ab = (torch.exp(viewpoint.exposure_a)) * image + viewpoint.exposure_b

    return get_loss_mapping_rgbd(config, image_ab, depth, viewpoint)


def get_loss_mapping_rgbd(config, image, depth, viewpoint):
    alpha = config["Training"]["alpha"] if "alpha" in config["Training"] else 0.95
    rgb_boundary_threshold = config["Training"]["rgb_boundary_threshold"]
    dev = image.device
    gt_image = viewpoint.original_image
    if gt_image.device != dev:
        gt_image = gt_image.to(device=dev)
        viewpoint.original_image = gt_image

    if hasattr(viewpoint, "get_cached_ref_depth"):
        gt_depth, _, _ = viewpoint.get_cached_ref_depth(dev)
        rgb_pixel_mask = viewpoint.get_cached_rgb_mask(rgb_boundary_threshold, dev)
    else:
        _, h, w = gt_image.shape
        rgb_pixel_mask = (gt_image.sum(dim=0) > rgb_boundary_threshold).view(1, h, w)
        gt_depth = torch.from_numpy(viewpoint.depth).to(
            dtype=torch.float32, device=dev
        )[None]

    loss = 0
    if config["Training"]["ssim_loss"]:
        ssim_loss = 1.0 - ssim(image, gt_image)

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
    geom_label: Tensor = None,  # [H/8, W/8] geometric pseudo-label from tracker (experience replay)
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
    
    # Get reference data (reuse cached GPU depth & RGB mask tensors per viewpoint)
    dev = rendered_img.device
    gt_img = viewpoint.original_image
    if gt_img.device != dev:
        gt_img = gt_img.to(device=dev)
        viewpoint.original_image = gt_img
    _, h, w = gt_img.shape
    mask_shape = (1, h, w)

    if hasattr(viewpoint, "get_cached_ref_depth"):
        ref_depth, cached_d_th, cached_d_mask = viewpoint.get_cached_ref_depth(dev)
        rgb_pixel_mask = viewpoint.get_cached_rgb_mask(rgb_boundary_threshold, dev)
    else:
        ref_depth = torch.from_numpy(viewpoint.depth).to(
            dtype=torch.float32, device=dev
        )[None]
        cached_d_th, cached_d_mask = None, None
        rgb_pixel_mask = (gt_img.sum(dim=0) > rgb_boundary_threshold).view(*mask_shape)

    # Compute SSIM loss if enabled
    ssim_loss = 1.0 - ssim(rendered_img, gt_img) if config["Training"]["ssim_loss"] else 0.0

    # Note: uncertainty_network takes DINOv2 features and outputs the mapping uncertainty.
    features = viewpoint.features
    if features.device != dev:
        features = features.to(device=dev)
        viewpoint.features = features
    u_fast, _ = uncertainty_network(features)

    cached_small_d = None
    if hasattr(viewpoint, "_cached_small_depth"):
        u_shape = tuple(u_fast.shape)
        cached_small_d = viewpoint._cached_small_depth.get(u_shape)
        if cached_small_d is None:
            cached_small_d = map_utils.resample_tensor_to_shape(
                ref_depth.squeeze().detach(), u_fast.shape, "bicubic"
            )
            viewpoint._cached_small_depth[u_shape] = cached_small_d

    # Compute scaled tracking weight (W) to use as the Adaptive Bayesian Prior penalty
    tracker_weight = None
    use_spatial_prior = config["uncertainty_params"].get("use_spatial_prior", True)
    if geom_label is not None and use_spatial_prior:
        m_scale = 45.0
        c_scale = 35.5
        u_final_scaled = torch.clamp(m_scale * geom_label - c_scale, min=0.1)
        tracker_weight = torch.clamp(0.5 / (u_final_scaled**2 + 1e-6), min=0.01, max=1.0)

     # Compute mapping losses with uncertainty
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
        tracker_weight=tracker_weight,
        cached_depth_threshold=cached_d_th,
        cached_depth_mask=cached_d_mask,
        cached_small_depth=cached_small_d,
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

    # Experience Replay Distillation: align mapper with geometric pseudo-labels from tracker
    distill_mult = config["uncertainty_params"].get("distill_mult", 0.0)
    if geom_label is not None and distill_mult > 0.0:
        geom_label_resized = F.interpolate(
            geom_label.unsqueeze(0).unsqueeze(0),
            size=u_fast.shape,
            mode='bilinear',
            align_corners=False,
        ).squeeze(0).squeeze(0)
        
        # Z-Score Distillation: Normalize both to mean=0, std=1 before L1.
        # This forces the Mapper to learn the Tracker's geometric *contrast* pattern
        # (which pixels are dynamic vs static) without fighting over absolute scale.
        # Z-Score L1 magnitude is ~0.8 (expected |N(0,1) - N(0,1)|), so at
        # distill_mult=0.01 this contributes ~0.008 — about 2-5% of total_loss.
        u_fast_norm = (u_fast - u_fast.mean()) / u_fast.std().clamp(min=0.1)
        geom_label_norm = (geom_label_resized - geom_label_resized.mean()) / geom_label_resized.std().clamp(min=0.1)
        
        if tracker_weight is None:
            u_s = torch.clamp(45.0 * geom_label - 35.5, min=0.1)
            tw = torch.clamp(0.5 / (u_s**2 + 1e-6), min=0.01, max=1.0)
        else:
            tw = tracker_weight
        tracker_weight_resized = F.interpolate(
            tw.unsqueeze(0).unsqueeze(0),
            size=u_fast.shape,
            mode='bilinear',
            align_corners=False,
        ).squeeze(0).squeeze(0)
        
        distill_loss = (tracker_weight_resized.detach() * (u_fast_norm - geom_label_norm.detach()).abs()).mean()
        total_loss = total_loss + distill_mult * distill_loss
        
    return u_fast, total_loss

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