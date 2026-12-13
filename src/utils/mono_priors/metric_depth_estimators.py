import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
import torchvision.transforms.functional as TF
from typing import Dict, Tuple, Union
import os

from thirdparty.depth_anything_v2.metric_depth.depth_anything_v2.dpt import (
    DepthAnythingV2,
)
from src.utils.common import update_cam


_DA3_PRESETS = {
    "da3metric_large": "depth-anything/DA3METRIC-LARGE",
    "da3metric-large": "depth-anything/DA3METRIC-LARGE",
    "da3nested_giant_large": "depth-anything/DA3NESTED-GIANT-LARGE",
    "da3nested-giant-large": "depth-anything/DA3NESTED-GIANT-LARGE",
}


def _is_da3_model(depth_model: str) -> bool:
    key = depth_model.lower()
    return key.startswith("da3") or "da3metric" in key or "da3nested" in key


def _create_da3_model(depth_model: str) -> torch.nn.Module:
    try:
        from depth_anything_3.api import DepthAnything3
    except ImportError as exc:
        raise ImportError(
            "Depth Anything 3 is not installed. Install it via:\n"
            "  pip install --no-build-isolation git+https://github.com/ByteDance-Seed/Depth-Anything-3.git"
        ) from exc

    repo_id = _DA3_PRESETS.get(depth_model.lower(), depth_model)
    return DepthAnything3.from_pretrained(repo_id)


def get_metric_depth_estimator(cfg: Dict) -> torch.nn.Module:
    """
    Get the metric depth estimator model based on the configuration.

    Args:
        cfg (Dict): Configuration dictionary.

    Returns:
        torch.nn.Module: The metric depth estimator model.
    """
    device = cfg["device"]
    depth_model = cfg["mono_prior"]["depth"]

    if "metric3d_vit" in depth_model:
        # Options: metric3d_vit_small, metric3d_vit_large, metric3d_vit_giant2
        hub_dir = torch.hub.get_dir()
        model_dir = os.path.join(hub_dir, "yvanyin_metric3d_main")
        model = torch.hub.load(model_dir, depth_model, pretrain=True, source="local")
    elif _is_da3_model(depth_model):
        model = _create_da3_model(depth_model)
    elif "dpt2" in depth_model:
        model = _create_dpt2_model(depth_model)
    else:
        # If use other metric depth estimator as prior, write the code here
        raise NotImplementedError(f"Unsupported depth model: {depth_model}")
    return model.to(device).eval()


def _create_dpt2_model(depth_model: str) -> DepthAnythingV2:
    """
    Create a DPT2 model based on the depth model string.

    Args:
        depth_model (str): Depth model configuration string.

    Returns:
        DepthAnythingV2: Configured DPT2 model.
    """
    model_configs = {
        "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
        "vitb": {
            "encoder": "vitb",
            "features": 128,
            "out_channels": [96, 192, 384, 768],
        },
        "vitl": {
            "encoder": "vitl",
            "features": 256,
            "out_channels": [256, 512, 1024, 1024],
        },
    }

    encoder, dataset, max_depth = depth_model.split("_")[1:4]
    config = {**model_configs[encoder], "max_depth": int(max_depth)}
    model = DepthAnythingV2(**config)

    weights_path = f"pretrained/depth_anything_v2_metric_{dataset}_{encoder}.pth"
    model.load_state_dict(
        torch.load(weights_path, map_location="cpu", weights_only=True)
    )

    return model


@torch.no_grad()
def predict_metric_depth(
    model: torch.nn.Module,
    idx: int,
    input_tensor: torch.Tensor,
    cfg: Dict,
    device: str,
    save_depth: bool = True,
) -> torch.Tensor:
    """
    Predict metric depth using the given model.

    Args:
        model (torch.nn.Module): The depth estimation model.
        idx (int): Image index.
        input_tensor (torch.Tensor): Input image tensor of shape (1, 3, H, W).
        cfg (Dict): Configuration dictionary.
        device (str): Device to run the model on.
        save_depth (bool): Whether to save the depth map.

    Returns:
        torch.Tensor: Predicted depth map.
    """
    depth_model = cfg["mono_prior"]["depth"]
    if "metric3d_vit" in depth_model:
        output = _predict_metric3d_depth(model, input_tensor, cfg, device)
    elif _is_da3_model(depth_model):
        output = _predict_da3_depth(model, input_tensor, cfg, device, depth_model)
    elif "dpt2" in depth_model:
        # dpt2 model takes np.uint8 as the dtype of input
        input_numpy = (255.0 * input_tensor.squeeze().permute(1, 2, 0).cpu().numpy()).astype(
            np.uint8
        )
        depth = model.infer_image(input_numpy, input_size=518)
        output = torch.tensor(depth).to(device)
    else:
        # If use other metric depth estimator as prior, write the code here
        raise NotImplementedError(f"Unsupported depth model: {depth_model}")

    if save_depth:
        _save_depth_map(output, cfg, idx)

    return output


def _predict_metric3d_depth(
    model: torch.nn.Module, input_tensor: torch.Tensor, cfg: Dict, device: str
) -> torch.Tensor:
    # Refer from: https://github.com/YvanYin/Metric3D/blob/34afafe58d9543f13c01b65222255dab53333838/hubconf.py#L181
    image_size = (616, 1064)
    h, w = input_tensor.shape[-2:]
    scale = min(image_size[0] / h, image_size[1] / w)

    trans_totensor = transforms.Compose(
        [
            transforms.Resize((int(h * scale), int(w * scale))),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    img_tensor = trans_totensor(input_tensor).to(device)

    pad_h, pad_w = image_size[0] - int(h * scale), image_size[1] - int(w * scale)
    pad_h_half, pad_w_half = pad_h // 2, pad_w // 2
    img_tensor = TF.pad(
        img_tensor,
        (pad_w_half, pad_h_half, pad_w - pad_w_half, pad_h - pad_h_half),
        padding_mode="constant",
        fill=0.0,
    )

    pad_info = [pad_h_half, pad_h - pad_h_half, pad_w_half, pad_w - pad_w_half]
    pred_depth, _, _ = model.inference({"input": img_tensor})
    pred_depth = pred_depth.squeeze()
    pred_depth = pred_depth[
        pad_info[0] : pred_depth.shape[0] - pad_info[1],
        pad_info[2] : pred_depth.shape[1] - pad_info[3],
    ]
    pred_depth = F.interpolate(
        pred_depth[None, None, :, :], (h, w), mode="bicubic"
    ).squeeze()

    canonical_to_real_scale = cfg["cam"]["fx"] / 1000.0
    pred_depth = pred_depth * canonical_to_real_scale
    return torch.clamp(pred_depth, 0, 300)


def _predict_da3_depth(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    cfg: Dict,
    device: str,
    depth_model: str,
) -> torch.Tensor:
    h, w = input_tensor.shape[-2:]
    img_rgb_u8 = (
        torch.clamp(input_tensor.squeeze(0), 0.0, 1.0)
        .permute(1, 2, 0)
        .cpu()
        .numpy()
        * 255.0
    ).astype(np.uint8)

    prediction = model.inference([img_rgb_u8])
    raw_depth = torch.as_tensor(prediction.depth[0], dtype=torch.float32, device=device)
    h_pred, w_pred = raw_depth.shape[-2:]

    # Scale effective camera focal length to DA3's processed grid (canonical focal = 300 for da3metric)
    if "da3metric" in depth_model.lower():
        _, _, fx_out, fy_out, _, _ = update_cam(cfg)
        focal_proc = 0.5 * (
            fx_out * (float(w_pred) / float(w)) + fy_out * (float(h_pred) / float(h))
        )
        raw_depth = raw_depth * (focal_proc / 300.0)

    pred_depth = F.interpolate(
        raw_depth[None, None, :, :],
        size=(h, w),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0)

    # Zero sky pixels after upsampling so sky routes to the S^2 Sky Shell and is masked out of BA depth prior
    sky = getattr(prediction, "sky", None)
    if sky is not None:
        sky_t = torch.as_tensor(sky[0], dtype=torch.float32, device=device)
        sky_up = F.interpolate(
            sky_t[None, None, :, :],
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0)
        pred_depth = torch.where(sky_up >= 0.5, torch.zeros_like(pred_depth), pred_depth)

    return torch.clamp(pred_depth, 0.0, 300.0)


def _save_depth_map(depth_map: torch.Tensor, cfg: Dict, idx: int) -> None:
    output_dir = f"{cfg['data']['output']}/{cfg['scene']}"
    output_path = f"{output_dir}/mono_priors/depths/{idx:05d}.npy"
    final_depth = depth_map.detach().cpu().float().numpy()
    np.save(output_path, final_depth)
