import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
import torchvision.transforms.functional as TF
from typing import Dict, Optional, Tuple, Union
import os

from thirdparty.depth_anything_v2.metric_depth.depth_anything_v2.dpt import (
    DepthAnythingV2,
)
from src.utils.common import update_cam


_DA3_PRESETS = {
    "da3_small": "depth-anything/DA3-SMALL",
    "da3-small": "depth-anything/DA3-SMALL",
    "da3_base": "depth-anything/DA3-BASE",
    "da3-base": "depth-anything/DA3-BASE",
    "da3metric_large": "depth-anything/DA3METRIC-LARGE",
    "da3metric-large": "depth-anything/DA3METRIC-LARGE",
    "da3nested_giant_large": "depth-anything/DA3NESTED-GIANT-LARGE",
    "da3nested-giant-large": "depth-anything/DA3NESTED-GIANT-LARGE",
}

_DA2_METRIC_ALIASES = {
    "da_vitb": "dpt2_vitb_hypersim_20",
    "da_vitb_indoor": "dpt2_vitb_hypersim_20",
    "da2metric_vitb": "dpt2_vitb_hypersim_20",
    "da2metric_vitb_indoor": "dpt2_vitb_hypersim_20",
    "da_vitb_outdoor": "dpt2_vitb_vkitti_80",
    "da2metric_vitb_outdoor": "dpt2_vitb_vkitti_80",
    "da_vits": "dpt2_vits_hypersim_20",
    "da_vits_outdoor": "dpt2_vits_vkitti_80",
}

_DA2_HF_REPOS = {
    ("vits", "hypersim"): "depth-anything/Depth-Anything-V2-Metric-Hypersim-Small",
    ("vitb", "hypersim"): "depth-anything/Depth-Anything-V2-Metric-Hypersim-Base",
    ("vitl", "hypersim"): "depth-anything/Depth-Anything-V2-Metric-Hypersim-Large",
    ("vits", "vkitti"): "depth-anything/Depth-Anything-V2-Metric-VKITTI-Small",
    ("vitb", "vkitti"): "depth-anything/Depth-Anything-V2-Metric-VKITTI-Base",
    ("vitl", "vkitti"): "depth-anything/Depth-Anything-V2-Metric-VKITTI-Large",
}


def _resolve_dpt2_spec(depth_model: str) -> Optional[str]:
    key = depth_model.lower()
    if key in _DA2_METRIC_ALIASES:
        return _DA2_METRIC_ALIASES[key]
    if "dpt2" in key:
        return key
    return None


def _is_da3_model(depth_model: str) -> bool:
    key = depth_model.lower()
    if _resolve_dpt2_spec(key) is not None:
        return False
    return key.startswith("da3") or "da3metric" in key or "da3nested" in key


def _create_da3_model(depth_model: str) -> torch.nn.Module:
    os.environ.setdefault("DA3_LOG_LEVEL", "ERROR")
    try:
        from depth_anything_3.api import DepthAnything3
    except ImportError as exc:
        raise ImportError(
            "Depth Anything 3 is not installed. Install it via:\n"
            "  pip install --no-build-isolation git+https://github.com/ByteDance-Seed/Depth-Anything-3.git"
        ) from exc

    try:
        from depth_anything_3.utils.logger import logger as da3_logger

        if hasattr(da3_logger, "set_level"):
            da3_logger.set_level("ERROR")
        elif hasattr(da3_logger, "level"):
            da3_logger.level = 40  # logging.ERROR
    except Exception:
        pass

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

    dpt2_spec = _resolve_dpt2_spec(depth_model)
    if "metric3d_vit" in depth_model:
        # Options: metric3d_vit_small, metric3d_vit_large, metric3d_vit_giant2
        hub_dir = torch.hub.get_dir()
        model_dir = os.path.join(hub_dir, "yvanyin_metric3d_main")
        model = torch.hub.load(model_dir, depth_model, pretrain=True, source="local")
    elif dpt2_spec is not None:
        model = _create_dpt2_model(dpt2_spec)
    elif _is_da3_model(depth_model):
        model = _create_da3_model(depth_model)
    else:
        # If use other metric depth estimator as prior, write the code here
        raise NotImplementedError(f"Unsupported depth model: {depth_model}")
    return model.to(device).eval()


def _ensure_dpt2_weights(encoder: str, dataset: str) -> str:
    os.makedirs("pretrained", exist_ok=True)
    filename = f"depth_anything_v2_metric_{dataset}_{encoder}.pth"
    weights_path = os.path.join("pretrained", filename)
    if os.path.exists(weights_path):
        return weights_path

    repo_id = _DA2_HF_REPOS.get((encoder, dataset))
    if repo_id is None:
        raise FileNotFoundError(
            f"Missing checkpoint {weights_path} and no Hugging Face repo mapping for ({encoder}, {dataset})."
        )
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=repo_id, filename=filename, local_dir="pretrained")


def _create_dpt2_model(depth_model: str) -> DepthAnythingV2:
    """
    Create a Depth Anything V2 Metric model (ViT-Small / ViT-Base / ViT-Large) and auto-download
    its checkpoint from Hugging Face if not already cached under ./pretrained/.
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

    weights_path = _ensure_dpt2_weights(encoder, dataset)
    model.load_state_dict(
        torch.load(weights_path, map_location="cpu", weights_only=True)
    )
    model._metric_dataset = dataset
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
    dpt2_spec = _resolve_dpt2_spec(depth_model)
    if "metric3d_vit" in depth_model:
        output = _predict_metric3d_depth(model, input_tensor, cfg, device)
    elif dpt2_spec is not None:
        output = _predict_dpt2_depth(model, input_tensor, cfg, device, dpt2_spec)
    elif _is_da3_model(depth_model):
        output = _predict_da3_depth(model, input_tensor, cfg, device, depth_model)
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


def _predict_dpt2_depth(
    model: DepthAnythingV2,
    input_tensor: torch.Tensor,
    cfg: Dict,
    device: str,
    dpt2_spec: str,
) -> torch.Tensor:
    """Fast GPU FP16 RGB inference for Depth Anything V2 Metric (ViT-S / ViT-B / ViT-L) with FOV focal scaling."""
    if input_tensor.dim() == 3:
        input_tensor = input_tensor.unsqueeze(0)
    h, w = input_tensor.shape[-2:]
    scale = 518.0 / float(min(h, w))
    h_in = max(14, int(round((h * scale) / 14.0)) * 14)
    w_in = max(14, int(round((w * scale) / 14.0)) * 14)

    img = torch.clamp(input_tensor.to(device=device, dtype=torch.float32), 0.0, 1.0)
    img = F.interpolate(img, size=(h_in, w_in), mode="bicubic", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(1, 3, 1, 1)
    img = (img - mean) / std

    use_amp = str(device).startswith("cuda")
    with torch.amp.autocast("cuda", enabled=use_amp):
        raw_depth = model(img).float()

    raw_up = F.interpolate(
        raw_depth.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=True
    ).squeeze(0).squeeze(0)

    dataset = getattr(model, "_metric_dataset", dpt2_spec.split("_")[2])
    _, _, fx_out, _, _, _ = update_cam(cfg)
    if dataset == "hypersim":
        # Hypersim canonical training camera: fx = 886.81 on W = 1024 (60 deg HFOV)
        focal_scale = float(fx_out) / (float(w) * (886.81 / 1024.0))
    elif dataset == "vkitti":
        # Virtual KITTI 2 canonical camera: fx = 725.0 on W = 1242
        focal_scale = float(fx_out) / (float(w) * (725.0 / 1242.0))
    else:
        focal_scale = 1.0

    pred_depth = raw_up * focal_scale
    if dataset == "vkitti":
        # Zero saturated sky pixels near sigmoid ceiling so they route cleanly to the S^2 Sky Shell
        sky_ceil = 0.97 * float(model.max_depth)
        pred_depth = torch.where(raw_up >= sky_ceil, torch.zeros_like(pred_depth), pred_depth)

    return torch.clamp(pred_depth, 0.0, 300.0)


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

    use_amp = str(device).startswith("cuda")
    with torch.amp.autocast("cuda", enabled=use_amp):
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
