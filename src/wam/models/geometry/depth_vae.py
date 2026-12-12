"""Prism DVAE: scalar metric depth, 48 latent channels, native statistics."""

import os
import math
from pathlib import Path
import torch
import torch.nn.functional as F
from wam.models.wan22.wan_video_vae import WanVideoVAE38

PREPROCESS = {
    "unit": "metres",
    "near_m": 0.0,
    "far_m": 1.5,
    "resize": "bilinear",
    "align_corners": False,
    "layout": "robotwin_t",
    "normalization": "linear_minus_one_one",
    "posterior": "mean",
}


def resolve_depth_vae_preprocess(vae_config=None, *, view_layout="robotwin_t"):
    explicit = dict((vae_config or {}).get("preprocess") or {})
    return depth_vae_preprocess(view_layout, far_m=explicit.get("far_m", 1.5))


def depth_vae_preprocess(view_layout="robotwin_t", *, far_m=1.5):
    from wam.view_layout import get_view_layout

    if (
        isinstance(far_m, bool)
        or not isinstance(far_m, (int, float))
        or (not math.isfinite(far_m))
        or (far_m <= 0)
    ):
        raise ValueError("DVAE depth upper bound must be finite and positive")
    return {
        **PREPROCESS,
        "far_m": float(far_m),
        "layout": get_view_layout(view_layout).name,
    }


def depth_vae_frame(depth_by_view, *, view_layout="robotwin_t", preprocess=None, sanitize=True):
    """Native metres [T,H,W] -> [1,T,H_out,W_out] for the selected camera layout.

    Normalize/clamp BEFORE bilinear resizing; do not pass nearest-resized
    pointmaps or RGB through this function. Zero depth maps to -1.
    """
    from wam.view_layout import get_view_layout

    layout = get_view_layout(view_layout)
    contract = resolve_depth_vae_preprocess(
        {"preprocess": preprocess} if preprocess is not None else {},
        view_layout=layout.name,
    )
    far_m = contract["far_m"]
    frames = {}
    sizes = layout.view_sizes
    if set(depth_by_view) != set(sizes):
        raise ValueError(f"DVAE requires native {layout.view_keys} metric depth")
    for key, size in sizes.items():
        value = depth_by_view[key].float()
        if value.ndim != 3 or value.shape[0] < 1:
            raise ValueError("DVAE metric views must be [T,H,W]")
        if sanitize:
            value = torch.nan_to_num(value, nan=far_m, posinf=far_m, neginf=0.0)
        value = value.clamp(0, far_m).div(far_m).mul(2).sub(1)
        frames[key] = F.interpolate(
            value[:, None], size=size, mode="bilinear", align_corners=False
        )
    if layout.name == "libero_horizontal":
        mosaic = torch.cat([frames[key] for key in layout.view_keys], dim=-1)
    else:
        mosaic = torch.cat(
            (frames["high"], torch.cat((frames["left"], frames["right"]), dim=-1)), dim=-2
        )
    return mosaic.permute(1, 0, 2, 3).contiguous()


PRISM_REPO = "THUSI-Lab/PrismWAM"
PRISM_REVISION = "da65309b70cafa1149840bea0030a574dbf5265f"
PRISM_FILE = "init/depth_vae.pt"


def prism_depth_vae():
    """Download the PrismWAM depth VAE that SeGo-WAM was trained with."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(PRISM_REPO, PRISM_FILE, revision=PRISM_REVISION))


def read_depth_vae(depth_cfg):
    config = dict(depth_cfg.get("vae") or {})
    path = config.get("weights_path") or os.environ.get("DEPTH_DVAE_WEIGHTS")
    path = Path(path).expanduser() if path else prism_depth_vae()
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path))
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state.get("model_state", state)
        state = {key.removeprefix("model."): value for key, value in state.items()}
    mean, std = (
        torch.as_tensor(state[k], dtype=torch.float32)
        for k in ("latent_mean", "latent_std")
    )
    if (
        mean.shape != (48,)
        or std.shape != (48,)
        or not torch.isfinite(mean).all()
        or not torch.isfinite(std).all()
        or (std <= 0).any()
    ):
        raise ValueError(
            "Prism DVAE requires finite 48-channel statistics and positive std"
        )
    return state, mean, std


def load_depth_vae(depth_cfg, *, device="cpu", dtype=torch.float32):
    state, mean, std = read_depth_vae(depth_cfg)
    with torch.device("meta"):
        model = WanVideoVAE38(input_channels=1)
    weights = {
        k: v
        for k, v in state.items()
        if k not in {"latent_mean", "latent_std", "latent_stats_ready"}
    }
    model.model.load_state_dict(weights, strict=True, assign=True)
    model.mean, model.std = mean, std
    return model.to(device=device, dtype=dtype).eval().requires_grad_(False)
