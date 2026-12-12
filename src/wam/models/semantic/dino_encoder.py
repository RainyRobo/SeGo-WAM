"""Frozen DINOv3 semantic encoder.

Extracts per-view dense patch features from robot camera views and tiles them
into the active camera layout, aligned with the RGB VAE latent spatial grid.

The encoder is frozen (``requires_grad_(False)``) during training and inference.
"""

from __future__ import annotations
import sys
from pathlib import Path
from typing import Dict
import torch
import torch.nn as nn
from wam.utils.logging_config import get_logger
from ..common.features import (
    IMAGENET_MEAN as _IMAGENET_MEAN,
    IMAGENET_STD as _IMAGENET_STD,
)

logger = get_logger(__name__)
DINO_VIEW_LAYOUT = {
    "high": {"size": (256, 320), "grid": (16, 20)},
    "left": {"size": (128, 160), "grid": (8, 10)},
    "right": {"size": (128, 160), "grid": (8, 10)},
}
TILED_GRID = (24, 20)
LIBERO_TILED_GRID = (14, 28)


def _ensure_dinov3_on_path() -> None:
    repo_root = Path(__file__).resolve().parents[4]
    dino_path = repo_root / "third_party" / "dinov3"
    if str(dino_path) not in sys.path:
        sys.path.insert(0, str(dino_path))


class DinoEncoder(nn.Module):
    """Frozen DINOv3 wrapper that produces tiled semantic feature maps."""

    def __init__(
        self,
        weights_path: str,
        backbone: str = "dinov3_vitb16",
        feat_dim: int = 768,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        pretrained=True,
    ):
        super().__init__()
        self.backbone_name = backbone
        self.feat_dim = int(feat_dim)
        self.patch_size = 16
        self._device = torch.device(device)
        self._dtype = dtype
        self.view_layout = None
        _ensure_dinov3_on_path()
        from dinov3.hub.backbones import dinov3_vitb16

        logger.info(
            "Loading frozen DINOv3 backbone `%s` from %s", backbone, weights_path
        )
        model = dinov3_vitb16(pretrained=pretrained, weights=weights_path)
        model = model.to(device=self._device, dtype=self._dtype).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.model = model
        mean = torch.tensor(_IMAGENET_MEAN, device="cpu").view(1, 3, 1, 1)
        std = torch.tensor(_IMAGENET_STD, device="cpu").view(1, 3, 1, 1)
        self._mean = mean
        self._std = std

    @torch.no_grad()
    def _extract_view(self, frames: torch.Tensor) -> torch.Tensor:
        """Run DINO on a single view.

        Args:
            frames: ``[N, 3, H, W]`` RGB in [0, 1].

        Returns:
            ``[N, feat_dim, H/16, W/16]`` float32 patch features.
        """
        if frames.ndim != 4 or frames.shape[1] != 3:
            raise ValueError(f"`frames` must be [N,3,H,W], got {tuple(frames.shape)}")
        x = frames.to(device=self._device, dtype=torch.float32)
        x = (x - self._mean.to(x.device)) / self._std.to(x.device)
        x = x.to(dtype=self._dtype)
        with torch.autocast(
            device_type=self._device.type,
            dtype=self._dtype,
            enabled=self._device.type == "cuda",
        ):
            out = self.model.get_intermediate_layers(x, n=1, reshape=True, norm=True)[0]
        return out.float()

    @torch.no_grad()
    def encode_views_and_tile(self, views: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Extract per-view features and tile into the active view layout.

        ``libero_horizontal`` concatenates the two cameras side by side; the
        default ``robotwin_t`` keeps the original T-layout body. The layout is
        set by the model, with inference from the view keys as a fallback.
        """
        layout = getattr(self.view_layout, "name", None)
        if layout is None:
            layout = "libero_horizontal" if "image" in views else "robotwin_t"
        if layout == "libero_horizontal":
            keys, grid = ("image", "wrist_image"), LIBERO_TILED_GRID
        else:
            keys, grid = ("high", "left", "right"), TILED_GRID
        first = views[keys[0]]
        if first.ndim != 5:
            raise ValueError(
                f"`views['{keys[0]}']` must be 5D [B,T,3,H,W], got {tuple(first.shape)}"
            )
        b, t = (first.shape[0], first.shape[1])
        feats = {}
        for key in keys:
            v = views[key]
            if v.ndim != 5:
                raise ValueError(
                    f"`views['{key}']` must be 5D [B,T,3,H,W], got {tuple(v.shape)}"
                )
            n = v.shape[0] * v.shape[1]
            flat = v.reshape(n, *v.shape[2:])
            fmap = self._extract_view(flat)
            feats[key] = fmap.reshape(b, t, fmap.shape[1], fmap.shape[2], fmap.shape[3])
        if layout == "libero_horizontal":
            tiled = torch.cat([feats[key] for key in keys], dim=-1)
        else:
            bottom = torch.cat([feats["left"], feats["right"]], dim=-1)
            tiled = torch.cat([feats["high"], bottom], dim=-2)
        if tiled.shape[-2:] != grid:
            raise ValueError(
                f"Tiled semantic grid mismatch: expected {grid}, got {tuple(tiled.shape[-2:])}."
            )
        return tiled.permute(0, 2, 1, 3, 4).contiguous()

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self._device = next(self.model.parameters()).device
        self._dtype = next(self.model.parameters()).dtype
        return self

    def state_dict(self, *args, **kwargs):
        return self.model.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return self.model.load_state_dict(state_dict, strict=strict, assign=assign)
