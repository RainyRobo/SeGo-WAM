"""Shared frozen-feature preprocessing and VAE temporal alignment utilities."""

import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def temporal_pool_to_latent(
    feats: torch.Tensor, temporal_downsample_factor: int
) -> torch.Tensor:
    """Keep the first frame and average subsequent blocks to VAE latent steps."""
    if feats.ndim != 5:
        raise ValueError(f"`feats` must be 5D [B,C,T,H,W], got {tuple(feats.shape)}")
    num_frames = feats.shape[2]
    if temporal_downsample_factor <= 0:
        raise ValueError(
            f"`temporal_downsample_factor` must be positive, got {temporal_downsample_factor}"
        )
    if (num_frames - 1) % temporal_downsample_factor != 0:
        raise ValueError(
            "Cannot pool semantic features to latent frames: "
            f"num_frames={num_frames}, temporal_downsample_factor={temporal_downsample_factor}."
        )
    first = feats[:, :, :1]
    tail = feats[:, :, 1:]
    b, c, t_tail, h, w = tail.shape
    tail = tail.reshape(
        b, c, t_tail // temporal_downsample_factor, temporal_downsample_factor, h, w
    )
    tail = tail.mean(dim=3)
    return torch.cat([first, tail], dim=2)
