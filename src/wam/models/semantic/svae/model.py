# SPDX-License-Identifier: Apache-2.0
"""Semantic VAE (S-VAE) feature reducer for external video-encoder latents.

A small spatial variational autoencoder that compresses a high-dimensional
per-token feature vector (768-d DINOv3 latents) down to a compact
latent (e.g. 48-d, to match the Wan VAE channel count) and reconstructs it.
It is trained separately as a reconstruction + KL objective, then frozen; the
compact latent — the posterior mean at eval time — becomes the world-model
prediction proxy.

Design notes
------------
* Operates on a channel-first 5D tensor ``(B, C, T, H, W)`` so it drops
  straight into the encoder's ``batch_encode`` latent. Internally it reshapes
  to ``(B*T, H*W, C)`` so the Transformer blocks attend over the per-frame
  spatial tokens (compression itself is per token, on the channel axis).
* Optional per-channel input standardisation (buffers filled from dataset
  statistics) keeps the reconstruction objective from being dominated by a
  few high-variance channels. The whole network operates in the standardised
  space.
* The Transformer blocks run at the full ``input_dim`` (a flat encoder /
  decoder around a single ``input_dim -> 2*latent_dim`` Gaussian bottleneck),
  so the only width reduction is the latent projection itself.
"""

from __future__ import annotations
from typing import Tuple
import torch
import torch.nn as nn

_LN_EPS = 1e-12


def _transformer_block(
    dim: int, num_heads: int, intermediate_size: int, dropout: float
) -> nn.Module:
    """A pre-LN Transformer encoder block (MHSA + GELU MLP), batch-first.

    Equivalent to the reference ViT-style block: pre-LayerNorm self-attention
    + pre-LayerNorm GELU feed-forward, with ``intermediate_size`` the absolute
    FFN hidden width and ``_LN_EPS`` the LayerNorm epsilon.
    """
    return nn.TransformerEncoderLayer(
        d_model=dim,
        nhead=num_heads,
        dim_feedforward=int(intermediate_size),
        dropout=dropout,
        activation="gelu",
        layer_norm_eps=_LN_EPS,
        batch_first=True,
        norm_first=True,
    )


class SVAE(nn.Module):
    """Per-token semantic VAE: ``input_dim`` <-> ``latent_dim``.

    Encoder ``Es``: ``num_layers`` Transformer blocks at ``input_dim`` (self-attn
    over the per-frame spatial tokens) -> ``LayerNorm`` -> ``Linear(input_dim ->
    2*latent_dim)`` -> diagonal-Gaussian reparameterisation. Decoder ``Ds``:
    ``Linear(latent_dim -> input_dim)`` -> ``num_layers`` Transformer blocks at
    ``input_dim`` -> ``LayerNorm``.

    All I/O tensors are channel-first 5D ``(B, C, T, H, W)``.
    """

    def __init__(
        self,
        input_dim: int = 768,
        latent_dim: int = 48,
        num_heads: int = 16,
        num_layers: int = 3,
        intermediate_size: int = 2048,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if min(input_dim, latent_dim, num_heads, num_layers, intermediate_size) <= 0:
            raise ValueError("S-VAE dimensions and layer counts must be positive")
        if input_dim % num_heads != 0:
            raise ValueError(
                f"input_dim ({input_dim}) must be divisible by num_heads ({num_heads})."
            )
        if not 0 <= dropout < 1:
            raise ValueError("S-VAE dropout must be in [0,1)")
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.intermediate_size = int(intermediate_size)
        self.dropout = float(dropout)
        self.register_buffer("input_mean", torch.zeros(self.input_dim))
        self.register_buffer("input_std", torch.ones(self.input_dim))
        self.enc_blocks = nn.ModuleList(
            [
                _transformer_block(
                    self.input_dim, num_heads, intermediate_size, dropout
                )
                for _ in range(self.num_layers)
            ]
        )
        self.enc_norm = nn.LayerNorm(self.input_dim, eps=_LN_EPS)
        self.enc_proj = nn.Linear(self.input_dim, self.latent_dim * 2)
        self.dec_proj = nn.Linear(self.latent_dim, self.input_dim)
        self.dec_blocks = nn.ModuleList(
            [
                _transformer_block(
                    self.input_dim, num_heads, intermediate_size, dropout
                )
                for _ in range(self.num_layers)
            ]
        )
        self.dec_norm = nn.LayerNorm(self.input_dim, eps=_LN_EPS)

    def freeze(self):
        """Keep FP32 master weights exact across host dtype casts."""
        self.eval().requires_grad_(False)
        self._frozen = True
        return self

    def _apply(self, fn, recurse=True):
        if getattr(self, "_frozen", False):

            def device_only(tensor):
                probe = fn(torch.empty(0, device=tensor.device, dtype=tensor.dtype))
                return tensor.to(device=probe.device)

            return super()._apply(device_only, recurse=recurse)
        super()._apply(fn, recurse=recurse)
        if self.input_mean.dtype != torch.float32:
            self.input_mean = self.input_mean.float()
        if self.input_std.dtype != torch.float32:
            self.input_std = self.input_std.float()
        return self

    @staticmethod
    def _to_seq(z: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int, int, int, int]]:
        """``(B, C, T, H, W)`` -> ``(B*T, H*W, C)`` plus shape metadata."""
        if z.ndim != 5 or not z.is_floating_point() or min(z.shape) < 1:
            raise ValueError(
                "S-VAE input must be a nonempty floating tensor [B,C,T,H,W]"
            )
        B, C, T, H, W = z.shape
        x = z.permute(0, 2, 3, 4, 1).reshape(B * T, H * W, C)
        return (x, (B, C, T, H, W))

    @staticmethod
    def _from_seq(
        x: torch.Tensor, meta: Tuple[int, int, int, int, int], out_c: int
    ) -> torch.Tensor:
        """``(B*T, H*W, out_c)`` -> ``(B, out_c, T, H, W)``."""
        B, _C, T, H, W = meta
        return x.reshape(B, T, H, W, out_c).permute(0, 4, 1, 2, 3).contiguous()

    def _standardize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.input_mean.to(x.dtype)) / self.input_std.to(x.dtype)

    def _encode_params(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Standardised raw features -> concatenated ``(mu, logvar)`` params."""
        if x_raw.shape[-1] != self.input_dim or not torch.isfinite(x_raw).all():
            raise ValueError("S-VAE features must be finite and match input_dim")
        x = self._standardize(x_raw.to(dtype=self.enc_proj.weight.dtype))
        for blk in self.enc_blocks:
            x = blk(x)
        x = self.enc_norm(x)
        return self.enc_proj(x)

    def encode_mean(self, z: torch.Tensor) -> torch.Tensor:
        """Raw 5D features -> deterministic compact 5D latent (posterior mean).

        Stable-contract entry point for the world-model main path: always
        returns ``mu`` deterministically irrespective of ``self.training`` — a
        recursive ``host.train()`` cannot flip this frozen reducer into a
        stochastic mode. We run under a temporary ``eval()`` so that BOTH the
        Gaussian sampling AND any Transformer-block dropout (when a non-zero
        ``dropout`` config is used) are bypassed, then restore the prior mode.
        """
        was_training = self.training
        if was_training:
            self.eval()
        try:
            x, meta = self._to_seq(z)
            mu = self._encode_params(x).chunk(2, dim=-1)[0]
            return self._from_seq(mu, meta, self.latent_dim)
        finally:
            if was_training:
                self.train()
