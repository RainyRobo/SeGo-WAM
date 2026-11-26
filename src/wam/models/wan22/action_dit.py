def no_action_moe(moe):
    if moe and moe.get("enabled", False):
        raise ValueError("SeGo-WAM Action DiT is dense")
    return None


import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, Optional
from wam.utils.logging_config import get_logger
from .inference_context_cache import project_context
from .wan_video_dit import DiTBlock, sinusoidal_embedding_1d, precompute_freqs_cis

logger = get_logger(__name__)


class ActionDiT(nn.Module):
    ACTION_BACKBONE_SKIP_PREFIXES = ("action_encoder.", "head.")

    def __init__(
        self,
        hidden_dim: int,
        action_dim: int,
        ffn_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        num_heads: int,
        attn_head_dim: int,
        num_layers: int,
        use_gradient_checkpointing: bool = False,
        moe: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        import inspect

        self.construction_config = {
            key: value
            for (key, value) in locals().items()
            if key in inspect.signature(ActionDiT.__init__).parameters and key != "self"
        }
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        self.ffn_dim = ffn_dim
        self.text_dim = text_dim
        self.freq_dim = freq_dim
        self.num_heads = num_heads
        self.attn_head_dim = attn_head_dim
        if num_heads <= 0:
            raise ValueError(f"`num_heads` must be > 0, got {num_heads}")
        if attn_head_dim <= 0:
            raise ValueError(f"`attn_head_dim` must be > 0, got {attn_head_dim}")
        if attn_head_dim % 2 != 0:
            raise ValueError(
                f"`attn_head_dim` must be even for RoPE, got {attn_head_dim}"
            )
        self.action_encoder = nn.Linear(action_dim, hidden_dim)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_dim, hidden_dim * 6)
        )
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    hidden_dim=hidden_dim,
                    attn_head_dim=attn_head_dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    eps=eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.head = nn.Linear(hidden_dim, action_dim)
        self.freqs = precompute_freqs_cis(attn_head_dim, end=1024)
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.moe_cfg = no_action_moe(moe)
        self.moe_router = None
        self.moe_layers = []

    @classmethod
    def backbone_key_set(cls, keys) -> set[str]:
        return {
            key
            for key in keys
            if not any(
                (key.startswith(prefix) for prefix in cls.ACTION_BACKBONE_SKIP_PREFIXES)
            )
        }

    def pre_dit(
        self,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        if action_tokens.ndim != 3:
            raise ValueError(
                f"`action_tokens` must be 3D [B, T, action_dim], got shape {tuple(action_tokens.shape)}"
            )
        if action_tokens.shape[2] != self.action_dim:
            raise ValueError(
                f"`action_tokens` last dim must be {self.action_dim}, got {action_tokens.shape[2]}"
            )
        if timestep.ndim != 1:
            raise ValueError(
                f"`timestep` must be 1D [B] or [1], got shape {tuple(timestep.shape)}"
            )
        if context.ndim != 3:
            raise ValueError(
                f"`context` must be 3D [B, L, D], got shape {tuple(context.shape)}"
            )
        batch_size = action_tokens.shape[0]
        if context.shape[0] != batch_size:
            raise ValueError(
                f"Batch mismatch between action tokens and text context: {batch_size} vs {context.shape[0]}"
            )
        if timestep.shape[0] not in (1, batch_size):
            raise ValueError(
                f"`timestep` length must be 1 or batch_size({batch_size}), got {timestep.shape[0]}"
            )
        if timestep.shape[0] == 1 and batch_size > 1:
            if self.training:
                raise ValueError(
                    "During training, action timestep length must match batch_size."
                )
            timestep = timestep.expand(batch_size)
        if context_mask is None:
            context_mask = torch.ones(
                (batch_size, context.shape[1]), dtype=torch.bool, device=context.device
            )
        else:
            if context_mask.ndim != 2:
                raise ValueError(
                    f"`context_mask` must be 2D [B, L], got shape {tuple(context_mask.shape)}"
                )
            if (
                context_mask.shape[0] != batch_size
                or context_mask.shape[1] != context.shape[1]
            ):
                raise ValueError(
                    f"`context_mask` shape must match `context` shape [B, L], got {tuple(context_mask.shape)} vs {tuple(context.shape)}"
                )
        seq_len = action_tokens.shape[1]
        if seq_len > self.freqs.shape[0]:
            raise ValueError(
                f"Action token length {seq_len} exceeds RoPE cache {self.freqs.shape[0]}."
            )
        t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep))
        t_mod = self.time_projection(t).unflatten(1, (6, self.hidden_dim))
        tokens = self.action_encoder(action_tokens)
        context_emb = project_context(
            self.text_embedding, context, "text", self.text_embedding
        )
        context_attn_mask = context_mask.unsqueeze(1).expand(-1, seq_len, -1)
        freqs = self.freqs[:seq_len].view(seq_len, 1, -1).to(tokens.device)
        pre_state = {
            "tokens": tokens,
            "freqs": freqs,
            "t": t,
            "t_mod": t_mod,
            "context": context_emb,
            "context_mask": context_attn_mask,
            "meta": {"batch_size": batch_size, "seq_len": seq_len},
        }
        return pre_state

    def post_dit(self, tokens: torch.Tensor, pre_state: Dict[str, Any]) -> torch.Tensor:
        return self.head(tokens)

    @classmethod
    def from_video(
        cls,
        video_expert,
        action_dit_config,
        *,
        device="cuda",
        torch_dtype=torch.bfloat16,
    ):
        """Initialize the dense backbone from Wan before video MoE upcycling.

        Sequential linear interpolation uses align_corners=True. The source
        and resized values are rounded to BF16 before FP32 alpha scaling,
        preserving the training initializer even for a FP32 execution model.
        Action input/output layers retain their fresh random initialization.
        """
        model = cls(**action_dit_config)
        video_state = video_expert.state_dict()
        state = model.state_dict()
        for key in sorted(cls.backbone_key_set(state)):
            source = video_state[key].detach().to(device="cpu", dtype=torch.bfloat16)
            target_shape = state[key].shape
            value = source
            if source.shape != target_shape:
                value = source.float()
                for dim, size in enumerate(target_shape):
                    if value.shape[dim] == size:
                        continue
                    perm = [i for i in range(value.ndim) if i != dim] + [dim]
                    inverse = [perm.index(i) for i in range(value.ndim)]
                    value = value.permute(*perm).contiguous()
                    shape = value.shape
                    value = F.interpolate(
                        value.reshape(-1, 1, shape[-1]),
                        size=size,
                        mode="linear",
                        align_corners=True,
                    ).reshape(*shape[:-1], size)
                    value = value.permute(*inverse).contiguous()
                value = value.to(source.dtype)
                if source.ndim >= 2 and source.shape[-1] != target_shape[-1]:
                    alpha = (float(source.shape[-1]) / target_shape[-1]) ** 0.5
                    value = (value.float() * alpha).to(source.dtype)
            state[key] = value.to(dtype=state[key].dtype)
        model.load_state_dict(state, strict=True)
        return model.to(device=device, dtype=torch_dtype)
