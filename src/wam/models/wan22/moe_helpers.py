"""Visual expert containers and deterministic dense-FFN upcycling."""

from __future__ import annotations
from typing import Dict, Optional
import torch
import torch.nn as nn
from wam.utils.logging_config import get_logger

logger = get_logger(__name__)


def _build_expert_mlp(hidden_dim: int, ffn_dim: int) -> nn.Sequential:
    """Same topology as `DiTBlock.ffn` so dense weights can be copied verbatim."""
    return nn.Sequential(
        nn.Linear(hidden_dim, ffn_dim),
        nn.GELU(approximate="tanh"),
        nn.Linear(ffn_dim, hidden_dim),
    )


_UPCYCLE_SEED_BASE = 23063


def _upcycle_seed(slot_idx: int, expert_idx: int) -> int:
    return _UPCYCLE_SEED_BASE + slot_idx * 1013 + expert_idx


@torch.no_grad()
def _perturb_(
    weight: torch.Tensor, noise_std: float, generator: torch.Generator
) -> None:
    """Relative Gaussian jitter, drawn from a seeded CPU generator for determinism."""
    if noise_std <= 0.0:
        return
    scale = noise_std * weight.detach().float().std().clamp(min=1e-06)
    noise = torch.randn(weight.shape, generator=generator, dtype=torch.float32)
    weight.add_((noise.to(device=weight.device) * scale).to(dtype=weight.dtype))


@torch.no_grad()
def _copy_dense_into(
    expert: nn.Sequential,
    dense_weights: Dict[str, torch.Tensor],
    noise_std: float,
    seed: int,
) -> None:
    """Upcycle: copy dense FFN weights into `expert`, optionally perturbed."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    for idx, dst in ((0, expert[0]), (2, expert[2])):
        dst.weight.copy_(
            dense_weights[f"{idx}.weight"].to(dst.weight.device, dst.weight.dtype)
        )
        dst.bias.copy_(dense_weights[f"{idx}.bias"].to(dst.bias.device, dst.bias.dtype))
        _perturb_(dst.weight, noise_std, generator)


class ExpertFFN(nn.Module):
    """Drop-in replacement for `DiTBlock.ffn` driven by per-sample gates."""

    def __init__(
        self,
        hidden_dim: int,
        ffn_dim: int,
        num_experts: int,
        slot_idx: int,
        use_shared_expert: bool = True,
        init_noise_std: float = 0.0,
    ):
        super().__init__()
        if num_experts < 1:
            raise ValueError(f"`num_experts` must be >= 1, got {num_experts}")
        if slot_idx < 0:
            raise ValueError(f"`slot_idx` must be >= 0, got {slot_idx}")
        self.hidden_dim = int(hidden_dim)
        self.ffn_dim = int(ffn_dim)
        self.num_experts = int(num_experts)
        self.slot_idx = int(slot_idx)
        self.use_shared_expert = bool(use_shared_expert)
        self.init_noise_std = float(init_noise_std)
        self.experts = nn.ModuleList(
            [
                _build_expert_mlp(self.hidden_dim, self.ffn_dim)
                for _ in range(self.num_experts)
            ]
        )
        if self.use_shared_expert:
            self.shared_expert = _build_expert_mlp(self.hidden_dim, self.ffn_dim)
            self.shared_logit = nn.Parameter(torch.zeros(1))
        else:
            self.shared_expert = None

    def _resolve_gates(
        self, x: torch.Tensor, context_payload: Optional[dict]
    ) -> torch.Tensor:
        batch_size = x.shape[0]
        gates = None
        if context_payload is not None:
            all_gates = context_payload.get("moe_gates")
            if all_gates is not None:
                if self.slot_idx >= len(all_gates):
                    raise ValueError(
                        f"MoE slot {self.slot_idx} out of range for {len(all_gates)} gate groups."
                    )
                gates = all_gates[self.slot_idx]
        if gates is None:
            return x.new_full((batch_size, self.num_experts), 1.0 / self.num_experts)
        if gates.shape != (batch_size, self.num_experts):
            raise ValueError(
                f"MoE gates for slot {self.slot_idx} must have shape [{batch_size}, {self.num_experts}], got {tuple(gates.shape)}"
            )
        return gates.to(dtype=x.dtype)


@torch.no_grad()
def shared_expert_usage(module: nn.Module) -> dict:
    """How much weight the MoE layers hand to their always-on shared expert.

    Approaching 1.0 means the routed experts are being ignored and the mixture has
    collapsed back to a single dense FFN, i.e. the extra parameters buy nothing.
    Values are detached device tensors so training never waits on the host.
    """
    logits = [
        sub.shared_logit.reshape(())
        for sub in module.modules()
        if isinstance(sub, ExpertFFN) and sub.shared_expert is not None
    ]
    if not logits:
        return {}
    weights = torch.sigmoid(torch.stack(logits).float())
    return {
        "moe_shared_weight_mean": weights.mean(),
        "moe_shared_weight_max": weights.max(),
    }
