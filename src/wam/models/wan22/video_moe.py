"""Four routed visual FFN experts plus a shared expert at layers 21, 24, 27."""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
from wam.utils.logging_config import get_logger
from .moe_helpers import ExpertFFN, _copy_dense_into, _upcycle_seed, shared_expert_usage

logger = get_logger(__name__)
DEFAULT_VIDEO_MOE_CONFIG: Dict[str, Any] = {
    "enabled": False,
    "routing": "per_sample",
    "num_experts": 4,
    "top_k": 0,
    "use_shared_expert": True,
    "moe_layers": [],
    "router_cond": "modality",
    "token_modality_bias": True,
    "token_dispatch": "dense_masked",
    "loss_lambda_aux": 0.01,
    "loss_lambda_entropy": 0.0,
    "aux_warmup_steps": 0,
    "aux_warmup_ratio": None,
    "aux_warmup_unit": "forward",
    "init_noise_std": 0.02,
}


def normalize_video_moe_config(moe: Any) -> Optional[Dict[str, Any]]:
    if moe is None or not moe.get("enabled", False):
        return None
    cfg = dict(DEFAULT_VIDEO_MOE_CONFIG)
    cfg.update(dict(moe))
    if cfg["routing"] != "per_sample" or cfg["router_cond"] != "modality":
        raise ValueError("SeGo-WAM uses per-sample modality routing")
    cfg["moe_layers"] = sorted(set(cfg["moe_layers"]))
    return cfg


def _sparsify_top_k(probs: torch.Tensor, top_k: int, num_experts: int) -> torch.Tensor:
    """Keep the top-k entries of the last dim and renormalise."""
    if not 0 < top_k < num_experts:
        return probs
    _, top_idx = probs.topk(top_k, dim=-1)
    mask = torch.zeros_like(probs).scatter(-1, top_idx, 1.0)
    sparse = probs * mask
    return sparse / sparse.sum(dim=-1, keepdim=True).clamp(min=1e-09)


def _balance_terms(
    probs: torch.Tensor, num_experts: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Switch-style load-balance loss and routing entropy over a [..., E] tensor."""
    flat = probs.reshape(-1, num_experts)
    importance = flat.mean(dim=0)
    hard = torch.zeros_like(flat).scatter(-1, flat.argmax(dim=-1, keepdim=True), 1.0)
    fraction = hard.mean(dim=0)
    lb_loss = num_experts * (fraction * importance).sum()
    entropy = -(flat.clamp(min=1e-09).log() * flat).sum(dim=-1).mean()
    return (lb_loss, entropy)


class VideoMoEFFN(ExpertFFN):
    """Per-sample routed visual FFN, with a shared expert."""

    def _mix_experts(self, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Weighted sum of every expert.

        `weights` is [B, E] per-sample routing.
        Accumulating in a loop avoids materialising an [E, B, S, D] stack.
        """
        out = None
        for idx, expert in enumerate(self.experts):
            w = weights[..., idx].view(-1, 1, 1)
            contrib = expert(x) * w.to(dtype=x.dtype)
            out = contrib if out is None else out + contrib
        return out

    def _apply_shared(self, x: torch.Tensor, routed: torch.Tensor) -> torch.Tensor:
        if self.shared_expert is None:
            return routed
        shared_weight = torch.sigmoid(self.shared_logit).to(dtype=x.dtype)
        return shared_weight * self.shared_expert(x) + (1.0 - shared_weight) * routed

    def forward(
        self, x: torch.Tensor, context_payload: Optional[dict] = None
    ) -> torch.Tensor:
        gates = self._resolve_gates(x, context_payload)
        return self._apply_shared(x, self._mix_experts(x, gates))


class VideoMoERouter(nn.Module):
    """Per-sample, modality-conditioned router shared by all visual streams.

    Produces the gates for every MoE layer and every active modality in one
    call, so the auxiliary loss is computed once per step and the warmup
    counter advances exactly once.
    """

    def __init__(
        self,
        cond_dim: int,
        num_experts: int,
        num_moe_layers: int,
        modalities: Sequence[str],
        top_k: int = 0,
        loss_lambda_aux: float = 0.01,
        loss_lambda_entropy: float = 0.0,
        aux_warmup_steps: int = 0,
    ):
        super().__init__()
        if num_moe_layers < 1:
            raise ValueError(f"`num_moe_layers` must be >= 1, got {num_moe_layers}")
        if not modalities:
            raise ValueError("`modalities` cannot be empty.")
        self.cond_dim = int(cond_dim)
        self.num_experts = int(num_experts)
        self.num_moe_layers = int(num_moe_layers)
        self.modalities = list(modalities)
        self.top_k = int(top_k)
        self.loss_lambda_aux = float(loss_lambda_aux)
        self.loss_lambda_entropy = float(loss_lambda_entropy)
        self.aux_warmup_steps = int(aux_warmup_steps)
        self.modality_emb = nn.Embedding(len(self.modalities), self.cond_dim)
        nn.init.normal_(self.modality_emb.weight, std=0.02)
        self.gates = nn.ModuleList(
            [
                nn.Linear(self.cond_dim, self.num_experts)
                for _ in range(self.num_moe_layers)
            ]
        )
        for gate in self.gates:
            nn.init.zeros_(gate.weight)
            nn.init.zeros_(gate.bias)
        self.register_buffer(
            "aux_step", torch.zeros((), dtype=torch.long), persistent=True
        )

    def modality_index(self, modality: str) -> int:
        if modality not in self.modalities:
            raise ValueError(
                f"Unknown MoE modality `{modality}`; router was built for {self.modalities}."
            )
        return self.modalities.index(modality)

    def _condition(self, pooled: torch.Tensor, modality: str) -> torch.Tensor:
        cond = pooled.new_zeros((pooled.shape[0], self.cond_dim))
        idx = torch.tensor(
            self.modality_index(modality), device=pooled.device, dtype=torch.long
        )
        return cond + self.modality_emb(idx).to(dtype=cond.dtype).unsqueeze(0)

    def forward(
        self,
        pooled: torch.Tensor,
        modalities: Sequence[str],
        *,
        warmup_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, List[torch.Tensor]], torch.Tensor, Dict[str, float]]:
        """pooled [B, D] -> (gates per modality per layer, aux loss, log stats)."""
        if pooled.ndim != 2:
            raise ValueError(f"`pooled` must be 2D [B, D], got {tuple(pooled.shape)}")
        if not modalities:
            raise ValueError("`modalities` cannot be empty.")
        gates_by_modality: Dict[str, List[torch.Tensor]] = {}
        probs_all: List[torch.Tensor] = []
        for modality in modalities:
            cond = self._condition(pooled, modality)
            layer_gates: List[torch.Tensor] = []
            for gate in self.gates:
                probs = torch.softmax(gate(cond).float(), dim=-1)
                probs_all.append(probs)
                layer_gates.append(
                    _sparsify_top_k(probs, self.top_k, self.num_experts).to(
                        pooled.dtype
                    )
                )
            gates_by_modality[modality] = layer_gates
        stacked = torch.stack(probs_all, dim=0)
        lb_loss, entropy = _balance_terms(stacked, self.num_experts)
        aux = self.loss_lambda_aux * lb_loss - self.loss_lambda_entropy * entropy
        if warmup_scale is not None:
            aux = aux * warmup_scale
        elif self.aux_warmup_steps > 0:
            warmup = (self.aux_step.to(dtype=aux.dtype) / self.aux_warmup_steps).clamp(
                max=1.0
            )
            aux = aux * warmup
        if not self.training:
            return (gates_by_modality, aux.to(pooled.dtype), {})
        if warmup_scale is None:
            self.aux_step += 1
        usage = stacked.mean(dim=(0, 1))
        # Detached device tensors: logging must not force a host sync per forward.
        stats = {
            "video_moe_lb": lb_loss.detach(),
            "video_moe_gate_entropy": entropy.detach(),
            "video_moe_gate_entropy_max": float(math.log(self.num_experts)),
            "video_moe_gate_batch_std": stacked.std(dim=1, unbiased=False).mean().detach(),
            "video_moe_usage_max": usage.max().detach(),
            "video_moe_usage_min": usage.min().detach(),
        }
        if warmup_scale is not None:
            stats["video_moe_warmup_scale"] = warmup_scale.detach()
        return (gates_by_modality, aux.to(pooled.dtype), stats)


def convert_video_dit_to_moe(
    video_expert: nn.Module, moe_cfg: Dict[str, Any], modalities: Sequence[str]
) -> None:
    """Replace the dense FFN of the selected blocks with upcycled MoE FFNs.

    Must run **after** the dense pretrained backbone has been loaded so every
    expert can be initialised from the trained weights.
    """
    layers: Sequence[int] = moe_cfg["moe_layers"]
    num_layers = len(video_expert.blocks)
    invalid = [i for i in layers if i < 0 or i >= num_layers]
    if invalid:
        raise ValueError(
            f"`moe.moe_layers` entries {invalid} are out of range for a video expert with {num_layers} layers."
        )
    if not modalities:
        raise ValueError("`modalities` cannot be empty when enabling the video MoE.")
    hidden_dim = int(video_expert.hidden_dim)
    num_experts = int(moe_cfg["num_experts"])
    noise_std = float(moe_cfg["init_noise_std"])
    routing = str(moe_cfg["routing"])
    for slot_idx, layer_idx in enumerate(layers):
        block = video_expert.blocks[layer_idx]
        dense = block.ffn
        if not isinstance(dense, nn.Sequential):
            raise ValueError(
                f"Expected a dense `nn.Sequential` FFN at layer {layer_idx}, got {type(dense)}"
            )
        ref = dense[0].weight
        moe_ffn = VideoMoEFFN(
            hidden_dim=hidden_dim,
            ffn_dim=int(block.ffn_dim),
            num_experts=num_experts,
            slot_idx=slot_idx,
            use_shared_expert=bool(moe_cfg["use_shared_expert"]),
            init_noise_std=noise_std,
        ).to(device=ref.device, dtype=ref.dtype)
        dense_weights = {
            "0.weight": dense[0].weight,
            "0.bias": dense[0].bias,
            "2.weight": dense[2].weight,
            "2.bias": dense[2].bias,
        }
        for expert_idx, expert in enumerate(moe_ffn.experts):
            _copy_dense_into(
                expert, dense_weights, noise_std, _upcycle_seed(slot_idx, expert_idx)
            )
        if moe_ffn.shared_expert is not None:
            _copy_dense_into(moe_ffn.shared_expert, dense_weights, 0.0, 0)
        block.ffn = moe_ffn
    video_expert.moe_layers = list(layers)
    video_expert.moe_modalities = list(modalities)
    router = VideoMoERouter(
        cond_dim=int(video_expert.hidden_dim),
        num_experts=num_experts,
        num_moe_layers=len(layers),
        modalities=modalities,
        top_k=int(moe_cfg["top_k"]),
        loss_lambda_aux=float(moe_cfg["loss_lambda_aux"]),
        loss_lambda_entropy=float(moe_cfg["loss_lambda_entropy"]),
        aux_warmup_steps=int(moe_cfg["aux_warmup_steps"]),
    )
    ref_param = next(video_expert.parameters())
    video_expert.moe_router = router.to(device=ref_param.device, dtype=ref_param.dtype)
    logger.info(
        "Video MoE enabled: routing=%s, layers=%s, modalities=%s, num_experts=%d, top_k=%d, shared_expert=%s, init_noise_std=%.4g (upcycled from dense FFN). MoE-layer FFN compute scales with num_experts.",
        routing,
        list(layers),
        list(modalities),
        num_experts,
        int(moe_cfg["top_k"]),
        bool(moe_cfg["use_shared_expert"]),
        noise_std,
    )


def video_shared_expert_usage(video_expert: nn.Module) -> dict:
    """Shared-expert weight of the video MoE layers, prefixed for logging.

    Approaching 1.0 means the routed experts are ignored and the mixture has
    collapsed back to a single dense FFN.
    """
    usage = shared_expert_usage(video_expert)
    return {f"video_{key}": value for (key, value) in usage.items()}
