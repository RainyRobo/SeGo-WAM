from __future__ import annotations
from typing import Dict, Optional
import torch
import torch.nn as nn
from .moe_helpers import ExpertFFN
from .wan_video_dit import flash_attention, modulate, rope_apply
from .masked_attention import MaskPartitionCache, partitioned_attention
from wam.utils.logging_config import get_logger

logger = get_logger(__name__)


class MoT(nn.Module):

    def __init__(
        self, mixtures: Dict[str, nn.Module], mot_checkpoint_mixed_attn: bool = True
    ):
        super().__init__()
        if not mixtures:
            raise ValueError("`mixtures` cannot be empty.")
        if "video" not in mixtures or "action" not in mixtures:
            raise ValueError(
                "`mixtures` must include both 'video' and 'action' experts."
            )
        self.mixtures = nn.ModuleDict(mixtures)
        self.expert_order = list(self.mixtures.keys())
        self.mot_checkpoint_mixed_attn = mot_checkpoint_mixed_attn
        self.partition_masked_attention = False
        self._mask_partition_cache = MaskPartitionCache()
        if mot_checkpoint_mixed_attn:
            logger.info(
                "Using gradient checkpointing for mixture attention. This will save memory but use more computation."
            )
        first_expert = self.mixtures[self.expert_order[0]]
        self.num_layers = len(first_expert.blocks)
        self.num_heads = first_expert.num_heads
        self.attn_head_dim = first_expert.attn_head_dim
        for name in self.expert_order[1:]:
            expert = self.mixtures[name]
            if len(expert.blocks) != self.num_layers:
                raise ValueError(
                    f"All experts must have same number of layers; got {self.num_layers} and {len(expert.blocks)}"
                )
            if expert.num_heads != self.num_heads:
                raise ValueError(
                    f"All experts must have same num_heads; got {self.num_heads} and {expert.num_heads}"
                )
            if expert.attn_head_dim != self.attn_head_dim:
                raise ValueError(
                    f"All experts must have same attn_head_dim; got {self.attn_head_dim} and {expert.attn_head_dim}"
                )
        logger.info(
            f"Initialized MoT with experts: {self.expert_order}, num_layers={self.num_layers}"
        )
        for name in self.expert_order:
            expert = self.mixtures[name]
            logger.info(
                f"  Expert '{name}': num_params={sum((p.numel() for p in expert.parameters())) / 1000000000.0:.2f} B"
            )

    @staticmethod
    def _project_qkv(block, x, shift, scale, freqs):
        attn_input = modulate(block.norm1(x), shift, scale)
        q = block.self_attn.norm_q(block.self_attn.q(attn_input))
        k = block.self_attn.norm_k(block.self_attn.k(attn_input))
        v = block.self_attn.v(attn_input)
        return (
            rope_apply(q, freqs, block.num_heads),
            rope_apply(k, freqs, block.num_heads),
            v,
        )

    @staticmethod
    def _split_modulation(block, t_mod: torch.Tensor):
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1
        base_mod = block.modulation.to(dtype=t_mod.dtype, device=t_mod.device)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            base_mod + t_mod
        ).chunk(6, dim=chunk_dim)
        if has_seq:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2),
                scale_msa.squeeze(2),
                gate_msa.squeeze(2),
                shift_mlp.squeeze(2),
                scale_mlp.squeeze(2),
                gate_mlp.squeeze(2),
            )
        return (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)

    def _mixed_attention(
        self,
        q_cat: torch.Tensor,
        k_cat: torch.Tensor,
        v_cat: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        attn_mask = attention_mask.to(device=q_cat.device)
        plan = (
            self._mask_partition_cache.get(attention_mask)
            if self.partition_masked_attention
            else None
        )

        def _forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            if plan is not None:
                return partitioned_attention(q, k, v, self.num_heads, plan)
            return flash_attention(
                q=q, k=k, v=v, num_heads=self.num_heads, ctx_mask=attn_mask
            )

        if self.mot_checkpoint_mixed_attn and self.training:
            return torch.utils.checkpoint.checkpoint(
                _forward, q_cat, k_cat, v_cat, use_reentrant=False
            )
        return _forward(q_cat, k_cat, v_cat)

    @staticmethod
    def _apply_expert_post_block(
        block,
        residual_x: torch.Tensor,
        mixed_attn_out: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        x = block.gate(residual_x, gate_msa, block.self_attn.o(mixed_attn_out))
        if context_payload is not None:
            context = context_payload.get("context")
            if context is not None:
                context_mask = context_payload.get("mask")
                if context_mask is not None and context_mask.dim() == 3:
                    context_mask = context_mask.unsqueeze(1)
                x = x + block.cross_attn(block.norm3(x), context, ctx_mask=context_mask)
        mlp_input = modulate(block.norm2(x), shift_mlp, scale_mlp)
        if isinstance(block.ffn, ExpertFFN):
            ffn_out = block.ffn(mlp_input, context_payload)
        else:
            ffn_out = block.ffn(mlp_input)
        return block.gate(x, gate_mlp, ffn_out)

    def _build_expert_attention_io(
        self, expert, block, x: torch.Tensor, freqs: torch.Tensor, t_mod: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
    ]:
        """Build per-expert attention tensors and post-block states.

        Args:
            expert: Expert module that owns this `block`; only used to read
                `use_gradient_checkpointing`.
            block: Transformer block for current layer (`expert.blocks[layer_idx]`).
            x: Current expert tokens, shape [B, S, D].
            freqs: RoPE frequencies aligned with token sequence, shape [S, 1, rope_dim].
            t_mod: Time modulation tensor for this expert/layer.

        Returns:
            q: Query after q-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            k: Key after k-proj, RMSNorm, and RoPE, shape [B, S, H*Dh].
            v: Value after v-proj, shape [B, S, H*Dh].
            residual_x: Original input `x` for residual path in post block.
            gate_msa: Gating tensor for self-attention residual branch.
            shift_mlp: Shift tensor for MLP modulation.
            scale_mlp: Scale tensor for MLP modulation.
            gate_mlp: Gating tensor for MLP residual branch.
            use_gradient_checkpointing: Whether this expert enables checkpointing.
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self._split_modulation(block, t_mod)
        )
        use_gradient_checkpointing = bool(
            getattr(expert, "use_gradient_checkpointing", False)
        )
        def _project(_x, _shift, _scale):
            return self._project_qkv(block, _x, _shift, _scale, freqs)

        if use_gradient_checkpointing and self.training:
            q, k, v = torch.utils.checkpoint.checkpoint(
                _project, x, shift_msa, scale_msa, use_reentrant=False
            )
        else:
            q, k, v = _project(x, shift_msa, scale_msa)
        return (
            q,
            k,
            v,
            x,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            use_gradient_checkpointing,
        )

    def _apply_post_with_optional_checkpoint(
        self,
        block,
        residual_x: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        use_gradient_checkpointing: bool,
        mixed_slice: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        """Apply post-attention computations, with optional checkpointing.

        Args:
            block: Transformer block for current layer.
            residual_x: Residual input tokens before attention update, shape [B, S, D].
            gate_msa: Gating tensor used after mixed self-attention.
            shift_mlp: Shift tensor for MLP input modulation.
            scale_mlp: Scale tensor for MLP input modulation.
            gate_mlp: Gating tensor used after MLP.
            use_gradient_checkpointing: If True and training, checkpoint this post block.
            mixed_slice: Mixed-attention output for this expert, shape [B, S, H*Dh].
            context_payload: Optional dict for cross-attention.
                - `context`: encoder states [B, L, D]
                - `mask`: attention mask [B, S, L] or [B, 1, S, L]

        Returns:
            Updated expert tokens.
        """

        def _post_fn(
            _mixed_slice: torch.Tensor,
            _x: torch.Tensor,
            _gate_msa: torch.Tensor,
            _shift_mlp: torch.Tensor,
            _scale_mlp: torch.Tensor,
            _gate_mlp: torch.Tensor,
            _block=block,
            _context_payload=context_payload,
        ) -> torch.Tensor:
            return self._apply_expert_post_block(
                block=_block,
                residual_x=_x,
                mixed_attn_out=_mixed_slice,
                gate_msa=_gate_msa,
                shift_mlp=_shift_mlp,
                scale_mlp=_scale_mlp,
                gate_mlp=_gate_mlp,
                context_payload=_context_payload,
            )

        if use_gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(
                _post_fn,
                mixed_slice,
                residual_x,
                gate_msa,
                shift_mlp,
                scale_mlp,
                gate_mlp,
                use_reentrant=False,
            )
        return _post_fn(
            mixed_slice, residual_x, gate_msa, shift_mlp, scale_mlp, gate_mlp
        )

    def forward_multi_modal(
        self,
        embeds_all: Dict[str, torch.Tensor],
        order,
        attention_mask: torch.Tensor,
        freqs_all: Dict[str, torch.Tensor],
        context_all: Dict[str, Optional[dict]],
        t_mod_all: Dict[str, torch.Tensor],
    ):
        """Joint forward for an arbitrary set of visual streams + action.

        Generalizes `forward_with_semantic` to any subset of visual streams
        (``video``/``depth``/``semantic``) plus ``action``, processed in the
        given ``order``. Every visual stream is routed through the **video
        expert's** shared block weights (no extra transformer params), while
        ``action`` uses the action expert. Each layer runs one masked mixed
        attention over the concatenated streams.

        Args:
            embeds_all: dict of tokens keyed by every name in ``order``.
            order: ordered stream names, e.g. ``["video","depth","semantic","action"]``.
            attention_mask: [S, S] joint attention mask.
            freqs_all/context_all/t_mod_all: per-stream RoPE freqs / cross-attn
                payloads / time modulation.
        """
        order = list(order)
        for name in order:
            if name not in embeds_all:
                raise ValueError(
                    f"`forward_multi_modal` requires stream `{name}` in embeds_all."
                )
        if "action" not in order:
            raise ValueError("`forward_multi_modal` requires an `action` stream.")
        expert_for = {
            name: (
                self.mixtures["action"] if name == "action" else self.mixtures["video"]
            )
            for name in order
        }
        tokens_all = {k: v for (k, v) in embeds_all.items()}
        checkpoint_layer = self.training and self.mot_checkpoint_mixed_attn
        for layer_idx in range(self.num_layers):

            def run_layer(*inputs, _layer=layer_idx, _mask=attention_mask):
                layer_tokens = dict(zip(order, inputs))
                q_chunks, k_chunks, v_chunks = ([], [], [])
                cached = {}
                seq_lens = []
                for name in order:
                    expert = expert_for[name]
                    io = self._build_expert_attention_io(
                        expert=expert,
                        block=expert.blocks[_layer],
                        x=layer_tokens[name],
                        freqs=freqs_all[name],
                        t_mod=t_mod_all[name],
                    )
                    q, k, v = io[:3]
                    q_chunks.append(q)
                    k_chunks.append(k)
                    v_chunks.append(v)
                    cached[name] = io
                    seq_lens.append(layer_tokens[name].shape[1])
                q_cat = torch.cat(q_chunks, dim=1)
                if _mask.shape[0] != q_cat.shape[1]:
                    raise ValueError("Multi-modal attention mask seq length mismatch")
                mixed = self._mixed_attention(
                    q_cat, torch.cat(k_chunks, dim=1), torch.cat(v_chunks, dim=1), _mask
                )
                outputs = []
                start = 0
                for name, length in zip(order, seq_lens):
                    _, _, _, residual, gate_msa, shift_mlp, scale_mlp, gate_mlp, cp = (
                        cached[name]
                    )
                    out = self._apply_post_with_optional_checkpoint(
                        block=expert_for[name].blocks[_layer],
                        residual_x=residual,
                        gate_msa=gate_msa,
                        shift_mlp=shift_mlp,
                        scale_mlp=scale_mlp,
                        gate_mlp=gate_mlp,
                        use_gradient_checkpointing=cp,
                        mixed_slice=mixed[:, start : start + length],
                        context_payload=context_all.get(name),
                    )
                    outputs.append(out)
                    start += length
                return tuple(outputs)

            inputs = tuple((tokens_all[name] for name in order))
            if checkpoint_layer:
                outputs = torch.utils.checkpoint.checkpoint(
                    run_layer, *inputs, use_reentrant=False
                )
            else:
                outputs = run_layer(*inputs)
            tokens_all = dict(zip(order, outputs))
        return tokens_all
