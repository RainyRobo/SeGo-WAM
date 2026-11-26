"""Evaluate block masks without materializing a dense attention score matrix.

Rows with identical allowed keys share one ordinary SDPA call. Keys are selected
before softmax, so this is the same normalization as the original masked call.
Complex masks retain the original implementation.
"""

from __future__ import annotations

import logging
import weakref

import torch

from .wan_video_dit import flash_attention

logger = logging.getLogger(__name__)

_group_limit_warned: set = set()


def compile_mask_partition(mask: torch.Tensor, max_groups: int = 32):
    if mask.ndim != 2 or mask.dtype != torch.bool:
        return None
    rows = mask.detach().to(device="cpu")
    changes = (rows[1:] != rows[:-1]).any(dim=1).nonzero().flatten().tolist()
    if len(changes) + 1 > max_groups:
        # e.g. per_frame_causal intra-stream masks with T' >= ~11 latent
        # frames across several streams. Semantics are identical on the dense
        # path; only the partitioned kernel's speedup is lost, so warn once
        # per mask shape instead of falling back silently.
        shape = tuple(mask.shape)
        if shape not in _group_limit_warned:
            _group_limit_warned.add(shape)
            logger.warning(
                "partitioned attention: mask %s has %d row groups (> %d); "
                "falling back to the dense masked path (identical results, slower)",
                shape,
                len(changes) + 1,
                max_groups,
            )
        return None
    boundaries = [0, *(i + 1 for i in changes), rows.shape[0]]
    groups = []
    for start, end in zip(boundaries, boundaries[1:]):
        padded = torch.cat(
            (
                torch.zeros(1, dtype=torch.bool),
                rows[start],
                torch.zeros(1, dtype=torch.bool),
            )
        )
        edges = (padded[1:] != padded[:-1]).nonzero().flatten().tolist()
        groups.append((start, end, tuple(zip(edges[::2], edges[1::2]))))
    return tuple(groups)


class MaskPartitionCache:
    """Reuse the plan across layers without retaining GPU masks or graphs."""

    def __init__(self):
        self.entries = {}

    def get(self, mask):
        # Fixed inference masks are immutable and have no version counter.
        key = (id(mask), None if mask.is_inference() else mask._version)
        entry = self.entries.get(key)
        if entry is not None and entry[0]() is mask:
            return entry[1]
        self.entries = {k: v for k, v in self.entries.items() if v[0]() is not None}
        if len(self.entries) >= 4:
            self.entries.clear()
        plan = compile_mask_partition(mask)
        self.entries[key] = (weakref.ref(mask), plan)
        return plan


def partitioned_attention(q, k, v, num_heads, plan):
    outputs = []
    for start, end, ranges in plan:
        query = q[:, start:end]
        if not ranges:
            # Preserve the zero gradient to K/V of a fully masked query block.
            outputs.append(query * 0 + k[:, :0].sum() + v[:, :0].sum())
            continue
        if ranges == ((0, k.shape[1]),):
            keys, values = k, v
        else:
            keys = torch.cat([k[:, lo:hi] for lo, hi in ranges], dim=1)
            values = torch.cat([v[:, lo:hi] for lo, hi in ranges], dim=1)
        outputs.append(flash_attention(query, keys, values, num_heads))
    return torch.cat(outputs, dim=1)
