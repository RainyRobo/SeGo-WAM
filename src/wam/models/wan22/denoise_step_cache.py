"""Inference-only reuse of the previous MoT prediction when it has stopped changing.

Same rule as OpenWAM's DiT velocity cache: compare the last two *computed*
predictions; when they are nearly parallel, reuse the latest one for the next
denoising step instead of running the transformer. Here one MoT forward predicts
the world streams and the action together, so every compared stream (action
included) must be stable. This approximates the sampler and can change actions;
its settings are supplied by the inference configuration.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F

COMPARED_KEYS = ("pred_action", "pred_depth", "pred_sem_x0", "pred_video")


class DenoiseStepCache:
    def __init__(self, cosine_threshold: float = 0.99, max_skips: int = 3):
        self.cosine_threshold = float(cosine_threshold)
        self.max_skips = int(max_skips)
        self.total_steps = 0
        self.total_skips = 0
        self.reset()

    def reset(self) -> None:
        """Forget predictions; call at the start of every sampling run."""
        self._prev: Optional[Dict[str, torch.Tensor]] = None
        self._last: Optional[Dict[str, Optional[torch.Tensor]]] = None
        self._consecutive = 0

    @staticmethod
    def _signature(preds) -> Dict[str, torch.Tensor]:
        return {
            key: preds[key].detach().flatten().float()
            for key in COMPARED_KEYS
            if preds.get(key) is not None
        }

    def _stable(self) -> bool:
        if (
            self._prev is None
            or self._last is None
            or self._consecutive >= self.max_skips
        ):
            return False
        last = self._signature(self._last)
        if last.keys() != self._prev.keys():
            return False
        for key, current in last.items():
            if (
                F.cosine_similarity(
                    self._prev[key].unsqueeze(0), current.unsqueeze(0)
                ).item()
                < self.cosine_threshold
            ):
                return False
        return True

    def predict(self, compute):
        """Return `compute()`'s predictions, or the latest ones when stable."""
        self.total_steps += 1
        if self._stable():
            self._consecutive += 1
            self.total_skips += 1
            return self._last
        preds = compute()
        self._prev = self._signature(self._last) if self._last is not None else None
        self._last = preds
        self._consecutive = 0
        return preds
