"""Inference-only reuse of the previous MoT prediction when it has stopped changing.

Same rule as OpenWAM's DiT velocity cache: compare the last two *computed*
predictions; when they are nearly parallel, reuse the latest one for the next
denoising step instead of running the transformer. Here one MoT forward predicts
the world streams and the action together, so every compared stream (action
included) must be stable. This approximates the sampler and can change actions;
its settings are supplied by the inference configuration.
"""

from __future__ import annotations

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
        self._last = None
        self._skips_left = None

    def predict_batch(self, compute, batch_size):
        """Compute only rows that need fresh predictions; return all rows in order."""
        self.total_steps += batch_size
        if self._skips_left is None:
            self._skips_left = [0] * batch_size
        rows = [i for i, remaining in enumerate(self._skips_left) if remaining == 0]
        self.total_skips += batch_size - len(rows)
        self._skips_left = [max(remaining - 1, 0) for remaining in self._skips_left]
        if not rows:
            return self._last

        all_rows = len(rows) == batch_size
        selection = None if all_rows else torch.tensor(rows, device=next(
            value.device for value in self._last.values() if value is not None
        ))
        fresh = compute(selection)
        if self._last is not None:
            keys = [k for k in COMPARED_KEYS if fresh.get(k) is not None]
            if keys and keys == [k for k in COMPARED_KEYS if self._last.get(k) is not None]:
                similarities = []
                for key in keys:
                    previous = self._last[key] if all_rows else self._last[key][selection]
                    previous = previous.reshape(len(rows), -1).float()
                    current = fresh[key].reshape(len(rows), -1).float()
                    similarities.append(F.cosine_similarity(previous, current, dim=1))
                stable = (torch.stack(similarities) >= self.cosine_threshold).all(dim=0)
                for row, reusable in zip(rows, stable.tolist()):
                    if reusable:
                        self._skips_left[row] = self.max_skips

        if all_rows:
            self._last = fresh
        else:
            self._last = {
                key: self._last[key].index_copy(0, selection, value) if value is not None else None
                for key, value in fresh.items()
            }
        return self._last

    def predict(self, compute):
        return self.predict_batch(lambda rows: compute(), 1)
