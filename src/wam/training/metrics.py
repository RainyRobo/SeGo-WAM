"""Detached, local training diagnostics; no remote tracking dependency."""
import json
import math
from pathlib import Path

import torch


class StepMetrics:
    def __init__(self):
        self.sums = {}
        self.counts = {}

    def add(self, loss, components):
        for key, value in {"loss": loss, **components}.items():
            if not torch.is_tensor(value):
                if not isinstance(value, (int, float)):
                    continue
                value = loss.new_tensor(value)
            if value.numel() != 1:
                continue
            value = value.detach().float().reshape(())
            self.sums[key] = self.sums[key] + value if key in self.sums else value.clone()
            self.counts[key] = self.counts.get(key, 0) + 1

    def finish(self, accelerator):
        values = {}
        for key in sorted(self.sums):
            value = accelerator.reduce(self.sums[key] / self.counts[key], reduction="mean")
            values[key] = float(value.item())
        self.sums.clear()
        self.counts.clear()
        return values


def write_metrics(path, values):
    # JSON null makes non-finite diagnostics visible without producing invalid JSON.
    values = {
        key: None if isinstance(value, float) and not math.isfinite(value) else value
        for key, value in values.items()
    }
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(values, allow_nan=False) + "\n")
