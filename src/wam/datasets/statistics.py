"""Numerical action and state statistics for training and inference."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import torch

EPS = 1e-8


def numerical_statistics(statistics: Mapping) -> dict:
    """Keep only the two global moments used by the policy, as CPU tensors."""
    result = {}
    for field in ("action", "state"):
        moments = statistics[field]["default"]
        result[field] = {"default": {}}
        for name in ("global_mean", "global_std"):
            value = torch.as_tensor(moments[name], dtype=torch.float32, device="cpu").clone()
            if value.shape != (14,) or not torch.isfinite(value).all():
                raise ValueError(f"{field}.{name} must contain 14 finite numbers")
            if name == "global_std" and (value < 0).any():
                raise ValueError(f"{field}.{name} must be nonnegative")
            result[field]["default"][name] = value
    return result


def load_statistics(path: str | Path) -> dict:
    """Read the numerical statistics accompanying a model."""
    with Path(path).open(encoding="utf-8") as handle:
        return numerical_statistics(json.load(handle))


def save_statistics(statistics: Mapping, path: str | Path) -> None:
    """Write global means/stds only; extra fields are never serialized."""
    values = numerical_statistics(statistics)
    data = {field: {"default": {name: tensor.tolist() for name, tensor in moments["default"].items()}}
            for field, moments in values.items()}
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def normalize(value: torch.Tensor, moments: Mapping) -> torch.Tensor:
    """Z-score with the original epsilon, without clipping."""
    mean = torch.as_tensor(moments["global_mean"], device=value.device, dtype=value.dtype)
    std = torch.as_tensor(moments["global_std"], device=value.device, dtype=value.dtype)
    return (value - mean) / (std + EPS)


def denormalize(value: torch.Tensor, moments: Mapping) -> torch.Tensor:
    mean = torch.as_tensor(moments["global_mean"], device=value.device, dtype=value.dtype)
    std = torch.as_tensor(moments["global_std"], device=value.device, dtype=value.dtype)
    return value * (std + EPS) + mean


def fit_statistics(episodes, action_horizon: int = 32) -> dict:
    """Fit the original equal-episode global moments using training parquet only.

    Each episode supplies (action, state) in physical units. Actions include
    every padded sliding window. States contribute each raw row once. Variance
    within an episode uses Bessel's correction, matching the original loader.
    """
    sums = {field: None for field in ("action", "state")}
    squares = dict(sums)
    count = 0
    for action, state in episodes:
        action, state = action.float(), state.float()
        rows = torch.arange(len(action))[:, None] + torch.arange(action_horizon)[None]
        windows = action[rows.clamp_max(len(action) - 1)]
        for field, value in (("action", windows), ("state", state[:, None])):
            mean = value.mean(0)
            variance = value.var(0, correction=1 if len(value) > 1 else 0)
            # Retain equal weights per episode and per horizon position.
            mean = mean.double()
            first = mean.mean(0)
            second = (variance.double() + mean.square()).mean(0)
            sums[field] = first if sums[field] is None else sums[field] + first
            squares[field] = second if squares[field] is None else squares[field] + second
        count += 1
    if not count:
        raise ValueError("No training episodes available for normalization")
    return {field: {"default": {
                "global_mean": (sums[field] / count).float(),
                "global_std": (squares[field] / count - (sums[field] / count).square()).clamp_min(0).sqrt().float(),
            }} for field in sums}
