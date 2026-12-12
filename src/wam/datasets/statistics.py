"""Numerical action and state statistics for training and inference."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import torch

EPS = 1e-8
MOMENTS = {
    "zscore": ("global_mean", "global_std"),
    "minmax": ("global_min", "global_max"),
}


def _mode(moments):
    if all(name in moments for name in MOMENTS["minmax"]):
        return "minmax"
    if all(name in moments for name in MOMENTS["zscore"]):
        return "zscore"
    raise ValueError("Statistics need either global_min/global_max or global_mean/global_std")


def numerical_statistics(statistics: Mapping, *, dimension=None, mode=None) -> dict:
    """Keep only the numerical moments used by the policy, as CPU tensors.

    RoboTwin uses 14-component z-score moments. LIBERO uses 7/8-component
    global min/max moments; its dimension is inferred from the vectors.
    """
    result = {}
    for field in ("action", "state"):
        entry = statistics[field]
        moments = entry["default"] if "default" in entry else entry
        chosen = mode or _mode(moments)
        names = MOMENTS[chosen]
        values = {}
        for name in names:
            tensor = torch.as_tensor(moments[name], dtype=torch.float32, device="cpu").clone()
            if tensor.ndim != 1 or not torch.isfinite(tensor).all():
                raise ValueError(f"{field}.{name} must contain a finite 1-D vector")
            if name == "global_std" and (tensor < 0).any():
                raise ValueError(f"{field}.{name} must be nonnegative")
            values[name] = tensor
        if values[names[0]].shape != values[names[1]].shape:
            raise ValueError(f"{field} moment shapes differ")
        if chosen == "minmax" and (values[names[1]] < values[names[0]]).any():
            raise ValueError(f"{field}.global_max must not be below global_min")
        size = int(values[names[0]].shape[0])
        expected = (14 if dimension is None else int(dimension)) if chosen == "zscore" else (
            int(dimension) if dimension is not None else size
        )
        if size != expected:
            raise ValueError(f"{field} must contain {expected} numbers, got {size}")
        result[field] = {"default": values}
    return result


def load_statistics(path: str | Path) -> dict:
    """Read the numerical statistics accompanying a model."""
    with Path(path).open(encoding="utf-8") as handle:
        return numerical_statistics(json.load(handle))


def save_statistics(statistics: Mapping, path: str | Path) -> None:
    """Write numerical moments only; extra fields are never serialized."""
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


def minmax_parameters(statistics: Mapping, field: str, dimension: int):
    """Affine map to [-1, 1] used by the LIBERO reference normalization."""
    moments = statistics[field]["default"]
    low = torch.as_tensor(moments["global_min"], dtype=torch.float32)
    high = torch.as_tensor(moments["global_max"], dtype=torch.float32)
    if (low.shape != (dimension,) or high.shape != (dimension,)
            or not torch.isfinite(low).all() or not torch.isfinite(high).all()
            or (high < low).any()):
        raise ValueError(f"Invalid {field} min/max statistics")
    span = high - low
    ignored = span < 1e-4
    span = span.clone()
    span[ignored] = 2.0
    scale = 2.0 / span
    offset = -1.0 - scale * low
    offset[ignored] = -low[ignored]
    return scale, offset


def normalize_minmax(value, scale, offset):
    return torch.as_tensor(value, dtype=torch.float32) * scale + offset


def denormalize_minmax(value, scale, offset):
    return (torch.as_tensor(value, dtype=torch.float32) - offset) / scale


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


def fit_minmax_statistics(episodes, action_horizon: int = 32) -> dict:
    """Fit global min/max moments for the LIBERO normalization contract."""
    low = {field: None for field in ("action", "state")}
    high = dict(low)
    for action, state in episodes:
        action, state = action.float(), state.float()
        rows = torch.arange(len(action))[:, None] + torch.arange(action_horizon)[None]
        windows = action[rows.clamp_max(len(action) - 1)]
        for field, value in (("action", windows), ("state", state[:, None])):
            value_min, value_max = value.amin(dim=(0, 1)), value.amax(dim=(0, 1))
            low[field] = value_min if low[field] is None else torch.minimum(low[field], value_min)
            high[field] = value_max if high[field] is None else torch.maximum(high[field], value_max)
    if low["action"] is None:
        raise ValueError("No training episodes available for normalization")
    return {field: {"default": {"global_min": low[field], "global_max": high[field]}}
            for field in ("action", "state")}
