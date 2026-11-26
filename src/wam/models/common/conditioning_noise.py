"""Training-only regularization of independently encoded current conditions."""

import torch


def perturb_condition(condition, config, *, stream, training):
    """Mix scale-matched noise without modifying condition/target tensor aliases.

    One independent gate/alpha per sample and modality. Statistics depend only
    on the current condition; disabled and evaluation paths consume no RNG.
    """
    if (
        condition is None
        or config is None
        or (not training)
        or (not config["enabled"])
        or (not config.get(stream, False))
        or (config["probability"] == 0)
        or (config["alpha_max"] == 0)
    ):
        return condition
    if (
        condition.ndim != 5
        or condition.shape[2] != 1
        or (not condition.is_floating_point())
    ):
        raise ValueError("Condition noise expects float [B,C,1,H,W] current conditions")
    shape = (condition.shape[0], 1, 1, 1, 1)
    selected = torch.rand(shape, device=condition.device) < config["probability"]
    if not selected.any():
        return condition
    alpha = torch.rand(shape, device=condition.device) * config["alpha_max"]
    current = condition.float()
    mean = current.mean(dim=(1, 2, 3, 4), keepdim=True)
    scale = current.std(dim=(1, 2, 3, 4), keepdim=True, unbiased=False)
    noise = torch.randn_like(current) * scale + mean
    mixed = ((1 - alpha) * current + alpha * noise).to(condition.dtype)
    return torch.where(selected, mixed, condition)
