"""Save and restore SeGo-WAM parameters without training metadata.

The frozen depth VAE is loaded from the official PrismWAM release and is not
stored in SeGo-WAM packages.
"""
from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

import torch
from safetensors import safe_open
from safetensors.torch import save_file


MODULE_NAMES = (
    "mot", "proprio_encoder", "depth_stream_projection",
    "semantic_stream_projection", "semantic_compressor", "vae",
    "text_encoder", "semantic_encoder",
)


def is_training_counter(key):
    return key.rsplit(".", 1)[-1] in {"aux_step", "moe_aux_step"}


def checkpoint_modules(model):
    """Visit each network once, including frozen networks outside state_dict."""
    modules = {}
    for name in MODULE_NAMES:
        module = getattr(model, name, None)
        if module is not None:
            if name == "semantic_encoder":
                name, module = "semantic_encoder.model", module.model
            modules[name] = module
    return modules


def model_tensors(model):
    tensors = {
        f"{name}.{key}": value
        for name, module in checkpoint_modules(model).items()
        for key, value in module.state_dict().items()
        if not is_training_counter(key)
    }
    # Include numerical latent scaling, also for codecs with plain attributes.
    for name in ("vae",):
        module = getattr(model, name, None)
        if module is not None:
            for key in ("mean", "std"):
                tensors[f"{name}.{key}"] = getattr(module, key)
    return tensors


def save_tensors(tensors, path):
    """Write a tensor-only safetensors file atomically, with no header metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        save_file({key: value.detach().cpu().contiguous()
                   for key, value in tensors.items() if not is_training_counter(key)},
                  str(temporary))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_model(model, path):
    """Save trainable and frozen parameters; optimizer state is saved separately."""
    save_tensors(model_tensors(model), path)


def load_model(model, path, assign=False):
    """Restore the fixed model, using strict PyTorch key and shape matching.

    ``assign=True`` materializes a model constructed on the meta device. Call
    this before creating an optimizer.
    """
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        expected = model_tensors(model)
        incoming = set(handle.keys())
        if incoming != set(expected):
            raise RuntimeError(
                f"Weight keys differ: missing={sorted(set(expected) - incoming)}, "
                f"unexpected={sorted(incoming - set(expected))}"
            )
        # Check the entire inventory before mutating any module.
        for key, value in expected.items():
            if tuple(handle.get_slice(key).get_shape()) != tuple(value.shape):
                raise RuntimeError(f"Weight shape differs at {key}")
        for name, module in checkpoint_modules(model).items():
            state = {key: (torch.zeros_like(value, device="cpu")
                           if is_training_counter(key)
                           else handle.get_tensor(f"{name}.{key}"))
                     for key, value in module.state_dict().items()}
            module.load_state_dict(state, strict=True, assign=assign)
        for name in ("vae",):
            module = getattr(model, name, None)
            if module is not None:
                module.mean = handle.get_tensor(f"{name}.mean")
                module.std = handle.get_tensor(f"{name}.std")
                if not isinstance(getattr(type(module), "scale", None), property):
                    module.scale = [module.mean, module.std.reciprocal()]
    if getattr(model, "semantic_compressor", None) is not None:
        model._semantic_compressor_ready = True
        model.semantic_compressor.eval().requires_grad_(False)
    return model
