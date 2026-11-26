"""Tensor-only local asset reading."""

from pathlib import Path
import torch


def load_state_dict(file_path, torch_dtype=None, device="cpu"):
    if isinstance(file_path, (tuple, list)):
        state = {}
        for path in file_path:
            state.update(load_state_dict(path, torch_dtype=torch_dtype, device=device))
        return state
    path = Path(file_path).expanduser()
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path), device=str(device))
    else:
        state = torch.load(path, map_location=device, weights_only=True, mmap=True)
    if torch_dtype is not None:
        state = {k: v.to(dtype=torch_dtype) for k, v in state.items()}
    return state
