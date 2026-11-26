"""Build the frozen S-VAE from public structure and tensor state."""

from pathlib import Path
from .model import SVAE

MODEL_KEYS = (
    "input_dim",
    "latent_dim",
    "num_heads",
    "num_layers",
    "intermediate_size",
    "dropout",
)


def create_compressor(config):
    return SVAE(**{k: config[k] for k in MODEL_KEYS if k in config})


def build_compressor(semantic, *, pretrained=True):
    config = semantic["compression"]
    model = create_compressor(config.get("model_config") or {})
    path = config.get("weights_path") if pretrained else None
    if path:
        path = Path(path).expanduser()
        from safetensors.torch import load_file

        state = load_file(str(path))
        model.load_state_dict(state, strict=True)
    return model.freeze(), bool(path)
