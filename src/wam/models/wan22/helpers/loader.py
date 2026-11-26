"""Wan components from explicit local directories or Hugging Face assets."""

from dataclasses import dataclass
from pathlib import Path
import os
import torch
from .io import load_state_dict
from ..wan_video_dit import WanVideoDiT
from ..wan_video_vae import WanVideoVAE38
from ..wan_video_text_encoder import WanTextEncoder, HuggingfaceTokenizer


@dataclass
class Wan22LoadedComponents:
    dit: object
    vae: object
    text_encoder: object
    tokenizer: object
    dit_path: object = None
    vae_path: object = None
    text_encoder_path: object = None
    tokenizer_path: object = None


def _asset(model_id, patterns, *, directory=False):
    paths = [Path(model_id).expanduser()]
    root = Path(os.environ.get("DIFFSYNTH_MODEL_BASE_PATH", "assets")).expanduser()
    paths.extend((root / model_id, root))
    for path in paths:
        if path.is_dir():
            for pattern in patterns:
                found = sorted(path.glob(pattern))
                if found:
                    return (
                        str(found[0])
                        if directory or len(found) == 1
                        else [str(p) for p in found]
                    )
    from huggingface_hub import snapshot_download

    path = Path(
        snapshot_download(
            model_id,
            allow_patterns=[
                p.rstrip("/") + "/**" if directory else p for p in patterns
            ],
        )
    )
    for pattern in patterns:
        found = sorted(path.glob(pattern))
        if found:
            return (
                str(found[0])
                if directory or len(found) == 1
                else [str(p) for p in found]
            )
    raise FileNotFoundError(f"Missing {patterns} in {model_id}")


def load_wan22_ti2v_5b_components(
    device="cuda",
    torch_dtype=torch.bfloat16,
    model_id="Wan-AI/Wan2.2-TI2V-5B",
    tokenizer_model_id="Wan-AI/Wan2.2-TI2V-5B",
    tokenizer_max_len=128,
    dit_config=None,
    skip_dit_load_from_pretrain=False,
    load_text_encoder=True,
):
    dit = WanVideoDiT(**dit_config).to(device=device, dtype=torch_dtype)
    dit_path = None
    if not skip_dit_load_from_pretrain:
        dit_path = _asset(model_id, ["diffusion_pytorch_model*.safetensors"])
        state = load_state_dict(dit_path)
        dit.load_state_dict(state, strict=True)
    vae_path = _asset(
        model_id, ["Wan2.2_VAE.safetensors"]
    )
    with torch.device("meta"):
        vae = WanVideoVAE38()
    state = load_state_dict(vae_path)
    state = {k.removeprefix("model."): v for k, v in state.items()}
    vae.model.load_state_dict(state, strict=True, assign=True)
    # Normalization is fixed for the RGB codec and stays fp32.
    from ..wan_video_vae import rgb_latent_stats

    vae.mean, vae.std = rgb_latent_stats()
    vae = vae.to(device=device, dtype=torch_dtype).eval().requires_grad_(False)
    text_encoder = tokenizer = None
    text_encoder_path = tokenizer_path = None
    if load_text_encoder:
        text_encoder_path = _asset(
            model_id,
            [
                "models_t5_umt5-xxl-enc-bf16.safetensors",
            ],
        )
        with torch.device("meta"):
            text_encoder = WanTextEncoder()
        text_encoder.load_state_dict(
            load_state_dict(text_encoder_path), strict=True, assign=True
        )
        text_encoder = (
            text_encoder.to(device=device, dtype=torch_dtype)
            .eval()
            .requires_grad_(False)
        )
        tokenizer_path = _asset(
            tokenizer_model_id, ["tokenizer", "google/umt5-xxl"], directory=True
        )
        tokenizer = HuggingfaceTokenizer(
            tokenizer_path,
            seq_len=tokenizer_max_len,
            clean="whitespace",
            local_files_only=True,
        )
    return Wan22LoadedComponents(
        dit,
        vae,
        text_encoder,
        tokenizer,
        dit_path,
        vae_path,
        text_encoder_path,
        tokenizer_path,
    )
