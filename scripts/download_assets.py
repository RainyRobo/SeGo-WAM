"""Download SeGo-WAM packages, the PrismWAM depth VAE and Wan training weights."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
import logging

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

REPO = "RainyBot/SeGo-WAM"
WAN_REPO = "Wan-AI/Wan2.2-TI2V-5B"
TOKENIZER_FILES = ("special_tokens_map.json", "spiece.model", "tokenizer.json", "tokenizer_config.json")
MODEL_PACKAGES = {
    "robotwin-clean2random": "RoboTwin",
    "robotwin-full": "RoboTwin-Full",
    "libero": "LIBERO",
}


def validate_bundle(bundle):
    bundle = Path(bundle)
    required = ("model.safetensors", "statistics.json", *(f"tokenizer/{name}" for name in TOKENIZER_FILES))
    missing = [name for name in required if not (bundle / name).is_file() or (bundle / name).stat().st_size == 0]
    if missing:
        model = next((name for name, package in MODEL_PACKAGES.items() if package == bundle.name), None)
        hint = (f" Run scripts/download_assets.py inference --model {model} --output weights."
                if model else " Provide a complete local --bundle.")
        raise FileNotFoundError(
            f"Incomplete bundle at {bundle}: {', '.join(missing)}.{hint}"
        )
    return bundle


def download_bundle(output="weights", revision="main", model="robotwin-clean2random"):
    package = MODEL_PACKAGES[model]
    from huggingface_hub import snapshot_download
    logging.info("Downloading %s/%s@%s → %s", REPO, package, revision, output)
    bundle = Path(snapshot_download(
        repo_id=REPO, revision=revision, local_dir=output,
        allow_patterns=[f"{package}/model.safetensors", f"{package}/statistics.json", f"{package}/tokenizer/*"],
    )) / package
    validate_bundle(bundle)
    return bundle


def prepare_training_assets(bundle, output="assets"):
    """Prepare frozen training components from a released model bundle."""
    from safetensors import safe_open
    import torch
    from wam.checkpoint import save_tensors
    bundle, output = Path(bundle), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with safe_open(str(bundle / "model.safetensors"), framework="pt", device="cpu") as handle:
        keys = tuple(handle.keys())
        def network(prefix):
            return {key.removeprefix(prefix): handle.get_tensor(key) for key in keys if key.startswith(prefix)}
        save_tensors(network("semantic_compressor."), output / "semantic_vae.safetensors")
        torch.save(network("semantic_encoder.model."), output / "dinov3.pth")
        common = output / "Wan-AI/Wan2.2-TI2V-5B"
        save_tensors(network("vae.model."), common / "Wan2.2_VAE.safetensors")
        save_tensors(network("text_encoder."), common / "models_t5_umt5-xxl-enc-bf16.safetensors")
    tokenizer = common / "google/umt5-xxl"
    tokenizer.mkdir(parents=True, exist_ok=True)
    for filename in TOKENIZER_FILES:
        shutil.copyfile(bundle / "tokenizer" / filename, tokenizer / filename)
    return output


def download_training_assets(output="assets", bundle="weights/RoboTwin", revision="main"):
    from huggingface_hub import snapshot_download
    bundle = Path(bundle)
    if not (bundle / "model.safetensors").is_file():
        model = next((name for name, package in MODEL_PACKAGES.items() if package == bundle.name), None)
        if model is None:
            validate_bundle(bundle)
        bundle = download_bundle(bundle.parent, revision, model=model)
    output = prepare_training_assets(bundle, output)
    snapshot_download(WAN_REPO, local_dir=output / WAN_REPO,
                      allow_patterns=["diffusion_pytorch_model*.safetensors"])
    from wam.models.geometry.depth_vae import prism_depth_vae
    prism_depth_vae()
    return output


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("inference", "training"), nargs="?", default="inference")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bundle", type=Path, help="Source package for preparing training assets")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--model", choices=MODEL_PACKAGES, default="robotwin-clean2random",
                        help="Released checkpoint (default: robotwin-clean2random)")
    args = parser.parse_args()
    if args.kind == "training":
        bundle = args.bundle or Path("weights") / MODEL_PACKAGES[args.model]
        path = download_training_assets(args.output or "assets", bundle, args.revision)
    else:
        path = download_bundle(args.output or "weights", args.revision, model=args.model)
        from wam.models.geometry.depth_vae import prism_depth_vae
        prism_depth_vae()
    print(path)


if __name__ == "__main__":
    main()
