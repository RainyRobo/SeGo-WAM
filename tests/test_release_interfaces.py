"""Public entry-point contracts, without downloading models or datasets."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]


def module(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def train_cli(*args, cwd=ROOT, check=True):
    return subprocess.run([sys.executable, "-I", str(ROOT / "scripts/train.py"), *map(str, args)],
                          cwd=cwd, text=True, capture_output=True, check=check)


def test_resume_uses_saved_config_and_rejects_new_settings(tmp_path):
    state = tmp_path / "run/resume/epoch_000"
    state.mkdir(parents=True)
    OmegaConf.save(OmegaConf.create({"training": {"seed": 123}}), state.parents[1] / "config.yaml")
    assert "seed: 123" in train_cli("--resume", state, "--show-config").stdout
    result = train_cli("--resume", state, "training.seed=1", "--show-config", check=False)
    assert result.returncode != 0 and "not allowed" in result.stderr


def test_train_cli_runs_outside_checkout(tmp_path):
    assert "training:" in train_cli("--show-config", cwd=tmp_path).stdout


@pytest.mark.parametrize("field,value", [("action_horizon", 16), ("num_video_frames", 5)])
def test_fixed_policy_contract_rejects_incompatible_settings(field, value):
    from wam.policies.robotwin import validate_inference_settings

    settings = {"action_horizon": 32, "num_video_frames": 9, "num_inference_steps": 10}
    validate_inference_settings(settings)
    settings[field] = value
    with pytest.raises(ValueError):
        validate_inference_settings(settings)


def test_readonly_rgb_preserves_preprocessing_values():
    from wam.policies.robotwin import resize_rgb
    from torchvision.transforms import functional as TF

    rng = np.random.default_rng(42)
    cameras = {"high": "head_camera", "left": "left_camera", "right": "right_camera"}
    sizes = {"high": (256, 320), "left": (128, 160), "right": (128, 160)}
    images = {name: rng.integers(0, 256, (240, 320, 3), dtype=np.uint8) for name in cameras.values()}
    expected = {}
    for key, name in cameras.items():
        frame = torch.from_numpy(images[name]).permute(2, 0, 1).float() / 255
        expected[key] = TF.resize(TF.resize(frame, [240, 320], antialias=True), sizes[key], antialias=True)
        images[name].flags.writeable = False
    actual = resize_rgb(images)
    assert all(torch.equal(actual[key], expected[key]) for key in cameras)


def test_dependency_patch_is_idempotent(tmp_path):
    patch = module("scripts/patch_robotwin_dependencies.py")
    path = tmp_path / "planner.py"
    path.write_text("before")
    assert patch.patch_file(path, "before", "after") == "applied"
    assert path.read_text() == "after"
    assert patch.patch_file(path, "before", "after") == "already applied"
    path.write_text("unknown")
    with pytest.raises(RuntimeError):
        patch.patch_file(path, "before", "after")


def test_wan22_vae_encode_decode_shapes():
    from wam.models.wan22.wan_video_vae import VideoVAE38_

    torch.manual_seed(0)
    vae = VideoVAE38_(dim=8, z_dim=4, dec_dim=8).eval()
    vae.clear_cache()
    assert vae._conv_num > 0 and vae._enc_conv_num > 0
    scale = [torch.zeros(4), torch.ones(4)]
    with torch.no_grad():
        z = vae.encode(torch.randn(1, 3, 5, 32, 32), scale)
        video = vae.decode(z, scale)
    assert z.shape == (1, 4, 2, 2, 2)
    assert video.shape == (1, 3, 5, 32, 32)
