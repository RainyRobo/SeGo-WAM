import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from wam.checkpoint import load_model, model_tensors, save_model


class Codec(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Linear(2, 2)
        self.mean = torch.tensor([0.25, -0.5])
        self.std = torch.tensor([1.5, 2.5])
        self.scale = [self.mean, self.std.reciprocal()]


def model():
    mot = torch.nn.Sequential(torch.nn.Linear(2, 2))
    mot.register_buffer("aux_step", torch.tensor(123))
    return SimpleNamespace(
        mot=mot, proprio_encoder=torch.nn.Linear(2, 2),
        semantic_compressor=torch.nn.Linear(2, 2),
        vae=Codec(), depth_vae=Codec(), text_encoder=torch.nn.Linear(2, 2),
        semantic_encoder=SimpleNamespace(model=torch.nn.Linear(2, 2)),
        config={"private": "not exported"}, step=123, loss=0.123,
    )


def script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_roundtrip_has_only_parameters_and_restores_frozen_networks(tmp_path):
    source, restored = model(), model()
    path = tmp_path / "model.safetensors"
    save_model(source, path)
    with safe_open(path, framework="pt") as handle:
        assert handle.metadata() is None
        assert set(handle.keys()) == set(model_tensors(source))
        assert "mot.aux_step" not in handle.keys()
        assert "semantic_encoder.model.weight" in handle.keys()
    assert load_model(restored, path) is restored
    assert all(torch.equal(value, model_tensors(restored)[key])
               for key, value in model_tensors(source).items())
    assert restored.mot.aux_step.item() == 0
    assert not any(key.startswith("depth_vae.") for key in model_tensors(source))
    assert torch.equal(restored.vae.scale[1], restored.vae.std.reciprocal())
    assert not restored.semantic_compressor.weight.requires_grad


def test_assign_materializes_meta_parameters(tmp_path):
    source = model()
    path = tmp_path / "model.safetensors"
    save_model(source, path)
    with torch.device("meta"):
        restored = model()
    load_model(restored, path, assign=True)
    assert all(value.device.type == "cpu" for value in model_tensors(restored).values())
    assert all(torch.equal(value, model_tensors(restored)[key])
               for key, value in model_tensors(source).items())


@pytest.mark.parametrize("invalid", ["missing", "extra", "shape"])
def test_load_rejects_wrong_parameters(tmp_path, invalid):
    source = model()
    path = tmp_path / "model.safetensors"
    save_model(source, path)
    tensors = load_file(path)
    if invalid == "missing":
        tensors.pop("proprio_encoder.bias")
    elif invalid == "extra":
        tensors["unrecognized.weight"] = torch.ones(1)
    else:
        tensors["proprio_encoder.weight"] = torch.zeros(3, 3)
    save_file(tensors, path)
    with pytest.raises(RuntimeError):
        load_model(model(), path)


@pytest.mark.real_prism
def test_prism_depth_vae_download_and_read(tmp_path, monkeypatch):
    import sys
    from wam.models.geometry import depth_vae
    path = tmp_path / "depth_vae.pt"
    torch.save({"model_state": {"latent_mean": torch.zeros(48), "latent_std": torch.ones(48),
                                "model.conv1.weight": torch.ones(1)},
                "global_step": 1}, path)
    calls = []
    def download(repo, filename, *, revision):
        calls.append((repo, filename, revision))
        return str(path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    assert depth_vae.prism_depth_vae() == path
    assert calls == [(depth_vae.PRISM_REPO, depth_vae.PRISM_FILE, depth_vae.PRISM_REVISION)]
    state, mean, std = depth_vae.read_depth_vae({"vae": {}})
    assert set(state) == {"latent_mean", "latent_std", "conv1.weight"}
    assert torch.equal(std, torch.ones(48))
