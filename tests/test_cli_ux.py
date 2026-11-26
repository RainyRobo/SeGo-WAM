"""Download, serving and evaluation CLI helpers; no GPU or model assets."""
import importlib.util
from pathlib import Path
import os
import subprocess
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bundle_preflight_names_missing_files(tmp_path):
    from download_assets import validate_bundle, TOKENIZER_FILES
    with pytest.raises(FileNotFoundError, match="Incomplete bundle.*model.safetensors"):
        validate_bundle(tmp_path)
    for name in ("model.safetensors", "statistics.json", *(f"tokenizer/{n}" for n in TOKENIZER_FILES)):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"x")
    assert validate_bundle(tmp_path) == tmp_path
    (tmp_path / "model.safetensors").write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        validate_bundle(tmp_path)


def test_resume_preserves_scope(tmp_path):
    from experiments.robotwin.eval.results import create_run
    create_run(tmp_path, ["adjust_bottle"], ["clean"], 2)
    create_run(tmp_path, ["adjust_bottle"], ["clean"], 2, resume=True)
    with pytest.raises(ValueError, match="original"):
        create_run(tmp_path, ["adjust_bottle"], ["clean"], 3, resume=True)


@pytest.mark.parametrize("model,package", [("robotwin-clean2random", "RoboTwin"), ("robotwin-full", "RoboTwin-Full")])
def test_download_uses_requested_revision(tmp_path, monkeypatch, model, package):
    module = script("download_assets")
    bundle = tmp_path / package
    for name in ("model.safetensors", "statistics.json", *(f"tokenizer/{n}" for n in module.TOKENIZER_FILES)):
        path = bundle / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"test")
    calls = []
    def download(**kwargs):
        calls.append(kwargs)
        return tmp_path
    monkeypatch.setitem(sys.modules, "huggingface_hub",
                        SimpleNamespace(snapshot_download=download))
    assert module.download_bundle(tmp_path, revision="user-selected", model=model) == bundle
    assert calls[0]["revision"] == "user-selected"
    assert calls[0]["allow_patterns"] == [f"{package}/model.safetensors",
                                         f"{package}/statistics.json", f"{package}/tokenizer/*"]


@pytest.mark.parametrize("model,package", [("robotwin-clean2random", "RoboTwin"), ("robotwin-full", "RoboTwin-Full")])
def test_server_downloads_missing_published_package(tmp_path, monkeypatch, model, package):
    import download_assets
    module = script("serve_policy")
    monkeypatch.chdir(tmp_path)
    calls = []
    bundle = Path("weights") / package
    def download(output, *, model):
        calls.append((output, model))
        return bundle
    monkeypatch.setattr(download_assets, "download_bundle", download)
    assert module.resolve_bundle(bundle) == bundle
    assert calls == [(Path("weights"), model)]
    with pytest.raises(FileNotFoundError):
        module.resolve_bundle(tmp_path / "custom")
    assert len(calls) == 1


def test_training_missing_full_bundle_downloads_full(tmp_path, monkeypatch):
    module = script("download_assets")
    bundle = tmp_path / "RoboTwin-Full"
    calls = []
    def download(output, revision, *, model):
        calls.append((output, revision, model))
        return bundle
    monkeypatch.setattr(module, "download_bundle", download)
    monkeypatch.setattr(module, "prepare_training_assets", lambda source, output: Path(output))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=lambda *a, **k: None))
    assert module.download_training_assets(tmp_path / "assets", bundle, "pinned") == tmp_path / "assets"
    assert calls == [(tmp_path, "pinned", "robotwin-full")]


@pytest.mark.parametrize("kind", ["inference", "training"])
@pytest.mark.parametrize("model,package", [("robotwin-clean2random", "RoboTwin"),
                                          ("robotwin-full", "RoboTwin-Full")])
def test_download_cli_selects_checkpoint(monkeypatch, kind, model, package):
    module = script("download_assets")
    calls = []
    def inference(output, revision, *, model):
        calls.append(("inference", output, revision, model))
        return Path(output) / package
    def training(output, bundle, revision):
        calls.append(("training", output, bundle, revision))
        return Path(output)
    monkeypatch.setattr(module, "download_bundle", inference)
    monkeypatch.setattr(module, "download_training_assets", training)
    monkeypatch.setattr(sys, "argv", ["download_assets.py", kind, "--model", model, "--revision", "pinned"])
    module.main()
    expected = (("inference", "weights", "pinned", model) if kind == "inference"
                else ("training", "assets", Path("weights") / package, "pinned"))
    assert calls == [expected]


def test_server_metadata_contains_only_public_fields():
    from wam.serving import WebsocketPolicyServer
    policy = SimpleNamespace(metadata={"private_training_path": "private", "action_dim": 14})
    server = WebsocketPolicyServer(policy)
    try:
        assert "private_training_path" not in server.metadata
    finally:
        server._executor.shutdown()


def test_invalid_archive_does_not_leave_complete_marker(tmp_path, monkeypatch):
    module = script("download_robotwin_assets")
    assets = tmp_path / "assets"
    assets.mkdir()
    for name in module.ARCHIVES:
        (assets / f".{name}.complete").touch()
        with ZipFile(assets / name, "w") as archive:
            archive.writestr("../escape.txt", "bad")
    monkeypatch.setitem(sys.modules, "huggingface_hub",
                        SimpleNamespace(snapshot_download=lambda **kwargs: None))
    with pytest.raises(ValueError, match="escapes"):
        module.prepare_assets(tmp_path)
    assert not (assets / ".embodiments.zip.complete").exists()
    assert not (tmp_path / "escape.txt").exists()


def test_eval_cli_imports_from_a_lightweight_simulator_environment():
    env = {**os.environ}
    env.pop("PYTHONPATH", None)
    result = subprocess.run([sys.executable, "-I", str(ROOT / "experiments/robotwin/eval/run_eval.py"),
                             "--help"], env=env, text=True, capture_output=True, check=True)
    assert "--resume" in result.stdout
