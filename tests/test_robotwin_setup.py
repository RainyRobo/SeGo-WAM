"""Simulation assets are downloaded once and planning paths can be regenerated."""
from pathlib import Path
import importlib.util
import sys
from types import SimpleNamespace
from zipfile import ZipFile


def test_asset_preparation_reuses_extractions_and_updates_planning_paths(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("robotwin_assets", root / "scripts/download_robotwin_assets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    robotwin = tmp_path / "RoboTwin"
    robotwin.mkdir()
    calls = []
    def download(**kwargs):
        calls.append(kwargs)
        assets = kwargs["local_dir"]
        for name in kwargs["allow_patterns"]:
            with ZipFile(assets / name, "w") as archive:
                archive.writestr(f"{name.removesuffix('.zip')}/example.txt", name)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    commands = []
    def configure(command, cwd, check):
        assert cwd == robotwin and check
        assert command == [sys.executable, str(robotwin / "script/update_embodiment_config_path.py")]
        commands.append(command)
    monkeypatch.setattr(module.subprocess, "run", configure)
    assets = module.prepare_assets(robotwin)
    assert calls[0]["repo_type"] == "dataset"
    assert calls[0]["repo_id"] == "TianxingChen/RoboTwin2.0"
    assert calls[0]["revision"] == module.REVISION
    for name in module.ARCHIVES:
        assert (assets / name.removesuffix(".zip") / "example.txt").read_text() == name
    configured = assets / "embodiments/example.txt"
    configured.write_text("local planning path")
    assert module.prepare_assets(robotwin) == assets
    assert len(calls) == 1 and len(commands) == 2
    assert configured.read_text() == "local planning path"
