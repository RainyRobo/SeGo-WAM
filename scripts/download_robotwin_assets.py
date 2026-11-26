"""Download RoboTwin simulation assets and prepare embodiment paths."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
REPO = "TianxingChen/RoboTwin2.0"
REVISION = "3dc3b798668feb99ac61cc9086d84cbcc3d79186"
ARCHIVES = ("embodiments.zip", "objects.zip", "background_texture.zip")


def prepare_assets(robotwin):
    from huggingface_hub import snapshot_download

    robotwin = Path(robotwin).resolve()
    assets = robotwin / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    pending = [name for name in ARCHIVES if not (
        (assets / f".{name}.complete").is_file()
        and (assets / name.removesuffix(".zip")).is_dir()
        and any((assets / name.removesuffix(".zip")).iterdir())
    )]
    if pending:
        snapshot_download(repo_id=REPO, repo_type="dataset", revision=REVISION,
                          local_dir=assets, allow_patterns=pending)
        for name in pending:
            marker = assets / f".{name}.complete"
            marker.unlink(missing_ok=True)
            print(f"Extracting {name}", flush=True)
            with ZipFile(assets / name) as archive:
                members = archive.infolist()
                with tqdm(total=sum(item.file_size for item in members),
                          desc=name, unit="B", unit_scale=True) as progress:
                    for item in members:
                        if not (assets / item.filename).resolve().is_relative_to(assets):
                            raise ValueError(f"Archive path escapes assets: {item.filename}")
                        archive.extract(item, assets)
                        progress.update(item.file_size)
            marker.touch()
    else:
        print("Simulation assets already prepared", flush=True)
    print("Configuring embodiment paths", flush=True)
    subprocess.run([sys.executable, str(robotwin / "script/update_embodiment_config_path.py")],
                   cwd=robotwin, check=True)
    return assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", type=Path, default=ROOT / "third_party/RoboTwin")
    args = parser.parse_args()
    print(prepare_assets(args.robotwin_root))


if __name__ == "__main__":
    main()
