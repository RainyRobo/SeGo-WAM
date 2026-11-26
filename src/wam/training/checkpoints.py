"""Publish checkpoint directories only after every writer has finished."""
from pathlib import Path
import json
import os
import shutil
from uuid import uuid4


def staging_directory(parent, name):
    path = Path(parent) / f".{name}.{uuid4().hex}.incomplete"
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_progress(path, progress):
    temporary = Path(path).with_suffix(".tmp")
    temporary.write_text(json.dumps(progress) + "\n")
    os.replace(temporary, path)


def publish_directory(staging, destination):
    """Never overwrite an earlier complete checkpoint."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Checkpoint already exists: {destination}")
    Path(staging).rename(destination)


def prune_states(parent, keep):
    if keep < 1:
        raise ValueError("keep_states must be positive")
    complete = []
    for directory in Path(parent).glob("epoch_*"):
        marker = directory / "progress.json"
        if marker.is_file():
            progress = json.loads(marker.read_text())
            complete.append((int(progress["step"]), directory.stat().st_mtime_ns, directory))
    for _, _, directory in sorted(complete)[:-keep]:
        shutil.rmtree(directory)
