"""Apply the dependency patches from RoboTwin's installer (idempotent)."""

from importlib.util import find_spec
from pathlib import Path

PATCHES = (
    ("sapien", "wrapper/urdf_loader.py", ', "r") as', ', "r", encoding="utf-8") as'),
    (
        "mplib",
        "planner.py",
        "< 1e-4 or collide or not within_joint_limit:",
        "< 1e-4 or not within_joint_limit:",
    ),
)


def patch_file(path: Path, before: str, after: str) -> str:
    source = path.read_text()
    if after in source:
        return "already applied"
    if before not in source:
        raise RuntimeError(f"Unexpected {path}; cannot apply RoboTwin patch")
    path.write_text(source.replace(before, after))
    return "applied"


def main():
    for package, filename, before, after in PATCHES:
        spec = find_spec(package)
        path = Path(next(iter(spec.submodule_search_locations))) / filename
        print(f"[setup] {package}: {patch_file(path, before, after)} ({filename})", flush=True)


if __name__ == "__main__":
    main()
