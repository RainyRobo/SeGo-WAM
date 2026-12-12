#!/usr/bin/env bash
# Prepare pinned LIBERO / LIBERO+ simulators for evaluation.
#
#   bash scripts/setup_libero.sh [--benchmark libero|libero_plus|all] \
#       [--checkouts DIR] [--venvs DIR] [--assets DIR]
#
# Upstream sources are cloned from their official public repositories at fixed
# revisions and remain read-only. Only the client adapters are installed into
# the isolated simulator environments; the model environment is untouched.
set -euo pipefail
cd "$(dirname "$0")/.."

LIBERO_URL="https://github.com/Lifelong-Robot-Learning/LIBERO.git"
LIBERO_COMMIT="8f1084e3132a39270c3a13ebe37270a43ece2a01"
LIBERO_PLUS_URL="https://github.com/sylvestf/LIBERO-plus.git"
LIBERO_PLUS_COMMIT="4976dc30028e805ff8094b55501d532c48fec182"
ASSET_URL="https://huggingface.co/datasets/Sylvest/LIBERO-plus/resolve/dd2bd61b7d9a6fef1abc52d606e983b41886a149/assets.zip"
ASSET_SHA256="96764a4bfbdaea98d4411598caeab235458318fe0f549611b93d1a323027b3cf"

benchmark="all"
checkouts="experiments/libero/.checkouts"
venvs="experiments/libero/.venvs"
assets="experiments/libero/.assets"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --benchmark) benchmark="$2"; shift 2 ;;
    --checkouts) checkouts="$2"; shift 2 ;;
    --venvs) venvs="$2"; shift 2 ;;
    --assets) assets="$2"; shift 2 ;;
    *) echo "[setup] unknown option: $1" >&2; exit 2 ;;
  esac
done
case "$benchmark" in
  libero|libero_plus|all) ;;
  *) echo "[setup] --benchmark must be libero, libero_plus or all" >&2; exit 2 ;;
esac
for tool in git uv curl unzip sha256sum cmake; do
  command -v "$tool" >/dev/null || { echo "[setup] missing $tool" >&2; exit 1; }
done

PINS=(
  hydra-core==1.2.0 numpy==1.22.4 wandb==0.13.1 easydict==1.9
  transformers==4.21.1 opencv-python==4.6.0.66 robomimic==0.2.0
  einops==0.4.1 thop==0.1.1.post2209072238 robosuite==1.4.0 bddl==1.0.1
  future==0.18.2 matplotlib==3.5.3 cloudpickle==2.1.0 gym==0.25.2
  torch==2.7.1+cpu mujoco==3.3.2 imageio==2.37.4 imageio-ffmpeg==0.6.0
  PyYAML==6.0.3 websockets==16.1.1 msgpack==1.1.2
)
PLUS_PINS=(usd-core==25.5 wand==0.7.2 scikit-image==0.19.3)

clone_pinned() {
  local url="$1" commit="$2" dir="$3"
  if [[ ! -e "$dir/.git" ]]; then
    echo "[setup] cloning $url"
    mkdir -p "$(dirname "$dir")"
    git clone "$url" "$dir"
  fi
  if [[ "$(git -C "$dir" rev-parse HEAD)" != "$commit" ]]; then
    git -C "$dir" fetch origin
    git -C "$dir" checkout --detach "$commit"
  fi
  git -C "$dir" diff --quiet && git -C "$dir" diff --cached --quiet || {
    echo "[setup] $dir has local edits; restore or review them first" >&2; exit 1
  }
}

setup_env() {
  local name="$1"; shift
  local venv="$venvs/$name"
  [[ -x "$venv/bin/python" ]] || uv venv --python python3.10 "$venv"
  "$venv/bin/python" - <<'PY'
import pathlib, sys
assert sys.prefix != sys.base_prefix, "Simulator interpreter must be isolated"
config = (pathlib.Path(sys.prefix) / "pyvenv.cfg").read_text().lower()
assert "include-system-site-packages = true" not in config, "Simulator must not inherit training packages"
PY
  uv pip install --python "$venv/bin/python" --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cpu "${PINS[@]}" "$@"
  uv pip install --python "$venv/bin/python" --no-deps -e packages/wam-client
  uv pip check --python "$venv/bin/python"
  "$venv/bin/python" - <<'PY'
import mujoco, torch, wam_client  # noqa: F401
assert mujoco.__version__ == "3.3.2", mujoco.__version__
assert torch.version.cuda is None and torch.version.hip is None, "Simulator torch must be CPU-only"
print("[setup] isolated simulator environment verified")
PY
  echo "[setup] client python: $venv/bin/python"
}

if [[ "$benchmark" == "libero" || "$benchmark" == "all" ]]; then
  clone_pinned "$LIBERO_URL" "$LIBERO_COMMIT" "$checkouts/libero"
  setup_env libero
  echo "[setup] LIBERO root: $checkouts/libero"
fi

if [[ "$benchmark" == "libero_plus" || "$benchmark" == "all" ]]; then
  clone_pinned "$LIBERO_PLUS_URL" "$LIBERO_PLUS_COMMIT" "$checkouts/libero_plus"
  setup_env libero_plus "${PLUS_PINS[@]}"
  mkdir -p "$assets"
  archive="$assets/assets.zip"
  if [[ ! -d "$assets/libero_plus" ]]; then
    [[ -f "$archive" ]] || curl --location --fail --retry 5 --output "$archive" "$ASSET_URL"
    echo "$ASSET_SHA256  $archive" | sha256sum --check
    staging="$assets/.unzip"
    rm -rf "$staging"
    unzip -q "$archive" -d "$staging"
    source_dir="$(find "$staging" -type d -path '*LIBERO-plus-0/assets' -print -quit)"
    [[ -n "$source_dir" ]] || { echo "[setup] assets directory not found in archive" >&2; exit 1; }
    mv "$source_dir" "$assets/libero_plus"
    rm -rf "$staging"
  fi
  link="$checkouts/libero_plus/libero/libero/assets"
  [[ -e "$link" ]] || ln -s "$(realpath "$assets/libero_plus")" "$link"
  exclude="$(git -C "$checkouts/libero_plus" rev-parse --path-format=absolute --git-path info/exclude)"
  grep -qxF '/libero/libero/assets' "$exclude" 2>/dev/null || echo '/libero/libero/assets' >> "$exclude"
  echo "[setup] LIBERO+ root: $checkouts/libero_plus"
fi

echo "[setup] done. Pass the printed client python and root to experiments/libero/eval/run_eval.py"
