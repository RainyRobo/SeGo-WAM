#!/usr/bin/env bash
# Prepare RoboTwin 2.0 for evaluation. Requires uv, git, nvcc (CUDA 12.8) and FFmpeg.
# Usage: bash scripts/setup_robotwin.sh [--all|--environment-only|--assets-only]
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:---all}"
unset VIRTUAL_ENV

git submodule update --init -- third_party/RoboTwin

if [[ "$mode" != --assets-only ]]; then
  echo "[setup] Simulator environment"
  uv sync --project experiments/robotwin/environment --locked --inexact
  eval_python="$(cd "${UV_PROJECT_ENVIRONMENT:-experiments/robotwin/environment/.venv}" && pwd)/bin/python"
  "$eval_python" scripts/patch_robotwin_dependencies.py
  echo "[setup] cuRobo (the first build takes several minutes)"
  uv pip install --python "$eval_python" --no-build-isolation --no-deps \
    'git+https://github.com/NVlabs/curobo.git@0a50de1ba72db304195d59d9d0b1ed269696047f'
fi

if [[ "$mode" != --environment-only ]]; then
  echo "[setup] Simulation assets"
  unset UV_PROJECT_ENVIRONMENT  # that variable selects the simulator environment, not the model one
  uv run --locked python scripts/download_robotwin_assets.py
fi
