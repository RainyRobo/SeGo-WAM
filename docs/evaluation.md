# Evaluation

## RoboTwin protocol

| Setting | Value |
| --- | --- |
| Tasks / scenes | 50 tasks × `demo_clean`, `demo_randomized` |
| Episodes | 100 per task and scene (10,000 total), fixed [seed42 inputs](../experiments/robotwin/assets/seed42) |
| Embodiment | `aloha-agilex` |
| Model seed / denoising steps / CFG | 42 / 10 / 1 |
| Action chunk | 32 actions per replan |
| Step cache | cosine threshold 0.99, ≤ 3 consecutive skips |

Defaults are in [`configs/default.yaml`](../configs/default.yaml).

## Setup

Requires an NVIDIA GPU, CUDA toolkit 12.8 (`nvcc`), Vulkan and FFmpeg.

```bash
bash scripts/setup_robotwin.sh
source experiments/robotwin/environment/.venv/bin/activate
```

This initializes the RoboTwin submodule, creates a separate uv environment, builds cuRobo and downloads the simulation assets (~14.9 GB). Use `--environment-only` / `--assets-only` to run either step.

To use an existing RoboTwin install instead:

```bash
export ROBOTWIN_ROOT=/path/to/RoboTwin
uv pip install --python "$(command -v python)" -e packages/wam-client
```

## Run

For one worker, start the [RoboTwin server](inference.md#robotwin-clean2random) in the model environment. In a second terminal, activate the simulator environment as above and run the following command on the same machine.

```bash
python experiments/robotwin/eval/run_eval.py \
    --server ws://127.0.0.1:8000 --output outputs/eval/robotwin/run01
```

### Parallel workers

For four workers, start four servers in the model environment instead. Each worker uses its own server.

```bash
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i uv run --locked --extra server python scripts/serve_policy.py \
      --bundle weights/RoboTwin --host 127.0.0.1 --port $((8000 + i)) &
done
```

In the simulator environment, pass the first server URL. The runner assigns ports 8000 through 8003 in order.

```bash
python experiments/robotwin/eval/run_eval.py \
    --server ws://127.0.0.1:8000 --num-workers 4 --gpus 0,1,2,3 \
    --output outputs/eval/robotwin/run01
```

For workers on another machine, replace `127.0.0.1` with the reachable server address. See the [server networking notes](inference.md) before changing the binding.

### Subsets and resumption

For a short run, append `--tasks adjust_bottle --phase clean --episodes 2`. Use a separate `--output` per checkpoint and subset. To resume, repeat the original command with `--resume`.

Simulator errors count as failed episodes. Server or connection errors leave the episode unfinished for `--resume`.

## Report

```bash
python experiments/robotwin/eval/report_results.py --output outputs/eval/robotwin/run01
```

The command writes `summary.csv` (per task/phase) and `summary.json` (clean/random aggregates). The `benchmark_complete` flag is true only when all 10,000 episodes finish. For a read-only progress display every 10 seconds, append `--watch 10`.

## LIBERO and LIBERO+

The policy uses head and wrist RGB-D, end-effector pose, gripper state and a
language instruction. Serve a bundle exported by this version (`model.safetensors`,
`statistics.json`, `tokenizer/`). The frozen
[PrismWAM](https://huggingface.co/THUSI-Lab/PrismWAM) depth VAE is loaded separately;
set `DEPTH_DVAE_WEIGHTS` to use a local copy.

| Setting | LIBERO | LIBERO+ |
| --- | --- | --- |
| Suites / tasks | 4 suites / 40 | 4 suites / 10030 |
| Trials · simulator seed | 50 · 42 | 1 · 10000 |
| Settle steps | 30 | 30 |
| Actions executed per replan | 10 | 10 |
| Policy step limit | 600 (700 for `libero_10`) | Same |
| Denoising · batching | 10 steps · max 8, 5 ms | same |
| Step cache | cosine threshold 0.99, ≤ 3 consecutive skips per observation | same |

### Setup

Install CMake, a C++ toolchain, EGL/OpenGL development headers (used to build
`egl-probe`), and an NVIDIA EGL-capable driver before running the setup.
LIBERO+ also requires an ImageMagick runtime with the MagickWand library.

```bash
bash scripts/setup_libero.sh --benchmark all
```

Setup creates separate Python 3.10 simulator environments with CPU PyTorch and
MuJoCo 3.3.2, pins the upstream checkouts, and verifies the LIBERO+ asset
archive. Use trusted simulator checkouts and initial states; the upstream
format uses pickle.

In containers, libglvnd may not discover the NVIDIA EGL vendor library; the
rollout workers then log `libEGL warning: egl: failed to create dri2 screen` and
robosuite fails to initialise an EGL context (`ImportError`). Point
`__EGL_VENDOR_LIBRARY_FILENAMES` at the NVIDIA driver's `10_nvidia.json` (for
example `/usr/share/glvnd/egl_vendor.d/10_nvidia.json`, or wherever the
container runtime mounts the host driver's glvnd directory).

### Run

Download the LIBERO bundle with
`uv run --locked python scripts/download_assets.py inference --model libero`.
Run from the model environment and set `--devices` to your available GPU indices.
The runner starts one model server per device
and uses the isolated simulator interpreter for rollout workers.

```bash
python experiments/libero/eval/run_eval.py --benchmark libero \
  --bundle weights/LIBERO --root experiments/libero/.checkouts/libero \
  --client-python experiments/libero/.venvs/libero/bin/python --devices 0,1,2,3 \
  --base-port 24600 --output outputs/eval/libero/run01

python experiments/libero/eval/run_eval.py --benchmark libero_plus \
  --bundle weights/LIBERO --root experiments/libero/.checkouts/libero_plus \
  --client-python experiments/libero/.venvs/libero_plus/bin/python --devices 0,1,2,3 \
  --base-port 24700 --output outputs/eval/libero_plus/run01
```

Use `--max-tasks 1 --trials 1` in a separate directory for a smoke test, `--summarize-only` to recompute `summary.json`, and repeat the same command to resume. Changes to the model, statistics, tokenizer, implementation, protocol or task map require a new `--output`. A full result needs 40/40 or 10030/10030 complete tasks.
