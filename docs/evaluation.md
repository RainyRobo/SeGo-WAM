# RoboTwin evaluation

## Protocol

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

Start one model server per simulator worker (in the model environment):

```bash
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i uv run --locked --extra server python scripts/serve_policy.py \
      --bundle weights/RoboTwin --host 127.0.0.1 --port $((8000 + i)) &
done
```

Then, in the simulator environment:

```bash
python experiments/robotwin/eval/run_eval.py \
    --server ws://model-host:8000 --num-workers 4 --gpus 0,1,2,3 \
    --output outputs/eval/robotwin/run01
```

- Subset: `--tasks adjust_bottle --phase clean --episodes 2`
- Resume: rerun the same command with `--resume`
- Use a separate `--output` per checkpoint.

Simulator errors are recorded as failed episodes; server or connection errors leave the episode unfinished for `--resume`.

## Report

```bash
python experiments/robotwin/eval/report_results.py --output outputs/eval/robotwin/run01 [--watch 10]
```

Writes `summary.csv` (per task/phase) and `summary.json` (clean/random aggregates). `benchmark_complete` is true only when all 10,000 episodes finish.
