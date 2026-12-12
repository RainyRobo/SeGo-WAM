# Training

## Data

Use the Flex-π [RoboTwin RGB-D dataset](https://huggingface.co/datasets/flex-pi/robotwin_3d) (this revision contains the FFV1 depth streams):

```bash
uv run --locked huggingface-cli download flex-pi/robotwin_3d --repo-type dataset \
  --revision bee164afe94041d8c3d7dd1203725c41163fc3f4 --local-dir data/robotwin_3d
```

See the [Flex-π RoboTwin guide](https://github.com/geyan21/flex-pi/blob/main/docs/ROBOTWIN.md) for upstream preparation. SeGo-WAM reads RoboTwin data in LeRobot v2 format with three RGB videos and native FFV1 uint16 depth videos (millimetres, 0 = invalid):

```text
meta/{info.json,episodes.jsonl,tasks.jsonl}
task_episode_map.json
data/chunk-000/episode_000000.parquet          # action, observation.state (14-D), task_index
videos/chunk-000/observation.images.{cam_high,cam_left_wrist,cam_right_wrist}/episode_000000.mp4
videos/chunk-000/observation.depth_ffv1.{cam_high,cam_left_wrist,cam_right_wrist}/episode_000000.mkv
```

`task_episode_map.json` maps each task to an inclusive episode range, e.g. `{"tasks": {"adjust_bottle": {"episode_start": 0, "episode_end": 549}}}`. Each task's randomized episodes are followed by its 50 clean episodes. Clean2Random trains on clean episodes only; for Full pass `data.scene_filter=all`. The validation split is stratified by task and scene (`val_fraction` in [`configs/data.yaml`](../configs/data.yaml)).

Action/state are normalized with global mean/std fitted on the training split and saved to `statistics.json` (no clipping). Each sample uses 33 state steps, 32 action steps and 9 RGB-D frames at stride 4. RGB and depth share the same augmentation.

## Assets

```bash
uv run --locked python scripts/download_assets.py inference --output weights
uv run --locked python scripts/download_assets.py training --bundle weights/RoboTwin --output assets
```

This extracts the frozen encoders (DINOv3, semantic VAE, RGB VAE, T5) from the model package and downloads the Wan2.2 TI2V-5B backbone and the PrismWAM depth VAE. The Action Transformer is initialized by interpolating the Wan weights.

## Launch

```bash
uv run --locked --extra train python scripts/train.py --show-config   # inspect the resolved config

uv run --locked --extra train accelerate launch --config_file configs/accelerate.yaml scripts/train.py \
  --data-root /path/to/robotwin_dataset \
  --output outputs/train/robotwin \
  training.batch_size=1 training.global_batch=256              # optional overrides
```

| Config | Contents |
| --- | --- |
| [`default.yaml`](../configs/default.yaml) | Asset paths, inference defaults |
| [`model.yaml`](../configs/model.yaml) | Model architecture |
| [`data.yaml`](../configs/data.yaml) | Dataset, windows, augmentation |
| [`training.yaml`](../configs/training.yaml) | Optimization |
| [`accelerate.yaml`](../configs/accelerate.yaml) | Single-node ZeRO-1 launcher |

Gradient accumulation is `global_batch / (batch_size × num_processes)` and must be an integer. `ROBOTWIN_DATA_ROOT` and `SEGO_ASSET_ROOT` can replace `--data-root` and `assets.root`. For a quick one-step check, add `training.max_steps=1 'data.selected_tasks=[adjust_bottle]'`.

## Checkpoints

```text
outputs/train/robotwin/
├── config.yaml
├── statistics.json
├── checkpoints/epoch_XXX/   # inference package: model.safetensors, statistics.json, tokenizer/
└── resume/epoch_XXX/        # optimizer, scheduler, RNG and sampler state
```

To [serve a checkpoint](inference.md#local-weights), pass its epoch directory to `serve_policy.py --bundle`, for example `outputs/train/robotwin/checkpoints/epoch_014`. To resume training, use the corresponding directory under `resume/` with the same launcher and process count.

```bash
uv run --locked --extra train accelerate launch --config_file configs/accelerate.yaml scripts/train.py \
  --resume outputs/train/robotwin/resume/epoch_014 --data-root /path/to/robotwin_dataset
```

Resume restores the saved config, optimizer, scheduler, sampler and RNG state; `--data-root` may point to the same dataset at a new location.

### Logs and checkpoints

Per-step losses, learning rate, gradient norm and step time are appended to `metrics.jsonl`. Checkpoints are written to a temporary directory and published only after all ranks finish; a resume state is complete when it contains `progress.json`. Saving is per epoch; `training.save_every=N` also saves every N optimizer steps.

Resuming mid-epoch with `num_workers > 0` does not restore DataLoader worker augmentation state, so it is not bit-exact. Epoch-boundary checkpoints resume exactly.

## LIBERO training

`--benchmark libero` reads the Flex-π LIBERO RGB-D release from `--data-root` / `LIBERO_DATA_ROOT`: either one merged LeRobot v2 dataset or a directory with the four `*_no_noops_lerobot` suites (`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`). Each sample has 33 state steps, 32 7-D action steps and 9 RGB-D frames at stride 4. The two 224×224 views (`cam_high`, `cam_left_wrist`) tile horizontally into 224×448. Action/state use un-clipped global min/max normalization (7/8 components) saved to `statistics.json`.

```bash
uv run --locked --extra train accelerate launch --config_file configs/accelerate.yaml scripts/train.py \
  --benchmark libero --data-root /path/to/libero_rgbd --output outputs/train/libero
```

Prepare the matching frozen training assets with
`uv run --locked python scripts/download_assets.py training --model libero`.
For a one-step check in a separate output directory, append
`training.max_steps=1 training.global_batch=1 training.batch_size=1`
and `'data.selected_suites=[libero_spatial_no_noops_lerobot]'`. Adjust the
process count to match the GPUs you have available.

Configs: [`libero.yaml`](../configs/libero.yaml) (pointers), [`libero_model.yaml`](../configs/libero_model.yaml) (architecture), [`libero_data.yaml`](../configs/libero_data.yaml) (data), [`libero_training.yaml`](../configs/libero_training.yaml) (optimization). `--resume` infers the benchmark from the saved config. Checkpoints use the same `checkpoints/` + `resume/` layout as RoboTwin; inference bundles are tensor-only and carry no training provenance.
