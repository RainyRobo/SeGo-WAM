# Inference

Run commands from the repository root after [installation](../README.md#installation). Choose one server per port. The examples bind to localhost because the WebSocket server has no authentication. Use `--host 0.0.0.0` only on a trusted network.

## RoboTwin-Clean2Random

```bash
uv run --locked --extra server python scripts/serve_policy.py --host 127.0.0.1 --port 8000
```

On first launch the server downloads the clean checkpoint to `weights/RoboTwin`. Both RoboTwin checkpoints accept the same [client observation](../packages/wam-client/README.md) and return 32 joint actions per request.

## RoboTwin-Full

```bash
uv run --locked python scripts/download_assets.py inference --model robotwin-full
uv run --locked --extra server python scripts/serve_policy.py \
  --bundle weights/RoboTwin-Full --host 127.0.0.1 --port 8000
```

## LIBERO

```bash
uv run --locked python scripts/download_assets.py inference --model libero
uv run --locked --extra server python scripts/serve_policy.py \
  --benchmark libero --bundle weights/LIBERO --host 127.0.0.1 --port 8000 \
  --max-batch-size 8
```

The stateless LIBERO policy can batch up to eight concurrent observations with these settings. The [LIBERO and LIBERO+ evaluation runner](evaluation.md#libero-and-libero) starts its own servers, so skip the manual launch when using that runner.

## Python API

Load a downloaded bundle directly to run inference in the same process.

```python
from wam.policies.robotwin import RobotwinPolicy

policy = RobotwinPolicy("weights/RoboTwin", device="cuda")
actions = policy.infer(observation)["actions"]
```

For LIBERO, import `LiberoPolicy` from `wam.policies.libero` and pass `"weights/LIBERO"`. Each observation contains a text `prompt`, a `state` vector and two dictionaries of camera frames. Use the same camera keys for RGB and depth.

| Field | [RoboTwin](../src/wam/policies/robotwin.py) | [LIBERO](../src/wam/policies/libero.py) |
| --- | --- | --- |
| Camera keys | `head_camera`, `left_camera`, `right_camera` | `image`, `wrist_image` |
| `images` | RGB uint8, H × W × 3 | RGB uint8, 224 × 224 × 3 |
| Depth field and units | `depths_mm`, millimetres | `depth`, metres |
| `state` | 14 joint values | 8 end-effector and gripper values |
| Returned `actions` | `32 × 14` | `32 × 7` |

## Local weights

Each bundle contains `model.safetensors`, `statistics.json` and `tokenizer/`. To serve a [training checkpoint](training.md#checkpoints), pass the specific directory, for example `--bundle outputs/train/robotwin/checkpoints/epoch_001`.

The server's `--offline` flag prevents automatic bundle downloads. The [PrismWAM depth VAE](https://huggingface.co/THUSI-Lab/PrismWAM) loads separately. Set `DEPTH_DVAE_WEIGHTS` to the local depth VAE file for offline use.
