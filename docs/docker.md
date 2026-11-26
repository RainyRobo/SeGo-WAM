# Docker

The image includes the model server and training dependencies from `uv.lock`,
Python 3.10 and CUDA 12.8.1 development tools. RoboTwin simulation remains in its
separate environment; connect its client to the container's policy server.

## Build

Install Docker and the NVIDIA Container Toolkit on the Linux host. The host driver
must support CUDA 12.8. Building does not require a GPU. Allow approximately 40 GB
of free Docker storage for downloading and unpacking the image and dependencies.
Model weights and datasets require additional space and are not included.

```bash
docker build -t segowam:local .
```

The image installs both `server` and `train` extras, including DeepSpeed. CUDA
extensions can compile on first use; persist `/cache` to reuse them.

## Inference

Choose a storage directory on a disk with sufficient free space. All downloaded
weights, caches and outputs are mounted outside the container:

```bash
export SEGO_STORAGE=/path/to/segowam-storage
export SEGO_GPU=0
mkdir -p "$SEGO_STORAGE"/{weights,assets,data,outputs,cache}

docker run --rm --gpus "device=$SEGO_GPU" --shm-size=8g \
  --user "$(id -u):$(id -g)" -e HOME=/cache \
  -p 127.0.0.1:8000:8000 \
  -v "$SEGO_STORAGE/weights:/app/weights" \
  -v "$SEGO_STORAGE/cache:/cache" \
  segowam:local
```

The first launch downloads RoboTwin-Clean2Random and the depth VAE. To use an
existing package, place `model.safetensors`, `statistics.json` and `tokenizer/`
under `$SEGO_STORAGE/weights/RoboTwin/`. For RoboTwin-Full, append
`python scripts/serve_policy.py --bundle weights/RoboTwin-Full --host 0.0.0.0`
to the same command. The server listens inside the container on port 8000; the
host binding above permits local clients. For a simulator on another host, use an
SSH tunnel or change the binding on a trusted network (the server has no authentication).

## Training

Prepare the dataset described in [training.md](training.md) under
`$SEGO_STORAGE/data/`. Prepare training assets once:

```bash
docker run --rm --gpus "device=$SEGO_GPU" \
  --user "$(id -u):$(id -g)" -e HOME=/cache \
  -v "$SEGO_STORAGE/weights:/app/weights" \
  -v "$SEGO_STORAGE/assets:/app/assets" \
  -v "$SEGO_STORAGE/cache:/cache" \
  segowam:local python scripts/download_assets.py training
```

Launch on one GPU (change the dataset directory to match its layout):

```bash
docker run --rm --gpus "device=$SEGO_GPU" --shm-size=8g \
  --user "$(id -u):$(id -g)" -e HOME=/cache \
  -v "$SEGO_STORAGE/assets:/app/assets:ro" \
  -v "$SEGO_STORAGE/data:/app/data:ro" \
  -v "$SEGO_STORAGE/outputs:/app/outputs" \
  -v "$SEGO_STORAGE/cache:/cache" \
  segowam:local accelerate launch --config_file configs/accelerate.yaml --num_processes 1 \
    scripts/train.py --data-root data/robotwin_3d --output outputs/train/robotwin \
    training.batch_size=1
```

Memory needs depend on the model, video windows and batch size; the container
does not reduce them. For multiple GPUs, select the devices with `--gpus` and set
`--num_processes` accordingly. See [training.md](training.md) for resumption and
configuration overrides.

## Check the environment

```bash
docker run --rm --gpus "device=$SEGO_GPU" segowam:local \
  python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); print((torch.ones(2, device="cuda") + 1).cpu())'
docker run --rm segowam:local python scripts/serve_policy.py --help
docker run --rm segowam:local python scripts/train.py --show-config
```

These checks cover the GPU runtime and CLI/configuration loading. A full policy
forward requires the released weights; training also requires the dataset and
pretrained assets.
