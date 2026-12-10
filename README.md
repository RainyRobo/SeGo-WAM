<div align="center">

# SeGo-WAM: Does Action Need Appearance? Semantics and Geometry Suffice

Yu Liu<sup>1,2</sup>, Jialiang Zhang<sup>1</sup>, Haitao Lin<sup>2</sup>, Ziyi Cai<sup>3</sup>, Yanqi Bao<sup>4</sup>,<br>Zhitong Huang<sup>5</sup>, He Zhang<sup>2</sup>, Shuo Wang<sup>3</sup>, Zipei Fan<sup>1</sup>, Jingbo Zhang<sup>2</sup>

<sup>1</sup> Jilin University &nbsp; <sup>2</sup> Tencent Robotics X &nbsp; <sup>3</sup> Tsinghua University &nbsp; <sup>4</sup> Horizon Robotics &nbsp; <sup>5</sup> Tencent ARC Lab

<p align="center">
  <a href="https://arxiv.org/abs/2611.35609"><img src="https://img.shields.io/badge/arXiv-2611.35609-b31b1b?style=flat&amp;logo=arxiv" alt="arXiv"></a>
  <a href="https://rainyrobo.github.io/SeGo-WAM/"><img src="https://img.shields.io/badge/Project%20Page-SeGo--WAM-blue?style=flat&amp;logo=github" alt="Project Page"></a>
  <a href="https://huggingface.co/RainyBot/SeGo-WAM"><img src="https://img.shields.io/badge/Hugging%20Face-Models-orange?style=flat&amp;logo=huggingface" alt="Hugging Face Models"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat" alt="License: MIT"></a>
</p>

</div>

<p align="center">
  <img src="docs/assets/teaser.png" alt="SeGo-WAM: semantic and geometric futures for robot actions, with RGB prediction used only during training" width="100%">
</p>

## News

- **[December 2026]** 🤗 Happy to bring SeGo-WAM to the [LeRobot](https://huggingface.co/docs/lerobot/main/third_party_policies) community! Our [policy plugin](https://github.com/RainyRobo/lerobot_policy_segowam) is now available for inference and fine-tuning.

## Overview

**SeGo-WAM** is a world action model that jointly predicts **semantic (DINOv3) and geometric (depth) futures alongside robot actions**. A shared Video Transformer models the world streams, while an independent Action Transformer attends only to depth and semantic tokens. RGB prediction provides auxiliary supervision during training and is skipped at inference.

## Models

| Model | Training data | Download |
| --- | --- | --- |
| RoboTwin-Clean2Random | 50 RoboTwin tasks, clean demos | [RoboTwin](https://huggingface.co/RainyBot/SeGo-WAM/tree/main/RoboTwin) |
| RoboTwin-Full | 50 RoboTwin tasks, clean + randomized demos | [RoboTwin-Full](https://huggingface.co/RainyBot/SeGo-WAM/tree/main/RoboTwin-Full) |

Each package contains `model.safetensors`, `statistics.json` and `tokenizer/`. The depth VAE is downloaded separately from [PrismWAM](https://huggingface.co/THUSI-Lab/PrismWAM).

## Installation

Linux, NVIDIA GPU, Python 3.10, PyTorch 2.7.1 / CUDA 12.8. Install [uv](https://docs.astral.sh/uv/), then:

```bash
git clone https://github.com/RainyRobo/SeGo-WAM.git
cd SeGo-WAM
uv sync --locked --extra server                 # inference
uv sync --locked --extra train --extra server   # training
```

Alternatively, build the GPU container for inference and training:

```bash
docker build -t segowam:local .
```

See [Docker quick start](docs/docker.md) for GPU selection, persistent weights/cache,
and training commands. RoboTwin simulation runs separately.

## Inference

```bash
uv run --locked --extra server python scripts/serve_policy.py --host 127.0.0.1 --port 8000
```

On first launch this downloads RoboTwin-Clean2Random to `weights/RoboTwin`. For RoboTwin-Full:

```bash
uv run --locked python scripts/download_assets.py inference --model robotwin-full
uv run --locked --extra server python scripts/serve_policy.py --bundle weights/RoboTwin-Full --host 127.0.0.1 --port 8000
```

The server takes three-camera RGB-D, a 14-D joint state and an instruction, and returns `32 × 14` actions. It has no authentication; use `--host 0.0.0.0` only on a trusted network. A lightweight client is provided in [`packages/wam-client`](packages/wam-client). Python usage:

```python
from wam.policies.robotwin import RobotwinPolicy

policy = RobotwinPolicy("weights/RoboTwin", device="cuda")
actions = policy.infer(observation)["actions"]
```

## Training

Prepare the [Flex-π RoboTwin RGB-D data](docs/training.md#data), then:

```bash
uv run --locked python scripts/download_assets.py training --bundle weights/RoboTwin --output assets
uv run --locked --extra train accelerate launch --config_file configs/accelerate.yaml scripts/train.py \
  --data-root /path/to/robotwin_dataset --output outputs/train/robotwin
```

Settings live in [`configs/`](configs). See [docs/training.md](docs/training.md) for the dataset format, overrides and resumption.

## Evaluation

RoboTwin 2.0 is a submodule in `third_party/RoboTwin`. With a model server running:

```bash
bash scripts/setup_robotwin.sh
source experiments/robotwin/environment/.venv/bin/activate
python experiments/robotwin/eval/run_eval.py --server ws://model-host:8000 --output outputs/eval/robotwin/run01
```

This runs 50 tasks × {clean, randomized} × 100 fixed episodes. See [docs/evaluation.md](docs/evaluation.md) for parallel runs, resumption and reporting.

## Citation

```bibtex
@article{liu2026segowam,
  title   = {SeGo-WAM: Does Action Need Appearance? Semantics and Geometry Suffice},
  author  = {Liu, Yu and Zhang, Jialiang and Lin, Haitao and Cai, Ziyi and Bao, Yanqi and
             Huang, Zhitong and Zhang, He and Wang, Shuo and Fan, Zipei and Zhang, Jingbo},
  journal = {arXiv preprint arXiv:2611.35609},
  year    = {2026}
}
```

## License

MIT. Third-party components keep their own licenses; see [NOTICE](NOTICE).
