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

[Installation](#installation) · [Inference](#inference) · [Training](#training) · [Evaluation](#evaluation) · [Code guide](.github/CONTRIBUTING.md#code-guide)

</div>

<p align="center">
  <img src="docs/assets/teaser.png" alt="SeGo-WAM: semantic and geometric futures for robot actions, with RGB prediction used only during training" width="100%">
</p>

## Overview

**SeGo-WAM** is a world action model that jointly predicts **semantic (DINOv3) and geometric (depth) futures alongside robot actions**. A shared Video Transformer models the world streams, while an independent Action Transformer attends only to depth and semantic tokens. RGB prediction provides auxiliary supervision during training and is skipped at inference.

## News

**December 2026** · The [SeGo-WAM plugin](https://github.com/RainyRobo/lerobot_policy_segowam) now supports inference and fine-tuning in [LeRobot](https://huggingface.co/docs/lerobot/main/third_party_policies).

## Models

| Checkpoint | Training data | Action chunk | Run |
| --- | --- | --- | --- |
| [RoboTwin-Clean2Random](https://huggingface.co/RainyBot/SeGo-WAM/tree/main/RoboTwin) | 50 tasks, clean demos | `32 × 14` | [Quick start](#inference) |
| [RoboTwin-Full](https://huggingface.co/RainyBot/SeGo-WAM/tree/main/RoboTwin-Full) | 50 tasks, clean and randomized demos | `32 × 14` | [Server](docs/inference.md#robotwin-full) |
| [LIBERO](https://huggingface.co/RainyBot/SeGo-WAM/tree/main/LIBERO) | Four LIBERO suites, RGB-D demos | `32 × 7` | [Batched server](docs/inference.md#libero) |

## Installation

Use Linux with an NVIDIA GPU, Python 3.10 and [uv](https://docs.astral.sh/uv/). The lockfile pins PyTorch 2.7.1 with CUDA 12.8.

```bash
git clone https://github.com/RainyRobo/SeGo-WAM.git
cd SeGo-WAM
uv sync --locked --extra server
```

For training, run `uv sync --locked --extra train --extra server`. For Docker, run `docker build -t segowam:local .` and follow the [container guide](docs/docker.md).

## Inference

Start the RoboTwin-Clean2Random server on the local machine.

```bash
uv run --locked --extra server python scripts/serve_policy.py --host 127.0.0.1 --port 8000
```

The first launch downloads the model to `weights/RoboTwin` and loads the [PrismWAM depth VAE](https://huggingface.co/THUSI-Lab/PrismWAM) separately. Connect with [wam-client](packages/wam-client) or use the [Python policy](docs/inference.md#python-api). The server has no authentication. Only expose it on a trusted network.

## Training

Prepare the [RoboTwin RGB-D data](docs/training.md#data), then launch the default eight-GPU recipe.

```bash
uv run --locked python scripts/download_assets.py training --bundle weights/RoboTwin --output assets
uv run --locked --extra train accelerate launch --config_file configs/accelerate.yaml scripts/train.py \
  --data-root /path/to/robotwin_dataset --output outputs/train/robotwin
```

See [configuration and overrides](docs/training.md#launch), [resuming a run](docs/training.md#checkpoints) and [LIBERO training](docs/training.md#libero-training).

## Evaluation

| Benchmark | Simulator setup | Run and report |
| --- | --- | --- |
| RoboTwin 2.0 | [Install the submodule and assets](docs/evaluation.md#setup) | [Connect to a running server](docs/evaluation.md#run) · [Report results](docs/evaluation.md#report) |
| LIBERO / LIBERO+ | [Install the isolated environments](docs/evaluation.md#setup-1) | [Launch servers and workers together](docs/evaluation.md#run-1) |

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

SeGo-WAM uses the [MIT License](LICENSE). See [NOTICE](NOTICE) for third-party licenses.
