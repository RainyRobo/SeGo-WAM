---
license: other
license_name: component-licenses
license_link: https://github.com/RainyRobo/SeGo-WAM/blob/main/NOTICE
tags:
- robotics
- robotwin
- world-model
- safetensors
---

# SeGo-WAM: Does Action Need Appearance? Semantics and Geometry Suffice

Checkpoints for [SeGo-WAM](https://github.com/RainyRobo/SeGo-WAM), a world action model that jointly predicts semantic and depth futures with robot actions.

| Package | Training data |
| --- | --- |
| `RoboTwin/` | RoboTwin, 50 tasks, clean demos (Clean2Random) |
| `RoboTwin-Full/` | RoboTwin, 50 tasks, clean + randomized demos |
| `LIBERO/` | LIBERO, four suites, RGB-D demos |

Each package contains `model.safetensors`, `statistics.json` and `tokenizer/`. The depth VAE is downloaded separately from [PrismWAM](https://huggingface.co/THUSI-Lab/PrismWAM). RoboTwin takes three-camera RGB-D, a 14-D joint state and an instruction, and returns 32 × 14 joint actions. LIBERO takes two 224×224 RGB-D cameras (tiled horizontally), an 8-D end-effector state and an instruction, and returns 32 × 7 actions.

## Usage

```bash
git clone https://github.com/RainyRobo/SeGo-WAM.git && cd SeGo-WAM
uv sync --locked --extra server
uv run --locked --extra server python scripts/serve_policy.py --host 127.0.0.1 --port 8000   # downloads RoboTwin/
```

See the [evaluation guide](https://github.com/RainyRobo/SeGo-WAM/blob/main/docs/evaluation.md) for the benchmark protocol.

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

Code is MIT. Bundled components keep their own licenses: DINOv3 (DINOv3 License) and Wan2.2 (Apache-2.0). See [NOTICE](https://github.com/RainyRobo/SeGo-WAM/blob/main/NOTICE).
