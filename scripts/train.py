"""Train SeGo-WAM on RoboTwin."""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv=None):
    from omegaconf import OmegaConf
    from wam.config import as_dict, load_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--data-root", default=os.environ.get("ROBOTWIN_DATA_ROOT"))
    parser.add_argument("--output", help="New run directory (default: outputs/train/robotwin)")
    parser.add_argument("--resume", help="resume/epoch_XXX directory of an existing run")
    parser.add_argument("--show-config", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)

    if args.resume:
        if args.config or args.overrides or args.output:
            parser.error("--resume continues the saved run; --config, --output and overrides are not allowed")
        output = Path(args.resume).resolve().parents[1]
        cfg = OmegaConf.load(output / "config.yaml")
    else:
        output = Path(args.output or "outputs/train/robotwin")
        cfg = load_config(args.config, args.overrides)
    if args.show_config:
        print(OmegaConf.to_yaml(cfg, resolve=True))
        return
    if not args.data_root:
        parser.error("Set --data-root or ROBOTWIN_DATA_ROOT")
    if not args.resume and output.exists():
        parser.error(f"{output} exists; choose a new --output or use --resume")

    import torch
    from accelerate import PartialState
    from accelerate.utils import broadcast_object_list
    from wam.datasets import RoboTwinDataset
    from wam.datasets.statistics import load_statistics, save_statistics
    from wam.runtime import create_model
    from wam.training.loop import Trainer

    use_cpu = not torch.cuda.is_available() or os.environ.get("ACCELERATE_USE_CPU", "").lower() in ("1", "true")
    state = PartialState(cpu=True, backend="gloo") if use_cpu else PartialState()
    config = as_dict(cfg)
    # Fit normalization statistics once on the main process and share them.
    dataset = None
    if state.is_main_process:
        saved = load_statistics(output / "statistics.json") if args.resume else None
        dataset = RoboTwinDataset(args.data_root, config["data"], training=True, statistics=saved)
    statistics = [dataset.statistics if dataset is not None else None]
    broadcast_object_list(statistics)
    statistics = statistics[0]
    if dataset is None:
        dataset = RoboTwinDataset(args.data_root, config["data"], training=True, statistics=statistics)
    validation = None
    if config["data"].get("val_fraction", 0.01):
        validation = RoboTwinDataset(
            args.data_root, config["data"], training=False,
            statistics=statistics, metadata=dataset.metadata,
        )

    initialization = config["training"]["initialization"]
    pretrained = initialization == "pretrained"
    model = create_model(cfg, device=str(state.device), pretrained=pretrained,
                         bundle=None if pretrained else initialization)
    trainer = Trainer(model, dataset, config["training"], output, validation=validation, resume=args.resume)
    if state.is_main_process:
        OmegaConf.save(cfg, output / "config.yaml", resolve=True)
        save_statistics(statistics, output / "statistics.json")
    trainer.train()
    trainer.accelerator.end_training()  # destroy the process group so NCCL ranks exit cleanly


if __name__ == "__main__":
    main()
