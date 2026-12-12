"""Train SeGo-WAM on RoboTwin or LIBERO."""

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
    parser.add_argument("--benchmark", choices=("robotwin", "libero"),
                        help="Dataset recipe (default: robotwin; inferred from a resumed run)")
    parser.add_argument("--config")
    parser.add_argument("--data-root")
    parser.add_argument("--output", help="New run directory (default: outputs/train/<benchmark>)")
    parser.add_argument("--resume", help="resume/epoch_XXX directory of an existing run")
    parser.add_argument("--show-config", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)

    if args.resume:
        if args.config or args.overrides or args.output:
            parser.error("--resume continues the saved run; --config, --output and overrides are not allowed")
        output = Path(args.resume).resolve().parents[1]
        cfg = OmegaConf.load(output / "config.yaml")
        saved = "libero" if OmegaConf.select(cfg, "model.view_layout") == "libero_horizontal" else "robotwin"
        if args.benchmark is not None and args.benchmark != saved:
            parser.error(f"--benchmark {args.benchmark} does not match the resumed {saved} run")
        args.benchmark = saved
    else:
        args.benchmark = args.benchmark or "robotwin"
        output = Path(args.output or f"outputs/train/{args.benchmark}")
        default = ROOT / "configs/libero.yaml" if args.benchmark == "libero" else None
        cfg = load_config(args.config or default, args.overrides)
    if args.show_config:
        print(OmegaConf.to_yaml(cfg, resolve=True))
        return
    env_var = "LIBERO_DATA_ROOT" if args.benchmark == "libero" else "ROBOTWIN_DATA_ROOT"
    if args.data_root is None:
        args.data_root = os.environ.get(env_var)
    if not args.data_root:
        parser.error(f"Set --data-root or {env_var}")
    if not args.resume and output.exists():
        parser.error(f"{output} exists; choose a new --output or use --resume")

    import torch
    from accelerate import PartialState
    from accelerate.utils import broadcast_object_list
    from wam.datasets import LiberoDataset, RoboTwinDataset
    from wam.datasets.statistics import load_statistics, save_statistics
    from wam.runtime import create_model
    from wam.training.loop import Trainer

    dataset_cls = LiberoDataset if args.benchmark == "libero" else RoboTwinDataset
    use_cpu = not torch.cuda.is_available() or os.environ.get("ACCELERATE_USE_CPU", "").lower() in ("1", "true")
    state = PartialState(cpu=True, backend="gloo") if use_cpu else PartialState()
    config = as_dict(cfg)
    # Fit normalization statistics once on the main process and share them.
    dataset = None
    if state.is_main_process:
        saved = load_statistics(output / "statistics.json") if args.resume else None
        dataset = dataset_cls(args.data_root, config["data"], training=True, statistics=saved)
    statistics = [dataset.statistics if dataset is not None else None]
    broadcast_object_list(statistics)
    statistics = statistics[0]
    if dataset is None:
        dataset = dataset_cls(args.data_root, config["data"], training=True, statistics=statistics)
    validation = None
    if config["data"].get("val_fraction", 0.01):
        validation = dataset_cls(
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
