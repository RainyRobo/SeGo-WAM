"""Exercise worker augmentation and an actual mid-epoch restore."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from accelerate import PartialState
from torch.utils.data import Dataset

from wam.training.loop import Trainer


class Samples(Dataset):
    def __len__(self):
        return 32

    def __getitem__(self, index):
        noise = random.random() + float(np.random.rand()) + float(torch.rand(()))
        return {"x": torch.tensor([index / 32]), "y": torch.tensor([noise / 10])}


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mot = torch.nn.Linear(1, 1)

    def forward(self, sample):
        loss = (self.mot(sample["x"]) - sample["y"]).square().mean()
        return loss, {"loss_action": loss.detach()}


class StopAfterSave(Exception):
    pass


class PausingTrainer(Trainer):
    def save(self):
        super().save()
        if self.step == 1:
            raise StopAfterSave


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("full", "interrupt", "resume"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    state = PartialState(cpu=True, backend="gloo")
    torch.manual_seed(42)
    cfg = dict(
        mixed_precision="no", global_batch=8, batch_size=2, num_workers=2,
        seed=42, max_steps=4, epochs=1, learning_rate=.001, weight_decay=.01,
        betas=[.9, .95], warmup_ratio=.05, min_lr_ratio=.01, max_grad_norm=1.,
        gradient_checkpointing=False, keep_states=4, validation_every=0,
        validation_batches=1, save_every=1,
    )
    root = args.output / ("reference" if args.phase == "full" else "resumed")
    resume = root / "resume/epoch_000" if args.phase == "resume" else None
    cls = PausingTrainer if args.phase == "interrupt" else Trainer
    trainer = cls(Model(), Samples(), cfg, root, resume=resume)
    try:
        trainer.train()
    except StopAfterSave:
        assert args.phase == "interrupt"
    if state.is_main_process and args.phase != "interrupt":
        values = {key: value.tolist() for key, value in trainer.unwrapped.state_dict().items()}
        (args.output / f"{args.phase}.json").write_text(json.dumps(values))
        if args.phase == "resume":
            assert values == json.loads((args.output / "full.json").read_text()), (
                "Mid-epoch worker augmentation differs after restore"
            )
    trainer.accelerator.end_training()


if __name__ == "__main__":
    main()
