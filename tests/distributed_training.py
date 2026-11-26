"""Subprocess fixture exercising real two-rank save and continuation."""
import argparse
import json
from pathlib import Path

import torch
from accelerate import PartialState
from safetensors.torch import load_file
from torch.utils.data import Dataset

from wam.training.loop import Trainer


class Samples(Dataset):
    def __len__(self):
        return 15

    def __getitem__(self, index):
        return {"x": torch.tensor([index / 15]), "y": torch.tensor([index / 30])}


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mot = torch.nn.Linear(1, 1)

    def forward(self, sample):
        prediction = self.mot(sample["x"]) + torch.rand_like(sample["x"]) * .01
        return (prediction - sample["y"]).square().mean(), {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("full", "resume"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    state = PartialState(cpu=True, backend="gloo")
    torch.manual_seed(42)
    cfg = dict(mixed_precision="no", global_batch=8, batch_size=2, num_workers=0,
               seed=42, max_steps=None, epochs=3, learning_rate=.001, weight_decay=.01,
               betas=[.9, .95], warmup_ratio=.05, min_lr_ratio=.01, max_grad_norm=1.,
               gradient_checkpointing=False, keep_states=2, validation_every=0,
               validation_batches=1)
    resume = args.output / "resume/epoch_002" if args.phase == "resume" else None
    trainer = Trainer(Model(), Samples(), cfg, args.output, resume=resume)
    assert trainer.train() == 6
    state.wait_for_everyone()
    if state.is_main_process:
        weights = load_file(str(args.output / "checkpoints/epoch_003/model.safetensors"))
        result = {"weights": {k: v.tolist() for k, v in weights.items()},
                  "lr": trainer.optimizer.param_groups[0]["lr"], "step": trainer.step,
                  "epoch": trainer.epoch, "batch": trainer.batch_in_epoch}
        expected = args.output / "expected.json"
        if args.phase == "full":
            expected.write_text(json.dumps(result))
            assert len(list((args.output / "resume").glob("epoch_*"))) == 2
            assert len(list((args.output / "checkpoints").glob("epoch_*/model.safetensors"))) == 3
        else:
            assert result == json.loads(expected.read_text()), "Continuation differs from uninterrupted training"
        print(f"VERIFIED {args.phase}: six updates, completed epochs, exact recovery", flush=True)


if __name__ == "__main__":
    main()
