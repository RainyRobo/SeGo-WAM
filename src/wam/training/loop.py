"""Joint training with deterministic epoch sampling and separate local resume state."""
import json
import math
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Sampler
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

def seed_worker(worker_id):
    import numpy as np
    import random
    import os
    base = torch.initial_seed() - worker_id
    sequence = np.random.SeedSequence([base, worker_id, int(os.environ.get("RANK", "0"))])
    np.random.seed(sequence.generate_state(4))
    torch_sequence, random_sequence, _ = sequence.spawn(3)
    torch.manual_seed(int(torch_sequence.generate_state(1, dtype=np.uint64)[0]))
    words = random_sequence.generate_state(2, dtype=np.uint64)
    random.seed((int(words[0]) << 64) + int(words[1]))

class EpochSampler(Sampler):
    def __init__(self, dataset, seed=42):
        self.dataset, self.seed, self.epoch, self.offset = dataset, int(seed), 0, 0
    def set_epoch(self, epoch):
        self.epoch = int(epoch)
    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        return iter(torch.randperm(len(self.dataset), generator=generator).tolist()[self.offset:])
    def __len__(self):
        return len(self.dataset) - self.offset

def accumulation_steps(global_batch, batch_size, processes):
    divisor = int(batch_size) * int(processes)
    if divisor <= 0 or int(global_batch) <= 0 or int(global_batch) % divisor:
        raise ValueError("global_batch must be a positive multiple of batch_size × processes")
    return int(global_batch) // divisor

def build_scheduler(optimizer, total, warmup_ratio=.05, min_lr_ratio=.01):
    total = max(int(total), 1)
    warmup = min(int(total * warmup_ratio), total - 1)
    cosine = CosineAnnealingLR(optimizer, T_max=max(total-warmup, 1), eta_min=optimizer.param_groups[0]["lr"] * min_lr_ratio)
    if not warmup:
        return cosine
    linear = LinearLR(optimizer, start_factor=1/warmup, end_factor=1, total_iters=warmup)
    return SequentialLR(optimizer, [linear, cosine], milestones=[warmup])

class Trainer:
    def __init__(self, model, dataset, cfg, output, *, validation=None, resume=None):
        from accelerate import Accelerator, DataLoaderConfiguration
        from accelerate.utils import set_seed
        self.cfg, self.output = dict(cfg), Path(output)
        self.model, self.dataset, self.validation = model, dataset, validation
        import os
        accumulation = accumulation_steps(cfg["global_batch"], cfg["batch_size"],
                                           int(os.environ.get("WORLD_SIZE", "1")))
        os.environ["ACCELERATE_GRADIENT_ACCUMULATION_STEPS"] = str(accumulation)
        self.accelerator = Accelerator(
            mixed_precision=cfg["mixed_precision"],
            gradient_accumulation_steps=accumulation,
            step_scheduler_with_optimizer=False,
            dataloader_config=DataLoaderConfiguration(even_batches=True),
        )
        set_seed(int(cfg["seed"]))
        self.sampler = EpochSampler(dataset, cfg["seed"])
        self.loader = DataLoader(dataset, batch_size=cfg["batch_size"], sampler=self.sampler,
                                 num_workers=cfg["num_workers"], pin_memory=True, worker_init_fn=seed_worker)
        self.epoch, self.batch_in_epoch, self.step = 0, 0, 0
        # Encoders remain frozen even when the parent model changes training mode.
        for name in ("vae", "depth_vae", "text_encoder", "semantic_compressor"):
            module = getattr(model, name, None)
            if module is not None:
                module.eval().requires_grad_(False)
        encoder = getattr(model, "semantic_encoder", None)
        if encoder is not None and getattr(encoder, "model", None) is not None:
            encoder.model.eval().requires_grad_(False)
        parameters = [p for p in model.parameters() if p.requires_grad]
        # ZeRO flattens each group; bounded groups avoid its int32 partition limit.
        groups, current, size = [], [], 0
        for p in parameters:
            if current and size + p.numel() > 1_500_000_000:
                groups.append({"params": current})
                current, size = [], 0
            current.append(p)
            size += p.numel()
        if current:
            groups.append({"params": current})
        self.optimizer = torch.optim.AdamW(groups, lr=cfg["learning_rate"],
                                           betas=tuple(cfg["betas"]), weight_decay=cfg["weight_decay"])
        per_epoch = math.ceil(math.ceil(len(dataset) / (cfg["batch_size"] * self.accelerator.num_processes)) /
                              self.accelerator.gradient_accumulation_steps)
        self.total = int(cfg["max_steps"] or (int(cfg["epochs"]) * per_epoch))
        self.scheduler = build_scheduler(self.optimizer, self.total, cfg["warmup_ratio"], cfg["min_lr_ratio"])
        if hasattr(model, "configure_video_moe_warmup"):
            model.configure_video_moe_warmup(self.total)
        if hasattr(model, "video_expert"):
            model.video_expert.use_gradient_checkpointing = bool(cfg["gradient_checkpointing"])
        if hasattr(model, "action_expert"):
            model.action_expert.use_gradient_checkpointing = bool(cfg["gradient_checkpointing"])
        plugin = self.accelerator.state.deepspeed_plugin
        if plugin is not None:
            plugin.deepspeed_config["gradient_clipping"] = float(cfg["max_grad_norm"])
        self.model, self.optimizer, self.loader, self.scheduler = self.accelerator.prepare(
            model, self.optimizer, self.loader, self.scheduler)
        self.unwrapped = self.accelerator.unwrap_model(self.model)
        self.optimizer.zero_grad(set_to_none=True)
        if resume:
            state = Path(resume)
            if not (state / "progress.json").is_file():
                raise ValueError(f"Incomplete resume state: {state}; progress.json is missing")
            progress = json.loads((state / "progress.json").read_text())
            self.accelerator.load_state(str(state))
            self.epoch, self.batch_in_epoch, self.step = (int(progress[k]) for k in ("epoch", "batch", "step"))
        self.output.mkdir(parents=True, exist_ok=True)
        self._last_saved_progress = None

    def _encode_text(self, sample):
        model = self.unwrapped
        if "context" in sample or not hasattr(model, "encode_prompt"):
            return sample
        with torch.no_grad():
            contexts, masks = [], []
            for prompt in sample["prompt"]:
                context, mask = model.encode_prompt(prompt)
                contexts.append(context[0])
                masks.append(mask[0])
            sample["context"], sample["context_mask"] = torch.stack(contexts), torch.stack(masks)
        return sample

    def save(self):
        from wam.checkpoint import save_model
        from accelerate.utils import broadcast_object_list
        from wam.training.checkpoints import staging_directory, write_progress, publish_directory, prune_states
        acc = self.accelerator
        progress = {"epoch": self.epoch, "batch": self.batch_in_epoch, "step": self.step}
        if progress == self._last_saved_progress:
            return
        paths = [None]
        if acc.is_main_process:
            name = f"epoch_{self.epoch:03d}"
            if any((self.output / group / name).exists() for group in ("checkpoints", "resume")):
                name += f"_step_{self.step:09d}_{time.time_ns()}"
            paths[0] = [
                str(staging_directory(self.output / "checkpoints", name)),
                str(staging_directory(self.output / "resume", name)),
                name,
            ]
        broadcast_object_list(paths)
        directory, state, name = paths[0]
        directory, state = Path(directory), Path(state)
        acc.wait_for_everyone()
        if acc.is_main_process:
            save_model(self.unwrapped, directory / "model.safetensors")
            if hasattr(self.dataset, "statistics"):
                from wam.datasets.statistics import save_statistics
                save_statistics(self.dataset.statistics, directory / "statistics.json")
            model = self.unwrapped
            tokenizer = getattr(model, "tokenizer", None)
            if tokenizer is not None:
                getattr(tokenizer, "tokenizer", tokenizer).save_pretrained(directory / "tokenizer")
        acc.save_state(str(state))
        # All optimizer partitions and RNG files must exist before publication.
        acc.wait_for_everyone()
        if acc.is_main_process:
            write_progress(state / "progress.json", progress)
            publish_directory(directory, self.output / "checkpoints" / name)
            publish_directory(state, self.output / "resume" / name)
            prune_states(self.output / "resume", int(self.cfg["keep_states"]))
        acc.wait_for_everyone()
        self._last_saved_progress = progress

    def validate(self):
        if self.validation is None:
            return
        acc = self.accelerator
        model = self.unwrapped
        model.eval()
        losses = []
        loader = DataLoader(self.validation, batch_size=1, num_workers=0)
        # All ranks run the same count of forwards; no DDP collective is skipped.
        with torch.no_grad():
            for number, sample in enumerate(loader):
                if number >= self.cfg["validation_batches"]:
                    break
                sample = self._encode_text(sample)
                with acc.autocast():
                    loss, _ = model(sample)
                losses.append(loss.detach().float())
        if losses:
            value = acc.reduce(torch.stack(losses).mean().to(acc.device), reduction="mean")
            acc.print(f"validation loss={value.item():.6f}")
        model.train()

    def train(self):
        from wam.training.metrics import StepMetrics, write_metrics
        acc = self.accelerator
        model = self.unwrapped
        metrics = StepMetrics()
        started = time.monotonic()
        if self.step >= self.total:
            acc.print(f"Already at step {self.step}/{self.total}; nothing to train")
        while self.epoch < self.cfg["epochs"] and self.step < self.total:
            self.sampler.epoch = self.epoch
            self.sampler.offset = self.batch_in_epoch * self.cfg["batch_size"] * acc.num_processes
            if hasattr(self.loader, "set_epoch"):
                self.loader.set_epoch(self.epoch)
            # Workers and augmentation restart deterministically at each epoch.
            from accelerate.utils import set_seed
            if self.batch_in_epoch == 0:
                set_seed(int(self.cfg["seed"]) + self.epoch, device_specific=True)
            model.train()
            epoch_completed = False
            for sample in self.loader:
                epoch_completed = bool(acc.gradient_state.end_of_dataloader)
                sample = self._encode_text(sample)
                with acc.accumulate(self.model):
                    if hasattr(model, "set_video_moe_optimizer_step"):
                        model.set_video_moe_optimizer_step(self.step)
                    with acc.autocast():
                        loss, components = self.model(sample)
                    metrics.add(loss, components)
                    acc.backward(loss)
                    self.batch_in_epoch += 1
                    if acc.sync_gradients:
                        grad_norm = acc.clip_grad_norm_(self.model.parameters(), self.cfg["max_grad_norm"])
                        self.optimizer.step()
                        if not acc.optimizer_step_was_skipped:
                            self.scheduler.step()
                        self.optimizer.zero_grad(set_to_none=True)
                        self.step += 1
                        values = metrics.finish(acc)
                        values.update(
                            epoch=self.epoch + 1, step=self.step,
                            learning_rate=self.optimizer.param_groups[0]["lr"],
                            seconds_per_step=time.monotonic() - started,
                            optimizer_step_skipped=bool(acc.optimizer_step_was_skipped),
                        )
                        if grad_norm is not None:
                            values["grad_norm"] = float(grad_norm)
                        acc.print(f"epoch={self.epoch+1} step={self.step}/{self.total} loss={values['loss']:.6f}")
                        if acc.is_main_process:
                            write_metrics(self.output / "metrics.jsonl", values)
                        started = time.monotonic()
                        if self.cfg["validation_every"] and self.step % self.cfg["validation_every"] == 0:
                            self.validate()
                        if self.step >= self.total:
                            break
                        if self.cfg.get("save_every", 0) and self.step % int(self.cfg["save_every"]) == 0:
                            self.save()
            if epoch_completed:
                self.epoch += 1
                self.batch_in_epoch = 0
            self.sampler.offset = 0
            self.save()
        return self.step
