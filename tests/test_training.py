import pytest
import torch
from wam.training.loop import accumulation_steps, build_scheduler, EpochSampler

def test_batch_budget_and_epoch_order():
    assert accumulation_steps(256, 2, 64) == 2
    with pytest.raises(ValueError):
        accumulation_steps(7, 2, 2)
    sampler = EpochSampler(range(20), seed=42)
    first = list(sampler)
    sampler.epoch = 1
    assert sorted(first) == list(range(20))
    assert first != list(sampler)
    sampler.epoch = 0
    sampler.offset = 8
    assert list(sampler) == first[8:]

def test_lr_warmup_cosine_and_resume():
    p = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([p], lr=1e-4)
    scheduler = build_scheduler(optimizer, 100, .05, .01)
    values = []
    for step in range(60):
        optimizer.step(); scheduler.step(); values.append(optimizer.param_groups[0]["lr"])
    state = scheduler.state_dict()
    saved_optim = optimizer.state_dict()
    restored_optim = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=1e-4)
    restored = build_scheduler(restored_optim, 100, .05, .01)
    restored_optim.load_state_dict(saved_optim); restored.load_state_dict(state)
    for step in range(40):
        optimizer.step(); scheduler.step()
        restored_optim.step(); restored.step()
        assert optimizer.param_groups[0]["lr"] == restored_optim.param_groups[0]["lr"]
    assert max(values) == pytest.approx(1e-4)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-6)


def test_two_rank_gloo_training_and_exact_epoch_resume(tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, GLOO_SOCKET_IFNAME="lo", ACCELERATE_USE_CPU="true", OMP_NUM_THREADS="2")
    env["PYTHONPATH"] = str(root / "src")
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
               str(root / "tests/distributed_training.py")]
    for phase in ("full", "resume"):
        result = subprocess.run(command + [phase, str(tmp_path / "run")], env=env,
                                capture_output=True, text=True, timeout=90)
        assert result.returncode == 0, result.stdout + result.stderr
        assert f"VERIFIED {phase}" in result.stdout


def test_step_metrics_average_accumulation_and_nonfinite_json(tmp_path):
    import json
    from types import SimpleNamespace
    from wam.training.metrics import StepMetrics, write_metrics

    metrics = StepMetrics()
    for value in (2., 4.):
        loss = torch.tensor(value, requires_grad=True)
        metrics.add(loss, {"loss_action": loss * 2})
    values = metrics.finish(SimpleNamespace(reduce=lambda value, reduction: value))
    assert values == {"loss": 3., "loss_action": 6.}
    assert not metrics.sums
    write_metrics(tmp_path / "metrics.jsonl", {**values, "grad_norm": float("nan")})
    assert json.loads((tmp_path / "metrics.jsonl").read_text())["grad_norm"] is None


def test_checkpoint_publication_never_overwrites_complete_directory(tmp_path):
    from wam.training.checkpoints import staging_directory, write_progress, publish_directory, prune_states

    parent = tmp_path / "resume"
    first = staging_directory(parent, "epoch_000")
    assert not list(parent.glob("epoch_*"))
    write_progress(first / "progress.json", {"epoch": 0, "batch": 1, "step": 1})
    publish_directory(first, parent / "epoch_000")
    second = staging_directory(parent, "epoch_000")
    with pytest.raises(FileExistsError):
        publish_directory(second, parent / "epoch_000")
    assert (parent / "epoch_000/progress.json").is_file()
    prune_states(parent, 1)
    assert second.exists()  # Never prune an incomplete directory as a complete state.


def test_two_rank_mid_epoch_resume_reports_worker_rng_limitation(tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, GLOO_SOCKET_IFNAME="lo", ACCELERATE_USE_CPU="true", OMP_NUM_THREADS="2")
    env["PYTHONPATH"] = str(root / "src")
    command = [
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
        str(root / "tests/distributed_mid_epoch.py"),
    ]
    for phase in ("full", "interrupt", "resume"):
        result = subprocess.run(command + [phase, str(tmp_path)], env=env,
                                capture_output=True, text=True, timeout=90)
        if phase != "resume":
            assert result.returncode == 0, result.stdout + result.stderr
        else:
            # Keep this limitation explicit until a separately reviewed RNG
            # recovery design can preserve worker prefetch and augmentation state.
            assert result.returncode != 0
            assert "Mid-epoch worker augmentation differs after restore" in result.stderr, (
                result.stdout + result.stderr
            )
