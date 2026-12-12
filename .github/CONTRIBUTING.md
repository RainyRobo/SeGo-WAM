# Contributing

Bug reports and pull requests are welcome. For issues, please include the command, config overrides, traceback and your Python/PyTorch/GPU versions.

## Code guide

Start with the command you want to change. The [scripts](../scripts) select a benchmark and load [YAML settings](../configs). The model, policies and training loop live in [`src/wam`](../src/wam).

| Task | Entry point | Implementation |
| --- | --- | --- |
| Load a model | [`runtime.create_model`](../src/wam/runtime.py) | [WAM](../src/wam/models/wan22/wam.py), [stream attention](../src/wam/models/world_model/attention.py), [checkpoint I/O](../src/wam/checkpoint.py) |
| Serve a policy | [`serve_policy.py`](../scripts/serve_policy.py) | [WebSocket server](../src/wam/serving), [benchmark policies](../src/wam/policies), [standalone client](../packages/wam-client) |
| Train or resume | [`train.py`](../scripts/train.py) | [Datasets](../src/wam/datasets), [training loop](../src/wam/training/loop.py), [resume state](../src/wam/training/checkpoints.py) |
| Evaluate | [RoboTwin](../experiments/robotwin/eval/run_eval.py) or [LIBERO](../experiments/libero/eval/run_eval.py) | [Simulator setup and protocols](../docs/evaluation.md) |

The [LIBERO runner](../experiments/libero/eval/run_eval.py) checks an implementation hash before resuming. Moving or editing Python or YAML files in `src/wam`, `scripts`, `configs` or `experiments/libero/eval` changes that hash. Use a new output directory to compare runs across such changes.

## Pull requests

Run the [CPU tests](../tests) and lint checks from the repository root.

```bash
uv sync --locked --extra train --extra server --extra test
uv run --locked --extra train --extra server --extra test python -m pytest tests -q
uvx pre-commit run --all-files
```

Tests run on CPU and do not download model weights or simulation assets. If you change dependencies, commit `pyproject.toml` and the regenerated `uv.lock` together.
