# Contributing

Bug reports and pull requests are welcome. For issues, please include the command, config overrides, traceback and your Python/PyTorch/GPU versions.

Before opening a pull request:

```bash
uv sync --locked --extra train --extra server --extra test
uv run --locked --extra train --extra server --extra test python -m pytest tests -q
uvx pre-commit run --all-files
```

Tests run on CPU and do not download model weights or simulation assets. If you change dependencies, commit `pyproject.toml` and the regenerated `uv.lock` together.
