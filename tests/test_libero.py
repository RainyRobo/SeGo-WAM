"""LIBERO data, policy, training and evaluation contracts (no simulator needed)."""
import asyncio
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "packages/wam-client/src"))


def test_public_config_interface():
    from wam.config import load_config

    cfg = load_config(ROOT / "configs/libero.yaml")
    assert cfg.model.proprio_dim == 8
    assert cfg.model.action_dit_config.action_dim == 7
    assert cfg.model.view_layout == "libero_horizontal"
    assert cfg.inference.step_cache == {"cosine_threshold": 0.99, "max_skips": 3}
    assert cfg.inference.num_inference_steps == 10
    assert cfg.inference.action_horizon == 32
    assert cfg.training.mixed_precision == "bf16"


def test_horizontal_depth_units_and_camera_order():
    from wam.view_layout import get_view_layout
    from wam.models.geometry.depth_vae import depth_vae_frame

    layout = get_view_layout("libero_horizontal")
    assert layout.vae_grid == (14, 28)
    value = depth_vae_frame({"image": torch.zeros(1, 256, 256),
                            "wrist_image": torch.full((1, 256, 256), 1.5)},
                           view_layout=layout.name)
    assert value.shape == (1, 1, 224, 448)
    assert (value[..., :224] == -1).all()
    assert (value[..., 224:] == 1).all()
    with pytest.raises(ValueError):
        get_view_layout("unknown")


def test_action_reads_main_semantic_and_all_depth():
    from wam.models.world_model.attention import BlockSpec, build_joint_attention_masks

    blocks = [BlockSpec(name, 24, 8) for name in ("depth", "semantic")]
    mask = build_joint_attention_masks(
        world_blocks=blocks, action_seq_len=2, device="cpu",
        semantic_grid=(3, 2, 4), view_layout="libero_horizontal",
        video_to_video_mask=lambda **kw: torch.eye(kw["video_seq_len"], dtype=torch.bool),
    )
    assert mask[-2:, :24].all()
    readable = torch.tensor([[True, True, False, False]]).expand(2, 4).reshape(-1).repeat(3)
    assert torch.equal(mask[-1, 24:48], readable)
    assert not mask[:8, 8:24].any()


def test_minmax_affine_matches_reference_without_clipping():
    from wam.datasets.statistics import minmax_parameters

    stats = {"state": {"default": {"global_min": [0.0, 1.0],
                                  "global_max": [2.0, 1.0]}}}
    scale, offset = minmax_parameters(stats, "state", 2)
    assert torch.equal(scale, torch.ones(2))
    assert torch.equal(offset, -torch.ones(2))
    assert (torch.tensor([100.0, 100.0]) * scale + offset).max() == 99
    with pytest.raises(ValueError):
        minmax_parameters(stats, "state", 8)


def test_resize_matches_pil_crop_and_rejects_invalid():
    from wam.policies.libero import resize_rgb

    image = np.zeros((256, 256, 3), dtype=np.uint8)
    image[:, :128, 0] = 255
    view = resize_rgb(image)
    assert view.shape == (3, 224, 224)
    assert view[0, :, :100].mean() == 1
    with pytest.raises(ValueError):
        resize_rgb(image.astype(np.float32))


def test_minmax_statistics_round_trip(tmp_path):
    from wam.datasets.statistics import load_statistics, save_statistics

    stats = {"action": {"default": {"global_min": [-1.0] * 7, "global_max": [1.0] * 7}},
             "state": {"default": {"global_min": [-2.0] * 8, "global_max": [2.0] * 8}}}
    path = tmp_path / "statistics.json"
    save_statistics(stats, path)
    restored = load_statistics(path)
    assert "global_min" in restored["action"]["default"]
    assert restored["state"]["default"]["global_max"].shape == (8,)


@pytest.mark.parametrize("cache_enabled", [False, True])
def test_batched_noise_preserves_single_request_stream(cache_enabled):
    from test_model import tiny_model
    from wam.models.wan22.denoise_step_cache import DenoiseStepCache

    model = tiny_model().eval()
    depth = torch.randn(1, 48, 2, 3, 2)
    semantic = torch.randn_like(depth)
    context = torch.randn(1, 3, 8)
    kwargs = dict(num_video_frames=5, action_horizon=4, depth_obs=depth,
                  semantic_obs=semantic, context=context, context_mask=torch.ones(1, 3, dtype=torch.bool),
                  seed=42, num_inference_steps=6, skip_rgb_stream=True, return_world=False,
                  step_cache=DenoiseStepCache() if cache_enabled else None)
    single = model.infer_joint_multimodal(**kwargs)["action"]
    batched = model.infer_joint_multimodal(
        **{**kwargs, "depth_obs": depth.repeat(2, 1, 1, 1, 1),
           "semantic_obs": semantic.repeat(2, 1, 1, 1, 1),
           "context": context.repeat(2, 1, 1), "context_mask": torch.ones(2, 3, dtype=torch.bool)},
        batch_seeds=[42, 42],
    )["action"]
    torch.testing.assert_close(batched[0], single, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(batched[1], single, rtol=1e-4, atol=1e-5)


def test_cache_recomputes_only_unstable_rows_and_limits_consecutive_skips():
    from wam.models.wan22.denoise_step_cache import DenoiseStepCache

    cache = DenoiseStepCache()
    calls = [[], []]
    for step in range(10):
        def compute(selection):
            rows = [0, 1] if selection is None else selection.tolist()
            for row in rows:
                calls[row].append(step)
            # Only the second observation changes depth direction on every step.
            depth = torch.tensor([1 if row == 0 else (-1) ** step for row in rows])
            actions = torch.full((len(rows), 1), step + 1.0)
            return {"pred_action": actions, "pred_depth": depth[:, None].float(),
                    "pred_sem_x0": torch.ones_like(actions)}

        preds = cache.predict_batch(compute, 2)
        assert preds["pred_action"].flatten().tolist() == [steps[-1] + 1 for steps in calls]
    assert calls == [[0, 1, 5, 9], list(range(10))]
    assert cache.total_skips == 6


def test_server_batching_is_stateless_and_preserves_row_mapping():
    from wam.serving import WebsocketPolicyServer

    class Policy:
        metadata = {"env": "libero", "action_dim": 7, "state_dim": 8}

        def infer_batch(self, rows):
            return [{"actions": np.full((1, 7), row["number"])} for row in rows]

        def reset(self):
            pass

    async def check():
        server = WebsocketPolicyServer(Policy(), max_batch_size=8, batch_wait_ms=10)
        assert server.metadata["env"] == "libero"
        results = await asyncio.gather(*[server._handle({"number": i}) for i in range(8)])
        for i, result in enumerate(results):
            assert (result["actions"] == i).all()
        server._executor.shutdown()

    asyncio.run(check())
    with pytest.raises(ValueError):
        WebsocketPolicyServer(SimpleNamespace(metadata={"env": "robotwin"}), max_batch_size=8)


def test_eval_task_selection_and_strict_summary(tmp_path):
    from experiments.libero.eval.run_eval import tasks, summarize

    package = tmp_path / "libero/libero/benchmark"
    package.mkdir(parents=True)
    mapping = {suite: [f"{suite}_task"] for suite in
               ("libero_spatial", "libero_object", "libero_goal", "libero_10")}
    (package / "libero_suite_task_map.py").write_text(f"libero_task_map = {mapping!r}")
    selected = tasks(tmp_path, "libero")
    assert len(selected) == 4
    out = tmp_path / "results"
    path = out / selected[0]["suite"] / "task_0000.json"
    path.parent.mkdir(parents=True)
    identity = dict.fromkeys(("model_sha256", "statistics_sha256", "tokenizer_sha256"), "expected")
    protocol = {"trials": 1, "seed": 42, "settle": 30, "replan": 10}
    manifest = {**identity, "protocol": protocol}
    fact = {"suite": selected[0]["suite"], "task_id": selected[0]["task_id"],
            "task_name": selected[0]["name"], "num_trials": 1, "successes": 1,
            "protocol": protocol, "server_metadata": {"inference_identity": dict(identity)},
            "trials": [{"trial": 0, "success": True}]}
    path.write_text(json.dumps(fact))
    report = summarize(out, selected, 1, manifest=manifest)
    assert report["overall"]["tasks_complete"] == 1
    assert report["overall"]["tasks"] == 4
    fact["successes"] = 0
    path.write_text(json.dumps(fact))
    with pytest.raises(ValueError):
        summarize(out, selected, 1)
    fact["successes"] = 1
    manifest["protocol"] = {**protocol, "step_cache": {"cosine_threshold": 0.99, "max_skips": 3}}
    path.write_text(json.dumps(fact))
    with pytest.raises(ValueError, match="cache settings differ"):
        summarize(out, selected, 1, manifest=manifest)
    fact["server_metadata"]["step_cache"] = manifest["protocol"]["step_cache"]
    fact["server_metadata"]["inference_identity"]["model_sha256"] = "wrong"
    path.write_text(json.dumps(fact))
    with pytest.raises(ValueError, match="identity differs"):
        summarize(out, selected, 1, manifest=manifest)


def test_libero_dataset_contract(monkeypatch, tmp_path):
    from wam.datasets import libero as data

    root = tmp_path / "single_lerobot"
    (root / "meta").mkdir(parents=True)
    (root / "meta/info.json").write_text(json.dumps({"fps": 10, "chunks_size": 1000}))
    (root / "meta/episodes.jsonl").write_text(json.dumps({"episode_index": 0, "length": 40}) + "\n")
    (root / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "pick up the butter"}) + "\n")
    monkeypatch.setattr(data, "decode_video", lambda path, indices, fps, depth=False: (
        torch.zeros(len(indices), 256, 256) if depth else torch.zeros(len(indices), 3, 256, 256)
    ))
    monkeypatch.setattr(data.LiberoDataset, "_read_episode", lambda self, key: (
        torch.zeros(40, 7), torch.zeros(40, 8), np.zeros(40, dtype=np.int64)
    ))
    stats = {"action": {"default": {"global_min": [-1.0] * 7, "global_max": [1.0] * 7}},
             "state": {"default": {"global_min": [-2.0] * 8, "global_max": [2.0] * 8}}}
    config = {"num_frames": 33, "action_video_freq_ratio": 4, "image_size": [224, 224],
              "depth_far_m": 1.5, "val_fraction": 0.0, "seed": 42,
              "augmentation": {"enabled": False}}
    dataset = data.LiberoDataset(root, config, training=True, statistics=stats)
    sample = dataset[0]
    assert sample["video"].shape == (3, 9, 224, 448)
    assert sample["views"]["image"].shape == (9, 3, 224, 224)
    assert sample["action"].shape == (32, 7)
    assert sample["proprio"].shape == (32, 8)
    assert sample["depth_vae_frame"].shape == (1, 9, 224, 448)
    assert sample["depth_condition_frame"].shape == (1, 1, 224, 448)
    assert "pick up the butter" in sample["prompt"]


def test_train_cli_libero_config():
    result = subprocess.run(
        [sys.executable, "-I", str(ROOT / "scripts/train.py"), "--benchmark", "libero", "--show-config"],
        cwd=ROOT, text=True, capture_output=True, check=True,
    )
    assert "libero_horizontal" in result.stdout
    assert "global_min" not in result.stdout


def test_libero_config_is_found_in_installed_data(monkeypatch, tmp_path):
    from wam import config

    monkeypatch.setattr(config, "ROOT", tmp_path / "no-checkout")
    monkeypatch.setattr(config.sysconfig, "get_path", lambda name: str(tmp_path))
    target = tmp_path / "share/sego-wam/configs/libero.yaml"
    target.parent.mkdir(parents=True)
    target.write_text("model_file: libero_model.yaml\n")
    target.with_name("libero_model.yaml").write_text("view_layout: libero_horizontal\n")
    assert config.load_config(config.config_path("libero.yaml")).model.view_layout == "libero_horizontal"
