"""CPU tests using real parquet and lossless RGB/uint16 depth video files."""
from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np
import pyarrow as arrow
import pyarrow.parquet as parquet
import pytest
import torch
import yaml

from wam.datasets import DEFAULT_PROMPT, RoboTwinDataset, load_statistics, save_statistics
from wam.datasets.augmentation import ClipAugment
from wam.datasets.robotwin import CAMERAS, decode_video, depth_vae_frame, split_episodes
from wam.datasets.statistics import denormalize, fit_statistics, normalize


def test_train_and_validation_share_metadata(dataset_root):
    config = {"clean_episodes_per_task": 4, "scene_filter": "clean", "val_fraction": .01}
    train = RoboTwinDataset(dataset_root, config)
    validation = RoboTwinDataset(
        dataset_root, config, training=False, statistics=train.statistics, metadata=train.metadata,
    )
    assert train.info is validation.info
    assert train.episodes is validation.episodes
    assert train.tasks is validation.tasks
    assert train.augmentation is not validation.augmentation


def test_common_depth_preprocessing_preserves_training_boundary_behavior():
    from wam.models.geometry.depth_vae import depth_vae_frame as inference_frame
    from wam.datasets.robotwin import VIEW_SIZES
    import torch.nn.functional as functional

    depth = {key: torch.linspace(-.1, 2., 48).reshape(1, 6, 8) for key in VIEW_SIZES}
    tiles = {
        key: functional.interpolate(
            value.float().clamp(0, 1.5).div(1.5).mul(2).sub(1)[:, None],
            size=size, mode="bilinear", align_corners=False,
        )
        for (key, value), size in zip(depth.items(), VIEW_SIZES.values())
    }
    original = torch.cat((tiles["high"], torch.cat((tiles["left"], tiles["right"]), dim=-1)), dim=-2)
    original = original.permute(1, 0, 2, 3).contiguous()
    assert torch.equal(depth_vae_frame(depth), original)
    assert torch.equal(inference_frame(depth), original)
    depth["high"][0, 0, 0] = float("nan")
    assert torch.isnan(depth_vae_frame(depth)).any()
    assert torch.isfinite(inference_frame(depth)).all()


def test_policy_normalization_reuses_original_arithmetic():
    from wam.policies.robotwin import normalize_vector

    vector = torch.linspace(-1, 1, 14)
    mean, std = torch.arange(14).float() / 10, torch.arange(14).float() / 5
    for moments in (
        {"global_mean": mean, "global_std": std},
        {"mean": mean, "std": std},
    ):
        statistics = {"state": {"default": moments}}
        assert torch.equal(normalize_vector(vector, statistics, "state"), (vector - mean) / (std + 1e-8))
        assert torch.equal(
            normalize_vector(vector, statistics, "state", inverse=True), vector * (std + 1e-8) + mean,
        )


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def identity_statistics():
    return {field: {"default": {"global_mean": torch.zeros(14), "global_std": torch.ones(14)}}
            for field in ("action", "state")}


def write_video(path, frames, depth=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=10)
        stream.width = frames.shape[2]
        stream.height = frames.shape[1]
        stream.pix_fmt = "gray16le" if depth else "bgr0"
        for array in frames:
            frame = av.VideoFrame.from_ndarray(array, format="gray16le" if depth else "rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


@pytest.fixture(scope="module")
def dataset_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("robotwin-data")
    (root / "meta").mkdir()
    info = {
        "fps": 10, "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mkv",
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    mapping = {"task_a": {"episode_start": 0, "episode_end": 4},
               "task_b": {"episode_start": 5, "episode_end": 9}}
    (root / "task_episode_map.json").write_text(json.dumps({"tasks": mapping}))
    (root / "meta/episodes.jsonl").write_text("".join(
        json.dumps({"episode_index": index, "length": 36, "tasks": [f"task_{'a' if index < 5 else 'b'}"]}) + "\n"
        for index in range(10)))
    (root / "meta/tasks.jsonl").write_text("".join(
        json.dumps({"task_index": index, "task": task}) + "\n"
        for index, task in enumerate(["move the object", "中文@place the object"])))
    for episode in range(10):
        action = np.arange(36, dtype=np.float32)[:, None] + episode + np.arange(14)[None] / 10
        state = action + 100
        path = root / f"data/chunk-000/episode_{episode:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        parquet.write_table(arrow.table({"action": action.tolist(), "observation.state": state.tolist(),
                                        "task_index": [int(episode >= 5)] * 36}), path)
        for camera_index, camera in enumerate(CAMERAS.values()):
            rgb = np.zeros((36, 8, 12, 3), dtype=np.uint8)
            rgb[..., camera_index] = np.arange(36, dtype=np.uint8)[:, None, None] + 40 + episode
            rgb[..., (camera_index + 1) % 3] = np.arange(12, dtype=np.uint8)[None, None] * 10
            depth = np.full((36, 8, 12), 750 + 100 * camera_index, dtype=np.uint16)
            depth[:, :, :3] = 0
            depth[:, :, 8:] = 2000
            depth += np.arange(36, dtype=np.uint16)[:, None, None]
            write_video(root / f"videos/chunk-000/observation.images.{camera}/episode_{episode:06d}.mkv", rgb)
            write_video(root / f"videos/chunk-000/observation.depth_ffv1.{camera}/episode_{episode:06d}.mkv", depth, depth=True)
    return root


@pytest.fixture
def config():
    value = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/data.yaml").read_text())
    value.update(clean_episodes_per_task=3, image_size=[8, 12])
    value["augmentation"]["enabled"] = False
    return value


def test_task_scene_split_seed_and_selection():
    mapping = {"task_b": {"episode_start": 8, "episode_end": 15},
               "task_a": {"episode_start": 0, "episode_end": 7}}
    config = {"clean_episodes_per_task": 4, "seed": 42, "val_fraction": .01, "scene_filter": "all"}
    train, val = split_episodes(mapping, config)
    expected = []
    for task_index in range(2):
        start = task_index * 8
        for randomized, members in ((1, list(range(start, start + 4))), (0, list(range(start + 4, start + 8)))):
            np.random.default_rng(np.random.SeedSequence([42, task_index, randomized])).shuffle(members)
            expected.append(members[0])
    assert val == sorted(expected)
    assert sorted(train + val) == list(range(16))
    assert not set(train) & set(val)
    subset = split_episodes(mapping, {**config, "selected_tasks": ["task_b"]})
    assert subset == ([i for i in train if i >= 8], [i for i in val if i >= 8])


def test_task_scene_fraction_uses_floor_and_minimum():
    mapping = {"task": {"episode_start": 0, "episode_end": 11}}
    train, val = split_episodes(mapping, {"clean_episodes_per_task": 6, "val_fraction": .2})
    assert len(train) == 5 and len(val) == 1
    assert split_episodes(mapping, {"clean_episodes_per_task": 6, "val_fraction": 0}) == (list(range(6, 12)), [])


def test_real_sample_shapes_time_alignment_and_padding(dataset_root, config):
    dataset = RoboTwinDataset(dataset_root, config, statistics=identity_statistics())
    assert len(dataset) == 4 * 36
    first = dataset[0]
    assert first["video"].shape == (3, 9, 384, 320)
    assert first["views"]["high"].shape == (9, 3, 256, 320)
    assert first["views"]["left"].shape == first["views"]["right"].shape == (9, 3, 128, 160)
    assert first["action"].shape == first["proprio"].shape == (32, 14)
    assert first["depth_vae_frame"].shape == (1, 9, 384, 320)
    assert first["depth_condition_frame"].shape == (1, 1, 384, 320)
    assert not first["action_is_pad"].any() and not first["image_is_pad"].any()
    episode = dataset.episode_indices[0]
    torch.testing.assert_close(first["action"][:, 0], torch.arange(32).float() + episode)
    torch.testing.assert_close(first["proprio"][:, 0], torch.arange(32).float() + episode + 100)
    assert first["prompt"] == DEFAULT_PROMPT.format(task="move the object")
    high_channel = first["views"]["high"][:, 0, 128, 160]
    torch.testing.assert_close(high_channel, (torch.arange(0, 33, 4).float() + 40 + episode) / 255)
    tail = dataset[35]
    assert tail["image_is_pad"].tolist() == [False] + [True] * 8
    assert tail["action_is_pad"].tolist() == [False] + [True] * 31
    assert tail["proprio_is_pad"].shape == (32,)
    assert torch.equal(tail["video"][:, :1].expand_as(tail["video"]), tail["video"])
    assert torch.equal(tail["action"][:1].expand_as(tail["action"]), tail["action"])
    with pytest.raises(IndexError):
        dataset[len(dataset)]


def test_rgb_views_tile_exactly_and_condition_owns_storage(dataset_root, config):
    dataset = RoboTwinDataset(dataset_root, config, statistics=identity_statistics())
    sample = dataset[0]
    views = sample["views"]
    mosaic = torch.cat((views["high"], torch.cat((views["left"], views["right"]), -1)), -2)
    torch.testing.assert_close(sample["video"], (mosaic * 2 - 1).permute(1, 0, 2, 3), rtol=0, atol=0)
    assert sample["video"].min() >= -1 and sample["video"].max() <= 1
    condition = sample["depth_condition_frame"]
    assert condition.untyped_storage().data_ptr() != sample["depth_vae_frame"].untyped_storage().data_ptr()
    torch.testing.assert_close(condition, sample["depth_vae_frame"][:, :1], rtol=0, atol=0)
    original = condition.clone()
    sample["depth_vae_frame"].fill_(0)
    assert torch.equal(condition, original)


def test_native_uint16_depth_units_and_repeated_timestamps(dataset_root):
    path = dataset_root / "videos/chunk-000/observation.depth_ffv1.cam_high/episode_000000.mkv"
    frames = decode_video(path, [4, 8, 8, 35], 10, depth=True)
    assert frames.dtype == torch.float32
    torch.testing.assert_close(frames[:, 4, 5], torch.tensor([.754, .758, .758, .785]))
    torch.testing.assert_close(frames[:, 4, 0], torch.tensor([.004, .008, .008, .035]))
    assert torch.equal(frames[1], frames[2])
    rgb = dataset_root / "videos/chunk-000/observation.images.cam_high/episode_000000.mkv"
    with pytest.raises(ValueError, match="uint16"):
        decode_video(rgb, [0], 10, depth=True)
    with pytest.raises(ValueError, match="Missing video frames"):
        decode_video(path, [36], 10, depth=True)


def test_depth_normalizes_before_resize_and_preserves_invalid_zero():
    depths = {key: torch.tensor([[[0., .75, 3.]]]) for key in CAMERAS}
    result = depth_vae_frame(depths)
    expected = torch.nn.functional.interpolate(torch.tensor([[[[-1., 0., 1.]]]]),
                                                size=(256, 320), mode="bilinear", align_corners=False)
    torch.testing.assert_close(result[:, :, :256], expected)
    assert result[0, 0, 128, 0] == -1 and result[0, 0, 128, -1] == 1


def test_global_statistics_match_equal_episode_padded_reference():
    episodes = [(torch.arange(n * 14).reshape(n, 14).float() / 10 + shift,
                 torch.arange(n * 14).reshape(n, 14).float() / 20 - shift)
                for n, shift in ((4, 0), (7, 20))]
    statistics = fit_statistics(iter(episodes), action_horizon=32)
    for field, position in (("action", 0), ("state", 1)):
        means, variances = [], []
        for pair in episodes:
            raw = pair[position]
            rows = torch.arange(len(raw))[:, None] + torch.arange(32 if field == "action" else 1)[None]
            windows = raw[rows.clamp_max(len(raw) - 1)]
            means.append(windows.mean(0))
            variances.append(windows.var(0))
        means, variances = torch.stack(means), torch.stack(variances)
        expected_mean = means.mean((0, 1))
        expected_std = (variances + (means - expected_mean).square()).mean((0, 1)).sqrt()
        torch.testing.assert_close(statistics[field]["default"]["global_mean"], expected_mean)
        torch.testing.assert_close(statistics[field]["default"]["global_std"], expected_std)
    raw_weighted = torch.cat([pair[1] for pair in episodes]).mean(0)
    assert not torch.allclose(statistics["state"]["default"]["global_mean"], raw_weighted)


def test_training_only_fit_validation_reuses_statistics(dataset_root, config):
    training = RoboTwinDataset(dataset_root, config)
    validation = RoboTwinDataset(dataset_root, config, training=False, statistics=training.statistics)
    assert not set(training.episode_indices) & set(validation.episode_indices)
    expected = fit_statistics((training._read_episode(index)[:2] for index in training.episode_indices))
    for field in expected:
        for moment in expected[field]["default"]:
            torch.testing.assert_close(training.statistics[field]["default"][moment], expected[field]["default"][moment])
            torch.testing.assert_close(validation.statistics[field]["default"][moment], expected[field]["default"][moment])
    assert validation.augmentation is None
    with pytest.raises(ValueError, match="training statistics"):
        RoboTwinDataset(dataset_root, config, training=False)
    assert validation[-1]["prompt"] == DEFAULT_PROMPT.format(task="place the object")


def test_statistics_save_contains_only_numeric_global_moments(tmp_path):
    statistics = identity_statistics()
    statistics["notes"] = "ignored"
    statistics["count"] = 123
    statistics["action"]["default"]["stepwise_mean"] = torch.zeros(32, 14)
    path = tmp_path / "statistics.json"
    save_statistics(statistics, path)
    payload = json.loads(path.read_text())
    assert set(payload) == {"action", "state"}
    for entry in payload.values():
        assert set(entry) == {"default"}
        assert set(entry["default"]) == {"global_mean", "global_std"}
        assert all(isinstance(number, (int, float)) for values in entry["default"].values() for number in values)
    loaded = load_statistics(path)
    torch.testing.assert_close(loaded["state"]["default"]["global_std"], torch.ones(14))


def test_zscore_unclipped_and_statistics_replacement(dataset_root, config):
    dataset = RoboTwinDataset(dataset_root, config, statistics=identity_statistics())
    sample = dataset[0]
    assert sample["proprio"].max() > 5
    moments = {"global_mean": torch.ones(14), "global_std": torch.arange(14).float()}
    values = torch.arange(28).reshape(2, 14).float()
    restored = denormalize(normalize(values, moments), moments)
    torch.testing.assert_close(restored, values)
    updated = identity_statistics()
    updated["action"]["default"]["global_mean"] += 10
    dataset.statistics = updated
    torch.testing.assert_close(dataset[0]["action"], sample["action"] - 10)


def test_clip_augment_shared_time_noise_and_independent_cameras():
    frame = torch.linspace(.1, .9, 3 * 20 * 24).reshape(1, 3, 20, 24)
    clip = frame.repeat(4, 1, 1, 1)
    video = clip[None].repeat(3, 1, 1, 1, 1)
    augmentation = ClipAugment(p=1, augment_types=["both"], gaussian_noise={"std": .01},
                                  color_jitter={"brightness": .2, "contrast": .2},
                                  random_resized_crop={"scale": [.95, 1], "ratio": "preserve"},
                                  rotate={"degrees": 5, "fill": "mean"})
    torch.manual_seed(42)
    transformed, geometry = augmentation(video)
    assert len(geometry) == 3
    for camera in transformed:
        assert torch.equal(camera[0].expand_as(camera), camera)
    assert not torch.equal(transformed[0], transformed[1])
    assert transformed.min() >= 0 and transformed.max() <= 1


def test_clip_augment_current_output_independent_of_future():
    video = torch.rand(3, 4, 3, 20, 24)
    changed = video.clone()
    changed[:, 1:] = 1
    augmentation = ClipAugment(p=1, augment_types=["both"], gaussian_noise={"std": .01},
                                  color_jitter={"brightness": .2, "contrast": .2, "saturation": .2, "hue": .03},
                                  gamma={"range": [.9, 1.1]}, rotate={"degrees": 5, "fill": "mean"})
    torch.manual_seed(7)
    original, _ = augmentation(video)
    torch.manual_seed(7)
    modified, _ = augmentation(changed)
    assert torch.equal(original[:, 0], modified[:, 0])


def test_clip_augment_depth_replay_uses_metric_nearest_and_invalid_zero():
    frames = torch.arange(1, 25).reshape(1, 4, 6).float().repeat(3, 1, 1)
    params = {"crop": (0., 0., 1., 1.), "aspect": 1.5, "angle": 30.}
    transformed = ClipAugment.apply_depth(frames, params)
    assert set(transformed.unique().tolist()) <= set(frames.unique().tolist()) | {0.}
    assert (transformed == 0).any()
    assert torch.equal(transformed[0].expand_as(transformed), transformed)
    # Same normalized crop also applies when native depth has another grid.
    params = {"crop": (0., .5, 1., .5), "aspect": 1.5, "angle": 0.}
    columns = torch.arange(8).reshape(1, 1, 8).float().repeat(2, 6, 1)
    cropped = ClipAugment.apply_depth(columns, params)
    torch.testing.assert_close(cropped[0, 2], torch.tensor([4., 4., 5., 5., 6., 6., 7., 7.]))


def test_actual_augmentation_keeps_rgb_views_consistent(dataset_root, config):
    config["augmentation"].update(enabled=True, p=1)
    dataset = RoboTwinDataset(dataset_root, config, statistics=identity_statistics())
    torch.manual_seed(12)
    sample = dataset[0]
    views = sample["views"]
    mosaic = torch.cat((views["high"], torch.cat((views["left"], views["right"]), -1)), -2)
    torch.testing.assert_close(sample["video"], (2 * mosaic - 1).permute(1, 0, 2, 3), atol=0, rtol=0)
    torch.testing.assert_close(sample["depth_condition_frame"], sample["depth_vae_frame"][:, :1], atol=0, rtol=0)


def test_missing_depth_fails_requested_sample(dataset_root, config, monkeypatch):
    dataset = RoboTwinDataset(dataset_root, config, statistics=identity_statistics())
    from wam.datasets import robotwin
    original = robotwin.decode_video
    calls = []

    def fail_depth(path, *args, **kwargs):
        calls.append(path)
        if kwargs.get("depth"):
            raise FileNotFoundError("missing native depth")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(robotwin, "decode_video", fail_depth)
    with pytest.raises(FileNotFoundError, match="native depth"):
        dataset[0]
    assert len(calls) == 2
    assert all(f"episode_{dataset.episode_indices[0]:06d}" in str(path) for path in calls)
