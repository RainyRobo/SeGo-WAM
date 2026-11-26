"""Standalone RoboTwin parquet/RGB-D reader."""
from __future__ import annotations

import bisect
import copy
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as vision

from .augmentation import ClipAugment
from .statistics import fit_statistics, normalize, numerical_statistics

DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"
CAMERAS = {"high": "cam_high", "left": "cam_left_wrist", "right": "cam_right_wrist"}
VIEW_SIZES = {"high": (256, 320), "left": (128, 160), "right": (128, 160)}


def split_episodes(task_map: dict, config: dict) -> tuple[list[int], list[int]]:
    """Select scenes and split each task/scene with the original seeded draws."""
    tasks = sorted(task_map)
    selected = config.get("selected_tasks")
    selected = tasks if selected is None else list(selected)
    unknown = set(selected) - set(tasks)
    if unknown:
        raise ValueError(f"Unknown tasks: {sorted(unknown)}")
    scene_filter = config.get("scene_filter", "clean")
    order = config.get("scene_order", "random_clean")
    if scene_filter not in {"clean", "random", "all"} or order not in {"random_clean", "clean_random"}:
        raise ValueError("Unsupported scene selection")
    fraction = float(config.get("val_fraction", 0.01))
    if not 0 <= fraction < 1:
        raise ValueError("val_fraction must be in [0, 1)")
    clean_count = int(config.get("clean_episodes_per_task", 50))
    if clean_count < 1:
        raise ValueError("clean_episodes_per_task must be positive")
    train, val = [], []
    for task in sorted(selected):
        block = task_map[task]
        start, end = int(block["episode_start"]), int(block["episode_end"]) + 1
        if not 0 <= start < end or clean_count > end - start:
            raise ValueError(f"Invalid episode range for {task}")
        boundary = end - clean_count if order == "random_clean" else start + clean_count
        clean = range(boundary, end) if order == "random_clean" else range(start, boundary)
        random = range(start, boundary) if order == "random_clean" else range(boundary, end)
        for scene, members in (("clean", clean), ("randomized", random)):
            if scene_filter != "all" and (scene_filter == "clean") != (scene == "clean"):
                continue
            indices = list(members)
            if not indices:
                continue
            if fraction and len(indices) < 2:
                raise ValueError("A task/scene needs at least two episodes for validation")
            rng = np.random.default_rng(np.random.SeedSequence([
                int(config.get("seed", 42)), tasks.index(task), int(scene == "randomized"),
            ]))
            rng.shuffle(indices)
            count = min(len(indices) - 1, max(1, int(len(indices) * fraction))) if fraction else 0
            val.extend(indices[:count])
            train.extend(indices[count:])
    return sorted(train), sorted(val)


def decode_video(path: Path, indices: list[int], fps: float, *, depth=False) -> torch.Tensor:
    """Decode requested timestamps, preserving repeated padding and uint16 depth."""
    import av

    wanted = set(indices)
    frames = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.time_base is None:
            raise ValueError(f"Video has no time base: {path}")
        container.seek(int(min(indices) / fps / float(stream.time_base)),
                       stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError(f"Video frame has no timestamp: {path}")
            position = float(frame.pts * stream.time_base) * fps
            index = round(position)
            if abs(position - index) > 0.05:
                raise ValueError(f"Video frame is outside the episode time grid: {path}")
            if index > max(indices):
                break
            if index not in wanted:
                continue
            if depth:
                if frame.format.name not in {"gray16le", "gray16be"}:
                    raise ValueError(f"Expected native uint16 depth: {path}")
                array = frame.to_ndarray()
                if array.dtype != np.uint16 or array.ndim != 2:
                    raise ValueError(f"Expected native uint16 depth: {path}")
            else:
                array = frame.to_ndarray(format="rgb24")
            frames[index] = array
            if wanted <= frames.keys():
                break
    if wanted - frames.keys():
        raise ValueError(f"Missing video frames {sorted(wanted - frames.keys())}: {path}")
    value = torch.from_numpy(np.stack([frames[index] for index in indices]).astype(np.float32))
    if depth:
        return value / 1000.0
    return value.permute(0, 3, 1, 2).contiguous() / 255.0


def depth_vae_frame(depth_by_view: dict, far_m: float = 1.5) -> torch.Tensor:
    """Use the common codec preprocessing without changing training NaN behavior."""
    from wam.models.geometry.depth_vae import depth_vae_frame as encode_frame

    return encode_frame(depth_by_view, preprocess={"far_m": far_m}, sanitize=False)


def read_jsonl(path, key):
    records = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                records[int(record[key])] = record
    return records


@dataclass(frozen=True)
class RoboTwinMetadata:
    """Metadata shared by train/validation within one process; never mutated."""
    root: Path
    info: dict
    episodes: dict
    tasks: dict
    task_map: dict

    @classmethod
    def load(cls, root):
        root = Path(root).expanduser().resolve()
        return cls(
            root,
            json.loads((root / "meta/info.json").read_text()),
            read_jsonl(root / "meta/episodes.jsonl", "episode_index"),
            read_jsonl(root / "meta/tasks.jsonl", "task_index"),
            json.loads((root / "task_episode_map.json").read_text())["tasks"],
        )


class RoboTwinDataset(Dataset):
    """One sample per episode frame; targets are padded within that episode."""

    def __init__(self, root, config: dict, training=True, statistics=None, metadata=None):
        self.root = Path(root).expanduser()
        self.config = copy.deepcopy(dict(config))
        self.training = bool(training)
        self.num_frames = int(self.config.get("num_frames", 33))
        self.video_stride = int(self.config.get("action_video_freq_ratio", 4))
        if self.num_frames < 2 or self.video_stride < 1 or (self.num_frames - 1) % self.video_stride:
            raise ValueError("num_frames - 1 must be a positive multiple of action_video_freq_ratio")
        self.action_horizon = self.num_frames - 1
        self.image_size = tuple(self.config.get("image_size", (240, 320)))
        self.depth_far_m = float(self.config.get("depth_far_m", 1.5))
        if not np.isfinite(self.depth_far_m) or self.depth_far_m <= 0:
            raise ValueError("depth_far_m must be finite and positive")
        self.metadata = metadata if metadata is not None else RoboTwinMetadata.load(self.root)
        self.info = self.metadata.info
        self.fps = float(self.info["fps"])
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Dataset FPS must be finite and positive")
        self.episodes = self.metadata.episodes
        self.tasks = self.metadata.tasks
        mapping = self.metadata.task_map
        self.train_episodes, self.val_episodes = split_episodes(mapping, self.config)
        self.episode_indices = self.train_episodes if self.training else self.val_episodes
        if not self.episode_indices:
            raise ValueError("No episodes in the selected dataset split")
        self._ends = []
        total = 0
        for episode in self.episode_indices:
            length = int(self.episodes[episode]["length"])
            if length < 1:
                raise ValueError(f"Empty episode {episode}")
            total += length
            self._ends.append(total)
        # A small per-worker memory buffer avoids rereading parquet every frame.
        self._tables = OrderedDict()
        if statistics is None:
            if not self.training:
                raise ValueError("Pass training statistics to the validation dataset")
            statistics = fit_statistics(
                (self._read_episode(episode)[:2] for episode in self.train_episodes), self.action_horizon,
            )
        self.statistics = numerical_statistics(statistics)
        self._tables.clear()
        options = dict(self.config.get("augmentation") or {})
        enabled = options.pop("enabled", True)
        kind = options.pop("kind", "clip")
        if kind != "clip":
            raise ValueError("Only clip augmentation is supported")
        self.augmentation = ClipAugment(**options) if self.training and enabled else None

    @property
    def statistics(self):
        return self._statistics

    @statistics.setter
    def statistics(self, value):
        # Broadcast/reloaded statistics take effect on the next sample.
        self._statistics = numerical_statistics(value)

    def _path(self, template, episode, **kwargs):
        chunk = episode // int(self.info.get("chunks_size", 1000))
        return self.root / template.format(episode_chunk=chunk, episode_index=episode, **kwargs)

    def _read_episode(self, episode):
        import pyarrow.parquet as parquet

        if episode in self._tables:
            self._tables.move_to_end(episode)
            return self._tables[episode]
        template = self.info.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
        path = self._path(template, episode)
        table = parquet.read_table(path, columns=["action", "observation.state", "task_index"])
        action = torch.from_numpy(np.asarray(table["action"].to_pylist(), dtype=np.float32))
        state = torch.from_numpy(np.asarray(table["observation.state"].to_pylist(), dtype=np.float32))
        expected = (int(self.episodes[episode]["length"]), 14)
        if action.shape != expected or state.shape != expected:
            raise ValueError(f"Episode {episode} action and state must be {expected}")
        if not torch.isfinite(action).all() or not torch.isfinite(state).all():
            raise ValueError(f"Episode {episode} contains non-finite action/state")
        task_indices = np.asarray(table["task_index"].to_pylist(), dtype=np.int64)
        result = (action, state, task_indices)
        self._tables[episode] = result
        if len(self._tables) > 4:
            self._tables.popitem(last=False)
        return result

    def __len__(self):
        return self._ends[-1]

    def __getitem__(self, idx):
        idx = int(idx)
        if idx < 0:
            idx += len(self)
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        position = bisect.bisect_right(self._ends, idx)
        episode = self.episode_indices[position]
        start = idx - (self._ends[position - 1] if position else 0)
        length = int(self.episodes[episode]["length"])
        rows = start + torch.arange(self.num_frames)
        video_rows = rows[::self.video_stride]
        frames = video_rows.clamp_max(length - 1).tolist()
        action, state, tasks = self._read_episode(episode)
        action_rows = rows[:-1].clamp_max(length - 1)
        rgb, depth = {}, {}
        video_template = self.info.get(
            "video_path", "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        )
        for key, camera in CAMERAS.items():
            rgb_path = self._path(video_template, episode, video_key=f"observation.images.{camera}")
            value = decode_video(rgb_path, frames, self.fps)
            rgb[key] = vision.resize(value, list(self.image_size), antialias=True).clamp(0, 1)
            depth_path = self._path(
                "videos/chunk-{episode_chunk:03d}/observation.depth_ffv1.{camera}/episode_{episode_index:06d}.mkv",
                episode, camera=camera,
            )
            depth[key] = decode_video(depth_path, frames, self.fps, depth=True)
        rgb = torch.stack([rgb[key] for key in CAMERAS])
        if self.augmentation is not None:
            rgb, geometry = self.augmentation(rgb)
            if geometry is not None:
                depth = {key: self.augmentation.apply_depth(depth[key], geometry[index])
                         for index, key in enumerate(CAMERAS)}
        views = {key: vision.resize(rgb[index], list(VIEW_SIZES[key]), antialias=True).clamp(0, 1)
                 for index, key in enumerate(CAMERAS)}
        mosaic = torch.cat((views["high"], torch.cat((views["left"], views["right"]), dim=-1)), dim=-2)
        depth_frame = depth_vae_frame(depth, self.depth_far_m)
        task = str(self.tasks[int(tasks[start])]["task"])
        if "@" in task:
            task = task.split("@", 1)[1]
        return {
            "idx": idx,
            "video": mosaic.mul(2).sub(1).permute(1, 0, 2, 3).contiguous(),
            "views": views,
            "action": normalize(action[action_rows], self.statistics["action"]["default"]),
            "proprio": normalize(state[action_rows], self.statistics["state"]["default"]),
            "prompt": DEFAULT_PROMPT.format(task=task),
            "image_is_pad": video_rows >= length,
            "action_is_pad": rows[:-1] >= length,
            "proprio_is_pad": rows[:-1] >= length,
            "depth_vae_frame": depth_frame,
            "depth_condition_frame": depth_frame[:, :1].clone(),
        }
