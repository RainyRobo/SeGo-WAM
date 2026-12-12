"""Standalone Flex-π LIBERO parquet/RGB-D reader.

Four LeRobot v2 suites (spatial, object, goal, libero_10) supply two RGB-D
cameras, a 7-D delta-EE action and an 8-D end-effector state. Video frames are
tiled horizontally into the 224x448 LIBERO layout.
"""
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
from .robotwin import DEFAULT_PROMPT, decode_video, read_jsonl
from .statistics import (
    fit_minmax_statistics, minmax_parameters, normalize_minmax, numerical_statistics,
)

CAMERAS = {"image": "cam_high", "wrist_image": "cam_left_wrist"}
VIEW_SIZE = (224, 224)
STATE_DIM = 8
ACTION_DIM = 7


def libero_depth_frame(depth_by_view, far_m):
    """Use the common codec preprocessing with the horizontal camera layout."""
    from wam.models.geometry.depth_vae import depth_vae_frame

    return depth_vae_frame(
        depth_by_view, view_layout="libero_horizontal",
        preprocess={"far_m": far_m}, sanitize=False,
    )


@dataclass(frozen=True)
class SuiteMetadata:
    root: Path
    info: dict
    episodes: dict
    tasks: dict

    @classmethod
    def load(cls, root):
        root = Path(root).expanduser().resolve()
        return cls(
            root,
            json.loads((root / "meta/info.json").read_text()),
            read_jsonl(root / "meta/episodes.jsonl", "episode_index"),
            read_jsonl(root / "meta/tasks.jsonl", "task_index"),
        )


def suite_roots(root, config):
    """Accept either one merged LeRobot dataset or the four released suites."""
    root = Path(root).expanduser()
    if (root / "meta/info.json").is_file():
        return [root]
    selected = config.get("selected_suites") or config.get("suites")
    if not selected:
        raise ValueError("LIBERO data needs either a merged LeRobot root or a suite list")
    roots = [root / name for name in selected]
    missing = [str(path) for path in roots if not (path / "meta/info.json").is_file()]
    if missing:
        raise ValueError(f"LIBERO suites are missing meta/info.json: {missing}")
    return roots


class LiberoDataset(Dataset):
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
        self.image_size = tuple(self.config.get("image_size", VIEW_SIZE))
        self.depth_far_m = float(self.config.get("depth_far_m", 1.5))
        if not np.isfinite(self.depth_far_m) or self.depth_far_m <= 0:
            raise ValueError("depth_far_m must be finite and positive")
        self.metadata = metadata if metadata is not None else [
            SuiteMetadata.load(path) for path in suite_roots(self.root, self.config)
        ]
        for suite in self.metadata:
            fps = float(suite.info["fps"])
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError("Dataset FPS must be finite and positive")
        fraction = float(self.config.get("val_fraction", 0.02))
        if not 0 <= fraction < 1:
            raise ValueError("val_fraction must be in [0, 1)")
        seed = int(self.config.get("seed", 42))
        train_keys, val_keys = [], []
        for index, suite in enumerate(self.metadata):
            indices = sorted(suite.episodes)
            if not indices:
                raise ValueError(f"Empty LIBERO suite: {suite.root.name}")
            if fraction and len(indices) < 2:
                raise ValueError("A LIBERO suite needs at least two episodes for validation")
            rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
            rng.shuffle(indices)
            count = min(len(indices) - 1, max(1, int(len(indices) * fraction))) if fraction else 0
            val_keys.extend((index, episode) for episode in indices[:count])
            train_keys.extend((index, episode) for episode in indices[count:])
        self.episode_indices = train_keys if self.training else val_keys
        if not self.episode_indices:
            raise ValueError("No episodes in the selected LIBERO split")
        self._ends = []
        total = 0
        for key in self.episode_indices:
            length = int(self.metadata[key[0]].episodes[key[1]]["length"])
            if length < 1:
                raise ValueError(f"Empty episode {key}")
            total += length
            self._ends.append(total)
        self._tables = OrderedDict()
        if statistics is None:
            if not self.training:
                raise ValueError("Pass training statistics to the validation dataset")
            statistics = fit_minmax_statistics(
                (self._read_episode(key)[:2] for key in train_keys), self.action_horizon,
            )
        self.statistics = statistics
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
        self.state_scale, self.state_offset = minmax_parameters(self._statistics, "state", STATE_DIM)
        self.action_scale, self.action_offset = minmax_parameters(self._statistics, "action", ACTION_DIM)

    def _path(self, suite, template, episode, **kwargs):
        chunk = episode // int(suite.info.get("chunks_size", 1000))
        return suite.root / template.format(
            episode_chunk=chunk, episode_index=episode, **kwargs
        )

    def _read_episode(self, key):
        import pyarrow.parquet as parquet

        if key in self._tables:
            self._tables.move_to_end(key)
            return self._tables[key]
        suite_index, episode = key
        suite = self.metadata[suite_index]
        template = suite.info.get(
            "data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        )
        table = parquet.read_table(
            self._path(suite, template, episode),
            columns=["action", "observation.state", "task_index"],
        )
        action = torch.from_numpy(np.asarray(table["action"].to_pylist(), dtype=np.float32))
        state = torch.from_numpy(np.asarray(table["observation.state"].to_pylist(), dtype=np.float32))
        length = int(suite.episodes[episode]["length"])
        if action.shape != (length, ACTION_DIM) or state.shape != (length, STATE_DIM):
            raise ValueError(
                f"LIBERO episode {key} needs action[{length},{ACTION_DIM}] "
                f"and state[{length},{STATE_DIM}]"
            )
        if not torch.isfinite(action).all() or not torch.isfinite(state).all():
            raise ValueError(f"LIBERO episode {key} contains non-finite action/state")
        task_indices = np.asarray(table["task_index"].to_pylist(), dtype=np.int64)
        result = (action, state, task_indices)
        self._tables[key] = result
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
        key = self.episode_indices[position]
        suite = self.metadata[key[0]]
        start = idx - (self._ends[position - 1] if position else 0)
        length = int(suite.episodes[key[1]]["length"])
        fps = float(suite.info["fps"])
        rows = start + torch.arange(self.num_frames)
        video_rows = rows[::self.video_stride]
        frames = video_rows.clamp_max(length - 1).tolist()
        action, state, tasks = self._read_episode(key)
        action_rows = rows[:-1].clamp_max(length - 1)
        rgb, depth = {}, {}
        video_template = suite.info.get(
            "video_path",
            "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        )
        for view, camera in CAMERAS.items():
            value = decode_video(
                self._path(suite, video_template, key[1], video_key=f"observation.images.{camera}"),
                frames, fps,
            )
            rgb[view] = vision.resize(value, list(self.image_size), antialias=True).clamp(0, 1)
            depth[view] = decode_video(
                self._path(
                    suite,
                    "videos/chunk-{episode_chunk:03d}/observation.depth_ffv1.{camera}/episode_{episode_index:06d}.mkv",
                    key[1], camera=camera,
                ),
                frames, fps, depth=True,
            )
        stacked = torch.stack([rgb[view] for view in CAMERAS])
        if self.augmentation is not None:
            stacked, geometry = self.augmentation(stacked)
            if geometry is not None:
                depth = {view: self.augmentation.apply_depth(depth[view], geometry[index])
                         for index, view in enumerate(CAMERAS)}
        views = {view: stacked[index].clamp(0, 1) for index, view in enumerate(CAMERAS)}
        mosaic = torch.cat([views[view] for view in CAMERAS], dim=-1)
        depth_frame = libero_depth_frame(depth, self.depth_far_m)
        task = str(suite.tasks[int(tasks[start])]["task"])
        return {
            "idx": idx,
            "video": mosaic.mul(2).sub(1).permute(1, 0, 2, 3).contiguous(),
            "views": views,
            "action": normalize_minmax(action[action_rows], self.action_scale, self.action_offset),
            "proprio": normalize_minmax(state[action_rows], self.state_scale, self.state_offset),
            "prompt": DEFAULT_PROMPT.format(task=task),
            "image_is_pad": video_rows >= length,
            "action_is_pad": rows[:-1] >= length,
            "proprio_is_pad": rows[:-1] >= length,
            "depth_vae_frame": depth_frame,
            "depth_condition_frame": depth_frame[:, :1].clone(),
        }
