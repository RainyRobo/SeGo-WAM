"""Clip augmentation adapted from PatchWAM, with shared temporal parameters per camera.

SPDX-License-Identifier: MIT
Copyright (c) 2026 Yuyang "Alice.L"
See LICENSE-augmentation in this directory.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as functional
from torchvision.transforms import RandomResizedCrop
from torchvision.transforms import functional as vision


class _CameraClipAugment:
    """Use one probability draw per sample and shared temporal parameters per view."""

    def __init__(self, p=1.0, augment_types=("corrupt_only", "color_only", "both"),
                 color_jitter=None, gamma=None, exposure=None, gaussian_noise=None,
                 random_resized_crop=None, rotate=None):
        if not 0 <= p <= 1:
            raise ValueError("Augmentation probability must be between 0 and 1")
        self.p = p
        self.types = tuple(augment_types) or ("both",)
        if not set(self.types) <= {"corrupt_only", "color_only", "both"}:
            raise ValueError("Unknown augmentation group")
        self.color = color_jitter or {}
        self.gamma, self.exposure = gamma or {}, exposure or {}
        self.noise, self.crop, self.rotate = gaussian_noise or {}, random_resized_crop or {}, rotate or {}

    @staticmethod
    def _uniform(low, high, device):
        return float(torch.empty((), device=device).uniform_(low, high))

    def _view(self, frames):
        params = None
        if frames.ndim != 4 or not frames.is_floating_point() or frames.min() < -1e-6 or frames.max() > 1 + 1e-6:
            raise ValueError("ClipAugment expects float TCHW frames in [0, 1]")
        group = self.types[int(torch.randint(len(self.types), ()))]
        if group in {"color_only", "both"}:
            operators = []
            for key, function in (("brightness", vision.adjust_brightness), ("contrast", vision.adjust_contrast), ("saturation", vision.adjust_saturation), ("hue", vision.adjust_hue)):
                amount = float(self.color.get(key, 0))
                if amount > 0:
                    low, high = (-min(amount, 0.5), min(amount, 0.5)) if key == "hue" else (max(0, 1 - amount), 1 + amount)
                    operators.append((function, self._uniform(low, high, frames.device)))
            for index in torch.randperm(len(operators)).tolist():
                function, factor = operators[index]
                frames = function(frames, factor)
            if self.gamma:
                frames = vision.adjust_gamma(frames.clamp(0, 1), self._uniform(*self.gamma.get("range", [0.9, 1.1]), frames.device))
            if self.exposure:
                ev = self._uniform(*self.exposure.get("ev_range", self.exposure.get("range", [-0.1, 0.1])), frames.device)
                frames = frames * 2 ** ev
        if group in {"corrupt_only", "both"} and self.noise:
            noise = torch.randn((1, *frames.shape[1:]), device=frames.device, dtype=frames.dtype)
            frames = frames + noise * float(self.noise.get("std", 0.01))
        if self.crop:
            height, width = frames.shape[-2:]
            scale, ratio = self.crop.get("scale", [0.95, 1]), self.crop.get("ratio", "preserve")
            if ratio == "preserve":
                fraction = self._uniform(*scale, frames.device)
                crop_h, crop_w = max(1, min(height, round(height * fraction))), max(1, min(width, round(width * fraction)))
                top, left = int(torch.randint(height - crop_h + 1, (), device=frames.device)), int(torch.randint(width - crop_w + 1, (), device=frames.device))
            else:
                top, left, crop_h, crop_w = RandomResizedCrop.get_params(frames[0], tuple(scale), tuple(ratio))
            params = {'crop': (top / height, left / width, crop_h / height, crop_w / width), 'aspect': width / height, 'angle': 0.0}
            frames = vision.resized_crop(frames, top, left, crop_h, crop_w, [height, width], vision.InterpolationMode.BILINEAR, antialias=True)
        if self.rotate:
            degrees = self.rotate.get("degrees", 5.0)
            bounds = degrees if isinstance(degrees, (list, tuple)) else [-float(degrees), float(degrees)]
            fill = self.rotate.get("fill", "mean")
            angle = self._uniform(*bounds, frames.device)
            if params is None:
                params = {'crop': (0.0, 0.0, 1.0, 1.0), 'aspect': frames.shape[-1] / frames.shape[-2]}
            params['angle'] = angle
            frames = vision.rotate(frames, angle, vision.InterpolationMode.BILINEAR, fill=float(frames[:1].mean()) if fill == 'mean' else fill)
        return frames.clamp(0, 1), params


class ClipAugment:
    """Augment RGB clips; replay only crop and rotation on native depth."""

    def __init__(self, p=0.5, **options):
        self.p = float(p)
        if not 0 <= self.p <= 1:
            raise ValueError("Augmentation probability must be in [0, 1]")
        if (options.get("random_resized_crop") or {}).get("ratio", "preserve") != "preserve":
            raise ValueError("RGB-D augmentation requires ratio=preserve")
        self.operator = _CameraClipAugment(p=1.0, **options)

    def __call__(self, video):
        if float(torch.rand(())) >= self.p:
            return video, None
        outputs = [self.operator._view(frames) for frames in video]
        return torch.stack([frames for frames, _ in outputs]), [params for _, params in outputs]

    @staticmethod
    def apply_depth(frames, params):
        """Nearest-neighbor metric geometry; rotated-in pixels are invalid zero."""
        if params is None:
            return frames
        height, width = frames.shape[-2:]
        flat = frames.reshape(-1, 1, height, width)
        top, left, crop_h, crop_w = params["crop"]
        crop = flat.new_tensor([[crop_w, 0, 2 * left + crop_w - 1],
                               [0, crop_h, 2 * top + crop_h - 1]])
        grid = functional.affine_grid(crop[None], [1, 1, height, width], align_corners=False)
        flat = functional.grid_sample(flat, grid.expand(len(flat), -1, -1, -1),
                                      mode="nearest", align_corners=False)
        angle = math.radians(params["angle"])
        aspect = params["aspect"]
        rotation = flat.new_tensor([[math.cos(angle), -math.sin(angle) / aspect, 0],
                                   [math.sin(angle) * aspect, math.cos(angle), 0]])
        grid = functional.affine_grid(rotation[None], [1, 1, height, width], align_corners=False)
        valid = (grid.abs() <= 1).all(-1)[:, None]
        out = functional.grid_sample(flat, grid.expand(len(flat), -1, -1, -1),
                                     mode="nearest", align_corners=False)
        return (out * valid.to(out.dtype)).reshape(frames.shape)
