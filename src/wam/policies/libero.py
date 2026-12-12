"""LIBERO's two current RGB-D cameras and eight-component state to actions."""
from pathlib import Path
import json

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from wam.config import as_dict, config_path, load_config
from wam.datasets.statistics import minmax_parameters
from wam.models.wan22.denoise_step_cache import DenoiseStepCache

CAMERAS = ("image", "wrist_image")
PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def resize_rgb(image):
    array = np.asarray(image)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError("LIBERO RGB must be uint8 [H,W,3]")
    height, width = array.shape[:2]
    scale = max(224 / width, 224 / height)
    resized = Image.fromarray(array).resize(
        (round(width * scale), round(height * scale)), resample=Image.Resampling.BILINEAR
    )
    left, top = (resized.width - 224) // 2, (resized.height - 224) // 2
    frame = np.asarray(resized.crop((left, top, left + 224, top + 224))).copy()
    return torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0


class LiberoPolicy:
    def __init__(self, bundle, *, device="cuda", config=None,
                 num_inference_steps=None, seed=None, step_cache=None):
        from wam.runtime import create_model
        self.cfg = load_config(config or config_path("libero.yaml"))
        if self.cfg.model.view_layout != "libero_horizontal":
            raise ValueError("LIBERO policy requires libero_horizontal")
        self.settings = as_dict(self.cfg.inference)
        if step_cache is not None:
            self.settings["step_cache"] = step_cache
        if num_inference_steps is not None:
            self.settings["num_inference_steps"] = int(num_inference_steps)
        if seed is not None:
            self.settings["seed"] = int(seed)
        statistics = json.loads((Path(bundle) / "statistics.json").read_text())
        self.state_scale, self.state_offset = minmax_parameters(statistics, "state", 8)
        self.action_scale, self.action_offset = minmax_parameters(statistics, "action", 7)
        self.model = create_model(self.cfg, device=device, bundle=bundle).eval()
        self._prompt_cache = {}

    @property
    def metadata(self):
        return {"env": "libero", "cameras": list(CAMERAS), "state_dim": 8, "action_dim": 7,
                "action_horizon": 32, "depth_condition_source": "dataset",
                "depth_unit": "metres", "prompt_template": PROMPT,
                "step_cache": self.settings["step_cache"]}

    def reset(self):
        """No episode-dependent state or RNG; only immutable text embeddings are cached."""

    @torch.no_grad()
    def infer_batch(self, observations):
        from wam.models.geometry.depth_vae import depth_vae_frame
        if not observations:
            raise ValueError("Empty observation batch")
        depths, semantics, contexts, masks, proprios = [], [], [], [], []
        model = self.model
        frames = int(self.settings["num_video_frames"])
        horizon = int(self.settings["action_horizon"])

        def expand(first):
            if first.shape[2] != 1:
                raise ValueError("Current observation must encode to one latent frame")
            count = (frames - 1) // model.vae.temporal_downsample_factor
            future = first.new_zeros(first.shape[0], first.shape[1], count, *first.shape[-2:])
            return torch.cat((first, future), dim=2)

        for obs in observations:
            state = np.asarray(obs.get("state"), dtype=np.float32)
            if state.shape != (8,) or not np.isfinite(state).all() or "prompt" not in obs:
                raise ValueError("LIBERO requires finite state[8] and a prompt")
            images, metric = obs.get("images"), obs.get("depth")
            if not isinstance(images, dict) or not isinstance(metric, dict) or set(metric) != set(CAMERAS):
                raise ValueError("LIBERO requires both current RGB and metric depth cameras")
            views, depth_views = {}, {}
            for key in CAMERAS:
                views[key] = resize_rgb(images[key])[None, None].to(model.device)
                value = np.asarray(metric[key])
                if value.ndim != 2 or not np.isfinite(value).all() or (value < 0).any():
                    raise ValueError("LIBERO depth must be finite nonnegative metres [H,W]")
                if value.shape != np.asarray(images[key]).shape[:2]:
                    raise ValueError("Depth and RGB must share their native pixel grid")
                depth_views[key] = torch.as_tensor(value.copy(), dtype=torch.float32)[None]
            sample = {"views": views, "depth_condition_frame": depth_vae_frame(
                depth_views, view_layout="libero_horizontal"
            )[None].to(model.device, model.torch_dtype)}
            semantics.append(expand(model.encode_semantic_condition(sample)))
            depths.append(expand(model.encode_depth_condition(sample)))
            proprios.append(torch.from_numpy(state.copy()) * self.state_scale + self.state_offset)
            prompt = PROMPT.format(task=str(obs["prompt"]))
            if prompt not in self._prompt_cache:
                if len(self._prompt_cache) >= 32:
                    self._prompt_cache.pop(next(iter(self._prompt_cache)))
                self._prompt_cache[prompt] = model.encode_prompt(prompt)
            context, mask = self._prompt_cache[prompt]
            contexts.append(context)
            masks.append(mask)
        length = max(x.shape[1] for x in contexts)
        context = torch.cat([F.pad(x, (0, 0, 0, length - x.shape[1])) for x in contexts])
        mask = torch.cat([F.pad(x, (0, length - x.shape[1]), value=False) for x in masks])
        seed = self.settings["seed"]
        cache_config = self.settings["step_cache"]
        prediction = model.infer_joint_multimodal(
            depth_obs=torch.cat(depths), semantic_obs=torch.cat(semantics),
            context=context, context_mask=mask, proprio=torch.stack(proprios).to(model.device),
            num_video_frames=frames, action_horizon=horizon,
            num_inference_steps=self.settings["num_inference_steps"],
            sigma_shift=self.settings["sigma_shift"], seed=seed,
            batch_seeds=[seed] * len(observations), rand_device="cpu",
            step_cache=DenoiseStepCache(**cache_config) if cache_config else None,
            skip_rgb_stream=True, return_world=False,
        )
        actions = prediction["action"].cpu().float()
        if actions.ndim == 2:
            actions = actions[None]
        actions = (actions - self.action_offset) / self.action_scale
        actions[..., -1] = torch.sign(-(actions[..., -1] * 2.0 - 1.0))
        return [{"actions": row.numpy()} for row in actions]

    def infer(self, observation):
        return self.infer_batch([observation])[0]
