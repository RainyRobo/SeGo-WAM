"""RoboTwin current RGB-D observation to a 32-step joint action chunk."""
from pathlib import Path
import numpy as np
import torch
from torchvision.transforms import functional as TF
from wam.config import load_config, as_dict

CAMERAS = {"high": "head_camera", "left": "left_camera", "right": "right_camera"}
SIZES = {"high": (256, 320), "left": (128, 160), "right": (128, 160)}

def validate_inference_settings(settings):
    """The released RoboTwin bundle has a fixed temporal and action contract."""
    for name, expected in (("action_horizon", 32), ("num_video_frames", 9)):
        if settings[name] != expected:
            raise ValueError(f"Released RoboTwin policies require {name}={expected}, got {settings[name]}")


def resize_rgb(images):
    views = {}
    for key, camera in CAMERAS.items():
        rgb = np.asarray(images[camera])
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError(f"{camera} must contain uint8 RGB [H,W,3]")
        # Copy: WebSocket-decoded arrays may be read-only.
        frame = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float() / 255
        frame = TF.resize(frame, [240, 320], antialias=True)
        views[key] = TF.resize(frame, SIZES[key], antialias=True)
    return views

def normalize_vector(value, statistics, group, *, inverse=False):
    from wam.datasets.statistics import normalize, denormalize
    entry = statistics[group]
    if "default" in entry:
        entry = entry["default"]
    moments = {
        "global_mean": entry.get("global_mean", entry.get("mean")),
        "global_std": entry.get("global_std", entry.get("std")),
    }
    value = torch.as_tensor(value, dtype=torch.float32)
    if value.shape[-1] != 14 or not torch.isfinite(value).all():
        raise ValueError("RoboTwin state/actions must have 14 finite components")
    return denormalize(value, moments) if inverse else normalize(value, moments)

class RobotwinPolicy:
    def __init__(self, bundle, *, device="cuda", config=None,
                 num_inference_steps=None, seed=None, step_cache=None):
        import json
        from wam.runtime import create_model
        from wam.models.wan22.denoise_step_cache import DenoiseStepCache
        self.cfg = load_config(config)
        self.settings = as_dict(self.cfg.inference)
        if num_inference_steps is not None:
            self.settings["num_inference_steps"] = int(num_inference_steps)
        if seed is not None:
            self.settings["seed"] = int(seed)
        validate_inference_settings(self.settings)
        bundle = Path(bundle)
        self.statistics = json.loads((bundle / "statistics.json").read_text())
        self.model = create_model(self.cfg, device=device, bundle=bundle).eval()
        cache_cfg = self.settings["step_cache"] if step_cache is None else step_cache
        self.step_cache = DenoiseStepCache(**cache_cfg) if cache_cfg else None
        self._prompt_cache = None

    @property
    def metadata(self):
        return {"env": "robotwin", "cameras": list(CAMERAS.values()),
                "action_dim": 14, "state_dim": 14, "action_horizon": 32,
                "depth_wire_unit": "millimetres", "num_inference_steps": self.settings["num_inference_steps"]}

    def reset(self):
        self._prompt_cache = None

    @torch.inference_mode()
    def infer(self, observation):
        from wam.models.geometry.depth_vae import depth_vae_frame
        from wam.datasets import DEFAULT_PROMPT
        views = resize_rgb(observation["images"])
        depths = {}
        for key, camera in CAMERAS.items():
            depth = np.asarray(observation["depths_mm"][camera])
            if depth.ndim != 2 or depth.shape != np.asarray(observation["images"][camera]).shape[:2]:
                raise ValueError(f"{camera} depth must share the RGB pixel grid")
            depths[key] = torch.from_numpy(np.ascontiguousarray(depth, dtype=np.float32))[None] / 1000
        depth_frame = depth_vae_frame(depths)[None].to(self.model.device, self.model.torch_dtype)
        sample = {"views": {k: v[None, None].to(self.model.device) for k, v in views.items()},
                  "depth_condition_frame": depth_frame}
        semantic = self.model.encode_semantic_condition(sample)
        depth = self.model.encode_depth_condition(sample)
        # Current conditions are independently encoded; future slots hold no observations.
        def expand(first):
            future = first.new_zeros(first.shape[0], first.shape[1], 2, *first.shape[-2:])
            return torch.cat((first[:, :, :1], future), dim=2)
        prompt = DEFAULT_PROMPT.format(task=str(observation["prompt"]))
        if self._prompt_cache is None or self._prompt_cache[0] != prompt:
            context, mask = self.model.encode_prompt(prompt)
            self._prompt_cache = (prompt, context, mask)
        state = np.array(observation["state"], dtype=np.float32)  # copy: may be read-only
        proprio = normalize_vector(state, self.statistics, "state").to(self.model.device)
        prediction = self.model.infer_joint_multimodal(
            depth_obs=expand(depth), semantic_obs=expand(semantic),
            context=self._prompt_cache[1], context_mask=self._prompt_cache[2],
            proprio=proprio, action_horizon=32, num_video_frames=9,
            num_inference_steps=self.settings["num_inference_steps"],
            sigma_shift=self.settings["sigma_shift"], seed=self.settings["seed"],
            rand_device="cpu", return_world=False, skip_rgb_stream=True,
            cache_context=True, step_cache=self.step_cache,
        )
        actions = normalize_vector(prediction["action"].cpu().float(), self.statistics, "action", inverse=True)
        if actions.ndim == 3:
            actions = actions[0]
        return {"actions": actions.numpy()}
