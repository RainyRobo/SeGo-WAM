"""Fixed benchmark inputs and simulator-only random state."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import json
import random
import sys

import numpy as np

BUNDLE = Path(__file__).resolve().parents[1] / "assets/seed42"
PHASES = {"clean": "demo_clean", "random": "demo_randomized"}
CAMERAS = ("head_camera", "left_camera", "right_camera")
PROTOCOL = {"scene_seed": 42, "policy_seed": 42, "instruction_type": "unseen",
            "num_inference_steps": 10, "replan_steps": 32, "text_cfg_scale": 1.0,
            "step_cache": {"cosine_threshold": 0.99, "max_skips": 3},
            "compile": False, "observe_replan_only_when_deterministic": True}


def task_names(bundle=BUNDLE):
    return sorted(path.name for path in bundle.iterdir()
                  if path.is_dir() and (path / "demo_clean_seed42_n100.json").is_file())


def read_episodes(task, phase, bundle=BUNDLE):
    value = json.loads((bundle / task / f"{PHASES[phase]}_seed42_n100.json").read_text())
    if value["task"] != task or value["phase"] != phase or len(value["episodes"]) != 100:
        raise ValueError(f"Invalid fixed seed bundle for {task}/{phase}")
    return value["episodes"]


class RngDomain:
    """Isolate Python/NumPy and the simulator's already-loaded torch state.

    Network clients do not import torch. RoboTwin itself loads torch; its state
    must then be isolated alongside scene randomness.
    """
    def __init__(self, seed):
        self.torch = sys.modules.get("torch")
        outside = self.capture()
        try:
            random.seed(seed)
            np.random.seed(seed % 2**32)
            if self.torch is not None:
                self.torch.manual_seed(seed)
                if self.torch.cuda.is_available():
                    self.torch.cuda.manual_seed_all(seed)
            self.state = self.capture()
        finally:
            self.restore(outside)

    def capture(self):
        state = {"python": random.getstate(), "numpy": np.random.get_state()}
        if self.torch is not None:
            state["cpu"] = self.torch.get_rng_state()
            if self.torch.cuda.is_available():
                state["cuda"] = self.torch.cuda.get_rng_state_all()
        return state

    def restore(self, state):
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        if self.torch is not None:
            self.torch.set_rng_state(state["cpu"])
            if "cuda" in state:
                self.torch.cuda.set_rng_state_all(state["cuda"])

    @contextmanager
    def activate(self):
        outside = self.capture()
        self.restore(self.state)
        try:
            yield
        finally:
            self.state = self.capture()
            self.restore(outside)


def choose_instruction(generator, task, seed, info):
    """Use the canonical 100-description generation and unseen selection."""
    outside = random.getstate(), np.random.get_state()
    try:
        random.seed(seed)
        np.random.seed(seed % 2**32)
        descriptions = generator(task, [info], 100)
        options = descriptions[0]["unseen"]
        if not options:
            raise ValueError(f"Missing unseen instructions for {task}, seed={seed}")
        return str(np.random.choice(options))
    finally:
        random.setstate(outside[0])
        np.random.set_state(outside[1])


def pin_clutter_bounds(task, phase, episode):
    """Preserve the sequential upstream clutter drift at the original index."""
    if task not in ("put_bottles_dustbin", "dump_bin_bigbin") or phase != "random":
        return
    from envs._base_task import Base_Task

    defaults = Base_Task.get_cluttered_table.__defaults__
    if defaults is None or len(defaults) != 4:
        raise RuntimeError("Unsupported RoboTwin get_cluttered_table signature")
    shift = episode * 0.3
    defaults[1][:] = [-0.59 + shift, 0.59 + shift]
    defaults[2][:] = [-0.34, 0.34]


def initialize_task_state(task, env):
    """Initialize fields normally assigned by the expert before check_success."""
    if task not in ("open_laptop", "place_object_scale", "put_object_cabinet"):
        return
    module = sys.modules[type(env).__module__]
    if task == "open_laptop":
        face = module.get_face_prod(env.laptop.get_pose().q, [1, 0, 0], [1, 0, 0])
        env.arm_tag = module.ArmTag("left" if face > 0 else "right")
    else:
        position = env.object.get_pose().p
        env.arm_tag = module.ArmTag("right" if position[0] > 0 else "left")
        if task == "put_object_cabinet":
            env.origin_z = float(position[2])
