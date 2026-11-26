"""RoboTwin observations and receding-horizon qpos actions."""

import numpy as np

from wam_client import ActionChunkBroker
from .protocol import CAMERAS


class SimulatorError(RuntimeError):
    """The simulator failed while executing an episode (e.g. diverged physics)."""


def policy_observation(observation, instruction):
    cameras = observation["observation"]
    result = {"images": {name: np.asarray(cameras[name]["rgb"]) for name in CAMERAS},
              "depths_mm": {name: np.asarray(cameras[name]["depth"]) for name in CAMERAS},
              "camera_intrinsics": {name: np.asarray(cameras[name]["intrinsic_cv"]) for name in CAMERAS},
              "state": np.asarray(observation["joint_action"]["vector"], dtype=np.float32),
              "prompt": instruction}
    if result["state"].shape != (14,):
        raise ValueError("RoboTwin state must contain 14 joint/gripper values")
    return result


class RobotwinAgent:
    def __init__(self, policy):
        self.broker = ActionChunkBroker(policy, replan_steps=32)

    def reset(self):
        self.broker.reset()

    def step(self, env, domain):
        observation = None
        if self.broker.needs_observation() or getattr(env, "crazy_random_light", False):
            with domain.activate():
                native = simulator_call(env.get_obs)
            if self.broker.needs_observation():
                observation = policy_observation(native, env.get_instruction())
        action = self.broker.infer(observation)["actions"]
        if action.shape != (14,):
            raise ValueError("Policy actions must contain 14 joint/gripper values")
        with domain.activate():
            simulator_call(env.take_action, action, action_type="qpos")


def simulator_call(function, *args, **kwargs):
    # Policy/transport errors stay outside: only simulator steps become episode outcomes.
    try:
        return function(*args, **kwargs)
    except Exception as exc:
        raise SimulatorError(f"{type(exc).__name__}: {exc}") from exc
