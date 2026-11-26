"""Execute the first 32 actions before requesting another action chunk."""

from collections import deque

import numpy as np

from wam_client.base_policy import BasePolicy


class ActionChunkBroker(BasePolicy):
    def __init__(self, policy, replan_steps=32):
        if replan_steps < 1:
            raise ValueError("replan_steps must be positive")
        self.policy = policy
        self.replan_steps = replan_steps
        self.pending = deque()

    def needs_observation(self):
        return not self.pending

    def infer(self, obs):
        if not self.pending:
            actions = np.asarray(self.policy.infer(obs)["actions"], dtype=np.float32)
            if actions.ndim != 2 or actions.shape[0] == 0 or not np.isfinite(actions).all():
                raise ValueError("Policy must return finite actions with shape [T, D]")
            self.pending.extend(actions[:self.replan_steps])
        return {"actions": self.pending.popleft()}

    def reset(self):
        self.pending.clear()
        self.policy.reset()
