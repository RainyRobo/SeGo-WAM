import abc
from typing import Dict


class BasePolicy(abc.ABC):
    @abc.abstractmethod
    def infer(self, obs: Dict) -> Dict:
        """Return ``{"actions": float32[T, D], ...}`` for one observation."""

    def reset(self) -> None:
        """Reset per-episode state."""
