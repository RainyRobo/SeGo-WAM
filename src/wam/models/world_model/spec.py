"""Fixed architecture facade; configuration lives outside the checkpoint."""

from dataclasses import dataclass
from .streams import WorldStreams


@dataclass(frozen=True)
class WorldModelSpec:
    streams: WorldStreams = WorldStreams()
    arch: str = "rgb_dep_sem"
    depth_projection: str = "independent"
    semantic_projection: str = "independent"
    input_paradigm: str = "t_concat"
    view_layout: str = "robotwin_t"
