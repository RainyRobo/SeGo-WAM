"""The three-camera RoboTwin layout used by SeGo-WAM."""

from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class ViewLayout:
    name: str
    view_keys: tuple
    view_sizes: dict
    output_size: tuple
    vae_grid: tuple


ROBOTWIN_T = ViewLayout(
    "robotwin_t",
    ("high", "left", "right"),
    {"high": (256, 320), "left": (128, 160), "right": (128, 160)},
    (384, 320),
    (24, 20),
)


def get_view_layout(name=None):
    if name not in (None, "", "robotwin_t"):
        raise ValueError("SeGo-WAM uses robotwin_t")
    return ROBOTWIN_T


def resolve_view_layout(name=None, concat_multi_camera=None):
    return get_view_layout(name)


def assemble_tiled_frame(channels, view_layout=None, expected_hw=None):
    bottom = torch.cat((channels["left"], channels["right"]), dim=-1)
    tiled = torch.cat((channels["high"], bottom), dim=-2)
    return tiled.permute(0, 2, 1, 3, 4).contiguous()
