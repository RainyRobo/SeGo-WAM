"""Camera mosaics used by SeGo-WAM: RoboTwin T and LIBERO horizontal."""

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

LIBERO_HORIZONTAL = ViewLayout(
    "libero_horizontal",
    ("image", "wrist_image"),
    {"image": (224, 224), "wrist_image": (224, 224)},
    (224, 448),
    (14, 28),
)


def get_view_layout(name=None):
    if name == "libero_horizontal":
        return LIBERO_HORIZONTAL
    if name not in (None, "", "robotwin_t"):
        raise ValueError("SeGo-WAM uses robotwin_t or libero_horizontal")
    return ROBOTWIN_T


def resolve_view_layout(name=None, concat_multi_camera=None):
    return get_view_layout(name)


def assemble_tiled_frame(channels, view_layout=None, expected_hw=None):
    layout = get_view_layout(getattr(view_layout, "name", view_layout))
    if layout.name == "libero_horizontal":
        tiled = torch.cat([channels[key] for key in layout.view_keys], dim=-1)
    else:
        bottom = torch.cat((channels["left"], channels["right"]), dim=-1)
        tiled = torch.cat((channels["high"], bottom), dim=-2)
    if expected_hw is not None and tuple(tiled.shape[-2:]) != tuple(expected_hw):
        raise ValueError("Tiled frame has an incorrect spatial grid")
    return tiled.permute(0, 2, 1, 3, 4).contiguous()
