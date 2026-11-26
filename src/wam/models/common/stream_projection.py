"""Modality-specific interfaces around the shared visual transformer blocks."""

import copy
from torch import nn


class StreamProjection(nn.Module):
    def __init__(self, video_expert):
        super().__init__()
        for name in (
            "patch_embedding",
            "text_embedding",
            "time_embedding",
            "time_projection",
            "head",
        ):
            setattr(self, name, copy.deepcopy(getattr(video_expert, name)))
