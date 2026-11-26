from dataclasses import dataclass


@dataclass(frozen=True)
class WorldStreams:
    arch: str = "rgb_dep_sem"
    modalities: tuple = ("rgb", "depth", "semantic")
    stream_keys: tuple = ("video", "depth", "semantic")
    use_rgb: bool = True
    depth_enabled: bool = True
    semantic_enabled: bool = True

    def modality_of_stream(self, stream):
        return "rgb" if stream == "video" else stream
