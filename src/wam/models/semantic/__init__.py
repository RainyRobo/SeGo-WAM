from .dino_encoder import DinoEncoder, DINO_VIEW_LAYOUT


def build_semantic_encoder(config, *, device="cpu", dtype=None, pretrained=True):
    import torch

    return DinoEncoder(
        config.get("weights_path"),
        device=device,
        dtype=dtype or torch.float32,
        pretrained=pretrained,
    )
