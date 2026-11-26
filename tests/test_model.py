"""CPU checks of the fixed model's attention, loss and gradient paths."""

import torch
from torch import nn
from wam.models.wan22.wam import WAM
from wam.models.wan22.wan_video_dit import WanVideoDiT
from wam.models.wan22.action_dit import ActionDiT
from wam.models.wan22.mot import MoT
from wam.models.wan22.video_moe import convert_video_dit_to_moe
from wam.models.semantic.svae.model import SVAE
from wam.models.world_model.attention import (
    BlockSpec,
    build_joint_attention_masks,
)


class TinyCodec(nn.Module):
    temporal_downsample_factor = 4
    upsampling_factor = 16
    z_dim = 48

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(48))
        self.register_buffer("std", torch.ones(48))

    @property
    def model(self):
        return self

    @property
    def scale(self):
        return [self.mean, self.std.reciprocal()]

    def encode(self, x, scale=None, **kwargs):
        if isinstance(x, list):
            x = torch.stack(x)
        mean = x.float().mean(dim=(1, 3, 4), keepdim=True)[:, :, ::4]
        return mean.expand(-1, 48, -1, 3, 2).contiguous()


def tiny_model(checkpoint=False):
    video = WanVideoDiT(
        hidden_dim=24,
        in_dim=48,
        out_dim=48,
        ffn_dim=32,
        text_dim=8,
        freq_dim=8,
        eps=1e-6,
        patch_size=(1, 1, 1),
        num_heads=2,
        attn_head_dim=12,
        num_layers=2,
        has_image_input=False,
        seperated_timestep=True,
        video_attention_mask_mode="first_frame_causal",
        use_gradient_checkpointing=checkpoint,
        moe={
            "enabled": True,
            "moe_layers": [1],
            "init_noise_std": 0.0,
            "aux_warmup_unit": "optimizer_step",
            "aux_warmup_ratio": 0.05,
        },
    )
    convert_video_dit_to_moe(video, video.moe_cfg, ("video", "depth", "semantic"))
    action = ActionDiT(
        hidden_dim=16,
        action_dim=4,
        ffn_dim=24,
        text_dim=8,
        freq_dim=8,
        eps=1e-6,
        num_heads=2,
        attn_head_dim=12,
        num_layers=2,
        use_gradient_checkpointing=checkpoint,
    )
    model = WAM(
        video,
        action,
        MoT({"video": video, "action": action}, checkpoint),
        TinyCodec(),
        semantic_compressor=SVAE(
            input_dim=8, latent_dim=48, num_heads=2, num_layers=1, intermediate_size=16
        ),
        depth_vae=TinyCodec(),
        proprio_dim=4,
        semantic_cfg={"feat_dim": 8, "parametrization": "v_pred"},
        depth_cfg={"repr": "dvae"},
    )
    model.configure_video_moe_warmup(100)
    model.set_video_moe_optimizer_step(5)
    return model


def sample():
    return {
        "video": torch.randn(2, 3, 5, 32, 32),
        "action": torch.randn(2, 4, 4),
        "context": torch.randn(2, 3, 8),
        "context_mask": torch.ones(2, 3, dtype=torch.bool),
        "proprio": torch.randn(2, 1, 4),
        "semantic": torch.randn(2, 8, 5, 3, 2),
        "depth_vae_frame": torch.randn(2, 1, 5, 32, 32),
        "depth_condition_frame": torch.randn(2, 1, 1, 32, 32),
        "image_is_pad": torch.tensor([[False] * 5, [False, False, True, True, True]]),
        "action_is_pad": torch.tensor([[False] * 4, [False, True, True, True]]),
    }


def test_protected_conditions_and_spatial_action_readout():
    model = tiny_model()
    blocks = [BlockSpec(name, 12, 6) for name in ("rgb", "depth", "semantic")]
    mask = build_joint_attention_masks(
        world_blocks=blocks,
        action_seq_len=4,
        device=torch.device("cpu"),
        semantic_grid=(2, 3, 2),
        video_to_video_mask=model.video_expert.build_video_to_video_mask,
    )
    assert not mask[12:36, :12].any() and not mask[:12, 12:36].any()
    assert mask[36:, 12:24].all() and not mask[36:, :12].any()
    readable = torch.tensor([True] * 4 + [False] * 2).repeat(2)
    assert torch.equal(mask[36, 24:36], readable)
    for start in (0, 12, 24):
        for other in (0, 12, 24):
            assert not mask[start : start + 6, other + 6 : other + 12].any()
        assert not mask[start : start + 6, 36:].any()
    assert mask[18:24, 24:36].all() and mask[30:36, 12:24].all()


def test_training_loss_gradients_and_checkpoint_recomputation():
    torch.manual_seed(5)
    eager = tiny_model()
    checkpointed = tiny_model(True)
    checkpointed.load_state_dict(eager.state_dict(), strict=True)
    inputs = sample()
    results = []
    for model in (eager, checkpointed):
        model.train()
        torch.manual_seed(19)
        loss, metrics = model(inputs)
        assert torch.isfinite(loss)
        assert {"loss_action", "loss_video", "loss_depth", "loss_semantic"} <= set(
            metrics
        )
        loss.backward()
        for projection in (
            model.depth_stream_projection,
            model.semantic_stream_projection,
        ):
            assert projection.patch_embedding.weight.grad is not None
            assert torch.isfinite(projection.patch_embedding.weight.grad).all()
        assert model.action_expert.head.weight.grad.abs().sum() > 0
        assert all(p.grad is None for p in model.semantic_compressor.parameters())
        results.append(loss.detach())
    torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
    for (_, a), (_, b) in zip(
        eager.named_parameters(), checkpointed.named_parameters()
    ):
        if a.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-6)


def test_current_depth_encoded_independently_and_joint_inference():
    model = tiny_model().eval()
    inputs = sample()
    prepared = model.build_inputs(inputs)
    independent = model.encode_depth_condition(inputs)
    torch.testing.assert_close(prepared["depth_first_frame"], independent)
    assert not torch.equal(prepared["depth_x0"][:, :, :1], independent)
    depth = prepared["depth_x0"][:1]
    semantic = prepared["semantic_x0"][:1]
    kwargs = dict(
        num_video_frames=5,
        action_horizon=4,
        depth_obs=depth,
        semantic_obs=semantic,
        context=inputs["context"][:1],
        context_mask=inputs["context_mask"][:1],
        proprio=inputs["proprio"][0, 0],
        skip_rgb_stream=True,
        return_world=False,
        seed=42,
        num_inference_steps=2,
    )
    with torch.no_grad():
        eager = model.infer_joint_multimodal(**kwargs)
        cached = model.infer_joint_multimodal(**kwargs, cache_context=True)
    with torch.inference_mode():
        inference = model.infer_joint_multimodal(**kwargs, cache_context=True)
    assert eager["action"].shape == (4, 4)
    assert torch.isfinite(eager["action"]).all()
    torch.testing.assert_close(eager["action"], cached["action"], rtol=0, atol=0)
    torch.testing.assert_close(eager["action"], inference["action"], rtol=1e-5, atol=1e-6)
