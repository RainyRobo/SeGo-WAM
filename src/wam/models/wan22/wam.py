"""SeGo-WAM's fixed RoboTwin world/action model."""

from pathlib import Path
from typing import Any, Optional, Sequence, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from wam.utils.logging_config import get_logger
from wam.models.world_model import WorldModelSpec
from wam.models.world_model.attention import (
    BlockSpec,
    build_joint_attention_masks,
)
from wam.models.common import temporal_pool_to_latent, StreamProjection
from wam.view_layout import get_view_layout
from wam.models.geometry.depth_stream_projection import DepthStreamProjection
from wam.models.semantic.svae.artifacts import build_compressor
from wam.models.semantic import build_semantic_encoder
from .action_dit import ActionDiT
from .mot import MoT
from .video_moe import (
    convert_video_dit_to_moe,
    video_shared_expert_usage,
)
from .inference_context_cache import cached_joint_context
from .schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from .helpers.loader import load_wan22_ti2v_5b_components

logger = get_logger(__name__)


def _action_ctx(action_pre):
    return {"context": action_pre["context"], "mask": action_pre["context_mask"]}


def _visual_ctx(pre, modality, moe_ctx=None):
    payload = {"context": pre["context"], "mask": pre["context_mask"]}
    if moe_ctx is not None:
        payload["moe_gates"] = moe_ctx["gates_by_modality"][modality]
        payload["moe_modality_index"] = moe_ctx["modality_index"][modality]
        if moe_ctx.get("warmup_scale") is not None:
            payload["moe_warmup_scale"] = moe_ctx["warmup_scale"]
    return payload


class WAM(nn.Module):

    def __init__(
        self,
        video_expert,
        action_expert,
        mot,
        vae,
        *,
        semantic_compressor,
        depth_vae,
        semantic_encoder=None,
        text_encoder=None,
        tokenizer=None,
        text_dim=None,
        proprio_dim=None,
        semantic_cfg=None,
        depth_cfg=None,
        device="cpu",
        torch_dtype=torch.float32,
        video_train_shift=5.0,
        video_infer_shift=5.0,
        video_num_train_timesteps=1000,
        action_train_shift=5.0,
        action_infer_shift=5.0,
        action_num_train_timesteps=1000,
        loss_lambda_video=1.0,
        loss_lambda_depth=1.0,
        loss_lambda_semantic=1.0,
        loss_lambda_action=1.0,
        semantic_compressor_ready=True,
        view_layout="robotwin_t",
    ):
        super().__init__()
        self.world_streams = WorldModelSpec().streams
        self.view_layout = get_view_layout(view_layout)
        self.video_expert = video_expert
        self.action_expert = action_expert
        object.__setattr__(self, "mot", mot)
        object.__setattr__(self, "semantic_encoder", semantic_encoder)
        object.__setattr__(self, "depth_vae", depth_vae)
        if semantic_encoder is not None:
            semantic_encoder.view_layout = self.view_layout
        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.semantic_cfg = dict(semantic_cfg or {})
        self.depth_cfg = dict(depth_cfg or {})
        self.semantic_compressor = semantic_compressor.freeze()
        self._semantic_compressor_ready = semantic_compressor_ready
        self.semantic_stream_projection = StreamProjection(video_expert)
        self.depth_stream_projection = DepthStreamProjection(video_expert)
        self.semantic_output_norm = nn.LayerNorm(
            48, eps=1e-06, elementwise_affine=False
        )
        self._semantic_moe_modality = "semantic"
        self._video_moe_aux = None
        self._video_moe_stats = {}
        self.text_dim = int(text_dim or video_expert.construction_config["text_dim"])
        self.proprio_dim = proprio_dim
        self.proprio_encoder = (
            nn.Linear(proprio_dim, self.text_dim).to(torch_dtype)
            if proprio_dim is not None
            else None
        )
        self.train_video_scheduler = WanContinuousFlowMatchScheduler(
            video_num_train_timesteps, video_train_shift
        )
        self.infer_video_scheduler = WanContinuousFlowMatchScheduler(
            video_num_train_timesteps, video_infer_shift
        )
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            action_num_train_timesteps, action_train_shift
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            action_num_train_timesteps, action_infer_shift
        )
        self.loss_lambda_video = float(loss_lambda_video)
        self.loss_lambda_depth = float(loss_lambda_depth)
        self.loss_lambda_semantic = float(loss_lambda_semantic)
        self.loss_lambda_action = float(loss_lambda_action)
        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        mot.partition_masked_attention = True
        self.to(device=self.device, dtype=torch_dtype)

    @classmethod
    def from_wan22_pretrained(
        cls,
        *,
        device="cuda",
        torch_dtype=torch.bfloat16,
        model_id="Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id="Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_max_len=128,
        load_text_encoder=True,
        proprio_dim=None,
        video_dit_config=None,
        action_dit_config=None,
        skip_dit_load_from_pretrain=False,
        mot_checkpoint_mixed_attn=True,
        semantic=None,
        depth=None,
        video_train_shift=5.0,
        video_infer_shift=5.0,
        video_num_train_timesteps=1000,
        action_train_shift=5.0,
        action_infer_shift=5.0,
        action_num_train_timesteps=1000,
        loss_lambda_video=1.0,
        loss_lambda_action=1.0,
        loss_lambda_depth=1.0,
        loss_lambda_semantic=1.0,
        arch="rgb_dep_sem",
        action_conditioning="predicted_depth_head_semantic",
        attention_layout="rgb_auxiliary_causal",
        input_paradigm="t_concat",
        view_layout="robotwin_t",
        depth_projection="independent",
        semantic_projection="independent",
        video_scheduler=None,
        action_scheduler=None,
        loss=None,
    ):
        components = load_wan22_ti2v_5b_components(
            device=device,
            torch_dtype=torch_dtype,
            model_id=model_id,
            tokenizer_model_id=tokenizer_model_id,
            tokenizer_max_len=tokenizer_max_len,
            dit_config=video_dit_config,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            load_text_encoder=load_text_encoder,
        )
        video = components.dit
        action = (
            ActionDiT(**action_dit_config).to(device=device, dtype=torch_dtype)
            if skip_dit_load_from_pretrain
            else ActionDiT.from_video(
                video, action_dit_config, device=device, torch_dtype=torch_dtype
            )
        )
        if video.moe_cfg is not None:
            convert_video_dit_to_moe(
                video, video.moe_cfg, ("video", "depth", "semantic")
            )
        mot = MoT({"video": video, "action": action}, mot_checkpoint_mixed_attn)
        semantic_encoder = build_semantic_encoder(
            semantic, device=device, dtype=torch_dtype
        )
        compressor, ready = build_compressor(semantic)
        from wam.models.geometry.depth_vae import load_depth_vae

        depth_vae = load_depth_vae(depth, device=device, dtype=torch_dtype)
        kwargs = _scheduler_loss_kwargs(
            video_scheduler,
            action_scheduler,
            loss,
            video_train_shift=video_train_shift,
            video_infer_shift=video_infer_shift,
            video_num_train_timesteps=video_num_train_timesteps,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            loss_lambda_video=loss_lambda_video,
            loss_lambda_action=loss_lambda_action,
            loss_lambda_depth=loss_lambda_depth,
            loss_lambda_semantic=loss_lambda_semantic,
        )
        return cls(
            video,
            action,
            mot,
            components.vae,
            semantic_compressor=compressor,
            depth_vae=depth_vae,
            semantic_encoder=semantic_encoder,
            text_encoder=components.text_encoder,
            tokenizer=components.tokenizer,
            text_dim=video_dit_config["text_dim"],
            proprio_dim=proprio_dim,
            semantic_cfg=semantic,
            depth_cfg=depth,
            device=device,
            torch_dtype=torch_dtype,
            semantic_compressor_ready=ready,
            view_layout=view_layout,
            **kwargs,
        )

    @classmethod
    def from_bundle(
        cls, bundle, *, model_config, device="cuda", torch_dtype=torch.bfloat16
    ):
        from wam.checkpoint import load_model

        path = Path(bundle)
        if path.is_dir():
            path = path / "model.safetensors"
        config = dict(model_config)
        config["tokenizer_path"] = str(path.parent / "tokenizer")
        model = create_from_config(config, device="meta", dtype=torch_dtype)
        load_model(model, path, assign=True)
        from wam.models.geometry.depth_vae import load_depth_vae

        object.__setattr__(model, "depth_vae", load_depth_vae(config["depth"]))
        model.to(device=device, dtype=torch_dtype)
        return model.eval()

    def train(self, mode=True):
        super().train(mode)
        self.mot.training = mode
        for module in (
            self.vae,
            self.depth_vae,
            self.text_encoder,
            self.semantic_compressor,
            self.semantic_encoder,
        ):
            if module is not None:
                module.eval().requires_grad_(False)
        return self

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.mot.to(*args, **kwargs)
        for name in ("semantic_encoder", "depth_vae"):
            module = getattr(self, name, None)
            if module is not None:
                module.to(*args, **kwargs)
        ref = next(self.video_expert.parameters())
        self.device, self.torch_dtype = (ref.device, ref.dtype)
        return self

    @torch.no_grad()
    def encode_depth_condition(self, sample):
        frame = sample["depth_condition_frame"]
        if frame.shape[2] != 1:
            raise ValueError("Depth observation must contain one frame")
        return self._compute_depth_x0({"depth_frame": frame})

    @torch.no_grad()
    def prepare_depth_inputs(self, sample, *, fuse_flag):
        target = self._compute_depth_x0({"depth_frame": sample["depth_vae_frame"]})
        condition = self.encode_depth_condition(sample) if fuse_flag else None
        return (target, condition)

    @torch.no_grad()
    def _compute_depth_x0(self, sample):
        frame = sample["depth_frame"].to(device=self.device, dtype=self.torch_dtype)
        return self.depth_vae.model.encode(frame, self.depth_vae.scale).to(
            self.torch_dtype
        )

    def _depth_pre(self, depth_noised, timestep, context, context_mask, fuse_flag):
        return self.video_expert.pre_dit(
            x=depth_noised,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=fuse_flag,
            projection=self.depth_stream_projection,
        )

    def _depth_post(self, tokens, pre):
        return self.video_expert.post_dit(
            tokens, pre, projection=self.depth_stream_projection
        )

    def _semantic_pre(self, sem_noised, timestep, context, context_mask, fuse_flag):
        return self.video_expert.pre_dit(
            x=sem_noised,
            timestep=timestep,
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=fuse_flag,
            projection=self.semantic_stream_projection,
        )

    def _semantic_post(self, tokens, pre):
        return self.video_expert.post_dit(
            tokens, pre, projection=self.semantic_stream_projection
        )

    def _build_multimodal_mot_masks(
        self, visual_streams, action_seq_len, device, semantic_grid=None
    ):
        cache = getattr(self, "_request_mask_cache", None)
        key = (
            tuple((tuple(s) for s in visual_streams)),
            action_seq_len,
            str(device),
            tuple(semantic_grid),
            self.view_layout.name,
        )
        if cache is not None and key in cache:
            return cache[key]
        result = build_joint_attention_masks(
            world_blocks=[
                BlockSpec(self.world_streams.modality_of_stream(name), seq_len, tpf)
                for (name, seq_len, tpf) in visual_streams
            ],
            action_seq_len=action_seq_len,
            device=device,
            semantic_grid=semantic_grid,
            view_layout=self.view_layout.name,
            video_to_video_mask=self.video_expert.build_video_to_video_mask,
        )
        if cache is not None:
            cache[key] = result
        return result

    def _finalize_semantic_loss(
        self,
        pred_sem_x0,
        sem_x0,
        sem_noised,
        timestep_video,
        image_is_pad,
        include_initial,
        *,
        target_velocity=None,
    ):
        if not include_initial:
            pred_sem_x0 = pred_sem_x0[:, :, 1:]
            target_velocity = target_velocity[:, :, 1:]
        loss = self._compute_video_loss_per_sample(
            pred_sem_x0,
            target_velocity,
            image_is_pad=image_is_pad,
            include_initial_video_step=include_initial,
        )
        weight = self.train_video_scheduler.training_weight(timestep_video).to(
            loss.device, loss.dtype
        )
        return (loss * weight).mean()

    def _semantic_prediction_to_velocity(self, prediction, noised, timestep):
        return prediction.float()

    def forward(self, sample):
        return self.training_loss(sample)

    @torch.no_grad()
    def encode_prompt(self, prompt: Union[str, Sequence[str]]):
        if self.text_encoder is None or self.tokenizer is None:
            raise ValueError(
                "Prompt encoding requires loaded text encoder/tokenizer. Set `load_text_encoder=true` or provide precomputed `context/context_mask`."
            )
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device, dtype=torch.bool)
        prompt_emb = self.text_encoder(ids, mask)
        seq_lens = mask.gt(0).sum(dim=1).long()
        for i, v in enumerate(seq_lens):
            prompt_emb[i, v:] = 0
        mask = torch.ones_like(mask)
        return (prompt_emb.to(device=self.device), mask)

    def _append_proprio_to_context(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proprio_encoder is None or proprio is None:
            return (context, context_mask)
        if proprio.ndim != 2:
            raise ValueError(
                f"`proprio` must be 2D [B, D], got shape {tuple(proprio.shape)}"
            )
        if self.proprio_dim is None or proprio.shape[1] != self.proprio_dim:
            raise ValueError(
                f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}"
            )
        proprio_token = self.proprio_encoder(
            proprio.to(device=self.device, dtype=context.dtype).unsqueeze(1)
        ).to(dtype=context.dtype)
        proprio_mask = torch.ones(
            (context_mask.shape[0], 1), dtype=torch.bool, device=context_mask.device
        )
        return (
            torch.cat([context, proprio_token], dim=1),
            torch.cat([context_mask, proprio_mask], dim=1),
        )

    @torch.no_grad()
    def _encode_video_latents(self, video_tensor):
        z = self.vae.encode(video_tensor, device=self.device)
        return z

    def build_inputs(self, sample):
        video = sample["video"]
        if "context" not in sample or "context_mask" not in sample:
            raise ValueError(
                "WAM training requires `sample['context']` and `sample['context_mask']`."
            )
        context = sample["context"]
        context_mask = sample["context_mask"]
        proprio = sample.get("proprio", None)
        if video.ndim != 5:
            raise ValueError(
                f"`sample['video']` must be 5D [B, 3, T, H, W], got shape {tuple(video.shape)}"
            )
        if video.shape[1] != 3:
            raise ValueError(
                f"`sample['video']` channel dimension must be 3, got shape {tuple(video.shape)}"
            )
        batch_size, _, num_frames, height, width = video.shape
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"Video spatial dims must be multiples of 16, got H={height}, W={width}"
            )
        if num_frames % 4 != 1:
            raise ValueError(f"Video T must satisfy T % 4 == 1, got T={num_frames}")
        if num_frames <= 1:
            raise ValueError(
                f"Video T must be > 1 for action-conditioned training, got T={num_frames}"
            )
        if "action" not in sample:
            raise ValueError("`sample['action']` is required for WAM training.")
        action = sample["action"]
        if action.ndim != 3:
            raise ValueError(
                f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}"
            )
        action_horizon = int(action.shape[1])
        if action_horizon % (num_frames - 1) != 0:
            raise ValueError(
                f"`sample['action']` temporal dimension must be divisible by video transitions ({num_frames - 1}), got {action_horizon}"
            )
        action_is_pad = sample.get("action_is_pad", None)
        if action_is_pad is not None:
            if action_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['action_is_pad']` must be 2D [B, T], got shape {tuple(action_is_pad.shape)}"
                )
            if (
                action_is_pad.shape[0] != batch_size
                or action_is_pad.shape[1] != action_horizon
            ):
                raise ValueError(
                    f"`sample['action_is_pad']` shape mismatch: got {tuple(action_is_pad.shape)} vs expected ({batch_size}, {action_horizon})"
                )
        image_is_pad = sample.get("image_is_pad", None)
        if image_is_pad is not None:
            if image_is_pad.ndim != 2:
                raise ValueError(
                    f"`sample['image_is_pad']` must be 2D [B, T], got shape {tuple(image_is_pad.shape)}"
                )
            if (
                image_is_pad.shape[0] != batch_size
                or image_is_pad.shape[1] != num_frames
            ):
                raise ValueError(
                    f"`sample['image_is_pad']` shape mismatch: got {tuple(image_is_pad.shape)} vs expected ({batch_size}, {num_frames})"
                )
        input_video = video.to(
            device=self.device, dtype=self.torch_dtype, non_blocking=True
        )
        input_latents = self._encode_video_latents(input_video)
        first_frame_latents = None
        fuse_flag = bool(
            getattr(self.video_expert, "fuse_vae_embedding_in_latents", False)
        )
        if fuse_flag:
            first_frame_latents = input_latents[:, :, 0:1]
        if context.ndim != 3 or context_mask.ndim != 2:
            raise ValueError(
                f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
            )
        context = context.to(
            device=self.device, dtype=self.torch_dtype, non_blocking=True
        )
        context_mask = context_mask.to(
            device=self.device, dtype=torch.bool, non_blocking=True
        )
        if self.proprio_encoder is not None:
            if proprio is None:
                raise ValueError(
                    "`sample['proprio']` is required when `proprio_dim` is enabled."
                )
            if proprio.ndim != 3:
                raise ValueError(
                    f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}"
                )
            if proprio.shape[2] != self.proprio_dim:
                raise ValueError(
                    f"`sample['proprio']` last dim must be {self.proprio_dim}, got {proprio.shape[2]}"
                )
            proprio = proprio[:, 0, :]
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio.to(device=self.device, dtype=self.torch_dtype),
            )
        action = action.to(
            device=self.device, dtype=self.torch_dtype, non_blocking=True
        )
        if action_is_pad is not None:
            action_is_pad = action_is_pad.to(
                device=self.device, dtype=torch.bool, non_blocking=True
            )
        if image_is_pad is not None:
            image_is_pad = image_is_pad.to(
                device=self.device, dtype=torch.bool, non_blocking=True
            )
        semantic_x0 = None
        semantic_first_frame = None
        semantic_x0 = self._compute_semantic_x0(sample)
        if fuse_flag:
            semantic_first_frame = semantic_x0[:, :, 0:1]
        depth_x0 = None
        depth_first_frame = None
        depth_x0, depth_first_frame = self.prepare_depth_inputs(
            sample, fuse_flag=fuse_flag
        )
        factor = int(self.vae.temporal_downsample_factor)
        expected_t = 1 + (num_frames - 1) // factor
        if depth_x0.shape[0] != batch_size or depth_x0.shape[2] != expected_t:
            raise ValueError("Depth target batch/time does not match RGB video")
        return {
            "context": context,
            "context_mask": context_mask,
            "input_latents": input_latents,
            "first_frame_latents": first_frame_latents,
            "fuse_vae_embedding_in_latents": fuse_flag,
            "action": action,
            "action_is_pad": action_is_pad,
            "image_is_pad": image_is_pad,
            "semantic_x0": semantic_x0,
            "semantic_first_frame": semantic_first_frame,
            "depth_x0": depth_x0,
            "depth_first_frame": depth_first_frame,
        }

    def encode_semantic_condition(self, sample) -> torch.Tensor:
        """Encode semantic observations using the same path as training targets."""
        return self._compute_semantic_x0(sample)

    @torch.no_grad()
    def _compute_semantic_x0(self, sample) -> torch.Tensor:
        feats = None
        if sample.get("semantic", None) is not None:
            feats = sample["semantic"]
            if not isinstance(feats, torch.Tensor) or feats.ndim != 5:
                raise ValueError(
                    f"`sample['semantic']` must be 5D [B,C,T,H,W], got {type(feats)}"
                )
            if feats.shape[1] != int(self.semantic_cfg.get("feat_dim", 768)):
                raise ValueError(
                    "Cached semantic feature channels do not match the encoder"
                )
            feats = feats.to(device=self.device, dtype=torch.float32, non_blocking=True)
        elif sample.get("views", None) is not None:
            if self.semantic_encoder is None:
                raise ValueError("`views` provided but semantic encoder is not built.")
            views = {
                k: v.to(device=self.device, non_blocking=True)
                for (k, v) in sample["views"].items()
            }
            feats = self.semantic_encoder.encode_views_and_tile(views)
        else:
            raise ValueError(
                "Semantic arch requires `sample['semantic']` (precompute) or `sample['views']` (on_the_fly). Neither was found."
            )
        factor = int(self.vae.temporal_downsample_factor)
        pooled = temporal_pool_to_latent(feats.float(), factor)
        if self.semantic_compressor is not None:
            if not self._semantic_compressor_ready:
                raise ValueError("S-VAE checkpoint weights have not been restored")
            pooled = self.semantic_compressor.encode_mean(pooled)
            pooled = (
                self.semantic_output_norm(pooled.movedim(1, -1))
                .movedim(-1, 1)
                .contiguous()
            )
        return pooled.to(dtype=self.torch_dtype)

    def configure_video_moe_warmup(self, total_optimizer_steps: int) -> None:
        cfg = getattr(self.video_expert, "moe_cfg", None)
        if cfg is None or cfg.get("aux_warmup_unit", "forward") != "optimizer_step":
            return
        ratio = cfg.get("aux_warmup_ratio")
        if ratio is not None:
            cfg["aux_warmup_steps"] = max(1, int(total_optimizer_steps * ratio))
        router = getattr(self.video_expert, "moe_router", None)
        if router is not None:
            router.aux_warmup_steps = int(cfg["aux_warmup_steps"])
        logger.info(
            "Video MoE aux warmup: %d optimizer steps (ratio=%s, budget=%d).",
            cfg["aux_warmup_steps"],
            ratio,
            total_optimizer_steps,
        )

    def set_video_moe_optimizer_step(self, step: int) -> None:
        cfg = getattr(self.video_expert, "moe_cfg", None)
        if cfg is None or cfg.get("aux_warmup_unit", "forward") != "optimizer_step":
            return
        self.video_expert.moe_router.aux_step.fill_(int(step))

    def _video_moe_context(self, context, context_mask) -> Optional[dict]:
        if getattr(self.video_expert, "moe_cfg", None) is None:
            return None
        modalities = list(self.video_expert.moe_modalities)
        ctx = {
            "modality_index": {name: idx for (idx, name) in enumerate(modalities)},
            "gates_by_modality": None,
            "warmup_scale": None,
        }
        moe_cfg = self.video_expert.moe_cfg
        optimizer_schedule = (
            moe_cfg.get("aux_warmup_unit", "forward") == "optimizer_step"
        )
        if optimizer_schedule:
            counter = self.video_expert.moe_router.aux_step
            steps = int(moe_cfg["aux_warmup_steps"])
            if (
                moe_cfg.get("aux_warmup_ratio") is not None
                and steps == 0
                and self.video_expert.training
            ):
                raise ValueError(
                    "Configure Video MoE warmup with the training budget before training"
                )
            ctx["warmup_scale"] = (
                (counter.to(torch.float32) / steps).clamp(max=1.0)
                if steps > 0
                else torch.ones_like(counter, dtype=torch.float32)
            )
        router = self.video_expert.moe_router
        ref = next(self.video_expert.parameters())
        pooled = torch.zeros(
            (context.shape[0], router.cond_dim),
            device=ref.device,
            dtype=ref.dtype,
        )
        if optimizer_schedule:
            gates, aux, stats = router(
                pooled, modalities, warmup_scale=ctx["warmup_scale"]
            )
        else:
            gates, aux, stats = router(pooled, modalities)
        ctx["gates_by_modality"] = gates
        self._video_moe_aux = aux
        self._video_moe_stats = stats
        return ctx

    def _collect_video_moe_aux(self):
        router_aux = self._video_moe_aux
        self._video_moe_aux = None
        return router_aux

    def _compute_video_loss_per_sample(
        self,
        pred_video: torch.Tensor,
        target_video: torch.Tensor,
        image_is_pad: Optional[torch.Tensor],
        include_initial_video_step: bool,
    ) -> torch.Tensor:
        video_loss_token = F.mse_loss(
            pred_video.float(), target_video.float(), reduction="none"
        ).mean(dim=(1, 3, 4))
        if image_is_pad is None:
            return video_loss_token.mean(dim=1)
        temporal_factor = int(self.vae.temporal_downsample_factor)
        if temporal_factor <= 0:
            raise ValueError(
                f"`vae.temporal_downsample_factor` must be positive, got {temporal_factor}."
            )
        if image_is_pad.shape[1] < 1:
            raise ValueError("`image_is_pad` must contain at least one frame.")
        if (image_is_pad.shape[1] - 1) % temporal_factor != 0:
            raise ValueError(
                f"Cannot align `image_is_pad` with video latent steps: num_frames={image_is_pad.shape[1]}, temporal_downsample_factor={temporal_factor}."
            )
        tail_is_pad = image_is_pad[:, 1:]
        latent_tail_is_pad = tail_is_pad.view(
            image_is_pad.shape[0], -1, temporal_factor
        ).all(dim=2)
        if include_initial_video_step:
            video_is_pad = torch.cat([image_is_pad[:, :1], latent_tail_is_pad], dim=1)
        else:
            video_is_pad = latent_tail_is_pad
        if video_is_pad.shape[1] != video_loss_token.shape[1]:
            raise ValueError(
                f"Video-loss mask shape mismatch: mask steps={video_is_pad.shape[1]}, loss steps={video_loss_token.shape[1]}."
            )
        valid = (~video_is_pad).to(
            device=video_loss_token.device, dtype=video_loss_token.dtype
        )
        valid_sum = valid.sum(dim=1).clamp(min=1.0)
        return (video_loss_token * valid).sum(dim=1) / valid_sum

    def _action_loss(self, pred_action, target_action, action_is_pad, timestep_action):
        action_loss_token = F.mse_loss(
            pred_action.float(), target_action.float(), reduction="none"
        ).mean(dim=2)
        if action_is_pad is not None:
            valid = (~action_is_pad).to(
                device=action_loss_token.device, dtype=action_loss_token.dtype
            )
            valid_sum = valid.sum(dim=1).clamp(min=1.0)
            action_loss_per_sample = (action_loss_token * valid).sum(dim=1) / valid_sum
        else:
            action_loss_per_sample = action_loss_token.mean(dim=1)
        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            action_loss_per_sample.device, dtype=action_loss_per_sample.dtype
        )
        return (action_loss_per_sample * action_weight).mean()

    def training_loss(self, sample):
        inputs = self.build_inputs(sample)
        from wam.models.common.conditioning_noise import perturb_condition

        noise_config = getattr(self, "conditioning_latent_noise", None)
        for key, stream in (
            ("semantic_first_frame", "semantic"),
            ("depth_first_frame", "depth"),
        ):
            inputs[key] = perturb_condition(
                inputs[key], noise_config, stream=stream, training=self.mot.training
            )
        input_latents = inputs["input_latents"]
        context = inputs["context"]
        context_mask = inputs["context_mask"]
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        image_is_pad = inputs["image_is_pad"]
        fuse_flag = inputs["fuse_vae_embedding_in_latents"]
        sem_x0 = inputs["semantic_x0"]
        batch_size = (
            input_latents.shape[0] if input_latents is not None else action.shape[0]
        )
        ts_dtype = (
            input_latents.dtype
            if input_latents is not None
            else sem_x0.dtype if sem_x0 is not None else action.dtype
        )
        video_pre = None
        video_ctx = None
        target_video = None
        noise_video = torch.randn_like(input_latents)
        timestep_video = self.train_video_scheduler.sample_training_t(
            batch_size=batch_size, device=self.device, dtype=ts_dtype
        )
        latents = self.train_video_scheduler.add_noise(
            input_latents, noise_video, timestep_video
        )
        target_video = self.train_video_scheduler.training_target(
            input_latents, noise_video, timestep_video
        )
        if inputs["first_frame_latents"] is not None:
            latents[:, :, 0:1] = inputs["first_frame_latents"]
        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size, device=self.device, dtype=action.dtype
        )
        noisy_action = self.train_action_scheduler.add_noise(
            action, noise_action, timestep_action
        )
        target_action = self.train_action_scheduler.training_target(
            action, noise_action, timestep_action
        )
        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        action_ctx = _action_ctx(action_pre)
        video_moe_ctx = self._video_moe_context(context, context_mask)
        video_pre = self.video_expert.pre_dit(
            x=latents,
            timestep=timestep_video,
            context=context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=fuse_flag,
        )
        video_ctx = _visual_ctx(video_pre, "video", video_moe_ctx)
        sem_pre = None
        sem_noised = None
        sem_ctx = None
        noise_sem = torch.randn_like(sem_x0)
        sem_noised = self.train_video_scheduler.add_noise(
            sem_x0, noise_sem, timestep_video
        )
        if inputs["semantic_first_frame"] is not None:
            sem_noised[:, :, 0:1] = inputs["semantic_first_frame"]
        sem_pre = self._semantic_pre(
            sem_noised, timestep_video, context, context_mask, fuse_flag
        )
        sem_ctx = _visual_ctx(sem_pre, self._semantic_moe_modality, video_moe_ctx)
        dep_pre = None
        dep_noised = None
        dep_ctx = None
        dep_x0 = inputs["depth_x0"]
        target_depth = None
        noise_depth = torch.randn_like(dep_x0)
        dep_noised = self.train_video_scheduler.add_noise(
            dep_x0, noise_depth, timestep_video
        )
        target_depth = self.train_video_scheduler.training_target(
            dep_x0, noise_depth, timestep_video
        )
        if inputs["depth_first_frame"] is not None:
            dep_noised[:, :, 0:1] = inputs["depth_first_frame"]
        dep_pre = self._depth_pre(
            dep_noised, timestep_video, context, context_mask, fuse_flag
        )
        dep_ctx = _visual_ctx(dep_pre, "depth", video_moe_ctx)
        include_initial = (
            inputs["first_frame_latents"] is None
            and inputs["semantic_first_frame"] is None
            and (inputs["depth_first_frame"] is None)
        )
        loss_dict = {}
        loss_total = 0.0
        visual = []
        visual.append(("video", video_pre, video_ctx))
        visual.append(("depth", dep_pre, dep_ctx))
        visual.append(("semantic", sem_pre, sem_ctx))
        tokens_out = self._forward_mot_streams(visual, action_pre, action_ctx)
        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        loss_action = self._action_loss(
            pred_action, target_action, action_is_pad, timestep_action
        )
        loss_total = self.loss_lambda_action * loss_action
        loss_dict["loss_action"] = self.loss_lambda_action * loss_action.detach()
        pred_video = self.video_expert.post_dit(tokens_out["video"], video_pre)
        loss_video = self._video_loss_only(
            pred_video,
            target_video,
            timestep_video,
            image_is_pad,
            inputs["first_frame_latents"] is None,
        )
        loss_total = loss_total + self.loss_lambda_video * loss_video
        loss_dict["loss_video"] = self.loss_lambda_video * loss_video.detach()
        pred_depth = self._depth_post(tokens_out["depth"], dep_pre)
        loss_depth = self._video_loss_only(
            pred_depth,
            target_depth,
            timestep_video,
            image_is_pad,
            inputs["depth_first_frame"] is None,
        )
        loss_total = loss_total + self.loss_lambda_depth * loss_depth
        loss_dict["loss_depth"] = self.loss_lambda_depth * loss_depth.detach()
        pred_sem_x0 = self._semantic_post(tokens_out["semantic"], sem_pre)
        loss_sem = self._finalize_semantic_loss(
            pred_sem_x0,
            sem_x0,
            sem_noised,
            timestep_video,
            image_is_pad,
            include_initial,
            target_velocity=noise_sem.float() - sem_x0.float(),
        )
        loss_total = loss_total + self.loss_lambda_semantic * loss_sem
        loss_dict["loss_semantic"] = self.loss_lambda_semantic * loss_sem.detach()
        video_moe_aux = self._collect_video_moe_aux()
        if video_moe_aux is not None:
            loss_total = loss_total + video_moe_aux
            loss_dict["loss_video_moe_aux"] = video_moe_aux.detach()
            loss_dict.update(self._video_moe_stats)
            loss_dict.update(video_shared_expert_usage(self.video_expert))
            self._video_moe_stats = {}
        return (loss_total, loss_dict)

    def _forward_mot_streams(self, visual, action_pre, action_ctx):
        if not visual:
            raise ValueError(
                "`_forward_mot_streams` requires at least one visual stream."
            )
        order = [name for (name, _, _) in visual]
        embeds_all = {name: pre["tokens"] for (name, pre, _) in visual}
        freqs_all = {name: pre["freqs"] for (name, pre, _) in visual}
        context_all = {name: ctx for (name, _, ctx) in visual}
        t_mod_all = {name: pre["t_mod"] for (name, pre, _) in visual}
        order.append("action")
        embeds_all["action"] = action_pre["tokens"]
        freqs_all["action"] = action_pre["freqs"]
        context_all["action"] = action_ctx
        t_mod_all["action"] = action_pre["t_mod"]
        attention_mask = self._build_multimodal_mot_masks(
            visual_streams=[
                (name, pre["tokens"].shape[1], int(pre["meta"]["tokens_per_frame"]))
                for (name, pre, _) in visual
            ],
            action_seq_len=action_pre["tokens"].shape[1],
            device=action_pre["tokens"].device,
            semantic_grid=next(
                (
                    tuple(pre["meta"]["grid_size"])
                    for (name, pre, _) in visual
                    if name == "semantic"
                ),
                None,
            ),
        )
        return self.mot.forward_multi_modal(
            embeds_all=embeds_all,
            order=order,
            attention_mask=attention_mask,
            freqs_all=freqs_all,
            context_all=context_all,
            t_mod_all=t_mod_all,
        )

    def _video_loss_only(
        self, pred_video, target_video, timestep_video, image_is_pad, include_initial
    ):
        if not include_initial:
            pred_video = pred_video[:, :, 1:]
            target_video = target_video[:, :, 1:]
        loss_per_sample = self._compute_video_loss_per_sample(
            pred_video=pred_video,
            target_video=target_video,
            image_is_pad=image_is_pad,
            include_initial_video_step=include_initial,
        )
        weight = self.train_video_scheduler.training_weight(timestep_video).to(
            loss_per_sample.device, dtype=loss_per_sample.dtype
        )
        return (loss_per_sample * weight).mean()

    @torch.no_grad()
    def _predict_streams_multimodal(
        self,
        *,
        dep_latents: torch.Tensor,
        sem_latents: torch.Tensor,
        latents_action: torch.Tensor,
        timestep_video: torch.Tensor,
        timestep_action: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        fuse_flag: bool,
    ) -> dict[str, torch.Tensor]:
        action_pre = self.action_expert.pre_dit(
            action_tokens=latents_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        action_ctx = _action_ctx(action_pre)
        video_moe_ctx = self._video_moe_context(context, context_mask)
        visual = []
        dep_pre = self._depth_pre(
            dep_latents, timestep_video, context, context_mask, fuse_flag
        )
        visual.append(("depth", dep_pre, _visual_ctx(dep_pre, "depth", video_moe_ctx)))
        sem_pre = self._semantic_pre(
            sem_latents, timestep_video, context, context_mask, fuse_flag
        )
        visual.append(
            ("semantic", sem_pre, _visual_ctx(sem_pre, "semantic", video_moe_ctx))
        )
        tokens_out = self._forward_mot_streams(visual, action_pre, action_ctx)
        return {
            "pred_depth": self._depth_post(tokens_out["depth"], dep_pre),
            "pred_sem_x0": self._semantic_post(tokens_out["semantic"], sem_pre),
            "pred_action": self.action_expert.post_dit(
                tokens_out["action"], action_pre
            ),
        }

    @torch.no_grad()
    @cached_joint_context
    def infer_joint_multimodal(
        self,
        *,
        num_video_frames: int,
        action_horizon: int,
        depth_obs: torch.Tensor,
        semantic_obs: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor] = None,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        skip_rgb_stream: bool = True,
        return_world: bool = False,
        cache_context: bool = False,
        step_cache: Optional[Any] = None,
        batch_seeds: Optional[list] = None,
    ) -> dict[str, Any]:
        if not skip_rgb_stream or return_world:
            raise ValueError("Released inference skips RGB and returns actions only")
        batch_size = int(depth_obs.shape[0])
        if batch_size < 1 or semantic_obs.shape[0] != batch_size:
            raise ValueError("Depth and semantic observations require matching nonempty batches")
        if batch_seeds is not None and len(batch_seeds) != batch_size:
            raise ValueError("batch_seeds must match the observation batch")
        if num_video_frames <= 1:
            raise ValueError("Action inference requires future world frames")
        self.eval()
        if context.ndim == 2:
            context = context.unsqueeze(0)
        if context_mask.ndim == 1:
            context_mask = context_mask.unsqueeze(0)
        context = context.to(device=self.device, dtype=self.torch_dtype)
        context_mask = context_mask.to(device=self.device, dtype=torch.bool)
        if proprio is not None and self.proprio_encoder is not None:
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            context, context_mask = self._append_proprio_to_context(
                context=context,
                context_mask=context_mask,
                proprio=proprio.to(device=self.device, dtype=self.torch_dtype),
            )
        if context.shape[0] != batch_size or context_mask.shape[0] != batch_size:
            raise ValueError("Text context must match the observation batch")
        fuse_flag = bool(
            getattr(self.video_expert, "fuse_vae_embedding_in_latents", False)
        )
        depth_obs = depth_obs.to(device=self.device, dtype=self.torch_dtype)
        if depth_obs.ndim != 5:
            raise ValueError(
                f"`depth_obs` must be 5D [1,C,T',H',W'], got {tuple(depth_obs.shape)}"
            )
        dep_first_frame = depth_obs[:, :, 0:1].clone()
        semantic_obs = semantic_obs.to(device=self.device, dtype=self.torch_dtype)
        if semantic_obs.ndim != 5:
            raise ValueError(
                f"`semantic_obs` must be 5D [1,C,T',H',W'], got {tuple(semantic_obs.shape)}"
            )
        sem_first_frame = semantic_obs[:, :, 0:1].clone()
        def noise(shape, offset):
            seeds = batch_seeds if batch_seeds is not None else [seed] * batch_size
            rows = []
            for row_seed in seeds:
                generator = None if row_seed is None else torch.Generator(
                    device=rand_device
                ).manual_seed(row_seed + offset)
                rows.append(torch.randn(
                    (1, *shape[1:]), generator=generator,
                    device=rand_device, dtype=torch.float32,
                ))
            return torch.cat(rows).to(device=self.device, dtype=self.torch_dtype)

        latents_action = noise((batch_size, action_horizon, self.action_expert.action_dim), 2)
        latents_dep = noise(depth_obs.shape, 3)
        latents_sem = noise(semantic_obs.shape, 1)
        ts_v, dt_v = self.infer_video_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_dep.dtype,
            shift_override=sigma_shift,
        )
        ts_a, dt_a = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        if step_cache is not None:
            step_cache.reset()
        for step_t_v, step_dt_v, step_t_a, step_dt_a in zip(ts_v, dt_v, ts_a, dt_a):
            timestep_video = step_t_v.reshape(1).expand(batch_size).to(
                dtype=latents_dep.dtype, device=self.device
            )
            timestep_action = step_t_a.reshape(1).expand(batch_size).to(
                dtype=latents_action.dtype, device=self.device
            )
            if fuse_flag:
                latents_dep[:, :, 0:1] = dep_first_frame
                latents_sem[:, :, 0:1] = sem_first_frame

            def compute_preds(rows=None):
                inputs = dict(
                    dep_latents=latents_dep,
                    sem_latents=latents_sem,
                    latents_action=latents_action,
                    timestep_video=timestep_video,
                    timestep_action=timestep_action,
                    context=context,
                    context_mask=context_mask,
                )
                if rows is not None:
                    inputs = {name: tensor[rows] for name, tensor in inputs.items()}
                return self._predict_streams_multimodal(**inputs, fuse_flag=fuse_flag)

            if step_cache is None:
                preds = compute_preds()
            elif batch_size == 1:
                preds = step_cache.predict(compute_preds)
            else:
                preds = step_cache.predict_batch(compute_preds, batch_size)
            latents_dep = self.infer_video_scheduler.step(
                preds["pred_depth"], step_dt_v, latents_dep
            )
            latents_action = self.infer_action_scheduler.step(
                preds["pred_action"], step_dt_a, latents_action
            )
            sem_velocity = self._semantic_prediction_to_velocity(
                preds["pred_sem_x0"], latents_sem, timestep_video
            )
            latents_sem = self.infer_video_scheduler.step(
                sem_velocity.to(latents_sem.dtype), step_dt_v, latents_sem
            )
        action = latents_action.detach().to(device="cpu", dtype=torch.float32)
        return {"action": action[0] if batch_size == 1 else action}


def _scheduler_loss_kwargs(
    video_scheduler=None, action_scheduler=None, loss=None, **defaults
):
    for name, schedule in (("video", video_scheduler), ("action", action_scheduler)):
        for key, value in (schedule or {}).items():
            defaults[f"{name}_{key}"] = value
    for key, value in (loss or {}).items():
        if key.startswith("lambda_"):
            defaults[f"loss_{key}"] = value
    return defaults


def create_from_config(config, device="cpu", dtype=torch.float32):
    """Construct every runtime network; meta mode allocates no parameter storage.

    Weights_path fields are ignored. After a meta shell is built,
    load_model(assign=True) materializes tensors from a single bundle.
    """
    config = dict(config.get("model", config))
    from .wan_video_dit import WanVideoDiT
    from .wan_video_vae import WanVideoVAE38
    from .wan_video_text_encoder import WanTextEncoder, HuggingfaceTokenizer

    with torch.device(device):
        video = WanVideoDiT(**config["video_dit_config"])
        if video.moe_cfg is not None:
            convert_video_dit_to_moe(
                video, video.moe_cfg, ("video", "depth", "semantic")
            )
        action = ActionDiT(**config["action_dit_config"])
        mot = MoT(
            {"video": video, "action": action},
            config.get("mot_checkpoint_mixed_attn", False),
        )
        vae = WanVideoVAE38()
        depth_vae = WanVideoVAE38(input_channels=1)
        compressor, _ = build_compressor(config["semantic"], pretrained=False)
        semantic_encoder = build_semantic_encoder(
            config["semantic"], device=device, dtype=dtype, pretrained=False
        )
        text_encoder = WanTextEncoder(**config.get("text_encoder_config", {}))
        tokenizer = None
        tokenizer_path = config.get("tokenizer_path")
        if tokenizer_path and Path(tokenizer_path).is_dir():
            tokenizer = HuggingfaceTokenizer(
                tokenizer_path,
                seq_len=config.get("tokenizer_max_len", 128),
                clean="whitespace",
                local_files_only=True,
            )
        kwargs = _scheduler_loss_kwargs(
            config.get("video_scheduler"),
            config.get("action_scheduler"),
            config.get("loss"),
        )
        model = WAM(
            video,
            action,
            mot,
            vae,
            semantic_compressor=compressor,
            depth_vae=depth_vae,
            semantic_encoder=semantic_encoder,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            proprio_dim=config.get("proprio_dim"),
            semantic_cfg=config["semantic"],
            depth_cfg=config["depth"],
            device=device,
            torch_dtype=dtype,
            semantic_compressor_ready=False,
            view_layout=config.get("view_layout", "robotwin_t"),
            **kwargs,
        )
    return model
