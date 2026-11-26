"""Construct the fixed SeGo-WAM model from its public configuration."""
from pathlib import Path
import os
import torch
from wam.config import as_dict

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "no": torch.float32}

def create_model(cfg, *, device="cuda", pretrained=False, bundle=None):
    from wam.models.wan22.wam import WAM
    config = as_dict(cfg)
    model_cfg = dict(config["model"])
    dtype = DTYPES[config["training"]["mixed_precision"]]
    if bundle is not None:
        model = WAM.from_bundle(Path(bundle), model_config=model_cfg, device=device, torch_dtype=dtype)
    else:
        os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(Path(config["assets"]["wan"]).resolve())
        kwargs = dict(model_cfg)
        for stream in ("video", "action"):
            scheduler = kwargs.pop(stream + "_scheduler")
            for key, value in scheduler.items():
                target = stream + ("_num_train_timesteps" if key == "num_train_timesteps" else "_" + key)
                kwargs[target] = value
        for key, value in kwargs.pop("loss").items():
            kwargs["loss_" + key] = value
        model = WAM.from_wan22_pretrained(
            **kwargs, device=device, torch_dtype=dtype,
            skip_dit_load_from_pretrain=not pretrained,
        )
    model.conditioning_latent_noise = config["training"]["conditioning_latent_noise"]
    return model
