"""Read the published model, data and training configuration."""
from pathlib import Path
import sysconfig
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]

def load_config(path=None, overrides=()):
    default = ROOT / "configs/default.yaml"
    if not default.is_file():
        candidates = [Path(__file__).resolve().parents[1] / "share/sego-wam/configs/default.yaml",
                      Path(sysconfig.get_path("data")) / "share/sego-wam/configs/default.yaml"]
        default = next((p for p in candidates if p.is_file()), candidates[-1])
    path = Path(path or default).resolve()
    cfg = OmegaConf.load(path)
    for section in ("model", "data", "training"):
        field = section + "_file"
        if field in cfg:
            cfg[section] = OmegaConf.load(path.parent / cfg[field])
            del cfg[field]
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return cfg

def as_dict(cfg):
    return OmegaConf.to_container(cfg, resolve=True) if OmegaConf.is_config(cfg) else dict(cfg)
