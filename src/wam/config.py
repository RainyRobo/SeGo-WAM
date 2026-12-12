"""Read the published model, data and training configuration."""
from pathlib import Path
import sysconfig
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]

def config_path(filename):
    """Find a shipped config in a source checkout or an installed distribution."""
    candidates = (
        ROOT / "configs" / filename,
        Path(__file__).resolve().parents[1] / "share/sego-wam/configs" / filename,
        Path(sysconfig.get_path("data")) / "share/sego-wam/configs" / filename,
    )
    return next((path for path in candidates if path.is_file()), candidates[-1])


def load_config(path=None, overrides=()):
    path = Path(path or config_path("default.yaml")).resolve()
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
