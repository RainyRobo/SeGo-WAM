"""Serve a SeGo-WAM inference bundle over WebSocket."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "packages/wam-client/src", ROOT / "scripts"):
    sys.path.insert(0, str(path))


def resolve_bundle(bundle, *, offline=False):
    """Return a complete local bundle; download weights/RoboTwin{,-Full} if missing."""
    from download_assets import MODEL_PACKAGES, download_bundle, validate_bundle

    bundle = Path(bundle)
    try:
        return validate_bundle(bundle)
    except FileNotFoundError:
        model = next((name for name, package in MODEL_PACKAGES.items()
                      if bundle == Path("weights") / package), None)
        if offline or model is None:
            raise
        return download_bundle(bundle.parent, model=model)


def inference_identity(bundle, cfg, options):
    """Numerical identity of the served package; no paths or provenance leave the process."""
    from wam.config import as_dict
    from wam.utils.files import bundle_fingerprints, tree_sha256

    configuration = as_dict(cfg)
    return {
        **bundle_fingerprints(bundle),
        "implementation_sha256": tree_sha256(ROOT, ["src/wam"]),
        "config_sha256": hashlib.sha256(json.dumps(
            {key: configuration.get(key) for key in ("model", "inference")}, sort_keys=True
        ).encode()).hexdigest(),
        "overrides": {key: value for key, value in options.items() if key != "config"},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("weights/RoboTwin"))
    parser.add_argument("--benchmark", choices=("robotwin", "libero"), default="robotwin")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--num-inference-steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--step-cache", type=json.loads,
                        help='e.g. {"cosine_threshold":0.99,"max_skips":3}; {} disables')
    parser.add_argument("--max-batch-size", type=int, default=1,
                        help="LIBERO only: concurrent observations per inference call")
    parser.add_argument("--batch-wait-ms", type=float, default=5.0)
    parser.add_argument("--offline", action="store_true", help="Never download missing package files")
    args = parser.parse_args(argv)
    if args.benchmark == "libero":
        if args.config is None:
            args.config = ROOT / "configs/libero.yaml"
        if args.bundle == Path("weights/RoboTwin"):
            parser.error("LIBERO requires an explicit --bundle pointing to a complete local package")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from wam.config import load_config
    from wam.policies.libero import LiberoPolicy
    from wam.policies.robotwin import RobotwinPolicy
    from wam.serving import WebsocketPolicyServer

    cfg = load_config(args.config)
    bundle = resolve_bundle(args.bundle, offline=args.offline)
    options = {key: getattr(args, key) for key in
               ("config", "num_inference_steps", "seed", "step_cache")
               if getattr(args, key) is not None}
    policy_cls = LiberoPolicy if args.benchmark == "libero" else RobotwinPolicy
    policy = policy_cls(bundle, device=args.device, **options)
    logging.info("Policy ready")
    WebsocketPolicyServer(
        policy, host=args.host, port=args.port,
        identity=inference_identity(bundle, cfg, options),
        max_batch_size=args.max_batch_size, batch_wait_ms=args.batch_wait_ms,
    ).serve_forever()


if __name__ == "__main__":
    main()
