"""Serve a SeGo-WAM RoboTwin inference bundle over WebSocket."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "packages/wam-client/src", ROOT / "scripts"):
    sys.path.insert(0, str(path))


def resolve_bundle(bundle):
    """Return a complete local bundle; download weights/RoboTwin{,-Full} if missing."""
    from download_assets import MODEL_PACKAGES, download_bundle, validate_bundle

    bundle = Path(bundle)
    try:
        return validate_bundle(bundle)
    except FileNotFoundError:
        model = next((name for name, package in MODEL_PACKAGES.items() if bundle == Path("weights") / package), None)
        if model is None:
            raise
        return download_bundle(bundle.parent, model=model)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("weights/RoboTwin"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--num-inference-steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--step-cache", type=json.loads, help='e.g. {"cosine_threshold":0.99,"max_skips":3}; {} disables')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from wam.policies.robotwin import RobotwinPolicy
    from wam.serving import WebsocketPolicyServer

    options = {key: getattr(args, key) for key in ("config", "num_inference_steps", "seed", "step_cache")}
    policy = RobotwinPolicy(resolve_bundle(args.bundle), device=args.device,
                            **{key: value for key, value in options.items() if value is not None})
    logging.info("Policy ready")
    WebsocketPolicyServer(policy, host=args.host, port=args.port).serve_forever()


if __name__ == "__main__":
    main()
