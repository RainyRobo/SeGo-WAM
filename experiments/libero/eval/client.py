"""Isolated LIBERO simulator client. No model-code or training imports.

Runtime adaptation follows the validated LIBERO client. Quaternion
conversion is derived from robosuite (MIT); original simulator sources,
initial states and perturbation parameters are unchanged.
"""
import argparse
import importlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from types import ModuleType

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "packages/wam-client/src"))


def observation(obs, env):
    from robosuite.utils.camera_utils import get_real_depth_map
    cameras = {"image": "agentview", "wrist_image": "robot0_eye_in_hand"}
    images, depth = {}, {}
    for key, camera in cameras.items():
        images[key] = np.ascontiguousarray(obs[camera + "_image"][::-1, ::-1])
        raw = np.asarray(obs[camera + "_depth"], dtype=np.float32).squeeze()
        metric = np.asarray(get_real_depth_map(env.sim, np.clip(raw, 0, 1)))
        mm = np.clip(metric * 1000, 0, 65535).astype(np.uint16)
        depth[key] = np.ascontiguousarray(mm[::-1, ::-1]).astype(np.float32) / 1000
    quat = np.asarray(obs["robot0_eef_quat"]).copy()
    quat[3] = np.clip(quat[3], -1, 1)
    den = np.sqrt(1 - quat[3] * quat[3])
    axis = np.zeros(3) if math.isclose(den, 0.0) else quat[:3] * 2 * math.acos(quat[3]) / den
    state = np.concatenate((obs["robot0_eef_pos"], axis, obs["robot0_gripper_qpos"])).astype(np.float32)
    return {"images": images, "depth": depth, "state": state}


class TrustedStates:
    def __init__(self, torch):
        self._torch = torch

    def __getattr__(self, key):
        return getattr(self._torch, key)

    def load(self, *args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return self._torch.load(*args, **kwargs)


def motion_blur(image, severity=1):
    from io import BytesIO
    import cv2
    wrapper = importlib.import_module("libero.libero.envs.env_wrapper")
    radius, sigma = ((5, 2), (8, 3), (10, 4), (12, 5), (15, 6),
                     (18, 8), (20, 10), (25, 12), (30, 15), (35, 20))[severity - 1]
    stream = BytesIO()
    image.save(stream, format="PNG")
    with wrapper.MotionImage(blob=stream.getvalue()) as blurred:
        blurred.motion_blur(radius=radius, sigma=sigma, angle=np.random.uniform(-45, 45))
        blob = blurred.make_blob(format="PNG")
    decoded = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise RuntimeError("Invalid ImageMagick PNG")
    if decoded.ndim == 2:
        decoded = np.repeat(decoded[..., None], 3, axis=-1)
    else:
        decoded = decoded[..., :3][..., [2, 1, 0]]
    return np.clip(decoded, 0, 255)


def prepare_runtime(root, config, benchmark):
    package = root / "libero/libero"
    config.mkdir(parents=True, exist_ok=True)
    entries = {"benchmark_root": package, "bddl_files": package / "bddl_files",
               "init_states": package / "init_files", "datasets": root / "datasets",
               "assets": (package / "assets").resolve()}
    text = "".join(f"{key}: {json.dumps(str(value))}\n" for key, value in entries.items())
    path = config / "config.yaml"
    if path.exists() and path.read_text() != text:
        raise ValueError("Simulator config identity changed")
    path.write_text(text)
    os.environ["LIBERO_CONFIG_PATH"] = str(config)
    module = ModuleType("libero")
    module.__path__ = [str(root / "libero")]
    module.__package__ = "libero"
    sys.modules["libero"] = module
    suites = importlib.import_module("libero.libero.benchmark")
    suites.torch = TrustedStates(suites.torch)
    if benchmark == "libero_plus":
        wrapper = importlib.import_module("libero.libero.envs.env_wrapper")
        wrapper.motion_blur = motion_blur
    return suites


def make_env(task, seed):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.errors import RandomizationError
    for attempt in range(3):
        try:
            env = OffScreenRenderEnv(
                bddl_file_name=str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file),
                camera_heights=256, camera_widths=256, camera_depths=True,
            )
            env.seed(seed)
            return env
        except RandomizationError:
            if attempt == 2:
                raise


def run_episode(env, initial, prompt, policy, args, limit):
    env.reset()
    obs = env.set_init_state(initial)
    policy.reset()
    pending, done, t, calls = [], False, 0, 0
    while t < limit + args.settle:
        if t < args.settle:
            obs, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
            t += 1
            continue
        if not pending:
            actions = np.asarray(policy.infer({**observation(obs, env), "prompt": prompt})["actions"])
            if actions.shape != (32, 7) or not np.isfinite(actions).all():
                raise ValueError("Invalid actions")
            pending = actions[:args.replan].tolist()
            calls += 1
        obs, _, done, _ = env.step(pending.pop(0))
        if done:
            break
        t += 1
    return {"success": bool(done), "policy_steps": max(t - args.settle + int(done), 0),
            "num_inferences": calls}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--benchmark", choices=("libero", "libero_plus"), required=True)
    parser.add_argument("--server", required=True)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--task-ids", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, required=True)
    parser.add_argument("--render-gpu", type=int, required=True)
    parser.add_argument("--trials", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--settle", type=int, default=30)
    parser.add_argument("--replan", type=int, required=True)
    args = parser.parse_args()
    os.environ.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
                      MUJOCO_EGL_DEVICE_ID=str(args.render_gpu), CUDA_VISIBLE_DEVICES=str(args.render_gpu))
    benchmark = prepare_runtime(args.root.resolve(), args.config_dir.resolve(), args.benchmark)
    suite = benchmark.get_benchmark_dict()[args.suite]()
    from wam_client import WebsocketClientPolicy
    with WebsocketClientPolicy(args.server, connect_timeout_s=600) as policy:
        meta = policy.get_server_metadata()
        if meta.get("env") != "libero" or meta.get("state_dim") != 8 or meta.get("action_dim") != 7:
            raise ValueError("Server does not implement LIBERO")
        for task_id in map(int, args.task_ids.split(",")):
            path = args.output / args.suite / f"task_{task_id:04d}.json"
            if path.exists():
                continue
            task = suite.get_task(task_id)
            states = suite.get_task_init_states(task_id)
            random.seed(args.seed)
            np.random.seed(args.seed)
            env = make_env(task, args.seed)
            started = time.time()
            try:
                trials = [{"trial": trial, **run_episode(
                    env, states[trial % len(states)], task.language, policy, args,
                    700 if args.suite == "libero_10" else 600)} for trial in range(args.trials)]
            finally:
                env.close()
            result = {"suite": args.suite, "task_id": task_id, "task_name": task.name,
                      "successes": sum(t["success"] for t in trials), "num_trials": len(trials),
                      "trials": trials, "server_metadata": meta,
                      "duration_s": time.time() - started,
                      "protocol": {"trials": args.trials, "seed": args.seed,
                                   "settle": args.settle, "replan": args.replan}}
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(result, indent=2))
            os.replace(temporary, path)
            print(f"[RESULT] {args.suite}/{task_id} {result['successes']}/{len(trials)}", flush=True)


if __name__ == "__main__":
    main()
