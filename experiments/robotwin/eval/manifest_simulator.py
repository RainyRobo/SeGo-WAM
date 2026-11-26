"""Run one fixed task/phase in an external RoboTwin environment.

Environment assembly follows RoboTwin's MIT-licensed eval_policy.py. The
simulator's source, assets, planning, camera and success functions stay external.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import sys
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT, ROOT / "packages/wam-client/src"):
    sys.path.insert(0, str(path))

from experiments.robotwin.eval.adapter import RobotwinAgent, SimulatorError
from experiments.robotwin.eval.protocol import (
    PHASES, RngDomain, choose_instruction, initialize_task_state,
    pin_clutter_bounds, read_episodes,
)
from experiments.robotwin.eval.results import atomic_json, read_result, save_result


def bootstrap_runtime(robotwin):
    """Initialize CUDA/cuRobo before importing SAPIEN, without touching files."""
    os.chdir(robotwin)
    for path in (robotwin, robotwin / "script", robotwin / "description/utils"):
        sys.path.insert(0, str(path))
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("RoboTwin requires its CUDA/SAPIEN/cuRobo runtime")
    torch.zeros(1, device="cuda")
    from curobo.wrap.reacher.motion_gen import MotionGen  # noqa: F401
    import warp
    if not hasattr(warp, "torch"):
        from types import SimpleNamespace
        warp.torch = SimpleNamespace(**{name: getattr(warp, name) for name in (
            "from_torch", "to_torch", "device_from_torch", "dtype_from_torch",
            "stream_from_torch", "dtype_to_torch", "device_to_torch") if hasattr(warp, name)})


def prepare_environment(robotwin, task, phase, output):
    import yaml

    def load(path):
        with Path(path).open() as handle:
            return yaml.safe_load(handle)

    config = robotwin / "task_config"
    args = load(config / f"{PHASES[phase]}.yml")
    embodiments = load(config / "_embodiment_config.yml")
    cameras = load(config / "_camera_config.yml")
    types = args["embodiment"]
    if types != ["aloha-agilex"]:
        raise ValueError("Fixed RoboTwin evaluation requires the aloha-agilex embodiment")
    robot_path = Path(embodiments[types[0]]["file_path"])
    if not robot_path.is_absolute():
        robot_path = robotwin / robot_path
    args.update(task_name=task, task_config=PHASES[phase], eval_mode=True,
                policy_name="sego_wam", dual_arm_embodied=True,
                left_robot_file=str(robot_path), right_robot_file=str(robot_path),
                left_embodiment_config=load(robot_path / "config.yml"),
                right_embodiment_config=load(robot_path / "config.yml"),
                head_camera_h=cameras[args["camera"]["head_camera_type"]]["h"],
                head_camera_w=cameras[args["camera"]["head_camera_type"]]["w"],
                save_path=str(output / "runtime"), eval_video_log=False)
    args.pop("eval_video_save_dir", None)
    args["data_type"]["depth"] = True
    module = importlib.import_module(f"envs.{task}")
    return getattr(module, task)(), args


def instructions_for(output, task, phase, entries, generator):
    path = output / "instructions" / task / f"{phase}.json"
    if path.exists():
        value = json.loads(path.read_text())
        if len(value) != len(entries) or any(row["seed"] != entry["seed"]
                                            for row, entry in zip(value, entries)):
            raise ValueError(f"Instruction cache does not match fixed episodes: {path}")
    else:
        value = [{"seed": entry["seed"],
                  "instruction": choose_instruction(generator, task, entry["seed"], entry["info"])}
                 for entry in entries]
        atomic_json(path, value)
    return [row["instruction"] for row in value]


def run_episodes(env, args, policy, output, task, phase, entries, instructions,
                 count, pin=pin_clutter_bounds, initialize=initialize_task_state):
    agent = RobotwinAgent(policy)
    facts = [read_result(output, task, phase, index, entry["seed"])
             for index, entry in enumerate(entries[:count])]
    completed = sum(row is not None for row in facts)
    successes = sum(row["success"] for row in facts if row is not None)
    progress = tqdm(total=count, initial=completed, desc=f"{task}/{phase}", unit="ep",
                    disable=not sys.stderr.isatty())
    for index, entry in enumerate(entries[:count]):
        if read_result(output, task, phase, index, entry["seed"]) is not None:
            continue
        domain = RngDomain(entry["seed"])
        error = None
        try:
            with domain.activate():
                pin(task, phase, index)
                env.setup_demo(now_ep_num=index, seed=entry["seed"], is_test=True, **args)
                initialize(task, env)
                env.set_instruction(instructions[index])
            agent.reset()
            failure = None
            try:
                while env.take_action_cnt < env.step_lim:
                    agent.step(env, domain)
                    if env.eval_success:
                        break
            except SimulatorError as exc:
                # A simulator failure during the rollout is deterministic for a
                # fixed seed and policy; record it as a failed episode.
                failure = str(exc)
                print(f"{task}/{phase} episode {index}: simulator error: {failure}", file=sys.stderr, flush=True)
            success = failure is None and bool(env.eval_success)
            value = {"episode": index, "seed": entry["seed"],
                     "instruction": instructions[index], "success": success,
                     "termination": ("simulator_error" if failure is not None
                                     else "success" if success else "step_limit"),
                     "action_steps": int(env.take_action_cnt)}
            if failure is not None:
                value["error"] = failure
        except BaseException as exc:
            error = exc
            raise
        finally:
            try:
                with domain.activate():
                    env.close_env(clear_cache=(index + 1) % args["clear_cache_freq"] == 0)
            except Exception:
                if error is None:
                    raise
                import traceback
                traceback.print_exc()
        # Exceptions leave the episode unfinished. Resume retries that exact
        # seed in a fresh task process, and retains completed failures too.
        save_result(output, task, phase, value)
        completed += 1
        successes += value["success"]
        progress.update(1)
        progress.set_postfix(success=f"{successes}/{completed}", refresh=False)
        if progress.disable and (completed % 10 == 0 or completed == count):
            print(f"{task}/{phase}: {completed}/{count}, success {successes}/{completed}", file=sys.stderr, flush=True)
        print(f"{task}/{phase} {index + 1}/{count}: {value['termination']}", flush=True)
    progress.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--server", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args(argv)
    robotwin, output = args.robotwin_root.resolve(), args.output.resolve()
    bootstrap_runtime(robotwin)
    from generate_episode_instructions import generate_episode_descriptions
    from wam_client import WebsocketClientPolicy

    entries = read_episodes(args.task, args.phase)
    instructions = instructions_for(output, args.task, args.phase, entries, generate_episode_descriptions)
    env, options = prepare_environment(robotwin, args.task, args.phase, output)
    with WebsocketClientPolicy(args.server, connect_timeout_s=300, request_timeout_s=300) as policy:
        run_episodes(env, options, policy, output, args.task, args.phase,
                     entries, instructions, args.episodes)


if __name__ == "__main__":
    main()
