"""Evaluate all 50 RoboTwin tasks against SeGo-WAM WebSocket servers."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT, ROOT / "src", ROOT / "packages/wam-client/src"):
    sys.path.insert(0, str(path))

from experiments.robotwin.eval.protocol import PHASES, read_episodes, task_names
from experiments.robotwin.eval.results import create_run, read_result, save_result, summarize


def worker_servers(servers, num_workers):
    """One server per worker: a server holds one simulator session at a time.

    A single URL with N workers expands to N consecutive ports, so
    ``--server ws://host:8000 --num-workers 4`` uses ports 8000-8003.
    """
    if len(servers) == 1 and num_workers > 1:
        parts = urlsplit(servers[0])
        if parts.port is None:
            raise ValueError("--server needs an explicit port when --num-workers > 1")
        return [urlunsplit(parts._replace(netloc=f"{parts.hostname}:{parts.port + rank}"))
                for rank in range(num_workers)]
    if len(servers) != num_workers:
        raise ValueError("Pass one server URL, or exactly one URL per worker")
    return list(servers)


def pending_jobs(output, tasks, phases, episodes):
    jobs = []
    for task in tasks:
        for phase in phases:
            entries = read_episodes(task, phase)
            if any(read_result(output, task, phase, index, entry["seed"]) is None
                   for index, entry in enumerate(entries[:episodes])):
                jobs.append((task, phase))
    return jobs


def run_job(command, cwd, log, env, progress, timeout, poll=10):
    """Run one simulator process; return its exit code, or None if it stalled.

    RoboTwin episodes are bounded by their step limit, but a simulator that
    hangs inside rendering never advances a step. If no episode completes for
    ``timeout`` seconds, the process group is killed.
    """
    with log.open("a") as handle:
        process = subprocess.Popen(command, cwd=cwd, stdout=handle, stderr=subprocess.STDOUT,
                                   env=env, start_new_session=True)
        done, last = progress(), time.monotonic()
        while process.poll() is None:
            time.sleep(poll)
            current = progress()
            if current != done:
                done, last = current, time.monotonic()
            elif time.monotonic() - last > timeout:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                return None
        return process.returncode


def record_stalled_episode(output, task, phase, episodes, timeout):
    """Save the first unfinished episode as a failure caused by a stalled simulator."""
    for index, entry in enumerate(read_episodes(task, phase)[:episodes]):
        if read_result(output, task, phase, index, entry["seed"]) is None:
            path = output / "instructions" / task / f"{phase}.json"
            instruction = json.loads(path.read_text())[index]["instruction"] if path.is_file() else None
            save_result(output, task, phase, {
                "episode": index, "seed": entry["seed"], "instruction": instruction,
                "success": False, "termination": "simulator_error", "action_steps": None,
                "error": f"timeout: no episode finished within {timeout:.0f} s"})
            return index
    return None


def run_workers(jobs, servers, gpus, robotwin, output, episodes, episode_timeout=1800):
    """Workers take task/phase jobs from one queue; a failure stops new jobs."""
    todo = queue.Queue()
    for job in jobs:
        todo.put(job)
    failed = threading.Event()
    lock = threading.Lock()

    def worker(rank):
        env = dict(os.environ)
        if gpus:
            env["CUDA_VISIBLE_DEVICES"] = gpus[rank % len(gpus)]
        while not failed.is_set():
            try:
                task, phase = todo.get_nowait()
            except queue.Empty:
                return
            command = [sys.executable, str(Path(__file__).with_name("manifest_simulator.py")),
                       "--robotwin-root", str(robotwin), "--server", servers[rank],
                       "--output", str(output), "--task", task, "--phase", phase,
                       "--episodes", str(episodes)]
            log = output / "runtime" / f"{task}_{phase}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            directory = output / "episodes" / task / phase
            progress = lambda: len(list(directory.glob("*.json"))) if directory.is_dir() else 0
            print(f"[worker {rank}] {task}/{phase} (log: {log})", flush=True)
            while True:
                code = run_job(command, robotwin, log, env, progress, episode_timeout)
                if code is not None:
                    break
                index = record_stalled_episode(output, task, phase, episodes, episode_timeout)
                print(f"[worker {rank}] {task}/{phase} episode {index} stalled; recorded as failed",
                      file=sys.stderr, flush=True)
            if code:
                failed.set()
                print(f"[worker {rank}] {task}/{phase} failed. Details: {log}", file=sys.stderr, flush=True)
                return
            with lock:
                summary = summarize(output)
            print(f"Completed {summary['completed']}/{summary['expected']} episodes", flush=True)

    with ThreadPoolExecutor(max_workers=len(servers)) as pool:
        list(pool.map(worker, range(len(servers))))
    if failed.is_set():
        raise SystemExit("A worker failed. Fix the error, then rerun with --resume.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, nargs="+", metavar="URL",
                        help="ws://model-host:8000, or one URL per worker")
    parser.add_argument("--num-workers", type=int, default=None,
                        help="Parallel simulator workers, one policy server each (default: number of URLs)")
    parser.add_argument("--gpus", type=lambda value: value.split(","), default=None,
                        help="Comma-separated GPUs for simulator workers, assigned round-robin")
    parser.add_argument("--robotwin-root", type=Path,
                        default=os.environ.get("ROBOTWIN_ROOT", ROOT / "third_party/RoboTwin"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", metavar="TASK", default=None,
                        help="Task names (default: all 50 tasks)")
    parser.add_argument("--phase", choices=["both", *PHASES], default="both")
    parser.add_argument("--episodes", type=int, default=100,
                        help="First N fixed episodes per task/phase (default: 100)")
    parser.add_argument("--episode-timeout", type=float, default=1800, metavar="SECONDS",
                        help="Record an episode as failed if the simulator finishes no episode for this long")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    robotwin = args.robotwin_root.expanduser().resolve()
    if not (robotwin / "envs/_base_task.py").is_file():
        parser.error(f"No RoboTwin checkout at {robotwin}; run bash scripts/setup_robotwin.sh")
    if not 1 <= args.episodes <= 100:
        parser.error("--episodes must be in 1..100")
    num_workers = args.num_workers or len(args.server)
    try:
        servers = worker_servers(args.server, num_workers)
    except ValueError as exc:
        parser.error(str(exc))
    tasks = sorted(set(args.tasks)) if args.tasks else task_names()
    unknown = sorted(set(tasks) - set(task_names()))
    if unknown:
        parser.error(f"Unknown task names: {', '.join(unknown)}")
    phases = list(PHASES) if args.phase == "both" else [args.phase]
    output = args.output.expanduser().resolve()
    create_run(output, tasks, phases, args.episodes, resume=args.resume)
    print(f"Evaluating {len(tasks)} tasks × {len(phases)} phases × {args.episodes} episodes "
          f"with {num_workers} worker(s) → {output}", flush=True)
    try:
        run_workers(pending_jobs(output, tasks, phases, args.episodes),
                    servers, args.gpus, robotwin, output, args.episodes, args.episode_timeout)
    finally:
        summary = summarize(output)
        print(f"Completed {summary['completed']}/{summary['expected']} episodes; "
              f"results: {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
