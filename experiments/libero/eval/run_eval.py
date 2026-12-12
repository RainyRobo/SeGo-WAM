"""Independent LIBERO / LIBERO+ policy servers and shared simulator queue."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import queue
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
sys.path.insert(0, str(ROOT / "src"))
from wam.utils.files import bundle_fingerprints, file_sha256, tree_sha256


def tasks(root, benchmark):
    if benchmark == "libero_plus":
        payload = json.loads((root / "libero/libero/benchmark/task_classification.json").read_text())
        return [{"suite": suite, "task_id": int(item["id"]) - 1, "name": item["name"],
                 "category": item["category"]} for suite in SUITES for item in payload[suite]]
    source = ast.parse((root / "libero/libero/benchmark/libero_suite_task_map.py").read_text())
    mapping = next(ast.literal_eval(node.value) for node in source.body
                   if isinstance(node, ast.Assign) and any(
                       isinstance(t, ast.Name) and t.id == "libero_task_map" for t in node.targets))
    return [{"suite": s, "task_id": i, "name": name, "category": "ordinary"}
            for s in SUITES for i, name in enumerate(mapping[s])]


def summarize(output, selected, trials, *, manifest=None):
    groups = {}
    protocol = ({key: manifest["protocol"][key] for key in ("trials", "seed", "settle", "replan")}
                if manifest is not None else None)
    for task in selected:
        path = output / task["suite"] / f"task_{task['task_id']:04d}.json"
        if not path.exists():
            continue
        value = json.loads(path.read_text())
        facts = value["trials"]
        if (value["suite"] != task["suite"] or value["task_id"] != task["task_id"]
                or value["task_name"] != task["name"] or value["num_trials"] != trials
                or len(facts) != trials or [t["trial"] for t in facts] != list(range(trials))
                or any(type(t["success"]) is not bool for t in facts)
                or sum(t["success"] for t in facts) != value["successes"]):
            raise ValueError(f"Invalid completed task: {path}")
        if protocol is not None:
            if ("step_cache" in manifest["protocol"] and
                    value["server_metadata"].get("step_cache") != manifest["protocol"]["step_cache"]):
                raise ValueError(f"Completed task cache settings differ: {path}")
            server = value["server_metadata"]["inference_identity"]
            if value["protocol"] != protocol or any(
                server[key] != manifest[key] for key in ("model_sha256", "statistics_sha256", "tokenizer_sha256")
            ):
                raise ValueError(f"Completed task identity differs: {path}")
        for group in ("overall", task["suite"], task["category"]):
            total = groups.setdefault(group, {"successes": 0, "trials": 0, "tasks_complete": 0})
            total["successes"] += value["successes"]
            total["trials"] += trials
            total["tasks_complete"] += 1
    for value in groups.values():
        value["success_rate"] = value["successes"] / value["trials"]
    groups.setdefault("overall", {"successes": 0, "trials": 0, "tasks_complete": 0, "success_rate": 0})
    groups["overall"]["tasks"] = len(selected)
    result = {"overall": groups["overall"], "by_suite": {s: groups[s] for s in SUITES if s in groups},
              "by_category": {c: groups[c] for c in dict.fromkeys(t["category"] for t in selected) if c in groups}}
    if result["by_category"]:
        result["overall"]["category_mean"] = sum(v["success_rate"] for v in result["by_category"].values()) / len(result["by_category"])
    (output / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["overall"]), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--benchmark", choices=("libero", "libero_plus"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--client-python", required=True,
                        help="Interpreter of the isolated simulator environment")
    parser.add_argument("--devices", default="0,1,2,3")
    parser.add_argument("--clients-per-server", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--base-port", type=int, default=24600)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--trials", type=int)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in
           (args.trials, args.max_tasks, args.clients_per_server, args.batch_size)):
        parser.error("Trials, maximum tasks, clients per server and batch size must be positive")
    args.bundle, args.root, args.output = (p.resolve() for p in (args.bundle, args.root, args.output))
    manifest = args.output / "manifest.json"
    selected = tasks(args.root, args.benchmark)
    if args.max_tasks is not None:
        selected = selected[:args.max_tasks]
    trials = args.trials or (50 if args.benchmark == "libero" else 1)
    seed = 42 if args.benchmark == "libero" else 10000
    replan = 10
    args.output.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        saved = json.loads(manifest.read_text())
        if (saved["benchmark"] != args.benchmark or saved["tasks"] != selected
                or saved["protocol"]["trials"] != trials):
            raise ValueError("Summary selection or protocol differs from manifest")
        summarize(args.output, selected, trials, manifest=saved)
        return
    from wam.config import as_dict, load_config
    inference = as_dict(load_config(ROOT / "configs/libero.yaml").inference)
    map_name = "task_classification.json" if args.benchmark == "libero_plus" else "libero_suite_task_map.py"
    identity = {"benchmark": args.benchmark, **bundle_fingerprints(args.bundle),
                "implementation_sha256": tree_sha256(ROOT, ["src/wam", "scripts", "experiments/libero/eval", "configs"]),
                "task_map_sha256": file_sha256(args.root / "libero/libero/benchmark" / map_name),
                "protocol": {"trials": trials, "seed": seed, "replan": replan, "settle": 30,
                             "max_steps": 600, "max_steps_long": 700, "server_seed": inference["seed"],
                             "step_cache": inference["step_cache"],
                             "batch_size": args.batch_size, "batch_wait_ms": 5},
                "tasks": selected}
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("Evaluation identity differs; use a new output directory")
    manifest.write_text(json.dumps(identity, indent=2))
    devices = [int(i) for i in args.devices.split(",")]
    jobs = queue.Queue()
    chunk = 1 if args.benchmark == "libero" else 10
    for suite in SUITES:
        missing = [t for t in selected if t["suite"] == suite and not (
            args.output / suite / f"task_{t['task_id']:04d}.json").exists()]
        for start in range(0, len(missing), chunk):
            jobs.put((suite, [t["task_id"] for t in missing[start:start + chunk]]))
    # Validate existing completed facts before scheduling or loading models.
    summarize(args.output, selected, trials, manifest=identity)
    processes, handles = [], []
    cancelled = False

    def stop(signum, frame):
        nonlocal cancelled
        cancelled = True
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)

    def start(command, log, env):
        log.parent.mkdir(parents=True, exist_ok=True)
        handle = log.open("a")
        process = subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        processes.append(process)
        handles.append(handle)
        return process

    def worker(slot):
        while not cancelled:
            try:
                suite, ids = jobs.get_nowait()
            except queue.Empty:
                return
            device = devices[slot % len(devices)]
            command = [args.client_python, str(Path(__file__).with_name("client.py")),
                       "--root", str(args.root), "--benchmark", args.benchmark,
                       "--server", f"ws://127.0.0.1:{args.base_port + slot % len(devices)}",
                       "--suite", suite, "--task-ids", ",".join(map(str, ids)),
                       "--output", str(args.output), "--config-dir", str(args.output / f"config_{slot}"),
                       "--render-gpu", str(device), "--trials", str(trials), "--seed", str(seed),
                       "--replan", str(replan)]
            process = start(command, args.output / "logs/clients" / f"{suite}_{ids[0]}_slot{slot}.log", dict(os.environ))
            if process.wait() != 0:
                raise RuntimeError(f"Client failed: {suite} {ids}; inspect logs")
            print(f"[done] {suite} {ids[0]}-{ids[-1]} remaining_chunks={jobs.qsize()}", flush=True)

    try:
        if not jobs.empty():
            for slot, device in enumerate(devices):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), HIP_VISIBLE_DEVICES=str(device),
                           PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
                start([sys.executable, str(ROOT / "scripts/serve_policy.py"), "--benchmark", "libero",
                       "--bundle", str(args.bundle), "--port", str(args.base_port + slot),
                       "--host", "127.0.0.1", "--max-batch-size", str(args.batch_size), "--offline"],
                      args.output / "logs" / f"server_gpu{device}.log", env)
            deadline = time.time() + 1800
            while True:
                if any(p.poll() is not None for p in processes):
                    raise RuntimeError("Policy server exited; inspect logs")
                ready = []
                for slot in range(len(devices)):
                    with socket.socket() as s:
                        s.settimeout(.5)
                        ready.append(s.connect_ex(("127.0.0.1", args.base_port + slot)) == 0)
                if all(ready):
                    break
                if time.time() > deadline:
                    raise TimeoutError("Policy server startup timed out")
                time.sleep(2)
            print("[servers] all ready", flush=True)
            with ThreadPoolExecutor(max_workers=len(devices) * args.clients_per_server) as pool:
                futures = [pool.submit(worker, slot) for slot in range(len(devices) * args.clients_per_server)]
                for future in as_completed(futures):
                    try:
                        future.result()
                    except BaseException:
                        cancelled = True
                        for p in processes:
                            if p.poll() is None:
                                os.killpg(p.pid, signal.SIGTERM)
                        raise
    finally:
        cancelled = True
        for p in processes:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
        for p in processes:
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
        for h in handles:
            h.close()
    result = summarize(args.output, selected, trials, manifest=identity)
    if result["overall"]["tasks_complete"] != len(selected):
        raise RuntimeError("Incomplete evaluation")


if __name__ == "__main__":
    main()
