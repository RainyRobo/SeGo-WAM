"""Small per-episode result store and coverage-aware reports."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import tempfile

from .protocol import PROTOCOL, read_episodes, task_names


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as handle:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def episode_path(output, task, phase, episode):
    return Path(output) / "episodes" / task / phase / f"{episode:03d}.json"


def read_result(output, task, phase, episode, seed):
    path = episode_path(output, task, phase, episode)
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    if (value["episode"] != episode or value["seed"] != seed
            or type(value["success"]) is not bool):
        raise ValueError(f"Invalid episode result: {path}")
    return value


def save_result(output, task, phase, value):
    path = episode_path(output, task, phase, value["episode"])
    if path.exists():
        raise FileExistsError(f"Episode is already complete: {path}")
    atomic_json(path, value)


def create_run(output, tasks, phases, episodes, resume=False):
    output = Path(output)
    plan = {"tasks": tasks, "phases": phases, "episodes_per_task": episodes,
            "protocol": PROTOCOL}
    path = output / "run.json"
    if resume:
        if not path.is_file():
            raise FileNotFoundError(f"No run to resume at {output}")
        saved = json.loads(path.read_text())
        if any(saved.get(key) != value for key, value in plan.items()):
            raise ValueError("Resume must use the original tasks, phases, episode count and protocol.")
    else:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError("Choose an empty output directory or use --resume")
        atomic_json(path, plan)
    return plan


def summarize(output, *, write=True):
    output = Path(output)
    plan = json.loads((output / "run.json").read_text())
    count = plan["episodes_per_task"]
    rows = []
    for task in plan["tasks"]:
        for phase in plan["phases"]:
            entries = read_episodes(task, phase)
            facts = [value for index in range(count)
                     if (value := read_result(output, task, phase, index, entries[index]["seed"])) is not None]
            successes = sum(value["success"] for value in facts)
            rows.append({"task": task, "phase": phase, "completed": len(facts),
                         "expected": count, "successes": successes,
                         "simulator_errors": sum(value.get("termination") == "simulator_error" for value in facts),
                         "success_rate": successes / len(facts) if facts else None})
    completed = sum(row["completed"] for row in rows)
    expected = len(rows) * count
    complete = completed == expected
    full_scope = (sorted(plan["tasks"]) == task_names()
                  and sorted(plan["phases"]) == ["clean", "random"] and count == 100)
    phases = {}
    for phase in plan["phases"]:
        selected = [row for row in rows if row["phase"] == phase]
        done = sum(row["completed"] for row in selected)
        successes = sum(row["successes"] for row in selected)
        phases[phase] = {"completed": done, "expected": len(selected) * count,
                         "successes": successes,
                         "simulator_errors": sum(row["simulator_errors"] for row in selected),
                         "success_rate": successes / done if done else None}
    summary = {"completed": completed, "expected": expected,
               "successes": sum(row["successes"] for row in rows),
               "complete": complete, "benchmark_complete": complete and full_scope,
               "phases": phases, "tasks": rows, "protocol": plan["protocol"]}
    if write:
        atomic_json(output / "summary.json", summary)
        with (output / "summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["task", "phase", "completed", "expected",
                                                       "successes", "simulator_errors", "success_rate"])
            writer.writeheader()
            writer.writerows(rows)
    return summary
