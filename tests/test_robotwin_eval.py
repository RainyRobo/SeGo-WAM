"""CPU evidence for the public RoboTwin protocol, transport and report path."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import time
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "packages/wam-client/src"))

from experiments.robotwin.eval.adapter import policy_observation
from experiments.robotwin.eval.manifest_simulator import (
    instructions_for, prepare_environment, run_episodes,
)
from experiments.robotwin.eval.protocol import (
    CAMERAS, PROTOCOL, RngDomain, choose_instruction, initialize_task_state,
    pin_clutter_bounds, read_episodes, task_names,
)
from experiments.robotwin.eval.results import (
    create_run, read_result, save_result, summarize,
)
from experiments.robotwin.eval.run_eval import main as run_eval
from wam.serving import WebsocketPolicyServer
from wam_client import ActionChunkBroker, ServerError, WebsocketClientPolicy, msgpack_numpy


def native_observation():
    return {"observation": {name: {"rgb": np.full((4, 5, 3), 17, dtype=np.uint8),
                                   "depth": np.full((4, 5), 1234.5, dtype=np.float64),
                                   "intrinsic_cv": np.eye(3)} for name in CAMERAS},
            "joint_action": {"vector": np.arange(14, dtype=np.float32)}}


class FakePolicy:
    metadata = {"cameras": list(CAMERAS), "action_dim": 14, "state_dim": 14,
                "action_horizon": 32, "private_training_path": "private", "step": 9000}

    def __init__(self):
        self.calls = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def infer(self, observation):
        self.calls.append(observation)
        # Model-side draws must not change the simulator's episode stream.
        random.random()
        np.random.random()
        return {"actions": np.arange(32 * 14, dtype=np.float32).reshape(32, 14),
                "private_training_path": "private"}


class FakeEnv:
    def __init__(self, *, crazy=False, success=True):
        self.crazy_random_light = crazy
        self.succeeds = success
        self.observations = 0
        self.actions = []
        self.setups = []
        self.closed = []
        self.draws = []

    def setup_demo(self, now_ep_num, seed, **args):
        self.setups.append((now_ep_num, seed))
        self.take_action_cnt = 0
        self.step_lim = 33
        self.eval_success = False
        self.draws.append((random.random(), np.random.random()))

    def set_instruction(self, instruction):
        self.instruction = instruction

    def get_instruction(self):
        return self.instruction

    def get_obs(self):
        self.observations += 1
        self.draws.append((random.random(), np.random.random()))
        return native_observation()

    def take_action(self, action, action_type):
        assert action_type == "qpos"
        self.actions.append(action.copy())
        self.take_action_cnt += 1
        self.eval_success = self.succeeds and self.take_action_cnt == self.step_lim
        self.draws.append((random.random(), np.random.random()))

    def close_env(self, clear_cache=False):
        self.closed.append(clear_cache)


def test_fixed_bundle_complete_without_provenance():
    assert len(task_names()) == 50
    for task in task_names():
        for phase in ("clean", "random"):
            entries = read_episodes(task, phase)
            assert len(entries) == 100
            assert all(set(entry) == {"seed", "info"} for entry in entries)
            assert len({entry["seed"] for entry in entries}) == 100
    assert PROTOCOL["num_inference_steps"] == 10
    assert PROTOCOL["replan_steps"] == 32
    assert PROTOCOL["step_cache"] == {"cosine_threshold": 0.99, "max_skips": 3}


def test_instruction_uses_canonical_unseen_selection_and_preserves_rng():
    def generator(task, infos, limit):
        assert task == "adjust_bottle" and infos == [{"arm": "left"}] and limit == 100
        random.random()
        np.random.random()
        return [{"seen": ["seen"], "unseen": ["a", "b", "c"]}]

    before = random.getstate(), np.random.get_state()
    first = choose_instruction(generator, "adjust_bottle", 4300000, {"arm": "left"})
    assert first == choose_instruction(generator, "adjust_bottle", 4300000, {"arm": "left"})
    assert first in {"a", "b", "c"}
    assert random.getstate() == before[0]
    assert np.array_equal(np.random.get_state()[1], before[1][1])


def test_instruction_cache_reuses_text(tmp_path):
    entries = [{"seed": 4300000, "info": {}}]
    generator = lambda *args: [{"seen": ["x"], "unseen": ["fixed text"]}]
    assert instructions_for(tmp_path, "adjust_bottle", "clean", entries, generator) == ["fixed text"]
    def must_not_generate(*args):
        raise AssertionError("Cached instructions must be reused")
    assert instructions_for(tmp_path, "adjust_bottle", "clean", entries, must_not_generate) == ["fixed text"]


def test_rng_domain_continues_seeded_stream_and_restores_outer_state():
    python_expected = random.Random(42)
    numpy_expected = np.random.RandomState(42)
    before = random.getstate(), np.random.get_state()
    domain = RngDomain(42)
    for _ in range(3):
        with domain.activate():
            assert random.random() == python_expected.random()
            assert np.random.random() == numpy_expected.random_sample()
        assert random.getstate() == before[0]
        assert np.array_equal(np.random.get_state()[1], before[1][1])


def test_native_payload_preserves_depth_pixels_and_intrinsics():
    native = native_observation()
    value = policy_observation(native, "instruction")
    assert value["prompt"] == "instruction"
    assert value["state"].shape == (14,)
    for name in CAMERAS:
        assert value["images"][name] is native["observation"][name]["rgb"]
        assert value["depths_mm"][name] is native["observation"][name]["depth"]
        assert value["depths_mm"][name][0, 0] == 1234.5
        assert value["camera_intrinsics"][name] is native["observation"][name]["intrinsic_cv"]


def test_action_queue_replans_at_32_and_resets_policy():
    policy = FakePolicy()
    broker = ActionChunkBroker(policy)
    for index in range(33):
        assert broker.needs_observation() == (index in (0, 32))
        action = broker.infer({"prompt": str(index)})["actions"]
        np.testing.assert_array_equal(action, np.arange(14, dtype=np.float32) + (index % 32) * 14)
    assert len(policy.calls) == 2
    broker.reset()
    assert policy.resets == 1 and broker.needs_observation()


@pytest.mark.parametrize("actions", [np.zeros((0, 14)), np.zeros((14,)), np.full((32, 14), np.nan)])
def test_action_queue_rejects_empty_or_invalid_chunks(actions):
    broker = ActionChunkBroker(SimpleNamespace(infer=lambda obs: {"actions": actions}))
    with pytest.raises(ValueError, match="finite actions"):
        broker.infer({})


@pytest.mark.parametrize("crazy, observations", [(False, 2), (True, 33)])
def test_episode_cadence_and_resume_preserve_completed_failure(tmp_path, crazy, observations):
    env = FakeEnv(crazy=crazy, success=False)
    policy = FakePolicy()
    entries = [{"seed": 4300000, "info": {}}]
    run_episodes(env, {"clear_cache_freq": 5}, policy, tmp_path, "adjust_bottle", "clean",
                 entries, ["fixed instruction"], 1)
    assert env.observations == observations
    assert len(policy.calls) == 2 and policy.resets == 1
    assert len(env.actions) == 33 and env.closed == [False]
    result = read_result(tmp_path, "adjust_bottle", "clean", 0, 4300000)
    assert result["termination"] == "step_limit" and result["success"] is False
    run_episodes(env, {"clear_cache_freq": 5}, policy, tmp_path, "adjust_bottle", "clean",
                 entries, ["fixed instruction"], 1)
    assert len(env.setups) == 1 and policy.resets == 1


def test_setup_error_leaves_exact_episode_unfinished(tmp_path):
    # Scene setup failures are not episode outcomes; resume retries them.
    env = FakeEnv()
    original = env.setup_demo
    def fail(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("simulator failed")
    env.setup_demo = fail
    entries = [{"seed": 4300000, "info": {}}]
    with pytest.raises(RuntimeError, match="simulator failed"):
        run_episodes(env, {"clear_cache_freq": 5}, FakePolicy(), tmp_path,
                     "adjust_bottle", "clean", entries, ["instruction"], 1)
    assert env.closed == [False]
    assert read_result(tmp_path, "adjust_bottle", "clean", 0, 4300000) is None
    env.setup_demo = original
    run_episodes(env, {"clear_cache_freq": 5}, FakePolicy(), tmp_path,
                 "adjust_bottle", "clean", entries, ["instruction"], 1)
    assert env.setups == [(0, 4300000), (0, 4300000)]


def test_resuming_uses_original_index_for_clutter_and_cache_clearing(tmp_path):
    entries = read_episodes("adjust_bottle", "random")[:5]
    for index in range(4):
        save_result(tmp_path, "adjust_bottle", "random", {
            "episode": index, "seed": entries[index]["seed"], "success": False})
    env, calls = FakeEnv(), []
    run_episodes(env, {"clear_cache_freq": 5}, FakePolicy(), tmp_path, "adjust_bottle", "random",
                 entries, ["instruction"] * 5, 5, pin=lambda *args: calls.append(args))
    assert calls == [("adjust_bottle", "random", 4)]
    assert env.setups == [(4, entries[4]["seed"])] and env.closed == [True]


def test_partial_reports_use_completed_denominator_and_keep_failures(tmp_path):
    create_run(tmp_path, ["adjust_bottle"], ["clean", "random"], 2)
    for phase, success in (("clean", True), ("random", False)):
        seed = read_episodes("adjust_bottle", phase)[0]["seed"]
        save_result(tmp_path, "adjust_bottle", phase, {"episode": 0, "seed": seed, "success": success})
    value = summarize(tmp_path)
    assert value["completed"] == 2 and value["expected"] == 4
    assert value["successes"] == 1 and value["complete"] is False
    assert value["phases"]["clean"]["success_rate"] == 1
    assert value["phases"]["random"]["success_rate"] == 0
    assert value["benchmark_complete"] is False
    assert (tmp_path / "summary.csv").read_text().count("\n") == 3
    create_run(tmp_path, ["adjust_bottle"], ["clean", "random"], 2, resume=True)
    with pytest.raises(ValueError, match="original"):
        create_run(tmp_path, ["adjust_bottle"], ["clean"], 1, resume=True)


def test_complete_subset_is_not_full_benchmark(tmp_path):
    create_run(tmp_path, ["adjust_bottle"], ["clean"], 1)
    seed = read_episodes("adjust_bottle", "clean")[0]["seed"]
    save_result(tmp_path, "adjust_bottle", "clean", {"episode": 0, "seed": seed, "success": True})
    result = summarize(tmp_path)
    assert result["complete"] is True and result["benchmark_complete"] is False
    with pytest.raises(FileExistsError):
        create_run(tmp_path, ["adjust_bottle"], ["clean"], 1)


def test_full_report_requires_all_10000_facts(tmp_path, monkeypatch):
    from experiments.robotwin.eval import results
    create_run(tmp_path, task_names(), ["clean", "random"], 100)
    missing = {("turn_switch", "random", 99)}
    def fact(output, task, phase, index, seed):
        return None if (task, phase, index) in missing else {"success": index % 2 == 0}
    monkeypatch.setattr(results, "read_result", fact)
    value = summarize(tmp_path)
    assert value["completed"] == 9999 and value["benchmark_complete"] is False
    missing.clear()
    value = summarize(tmp_path)
    assert value["completed"] == value["expected"] == 10000
    assert value["benchmark_complete"] is True and value["successes"] == 5000
    assert value["phases"]["clean"]["success_rate"] == 0.5


@pytest.mark.parametrize("default_root", [False, True])
def test_run_entry_uses_independent_task_phase_workers_and_resume(tmp_path, monkeypatch, default_root):
    from experiments.robotwin.eval import run_eval as entry
    monkeypatch.delenv("ROBOTWIN_ROOT", raising=False)
    monkeypatch.setattr(entry, "ROOT", tmp_path)
    simulator = tmp_path / "third_party/RoboTwin" if default_root else tmp_path / "robotwin"
    (simulator / "envs").mkdir(parents=True)
    (simulator / "envs/_base_task.py").write_text("# external simulator marker\n")
    output, commands = tmp_path / "output", []
    def worker(command, cwd, log, env, progress, timeout):
        assert cwd == simulator
        commands.append(command)
        task = command[command.index("--task") + 1]
        phase = command[command.index("--phase") + 1]
        seed = read_episodes(task, phase)[0]["seed"]
        save_result(output, task, phase, {"episode": 0, "seed": seed, "success": False})
        return 0
    monkeypatch.setattr(entry, "run_job", worker)
    arguments = ["--server", "ws://localhost:8000", "--output", str(output),
                 "--tasks", "adjust_bottle", "--episodes", "1"]
    if not default_root:
        arguments += ["--robotwin-root", str(simulator)]
    run_eval(arguments)
    assert len(commands) == 2
    assert all(Path(command[1]).name == "manifest_simulator.py" for command in commands)
    run_eval(arguments + ["--resume"])
    assert len(commands) == 2
    assert summarize(output)["complete"] is True


def test_worker_failure_still_writes_partial_report(tmp_path, monkeypatch):
    from experiments.robotwin.eval import run_eval as entry
    simulator = tmp_path / "robotwin"
    (simulator / "envs").mkdir(parents=True)
    (simulator / "envs/_base_task.py").write_text("# simulator marker\n")
    monkeypatch.setattr(entry, "run_job", lambda *args: 1)
    output = tmp_path / "output"
    with pytest.raises(SystemExit, match="--resume"):
        run_eval(["--server", "ws://localhost:8000", "--robotwin-root", str(simulator),
                  "--output", str(output), "--tasks", "adjust_bottle", "--phase", "clean", "--episodes", "1"])
    assert json.loads((output / "summary.json").read_text())["completed"] == 0


def test_parallel_workers_use_one_server_and_gpu_each(tmp_path, monkeypatch):
    from experiments.robotwin.eval import run_eval as entry
    assert entry.worker_servers(["ws://host:8000"], 3) == [
        "ws://host:8000", "ws://host:8001", "ws://host:8002"]
    with pytest.raises(ValueError):
        entry.worker_servers(["ws://a:8000", "ws://b:8000"], 3)
    simulator = tmp_path / "robotwin"
    (simulator / "envs").mkdir(parents=True)
    (simulator / "envs/_base_task.py").write_text("# simulator marker\n")
    output, used = tmp_path / "output", set()
    def worker(command, cwd, log, env, progress, timeout):
        task = command[command.index("--task") + 1]
        phase = command[command.index("--phase") + 1]
        used.add((command[command.index("--server") + 1], env["CUDA_VISIBLE_DEVICES"]))
        seed = read_episodes(task, phase)[0]["seed"]
        save_result(output, task, phase, {"episode": 0, "seed": seed, "success": True})
        return 0
    monkeypatch.setattr(entry, "run_job", worker)
    run_eval(["--server", "ws://localhost:8000", "--num-workers", "2", "--gpus", "3,5",
              "--robotwin-root", str(simulator), "--output", str(output),
              "--tasks", "adjust_bottle", "beat_block_hammer", "click_bell", "--episodes", "1"])
    assert summarize(output)["complete"] is True
    assert used <= {("ws://localhost:8000", "3"), ("ws://localhost:8001", "5")}


def test_clutter_drift_uses_original_episode_independent_of_execution_order(monkeypatch):
    class BaseTask:
        def get_cluttered_table(self, count=10, xlim=[-0.59, 0.59], ylim=[-0.34, 0.34], zlim=[0.741]):
            pass
    monkeypatch.setitem(sys.modules, "envs._base_task", SimpleNamespace(Base_Task=BaseTask))
    for index in (9, 1, 0, 4):
        pin_clutter_bounds("dump_bin_bigbin", "random", index)
        defaults = BaseTask.get_cluttered_table.__defaults__
        assert defaults[1] == [-0.59 + index * 0.3, 0.59 + index * 0.3]
        assert defaults[2] == [-0.34, 0.34]


def test_initial_success_fields_derive_from_fresh_scene(monkeypatch):
    module_name = "test_robotwin_task"
    monkeypatch.setitem(sys.modules, module_name, SimpleNamespace(
        ArmTag=lambda tag: tag, get_face_prod=lambda *args: -1))
    Env = type("Env", (), {"__module__": module_name})
    env = Env()
    env.laptop = SimpleNamespace(get_pose=lambda: SimpleNamespace(q=[1, 0, 0, 0]))
    env.object = SimpleNamespace(get_pose=lambda: SimpleNamespace(p=[0.2, 0, 0.7]))
    initialize_task_state("open_laptop", env)
    assert env.arm_tag == "right"
    initialize_task_state("put_object_cabinet", env)
    assert env.arm_tag == "right" and env.origin_z == 0.7


def test_external_environment_assembly_enables_native_depth_without_writes(tmp_path, monkeypatch):
    import yaml
    config = tmp_path / "task_config"
    config.mkdir()
    robot = tmp_path / "assets/embodiments/aloha-agilex"
    robot.mkdir(parents=True)
    values = {"demo_clean.yml": {"embodiment": ["aloha-agilex"],
                                  "camera": {"head_camera_type": "D435"},
                                  "data_type": {"rgb": True, "depth": False}},
              "_embodiment_config.yml": {"aloha-agilex": {"file_path": "./assets/embodiments/aloha-agilex/"}},
              "_camera_config.yml": {"D435": {"h": 240, "w": 320}}}
    for name, value in values.items():
        (config / name).write_text(yaml.safe_dump(value))
    (robot / "config.yml").write_text("arm_joints_name: [[1], [2]]\n")
    original = (config / "demo_clean.yml").read_bytes()
    monkeypatch.setitem(sys.modules, "envs.adjust_bottle", SimpleNamespace(adjust_bottle=FakeEnv))
    env, args = prepare_environment(tmp_path, "adjust_bottle", "clean", tmp_path / "out")
    assert isinstance(env, FakeEnv) and args["eval_mode"] is True
    assert args["data_type"]["depth"] is True
    assert args["left_robot_file"] == str(robot) and args["head_camera_h"] == 240
    assert (config / "demo_clean.yml").read_bytes() == original


@pytest.fixture
def live_server():
    from websockets.asyncio.server import serve
    ready, stop = threading.Event(), threading.Event()
    state = {}
    policy = FakePolicy()
    def run():
        async def worker():
            server = WebsocketPolicyServer(policy, host="127.0.0.1", port=0)
            async with serve(server._handler, "127.0.0.1", 0, compression=None, max_size=None) as listener:
                state["port"] = listener.sockets[0].getsockname()[1]
                ready.set()
                while not stop.is_set():
                    await asyncio.sleep(0.01)
            server._executor.shutdown(wait=True)
        asyncio.run(worker())
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert ready.wait(5)
    yield policy, state["port"]
    stop.set()
    thread.join(timeout=5)
    assert not thread.is_alive()


def test_websocket_numpy_reset_ping_and_no_private_metadata(live_server):
    policy, port = live_server
    with WebsocketClientPolicy("127.0.0.1", port, connect_timeout_s=5, request_timeout_s=5) as client:
        assert set(client.get_server_metadata()) == {"cameras", "action_dim", "state_dim", "action_horizon"}
        client.reset()
        assert policy.resets == 1 and client.ping() == {"type": "pong"}
        payload = policy_observation(native_observation(), "test instruction")
        result = client.infer(payload)
        assert set(result) == {"actions"} and result["actions"].shape == (32, 14)
        for name in CAMERAS:
            np.testing.assert_array_equal(policy.calls[0]["depths_mm"][name], payload["depths_mm"][name])
        client._ws.send(b"\xc1")
        error = msgpack_numpy.unpackb(client._ws.recv(timeout=5))
        assert error["error"]["code"] == "obs_validation_error"
        assert client.ping() == {"type": "pong"}
        with pytest.raises(ServerError, match="unknown_message_type"):
            client.infer({"type": "invalid"})


def test_handshake_and_ping(live_server):
    _, port = live_server
    with WebsocketClientPolicy(f"ws://127.0.0.1:{port}", connect_timeout_s=5) as client:
        assert "inference_identity" not in client.get_server_metadata()
        assert client.ping() == {"type": "pong"}


def test_public_harness_and_transport_import_without_torch():
    code = "\n".join([
        "import sys",
        f"sys.path[:0] = {list(map(str, [ROOT, ROOT / 'src', ROOT / 'packages/wam-client/src']))!r}",
        "import wam_client",
        "import wam.serving",
        "import experiments.robotwin.eval.manifest_simulator",
        "assert 'torch' not in sys.modules",
    ])
    subprocess.run([sys.executable, "-c", code], check=True, cwd=ROOT)


def test_server_cli_uses_config_defaults_and_accepts_explicit_overrides(monkeypatch, tmp_path):
    calls = {}
    class Policy:
        def __init__(self, bundle, **kwargs):
            calls["bundle"], calls["policy"] = bundle, kwargs
    class Server:
        def __init__(self, policy, **kwargs):
            calls["server"] = kwargs
        def serve_forever(self):
            calls["started"] = True
    monkeypatch.setitem(sys.modules, "wam.policies.robotwin", SimpleNamespace(RobotwinPolicy=Policy))
    monkeypatch.setitem(sys.modules, "wam.serving", SimpleNamespace(WebsocketPolicyServer=Server))
    spec = importlib.util.spec_from_file_location("sego_serve_cli", ROOT / "scripts/serve_policy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import download_assets
    monkeypatch.setattr(download_assets, "validate_bundle", lambda path: path)
    import wam.config
    monkeypatch.setattr(wam.config, "load_config", lambda *args: {})
    (tmp_path / "model.safetensors").write_bytes(b"model")
    (tmp_path / "statistics.json").write_text("{}")
    (tmp_path / "tokenizer").mkdir()
    module.main(["--bundle", str(tmp_path), "--device", "cpu", "--port", "8050"])
    assert calls["policy"] == {"device": "cpu"}
    assert calls["server"]["port"] == 8050 and calls["started"] is True
    assert len(calls["server"]["identity"]["model_sha256"]) == 64
    module.main(["--bundle", str(tmp_path), "--config", str(tmp_path / "config.yaml"),
                 "--num-inference-steps", "10", "--seed", "42", "--step-cache", "{}"])
    assert calls["policy"] == {"device": "cuda", "config": tmp_path / "config.yaml",
                               "num_inference_steps": 10, "seed": 42, "step_cache": {}}


@pytest.mark.parametrize("package", ["missing", "partial", "present", "custom"])
@pytest.mark.parametrize("model,folder", [("robotwin-clean2random", "RoboTwin"),
                                          ("robotwin-full", "RoboTwin-Full")])
def test_server_downloads_only_missing_published_package(monkeypatch, tmp_path, package, model, folder):
    monkeypatch.chdir(tmp_path)
    downloads, loaded = [], []
    tokenizer = ("special_tokens_map.json", "spiece.model", "tokenizer.json", "tokenizer_config.json")
    if package in ("partial", "present", "custom"):
        files = ["model.safetensors"]
        if package in ("present", "custom"):
            files += ["statistics.json", *(f"tokenizer/{name}" for name in tokenizer)]
        for name in files:
            path = tmp_path / ("custom" if package == "custom" else "weights") / folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"test")
    def download(output, revision="main", *, model):
        downloads.append(output)
        assert download_assets.MODEL_PACKAGES[model] == folder
        for name in ("model.safetensors", "statistics.json", *(f"tokenizer/{name}" for name in tokenizer)):
            path = output / folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"test")
        return output / folder
    class Policy:
        def __init__(self, bundle, **kwargs):
            loaded.append(bundle)
    class Server:
        def __init__(self, *args, **kwargs):
            pass
        def serve_forever(self):
            pass
    import download_assets
    monkeypatch.setattr(download_assets, "download_bundle", download)
    monkeypatch.setitem(sys.modules, "wam.policies.robotwin", SimpleNamespace(RobotwinPolicy=Policy))
    monkeypatch.setitem(sys.modules, "wam.serving", SimpleNamespace(WebsocketPolicyServer=Server))
    spec = importlib.util.spec_from_file_location("sego_serve_cli", ROOT / "scripts/serve_policy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import wam.config
    monkeypatch.setattr(wam.config, "load_config", lambda *args: {})
    selected = Path("custom" if package == "custom" else "weights") / folder
    module.main(["--bundle", str(selected)])
    assert downloads == ([Path("weights")] if package in ("missing", "partial") else [])
    assert loaded == [selected]


def test_transport_disables_keepalive_pings(monkeypatch):
    # A simulator stalled past the ping timeout must not lose its session.
    from wam.serving import websocket_policy_server as server_module
    seen = {}
    class Stop(Exception):
        pass
    def fake_serve(*args, **kwargs):
        seen["server"] = kwargs
        raise Stop
    monkeypatch.setattr(server_module, "serve", fake_serve)
    server = WebsocketPolicyServer(FakePolicy(), port=0)
    with pytest.raises(Stop):
        asyncio.run(server.serve())
    assert seen["server"]["ping_interval"] is None
    assert seen["server"]["max_size"] == 64 * 1024 * 1024
    import wam_client.websocket_client_policy as client_module
    monkeypatch.setattr(client_module.WebsocketClientPolicy, "_wait_for_server",
                        lambda self, timeout: (None, {}))
    client = client_module.WebsocketClientPolicy("127.0.0.1", 1)
    assert client._connect_kwargs["ping_interval"] is None


def test_simulator_error_is_a_failed_episode_and_policy_errors_still_stop(tmp_path):
    class DivergingEnv(FakeEnv):
        def take_action(self, action, action_type):
            if self.setups[-1][0] == 0 and self.take_action_cnt == 5:
                raise np.linalg.LinAlgError("Eigenvalues did not converge")
            super().take_action(action, action_type)
    entries = [{"seed": 4300000, "info": {}}, {"seed": 4300001, "info": {}}]
    run_episodes(DivergingEnv(), {"clear_cache_freq": 5}, FakePolicy(), tmp_path, "adjust_bottle",
                 "clean", entries, ["a", "b"], 2)
    first = read_result(tmp_path, "adjust_bottle", "clean", 0, 4300000)
    assert first["success"] is False and first["termination"] == "simulator_error"
    assert "LinAlgError" in first["error"]
    assert read_result(tmp_path, "adjust_bottle", "clean", 1, 4300001)["success"] is True
    from experiments.robotwin.eval.results import create_run
    create_run(tmp_path / "run", ["adjust_bottle"], ["clean"], 1)
    seed = read_episodes("adjust_bottle", "clean")[0]["seed"]
    save_result(tmp_path / "run", "adjust_bottle", "clean", {**first, "seed": seed})
    phase = summarize(tmp_path / "run")["phases"]["clean"]
    assert phase["simulator_errors"] == 1 and phase["successes"] == 0 and phase["completed"] == 1
    class BrokenPolicy(FakePolicy):
        def infer(self, observation):
            raise ConnectionError("server gone")
    with pytest.raises(ConnectionError):
        run_episodes(FakeEnv(), {"clear_cache_freq": 5}, BrokenPolicy(), tmp_path / "other",
                     "adjust_bottle", "clean", entries[:1], ["a"], 1)
    assert read_result(tmp_path / "other", "adjust_bottle", "clean", 0, 4300000) is None


def test_stalled_simulator_is_killed_and_episode_recorded_as_failed(tmp_path, monkeypatch):
    from experiments.robotwin.eval import run_eval as entry
    log = tmp_path / "job.log"
    # A real process that never finishes an episode is killed after the timeout.
    hung = [sys.executable, "-c", "import time; time.sleep(60)"]
    started = time.monotonic()
    assert entry.run_job(hung, tmp_path, log, dict(os.environ), lambda: 0, 0.3, poll=0.05) is None
    assert time.monotonic() - started < 10
    assert entry.run_job([sys.executable, "-c", "pass"], tmp_path, log, dict(os.environ),
                         lambda: 0, 30, poll=0.05) == 0
    entries = read_episodes("adjust_bottle", "random")
    save_result(tmp_path, "adjust_bottle", "random",
                {"episode": 0, "seed": entries[0]["seed"], "success": True})
    assert entry.record_stalled_episode(tmp_path, "adjust_bottle", "random", 2, 1800) == 1
    stalled = read_result(tmp_path, "adjust_bottle", "random", 1, entries[1]["seed"])
    assert stalled["success"] is False and stalled["termination"] == "simulator_error"
    assert "timeout" in stalled["error"]
    # The worker restarts the job after a stall and continues with later episodes.
    calls = []
    def job(command, cwd, log, env, progress, timeout):
        calls.append(timeout)
        return None if len(calls) == 1 else 0
    monkeypatch.setattr(entry, "run_job", job)
    monkeypatch.setattr(entry, "summarize", lambda output: {"completed": 2, "expected": 2})
    entry.run_workers([("adjust_bottle", "random")], ["ws://x:1"], None, tmp_path, tmp_path / "out", 1, 5)
    assert calls == [5, 5]
    assert read_result(tmp_path / "out", "adjust_bottle", "random", 0, entries[0]["seed"])["termination"] == "simulator_error"


@pytest.mark.parametrize("dtype", ["O", "V8", "c16"])
def test_numpy_decoder_rejects_unsupported_wire_dtypes(dtype):
    import msgpack
    payload = {b"__ndarray__": True, b"dtype": dtype, b"shape": [1], b"data": b"0" * 16}
    with pytest.raises(ValueError, match="Unsupported dtype"):
        msgpack_numpy.unpackb(msgpack.packb(payload))


@pytest.mark.parametrize("shape,data", [([-1], b""), ([True], b"0"), ([2], b"0")])
def test_numpy_decoder_rejects_invalid_wire_shapes(shape, data):
    import msgpack
    payload = {b"__ndarray__": True, b"dtype": "u1", b"shape": shape, b"data": data}
    with pytest.raises(ValueError):
        msgpack_numpy.unpackb(msgpack.packb(payload))
