"""Reward parity: a scripted rollout through the training taskset against the REAL env server
scores exactly what geo_rlm.Episode scores for the same actions (FineEnvs' test_reward_parity:
training reward and eval yardstick must be one curve)."""

import asyncio
import json
import socket
import threading
import time
import types

import httpx
import numpy as np
import pytest
import uvicorn
from PIL import Image

TASK = {
    "task_id": "train-00003", "lat": 48.88, "lon": 2.24, "country": "FR", "cell": "48_2",
    "start": "bbbbbbbbbbbb", "seq": ["aaaaaaaaaaaa", "bbbbbbbbbbbb", "cccccccccccc"],
    "start_idx": 1, "heading0": 100.0, "headings": [90.0, 100.0, 110.0], "steps_m": [12.0, 15.0],
}
SCRIPT = [("look", {"heading": 90}), ("zoom", {"fov": 40}), ("move", {"direction": "forward", "meters": 10}),
          ("pin", {"lat": 45.0, "lon": 5.0}), ("guess", {"lat": 47.5, "lon": 4.1})]


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    cache = tmp_path_factory.mktemp("cache")
    (cache / "panos").mkdir()
    (cache / "tasks").mkdir()
    for i, lid in enumerate(TASK["seq"]):
        Image.fromarray(np.full((128, 256, 3), 50 * (i + 1), dtype=np.uint8)).save(cache / "panos" / f"{lid}.jpg")
    (cache / "tasks" / "train.jsonl").write_text(json.dumps(TASK) + "\n")
    (cache / "tasks" / "eval.jsonl").write_text("")
    (cache / "admin_key").write_text("k-parity")
    import os
    os.environ["GEO_RLM_CACHE"] = str(cache)
    os.environ["GEO_RLM_ADMIN_KEY"] = "k-parity"
    from server import env as env_mod
    from server.app import build_app
    env_mod.reset_registry()
    port = free_port()
    srv = uvicorn.Server(uvicorn.Config(build_app(), host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=srv.run, daemon=True).start()
    for _ in range(200):
        if srv.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}", cache
    srv.should_exit = True


@pytest.mark.parametrize("script", [SCRIPT, SCRIPT[:2], SCRIPT[:3] + [("guess", {"lat": 999, "lon": 0})]])
def test_taskset_reward_equals_episode_reward(env, script):
    from geo_rlm.episode import Episode
    from geo_rlm_taskset import GeoRlmTask, GeoRlmTaskset, GeoRlmTasksetConfig

    url, cache = env
    GeoRlmTask.transport = None
    ts = GeoRlmTaskset(GeoRlmTasksetConfig(cache_dir=str(cache), split="train", env_url=url,
                                           admin_key_file=str(cache / "admin_key")))
    task = next(iter(ts.load()))
    trace = types.SimpleNamespace(id="p", info={})

    async def rollout():
        renv = task.runtime_env()
        await task.setup(trace, None)
        with httpx.Client(base_url=url, timeout=60) as c:  # the agent's skill calls, scripted
            for op, args in script:
                c.post("/step", json={"action": {"op": op, "args": args, "episode_id": renv["GEO_RLM_EPISODE"]}})
        return await task.geo_reward(trace), await task.geo_metrics(trace)

    reward, metrics = asyncio.run(rollout())
    direct = Episode(TASK, cache)
    direct.opening()
    for op, args in script:
        getattr(direct, op)(**args)
    assert reward == pytest.approx(direct.reward or 0.0, abs=1e-9)
    assert metrics["actions"] == len(direct.actions)
