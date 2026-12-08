"""Training taskset (verifiers v1). Run with the training venv:

    .venv-train/Scripts/python -m pytest tests_train
"""

import asyncio
import json
import types

import httpx
import numpy as np
import pytest
from PIL import Image

from geo_rlm.reward import action_cost, final_reward

TASK = {
    "task_id": "train-00007", "lat": 48.88, "lon": 2.24, "country": "FR", "cell": "48_2",
    "start": "bbbbbbbbbbbb", "seq": ["aaaaaaaaaaaa", "bbbbbbbbbbbb", "cccccccccccc"],
    "start_idx": 1, "heading0": 100.0, "headings": [90.0, 100.0, 110.0], "steps_m": [4.0, 5.0],
}


@pytest.fixture
def cache(tmp_path):
    (tmp_path / "panos").mkdir()
    (tmp_path / "tasks").mkdir()
    for i, lid in enumerate(TASK["seq"]):
        Image.fromarray(np.full((128, 256, 3), 40 * (i + 1), dtype=np.uint8)).save(tmp_path / "panos" / f"{lid}.jpg")
    (tmp_path / "tasks" / "train.jsonl").write_text(json.dumps(TASK) + "\n")
    (tmp_path / "admin_key").write_text("sekret\n")
    return tmp_path


class FakeEnv:
    """Stands in for the env server: records calls, serves /reset, /episodes, /step(view)."""

    def __init__(self, done=True, distance=500.0, actions=("look", "look")):
        self.calls, self.done, self.distance, self.actions = [], done, distance, list(actions)

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        self.calls.append((request.method, request.url.path, dict(request.headers), body))
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/reset":
            return httpx.Response(200, json={"observation": {"text": "ok"}})
        if request.url.path.startswith("/episodes/"):
            cost = action_cost(self.actions)
            reward = final_reward(self.distance, cost) if self.done else None
            return httpx.Response(200, json={"done": self.done, "reward": reward, "distance_km": self.distance,
                                             "actions": self.actions, "cost": cost})
        return httpx.Response(404)


def make(cache, env, **over):
    from geo_rlm_taskset import GeoRlmTaskset, GeoRlmTasksetConfig

    cfg = GeoRlmTasksetConfig(cache_dir=str(cache), split="train", env_url="http://env:8000",
                              admin_key_file=str(cache / "admin_key"), **over)
    from geo_rlm_taskset import GeoRlmTask
    GeoRlmTask.transport = httpx.MockTransport(env.handler)
    return GeoRlmTaskset(cfg)


def trace():
    return types.SimpleNamespace(id="t1", info={})


def run(coro):
    return asyncio.run(coro)


def test_load_builds_prompt_with_opening_view_and_no_truth(cache):
    ts = make(cache, FakeEnv())
    tasks = list(ts.load())
    assert len(tasks) == 1
    data = tasks[0].data
    parts = data.prompt[0].content
    assert any(getattr(p, "type", "") == "image_url" and p.image_url.url.startswith("data:image/") for p in parts)
    # nothing about the answer anywhere in the task's data; the prompt carries no ids either
    text = json.dumps(data.model_dump(mode="json"))
    assert "48.88" not in text and "2.24" not in text and "bbbbbbbbbbbb" not in text
    assert "train-00007" not in json.dumps([m.model_dump(mode="json") for m in data.prompt])
    assert "sekret" not in text  # the key file's path only, never the key
    assert data.agent_user is None  # sealed runtime: each rollout leases its own user
    assert data.network.allow == ["*"]  # sealed runtime: the container itself has no network


def test_network_allowlist_for_enforcing_runtimes(cache):
    ts = make(cache, FakeEnv(), network_allow=["env:8000"])
    assert next(iter(ts.load())).data.network.allow == ["env:8000"]


def test_episode_per_rollout_and_admin_key_stays_host_side(cache):
    env = FakeEnv()
    ts = make(cache, env)
    task = next(iter(ts.load()))

    async def one():
        renv = task.runtime_env()
        t = trace()
        await task.setup(t, None)
        return renv, t

    async def both():
        return await asyncio.gather(one(), one())

    (env1, t1), (env2, t2) = run(both())
    assert env1["GEO_RLM_URL"] == "http://env:8000"
    assert env1["GEO_RLM_EPISODE"] != env2["GEO_RLM_EPISODE"]  # concurrent rollouts, own episodes
    assert t1.info["geo_episode"] == env1["GEO_RLM_EPISODE"] and t2.info["geo_episode"] == env2["GEO_RLM_EPISODE"]
    assert "sekret" not in json.dumps(env1)
    resets = [c for c in env.calls if c[1] == "/reset"]
    assert len(resets) == 2 and all(c[3]["admin_key"] == "sekret" and c[3]["split"] == "train" for c in resets)
    assert {c[3]["episode_id"] for c in resets} == {env1["GEO_RLM_EPISODE"], env2["GEO_RLM_EPISODE"]}


def test_reward_recomputed_through_pinned_curve(cache):
    env = FakeEnv(distance=1234.0, actions=["look", "zoom", "move"])
    ts = make(cache, env)
    task = next(iter(ts.load()))
    t = trace()
    t.info["geo_episode"] = "e1"
    r = run(task.geo_reward(t))
    assert r == pytest.approx(final_reward(1234.0, action_cost(["look", "zoom", "move"])))
    m = run(task.geo_metrics(t))
    assert m["guessed"] == 1.0 and m["distance_km"] == 1234.0 and m["actions"] == 3.0
    ep = [c for c in env.calls if c[1] == "/episodes/e1"][0]
    assert ep[2]["x-admin-key"] == "sekret"


def test_no_guess_scores_zero(cache):
    env = FakeEnv(done=False)
    task = next(iter(make(cache, env).load()))
    t = trace()
    t.info["geo_episode"] = "e1"
    assert run(task.geo_reward(t)) == 0.0
    assert run(task.geo_metrics(t))["guessed"] == 0.0


def test_nudge_until_guess_at_most_twice(cache):
    env = FakeEnv(done=False)
    task = next(iter(make(cache, env).load()))
    t = trace()
    t.info["geo_episode"] = "e1"
    msgs = [run(task.nudge(t, None)) for _ in range(3)]
    assert msgs[0] and "geo.guess" in str(msgs[0]) and msgs[1] and msgs[2] is None
    env.done = True
    t2 = trace()
    t2.info["geo_episode"] = "e2"
    assert run(task.nudge(t2, None)) is None


def test_setup_refuses_when_env_unhealthy(cache):
    class Dead(FakeEnv):
        def handler(self, request):
            if request.url.path == "/health":
                return httpx.Response(503)
            return super().handler(request)
    ts = make(cache, Dead())
    task = next(iter(ts.load()))

    async def go():
        task.runtime_env()
        await task.setup(trace(), None)
    with pytest.raises(RuntimeError, match="unhealthy"):
        run(go())


def test_task_rebuilt_from_wire_data_still_scores(cache):
    # prime-rl may rebuild tasks from wire data in another process: no taskset back-reference
    from geo_rlm_taskset import GeoRlmTask
    from geo_rlm_taskset.taskset import GeoRlmTaskData
    env = FakeEnv(distance=800.0, actions=["look"])
    task = next(iter(make(cache, env).load()))
    clone = GeoRlmTask(GeoRlmTaskData.model_validate(task.data.model_dump(mode="json")))
    t = trace()
    t.info["geo_episode"] = "e9"
    assert run(clone.geo_reward(t)) == pytest.approx(final_reward(800.0, action_cost(["look"])))


def test_nudge_matches_eval_gate():
    """Training nudges with the same words the eval gate prints (one behaviour, two harnesses)."""
    import ast
    from pathlib import Path

    from geo_rlm_taskset.taskset import NUDGE

    src = Path(__file__).resolve().parents[1] / "skill" / "src" / "geo_rlm_skill" / "gate.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    gate = next(ast.literal_eval(n.value) for n in tree.body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "NUDGE")
    assert gate == NUDGE
