import json
import types

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

TASK = {
    "task_id": "eval-0000", "lat": 48.88, "lon": 2.24, "country": "FR", "cell": "48_2",
    "start": "bbbbbbbbbbbb", "seq": ["aaaaaaaaaaaa", "bbbbbbbbbbbb", "cccccccccccc"],
    "start_idx": 1, "heading0": 100.0, "headings": [90.0, 100.0, 110.0], "steps_m": [4.0, 5.0],
}


@pytest.fixture
def env(tmp_path, monkeypatch):
    (tmp_path / "panos").mkdir()
    (tmp_path / "tasks").mkdir()
    for i, lid in enumerate(TASK["seq"]):
        Image.fromarray(np.full((128, 256, 3), 50 * (i + 1), dtype=np.uint8)).save(tmp_path / "panos" / f"{lid}.jpg")
    (tmp_path / "tasks" / "eval.jsonl").write_text(json.dumps(TASK) + "\n")
    (tmp_path / "tasks" / "train.jsonl").write_text("")
    monkeypatch.setenv("GEO_RLM_CACHE", str(tmp_path))
    monkeypatch.setenv("GEO_RLM_ADMIN_KEY", "k")
    from server import app as app_mod
    from server import env as env_mod

    env_mod.reset_registry()
    return TestClient(app_mod.build_app())


def scripted_llm(script):
    """Fake chat endpoint: replies from `script` in order; records the requests it saw."""
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        msg = script[len(seen) - 1]
        return httpx.Response(200, json={"choices": [{"index": 0, "finish_reason": msg.pop("finish", "tool_calls"),
                                                      "message": {"role": "assistant", **msg}}]})
    return httpx.Client(base_url="http://llm/v1", transport=httpx.MockTransport(handler)), seen


def tc(name, **args):
    return {"content": None, "tool_calls": [{"id": f"c_{name}", "type": "function",
                                             "function": {"name": name, "arguments": json.dumps(args)}}]}


def test_toolcall_episode_end_to_end(env):
    from eval.run_toolcall import run_episode

    llm, seen = scripted_llm([tc("look", heading=0), {"content": "thinking", "finish": "stop"},
                              tc("guess", lat=48.9, lon=2.3)])
    args = types.SimpleNamespace(arm="tool-base", split="eval", model="m", template_kwargs=True)
    rec = run_episode(TASK, 0, args, env, llm, {"X-Admin-Key": "k"})
    assert rec["guessed"] and rec["actions"] == ["look"] and rec["nudges"] == 1
    assert rec["reward"] > 0.9 and rec["model_calls"] == 3
    assert [f["finish_reason"] for f in rec["finish"]] == ["tool_calls", "stop", "tool_calls"]
    # the model saw the opening view and the new view as images
    second = json.dumps(seen[1]["messages"])
    assert second.count("image_url") >= 2
    # nothing in what the model saw names the answer
    for body in seen:
        text = json.dumps(body["messages"])
        assert "48.88" not in text and "bbbbbbbbbbbb" not in text


def test_toolcall_uses_shared_sampling(env):
    # FineEnvs parity: temperature 1.0, thinking off, same token budget in every arm.
    from eval.common import MAX_TOKENS, SAMPLING
    from eval.run_toolcall import run_episode

    llm, seen = scripted_llm([tc("guess", lat=48.9, lon=2.3)])
    args = types.SimpleNamespace(arm="tool-base", split="eval", model="m", template_kwargs=True)
    run_episode(TASK, 0, args, env, llm, {"X-Admin-Key": "k"})
    body = seen[0]
    assert body["temperature"] == SAMPLING["temperature"] == 1.0
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["max_tokens"] == MAX_TOKENS == 4096


def test_toolcall_can_drop_template_kwargs_for_api_providers(env):
    from eval.run_toolcall import run_episode

    llm, seen = scripted_llm([tc("guess", lat=48.9, lon=2.3)])
    args = types.SimpleNamespace(arm="tool-base", split="eval", model="m", template_kwargs=False)
    run_episode(TASK, 0, args, env, llm, {"X-Admin-Key": "k"})
    assert "chat_template_kwargs" not in seen[0]
