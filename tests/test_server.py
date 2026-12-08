import base64
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from geo_rlm.episode import Episode

TASK = {
    "task_id": "train-0000", "lat": 48.88, "lon": 2.24, "country": "FR", "cell": "48_2",
    "start": "bbbbbbbbbbbb", "seq": ["aaaaaaaaaaaa", "bbbbbbbbbbbb", "cccccccccccc"],
    "start_idx": 1, "heading0": 100.0, "headings": [90.0, 100.0, 110.0],
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    (tmp_path / "panos").mkdir()
    (tmp_path / "tasks").mkdir()
    for i, lid in enumerate(TASK["seq"]):
        Image.fromarray(np.full((128, 256, 3), 50 * (i + 1), dtype=np.uint8)).save(tmp_path / "panos" / f"{lid}.jpg")
    (tmp_path / "tasks" / "train.jsonl").write_text(json.dumps(TASK) + "\n")
    (tmp_path / "tasks" / "eval.jsonl").write_text("")
    monkeypatch.setenv("GEO_RLM_CACHE", str(tmp_path))
    from server import app as app_mod
    from server import env as env_mod

    env_mod.reset_registry()
    return TestClient(app_mod.build_app()), tmp_path


def img(b64):
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def test_health(client):
    c, _ = client
    assert c.get("/health").status_code == 200


def test_http_reset_then_step_by_episode_id(client):
    c, _ = client
    r = c.post("/reset", json={"split": "train", "task_id": "train-0000", "episode_id": "ep1"}).json()
    obs = r["observation"]
    assert obs["actions_left"] == 12 and img(obs["image_b64"]).size == (448, 448)
    r = c.post("/step", json={"action": {"op": "look", "args": {"heading": 90}, "episode_id": "ep1"}}).json()
    assert r["observation"]["actions_left"] == 11 and r["observation"]["view_id"] == 1


def test_free_view_op(client):
    c, _ = client
    c.post("/reset", json={"split": "train", "task_id": "train-0000", "episode_id": "ep2"})
    r = c.post("/step", json={"action": {"op": "view", "args": {"view_id": 0}, "episode_id": "ep2"}}).json()
    assert r["observation"]["actions_left"] == 12 and r["observation"]["image_b64"]


def test_result_endpoint_and_reward_parity(client):
    c, cache = client
    c.post("/reset", json={"split": "train", "task_id": "train-0000", "episode_id": "ep3"})
    for op, args in [("look", {"heading": 45}), ("move", {"direction": "forward"}), ("pin", {"lat": 1, "lon": 2}),
                     ("guess", {"lat": 40.0, "lon": 3.0})]:
        last = c.post("/step", json={"action": {"op": op, "args": args, "episode_id": "ep3"}}).json()
    direct = Episode(TASK, cache)
    direct.look(45); direct.move("forward"); direct.pin(1, 2)
    expected = direct.guess(40.0, 3.0)["reward"]
    assert last["done"] and last["reward"] == pytest.approx(expected)
    res = c.get("/episodes/ep3").json()
    assert res["done"] and res["reward"] == pytest.approx(expected)
    assert res["actions"] == ["look", "move", "pin"]
    assert res["distance_km"] > 0


def test_websocket_session(client):
    c, _ = client
    with c.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "reset", "data": {"split": "train", "task_id": "train-0000"}}))
        first = json.loads(ws.receive_text())["data"]
        assert first["observation"]["actions_left"] == 12
        ws.send_text(json.dumps({"type": "step", "data": {"op": "look", "args": {"heading": 10}}}))
        nxt = json.loads(ws.receive_text())["data"]
        assert nxt["observation"]["actions_left"] == 11


def test_reattach_existing_episode(client):
    c, _ = client
    c.post("/reset", json={"split": "train", "task_id": "train-0000", "episode_id": "ep4"})
    c.post("/step", json={"action": {"op": "look", "args": {"heading": 10}, "episode_id": "ep4"}})
    with c.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "reset", "data": {"episode_id": "ep4"}}))
        obs = json.loads(ws.receive_text())["data"]["observation"]
        assert obs["actions_left"] == 11


def test_bad_op_rejected_without_paths(client):
    c, cache = client
    r = c.post("/step", json={"action": {"op": "teleport", "args": {}, "episode_id": "x"}})
    assert 400 <= r.status_code < 500
    assert str(cache) not in r.text


def test_unknown_episode_no_leak(client):
    c, cache = client
    r = c.post("/step", json={"action": {"op": "look", "args": {"heading": 1}, "episode_id": "nope"}})
    body = r.text
    assert "Error" in body and str(cache) not in body and "Traceback" not in body


def test_reset_hides_truth(client):
    c, _ = client
    r = c.post("/reset", json={"split": "train", "task_id": "train-0000", "episode_id": "ep5"}).json()
    r["observation"].pop("image_b64")
    r = json.dumps(r)
    for secret in ("48.88", "2.24", "bbbbbbbbbbbb", "FR", "48_2"):
        assert secret not in r


def test_admin_key_blocks_agent_side_triangulation(client, monkeypatch):
    c, _ = client
    monkeypatch.setenv("GEO_RLM_ADMIN_KEY", "s3cret")
    # driver creates the episode with the key
    ok = c.post("/reset", json={"split": "train", "task_id": "train-0000", "episode_id": "drv", "admin_key": "s3cret"}).json()
    assert ok["observation"]["actions_left"] == 12
    # agent code (no key) cannot open fresh episodes on any task...
    r = c.post("/reset", json={"split": "train", "task_id": "train-0000", "episode_id": "mine"}).json()
    assert r["observation"]["text"].startswith("Error") and r["observation"]["image_b64"] is None
    with c.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "reset", "data": {"split": "train", "task_id": "train-0000"}}))
        assert json.loads(ws.receive_text())["data"]["observation"]["text"].startswith("Error")
    # ...cannot read the scorer view (task_id, distance)...
    assert c.get("/episodes/drv").status_code == 403
    assert c.get("/episodes/drv", headers={"X-Admin-Key": "s3cret"}).status_code == 200
    # ...and /state does not name the task
    with c.websocket_connect("/ws") as ws:
        ws.send_text(json.dumps({"type": "reset", "data": {"episode_id": "drv"}}))
        ws.receive_text()
        ws.send_text(json.dumps({"type": "state"}))
        assert "train-0000" not in ws.receive_text()
    # but can still reattach to and play its own episode
    step = c.post("/step", json={"action": {"op": "look", "args": {"heading": 5}, "episode_id": "drv"}}).json()
    assert step["observation"]["actions_left"] == 11


def test_place_and_map_ops_are_free(client):
    c, _ = client
    c.post("/reset", json={"split": "train", "task_id": "train-0000", "episode_id": "ep9"})
    step = lambda op, args: c.post("/step", json={"action": {"op": op, "args": args, "episode_id": "ep9"}}).json()
    r = step("place", {"lat": 48.85, "lon": 2.35})
    assert "France" in r["observation"]["text"] and r["observation"]["actions_left"] == 12
    r = step("map", {"lat": 48.85, "lon": 2.35})
    assert r["observation"]["image_b64"] and r["observation"]["actions_left"] == 12


def test_admin_fails_closed_without_key_or_dev_flag(client, monkeypatch):
    c, _ = client
    monkeypatch.delenv("GEO_RLM_INSECURE_NO_ADMIN")
    r = c.post("/reset", json={"split": "train", "task_id": "train-0000", "episode_id": "x1"}).json()
    assert "admin key" in r["observation"]["text"]
    assert c.get("/episodes/x1").status_code == 403


def test_finished_episodes_free_frames_and_expire_sooner(client, monkeypatch):
    c, _ = client
    from server import env as env_mod
    c.post("/reset", json={"split": "train", "task_id": "train-0000", "episode_id": "m1"})
    c.post("/step", json={"action": {"op": "look", "args": {"heading": 10}, "episode_id": "m1"}})
    ep = env_mod.get_episode("m1")
    assert ep._panos
    c.post("/step", json={"action": {"op": "guess", "args": {"lat": 1, "lon": 2}, "episode_id": "m1"}})
    assert not ep._panos  # frames released once the round is over
    c.post("/reset", json={"split": "train", "task_id": "train-0000", "episode_id": "m2"})
    t = env_mod.time.time()
    monkeypatch.setattr(env_mod.time, "time", lambda: t + env_mod.DONE_TTL_S + 1)
    env_mod._put("m3", Episode(TASK, env_mod.cache_dir()))  # any put sweeps expired entries
    assert env_mod.get_episode("m1") is None and env_mod.get_episode("m2") is not None
