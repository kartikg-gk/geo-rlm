import asyncio
import base64
import io
import json
import socket
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
import uvicorn
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skill" / "src"))

TASK = {
    "task_id": "train-0000", "lat": 48.88, "lon": 2.24, "country": "FR", "cell": "48_2",
    "start": "bbbbbbbbbbbb", "seq": ["aaaaaaaaaaaa", "bbbbbbbbbbbb", "cccccccccccc"],
    "start_idx": 1, "heading0": 100.0, "headings": [90.0, 100.0, 110.0],
}


class FakeRlm(types.ModuleType):
    """Stand-in for Prime Agent's kernel runtime: records emitted displays."""

    def __init__(self):
        super().__init__("rlm")
        self.emitted = []
        self.ended = 0

    async def end_turn(self):
        self.ended += 1

    def emit(self, payload):
        self.emitted.append(payload)

    async def host_request(self, method, *a, **k):
        return {"id": "fake", "input": ["text", "image"]}


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    cache = tmp_path_factory.mktemp("cache")
    (cache / "panos").mkdir()
    (cache / "tasks").mkdir()
    for i, lid in enumerate(TASK["seq"]):
        Image.fromarray(np.full((128, 256, 3), 50 * (i + 1), dtype=np.uint8)).save(cache / "panos" / f"{lid}.jpg")
    (cache / "tasks" / "train.jsonl").write_text(json.dumps(TASK) + "\n")
    (cache / "tasks" / "eval.jsonl").write_text("")
    import os

    os.environ["GEO_RLM_CACHE"] = str(cache)
    from server.app import build_app

    port = free_port()
    srv = uvicorn.Server(uvicorn.Config(build_app(), host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}", cache
    srv.should_exit = True


@pytest.fixture
def geo(server, monkeypatch):
    url, _ = server
    import httpx

    eid = f"ep-{time.time_ns()}"
    httpx.post(f"{url}/reset", json={"split": "train", "task_id": "train-0000", "episode_id": eid})
    fake = FakeRlm()
    monkeypatch.setitem(sys.modules, "rlm", fake)
    monkeypatch.setenv("GEO_RLM_URL", url)
    monkeypatch.setenv("GEO_RLM_EPISODE", eid)
    import geo_rlm_skill

    geo_rlm_skill._reset_local_state()
    return geo_rlm_skill, fake, url, eid


def run(coro):
    return asyncio.run(coro)


def test_budget_inside_loop(geo):
    g, _, _, _ = geo
    texts = [run(g.look(i * 20)).text for i in range(15)]
    assert "budget" in texts[12].lower()
    assert g.status()["actions_left"] == 0


def test_read_and_attach_are_free(geo, monkeypatch):
    g, fake, _, _ = geo
    monkeypatch.setenv("GEO_RLM_AUTO_ATTACH", "0")
    v = run(g.look(90))
    before = g.status()["actions_left"]
    img = run(g.read(v))
    assert isinstance(img, Image.Image) and img.size == (448, 448)
    run(g.attach(img, caption="east"))
    run(g.attach(v))
    run(g.attach(0))  # opening view by id
    assert g.status()["actions_left"] == before
    assert len(fake.emitted) == 3


def test_attach_limits_and_no_paths(geo, server):
    g, fake, _, _ = geo
    _, cache = server
    big = Image.fromarray(np.random.default_rng(0).integers(0, 255, (3000, 3000, 3), dtype=np.uint8))
    run(g.attach(big))
    payload = fake.emitted[-1]["application/vnd.prime-agent.attachment+json"]
    assert len(payload["data"]) <= 350_000
    shown = Image.open(io.BytesIO(base64.b64decode(payload["data"])))
    assert max(shown.size) <= 1200
    assert payload["path"].startswith("georlm://")
    assert str(cache) not in json.dumps(fake.emitted)


def test_composite_of_four(geo):
    g, fake, _, _ = geo
    views = [run(g.look(h)) for h in (0, 90, 180, 270)]
    imgs = [run(g.read(v)) for v in views]
    sheet = Image.new("RGB", (448 * 2, 448 * 2))
    for i, im in enumerate(imgs):
        sheet.paste(im, ((i % 2) * 448, (i // 2) * 448))
    run(g.attach(sheet, caption="four directions"))
    assert fake.emitted and g.status()["actions_left"] == 8


def test_history_and_guess_end(geo, server):
    g, _, url, eid = geo
    run(g.move("forward"))
    r = run(g.guess(40.0, 3.0))
    assert r.done and "over" in r.text.lower()
    assert "over" in run(g.look(0)).text.lower()
    assert [h["action"] for h in g.history()][:2] == ["move", "guess"]
    import httpx

    res = httpx.get(f"{url}/episodes/{eid}").json()  # no admin key configured in this test
    assert res["done"] and res["actions"] == ["move"]


def test_auto_attach_by_default(geo):
    g, fake, _, _ = geo
    run(g.look(10))
    assert len(fake.emitted) == 1


def test_auto_attach_can_be_turned_off(geo, monkeypatch):
    g, fake, _, _ = geo
    monkeypatch.setenv("GEO_RLM_AUTO_ATTACH", "0")
    run(g.look(10))
    assert fake.emitted == []


def test_attach_beyond_free_cap_costs_action(geo, monkeypatch):
    from geo_rlm.episode import MAX_FREE_SHOWS
    g, fake, _, _ = geo
    monkeypatch.setenv("GEO_RLM_AUTO_ATTACH", "0")
    for _ in range(MAX_FREE_SHOWS):
        run(g.attach(0))
    assert g.status()["actions_left"] == 12
    run(g.attach(0))
    assert g.status()["actions_left"] == 11
    assert len(fake.emitted) == MAX_FREE_SHOWS + 1


def test_guess_ends_the_turn(geo):
    # Once the round is over, a further model call only writes a summary nobody scores:
    # guess() ends Prime Agent's turn itself (rlm.end_turn), saving that call.
    g, fake, _, _ = geo
    run(g.look(10))
    assert fake.ended == 0
    run(g.guess(40.0, 3.0))
    assert fake.ended == 1


def test_gate_fails_until_guess(geo, capsys):
    from geo_rlm_skill import gate
    g, _, _, _ = geo
    assert gate.main() == 1 and "no guess yet" in capsys.readouterr().out
    run(g.guess(40.0, 3.0))
    assert gate.main() == 0


def test_place_and_map_are_free_and_map_is_shown(geo):
    g, fake, _, _ = geo
    run(g.pin(48.8, 2.3))
    before, shown = g.status()["actions_left"], len(fake.emitted)
    p = run(g.place(45.0, 7.6))
    assert "Italy" in p.text and p.view_id is None
    m = run(g.map())
    assert m.view_id is not None and len(fake.emitted) == shown + 1  # map auto-shown
    assert g.status()["actions_left"] == before
