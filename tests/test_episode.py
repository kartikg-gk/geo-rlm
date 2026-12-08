import json

import numpy as np
import pytest
from PIL import Image

from geo_rlm.episode import Episode

TASK = {
    "task_id": "t0", "lat": 48.88, "lon": 2.24, "country": "FR", "cell": "48_2",
    "start": "bbbbbbbbbbbb", "seq": ["aaaaaaaaaaaa", "bbbbbbbbbbbb", "cccccccccccc"],
    "start_idx": 1, "heading0": 100.0, "headings": [90.0, 100.0, 110.0], "steps_m": [4.2, 12.6],
}


@pytest.fixture
def cache(tmp_path):
    (tmp_path / "panos").mkdir()
    for i, lid in enumerate(TASK["seq"]):
        a = np.full((128, 256, 3), 40 * (i + 1), dtype=np.uint8)
        a[:, 128:, 2] = 255  # right half bluish
        Image.fromarray(a).save(tmp_path / "panos" / f"{lid}.jpg")
    return tmp_path


def ep(cache, **over):
    return Episode({**TASK, **over}, cache)


def test_opening_free(cache):
    e = ep(cache)
    o = e.opening()
    assert o["image"] is not None and o["view_id"] == 0
    assert e.actions_used == 0 and o["actions_left"] == 12


def test_budget_12(cache):
    e = ep(cache)
    for i in range(12):
        assert not e.look(i * 30)["text"].startswith("Error")
    o = e.look(0)
    assert "budget" in o["text"].lower() and o["image"] is None
    assert e.actions_used == 12 and o["actions_left"] == 0


def test_guess_allowed_after_budget(cache):
    e = ep(cache)
    for _ in range(12):
        e.look(0)
    o = e.guess(TASK["lat"], TASK["lon"])
    assert o["done"] and o["reward"] == pytest.approx(0.88)  # 12 looks = 0.12 cost


def test_move_end_of_sequence(cache):
    e = ep(cache, start_idx=2, start="cccccccccccc")
    o = e.move("forward")
    assert "can't" in o["text"].lower()
    assert e.actions_used == 1 and e.position == 2


def test_move_changes_frame(cache):
    e = ep(cache)
    o = e.move("back")
    assert e.position == 0 and o["image"] is not None


def test_bad_move_direction_free(cache):
    e = ep(cache)
    o = e.move("sideways")
    assert o["text"].startswith("Error") and e.actions_used == 0


def test_guess_ends(cache):
    e = ep(cache)
    o = e.guess(0.0, 0.0)
    assert o["done"] and o["reward"] is not None and o["reward"] < 0.5
    after = e.look(0)
    assert "over" in after["text"].lower() and after["image"] is None and e.actions_used == 0


@pytest.mark.parametrize("lat,lon", [(123, 0), (0, 200), (float("nan"), 0), ("x", 0), (None, None)])
def test_bad_guess_scores_zero_and_ends(cache, lat, lon):
    # FineEnvs (owner decision 2026-12-05): an unusable guess scores 0 and ends the episode;
    # "extraction failures belong in the score, not hidden in the harness".
    e = ep(cache)
    e.look(10)
    o = e.guess(lat, lon)
    assert o["done"] and o["reward"] == 0.0 and e.done and e.distance_km is None
    assert "0" in o["text"] and e.actions == ["look"]
    again = e.guess(TASK["lat"], TASK["lon"])
    assert again["reward"] == 0.0 and "over" in again["text"].lower()


def test_reward_uses_cost(cache):
    e = ep(cache)
    e.move("forward")
    r = e.guess(TASK["lat"], TASK["lon"])["reward"]
    assert r == pytest.approx(0.95)


def test_pin_returns_map_and_costs(cache):
    e = ep(cache)
    o = e.pin(10.0, 20.0)
    assert o["image"] is not None and e.cost == pytest.approx(0.02)


def test_zoom_clamps(cache):
    e = ep(cache)
    e.zoom(1.0)
    assert e.fov == 10.0


def test_views_stored_for_free_read(cache):
    e = ep(cache)
    e.opening()
    o = e.look(90)
    assert set(e.views) == {0, 1} and o["view_id"] == 1


def test_no_leak(cache):
    e = ep(cache)
    outs = [e.opening(), e.look(45), e.zoom(30), e.move("forward"), e.move("back"), e.pin(1, 2),
            e.look("bad"), e.guess(1, 2), e.look(0)]
    text = json.dumps([o["text"] for o in outs] + [e.log])
    for secret in ("48.88", "2.24", "bbbbbbbbbbbb", "aaaaaaaaaaaa", "48_2"):
        assert secret not in text, secret


def test_look_is_absolute_compass(cache):
    # frame 1's centre faces 100 deg, so look(100) renders the panorama centre; look(190) is 90 deg right of it
    e = ep(cache)
    centre = np.asarray(e.look(100)["image"]).astype(int)
    right = np.asarray(e.look(190)["image"]).astype(int)
    assert centre[:, :, 2].mean() < right[:, :, 2].mean()  # right half of the pano is bluish


def test_last_action_warnings(cache):
    e = ep(cache)
    for _ in range(10):
        e.look(0)
    assert "FINAL ACTION" in e.look(0)["text"]
    assert "No actions left" in e.look(0)["text"]


def test_move_reports_metres(cache):
    e = ep(cache)
    assert "about 13 m" in e.move("forward")["text"]
    assert "about 13 m" in e.move("back")["text"]
    assert "about 4 m" in e.move("back")["text"]


def test_pin_describes_place_not_answer(cache):
    e = ep(cache)
    t1 = e.pin(48.8566, 2.3522)["text"]
    assert "France" in t1 and "Paris" in t1
    t2 = e.pin(35.68, 139.65)["text"]
    assert "Japan" in t2 and "km from your previous pin" in t2
    assert "nothing about how close" in t2


def test_zoom_uses_high_res_when_present(cache):
    (cache / "panos_hi").mkdir()
    Image.fromarray(np.full((256, 512, 3), 7, dtype=np.uint8)).save(cache / "panos_hi" / "bbbbbbbbbbbb.jpg")
    e = ep(cache)
    wide = np.asarray(e.look(100)["image"]).mean()
    zoomed = np.asarray(e.zoom(30)["image"]).mean()
    assert abs(zoomed - 7) < 3 and abs(wide - 7) > 10


def test_parallel_actions_respect_budget_and_single_guess(cache):
    from concurrent.futures import ThreadPoolExecutor

    e = ep(cache)
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda h: e.look(h), range(40)))
    assert e.actions_used == 12
    with ThreadPoolExecutor(16) as pool:
        out = list(pool.map(lambda la: e.guess(la, 0), range(-80, 81, 5)))
    assert sum("Guess submitted" in o["text"] for o in out) == 1


def test_served_views_carry_no_exif(cache):
    # Source frames may carry EXIF, GPS in the worst case; views are re-rendered, so never.
    import base64
    import io

    from server.env import _b64
    for f in (cache / "panos").glob("*.jpg"):
        im = Image.open(f)
        exif = Image.Exif()
        exif.get_ifd(0x8825).update({2: (48.0, 52.0, 48.0), 4: (2.0, 14.0, 24.0)})  # GPS lat/lon
        im.save(f, exif=exif)
    assert Image.open(f).getexif().get_ifd(0x8825)
    e = ep(cache)
    for obs in (e.opening(), e.zoom(30), e.move("forward"), e.pin(10, 10)):
        im = Image.open(io.BytesIO(base64.b64decode(_b64(obs["image"]))))
        assert not im.getexif() and "exif" not in im.info


def test_reshow_free_up_to_cap_then_costs_an_action(cache):
    # FineEnvs: free tools were unbounded until capped (24 per episode); past the cap each call
    # costs an action, so the episode still ends. Re-shows of earlier views follow the same rule.
    from geo_rlm.episode import MAX_FREE_SHOWS
    from geo_rlm.reward import ACTION_COST
    assert MAX_FREE_SHOWS == 24 and ACTION_COST["show"] == 0.01
    e = ep(cache)
    for _ in range(MAX_FREE_SHOWS):
        assert e.show()["ok"]
    assert e.actions_used == 0
    o = e.show()
    assert o["ok"] and e.actions == ["show"] and e.cost == pytest.approx(0.01)
    for _ in range(11):
        e.look(0)
    o = e.show()
    assert not o["ok"] and e.actions_used == 12  # no budget left: refused, nothing spent


def test_opening_faces_north(cache):
    o = ep(cache).opening()
    assert "heading 0 deg" in o["text"]


def test_move_walks_requested_metres_like_fineenvs(cache):
    # FineEnvs: move(direction, meters=10) consumes frames until the distance is covered.
    e = ep(cache, start_idx=0, start="aaaaaaaaaaaa")
    o = e.move("forward", 15)  # 4.2 + 12.6 = 16.8 >= 15: two frames, one action
    assert e.position == 2 and e.actions == ["move"] and "about 17 m" in o["text"]
    o = e.move("backward", 1)  # their spelling; one frame covers 1 m
    assert e.position == 1 and "about 13 m" in o["text"]


@pytest.mark.parametrize("m", [0, -5, 501, float("nan"), "far"])
def test_move_bad_distance_free(cache, m):
    e = ep(cache)
    assert e.move("forward", m)["text"].startswith("Error") and e.actions_used == 0


def test_zoom_fetches_original_lazily_like_fineenvs(cache):
    # FineEnvs fetches the full-resolution original on first zoomed view and caches it;
    # a missing original degrades to the 2048 frame rather than failing the step.
    calls = []

    def fetch(lid, dest):
        calls.append(lid)
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((256, 512, 3), 200, dtype=np.uint8)).save(dest)
        return True
    e = Episode(TASK, cache, fetch_original=fetch)
    e.zoom(30)
    e.look(10)
    assert calls == ["bbbbbbbbbbbb"]  # once, then cached
    assert (cache / "panos_hi" / "bbbbbbbbbbbb.jpg").exists()
    e.zoom(90)
    assert calls == ["bbbbbbbbbbbb"]  # wide views never need it


def test_zoom_falls_back_when_original_fetch_fails(cache):
    e = Episode(TASK, cache, fetch_original=lambda lid, dest: False)
    assert e.zoom(20)["image"] is not None


def test_oversized_cached_original_is_downscaled_on_load(cache, monkeypatch):
    import geo_rlm.episode as epmod
    monkeypatch.setattr(epmod, "MAX_PANO_WIDTH", 300)
    (cache / "panos_hi").mkdir()
    Image.fromarray(np.full((400, 800, 3), 90, dtype=np.uint8)).save(cache / "panos_hi" / "bbbbbbbbbbbb.jpg")
    e = ep(cache)
    e.zoom(30)
    assert e._panos[(1, True)].size == (300, 150)


def test_only_one_full_resolution_frame_kept(cache):
    (cache / "panos_hi").mkdir()
    for lid in TASK["seq"]:
        Image.fromarray(np.full((300, 600, 3), 70, dtype=np.uint8)).save(cache / "panos_hi" / f"{lid}.jpg")
    e = ep(cache)
    e.zoom(30)
    e.move("forward")
    assert [k for k in e._panos if k[1]] == [(2, True)]


def test_place_is_free_and_names_town(cache):
    e = ep(cache)
    o = e.place(48.85, 2.35)
    assert "France" in o["text"] and o["image"] is None
    assert e.actions_used == 0 and e.free_shows == 1
    assert "pin" not in [h["action"] for h in e.log]  # no pin placed


def test_place_and_map_bad_args_use_nothing(cache):
    e = ep(cache)
    assert e.place(200, 0)["text"].startswith("Error")
    assert e.map()["text"].startswith("Error")  # no pins and no centre
    assert e.map("x", 1)["text"].startswith("Error")
    assert e.free_shows == 0 and e.actions_used == 0


def test_map_free_with_pins_and_never_the_answer(cache):
    e = ep(cache)
    e.pin(40.0, -3.7)
    e.pin(41.9, 12.5)
    o = e.map()
    assert o["image"] is not None and o["view_id"] is not None
    assert "2 pin(s)" in o["text"] and e.actions == ["pin", "pin"]
    assert str(TASK["lat"]) not in o["text"] and str(TASK["lon"]) not in o["text"]
    assert e.map(10, 10)["image"] is not None and e.free_shows == 2


def test_free_uses_shared_between_show_place_map(cache):
    from geo_rlm.episode import MAX_FREE_SHOWS
    e = ep(cache)
    for i in range(MAX_FREE_SHOWS):
        [e.show, lambda: e.place(0, 0), lambda: e.map(0, 0)][i % 3]()
    assert e.actions_used == 0
    e.place(0, 0)
    assert e.actions == ["show"]  # past the shared cap a use costs one action


def test_place_map_refused_after_guess(cache):
    e = ep(cache)
    e.guess(0, 0)
    assert "over" in e.place(0, 0)["text"] and "over" in e.map(0, 0)["text"]
