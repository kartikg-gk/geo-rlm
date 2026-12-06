import json
from collections import Counter

from data.build_splits import local_id, sample_country_weighted, split_by_cell, to_index_line


def row(i, country, cell):
    return {"seq": f"seq{i}", "image_id": str(1000 + i), "lat": 0.0, "lon": 0.0, "country": country, "cell": cell}


def fake_pool():
    rows = []
    # FR dominates the raw pool; JP and KE are rare.
    for i in range(300):
        rows.append(row(i, "FR", f"48_{i % 30}"))
    for i in range(300, 320):
        rows.append(row(i, "JP", f"35_{i % 20}"))
    for i in range(320, 330):
        rows.append(row(i, "KE", f"-1_{i % 10}"))
    return rows


def test_country_weighting_balances():
    s = sample_country_weighted(fake_pool(), n=30, seed=0)
    counts = Counter(r["country"] for r in s)
    assert len(s) == 30
    assert counts == {"FR": 10, "JP": 10, "KE": 10}


def test_country_weighting_exhausts_small_countries():
    s = sample_country_weighted(fake_pool(), n=100, seed=0)
    counts = Counter(r["country"] for r in s)
    assert counts["KE"] == 10 and counts["JP"] == 20 and counts["FR"] == 70


def test_max_per_cell():
    s = sample_country_weighted(fake_pool(), n=200, seed=0, max_per_cell=2)
    assert max(Counter(r["cell"] for r in s).values()) <= 2


def test_sampling_deterministic():
    assert sample_country_weighted(fake_pool(), n=50, seed=3) == sample_country_weighted(fake_pool(), n=50, seed=3)


def test_split_cells_disjoint():
    tr, ev = split_by_cell(fake_pool(), eval_n=40, seed=0)
    assert not {r["cell"] for r in tr} & {r["cell"] for r in ev}
    assert len(ev) >= 40
    assert len(tr) + len(ev) == len(fake_pool())


def test_local_id_stable_and_short():
    assert local_id("482103442862396") == local_id("482103442862396")
    assert len(local_id("482103442862396")) == 12
    assert local_id("1") != local_id("2")


def test_index_has_no_mapillary_ids():
    task = {
        "task_id": "t0", "lat": 48.88, "lon": 2.24, "country": "FR", "cell": "48_2",
        "start_image": "482103442862396", "seq_images": ["986452765432404", "482103442862396"],
        "start_idx": 1, "heading0": 282.8, "headings": [10.0, 282.8], "steps_m": [3.4], "sequence": "Mnt9VMgZrQNTCmnoCYe1dQ",
    }
    line = to_index_line(task)
    text = json.dumps(line)
    for secret in ("482103442862396", "986452765432404", "Mnt9VMgZrQNTCmnoCYe1dQ"):
        assert secret not in text
    assert line["start"] == local_id("482103442862396")
    assert line["seq"] == [local_id("986452765432404"), local_id("482103442862396")]
    assert set(line) == {"task_id", "lat", "lon", "country", "cell", "start", "seq", "start_idx", "heading0", "headings", "steps_m"}


def _t(lat, lon, lid):
    return {"lat": lat, "lon": lon, "start_image": lid}


def test_select_tasks_buffer_and_dedupe():
    from data.build_splits import select_tasks

    ev = [_t(0.0, 0.0, "e1"), _t(10.0, 10.0, "e2")]
    tr = [
        _t(0.0, 0.1, "near_eval"),      # ~11 km from e1 -> dropped (buffer 25 km)
        _t(5.0, 5.0, "a"),
        _t(5.0, 5.005, "a_dupe"),       # ~0.55 km from a -> dropped (min sep 1 km)
        _t(-20.0, 30.0, "b"),
    ]
    tr_out, ev_out = select_tasks(tr, ev, train_n=10, eval_n=10, buffer_km=25, min_sep_km=1)
    assert {t["start_image"] for t in ev_out} == {"e1", "e2"}
    names = {t["start_image"] for t in tr_out}
    assert "near_eval" not in names and len(names & {"a", "a_dupe"}) == 1 and "b" in names


def test_select_tasks_caps_and_is_deterministic():
    from data.build_splits import select_tasks

    tr = [_t(i, i, f"t{i}") for i in range(20)]
    ev = [_t(-i - 30, 0, f"e{i}") for i in range(5)]
    a = select_tasks(tr, ev, train_n=7, eval_n=3, buffer_km=25, min_sep_km=1)
    b = select_tasks(list(reversed(tr)), list(reversed(ev)), train_n=7, eval_n=3, buffer_km=25, min_sep_km=1)
    assert len(a[0]) == 7 and len(a[1]) == 3 and a == b


def test_committed_index_caps_tasks_per_contributor():
    # FineEnvs parity (owner decision 2026-12-05): at most 25 tasks per Mapillary contributor
    # per split, and contributor ids never reach the model (see test_index_has_no_mapillary_ids).
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "data"
    creator = {}
    for line in (root / "attribution.jsonl").read_text().splitlines():
        r = json.loads(line)
        creator[r["local_id"]] = r["creator"]
    for split in ("train", "eval"):
        tasks = [json.loads(x) for x in (root / "tasks" / f"{split}.jsonl").read_text().splitlines() if x.strip()]
        counts = Counter(creator.get(t["start"]) for t in tasks)
        assert max(counts.values()) <= 25, (split, counts.most_common(1))
