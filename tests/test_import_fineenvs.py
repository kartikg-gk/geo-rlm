import json

from data.build_splits import local_id
from data.import_fineenvs import convert_task, sample_train

FE_TASK = {
    "task_id": "eval-00007", "country": "Austria", "sequence_id": "SEQ", "start_frame": 1,
    "frames": [
        {"image_id": "111", "lat": 47.15, "lon": 10.23, "compass_angle": 213.2, "captured_at": "2024-03"},
        {"image_id": "222", "lat": 47.15003, "lon": 10.23, "compass_angle": 212.9, "captured_at": "2024-03"},
        {"image_id": "333", "lat": 47.15006, "lon": 10.23, "compass_angle": 204.1, "captured_at": "2024-03"},
    ],
    "attribution": {"creator_username": "someone", "creator_id": "9", "licence": "CC-BY-SA-4.0"},
    "meta": {"sha256": {"222": "abc"}},
}


def test_convert_keeps_their_task_exactly():
    line, credits = convert_task(FE_TASK)
    assert line["task_id"] == "eval-00007"
    assert (line["lat"], line["lon"]) == (47.15003, 10.23)  # truth = start frame, as FineEnvs
    assert line["seq"] == [local_id("111"), local_id("222"), local_id("333")]
    assert line["start"] == local_id("222") and line["start_idx"] == 1
    assert line["heading0"] == 212.9 and line["headings"] == [213.2, 212.9, 204.1]
    assert [round(m, 1) for m in line["steps_m"]] == [3.3, 3.3]
    assert line["country"] == "AT"
    # same keys as our own index, no Mapillary ids or contributor anywhere the env could show
    assert set(line) == {"task_id", "lat", "lon", "country", "cell", "start", "seq", "start_idx",
                         "heading0", "headings", "steps_m"}
    text = json.dumps(line)
    for secret in ("111", "222", "333", "SEQ", "someone"):
        assert f'"{secret}"' not in text
    assert credits[0] == {"local_id": local_id("111"), "mapillary_id": "111", "creator": "someone",
                          "captured_at": "2024-03"}


def test_train_sample_seeded_and_sized():
    tasks = [{"task_id": f"train-{i:05d}"} for i in range(100)]
    a, b = sample_train(tasks, 10, seed=0), sample_train(tasks, 10, seed=0)
    assert a == b and len(a) == 10 and len({t["task_id"] for t in a}) == 10
    assert sample_train(tasks, 10, seed=1) != a
