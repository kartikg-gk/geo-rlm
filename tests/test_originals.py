import json

from data.fetch_originals import frames_needed


def test_frames_needed_skips_cached_and_unknown(tmp_path):
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    (tasks / "train.jsonl").write_text(json.dumps({"seq": ["a", "b", "c"]}) + "\n")
    (tasks / "eval.jsonl").write_text(json.dumps({"seq": ["c", "d"]}) + "\n")
    hi = tmp_path / "hi"
    hi.mkdir()
    (hi / "b.jpg").write_bytes(b"x")
    att = tmp_path / "att.jsonl"
    att.write_text("".join(json.dumps({"local_id": k, "mapillary_id": f"m{k}"}) + "\n" for k in "abc"))
    assert frames_needed(tasks, hi, att) == [("a", "ma"), ("c", "mc")]  # b cached, d unknown, c once
