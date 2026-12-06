import json

import pytest

from eval.common import SweepError, check_served_model, lock_outdir, missing_finish_rate, validate_sweep
from eval.report import compare, metrics, paired_delta


_AUTO = object()


def km_for(reward, actions=("look",)):
    """Distance whose pinned-curve reward, after the actions' cost, equals `reward`."""
    from geo_rlm.reward import action_cost, final_reward
    lo, hi = 0.0, 40000.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if final_reward(mid, action_cost(list(actions))) > reward else (lo, mid)
    return (lo + hi) / 2


def rec(task, reward, km=_AUTO, pass_no=0, finish="stop"):
    if km is _AUTO:
        km = km_for(reward)
    return {"task_id": task, "pass": pass_no, "reward": reward, "distance_km": km, "guessed": km is not None,
            "actions": ["look"], "model_calls": 2, "finish": [{"call": 1, "finish_reason": finish}]}


def write_arm(root, name, records, passes=1, valid=True):
    d = root / name
    d.mkdir(parents=True)
    (d / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (d / "sweep.json").write_text(json.dumps({"valid": valid, "passes": passes, "reason": None if valid else "x"}))


def test_identical_arms_zero_delta():
    pt = {f"t{i}": i / 10 for i in range(10)}
    d = paired_delta(pt, dict(pt))
    assert d["delta"] == 0 and d["ci95"][0] <= 0 <= d["ci95"][1] and d["better_on"] == 0


def test_delta_sign():
    base = {f"t{i}": 0.3 for i in range(20)}
    arm = {f"t{i}": 0.5 for i in range(20)}
    d = paired_delta(base, arm)
    assert d["delta"] == pytest.approx(0.2) and d["ci95"][0] > 0 and d["better_on"] == 20


def test_metrics_known():
    m = metrics([rec("a", 1.0, 50), rec("b", 0.0, 5000), rec("c", 0.0, None)])
    assert m["median_km"] == 2525 and m["zero_score"] == pytest.approx(0.667, abs=1e-3)
    assert m["guessed"] == pytest.approx(0.667, abs=1e-3) and m["within_200km"] == pytest.approx(0.333, abs=1e-3)


def test_compare_needs_base_and_same_passes(tmp_path):
    write_arm(tmp_path / "s1", "rlm", [rec("t0", 0.5)])
    with pytest.raises(SweepError, match="base arm"):
        compare(tmp_path / "s1", "tool")
    write_arm(tmp_path / "s2", "tool", [rec("t0", 0.4)], passes=1)
    write_arm(tmp_path / "s2", "rlm", [rec("t0", 0.5)], passes=2)
    with pytest.raises(SweepError, match="passes"):
        compare(tmp_path / "s2", "tool")


def test_compare_refuses_invalid_sweep(tmp_path):
    write_arm(tmp_path, "tool", [rec("t0", 0.4)])
    write_arm(tmp_path, "rlm", [rec("t0", 0.5)], valid=False)
    with pytest.raises(SweepError, match="invalid"):
        compare(tmp_path, "tool")


def test_compare_ok(tmp_path):
    write_arm(tmp_path, "tool", [rec("t0", 0.4), rec("t1", 0.2)])
    write_arm(tmp_path, "rlm", [rec("t0", 0.5), rec("t1", 0.4)])
    out = compare(tmp_path, "tool")
    assert out["rlm"]["vs_tool"]["delta"] == pytest.approx(0.15)


def test_missing_finish_guard():
    good = [rec("t", 0.1)] * 99 + [rec("t", 0.1, finish=None)]
    assert missing_finish_rate(good) == pytest.approx(0.01) and validate_sweep(good)["valid"]
    bad = [rec("t", 0.1)] * 90 + [rec("t", 0.1, finish=None)] * 10
    assert not validate_sweep(bad)["valid"]


def test_served_model_guard():
    check_served_model({"data": [{"id": "Qwen/Qwen3.5-4B"}]}, "Qwen/Qwen3.5-4B")
    with pytest.raises(SweepError):
        check_served_model({"data": [{"id": "Qwen/Qwen3.5-2B"}]}, "Qwen/Qwen3.5-4B")


def test_one_sweep_per_dir(tmp_path):
    lock_outdir(tmp_path / "a")
    with pytest.raises(SweepError):
        lock_outdir(tmp_path / "a")


def test_compare_refuses_two_reward_scales(tmp_path):
    # FineEnvs: "Two reward scales" — the stored reward came from a different curve than the
    # one reports use (0.0107 vs 0.135 for one guess). Reports recompute from raw distance + cost
    # through the pinned curve and refuse a sweep whose stored rewards disagree.
    write_arm(tmp_path, "tool", [rec("t0", 0.4)])
    bad = rec("t0", 0.5)
    bad["reward"] = 0.9
    write_arm(tmp_path, "rlm", [bad])
    with pytest.raises(SweepError, match="reward"):
        compare(tmp_path, "tool")


def test_adapter_base_check(tmp_path):
    from eval.common import check_adapter_base
    (tmp_path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen3.5-2B"}))
    with pytest.raises(SweepError, match="base"):
        check_adapter_base(tmp_path, "Qwen/Qwen3.5-4B")
    (tmp_path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen3.5-4B"}))
    check_adapter_base(tmp_path, "Qwen/Qwen3.5-4B")


def test_served_model_accepts_router_provider_suffix():
    # HF router ids carry no provider; the request pins one ("Qwen/Qwen3.5-9B:primeintellect")
    check_served_model({"data": [{"id": "Qwen/Qwen3.5-9B"}]}, "Qwen/Qwen3.5-9B:primeintellect")
    with pytest.raises(SweepError):
        check_served_model({"data": [{"id": "Qwen/Qwen3.5-4B"}]}, "Qwen/Qwen3.5-9B:primeintellect")
