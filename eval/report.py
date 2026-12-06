"""Compare eval arms from one sweep: per-arm metrics and paired deltas against a base arm.

    python -m eval.report eval/out/sweep1 --base tool-base

Refuses to compare when an arm's sweep was marked invalid, when arms used different numbers of
passes, when the base arm is missing from the sweep directory, or when an episode's stored
reward differs from the pinned curve (geo_rlm.reward) recomputed from its raw distance and
actions. FineEnvs reported everything through one pinned curve after "two reward scales"
made a guess score 0.0107 on one and 0.135 on the other.
"""

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from eval.common import SweepError
from geo_rlm.reward import action_cost, final_reward

REWARD_TOL = 1e-6


def load_arm(arm_dir: Path) -> tuple[list[dict], dict]:
    status = json.loads((arm_dir / "sweep.json").read_text())
    if not status.get("valid"):
        raise SweepError(f"{arm_dir.name}: sweep invalid ({status.get('reason')}); rerun it")
    records = [json.loads(line) for line in (arm_dir / "episodes.jsonl").read_text().splitlines() if line]
    for r in records:
        pinned = final_reward(r.get("distance_km"), action_cost(r.get("actions", [])))
        if abs(pinned - (r.get("reward") or 0.0)) > REWARD_TOL:
            raise SweepError(f"{arm_dir.name}: stored reward {r.get('reward')} != pinned-curve reward {pinned:.6f} "
                             f"for task {r.get('task_id')}: two reward scales; fix the env or driver, then rerun")
        r["reward"] = pinned
    return records, status


def per_task(records: list[dict]) -> dict[str, float]:
    by = defaultdict(list)
    for r in records:
        by[r["task_id"]].append(r["reward"])
    return {t: sum(v) / len(v) for t, v in by.items()}


def metrics(records: list[dict]) -> dict:
    n = len(records)
    km = [r["distance_km"] for r in records if r.get("distance_km") is not None]
    return {
        "episodes": n,
        "mean_reward": round(sum(r["reward"] for r in records) / n, 4),
        "median_km": round(statistics.median(km)) if km else None,
        "within_200km": round(sum(d <= 200 for d in km) / n, 3),
        "within_750km": round(sum(d <= 750 for d in km) / n, 3),
        "zero_score": round(sum(r["reward"] == 0 for r in records) / n, 3),
        "guessed": round(sum(bool(r["guessed"]) for r in records) / n, 3),
        "mean_actions": round(sum(len(r["actions"]) for r in records) / n, 2),
        "mean_model_calls": round(sum(r["model_calls"] for r in records) / n, 2),
    }


def paired_delta(base: dict[str, float], arm: dict[str, float], n_boot: int = 10000, seed: int = 0) -> dict:
    """Mean per-task difference arm - base with a bootstrap 95% CI over tasks."""
    tasks = sorted(set(base) & set(arm))
    if len(tasks) != len(base) or len(tasks) != len(arm):
        raise SweepError("arms were run on different task sets")
    diffs = [arm[t] - base[t] for t in tasks]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n_boot))
    return {"delta": round(sum(diffs) / len(diffs), 4), "ci95": (round(boots[int(0.025 * n_boot)], 4),
            round(boots[int(0.975 * n_boot) - 1], 4)), "better_on": sum(d > 0 for d in diffs), "tasks": len(tasks)}


def compare(sweep: Path, base: str) -> dict:
    arms = {d.name: load_arm(d) for d in sorted(sweep.iterdir()) if (d / "sweep.json").exists()}
    if base not in arms:
        raise SweepError(f"base arm {base!r} is not in {sweep}; every sweep needs its own base arm")
    passes = {name: st["passes"] for name, (_, st) in arms.items()}
    if len(set(passes.values())) != 1:
        raise SweepError(f"arms used different numbers of passes: {passes}")
    base_pt = per_task(arms[base][0])
    out = {}
    for name, (recs, _) in arms.items():
        out[name] = metrics(recs)
        if name != base:
            out[name]["vs_" + base] = paired_delta(base_pt, per_task(recs))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep", type=Path)
    ap.add_argument("--base", required=True)
    args = ap.parse_args()
    print(json.dumps(compare(args.sweep, args.base), indent=1))


if __name__ == "__main__":
    main()
