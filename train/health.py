"""Health monitor for a prime-rl run: FineEnvs' train/health_check.py thresholds on metrics.jsonl.

    python train/health.py <run_dir> [--cost-per-hour 5.0 --cap-usd 25 --target-steps 200] [--watch]

Prints one `OK ...` line, or `ALERT ...` lines with reasons. With --watch it re-checks every
minute and exits 2 on the first ALERT that warrants stopping (cost cap, stall, crash, NaN), so a
Monitor or the Modal entrypoint can stop the app. Metric keys are matched by suffix because
prime-rl prefixes them with the source name; adjust KEYS if a live run (stage 3a) shows others.

Thresholds (FineEnvs health_check.py, mapped):
  entropy collapse  entropy < 0.6 x its first-10-step baseline AND reward std < 0.10 (10-step window)
  dead groups       zero-advantage / solved-all-or-none groups on >= 5 of the last 10 steps
  reward drawdown   10-step mean reward < 0.75 x best 10-step mean so far
  truncation        truncated rollouts > 2%
  grad spike        grad norm > 5 x median
  stall             no new step for > max(3 x median step time, 15 min)
  crash             Traceback / CUDA out of memory / NaN loss
  cost              elapsed + projected remaining hours x $/h > cap
"""

from __future__ import annotations

import argparse
import json
import re
import statistics as S
import sys
import time
from pathlib import Path

KEYS = {
    "reward": r"(^|/)reward(/mean)?$",
    "entropy": r"^entropy/all/mean$|(^|/)entropy$",
    "grad_norm": r"(^|/)grad_norm$",
    "truncated": r"(^|/)is_truncated(/mean)?$",
    "dead": r"(^|/)(zero_advantage|solved_all|solved_none)(/mean)?$",
    "nan": r"^loss/nan_count$",
}
STOP = {"cost", "stall", "crash", "nan"}


def pick(row: dict, kind: str) -> float | None:
    pat = re.compile(KEYS[kind])
    vals = [v for k, v in row.items() if pat.search(k) and isinstance(v, (int, float)) and not k.startswith("eval")]
    return float(vals[0]) if vals else None


def load(run: Path) -> list[dict]:
    f = next((p for p in (run / "metrics.jsonl", *run.rglob("metrics.jsonl")) if p.exists()), None)
    if not f:
        return []
    rows = []
    for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


def check(rows: list[dict], *, now: float, log_text: str = "", cost_per_hour: float = 0.0,
          cap_usd: float = 0.0, target_steps: int = 200, started: float | None = None) -> list[tuple[str, str]]:
    """[(kind, message)] alerts; empty = healthy."""
    out: list[tuple[str, str]] = []
    if re.search(r"Traceback|CUDA out of memory|OutOfMemoryError", log_text):
        out.append(("crash", "Traceback / OOM in the log"))
    if not rows:
        return out
    steps = [r.get("step", i) for i, r in enumerate(rows)]
    times = [r.get("time") or r.get("_time") or r.get("timestamp") for r in rows]
    series = {k: [pick(r, k) for r in rows] for k in KEYS}
    last10 = slice(-10, None)

    nan = [x for x in series["nan"] if x is not None]
    if nan and nan[-1] > 0:
        out.append(("nan", f"NaN loss count {nan[-1]:.0f}"))

    rew = [x for x in series["reward"] if x is not None]
    if len(rew) >= 20:
        windows = [S.mean(rew[i:i + 10]) for i in range(0, len(rew) - 9)]
        if windows[-1] < 0.75 * max(windows):
            out.append(("drawdown", f"reward {windows[-1]:.3f} < 0.75 x best {max(windows):.3f}"))

    ent = [x for x in series["entropy"] if x is not None]
    if len(ent) >= 20 and len(rew) >= 10:
        base = S.mean(ent[:10])
        spread = S.pstdev(rew[last10]) if len(rew[last10]) > 1 else 0.0
        if S.mean(ent[last10]) < 0.6 * base and spread < 0.10:
            out.append(("entropy", f"entropy {S.mean(ent[last10]):.3f} < 0.6 x baseline {base:.3f} with reward std {spread:.3f}"))

    dead = [x for x in series["dead"][last10] if x is not None]
    if len(dead) >= 5 and sum(x >= 0.999 for x in dead) >= 5:
        out.append(("dead", "dead (zero-advantage) groups on >= 5 of the last 10 steps"))

    tr = [x for x in series["truncated"][last10] if x is not None]
    if tr and S.mean(tr) > 0.02:
        out.append(("truncation", f"truncated rollouts {S.mean(tr):.1%} > 2%"))

    gn = [x for x in series["grad_norm"] if x is not None]
    if len(gn) >= 10 and gn[-1] > 5 * S.median(gn):
        out.append(("grad", f"grad norm {gn[-1]:.2f} > 5 x median {S.median(gn):.2f}"))

    ts = [t for t in times if isinstance(t, (int, float))]
    if len(ts) >= 3:
        step_s = S.median([b - a for a, b in zip(ts, ts[1:])]) or 60.0
        if now - ts[-1] > max(3 * step_s, 900):
            out.append(("stall", f"no new step for {(now - ts[-1]) / 60:.0f} min"))
        if cap_usd and cost_per_hour:
            begin = started or ts[0]
            done = steps[-1] + 1
            remaining_h = max(target_steps - done, 0) * step_s / 3600
            projected = ((now - begin) / 3600 + remaining_h) * cost_per_hour
            if projected > cap_usd:
                out.append(("cost", f"projected ${projected:.2f} > cap ${cap_usd:.2f} at step {done}"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--log", type=Path, default=None)
    ap.add_argument("--cost-per-hour", type=float, default=0.0)
    ap.add_argument("--cap-usd", type=float, default=0.0)
    ap.add_argument("--target-steps", type=int, default=200)
    ap.add_argument("--watch", action="store_true")
    args = ap.parse_args()
    started = time.time()
    while True:
        rows = load(args.run_dir)
        log = args.log.read_text(errors="replace")[-200_000:] if args.log and args.log.exists() else ""
        alerts = check(rows, now=time.time(), log_text=log, cost_per_hour=args.cost_per_hour,
                       cap_usd=args.cap_usd, target_steps=args.target_steps, started=started)
        step = rows[-1].get("step", len(rows) - 1) if rows else -1
        if alerts:
            for kind, msg in alerts:
                print(f"ALERT step={step} {kind}: {msg}", flush=True)
        else:
            rew = [x for x in (pick(r, "reward") for r in rows[-10:]) if x is not None]
            print(f"OK step={step} reward10={S.mean(rew):.3f}" if rew else f"OK step={step}", flush=True)
        if not args.watch:
            return 1 if alerts else 0
        if any(k in STOP for k, _ in alerts):
            return 2
        time.sleep(60)


if __name__ == "__main__":
    sys.exit(main())
