import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("health", Path(__file__).resolve().parents[1] / "train" / "health.py")
health = importlib.util.module_from_spec(spec)
spec.loader.exec_module(health)


def rows(n, reward=0.5, entropy=0.5, grad=0.2, trunc=0.0, t0=0.0, dt=60.0, **extra):
    out = []
    for i in range(n):
        r = {"step": i, "time": t0 + i * dt, "geo-rlm/reward/mean": reward(i) if callable(reward) else reward,
             "entropy/all/mean": entropy(i) if callable(entropy) else entropy,
             "optim/grad_norm": grad(i) if callable(grad) else grad, "geo-rlm/is_truncated": trunc}
        r.update(extra)
        out.append(r)
    return out


def kinds(alerts):
    return {k for k, _ in alerts}


def test_healthy_run_has_no_alerts():
    rs = rows(30, reward=lambda i: 0.4 + 0.005 * i)
    assert health.check(rs, now=rs[-1]["time"] + 30) == []


def test_drawdown_entropy_grad_truncation():
    rs = rows(30, reward=lambda i: 0.6 if i < 20 else 0.3, entropy=lambda i: 0.5 if i < 10 else 0.1,
              grad=lambda i: 0.2 if i < 29 else 3.0, trunc=0.05)
    k = kinds(health.check(rs, now=rs[-1]["time"] + 30))
    assert {"drawdown", "entropy", "grad", "truncation"} <= k


def test_stall_crash_nan_and_cost_stop():
    rs = rows(12, **{"loss/nan_count": 0})
    assert "stall" in kinds(health.check(rs, now=rs[-1]["time"] + 3600))
    assert "crash" in kinds(health.check(rs, now=rs[-1]["time"], log_text="...CUDA out of memory..."))
    rs[-1]["loss/nan_count"] = 3
    assert "nan" in kinds(health.check(rs, now=rs[-1]["time"]))
    # 12 steps at 60 s/step, 200-step target at $5/h projects ~$17 > $10 cap
    assert "cost" in kinds(health.check(rows(12), now=11 * 60, cost_per_hour=5.0, cap_usd=10.0, started=0.0))
    assert "cost" not in kinds(health.check(rows(12), now=11 * 60, cost_per_hour=5.0, cap_usd=40.0, started=0.0))
    assert health.STOP >= {"cost", "stall", "crash", "nan"}
