"""Modal app for geo-rlm training (owner decision 2026-12-07: one network-blocked container).

NOT YET RUN. Nothing here has executed on Modal; run the stages in order, each gated by the last
(plan: smoke ladder, stages 2a-5). Every paid stage needs the owner's go-ahead.

Setup (owner):
  modal token new                        # account + card; set a workspace spending limit first
  modal secret create geo-rlm HF_TOKEN=... MAPILLARY_TOKEN=... GEO_RLM_ADMIN_KEY=<random>
  modal volume create geo-rlm
  modal volume put geo-rlm cache/panos /cache/panos        # frames (FineEnvs bucket bytes)
  modal volume put geo-rlm cache/tasks /cache/tasks        # train/eval/holdout index + frames.json

Stages:
  modal run train/modal_app.py::build_check   # image builds + unit/isolation tests inside it   ($0.0x)
  modal run train/modal_app.py::prep          # weights + originals for the training tasks (CPU)
  modal run train/modal_app.py::smoke_train   # stage 3a: rl --dry-run, then 5 steps (2 GPUs)
  modal run train/modal_app.py::overfit       # stage 3b: 4 tasks, 40 steps
  modal run train/modal_app.py::train         # stage 4: 200 steps, health-watched, auto-stop at cap

Inside every GPU sandbox (block_network=True): the env server runs as root with the task files
and admin key (root-only), prime-rl runs vLLM on GPU0 and the trainer on GPU1, and Prime Agent
runs each rollout as its own leased unprivileged user (rollout0..31) through the sealed runtime.
"""

from __future__ import annotations

import modal

VERIFIERS_REV = "5c80814"
PRIME_RL_REV = "1d67a81"
GPU = "L40S:2"            # 4B LoRA fits 48 GB per card; cheaper than A100-80GB (check price at stage 3a)
COST_PER_HOUR = 2 * 1.95  # $/h for GPU above (approximate; confirm on modal.com/pricing)
TRAIN_TASKS = 250         # = env.taskset.limit in train/rl.toml: prep fetches originals for exactly these

app = modal.App("geo-rlm")
vol = modal.Volume.from_name("geo-rlm", create_if_missing=True)
secret = modal.Secret.from_name("geo-rlm")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "curl", "util-linux", "ca-certificates", "build-essential")
    .pip_install("uv")
    .run_commands(
        "for i in $(seq 0 31); do useradd --no-create-home --home-dir /nonexistent --shell /bin/sh rollout$i; done",
        f"git clone https://github.com/PrimeIntellect-ai/prime-rl.git /deps/prime-rl && cd /deps/prime-rl && git checkout {PRIME_RL_REV}",
        f"git clone https://github.com/PrimeIntellect-ai/verifiers.git /deps/verifiers && cd /deps/verifiers && git checkout {VERIFIERS_REV}",
    )
    .add_local_dir(".", "/repo", copy=True, ignore=["cache", ".venv*", ".git", "eval/out", ".env", "**/__pycache__"])
    .run_commands(
        "cd /deps/prime-rl && git apply /repo/train/patches/prime-rl-0001-group-std.patch && git apply /repo/train/patches/prime-rl-0002-trl-masking.patch",
        "cd /deps/prime-rl && uv sync --frozen || uv sync",
        "cd /deps/prime-rl && uv pip install -e /deps/verifiers -e /repo/taskset && uv pip install --no-deps -e /repo",
        "cd /deps/prime-rl && uv pip install numpy pillow py360convert reverse_geocoder matplotlib httpx pyyaml "
        "'openenv-core==0.3.0' 'fastapi>=0.110' 'uvicorn>=0.30' 'opentelemetry-api<1.46' pytest",
        "cd /deps/prime-rl && uv run python /repo/train/install_prime_agent.py --skill-src /repo/skill --skill-dst /opt/geo_skill",
        # gate: the patch and the sealed runtime are tested inside the real image
        "cd /deps/prime-rl && uv run pytest -q tests/unit/orchestrator/test_advantage.py -k grpo",
        "cd /deps/prime-rl && uv run pytest -q /repo/tests_train",
    )
)

SANDBOX_INIT = r"""
set -eu
mkdir -p /vol/logs /vol/outputs
# the whole volume is root-only: rollout users need nothing in it, and it holds the task
# answers, the weights, and prime-rl's traces/logs (siblings' guesses and distances)
chmod 700 /vol
mkdir -p /run/geo-rlm && printf %s "$GEO_RLM_ADMIN_KEY" > /run/geo-rlm/admin_key
chmod 700 /run/geo-rlm && chmod 600 /run/geo-rlm/admin_key
chmod -R go-rwx /vol/cache/tasks            # answers: root only
# env server: admin key only, no Mapillary/HF token, so a zoom never tries the blocked network
# (falls back to the 2048 frame only where prep missed an original)
cd /repo && env -u MAPILLARY_TOKEN -u HF_TOKEN GEO_RLM_CACHE=/vol/cache OPENBLAS_NUM_THREADS=1 \
  /deps/prime-rl/.venv/bin/uvicorn server.app:app --host 127.0.0.1 --port 8000 --log-level warning > /vol/logs/env.log 2>&1 &
for i in $(seq 1 60); do curl -sf http://127.0.0.1:8000/health >/dev/null && break; sleep 1; done
curl -sf http://127.0.0.1:8000/health >/dev/null || { echo "env server did not start"; tail -30 /vol/logs/env.log; exit 1; }
unset GEO_RLM_ADMIN_KEY MAPILLARY_TOKEN HF_TOKEN   # nothing secret left in the trainer's env
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1     # weights come from /vol/hf; never wait on the hub
"""


@app.function(image=image, timeout=600)
def build_check() -> str:
    """The image built and its tests passed (they run at build time); report versions."""
    import subprocess
    return subprocess.run(["sh", "-c", "cd /deps/prime-rl && git log -1 --format=%h && uv run python -c "
                           "'import verifiers, prime_rl; print(\"ok\")'"], capture_output=True, text=True).stdout


@app.function(image=image, volumes={"/vol": vol}, secrets=[secret], timeout=3 * 3600, cpu=8)
def prep(train_n: int = TRAIN_TASKS) -> str:
    """Network ON, CPU only: model weights, and the originals the training tasks may zoom into
    (the training sandbox has no network, so lazy fetching can't work there)."""
    import json
    import os
    import subprocess
    from pathlib import Path

    subprocess.run(["sh", "-c", "cd /deps/prime-rl && uv run huggingface-cli download Qwen/Qwen3.5-4B "
                    "--local-dir /vol/hf/Qwen3.5-4B"], check=True)
    os.environ["GEO_RLM_CACHE"] = "/vol/cache"
    from geo_rlm.originals import OriginalFetcher
    fetch = OriginalFetcher(json.loads(Path("/vol/cache/tasks/frames.json").read_text()),
                            token=os.environ["MAPILLARY_TOKEN"])
    rows = [json.loads(x) for x in Path("/vol/cache/tasks/train.jsonl").read_text().splitlines()][:train_n]
    n = sum(fetch(lid, Path(f"/vol/cache/panos_hi/{lid}.jpg")) for r in rows for lid in r["seq"])
    vol.commit()
    return f"weights ok; originals cached for {n} frames of {train_n} training tasks"


def _schedule(steps: int, lr: float = 3e-5) -> str:
    """TRL's linear decay over a shorter run (rl.toml sets it for 200 steps): lr * (steps - t) / steps."""
    return f"--trainer.scheduler.decay-steps {steps} --trainer.scheduler.min-lr {lr / steps:g}"


def _sandbox(cmd: str, hours: float, cap_usd: float, steps: int):
    """Run `cmd` (prime-rl) in a network-blocked 2-GPU sandbox with the health watchdog."""
    sb = modal.Sandbox.create(
        "sh", "-c", SANDBOX_INIT + f"""
cd /deps/prime-rl
( {cmd} ) > /vol/logs/train.log 2>&1 &
TRAIN=$!
uv run python /repo/train/health.py /vol/outputs --log /vol/logs/train.log --watch \
  --cost-per-hour {COST_PER_HOUR} --cap-usd {cap_usd} --target-steps {steps} &
HEALTH=$!
while kill -0 $TRAIN 2>/dev/null; do
  if ! kill -0 $HEALTH 2>/dev/null; then echo "health watchdog stopped the run"; kill $TRAIN; break; fi
  sleep 30
done
tail -20 /vol/logs/train.log
""",
        app=app, image=image, gpu=GPU, cpu=16, memory=64 * 1024, timeout=int(hours * 3600),
        block_network=True, volumes={"/vol": vol}, secrets=[secret],
    )
    for line in sb.stdout:
        print(line, end="")
    sb.wait()
    vol.commit()
    return sb.returncode


@app.local_entrypoint()
def smoke_train():
    """Stage 3a (~$1): config dry-run, then 5 steps; inspect one trace before going further."""
    _sandbox("uv run rl @ /repo/train/rl.toml --dry-run && "
             "uv run rl @ /repo/train/rl.toml --max-steps 5 --output-dir /vol/outputs/smoke "
             f"--model.name /vol/hf/Qwen3.5-4B {_schedule(5)}", hours=1, cap_usd=3, steps=5)


@app.local_entrypoint()
def overfit():
    """Stage 3b (<= ~$5): 4 tasks, 40 steps; reward must rise."""
    _sandbox("uv run rl @ /repo/train/rl.toml --max-steps 40 --output-dir /vol/outputs/overfit "
             f"--model.name /vol/hf/Qwen3.5-4B --orchestrator.train.select.include.idx 0:4 {_schedule(40)}",
             hours=2, cap_usd=6, steps=40)


@app.local_entrypoint()
def train():
    """Stage 4 (~$12-18): the full run. Owner approval required; auto-stops at the cost cap."""
    _sandbox("uv run rl @ /repo/train/rl.toml --model.name /vol/hf/Qwen3.5-4B", hours=5, cap_usd=20, steps=200)
