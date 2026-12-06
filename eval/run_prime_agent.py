"""RLM arm: run eval episodes through Prime Agent inside sealed containers.

Needs env and gateway from deploy/docker-compose.yml up and GEO_RLM_ADMIN_KEY in the
environment. Per episode the driver creates the episode on the env server, registers a random
gateway slot for it, starts a FRESH agent container (`docker compose run --rm`), pipes the
opening view in, and runs

    prime-agent --offline --no-skills --no-context-files --no-session --skill /opt/geo_skill -p ...

so only our skill is loaded and no repo files reach the prompt. The container has no internet;
its only routes are the env server and the gateway. A fresh container per episode matters:
the model's code runs as root and Prime Agent keeps global "continual harness" memory, shells
and schedules on disk, so a reused container would let one episode leave notes for the next
(pass 2 reading pass 1). The slot is closed afterwards, so the agent can't keep calling.

    python -m eval.run_prime_agent --arm rlm-base --model Qwen/Qwen3.5-4B --replicas 4 \\
        --passes 2 --out eval/out/sweep1/rlm-base

--replicas = episodes (containers) running at once.
"""

import argparse
import base64
import concurrent.futures as cf
import json
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path

import httpx

from eval.common import (MAX_TOKENS, RLM_PROMPT, SAMPLING, SweepError, check_served_model, load_tasks, lock_outdir,
                         validate_sweep)

COMPOSE = ["docker", "compose", "-f", "deploy/docker-compose.yml"]


def models_json(slot: str, model: str) -> str:
    return json.dumps({"providers": {"gateway": {
        "baseUrl": f"http://gateway:9000/slot/{slot}/v1", "api": "openai-completions", "apiKey": "sealed",
        "models": [{"id": model, "name": model, "input": ["text", "image"], "contextWindow": 32768,
                    "maxTokens": 4096}]}}})


def agent_command(model: str) -> list[str]:
    # runs inside the agent container; reads the opening view from stdin
    script = ('rm -rf /work/* && cat > /work/opening_view.jpg && mkdir -p ~/.prime/agent && '
              'printf %s "$MODELS_JSON" > ~/.prime/agent/models.json && '
              'exec prime-agent --offline --no-skills --no-context-files --no-session --skill /opt/geo_skill '
              # Prime Agent's own autonomous mode: keep going until the round has a guess (gate), with
              # limits above our gateway cap (15 calls) so the gateway stays the binding limit.
              '--autonomous --autonomous-gate "/root/.prime/agent/kernel-venv/bin/python -m geo_rlm_skill.gate" '
              '--autonomous-gate-retries 2 --autonomous-max-continuations 2 --autonomous-max-turns 20 '
              '--autonomous-max-tokens 2000000 '
              '--provider gateway --model "$MODEL" -p "$PROMPT" @/work/opening_view.jpg')
    return ["sh", "-c", script]


def agent_run(name: str, eid: str, slot: str, model: str) -> list[str]:
    """`docker compose run` for one episode in a fresh, auto-removed agent container."""
    return COMPOSE + ["run", "--rm", "-T", "--no-deps", "--name", name,
                      "-e", f"GEO_RLM_EPISODE={eid}", "-e", f"MODEL={model}",
                      "-e", f"MODELS_JSON={models_json(slot, model)}", "-e", f"PROMPT={RLM_PROMPT}",
                      "agent"] + agent_command(model)


def run_episode(task: dict, pass_no: int, args, env: httpx.Client, admin: dict) -> dict:
    # opaque: the agent sees its episode id (GEO_RLM_EPISODE), so it must not name the task,
    # split or pass. The record below keeps the mapping.
    eid = uuid.uuid4().hex
    slot = uuid.uuid4().hex  # unguessable: other episodes' agents can't spend this budget
    r = env.post("/reset", json={"split": args.split, "task_id": task["task_id"], "episode_id": eid,
                                 "admin_key": admin["X-Admin-Key"]}).json()
    image = base64.b64decode(r["observation"]["image_b64"])
    gw = httpx.Client(base_url=args.gateway_url, timeout=30, headers=admin)
    overrides = {**SAMPLING, "max_completion_tokens": MAX_TOKENS}
    if not args.template_kwargs:
        overrides.pop("chat_template_kwargs")
    gw.post(f"/admin/slot/{slot}/reset", json={"model": args.model, "overrides": overrides}).raise_for_status()
    name = f"georlm-ep-{uuid.uuid4().hex[:12]}"
    t0 = time.time()
    try:
        proc = subprocess.run(agent_run(name, eid, slot, args.model), input=image, capture_output=True,
                              timeout=args.episode_timeout)
        exit_code, tail = proc.returncode, proc.stdout.decode(errors="replace")[-2000:]
        if proc.returncode != 0:
            tail += "\n[stderr] " + proc.stderr.decode(errors="replace")[-1000:]
    except subprocess.TimeoutExpired:
        exit_code, tail = "timeout", ""
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    res = env.get(f"/episodes/{eid}", headers=admin).json()
    stats = gw.post(f"/admin/slot/{slot}/close").json()
    tdir = args.out / "transcripts"  # every code cell and output, for reward-hack review
    tdir.mkdir(exist_ok=True)
    (tdir / f"{eid}.json").write_text(json.dumps({"task_id": task["task_id"], "pass": pass_no,
                                                  "messages": stats.pop("transcript", None)}), encoding="utf-8")
    return {"arm": args.arm, "task_id": task["task_id"], "pass": pass_no, "episode_id": eid,
            "reward": res["reward"] or 0.0, "distance_km": res["distance_km"], "guessed": res["done"],
            "actions": res["actions"], "model_calls": stats["calls"], "capped_calls": stats["capped"],
            "finish": stats["finish"], "wall_s": round(time.time() - t0, 1), "exit": exit_code,
            "final_text": tail}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="eval")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--replicas", type=int, default=4)
    ap.add_argument("--episode-timeout", type=int, default=900)
    ap.add_argument("--no-template-kwargs", dest="template_kwargs", action="store_false",
                    help="drop chat_template_kwargs (for API providers that reject it)")
    ap.add_argument("--env-url", default="http://127.0.0.1:8000")
    ap.add_argument("--gateway-url", default="http://127.0.0.1:9000")
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--resume", action="store_true", help="continue a crashed sweep in the same --out")
    args = ap.parse_args()

    admin = {"X-Admin-Key": os.environ["GEO_RLM_ADMIN_KEY"]}
    check_served_model(httpx.get(f"{args.gateway_url}/slot/check/v1/models", timeout=30).json(), args.model)
    out_file = args.out / "episodes.jsonl"
    records = []
    if args.resume and out_file.exists():  # same sweep, picked up after a crash: keep finished rounds
        records = [json.loads(x) for x in out_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    else:
        lock_outdir(args.out)
    tasks = load_tasks(args.cache, args.split)[: args.limit]
    done = {(r["task_id"], r["pass"]) for r in records}
    jobs = [(t, p) for p in range(args.passes) for t in tasks if (t["task_id"], p) not in done]
    print(f"{len(done)} rounds already done, {len(jobs)} to run", flush=True)
    env = httpx.Client(base_url=args.env_url, timeout=120)
    stop = threading.Event()

    def work(job):
        # Never start a paid round against a dead env server (an OOM-killed env once left a sweep
        # hanging); in-flight rounds finish, new ones are skipped and the sweep exits with an error.
        if stop.is_set():
            return None
        try:
            env.get("/health", timeout=10).raise_for_status()
        except Exception:  # noqa: BLE001
            stop.set()
            return None
        return run_episode(*job, args, env, admin)

    with cf.ThreadPoolExecutor(args.replicas) as pool, open(out_file, "a", encoding="utf-8") as f:
        for fut in cf.as_completed(pool.submit(work, j) for j in jobs):
            rec = fut.result()
            if rec is None:
                continue
            records.append(rec)
            f.write(json.dumps(rec) + "\n"); f.flush()
            print(f"{len(records)}/{len(done) + len(jobs)} mean reward "
                  f"{sum(r['reward'] for r in records) / len(records):.3f}", flush=True)
    if stop.is_set():
        raise SweepError("env server unhealthy: stopped launching rounds; fix it, then rerun with --resume")
    status = validate_sweep(records) | {"arm": args.arm, "model": args.model, "passes": args.passes,
                                        "split": args.split, "tasks": len(tasks)}
    (args.out / "sweep.json").write_text(json.dumps(status, indent=1))
    print(status)
    if not status["valid"]:
        raise SweepError(status["reason"])


if __name__ == "__main__":
    main()
