"""Baseline arm: plain chat tool-calling, one env action per model turn, every view shown.

This is the reference project's harness shape: no code execution, so it needs no sealed
container; it talks to the model's OpenAI-compatible endpoint and to the env server directly.
Same tasks, budget, reward, prompt rules and 30-call cap as the RLM arm.

    python -m eval.run_toolcall --arm tool-base --model Qwen/Qwen3.5-4B \\
        --model-url http://127.0.0.1:8001/v1 --passes 2 --out eval/out/sweep1/tool-base
"""

import argparse
import concurrent.futures as cf
import json
import os
import time
import uuid
from pathlib import Path

import httpx

from eval.common import (MAX_TOKENS, SAMPLING, TOOLCALL_PROMPT, SweepError, check_served_model, load_tasks,
                         lock_outdir, validate_sweep)

MAX_CALLS = 30


def _fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required}}}


NUM = {"type": "number"}
TOOLS = [
    _fn("look", "Turn the camera to a compass heading (0 north, 90 east) and pitch (-60..60). Cost 0.01.",
        {"heading": NUM, "pitch": NUM}, ["heading"]),
    _fn("zoom", "Set the field of view in degrees (10 zoomed in .. 120 wide). Cost 0.01.", {"fov": NUM}, ["fov"]),
    _fn("move", "Walk along the road about `meters` (default 10, max 500); reports how far you went. Cost 0.05.",
        {"direction": {"type": "string", "enum": ["forward", "backward"]}, "meters": NUM}, ["direction"]),
    _fn("pin", "Name the country and nearest town at a coordinate, with a map. Cost 0.02.",
        {"lat": NUM, "lon": NUM}, ["lat", "lon"]),
    _fn("guess", "Submit the final answer. Ends the round. Free.", {"lat": NUM, "lon": NUM}, ["lat", "lon"]),
]


def image_part(b64: str) -> dict:
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}


def sampling(template_kwargs: bool = True) -> dict:
    """Request fields shared with the RLM arm. Some API providers reject chat_template_kwargs."""
    s = {"max_tokens": MAX_TOKENS, **SAMPLING}
    if not template_kwargs:
        s.pop("chat_template_kwargs")
    return s


def run_episode(task: dict, pass_no: int, args, env: httpx.Client, llm: httpx.Client, admin: dict) -> dict:
    eid = f"{args.arm}-{task['task_id']}-p{pass_no}-{uuid.uuid4().hex[:8]}"
    obs = env.post("/reset", json={"split": args.split, "task_id": task["task_id"], "episode_id": eid,
                                   "admin_key": admin["X-Admin-Key"]}).json()["observation"]
    messages = [{"role": "user", "content": [{"type": "text", "text": TOOLCALL_PROMPT + "\n\n" + obs["text"]},
                                              image_part(obs["image_b64"])]}]
    finish, t0, done, nudged = [], time.time(), False, 0
    for call in range(1, MAX_CALLS + 1):
        try:
            r = llm.post("/chat/completions", json={"model": args.model, "messages": messages, "tools": TOOLS,
                                                    **sampling(getattr(args, "template_kwargs", True))})
            choice = r.json()["choices"][0]
        except Exception:  # noqa: BLE001 - an unanswered call is recorded, not hidden
            finish.append({"call": call, "finish_reason": None})
            break
        finish.append({"call": call, "finish_reason": choice.get("finish_reason")})
        msg = choice["message"]
        messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
        calls = msg.get("tool_calls") or []
        if not calls:
            nudged += 1
            messages.append({"role": "user", "content": "Call a tool. To answer, call guess(lat, lon)."})
            continue
        images = []
        for tc in calls:
            name = tc["function"]["name"]
            try:
                fargs = json.loads(tc["function"].get("arguments") or "{}")
            except ValueError:
                fargs = {}
            if name not in {"look", "zoom", "move", "pin", "guess"}:
                text, img = f"Error: unknown tool {name}.", None
            else:
                step = env.post("/step", json={"action": {"op": name, "args": fargs, "episode_id": eid}}).json()
                text, img, done = step["observation"]["text"], step["observation"].get("image_b64"), step["done"]
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": text})
            if img:
                images.append(img)
            if done:
                break
        if done:
            break
        if images:
            messages.append({"role": "user", "content": [{"type": "text", "text": "New view:"}]
                             + [image_part(b) for b in images]})
    res = env.get(f"/episodes/{eid}", headers=admin).json()
    return {"arm": args.arm, "task_id": task["task_id"], "pass": pass_no, "episode_id": eid,
            "reward": res["reward"] or 0.0, "distance_km": res["distance_km"], "guessed": res["done"],
            "actions": res["actions"], "model_calls": len(finish), "nudges": nudged, "finish": finish,
            "wall_s": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-url", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="eval")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-template-kwargs", dest="template_kwargs", action="store_false",
                    help="drop chat_template_kwargs (for API providers that reject it; thinking then "
                         "follows the provider's default, so record it)")
    ap.add_argument("--env-url", default="http://127.0.0.1:8000")
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    args = ap.parse_args()

    admin = {"X-Admin-Key": os.environ["GEO_RLM_ADMIN_KEY"]}
    headers = {"Authorization": f"Bearer {os.environ['MODEL_API_KEY']}"} if os.environ.get("MODEL_API_KEY") else {}
    llm = httpx.Client(base_url=args.model_url.rstrip("/"), timeout=600, headers=headers)
    check_served_model(llm.get("/models").json(), args.model)
    lock_outdir(args.out)
    tasks = load_tasks(args.cache, args.split)[: args.limit]
    jobs = [(t, p) for p in range(args.passes) for t in tasks]
    env = httpx.Client(base_url=args.env_url, timeout=120)
    records = []
    with cf.ThreadPoolExecutor(args.workers) as pool, open(args.out / "episodes.jsonl", "w") as f:
        futs = [pool.submit(run_episode, t, p, args, env, llm, admin) for t, p in jobs]
        for i, fut in enumerate(cf.as_completed(futs), 1):
            rec = fut.result()
            records.append(rec)
            f.write(json.dumps(rec) + "\n"); f.flush()
            if i % 10 == 0:
                print(f"{i}/{len(jobs)} mean reward {sum(r['reward'] for r in records) / len(records):.3f}")
    status = validate_sweep(records) | {"arm": args.arm, "model": args.model, "passes": args.passes,
                                        "split": args.split, "tasks": len(tasks)}
    (args.out / "sweep.json").write_text(json.dumps(status, indent=1))
    print(status)
    if not status["valid"]:
        raise SweepError(status["reason"])


if __name__ == "__main__":
    main()
