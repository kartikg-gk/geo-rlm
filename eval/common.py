"""Shared pieces for eval drivers: prompts, task loading, and the sweep guards.

Guards come from measurement bugs in the reference project, each of which produced plausible
numbers rather than errors:
- the endpoint must be serving the model the sweep claims (a wrong base served happily);
- a sweep with > 2% of model calls lacking a finish_reason is discarded (a dead tunnel looked
  like a model that never answered and scored zero);
- one sweep per output directory (two sweeps in one directory gave impossible pass counts);
- arms are compared only at the same number of passes, and only with a base arm from the same
  sweep (the same frozen base drifted 0.465-0.500 between sweeps).
"""

import json
import os
from pathlib import Path

MAX_MISSING_FINISH = 0.02

# Sampling for every arm, as FineEnvs' eval and training (temperature 1.0, Qwen3.5 thinking off:
# "a reasoning block per turn does not fit twelve turns of images"). The tool-call arm sends
# it itself; the RLM arm can't (Prime Agent sends none), so the gateway pins it per slot.
SAMPLING = {"temperature": 1.0, "chat_template_kwargs": {"enable_thinking": False}}
MAX_TOKENS = 4096

RULES = (
    "You are standing somewhere on Earth inside a street-level panorama. Work out where and "
    "submit guess(lat, lon). Score falls with distance (about half at 1,000 km). You have 12 "
    "env actions: look (0.01), zoom (0.01), pin (0.02), move (0.05); their total cost (capped at "
    "0.2) scales your score down. guess is free, ends the round, and still works after the 12 "
    "actions are spent. A round without a guess, or with an invalid one, scores 0. Headings are compass degrees "
    "(0 north, 90 east). pin names the country and nearest town at a coordinate and never says "
    "how close it is to the answer. The opening view is attached."
)

RLM_PROMPT = (
    RULES + " Use the geo_rlm_skill module in your Python kernel (import geo_rlm_skill as geo); "
    "its functions are async. New views are shown to you automatically; geo.read(view) gives "
    "your code the image (free) and geo.attach(image) shows any image again (first 24 free, then "
    "0.01 each). You have at most 15 model turns; few is better. A good round: one cell that looks "
    "in all four directions in a loop (views = [await geo.look(h) for h in (0, 90, 180, 270)]), study "
    "them, zoom or pin only if a clue needs it, then guess; guess ends your turn. Keep text short."
)

TOOLCALL_PROMPT = RULES + " Call one tool at a time."


class SweepError(RuntimeError):
    pass


def load_tasks(cache: Path, split: str) -> list[dict]:
    path = Path(cache) / "tasks" / f"{split}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def lock_outdir(out: Path) -> Path:
    """Claim `out` for one sweep. Raises if another sweep holds or held it."""
    out.mkdir(parents=True, exist_ok=True)
    lock = out / ".sweep.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as e:
        raise SweepError(f"{out} already has a sweep (lock {lock}); use a new output directory") from e
    with os.fdopen(fd, "w") as f:
        f.write(str(os.getpid()))
    return lock


def check_adapter_base(adapter_dir, base: str) -> None:
    """Refuse a LoRA adapter trained on another base. FineEnvs: vLLM served 2B adapters on a 4B
    base without complaint, and all four scores of that run were silently invalid."""
    cfg = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    got = cfg.get("base_model_name_or_path")
    if got != base:
        raise SweepError(f"adapter {adapter_dir} was trained on base {got!r}, not {base!r}; refusing to serve")


def check_served_model(models_payload: dict, expected: str) -> None:
    served = [m.get("id") for m in models_payload.get("data", [])]
    if expected not in served and expected.split(":")[0] not in served:  # HF router: "model:provider"
        raise SweepError(f"endpoint serves {served}, not {expected}; refusing to run")


def missing_finish_rate(records: list[dict]) -> float:
    calls = [f for r in records for f in r.get("finish", [])]
    if not calls:
        return 1.0
    return sum(1 for f in calls if not f.get("finish_reason")) / len(calls)


def validate_sweep(records: list[dict]) -> dict:
    """Status written next to a sweep's results. `valid` False means: discard and rerun."""
    rate = missing_finish_rate(records)
    return {"episodes": len(records), "missing_finish_rate": round(rate, 4),
            "valid": rate <= MAX_MISSING_FINISH,
            "reason": None if rate <= MAX_MISSING_FINISH else
            f"{rate:.1%} of model calls had no finish_reason (limit {MAX_MISSING_FINISH:.0%})"}
