"""Country-weighted sampling, leak-free grid-cell split, and the public task-index format.

Pool rows (from harvest.py) look like:
    {"seq": str, "image_id": str, "lat": float, "lon": float, "country": str, "cell": str, ...}

Usage:
    python -m data.build_splits            # cache/pool.jsonl -> cache/chosen.jsonl
"""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import yaml


def local_id(mapillary_id: str) -> str:
    """Opaque 12-char id for a Mapillary image. The model and the index only ever see this."""
    return hashlib.sha1(str(mapillary_id).encode()).hexdigest()[:12]


def sample_country_weighted(
    rows: list[dict], n: int, seed: int, max_per_cell: int | None = None
) -> list[dict]:
    """Pick up to `n` rows giving each country an equal share (round-robin over countries).

    Countries that run out drop out of the rotation, so their share goes to the rest.
    `max_per_cell` caps rows taken from one grid cell, which spreads picks within big countries.
    """
    rng = random.Random(seed)
    by_country: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_country[r["country"]].append(r)
    countries = sorted(by_country)
    rng.shuffle(countries)
    queues = {}
    for c in countries:
        q = sorted(by_country[c], key=lambda r: (r["seq"], r["image_id"]))
        rng.shuffle(q)
        queues[c] = q

    picked: list[dict] = []
    per_cell: Counter = Counter()
    active = list(countries)
    while len(picked) < n and active:
        still = []
        for c in active:
            if len(picked) >= n:
                still.append(c)
                continue
            q = queues[c]
            while q:
                r = q.pop()
                if max_per_cell is None or per_cell[r["cell"]] < max_per_cell:
                    picked.append(r)
                    per_cell[r["cell"]] += 1
                    break
            if q:
                still.append(c)
        active = still
    return picked


def split_by_cell(rows: list[dict], eval_n: int, seed: int) -> tuple[list[dict], list[dict]]:
    """Assign whole grid cells to eval until it holds at least `eval_n` rows; the rest is train."""
    rng = random.Random(seed)
    cells = sorted({r["cell"] for r in rows})
    rng.shuffle(cells)
    by_cell: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cell[r["cell"]].append(r)
    eval_cells: set[str] = set()
    count = 0
    for cell in cells:
        if count >= eval_n:
            break
        eval_cells.add(cell)
        count += len(by_cell[cell])
    train = [r for r in rows if r["cell"] not in eval_cells]
    ev = [r for r in rows if r["cell"] in eval_cells]
    return train, ev


def select_tasks(train: list[dict], ev: list[dict], train_n: int, eval_n: int,
                 buffer_km: float, min_sep_km: float) -> tuple[list[dict], list[dict]]:
    """Final task sets. Eval is fixed first; a train task is kept only if it is at least
    `buffer_km` from every eval task (grid cells alone let neighbours sit across a cell border)
    and at least `min_sep_km` from every train task already kept (same street, other sequence).
    Order is by local id, so the result does not depend on fetch order."""
    from geo_rlm.geo import haversine_km

    def key(t: dict) -> str:
        return local_id(t["start_image"])

    ev_out = sorted(ev, key=key)[:eval_n]
    tr_out: list[dict] = []
    for t in sorted(train, key=key):
        if len(tr_out) >= train_n:
            break
        if any(haversine_km(t["lat"], t["lon"], e["lat"], e["lon"]) < buffer_km for e in ev_out):
            continue
        if any(haversine_km(t["lat"], t["lon"], k["lat"], k["lon"]) < min_sep_km for k in tr_out):
            continue
        tr_out.append(t)
    return tr_out, ev_out


def to_index_line(task: dict) -> dict:
    """Public task-index line. Mapillary image and sequence ids are replaced by local ids."""
    return {
        "task_id": task["task_id"],
        "lat": task["lat"],
        "lon": task["lon"],
        "country": task["country"],
        "cell": task["cell"],
        "start": local_id(task["start_image"]),
        "seq": [local_id(i) for i in task["seq_images"]],
        "start_idx": task["start_idx"],
        "heading0": task["heading0"],
        "headings": task["headings"],
        "steps_m": task.get("steps_m", []),
    }


def main() -> None:
    cfg = yaml.safe_load(Path("data/config.yaml").read_text())
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="cache/pool.jsonl")
    ap.add_argument("--out", default="cache/chosen.jsonl")
    args = ap.parse_args()

    rows = [json.loads(line) for line in Path(args.pool).read_text().splitlines() if line]
    total = cfg["train_n"] + cfg["eval_n"]
    picked = sample_country_weighted(
        rows, n=int(total * cfg["oversample"]), seed=cfg["seed"], max_per_cell=cfg["max_per_cell"]
    )
    eval_target = int(cfg["eval_n"] * cfg["oversample"])
    train, ev = split_by_cell(picked, eval_n=eval_target, seed=cfg["seed"])
    with open(args.out, "w") as f:
        for split, rs in (("train", train), ("eval", ev)):
            for r in rs:
                f.write(json.dumps({**r, "split": split}) + "\n")
    print(f"pool {len(rows)}  countries {len({r['country'] for r in rows})}  picked {len(picked)}  "
          f"train {len(train)}  eval {len(ev)}  -> {args.out}")


if __name__ == "__main__":
    main()
