"""Leak audit of the committed split (data/tasks): shared frames, shared sequences, eval->train
distance, contributor cap, missing frames. Exits non-zero on a violation of FineEnvs' own rules
(no shared sequence, no train task within 1 km of an eval task) or on missing imagery.

    python -m data.audit_split
"""

import collections
import json
import sys
from pathlib import Path

import numpy as np

from data.build_splits import local_id

MIN_KM = 1.0  # FineEnvs' buffer


def load(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def min_km(a: list[dict], b: list[dict]) -> np.ndarray:
    def xyz(ts):
        la, lo = np.radians([t["lat"] for t in ts]), np.radians([t["lon"] for t in ts])
        return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1)
    return np.degrees(np.arccos(np.clip(xyz(a) @ xyz(b).T, -1, 1).max(1))) * 111.195


def main() -> int:
    tr, ev = load(Path("data/tasks/train.jsonl")), load(Path("data/tasks/eval.jsonl"))
    att = {r["local_id"]: r for r in load(Path("data/attribution.jsonl"))}
    bad = []
    shared_frames = {s for t in tr for s in t["seq"]} & {s for t in ev for s in t["seq"]}
    if shared_frames:
        bad.append(f"{len(shared_frames)} frames in both splits")
    seqs = {}
    src = Path("cache/fineenvs_tasks")
    if src.exists():  # sequence ids live only in the source files, never in the env's index
        for f in ("train_pano_v3.jsonl", "eval_pano_v3.jsonl"):
            for t in load(src / f):
                seqs[local_id(t["frames"][t["start_frame"]]["image_id"])] = t["sequence_id"]
        shared_seq = {seqs.get(t["start"]) for t in tr} & {seqs.get(t["start"]) for t in ev} - {None}
        if shared_seq:
            bad.append(f"{len(shared_seq)} sequences in both splits")
    d = min_km(ev, tr)
    if d.min() < MIN_KM:
        bad.append(f"eval task {d.min():.2f} km from a train task (< {MIN_KM} km)")
    missing = sum(not Path(f"cache/panos/{s}.jpg").exists() for t in tr + ev for s in t["seq"])
    if missing:
        bad.append(f"{missing} frames missing from cache/panos")
    cap = {s: max(collections.Counter(att.get(t["start"], {}).get("creator") for t in ts).values())
           for s, ts in (("train", tr), ("eval", ev))}
    shared_creators = sum(att.get(t["start"], {}).get("creator") in
                          {att.get(x["start"], {}).get("creator") for x in tr} for t in ev)
    print(f"train {len(tr)} / eval {len(ev)}; shared frames {len(shared_frames)}; min eval->train "
          f"{d.min():.2f} km (median {np.median(d):.1f}); under 10 km: {(d < 10).sum()}; missing frames {missing}; "
          f"max tasks/contributor {cap}; eval tasks sharing a contributor with train {shared_creators}")
    for b in bad:
        print("VIOLATION:", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
