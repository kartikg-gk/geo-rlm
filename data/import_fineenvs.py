"""Use FineEnvs' own task splits, so our scores compare with their published baselines.

Source: Hugging Face dataset FineEnvs/geoguesser-tasks (CC BY-SA 4.0), pinned revision below.
Eval: all 200 tasks of `eval_pano_v3.jsonl`, unchanged (their board: Qwen3.5-4B base 0.4825).
Train: a seeded subset of `train_pano_v3.jsonl` (3,452 tasks / ~80k frames is ~35 GB of
imagery; their run 1 trained one task per step, so 250 steps touch 250 tasks).

Their split rules hold for the subset: no shared sequence between splits, no train task within
1 km of an eval task. Truth is the start frame's coordinates, as theirs. Mapillary ids,
sequence and contributor stay out of the index the env reads (frames are named by local_id);
credits go to data/attribution.jsonl.

    python -m data.import_fineenvs --train-n 500 --workers 8
"""

import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import random
import shutil
from pathlib import Path

from PIL import Image

from data.build_splits import local_id
from data.fetch_frames import save_original
from data.mapillary import Mapillary, load_token
from geo_rlm.geo import country_of, grid_cell, haversine_km

REPO = "FineEnvs/geoguesser-tasks"
REVISION = "d47fbdf0a69bc0c32e1a5d7006144e47cf7f684b"
SRC = Path("cache/fineenvs_tasks")
BATCH = 50
MIN_FREE_GB = 3.0  # stop fetching before the disk fills (other work shares this drive)


def disk_ok(path: str = ".") -> bool:
    return shutil.disk_usage(path).free / 2**30 >= MIN_FREE_GB


def convert_task(t: dict) -> tuple[dict, list[dict]]:
    """One FineEnvs task -> (our index line, attribution rows)."""
    frames = t["frames"]
    s = t["start_frame"]
    lat, lon = frames[s]["lat"], frames[s]["lon"]
    line = {
        "task_id": t["task_id"], "lat": lat, "lon": lon,
        "country": country_of(round(lat, 4), round(lon, 4)),
        "cell": grid_cell(lat, lon),
        "start": local_id(frames[s]["image_id"]),
        "seq": [local_id(f["image_id"]) for f in frames],
        "start_idx": s,
        "heading0": float(frames[s].get("compass_angle") or 0.0),
        "headings": [float(f.get("compass_angle") or 0.0) for f in frames],
        "steps_m": [round(haversine_km(a["lat"], a["lon"], b["lat"], b["lon"]) * 1000, 1)
                    for a, b in zip(frames, frames[1:])],
    }
    creator = (t.get("attribution") or {}).get("creator_username")
    credits = [{"local_id": local_id(f["image_id"]), "mapillary_id": f["image_id"], "creator": creator,
                "captured_at": f.get("captured_at")} for f in frames]
    return line, credits


def sample_train(tasks: list[dict], n: int, seed: int = 0) -> list[dict]:
    pick = random.Random(seed).sample(range(len(tasks)), min(n, len(tasks)))
    return [tasks[i] for i in sorted(pick)]


def fetch(mly: Mapillary, todo: list[tuple[str, str, str | None, bool]], workers: int) -> dict:
    """todo: (local_id, mapillary_id, their sha256 or None, want_original). Returns stats."""
    pano, hi = Path("cache/panos"), Path("cache/panos_hi")
    pano.mkdir(parents=True, exist_ok=True)
    hi.mkdir(parents=True, exist_ok=True)
    stats = {"frames": 0, "sha_match": 0, "sha_checked": 0, "failed": 0}

    def work(batch):
        out = {"frames": 0, "sha_match": 0, "sha_checked": 0, "failed": 0}
        if not disk_ok():
            out["failed"] += len(batch)
            return out
        details = {str(d["id"]): d for d in mly.images([m for _, m, _, _ in batch])}
        for lid, m, sha, want_hi in batch:
            d = details.get(m)
            path = pano / f"{lid}.jpg"
            if not path.exists():
                if not d or not d.get("thumb_2048_url"):
                    out["failed"] += 1
                    continue
                raw = mly.download(d["thumb_2048_url"])
                im = Image.open(io.BytesIO(raw))
                if abs(im.width / im.height - 2.0) > 0.05:
                    out["failed"] += 1
                    continue
                path.write_bytes(raw)
                if sha:
                    out["sha_checked"] += 1
                    out["sha_match"] += hashlib.sha256(raw).hexdigest() == sha
            out["frames"] += 1
            if want_hi and d:
                save_original(mly, d, hi / f"{lid}.jpg")
        return out

    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    with cf.ThreadPoolExecutor(workers) as pool:
        for i, fut in enumerate(cf.as_completed(pool.submit(work, b) for b in batches), 1):
            try:
                for k, v in fut.result().items():
                    stats[k] += v
            except Exception as exc:  # noqa: BLE001 - rerun resumes
                print(f"batch error: {exc!r}"[:200])
            if i % 10 == 0:
                print(f"{i}/{len(batches)} batches {stats}", flush=True)
            if not disk_ok():
                print(f"STOPPED: under {MIN_FREE_GB} GB free; free space, then rerun to resume", flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--originals", choices=["start", "all", "none"], default="none",
                    help="pre-cache originals; default none: the env fetches them lazily on first zoom, as FineEnvs")
    ap.add_argument("--out", type=Path, default=Path("data/tasks"))
    args = ap.parse_args()

    load = lambda f: [json.loads(x) for x in (SRC / f).read_text(encoding="utf-8").splitlines() if x.strip()]  # noqa: E731
    ev, tr = load("eval_pano_v3.jsonl"), sample_train(load("train_pano_v3.jsonl"), args.train_n, args.seed)

    todo, credits, out = [], [], {}
    for split, tasks in (("eval", ev), ("train", tr)):
        lines = []
        for t in tasks:
            line, cr = convert_task(t)
            lines.append(line)
            credits += cr
            sha = t.get("meta", {}).get("sha256", {})
            for k, f in enumerate(t["frames"]):
                want_hi = args.originals == "all" or (args.originals == "start" and k == t["start_frame"])
                todo.append((local_id(f["image_id"]), f["image_id"], sha.get(f["image_id"]), want_hi))
        out[split] = lines
    todo = sorted(set(todo))
    print(f"eval {len(ev)} / train {len(tr)} tasks; {len(todo)} frames")
    stats = fetch(Mapillary(load_token()), todo, args.workers)
    print("fetch", stats)

    have = {p.stem for p in Path("cache/panos").glob("*.jpg")}
    for split, lines in out.items():
        complete = [x for x in lines if all(s in have for s in x["seq"])]
        print(f"{split}: {len(complete)}/{len(lines)} tasks with every frame")
        if split == "eval" and len(complete) != len(lines):
            raise SystemExit("eval must be complete to compare with FineEnvs; rerun to resume")
        text = "".join(json.dumps(x) + "\n" for x in complete)
        for d in (args.out, Path("cache/tasks")):  # committed copy + the copy env server and drivers read
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{split}.jsonl").write_text(text)
    ids = {c["local_id"]: c["mapillary_id"] for c in credits}
    keep = {x for lines in out.values() for t in lines for x in t["seq"]}
    # env-side map for lazy originals (geo_rlm.originals); never shipped to the agent
    Path("cache/tasks/frames.json").write_text(json.dumps({k: ids[k] for k in keep if k in ids}))
    Path("data/attribution.jsonl").write_text("".join(json.dumps(c) + "\n" for c in
                                                      {c["local_id"]: c for c in credits}.values()))
    (args.out / "SOURCE.txt").write_text(f"{REPO}@{REVISION} (CC BY-SA 4.0); train subset n={args.train_n} "
                                         f"seed={args.seed}\n")



BUCKET = "https://huggingface.co/buckets/FineEnvs/geoguesser-panos/resolve/panos"


def fetch_from_bucket(workers: int = 16, train_n: int = 500, seed: int = 0) -> dict:
    """Replace cache/panos frames with FineEnvs' own mirrored 2048 files, verified against the
    sha256 in their task index, so imagery is byte-identical to what their scores used."""
    import urllib.request

    load = lambda f: [json.loads(x) for x in (SRC / f).read_text(encoding="utf-8").splitlines() if x.strip()]  # noqa: E731
    tasks = load("eval_pano_v3.jsonl") + sample_train(load("train_pano_v3.jsonl"), train_n, seed)
    todo = sorted({(f["image_id"], t.get("meta", {}).get("sha256", {}).get(f["image_id"]))
                   for t in tasks for f in t["frames"]})
    pano = Path("cache/panos")
    stats = {"ok": 0, "sha_mismatch": 0, "missing": 0, "no_sha": 0}

    def one(item):
        iid, sha = item
        path = pano / f"{local_id(iid)}.jpg"
        if sha and path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha:
            return "ok"
        if not disk_ok():
            return "missing"
        try:
            raw = urllib.request.urlopen(f"{BUCKET}/{iid}.jpg", timeout=60).read()
        except Exception:  # noqa: BLE001 - keep the Mapillary copy already on disk
            return "missing"
        if sha is None:
            path.write_bytes(raw)
            return "no_sha"
        if hashlib.sha256(raw).hexdigest() != sha:
            return "sha_mismatch"
        path.write_bytes(raw)
        return "ok"

    with cf.ThreadPoolExecutor(workers) as pool:
        for i, r in enumerate(pool.map(one, todo), 1):
            stats[r] += 1
            if i % 1000 == 0:
                print(f"{i}/{len(todo)} {stats}", flush=True)
    return stats



if __name__ == "__main__":
    import sys
    if "--from-bucket" in sys.argv:
        print(fetch_from_bucket())
    else:
        main()
