"""Turn chosen sequences into tasks: pick a start frame, keep panoramic neighbours, download frames.

Reads cache/chosen.jsonl (from build_splits). Writes:
    cache/panos/<local_id>.jpg       equirectangular frames (thumb_2048)
    cache/tasks/{train,eval}.jsonl   public task index (local ids only)
    data/attribution.jsonl           creator credits for the README (never shown to the model)

Usage:
    python -m data.fetch_frames --limit 10     # smoke run
    python -m data.fetch_frames                # until train_n / eval_n reached
"""

import argparse
import concurrent.futures as cf
import io
import json
import random
from pathlib import Path

import yaml
from PIL import Image

from data.build_splits import local_id, select_tasks, to_index_line
from data.mapillary import Mapillary, load_token
from geo_rlm.geo import country_of, grid_cell, haversine_km


def _point(img: dict) -> tuple[float, float] | None:
    g = img.get("computed_geometry") or img.get("geometry")
    if not g:
        return None
    lon, lat = g["coordinates"]
    return lat, lon


def build_window(ids: list[str], details: dict[str, dict], start_idx: int, max_step_m: float) -> list[str]:
    """Contiguous panoramic frames around `start_idx`, stopping at gaps larger than `max_step_m`."""
    def ok(i: int) -> bool:
        d = details.get(ids[i])
        return bool(d and d.get("is_pano") and d.get("thumb_2048_url") and _point(d))

    if not ok(start_idx):
        return []
    window = [ids[start_idx]]
    for step in (-1, 1):
        prev = start_idx
        i = start_idx + step
        while 0 <= i < len(ids) and abs(i - start_idx) <= len(ids) and ids[i] in details:
            if not ok(i):
                break
            a, b = _point(details[ids[prev]]), _point(details[ids[i]])
            if haversine_km(*a, *b) * 1000 > max_step_m:
                break
            if step < 0:
                window.insert(0, ids[i])
            else:
                window.append(ids[i])
            prev = i
            i += step
    return window


HI_RES_WIDTH = 4096


def save_original(mly: Mapillary, detail: dict, path: Path) -> None:
    """Cache the start frame's original panorama at 4096x2048 for zoomed views (best effort)."""
    if path.exists() or not detail.get("thumb_original_url"):
        return
    try:
        im = Image.open(io.BytesIO(mly.download(detail["thumb_original_url"]))).convert("RGB")
    except Exception:  # noqa: BLE001 - zoom falls back to the 2048 frame
        return
    if abs(im.width / im.height - 2.0) > 0.05 or im.width <= 2048:  # no better than the 2048 frame
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if im.width > HI_RES_WIDTH:
        im = im.resize((HI_RES_WIDTH, HI_RES_WIDTH // 2), Image.Resampling.LANCZOS)
    im.save(path, quality=88)


def make_task(mly: Mapillary, row: dict, cfg: dict, pano_dir: Path, hi_dir: Path) -> tuple[dict, list[dict]] | None:
    """Return (task, attribution rows) for one chosen sequence, or None if it fails a check."""
    ids = mly.sequence_image_ids(row["seq"])
    k = cfg["neighbours"]
    if len(ids) < 2 * k + 1:
        return None
    rng = random.Random(f"{cfg['seed']}-{row['seq']}")
    start_idx = rng.randint(k, len(ids) - 1 - k)
    span = ids[start_idx - k: start_idx + k + 1]
    details = {str(d["id"]): d for d in mly.images(span)}
    window = build_window(ids, details, start_idx, cfg["max_step_m"])
    if len(window) < 2:
        return None
    start = ids[start_idx]
    lat, lon = _point(details[start])

    credits = []
    for mid in window:
        path = pano_dir / f"{local_id(mid)}.jpg"
        if not path.exists():
            raw = mly.download(details[mid]["thumb_2048_url"])
            im = Image.open(io.BytesIO(raw))
            if abs(im.width / im.height - 2.0) > 0.05:  # not equirectangular
                return None
            path.write_bytes(raw)
        creator = details[mid].get("creator") or {}
        credits.append({"local_id": local_id(mid), "mapillary_id": mid,
                        "creator": creator.get("username"), "captured_at": details[mid].get("captured_at")})

    task = {
        "lat": round(lat, 6), "lon": round(lon, 6),
        "country": country_of(round(lat, 4), round(lon, 4)),
        "cell": grid_cell(lat, lon, cfg["cell_deg"]),
        "start_image": start, "seq_images": window, "start_idx": window.index(start),
        "heading0": float(details[start].get("computed_compass_angle") or 0.0),
        "headings": [float(details[m].get("computed_compass_angle") or 0.0) for m in window],
        "steps_m": [round(haversine_km(*_point(details[a]), *_point(details[b])) * 1000, 1)
                    for a, b in zip(window, window[1:])],
    }
    save_original(mly, details[start], hi_dir / f"{local_id(start)}.jpg")
    return task, credits


def main() -> None:
    cfg = yaml.safe_load(Path("data/config.yaml").read_text())
    ap = argparse.ArgumentParser()
    ap.add_argument("--chosen", default="cache/chosen.jsonl")
    ap.add_argument("--limit", type=int, default=None, help="process at most N chosen rows (smoke)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    rows = [json.loads(line) for line in Path(args.chosen).read_text().splitlines() if line]
    if args.limit:
        rows = rows[: args.limit]
    split_cells = {s: {r["cell"] for r in rows if r["split"] == s} for s in ("train", "eval")}
    want = {"train": cfg["train_n"], "eval": cfg["eval_n"]}
    pano_dir = Path("cache/panos"); pano_dir.mkdir(parents=True, exist_ok=True)
    hi_dir = Path("cache/panos_hi"); hi_dir.mkdir(parents=True, exist_ok=True)
    Path("cache/tasks").mkdir(parents=True, exist_ok=True)

    mly = Mapillary(load_token())
    kept: dict[str, list[dict]] = {"train": [], "eval": []}
    credits_by_task: dict[str, list[dict]] = {}
    stats = {"ok": 0, "failed": 0, "error": 0, "cell_leak": 0}

    def work(row):
        return row, make_task(mly, row, cfg, pano_dir, hi_dir)

    with cf.ThreadPoolExecutor(args.workers) as pool:
        for i, fut in enumerate(cf.as_completed(pool.submit(work, r) for r in rows), 1):
            try:
                row, res = fut.result()
            except Exception as exc:  # noqa: BLE001 - a bad sequence must not stop the build
                stats["error"] += 1
                print(f"error: {exc!r}"[:200])
                continue
            if res is None:
                stats["failed"] += 1
                continue
            task, cr = res
            split = row["split"]
            other = "eval" if split == "train" else "train"
            if task["cell"] in split_cells[other]:  # exact position moved it into the other split's cell
                stats["cell_leak"] += 1
                continue
            kept[split].append(task)
            credits_by_task[task["start_image"]] = cr
            stats["ok"] += 1
            if i % 50 == 0:
                print(f"{i}/{len(rows)} {stats} train {len(kept['train'])} eval {len(kept['eval'])}")

    final_train, final_eval = select_tasks(kept["train"], kept["eval"], want["train"], want["eval"],
                                           cfg["eval_buffer_km"], cfg["train_min_sep_km"])
    final = {"train": final_train, "eval": final_eval}
    credits = [c for t in final_train + final_eval for c in credits_by_task[t["start_image"]]]
    for split, tasks in final.items():
        with open(f"cache/tasks/{split}.jsonl", "w") as f:
            for n, t in enumerate(tasks):
                f.write(json.dumps(to_index_line({**t, "task_id": f"{split}-{n:04d}"})) + "\n")
    with open("data/attribution.jsonl", "w") as f:
        for c in sorted(credits, key=lambda c: c["local_id"]):
            f.write(json.dumps(c) + "\n")
    print(f"done {stats}  candidates train {len(kept['train'])} eval {len(kept['eval'])}  "
          f"final train {len(final_train)} eval {len(final_eval)}")


if __name__ == "__main__":
    main()
