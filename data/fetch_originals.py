"""Cache 4096x2048 originals for every frame of every task, not only start frames.

FineEnvs zooms every frame from the original panorama (DESIGN.md: "Zoom needs the original
panorama"); before this, zooming after a move here fell back to the 2048 frame. Same rule as
start frames: only kept when the original is equirectangular and wider than 2048. Resumable.

    python -m data.fetch_originals --workers 8
"""

import argparse
import concurrent.futures as cf
import json
from pathlib import Path

from data.fetch_frames import save_original
from data.mapillary import Mapillary, load_token

BATCH = 50


def frames_needed(tasks_dir: Path, hi_dir: Path, attribution: Path) -> list[str]:
    """Mapillary ids of task frames that have no cached original yet."""
    mid = {}
    for line in attribution.read_text().splitlines():
        r = json.loads(line)
        mid[r["local_id"]] = r["mapillary_id"]
    want = []
    for split in ("train", "eval"):
        for line in (tasks_dir / f"{split}.jsonl").read_text().splitlines():
            for lid in json.loads(line)["seq"]:
                if not (hi_dir / f"{lid}.jpg").exists() and lid in mid:
                    want.append((lid, mid[lid]))
    return sorted(set(want))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    hi_dir = Path("cache/panos_hi")
    hi_dir.mkdir(parents=True, exist_ok=True)
    todo = frames_needed(Path("data/tasks"), hi_dir, Path("data/attribution.jsonl"))[: args.limit]
    print(f"{len(todo)} frames without an original")
    mly = Mapillary(load_token())
    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]

    def work(batch):
        details = {str(d["id"]): d for d in mly.images([m for _, m in batch])}
        for lid, m in batch:
            if m in details:
                save_original(mly, details[m], hi_dir / f"{lid}.jpg")
        return len(batch)

    done = 0
    with cf.ThreadPoolExecutor(args.workers) as pool:
        for fut in cf.as_completed(pool.submit(work, b) for b in batches):
            try:
                done += fut.result()
            except Exception as exc:  # noqa: BLE001 - a failed batch is retried by rerunning
                print(f"batch error: {exc!r}"[:200])
            print(f"{done}/{len(todo)}", flush=True)
    have = sum(1 for _ in hi_dir.glob("*.jpg"))
    print(f"done; {have} originals cached")


if __name__ == "__main__":
    main()
