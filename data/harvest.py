"""Harvest a pool of panoramic sequences from Mapillary coverage vector tiles.

One z6 tile of the `sequence` layer lists every sequence crossing ~600 km of ground, each with
`is_pano` and an anchor `image_id`, so a whole-world pass is a few thousand requests instead of
millions of small searches. Only panoramic sequences are kept; their approximate position comes
from the first vertex of the (simplified) line. Exact positions are fetched later, per image.

Usage:
    python -m data.harvest                       # world, lat band from config
    python -m data.harvest --bbox -10 35 30 60   # lon/lat box (west south east north)
Output: cache/pool.jsonl (appends; tiles already done are listed in cache/pool_tiles.txt)
"""

import argparse
import concurrent.futures as cf
import json
import math
from pathlib import Path

import mapbox_vector_tile
import yaml

from data.mapillary import Mapillary, load_token
from geo_rlm.geo import countries_of, grid_cell


def tile_pixel_to_lonlat(z: int, x: int, y: int, px: float, py: float, extent: int = 4096) -> tuple[float, float]:
    """Tile-local pixel (y pointing up, as mapbox_vector_tile decodes) to (lon, lat)."""
    n = 2 ** z
    fx = x + px / extent
    fy = y + (1 - py / extent)
    lon = fx / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * fy / n))))
    return lon, lat


def tiles_in_lat_band(z: int, south: float, north: float,
                      west: float = -180.0, east: float = 180.0) -> list[tuple[int, int]]:
    """All (x, y) tiles at zoom `z` that intersect the lon/lat box."""
    n = 2 ** z
    out = []
    for y in range(n):
        _, top = tile_pixel_to_lonlat(z, 0, y, 0, 4096)
        _, bottom = tile_pixel_to_lonlat(z, 0, y, 0, 0)
        if bottom > north or top < south:
            continue
        for x in range(n):
            left, _ = tile_pixel_to_lonlat(z, x, 0, 0, 0)
            right, _ = tile_pixel_to_lonlat(z, x, 0, 4096, 0)
            if right < west or left > east:
                continue
            out.append((x, y))
    return out


def _first_vertex(geom: dict) -> tuple[float, float] | None:
    coords = geom.get("coordinates")
    while isinstance(coords, list) and coords and isinstance(coords[0], list):
        coords = coords[0]
    if isinstance(coords, list) and len(coords) == 2 and all(isinstance(c, (int, float)) for c in coords):
        return coords[0], coords[1]
    return None


def pano_rows(raw: bytes, z: int, x: int, y: int) -> list[dict]:
    layer = mapbox_vector_tile.decode(raw).get("sequence")
    if not layer:
        return []
    extent = layer.get("extent", 4096)
    rows = []
    for f in layer["features"]:
        p = f["properties"]
        if p.get("is_pano") not in (True, 1, "true"):
            continue
        v = _first_vertex(f["geometry"])
        if v is None:
            continue
        lon, lat = tile_pixel_to_lonlat(z, x, y, v[0], v[1], extent)
        rows.append({"seq": str(p["id"]), "image_id": str(p["image_id"]), "lat": round(lat, 5),
                     "lon": round(lon, 5), "captured_at": p.get("captured_at"),
                     "quality": p.get("quality_score")})
    return rows


def main() -> None:
    cfg = yaml.safe_load(Path("data/config.yaml").read_text())
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("W", "S", "E", "N"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-tiles", type=int, default=None)
    args = ap.parse_args()

    z = cfg["tile_zoom"]
    if args.bbox:
        w, s, e, n = args.bbox
        tiles = tiles_in_lat_band(z, s, n, w, e)
    else:
        tiles = tiles_in_lat_band(z, cfg["lat_min"], cfg["lat_max"])
    Path("cache").mkdir(exist_ok=True)
    done_path, pool_path = Path("cache/pool_tiles.txt"), Path("cache/pool.jsonl")
    done = set(done_path.read_text().split()) if done_path.exists() else set()
    todo = [t for t in tiles if f"{z}/{t[0]}/{t[1]}" not in done][: args.max_tiles]
    print(f"{len(tiles)} tiles in range, {len(todo)} to fetch")

    mly = Mapillary(load_token())
    total = 0

    def work(t):
        raw = mly.tile(z, *t)
        return t, (pano_rows(raw, z, *t) if raw else [])

    with cf.ThreadPoolExecutor(args.workers) as pool, open(pool_path, "a") as out, open(done_path, "a") as dlog:
        for i, fut in enumerate(cf.as_completed(pool.submit(work, t) for t in todo), 1):
            try:
                t, rows = fut.result()
            except Exception as exc:  # noqa: BLE001 - one bad tile must not stop the harvest
                print(f"tile failed: {exc!r}")
                continue
            if rows:
                ccs = countries_of([(r["lat"], r["lon"]) for r in rows])
                for r, cc in zip(rows, ccs):
                    r["country"] = cc
                    r["cell"] = grid_cell(r["lat"], r["lon"], cfg["cell_deg"])
                    out.write(json.dumps(r) + "\n")
            dlog.write(f"{z}/{t[0]}/{t[1]}\n")
            total += len(rows)
            if i % 50 == 0 or i == len(todo):
                out.flush(); dlog.flush()
                print(f"{i}/{len(todo)} tiles, {total} pano sequences")


if __name__ == "__main__":
    main()
