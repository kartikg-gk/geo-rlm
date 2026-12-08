"""Rendering: perspective crops from equirectangular panoramas, and the pin map.

Yaw convention: 0 = panorama centre, positive = to the right (clockwise seen from above),
so an absolute compass heading h maps to yaw h - frame_heading.
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

FOV_MIN, FOV_MAX = 10.0, 120.0
PITCH_MIN, PITCH_MAX = -60.0, 60.0
VIEW_PX = 448
ASSETS = Path(__file__).parent / "assets"


def wrap_deg(a: float) -> float:
    """Wrap an angle to [-180, 180)."""
    return (a + 180.0) % 360.0 - 180.0


def clamp_fov(fov: float) -> float:
    return float(min(FOV_MAX, max(FOV_MIN, fov)))


def perspective(pano: Image.Image, yaw_deg: float, pitch_deg: float = 0.0,
                fov_deg: float = 90.0, px: int = VIEW_PX) -> Image.Image:
    """Square perspective view looking `yaw_deg` right of the panorama centre."""
    import py360convert

    out = py360convert.e2p(
        np.asarray(pano.convert("RGB")),
        fov_deg=clamp_fov(fov_deg),
        u_deg=wrap_deg(yaw_deg),
        v_deg=float(min(PITCH_MAX, max(PITCH_MIN, pitch_deg))),
        out_hw=(px, px),
    )
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


@lru_cache(maxsize=1)
def _countries() -> list[tuple[str, list[np.ndarray]]]:
    data = json.loads((ASSETS / "ne_110m_admin_0_countries.geojson").read_text(encoding="utf-8"))
    out = []
    for f in data["features"]:
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        rings = [np.asarray(p[0]) for p in polys]
        out.append((f["properties"].get("NAME", ""), rings))
    return out


def pin_map(lat: float, lon: float, px: int = VIEW_PX, span_deg: float = 40.0,
            others: list[tuple[float, float]] | None = None) -> Image.Image:
    """Map of country borders around a point. Shows the point and the model's own earlier pins
    (`others`), never the answer."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(px / 100, px / 100), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_facecolor("#cfe3f3")
    for _name, rings in _countries():
        for ring in rings:
            ax.fill(ring[:, 0], ring[:, 1], facecolor="#f2efe6", edgecolor="#555555", linewidth=0.6)
    half = span_deg / 2
    ax.set_xlim(lon - half, lon + half)
    ax.set_ylim(max(-90, lat - half / 2), min(90, lat + half / 2))
    for olat, olon in others or []:
        ax.plot([olon], [olat], marker="o", markersize=6, color="#1f4e9a", markeredgecolor="white")
    ax.plot([lon], [lat], marker="o", markersize=9, color="#d62728", markeredgecolor="white")
    ax.text(0.02, 0.02, f"centre {lat:.2f}, {lon:.2f}", transform=ax.transAxes, fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})
    ax.set_xticks([]); ax.set_yticks([])
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])
    plt.close(fig)
    return img.resize((px, px))
