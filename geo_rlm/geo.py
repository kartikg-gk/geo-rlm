"""Geographic helpers: great-circle distance, grid cells for leak-free splits, offline country lookup."""

import math
from functools import lru_cache

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres between two lat/lon points."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def grid_cell(lat: float, lon: float, deg: float = 1.0) -> str:
    """Id of the `deg`-sized lat/lon cell containing the point. Whole cells go to one split."""
    return f"{math.floor(lat / deg)}_{math.floor(lon / deg)}"


def countries_of(points: list[tuple[float, float]]) -> list[str]:
    """Batch `country_of` for many (lat, lon) points; much faster than one call per point."""
    import reverse_geocoder

    if not points:
        return []
    return [r["cc"] for r in reverse_geocoder.search(points, mode=1, verbose=False)]


@lru_cache(maxsize=65536)
def country_of(lat: float, lon: float) -> str:
    """ISO-3166 alpha-2 code of the nearest populated place (offline, GeoNames data)."""
    import reverse_geocoder

    return reverse_geocoder.search([(lat, lon)], mode=1, verbose=False)[0]["cc"]


COMPASS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial great-circle bearing from point 1 to point 2, degrees clockwise from north."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return math.degrees(math.atan2(y, x)) % 360.0


@lru_cache(maxsize=1)
def _country_names() -> dict[str, str]:
    import json
    from pathlib import Path

    path = Path(__file__).parent / "assets" / "ne_110m_admin_0_countries.geojson"
    out = {}
    for f in json.loads(path.read_text(encoding="utf-8"))["features"]:
        p = f["properties"]
        for code in (p.get("ISO_A2_EH"), p.get("ISO_A2")):
            if code and code != "-99":
                out.setdefault(code, p.get("NAME", code))
    return out


def country_name(cc: str) -> str:
    return _country_names().get(cc, cc)


def describe_place(lat: float, lon: float, what: str = "the pin") -> str:
    """What is at a pinned coordinate: country and nearest town (population over 1,000),
    with distance and direction from the pin. Depends only on the pin, never on the answer."""
    import reverse_geocoder

    r = reverse_geocoder.search([(lat, lon)], mode=1, verbose=False)[0]
    tlat, tlon = float(r["lat"]), float(r["lon"])
    km = haversine_km(lat, lon, tlat, tlon)
    where = COMPASS[int(((bearing_deg(lat, lon, tlat, tlon) + 22.5) % 360) // 45)]
    region = f", {r['admin1']}" if r.get("admin1") else ""
    return (f"{country_name(r['cc'])} (nearest-town country); nearest town {r['name']}{region}, "
            f"{round(km)} km {where} of {what}")
