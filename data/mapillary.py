"""Thin Mapillary v4 client. The token comes from MAPILLARY_TOKEN in the environment or .env."""

import os
import time
from pathlib import Path

import httpx

GRAPH = "https://graph.mapillary.com"
TILE_URL = "https://tiles.mapillary.com/maps/vtp/mly1_public/2/{z}/{x}/{y}"
IMAGE_FIELDS = "id,computed_geometry,geometry,is_pano,thumb_2048_url,thumb_original_url,computed_compass_angle,creator,captured_at,sequence"


def load_token() -> str:
    tok = os.environ.get("MAPILLARY_TOKEN")
    if not tok and Path(".env").exists():
        for line in Path(".env").read_text().splitlines():
            if line.startswith("MAPILLARY_TOKEN="):
                tok = line.split("=", 1)[1].strip()
    if not tok:
        raise SystemExit("MAPILLARY_TOKEN not set (put it in .env)")
    return tok


class Mapillary:
    def __init__(self, token: str, timeout: float = 60.0):
        self.token = token
        self.client = httpx.Client(timeout=timeout, headers={"Authorization": f"OAuth {token}"})

    def _get(self, url: str, params: dict | None = None, retries: int = 3) -> httpx.Response:
        for attempt in range(retries + 1):
            try:
                r = self.client.get(url, params=params)
                if r.status_code == 429 or r.status_code >= 500:
                    raise httpx.HTTPStatusError(f"status {r.status_code}", request=r.request, response=r)
                return r
            except (httpx.HTTPError, httpx.TimeoutException):
                if attempt == retries:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError("unreachable")

    def tile(self, z: int, x: int, y: int) -> bytes | None:
        r = self._get(TILE_URL.format(z=z, x=x, y=y), params={"access_token": self.token})
        return r.content if r.status_code == 200 and r.content else None

    def sequence_image_ids(self, sequence_id: str) -> list[str]:
        r = self._get(f"{GRAPH}/image_ids", params={"sequence_id": sequence_id})
        r.raise_for_status()
        return [d["id"] for d in r.json().get("data", [])]

    def images(self, ids: list[str]) -> list[dict]:
        r = self._get(f"{GRAPH}/images", params={"image_ids": ",".join(ids), "fields": IMAGE_FIELDS})
        r.raise_for_status()
        return r.json().get("data", [])

    def image_detail(self, image_id: str, fields: str = "thumb_original_url") -> dict:
        r = self._get(f"{GRAPH}/{image_id}", params={"fields": fields})
        r.raise_for_status()
        return r.json()

    def download(self, url: str) -> bytes:
        r = self._get(url)
        r.raise_for_status()
        return r.content
