"""Full-resolution originals fetched on first zoom, as FineEnvs' environment does.

FineEnvs keeps only the 2048 frames in its mirror and fetches a frame's original
(`thumb_original_url`, native 5376-7680 px) the first time a view at fov <= 45 needs it,
caching it to disk; a missing original degrades to the 2048 frame. Same here: the env server
holds the Mapillary token and a local_id -> Mapillary id map (cache/tasks/frames.json); the
agent container has neither. Bytes are stored as downloaded (no resize, no re-encode).
"""

import json
import os
import threading
from pathlib import Path


MAX_WIDTH = 7680  # FineEnvs' documented original size; a 96 MP original OOM-killed the env server


class _Graph:
    """Minimal Mapillary Graph client (the env image ships geo_rlm/ only, not data/)."""

    def __init__(self, token: str):
        import httpx
        self.c = httpx.Client(timeout=120, headers={"Authorization": f"OAuth {token}"}, follow_redirects=True)

    def image_detail(self, mid: str) -> dict:
        r = self.c.get(f"https://graph.mapillary.com/{mid}", params={"fields": "thumb_original_url"})
        r.raise_for_status()
        return r.json()

    def download(self, url: str) -> bytes:
        r = self.c.get(url)
        r.raise_for_status()
        return r.content


class OriginalFetcher:
    def __init__(self, id_map: dict[str, str], client=None, token: str | None = None):
        self.id_map = id_map
        self._client = client
        self._token = token
        self._lock = threading.Lock()
        self._inflight: dict[str, threading.Lock] = {}

    def _mly(self):
        if self._client is None:
            self._client = _Graph(self._token)
        return self._client

    def __call__(self, lid: str, dest: Path) -> bool:
        mid = self.id_map.get(lid)
        if not mid:
            return False
        with self._lock:
            lk = self._inflight.setdefault(lid, threading.Lock())
        with lk:  # one download per frame even when several episodes zoom on it at once
            if dest.exists():
                return True
            try:
                import io

                from PIL import Image
                mly = self._mly()
                url = mly.image_detail(mid).get("thumb_original_url")
                if not url:
                    return False
                raw = mly.download(url)
                Image.MAX_IMAGE_PIXELS = None  # size checked just below; we downscale, not refuse
                with Image.open(io.BytesIO(raw)) as im:
                    w, h = im.size
                    if abs(w / h - 2.0) > 0.05 or w <= 2048:  # not equirectangular, or no better than 2048
                        return False
                    big = w > MAX_WIDTH
                    if big:
                        im.draft("RGB", (MAX_WIDTH, MAX_WIDTH // 2))  # cheap JPEG downscale on decode
                        small = im.convert("RGB").resize((MAX_WIDTH, MAX_WIDTH // 2), Image.Resampling.LANCZOS)
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(".part")
                if big:
                    small.save(tmp, "JPEG", quality=92)
                else:
                    tmp.write_bytes(raw)
                os.replace(tmp, dest)
                return True
            except Exception:  # noqa: BLE001 - zoom falls back to the 2048 frame
                return False


def from_env(cache_dir: Path) -> OriginalFetcher | None:
    """Fetcher for the env server, or None when no token or id map is configured."""
    token = os.environ.get("MAPILLARY_TOKEN")
    path = Path(cache_dir) / "tasks" / "frames.json"
    if not token or not path.exists():
        return None
    return OriginalFetcher(json.loads(path.read_text()), token=token)
