"""GeoRLM tools as Python functions for Prime Agent's kernel.

Env actions (look, zoom, move, pin, guess) cost budget and return a View; each new view is shown
to the model automatically, as in the reference game. read() hands code the image as a PIL
object, attach() shows any image (an earlier view, a crop, a composite...) again. read(), history() and status() are
free; attach(), place() and map() share 24 free uses. Images go through Prime Agent's attachment display because its MCP
bridge drops image results.

Config (set by the episode driver): GEO_RLM_URL, GEO_RLM_EPISODE.
Optional: GEO_RLM_AUTO_ATTACH=0 stops new views being shown automatically.
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

ATTACHMENT = "application/vnd.prime-agent.attachment+json"
MAX_DIMENSION, MAX_DATA_CHARS = 1200, 350_000  # Prime Agent's attachment limits

__all__ = ["View", "look", "zoom", "move", "pin", "place", "map", "guess", "read", "attach", "history", "status"]


@dataclass
class View:
    """Result of an env action. `view_id` is None when the action produced no image."""

    text: str
    view_id: int | None
    actions_left: int
    done: bool

    def __repr__(self) -> str:
        vid = f"view {self.view_id}: " if self.view_id is not None else ""
        return f"<{vid}{self.text}>"

    __str__ = __repr__


_history: list[dict] = []
_images: dict[int, Any] = {}
_status: dict[str, Any] = {"actions_left": None, "done": False}


def _reset_local_state() -> None:
    _history.clear()
    _images.clear()
    _status.update(actions_left=None, done=False)


def _cfg() -> tuple[str, str]:
    url = os.environ.get("GEO_RLM_URL", "http://127.0.0.1:8000").rstrip("/")
    eid = os.environ.get("GEO_RLM_EPISODE")
    if not eid:
        raise RuntimeError("GEO_RLM_EPISODE is not set; the episode driver sets it")
    return url, eid


def _post(path: str, body: dict) -> dict:
    url, _ = _cfg()
    req = urllib.request.Request(f"{url}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"observation": {"text": f"Error: request rejected ({e.code})", "actions_left": _status["actions_left"]},
                "done": _status["done"], "reward": None}


def _decode(b64: str):
    from PIL import Image

    with Image.open(io.BytesIO(base64.b64decode(b64))) as im:
        return im.convert("RGB")


def _step(op: str, args: dict) -> dict:
    _, eid = _cfg()
    return _post("/step", {"action": {"op": op, "args": args, "episode_id": eid}})


async def _act(op: str, args: dict) -> View:
    r = _step(op, args)
    obs = r.get("observation", {})
    view = View(text=obs.get("text", ""), view_id=obs.get("view_id"),
                actions_left=obs.get("actions_left") or 0, done=bool(r.get("done")))
    _status.update(actions_left=view.actions_left, done=view.done)
    if obs.get("image_b64") and view.view_id is not None:
        _images[view.view_id] = _decode(obs["image_b64"])
    _history.append({"action": op, "args": args, "text": view.text, "view_id": view.view_id})
    if view.view_id is not None and os.environ.get("GEO_RLM_AUTO_ATTACH", "1") != "0":
        await _show([view], caption="", counted=False)  # a new view is part of the action that made it
    return view


async def look(heading: float, pitch: float = 0.0) -> View:
    """Turn the camera to compass `heading` (0 = north, 90 = east) and `pitch` (-60..60).
    Costs 1 action (0.01)."""
    return await _act("look", {"heading": heading, "pitch": pitch})


async def zoom(fov: float) -> View:
    """Set the field of view in degrees (10 = zoomed in, 120 = wide). Costs 1 action (0.01)."""
    return await _act("zoom", {"fov": fov})


async def move(direction: str, meters: float = 10.0) -> View:
    """Walk "forward" or "backward" along the road about `meters` (0-500, default 10); tells you
    how far you actually went. Costs 1 action (0.05)."""
    return await _act("move", {"direction": direction, "meters": meters})


async def pin(lat: float, lon: float) -> View:
    """Check a candidate coordinate: names its country and nearest town and shows a border map.
    Says nothing about how close it is to the answer. Costs 1 action (0.02)."""
    return await _act("pin", {"lat": lat, "lon": lon})


async def place(lat: float, lon: float) -> View:
    """Names the country and nearest town at a coordinate, without pinning it. Says nothing
    about the answer. Free (shares the 24 free uses with attach and map)."""
    return await _act("place", {"lat": lat, "lon": lon})


async def map(lat: float | None = None, lon: float | None = None) -> View:  # noqa: A001
    """Border map centred on (lat, lon), or on your last pin, with all your pins marked.
    Free (shares the 24 free uses with attach and place)."""
    args = {} if lat is None and lon is None else {"lat": lat, "lon": lon}
    return await _act("map", args)


async def guess(lat: float, lon: float) -> View:
    """Submit your final answer. Ends the round and your turn. Free, and allowed after the budget is spent."""
    view = await _act("guess", {"lat": lat, "lon": lon})
    if view.done:
        try:  # no summary call after the round is scored
            import rlm
            await rlm.end_turn()
        except Exception:  # noqa: BLE001 - hosts without end_turn just carry on
            pass
    return view


def _view_id(x: Any) -> int | None:
    if isinstance(x, View):
        return x.view_id
    if isinstance(x, int):
        return x
    return None


async def read(view: View | int):
    """The view's image as a PIL image for your code. Free; nothing is shown to you."""
    vid = _view_id(view)
    if vid is None:
        raise ValueError("read() takes a View or a view_id")
    if vid not in _images:
        r = _step("view", {"view_id": vid})
        b64 = r.get("observation", {}).get("image_b64")
        if not b64:
            raise ValueError(f"no image for view {vid}")
        _images[vid] = _decode(b64)
    return _images[vid].copy()


def _fit(image) -> tuple[str, str]:
    image = image.convert("RGB")
    limit = MAX_DIMENSION
    while True:
        frame = image.copy()
        frame.thumbnail((limit, limit))
        for quality in (85, 75, 60, 48, 36):
            buf = io.BytesIO()
            frame.save(buf, "JPEG", quality=quality)
            data = base64.b64encode(buf.getvalue()).decode("ascii")
            if len(data) <= MAX_DATA_CHARS:
                return "image/jpeg", data
        limit = int(limit * 0.75)


async def attach(*images: Any, caption: str = "") -> str:
    """Show images to yourself: Views, view ids, or PIL images (crops, composites...).
    The first 24 images per round are free; after that each costs one action (0.01)."""
    return await _show(list(images), caption=caption, counted=True)


async def _show(images: list, caption: str, counted: bool) -> str:
    from PIL import Image

    from rlm import emit

    shown = []
    for n, item in enumerate(images):
        if counted:
            obs = _step("show", {}).get("observation", {})
            if obs.get("actions_left") is not None:
                _status["actions_left"] = obs["actions_left"]
            if str(obs.get("text", "")).startswith("Error"):
                raise RuntimeError(obs["text"])
        if isinstance(item, Image.Image):
            img, label = item, f"image {n}"
        else:
            vid = _view_id(item)
            if vid is None:
                raise ValueError("attach() takes Views, view ids or PIL images")
            img, label = await read(vid), f"view {vid}"
        mime, data = _fit(img)
        text = f"{label}{' - ' + caption if caption else ''} ({img.size[0]}x{img.size[1]})"
        emit({ATTACHMENT: {"mime_type": mime, "data": data, "path": f"georlm://{label.replace(' ', '/')}"},
              "text/plain": text})
        shown.append(label)
    return f"Attached {', '.join(shown)}"


def history() -> list[dict]:
    """Every env action this episode, oldest first: action, args, text, view_id. Free."""
    return [dict(h) for h in _history]


def status() -> dict:
    """{'actions_left': int, 'done': bool}. Free."""
    if _status["actions_left"] is None:
        r = _step("view", {"view_id": 0})  # free; carries the episode's budget and done flag
        obs = r.get("observation", {})
        if obs.get("actions_left") is not None:
            _status.update(actions_left=obs["actions_left"], done=bool(r.get("done")))
    return {"actions_left": _status["actions_left"], "done": _status["done"]}
