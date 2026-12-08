"""GeoRLM OpenEnv environment.

Episodes live in a process-wide registry keyed by episode_id, so one episode can be driven from
several connections: an episode driver resets it over HTTP, the agent's kernel reattaches over
/ws (reset with the same episode_id), and the scorer reads GET /episodes/{id} at the end.
OpenEnv's HTTP /reset and /step build a fresh Environment per request; the registry is what
carries state between them.
"""

import base64
import io
import json
import os
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any

from openenv.core.env_server import Environment

from geo_rlm.episode import Episode
from server.models import GeoAction, GeoObservation, GeoState

TTL_S = 3600       # unfinished episode, since its last use (eval rounds time out at 15 min)
DONE_TTL_S = 900   # finished episode: kept only for the scorer's read (training runs ~1,600 rounds)

_lock = threading.Lock()
_registry: dict[str, tuple[Episode, float]] = {}


def reset_registry() -> None:
    with _lock:
        _registry.clear()
    _tasks.cache_clear()
    _fetcher.cache_clear()


def admin_ok(key: str | None) -> bool:
    """True when the key matches GEO_RLM_ADMIN_KEY. With no key configured, admin routes are
    refused (fail closed) unless GEO_RLM_INSECURE_NO_ADMIN=1 (local tests and dev only)."""
    import hmac

    expected = os.environ.get("GEO_RLM_ADMIN_KEY")
    if expected is None:
        return os.environ.get("GEO_RLM_INSECURE_NO_ADMIN") == "1"
    return key is not None and hmac.compare_digest(key, expected)


@lru_cache(maxsize=1)
def _fetcher():
    from geo_rlm.originals import from_env
    return from_env(cache_dir())


def cache_dir() -> Path:
    return Path(os.environ.get("GEO_RLM_CACHE", "cache"))


@lru_cache(maxsize=4)
def _tasks(split: str) -> dict[str, dict]:
    path = cache_dir() / "tasks" / f"{split}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["task_id"]: r for r in rows}


def _put(episode_id: str, ep: Episode) -> None:
    now = time.time()
    with _lock:
        for k in [k for k, (e, t) in _registry.items() if now - t > (DONE_TTL_S if e.done else TTL_S)]:
            del _registry[k]
        _registry[episode_id] = (ep, now)


def get_episode(episode_id: str) -> Episode | None:
    with _lock:
        item = _registry.get(episode_id)
        if item:
            _registry[episode_id] = (item[0], time.time())
        return item[0] if item else None


def _b64(img) -> str | None:
    if img is None:
        return None
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def to_observation(obs: dict, episode_id: str | None) -> GeoObservation:
    return GeoObservation(text=obs["text"], image_b64=_b64(obs["image"]), view_id=obs["view_id"],
                          actions_left=obs["actions_left"], done=obs["done"], reward=obs["reward"],
                          episode_id=episode_id)


def _error(text: str, episode_id: str | None = None) -> GeoObservation:
    return GeoObservation(text=f"Error: {text}", episode_id=episode_id)


class GeoEnv(Environment[GeoAction, GeoObservation, GeoState]):
    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self) -> None:
        super().__init__()
        self.episode_id: str | None = None

    def reset(self, seed: int | None = None, episode_id: str | None = None,
              split: str = "train", task_id: str | None = None, admin_key: str | None = None,
              **kwargs: Any) -> GeoObservation:
        if episode_id and (ep := get_episode(episode_id)) is not None:
            # reattach to an episode created elsewhere; show the latest view without spending anything
            self.episode_id = episode_id
            last = max(ep.views) if ep.views else None
            return GeoObservation(text=f"Reattached. {ep.actions_left} actions left.",
                                  image_b64=_b64(ep.views[last]) if last is not None else None,
                                  view_id=last, actions_left=ep.actions_left, done=ep.done,
                                  reward=ep.reward, episode_id=episode_id)
        if not admin_ok(admin_key):
            # Creating episodes is the driver's job. Without this, agent code could open fresh
            # episodes on its own task and triangulate the answer from repeated guess distances.
            return _error("creating episodes needs the admin key")
        if split not in ("train", "eval", "holdout", "eval50"):
            return _error("split must be train, eval, eval50 or holdout")
        tasks = _tasks(split)
        if task_id is None:
            import random

            task_id = random.Random(seed).choice(sorted(tasks))
        if task_id not in tasks:
            return _error("unknown task_id")
        ep = Episode(tasks[task_id], cache_dir(), fetch_original=_fetcher())
        self.episode_id = episode_id or uuid.uuid4().hex
        _put(self.episode_id, ep)
        return to_observation(ep.opening(), self.episode_id)

    def step(self, action: GeoAction, timeout_s: float | None = None, **kwargs: Any) -> GeoObservation:
        eid = action.episode_id or self.episode_id
        ep = get_episode(eid) if eid else None
        if ep is None:
            return _error("no such episode; call reset first", eid)
        a = action.args
        try:
            if action.op == "view":
                vid = a.get("view_id")
                if not isinstance(vid, int) or vid not in ep.views:
                    return _error("unknown view_id", eid)
                return GeoObservation(text=f"View {vid}.", image_b64=_b64(ep.views[vid]), view_id=vid,
                                      actions_left=ep.actions_left, done=ep.done, reward=ep.reward,
                                      episode_id=eid)
            if action.op == "show":
                res = ep.show()
                return GeoObservation(text=res["text"], actions_left=res["actions_left"], done=ep.done,
                                      reward=ep.reward, episode_id=eid)
            if action.op == "look":
                obs = ep.look(a.get("heading"), a.get("pitch", 0.0))
            elif action.op == "zoom":
                obs = ep.zoom(a.get("fov"))
            elif action.op == "move":
                obs = ep.move(a.get("direction"), a.get("meters", 10.0))
            elif action.op == "pin":
                obs = ep.pin(a.get("lat"), a.get("lon"))
            elif action.op == "place":
                obs = ep.place(a.get("lat"), a.get("lon"))
            elif action.op == "map":
                obs = ep.map(a.get("lat"), a.get("lon"))
            else:
                obs = ep.guess(a.get("lat"), a.get("lon"))
        except Exception:  # noqa: BLE001 - never leak paths or tracebacks to the agent
            return _error("internal error while running the action", eid)
        return to_observation(obs, eid)

    @property
    def state(self) -> GeoState:
        ep = get_episode(self.episode_id) if self.episode_id else None
        if ep is None:
            return GeoState(episode_id=self.episode_id)
        return GeoState(episode_id=self.episode_id, step_count=ep.actions_used,
                        actions_left=ep.actions_left, done=ep.done)


def episode_result(episode_id: str) -> dict | None:
    """Scorer view of an episode (for drivers and training). Not exposed to the agent's tools."""
    ep = get_episode(episode_id)
    if ep is None:
        return None
    return {"episode_id": episode_id, "task_id": ep.task["task_id"], "done": ep.done, "reward": ep.reward,
            "distance_km": ep.distance_km, "guess": ep.guess_latlon, "actions": list(ep.actions),
            "actions_left": ep.actions_left, "cost": ep.cost}
