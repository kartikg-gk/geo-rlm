"""geo-rlm as a verifiers v1 taskset: GRPO through Prime Agent's RLM harness.

Per rollout:
  runtime_env()  new opaque episode id; the agent's box gets GEO_RLM_URL + GEO_RLM_EPISODE only
  setup()        host side: env /health, then POST /reset with the admin key (never in the box)
  agent          Prime Agent plays through the geo_rlm_skill package (look/zoom/move/pin/guess)
  nudge()        "run geo.guess(...)" while the episode has no guess, at most `max_nudges` times
  geo_reward     GET /episodes/{id} (admin header), recomputed through geo_rlm.reward.final_reward

The opening view is rendered here from the local cache (deterministic, identical to the env's
own opening observation), so every rollout of a task shares one prompt prefix (prefix caching).
Task ids, truth and Mapillary ids never reach the prompt or the box.
"""

from __future__ import annotations

import contextvars
import json
import uuid
from collections.abc import Iterator
from pathlib import Path

import httpx
from pydantic import Field

import verifiers.v1 as vf
from verifiers.v1.configs.runtime import NetworkPolicyConfig
from verifiers.v1.utils.image import image_data_url

from geo_rlm.episode import Episode
from geo_rlm.prompts import RLM_PROMPT
from geo_rlm.reward import action_cost, final_reward

_EPISODE: contextvars.ContextVar[str] = contextvars.ContextVar("geo_rlm_episode")
NUDGE = ("The round has no guess yet. Run the code `await geo.guess(lat, lon)` with your best "
         "estimate now; a round without a guess scores 0.")


class GeoRlmTasksetConfig(vf.TasksetConfig):
    cache_dir: str = "cache"
    """Folder with tasks/<split>.jsonl and panos/ (host side; never mounted into the box)."""
    split: str = "train"
    env_url: str = "http://127.0.0.1:8000"
    """Env server as the agent's box reaches it."""
    admin_key_file: str = "/run/geo-rlm/admin_key"
    """Root-only file holding GEO_RLM_ADMIN_KEY (kept out of every process environment)."""
    limit: int | None = None
    agent_user: str | None = None
    """None for the sealed runtime: it runs each rollout as its own leased unprivileged user
    (rollout0, rollout1, ...). A fixed name here would put all rollouts of a group under one
    user, able to read each other's episode ids."""
    max_nudges: int = Field(2, ge=0)
    network_allow: list[str] | None = None
    """Task-level network allowlist for runtimes that enforce it (docker, prime), e.g. the env
    host. None for the sealed one-container runtime, whose whole container has no network."""


class GeoRlmTaskData(vf.TaskData):
    """Host-side wire data (traced, never shown to the agent's box): everything a task needs,
    so a task rebuilt from its wire form in another process still works."""
    split: str
    task_id: str
    env_url: str
    admin_key_file: str
    max_nudges: int = 2


class GeoRlmTask(vf.Task[GeoRlmTaskData, vf.State, vf.TaskConfig]):
    transport: httpx.AsyncBaseTransport | None = None  # tests inject a mock

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(base_url=self.data.env_url, timeout=120, transport=self.transport)

    def admin_key(self) -> str:
        return Path(self.data.admin_key_file).read_text().strip()

    def runtime_env(self) -> dict[str, str]:
        eid = uuid.uuid4().hex
        _EPISODE.set(eid)  # same asyncio task runs setup() next: per-rollout, race-free
        return {"GEO_RLM_URL": self.data.env_url, "GEO_RLM_EPISODE": eid}

    async def setup(self, trace, runtime) -> None:
        eid = _EPISODE.get()
        trace.info["geo_episode"] = eid
        async with self.client() as c:
            try:
                (await c.get("/health", timeout=10)).raise_for_status()
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"env server unhealthy: {exc!r}") from exc
            r = await c.post("/reset", json={"split": self.data.split, "task_id": self.data.task_id,
                                             "episode_id": eid, "admin_key": self.admin_key()})
            r.raise_for_status()

    async def _episode(self, trace) -> dict:
        async with self.client() as c:
            r = await c.get(f"/episodes/{trace.info['geo_episode']}", headers={"X-Admin-Key": self.admin_key()})
            r.raise_for_status()
            return r.json()

    async def nudge(self, trace, runtime):
        used = trace.info.get("geo_nudges", 0)
        if used >= self.data.max_nudges or (await self._episode(trace)).get("done"):
            return None
        trace.info["geo_nudges"] = used + 1
        return NUDGE

    @vf.reward(weight=1.0)
    async def geo_reward(self, trace) -> float:
        ep = await self._episode(trace)
        if not ep.get("done"):
            return 0.0
        pinned = final_reward(ep.get("distance_km"), action_cost(ep.get("actions") or []))
        if ep.get("reward") is not None and abs(pinned - ep["reward"]) > 1e-6:
            raise ValueError(f"env reward {ep['reward']} != pinned curve {pinned}: two reward scales")
        return pinned

    @vf.metric
    async def geo_metrics(self, trace) -> dict[str, float]:
        ep = await self._episode(trace)
        done = bool(ep.get("done")) and ep.get("distance_km") is not None
        return {"guessed": float(done), "distance_km": float(ep.get("distance_km") or 0.0),
                "actions": float(len(ep.get("actions") or [])), "cost": float(ep.get("cost") or 0.0),
                "nudges": float(trace.info.get("geo_nudges", 0))}


class GeoRlmTaskset(vf.Taskset[GeoRlmTask, GeoRlmTasksetConfig]):
    def load(self) -> Iterator[GeoRlmTask]:
        c = self.config
        cache = Path(c.cache_dir)
        rows = [json.loads(x) for x in (cache / "tasks" / f"{c.split}.jsonl").read_text().splitlines() if x.strip()]
        rows = rows[: c.limit] if c.limit else rows
        for row in rows:
            opening = Episode(row, cache).opening()["image"]
            prompt = [vf.UserMessage(content=[
                vf.TextContentPart(text=RLM_PROMPT),
                vf.ImageUrlContentPart(image_url=vf.ImageUrlSource(url=image_data_url(opening))),
            ])]
            yield GeoRlmTask(GeoRlmTaskData(
                prompt=prompt, split=c.split, task_id=row["task_id"], env_url=c.env_url,
                admin_key_file=c.admin_key_file, max_nudges=c.max_nudges, agent_user=c.agent_user,
                **({"network": NetworkPolicyConfig(allow=c.network_allow)} if c.network_allow else {})), c.task)
