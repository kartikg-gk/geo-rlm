"""OpenEnv wire types for GeoRLM."""

from typing import Any, Literal

from openenv.core.env_server import Action, Observation, State
from pydantic import Field

Op = Literal["look", "zoom", "move", "pin", "guess", "view", "show"]


class GeoAction(Action):
    op: Op = Field(description="look(heading, pitch) | zoom(fov) | move(direction) | pin(lat, lon) | "
                               "guess(lat, lon) | view(view_id) (free: re-fetch an earlier view) | "
                               "show() (account for re-showing a view: 24 free, then 0.01 each)")
    args: dict[str, Any] = Field(default_factory=dict)
    episode_id: str | None = Field(default=None, description="Needed over stateless HTTP; optional over /ws")


class GeoObservation(Observation):
    text: str = ""
    image_b64: str | None = Field(default=None, description="JPEG, base64")
    view_id: int | None = None
    actions_left: int = 0
    episode_id: str | None = None


class GeoState(State):
    actions_left: int = 0
    done: bool = False
