"""One GeoGuessr-style episode: position in a panorama sequence, camera state, budget, scoring.

Headings are compass headings: 0 is north, 90 east, as in the real game, so sun and shadows
can be read as clues. The opening view faces north (heading 0), as in FineEnvs. The true
location and the Mapillary ids are never put in any text or log the model can see.
"""

import functools
import math
import threading
from pathlib import Path
from typing import Any

from PIL import Image

from geo_rlm.geo import describe_place, haversine_km
from geo_rlm.reward import ACTION_COST, final_reward
from geo_rlm.views import VIEW_PX, clamp_fov, perspective, pin_map, wrap_deg

MAX_ACTIONS = 12
MAX_PANO_WIDTH = 7680  # load cap: a 96 MP original OOM-killed the env server mid-sweep
MAX_FREE_SHOWS = 24  # free uses per episode, shared by re-shows, place() and map() (FineEnvs' free-tool cap)
HI_RES_FOV = 45.0  # at or below this field of view, render from the high-resolution original
Obs = dict[str, Any]


def _locked(method):
    """One action at a time per episode: parallel calls (threads, several connections) must not
    slip past the budget, or guess while a look is still being paid for."""
    @functools.wraps(method)
    def run(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return run


def _num(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


class Episode:
    def __init__(self, task: dict, cache_dir: Path | str, max_actions: int = MAX_ACTIONS, view_px: int = VIEW_PX,
                 fetch_original=None):
        self.task = task
        self.fetch_original = fetch_original  # (local_id, dest) -> bool; see geo_rlm.originals
        self.cache_dir = Path(cache_dir)
        self.max_actions = max_actions
        self.view_px = view_px
        self.position = task["start_idx"]
        self.heading = 0.0  # opening view faces north, as FineEnvs (owner rule: follow FineEnvs)
        self.pitch = 0.0
        self.fov = 90.0
        self.actions: list[str] = []
        self.views: dict[int, Image.Image] = {}
        self.log: list[dict] = []
        self.done = False
        self.reward: float | None = None
        self.distance_km: float | None = None
        self.guess_latlon: tuple[float, float] | None = None
        self._panos: dict[int, Image.Image] = {}
        self._lock = threading.RLock()
        self.free_shows = 0

    # ---- state ----------------------------------------------------------------------------
    @property
    def actions_used(self) -> int:
        return len(self.actions)

    @property
    def actions_left(self) -> int:
        return self.max_actions - self.actions_used

    @property
    def cost(self) -> float:
        return sum(ACTION_COST[a] for a in self.actions)

    def _obs(self, text: str, image: Image.Image | None = None) -> Obs:
        view_id = None
        if image is not None:
            view_id = len(self.views)
            self.views[view_id] = image
        return {"text": text, "image": image, "view_id": view_id, "actions_left": self.actions_left,
                "done": self.done, "reward": self.reward}

    def _pano(self, idx: int, hi: bool = False) -> Image.Image:
        """Frame `idx`. `hi` asks for the full-resolution original (zoomed views), fetched on first
        use when a fetcher is configured (as FineEnvs); falls back to the 2048 frame."""
        key = (idx, hi)
        if key not in self._panos:
            lid = self.task["seq"][idx]
            path = self.cache_dir / "panos_hi" / f"{lid}.jpg"
            if hi and not path.exists() and self.fetch_original is not None:
                self.fetch_original(lid, path)
            if not (hi and path.exists()):
                path = self.cache_dir / "panos" / f"{lid}.jpg"
            with Image.open(path) as im:
                if im.width > MAX_PANO_WIDTH:
                    im.draft("RGB", (MAX_PANO_WIDTH, MAX_PANO_WIDTH // 2))
                    pano = im.convert("RGB")
                    if pano.width > MAX_PANO_WIDTH:
                        pano = pano.resize((MAX_PANO_WIDTH, MAX_PANO_WIDTH // 2), Image.Resampling.LANCZOS)
                else:
                    pano = im.convert("RGB")
            if hi:  # keep one full-resolution frame per episode (~88 MB each at 7680 px)
                for k in [k for k in self._panos if k[1]]:
                    del self._panos[k]
            self._panos[key] = pano
        return self._panos[key]

    def _render(self) -> Image.Image:
        # compass heading of the camera, as a yaw relative to this frame's centre
        yaw = wrap_deg(self.heading - self.task["headings"][self.position])
        hi = self.fov <= HI_RES_FOV
        return perspective(self._pano(self.position, hi), yaw, self.pitch, self.fov, self.view_px)

    def _camera(self) -> str:
        return (f"heading {round(self.heading) % 360} deg (0 = north), pitch {round(self.pitch)} deg, "
                f"fov {round(self.fov)} deg")

    def _left(self) -> str:
        """Budget line after a paid action; warns when the round is about to end without a guess."""
        if self.actions_left <= 0:
            return "No actions left. Call guess(lat, lon) now: a round with no guess scores zero."
        if self.actions_left == 1:
            return ("1 action left. THIS IS YOUR FINAL ACTION before only guess remains: "
                    "a rough guess scores far more than none.")
        return f"{self.actions_left} actions left."

    def _gate(self, action: str) -> Obs | None:
        """Common checks before a paid action. Returns an observation if the action must not run."""
        if self.done:
            return self._obs("The episode is over. No further actions are possible.")
        if action != "guess" and self.actions_left <= 0:
            return self._obs("Action budget spent (12 of 12). Only guess(lat, lon) is possible now.")
        return None

    def _spend(self, action: str, args: dict) -> None:
        self.actions.append(action)
        self.log.append({"action": action, **args})

    # ---- actions --------------------------------------------------------------------------
    @_locked
    def opening(self) -> Obs:
        """The free first view, facing the start frame's camera direction."""
        return self._obs(f"You are somewhere on Earth. Facing {self._camera()}. "
                         f"{self.actions_left} actions left.", self._render())

    @_locked
    def look(self, heading: Any, pitch: Any = 0.0) -> Obs:
        if (blocked := self._gate("look")) is not None:
            return blocked
        h, p = _num(heading), _num(pitch)
        if h is None or p is None:
            return self._obs("Error: look(heading, pitch=0) needs numbers in degrees. No action used.")
        self.heading, self.pitch = h % 360.0, max(-60.0, min(60.0, p))
        self._spend("look", {"heading": round(self.heading, 1), "pitch": round(self.pitch, 1)})
        return self._obs(f"Looking: {self._camera()}. {self._left()}", self._render())

    @_locked
    def zoom(self, fov: Any) -> Obs:
        if (blocked := self._gate("zoom")) is not None:
            return blocked
        f = _num(fov)
        if f is None:
            return self._obs("Error: zoom(fov) needs a field of view in degrees (10-120). No action used.")
        self.fov = clamp_fov(f)
        self._spend("zoom", {"fov": self.fov})
        return self._obs(f"Zoomed: {self._camera()}. {self._left()}", self._render())

    @_locked
    def move(self, direction: Any, meters: Any = 10.0) -> Obs:
        """Walk along the captured road, as FineEnvs: frames are consumed until `meters` (0 < m
        <= 500, default 10) are covered or the road ends; reports the distance travelled."""
        if (blocked := self._gate("move")) is not None:
            return blocked
        if direction not in ("forward", "back", "backward"):
            return self._obs('Error: move(direction, meters=10) takes "forward" or "backward". No action used.')
        m = _num(meters)
        if m is None or not 0 < m <= 500:
            return self._obs("Error: move(direction, meters) needs 0 < meters <= 500. No action used.")
        step = 1 if direction == "forward" else -1
        word = "forward" if step == 1 else "backward"
        self._spend("move", {"direction": word, "meters": round(m, 1)})
        steps = self.task.get("steps_m") or [0.0] * (len(self.task["seq"]) - 1)
        pos, travelled = self.position, 0.0
        while travelled < m and 0 <= pos + step < len(self.task["seq"]):
            travelled += steps[min(pos, pos + step)]
            pos += step
        if pos == self.position:
            return self._obs(f"You can't go further {word} from here: the captured road ends. {self._left()}")
        self.position = pos
        return self._obs(f"Moved {word} about {round(travelled)} m. Facing {self._camera()}. {self._left()}",
                         self._render())

    @_locked
    def pin(self, lat: Any, lon: Any) -> Obs:
        if (blocked := self._gate("pin")) is not None:
            return blocked
        la, lo = _num(lat), _num(lon)
        if la is None or lo is None or not -90 <= la <= 90 or not -180 <= lo <= 180:
            return self._obs("Error: pin(lat, lon) needs lat in [-90, 90] and lon in [-180, 180]. No action used.")
        earlier = [(h["lat"], h["lon"]) for h in self.log if h["action"] == "pin"]
        self._spend("pin", {"lat": round(la, 4), "lon": round(lo, 4)})
        text = f"Pin at {la:.2f}, {lo:.2f}: {describe_place(la, lo)}."
        if earlier:
            plat, plon = earlier[-1]
            text += f" {round(haversine_km(plat, plon, la, lo))} km from your previous pin."
        text += " This says nothing about how close the pin is to the answer."
        return self._obs(f"{text} {self._left()}", pin_map(la, lo, self.view_px))

    def _free_use(self) -> tuple[bool, str]:
        """Account for one free tool use (re-show, place, map). Free up to MAX_FREE_SHOWS per
        episode, then each costs one action (0.01, as FineEnvs' free tools past their cap);
        refused when no action is left."""
        if self.done or self.free_shows < MAX_FREE_SHOWS:
            self.free_shows += 0 if self.done else 1
            return True, f"free; {MAX_FREE_SHOWS - self.free_shows} free uses left"
        if self.actions_left <= 0:
            return False, "Error: free uses spent and no actions left. Only guess(lat, lon) is possible now."
        self._spend("show", {})
        return True, f"cost 0.01: free uses spent. {self._left()}"

    def _pins(self) -> list[tuple[float, float]]:
        return [(h["lat"], h["lon"]) for h in self.log if h["action"] == "pin"]

    @_locked
    def show(self) -> dict:
        """Account for re-showing an earlier view to the model (a free use)."""
        ok, note = self._free_use()
        if not ok:
            return {"ok": False, "actions_left": self.actions_left, "text": note}
        return {"ok": True, "text": f"Shown ({note}).", "actions_left": self.actions_left}

    @_locked
    def place(self, lat: Any, lon: Any) -> Obs:
        """Country and nearest town at a coordinate, as FineEnvs' reverse_geocode. A free use."""
        if self.done:
            return self._obs("The episode is over. No further actions are possible.")
        la, lo = _num(lat), _num(lon)
        if la is None or lo is None or not -90 <= la <= 90 or not -180 <= lo <= 180:
            return self._obs("Error: place(lat, lon) needs lat in [-90, 90] and lon in [-180, 180]. Nothing used.")
        ok, note = self._free_use()
        if not ok:
            return self._obs(note)
        return self._obs(f"{la:.2f}, {lo:.2f}: {describe_place(la, lo, 'that point')}. "
                         f"This says nothing about the answer ({note}).")

    @_locked
    def map(self, lat: Any = None, lon: Any = None) -> Obs:
        """Border map centred on a coordinate (default: the last pin) with all pins marked, as
        FineEnvs' view_map. A free use."""
        if self.done:
            return self._obs("The episode is over. No further actions are possible.")
        pins = self._pins()
        if lat is None and lon is None:
            if not pins:
                return self._obs("Error: map() with no pins needs a centre: map(lat, lon). Nothing used.")
            la, lo = pins[-1]
        else:
            la, lo = _num(lat), _num(lon)
            if la is None or lo is None or not -90 <= la <= 90 or not -180 <= lo <= 180:
                return self._obs("Error: map(lat, lon) needs lat in [-90, 90] and lon in [-180, 180]. Nothing used.")
        ok, note = self._free_use()
        if not ok:
            return self._obs(note)
        return self._obs(f"Map centred on {la:.2f}, {lo:.2f} with your {len(pins)} pin(s) in blue. "
                         f"This says nothing about the answer ({note}).",
                         pin_map(la, lo, self.view_px, others=pins))

    @_locked
    def guess(self, lat: Any, lon: Any) -> Obs:
        if (blocked := self._gate("guess")) is not None:
            return blocked
        la, lo = _num(lat), _num(lon)
        if la is None or lo is None or not -90 <= la <= 90 or not -180 <= lo <= 180:
            # As FineEnvs: an unusable guess is the policy's answer, scored 0, and ends the round.
            self.reward, self.done = 0.0, True
            self._panos.clear()  # round over: no more renders; free the frames (~88 MB per original)
            self.log.append({"action": "guess", "invalid": repr((lat, lon))[:80]})
            return self._obs("No usable guess: lat must be in [-90, 90] and lon in [-180, 180]. "
                             "Scored 0. The episode is over.")
        self.guess_latlon = (la, lo)
        self.distance_km = haversine_km(la, lo, self.task["lat"], self.task["lon"])
        self.reward = final_reward(self.distance_km, self.cost)
        self.done = True
        self._panos.clear()  # round over: no more renders; free the frames (~88 MB per original)
        self.log.append({"action": "guess", "lat": round(la, 4), "lon": round(lo, 4)})
        return self._obs(f"Guess submitted. You were {round(self.distance_km)} km away. "
                         f"Score {self.reward:.3f}. The episode is over.")
