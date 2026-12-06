"""Completion gate for Prime Agent's autonomous mode: passes (exit 0) once the round has a guess.

    prime-agent --autonomous --autonomous-gate "<kernel python> -m geo_rlm_skill.gate" ...

A model that writes its guess as prose and stops would otherwise end the round unscored; the
gate's output goes back to it as the reason to continue.
"""

import sys

from geo_rlm_skill import _step


def main() -> int:
    obs = _step("view", {"view_id": 0})  # free; carries the episode's done flag
    if obs.get("done"):
        return 0
    print("The round has no guess yet. Run the code: await geo.guess(lat, lon) with your best estimate.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
