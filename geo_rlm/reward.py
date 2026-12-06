"""Reward: two-scale distance decay times a capped multiplicative action cost.

Shape follows the FineEnvs GeoGuessr training reward so gains are comparable:
- distance score = 0.5 * exp(-d / 1492.7) + 0.5 * exp(-d / 5000)
  (1492.7 km is GeoGuessr's own decay; the 5000 km term keeps big misses informative)
- reward = score * (1 - min(cost, 0.2)); scaling never collapses the ordering of guesses
- no guess = 0
"""

import math
from collections.abc import Iterable

SHORT_DECAY_KM = 1492.7
LONG_DECAY_KM = 5000.0
SHORT_WEIGHT = 0.5
MAX_COST = 0.2

# "show" = re-showing an earlier view past the free allowance (as FineEnvs' free tools past
# their cap, which cost a map action, 0.01).
ACTION_COST: dict[str, float] = {"look": 0.01, "zoom": 0.01, "pin": 0.02, "move": 0.05, "show": 0.01,
                                 "guess": 0.0}


def distance_score(d_km: float) -> float:
    """Score in [0, 1] for a guess `d_km` kilometres from the truth."""
    short = math.exp(-d_km / SHORT_DECAY_KM)
    long = math.exp(-d_km / LONG_DECAY_KM)
    return SHORT_WEIGHT * short + (1 - SHORT_WEIGHT) * long


def action_cost(actions: Iterable[str]) -> float:
    """Total cost of the env actions taken in an episode."""
    return sum(ACTION_COST[a] for a in actions)


def final_reward(d_km: float | None, cost: float) -> float:
    """Episode reward. `d_km=None` means the episode ended without a guess."""
    if d_km is None:
        return 0.0
    return distance_score(d_km) * (1.0 - min(cost, MAX_COST))
