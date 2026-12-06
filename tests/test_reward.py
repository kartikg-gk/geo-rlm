import math

import pytest

from geo_rlm.reward import ACTION_COST, MAX_COST, action_cost, distance_score, final_reward


def test_score_zero_km():
    assert distance_score(0.0) == 1.0


def test_score_far():
    expected = 0.5 * math.exp(-10000 / 1492.7) + 0.5 * math.exp(-2)
    assert distance_score(10000) == pytest.approx(expected, abs=1e-12)


def test_score_monotonic():
    assert distance_score(100) > distance_score(1000) > distance_score(5000)


def test_costs():
    assert ACTION_COST == {"look": 0.01, "zoom": 0.01, "pin": 0.02, "move": 0.05, "show": 0.01, "guess": 0.0}
    assert action_cost(["look", "move", "pin"]) == pytest.approx(0.08)


def test_cost_capped():
    assert MAX_COST == 0.2
    assert final_reward(0.0, 0.9) == pytest.approx(0.8)


def test_cost_scales_multiplicatively():
    assert final_reward(0.0, 0.05) == pytest.approx(0.95)


def test_no_guess():
    assert final_reward(None, 0.0) == 0.0


def test_reward_in_unit_interval():
    for d in (0, 1, 500, 20000):
        for c in (0, 0.1, 5):
            assert 0.0 <= final_reward(d, c) <= 1.0
