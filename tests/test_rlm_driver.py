import json

from eval.run_prime_agent import agent_run, models_json


def test_each_episode_gets_fresh_removed_container():
    cmd = agent_run("georlm-ep-x", "ep-1", "slot-abc", "m")
    i = cmd.index("run")
    assert cmd[i:i + 4] == ["run", "--rm", "-T", "--no-deps"]
    assert "exec" not in cmd  # reusing a container would carry files/memory between episodes
    assert cmd[cmd.index("--name") + 1] == "georlm-ep-x"
    assert "GEO_RLM_EPISODE=ep-1" in cmd


def test_agent_loads_only_our_skill_offline():
    script = agent_run("n", "e", "s", "m")[-1]
    for flag in ("--offline", "--no-skills", "--no-context-files", "--no-session", "--skill /opt/geo_skill"):
        assert flag in script


def test_models_json_points_at_episode_slot():
    cfg = json.loads(models_json("slot-abc", "m"))
    assert cfg["providers"]["gateway"]["baseUrl"] == "http://gateway:9000/slot/slot-abc/v1"


def test_agent_runs_autonomous_until_guess():
    script = agent_run("n", "e", "s", "m")[-1]
    assert "--autonomous " in script and "-m geo_rlm_skill.gate" in script
    assert "--autonomous-max-turns 20" in script  # above the gateway's 15-call cap
