"""Isolation of the sealed one-container runtime. Linux + root only (setpriv, pool users
rollout0..31): run in the dev container (train/dev.Dockerfile) and again inside the Modal image."""

import asyncio
import os
import sys

import pytest


def _has_pool() -> bool:
    try:
        import pwd

        pwd.getpwnam("rollout0")
        return True
    except (ImportError, KeyError):
        return False


pytestmark = pytest.mark.skipif(sys.platform != "linux" or os.geteuid() != 0 or not _has_pool(),
                                reason="needs Linux, root and the rolloutN pool users")


def run(coro):
    return asyncio.run(coro)


def make():
    from geo_rlm_taskset.sealed_runtime import SealedLocalBackend, SealedLocalConfig

    b = SealedLocalBackend(SealedLocalConfig(import_path="geo_rlm_taskset.sealed_runtime.SealedLocalBackend"))
    run(b.start())
    return b


@pytest.fixture
def secret(tmp_path):
    s = tmp_path / "admin_key"
    s.write_text("TOP-SECRET")
    os.chmod(s, 0o600)
    os.chmod(tmp_path, 0o700)
    return s


@pytest.fixture
def backend():
    b = make()
    yield b
    run(b.teardown())


def view(b, eid="e1"):
    return b.bind(env={"GEO_RLM_EPISODE": eid})  # no agent_user: the leased user is the default


def test_runs_as_leased_unprivileged_user(backend):
    import pwd

    r = run(view(backend).run(["id", "-u"], {}))
    uid = int(r.stdout.strip())
    assert uid != 0 and pwd.getpwuid(uid).pw_name.startswith("rollout")
    assert run(view(backend).run(["sh", "-c", 'test -w "$HOME" && test -w . && echo ok'], {})).stdout.strip() == "ok"


def test_agent_env_is_allowlisted_not_inherited(backend):
    os.environ["GEO_RLM_ADMIN_KEY"] = "LEAK-ME"
    os.environ["HF_TOKEN"] = "LEAK-ME-TOO"
    try:
        out = run(view(backend).run(["env"], {})).stdout
    finally:
        del os.environ["GEO_RLM_ADMIN_KEY"], os.environ["HF_TOKEN"]
    assert "LEAK-ME" not in out
    assert "GEO_RLM_EPISODE=e1" in out and f"HOME={backend.home}" in out


def test_agent_cannot_read_root_only_secrets(backend, secret):
    r = run(view(backend).run(["cat", str(secret)], {}))
    assert r.exit_code != 0 and "TOP-SECRET" not in r.stdout
    r = run(view(backend).run(["cat", "/proc/1/environ"], {}))
    assert r.exit_code != 0


def test_harness_writes_belong_to_agent(backend):
    v = view(backend)
    run(v.write("state/agent/models.json", b'{"x": 1}'))
    r = run(v.run(["sh", "-c", "chmod 600 state/agent/models.json && cat state/agent/models.json"], {}))
    assert r.exit_code == 0 and '"x": 1' in r.stdout


def test_siblings_are_isolated():
    """Two rollouts at once: different users; neither can read the other's environment (episode
    id), workdir, HOME or harness state directory."""
    a, b = make(), make()
    try:
        assert a.lease.pw_uid != b.lease.pw_uid
        # b runs a long-lived process holding its episode id, and writes its harness state
        run(view(b, "SIBLING-EPISODE").exec(["sleep", "30"], {}))
        run(view(b).run(["sh", "-c", "mkdir -p -m 700 /tmp/vf-prime-agent-runs/bbb && "
                                     "echo SIBLING-STATE > /tmp/vf-prime-agent-runs/bbb/s && "
                                     'echo SIBLING-HOME > "$HOME/h" && echo SIBLING-WD > wd'], {}))
        spy = ("for f in /proc/[0-9]*/environ; do cat $f 2>/dev/null; done; "
               "ls /tmp/vf-prime-agent-runs 2>&1; cat /tmp/vf-prime-agent-runs/bbb/s 2>&1; "
               f"cat {b.home}/h {b.workdir}/wd 2>&1; ls /var/tmp/vf-runtimes /var/tmp/vf-homes 2>&1")
        out = run(view(a).run(["sh", "-c", spy], {})).stdout
        assert "SIBLING" not in out, out
    finally:
        run(a.teardown())
        run(b.teardown())


def test_teardown_kills_and_scrubs_then_lease_is_reused():
    from geo_rlm_taskset.sealed_runtime import _uid_processes

    a = make()
    uid = a.lease.pw_uid
    run(view(a).exec(["sleep", "60"], {}))
    run(view(a).run(["sh", "-c", "setsid sleep 60 >/dev/null 2>&1 & echo LEFTOVER > /tmp/left.txt; "
                                 "mkdir -p /dev/shm/x && echo y > /dev/shm/x/y"], {}))
    assert _uid_processes(uid)
    run(a.teardown())
    assert not _uid_processes(uid)  # escaped (setsid) children too
    assert not os.path.exists("/tmp/left.txt") and not os.path.exists("/dev/shm/x")
    b = make()
    try:
        assert b.lease.pw_uid == uid  # back in the pool, clean
    finally:
        run(b.teardown())
