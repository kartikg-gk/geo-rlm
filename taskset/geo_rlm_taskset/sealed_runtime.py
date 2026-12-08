"""SealedLocalBackend: verifiers' subprocess runtime, hardened for one network-blocked container.

Used for training on Modal (owner decision 2026-12-07): the trainer, vLLM, the env server and the
agents share one container whose network is blocked (Modal `block_network=True`). What separates
the model's code from the answers, and each rollout from its siblings, is this backend:

- each runtime (one rollout) leases its own unprivileged user from a pool (`rollout0`,
  `rollout1`, ...; created in the image) and runs every command as that user via `setpriv`.
  Separate users matter for GRPO: the 8 rollouts of a group play the same task at the same time,
  and with one shared user a rollout could read a sibling's episode id from
  `/proc/<pid>/environ` or its state directory, then guess on the sibling's episode (each guess
  reports a distance: three of them locate the answer) or ruin the sibling's score to raise its
  own advantage;
- the task files and the admin key are root-only (0600 / 0700), so no pool user can read them,
  nor root's `/proc/<pid>/environ`;
- agent processes start from a minimal allow-listed environment instead of inheriting the
  trainer's (the stock subprocess backend passes the whole host environment through);
- the workdir, HOME and script dir are private to the leased user, files the harness writes are
  handed to it, and on teardown its processes are killed and every file it owns in the shared
  temp dirs is deleted before the user goes back to the pool.

Verifiers runs a task's agent as `TaskData.agent_user` and checks `id -un` equals it, so per-
rollout users can't come from the task (rollouts of a group share it). Tasks leave
`agent_user` unset instead and this backend's default user *is* the leased one: nothing in a
rollout runs as root through it (setup and grading are host-side Python; Prime Agent is pre-
installed, so the harness's root install step is skipped).

Network isolation is the container's job; this backend does not claim to enforce task network
policies (its config does not inherit NetworkPolicyConfig, so verifiers refuses tasks that ask).
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import pwd
import shutil
import signal
import stat
import tempfile
import threading
import time
from pathlib import Path

from pydantic import model_validator
from verifiers.v1.configs.runtime import CustomRuntimeConfig, SubprocessConfig
from verifiers.v1.runtimes.backends.custom import CustomRuntimeInfo
from verifiers.v1.runtimes.backends.subprocess import SubprocessBackend, SubprocessProcess
from verifiers.v1.runtimes.base import ProgramResult

SAFE_ENV = ("PATH", "LANG", "LC_ALL", "TZ")
RUNTIMES_DIR = "/var/tmp/vf-runtimes"
HOMES_DIR = "/var/tmp/vf-homes"
SCRIPTS_ROOT = "/var/tmp/vf-scripts"
# Harness state roots under /tmp: made by root as write+search-only for others (1733), so a
# rollout can create its own 0700 subdirectory but cannot list its siblings'.
SHARED_STATE_ROOTS = ("/tmp/vf-prime-agent-runs",)
SCRUB_DIRS = ("/tmp", "/var/tmp", "/dev/shm")

_leased: set[str] = set()
_lease_lock = threading.Lock()


class SealedLocalConfig(CustomRuntimeConfig):
    env_allow: list[str] = list(SAFE_ENV)
    """Host variables an agent process may inherit; everything else comes from the runtime view."""
    user_prefix: str = "rollout"
    pool_size: int = 32
    """Users `<prefix>0` .. `<prefix><pool_size-1>` must exist (train/dev.Dockerfile, Modal image).
    At least as many as rollouts in flight (batch 8 x up to 2 steps of staleness)."""
    image: str | None = None
    workdir: str | None = None
    """Required by verifiers for container runtimes; this one runs only in the container it is in,
    so both must stay unset (it cannot boot another image)."""

    @model_validator(mode="after")
    def _no_task_image(self):
        if self.image or self.workdir:
            raise ValueError("SealedLocalBackend runs in its own container and cannot boot a task image")
        return self


def _uid_processes(uid: int) -> list[int]:
    pids = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        with contextlib.suppress(OSError, ValueError, IndexError):
            for line in Path(f"/proc/{entry}/status").read_text().splitlines():
                if line.startswith("State:") and line.split()[1] in ("Z", "X"):
                    break  # exited, waiting to be reaped by its parent: runs nothing
                if line.startswith("Uid:"):
                    if uid in {int(x) for x in line.split()[1:]}:  # real, effective, saved, fs
                        pids.append(int(entry))
                    break
    return pids


def kill_user(uid: int, rounds: int = 40) -> None:
    """SIGKILL every process of `uid` until none is left (forks can race one sweep)."""
    for _ in range(rounds):
        pids = _uid_processes(uid)
        if not pids:
            return
        for pid in pids:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)
        time.sleep(0.05)


def scrub_user_files(uid: int, dirs: tuple[str, ...] = SCRUB_DIRS) -> None:
    """Delete everything `uid` owns under `dirs` (deepest first), so the next lease of the same
    user starts clean and nothing one rollout leaves behind reaches a later one. Symlinks are
    removed, never followed."""
    for top in dirs:
        if not os.path.isdir(top):
            continue
        for root, dnames, fnames, rootfd in os.fwalk(top, topdown=False, follow_symlinks=False):
            for name in fnames + dnames:
                with contextlib.suppress(OSError):
                    st = os.stat(name, dir_fd=rootfd, follow_symlinks=False)
                    if st.st_uid != uid:
                        continue
                    if stat.S_ISDIR(st.st_mode):
                        shutil.rmtree(os.path.join(root, name), ignore_errors=True)
                    else:
                        os.unlink(name, dir_fd=rootfd)


class SealedLocalBackend(SubprocessBackend):
    config_class = SealedLocalConfig
    # A task may still name an explicit agent_user; the default (None) is the leased user.
    SUPPORTS_USER_SWITCHING = True
    # verifiers' "container runtime" test (needed by the Prime Agent harness). True in the sense
    # that matters: agent code never runs on a host with secrets, only in this sealed container.
    SUPPORTS_TASK_IMAGES = True
    scripts_dir = SCRIPTS_ROOT

    def __init__(self, config: SealedLocalConfig, name: str | None = None) -> None:
        # the parent builds a SubprocessRuntimeInfo from its own config type; give it one, then
        # record ours (verifiers' custom-runtime info keeps import_path and our fields)
        super().__init__(SubprocessConfig(), name)
        self.config = config
        self.info = CustomRuntimeInfo(**config.model_dump())
        self.lease: pwd.struct_passwd | None = None
        self.home: Path | None = None

    # -- lease -----------------------------------------------------------------------------
    def _take_lease(self) -> pwd.struct_passwd:
        with _lease_lock:
            for i in range(self.config.pool_size):
                name = f"{self.config.user_prefix}{i}"
                if name in _leased:
                    continue
                try:
                    pw = pwd.getpwnam(name)
                except KeyError:
                    continue
                if pw.pw_uid == 0:
                    raise RuntimeError(f"pool user {name} is root")
                _leased.add(name)
                return pw
        raise RuntimeError(f"no free {self.config.user_prefix}N user: create more in the image or raise pool_size")

    def _private_dir(self, path: Path) -> Path:
        assert self.lease is not None
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir(parents=True, mode=0o700)
        os.chown(path, self.lease.pw_uid, self.lease.pw_gid)
        os.chmod(path, 0o700)
        return path

    async def start(self) -> None:
        self.lease = self._take_lease()
        uid = self.lease.pw_uid
        await asyncio.to_thread(kill_user, uid)  # nothing of an earlier lease may still run or remain
        await asyncio.to_thread(scrub_user_files, uid)
        for shared in (RUNTIMES_DIR, HOMES_DIR, SCRIPTS_ROOT):
            os.makedirs(shared, exist_ok=True)
            os.chmod(shared, 0o711)  # traversable, not listable
        for state in SHARED_STATE_ROOTS:
            os.makedirs(state, exist_ok=True)
            os.chmod(state, 0o1733)
        self.workdir = self._private_dir(Path(tempfile.mkdtemp(prefix=f"{self.name}-", dir=RUNTIMES_DIR)))
        self.info.id = str(self.workdir)
        self.home = self._private_dir(Path(HOMES_DIR) / self.lease.pw_name)
        self.scripts_dir = str(self._private_dir(Path(SCRIPTS_ROOT) / self.lease.pw_name))

    async def teardown(self) -> None:
        try:
            await super().teardown()  # stops background processes, removes the workdir
        finally:
            await asyncio.to_thread(self._release)

    def cleanup(self) -> None:
        try:
            super().cleanup()
        finally:
            self._release()

    def _release(self) -> None:
        lease, self.lease = self.lease, None
        if lease is None:
            return
        try:
            kill_user(lease.pw_uid)
            scrub_user_files(lease.pw_uid)
        finally:
            with _lease_lock:
                _leased.discard(lease.pw_name)

    # -- helpers ---------------------------------------------------------------------------
    def _user(self, runtime) -> pwd.struct_passwd:
        if runtime.user is not None:
            return pwd.getpwnam(runtime.user)
        if self.lease is None:
            raise RuntimeError("SealedLocalBackend used before start(): no leased user")
        return self.lease

    def _env(self, runtime, env: dict[str, str]) -> dict[str, str]:
        base = {k: os.environ[k] for k in self.config.env_allow if k in os.environ}
        if runtime.user is None and self.home is not None:
            base["HOME"] = str(self.home)
        base.update(runtime.process_env(env))
        return base

    def _argv(self, runtime, argv: list[str]) -> list[str]:
        pw = self._user(runtime)
        return ["setpriv", f"--reuid={pw.pw_uid}", f"--regid={pw.pw_gid}", "--init-groups", "--", *argv]

    # -- RuntimeBackend --------------------------------------------------------------------
    async def run(self, runtime, argv: list[str], env: dict[str, str]) -> ProgramResult:
        proc = await asyncio.create_subprocess_exec(
            *self._argv(runtime, argv), env=self._env(runtime, env), cwd=self.workdir,
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout, stderr = await proc.communicate()
        finally:
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        return ProgramResult(exit_code=proc.returncode or 0, stdout=stdout.decode(errors="replace"),
                             stderr=stderr.decode(errors="replace"))

    async def exec(self, runtime, argv: list[str], env: dict[str, str]):
        proc = await asyncio.create_subprocess_exec(
            *self._argv(runtime, argv), env=self._env(runtime, env), cwd=self.workdir,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        self._children = [p for p in self._children if p.returncode is None]
        self._children.append(proc)
        return SubprocessProcess(proc)

    async def write(self, runtime, path: str, data: bytes) -> None:
        assert self.workdir is not None
        target = self.workdir / path
        pw = self._user(runtime)
        created = [p for p in reversed(target.parents) if not p.exists()]
        target.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(target.write_bytes, data)
        for p in [*created, target]:  # what the harness writes for the agent belongs to the agent
            os.chown(p, pw.pw_uid, pw.pw_gid)

    async def read(self, runtime, path: str, max_bytes: int | None = None) -> bytes:
        assert self.workdir is not None
        target = self.workdir / path
        pw = self._user(runtime)
        st = target.stat()  # read as the agent would: refuse what it can't open
        readable = (st.st_mode & stat.S_IROTH) or (st.st_uid == pw.pw_uid and st.st_mode & stat.S_IRUSR) or (
            st.st_gid == pw.pw_gid and st.st_mode & stat.S_IRGRP)
        if not readable:
            raise PermissionError(path)
        return await super().read(runtime, path, max_bytes)


__all__ = ["SealedLocalBackend", "SealedLocalConfig", "kill_user", "scrub_user_files"]
