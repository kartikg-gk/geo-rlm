"""Pre-install Prime Agent (verifiers' pinned release) and our skill, so rollouts need no network.

verifiers' PrimeAgentHarness installs Prime Agent at the first rollout unless a ready marker
exists; inside the network-blocked training container that download can't happen. This runs the
harness's own INSTALL script ahead of time (image build), then installs geo_rlm_skill into the
same kernel venv (`--skill` only loads SKILL.md; the Python package must be importable).

    python train/install_prime_agent.py [--skill-src /repo/skill] [--skill-dst /opt/geo_skill]
"""

import argparse
import os
import shutil
import subprocess

from verifiers.v1.harnesses.prime_agent import harness as h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill-src", default="/repo/skill")
    ap.add_argument("--skill-dst", default="/opt/geo_skill")
    args = ap.parse_args()
    commit = h.PRIME_AGENT_COMMIT
    venv = f"{h.PRIME_AGENT_DIR}/{commit}/kernel-venv"
    os.makedirs(h.PRIME_AGENT_DIR, exist_ok=True)
    # uv-managed CPython must live outside root's home: the kernel venv's interpreter links to it,
    # and the unprivileged agent user has to be able to load it
    # (Prime Agent's bootstrap puts it under $HOME/.local/share/uv/python): use a shared HOME
    shared_home = "/opt/prime-agent-home"
    os.makedirs(shared_home, exist_ok=True)
    env = {**os.environ, "HOME": shared_home, "UV_PYTHON_INSTALL_DIR": f"{shared_home}/.local/share/uv/python",
           "AGENT_PRIME_AGENT_DIR": h.PRIME_AGENT_DIR,
           "AGENT_PRIME_AGENT_GITHUB_RELEASE_URL": h.GITHUB_RELEASE_URL, "PRIME_AGENT_COMMIT": commit,
           "PRIME_AGENT_RELEASE_VERSION": h.PRIME_AGENT_VERSION, "PRIME_AGENT_KERNEL_VENV": venv}
    subprocess.run(["sh", "-c", h.INSTALL], env=env, check=True)
    if os.path.abspath(args.skill_src) != os.path.abspath(args.skill_dst):
        shutil.rmtree(args.skill_dst, ignore_errors=True)
        shutil.copytree(args.skill_src, args.skill_dst)
    subprocess.run(["uv", "pip", "install", "--python", f"{venv}/bin/python", args.skill_dst], check=True, env=env)
    subprocess.run([f"{venv}/bin/python", "-c", "import geo_rlm_skill, rlm"], check=True)
    # Eval runs Prime Agent with --no-skills (only our skill is listed); verifiers' harness has no
    # such flag, so drop the bundled skills' SKILL.md folders to give training the same system
    # prompt. Their Python modules stay installed in the kernel venv, exactly as in eval.
    bundled = f"{h.PRIME_AGENT_DIR}/{commit}/bin/skills"
    if os.path.isdir(bundled):
        shutil.rmtree(bundled)
        os.makedirs(bundled)
    # the harness checks readiness under flock(1) on this file as the rollout user, who can't
    # create it in the root-owned dir: flock only needs to open an existing file for reading
    lock = f"{h.PRIME_AGENT_DIR}/install.lock"
    open(lock, "a").close()
    os.chmod(lock, 0o644)
    # world-readable so the unprivileged agent user can run the kernel the root install built
    subprocess.run(["chmod", "-R", "a+rX", h.PRIME_AGENT_DIR, args.skill_dst, shared_home], check=True)
    print("kernel python ->", os.path.realpath(f"{venv}/bin/python"))
    agent_ok = subprocess.run(["setpriv", "--reuid=rollout0", "--regid=rollout0", "--init-groups", "--",
                               f"{venv}/bin/python", "-c", "import geo_rlm_skill, rlm; assert callable(rlm.spawn)"],
                              env={"PATH": os.environ.get("PATH", ""), "HOME": "/tmp"})
    if agent_ok.returncode != 0:
        raise SystemExit("an unprivileged rollout user cannot run the kernel venv's Python")
    print(f"prime-agent {h.PRIME_AGENT_VERSION} + geo_rlm_skill ready in {venv}")


if __name__ == "__main__":
    main()
