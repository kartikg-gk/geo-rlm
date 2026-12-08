#!/bin/sh
# Algorithm parity with FineEnvs run 1 (TRL GRPOTrainer), in georlm-train-dev:
#   docker run --rm -v "<repo>:/repo" -v "<deps>:/deps" georlm-train-dev sh /repo/train/trl_parity_check.sh
# Installs CPU torch and prime-rl's own package (no deps), then runs prime-rl's advantage tests
# (with the patch) and our gradient-parity test against TRL's loss.
set -eu
sh /repo/train/dev_check.sh > /tmp/dev_check.log 2>&1 || { tail -30 /tmp/dev_check.log; exit 1; }
echo "dev checks: $(tail -1 /tmp/dev_check.log)"
export UV_LINK_MODE=copy
uv pip install -q --system torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -q --system --no-deps -e /deps/prime-rl
# prime-rl's orchestrator imports (pinned as in its uv.lock); enough for its algorithm tests on CPU
uv pip install -q --system jaxtyping beartype psutil setproctitle loguru rich msgpack pyzmq msgspec prometheus_client \
  pyzstd wandb==0.27.0 wandb-workspaces==0.4.3 prime-runs==0.1.6
# prime-rl's loss module imports the model zoo: triton + fla import on CPU (they fall back), so the
# parity test runs prime-rl's real compute_loss, not a replica
uv pip install -q --system triton flash-linear-attention
cd /deps/prime-rl && python -m pytest -q -p no:cacheprovider tests/unit/orchestrator/test_advantage.py 2>&1 | tail -3
cd /repo && python -m pytest -q -s -p no:cacheprovider tests_train/test_trl_parity.py 2>&1 | grep -E "our path|passed|failed|Error" | sort | uniq -c
