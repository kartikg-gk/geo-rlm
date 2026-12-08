#!/bin/sh
# Inside georlm-train-dev: install pinned deps from /deps, then validate the RL config and run the
# training-side tests (taskset, reward parity, sealed-runtime isolation) on Linux as root.
set -eu
export UV_LINK_MODE=copy OPENBLAS_NUM_THREADS=1
uv pip install -q --system -e /deps/verifiers -e /deps/prime-rl/packages/prime-rl-configs
uv pip install -q --system --no-deps -e /repo -e /repo/taskset
uv pip install -q --system numpy pillow py360convert reverse_geocoder matplotlib httpx pyyaml pytest \
  "openenv-core==0.3.0" "fastapi>=0.110" "uvicorn>=0.30" "opentelemetry-api<1.46"
python - <<'EOF'
import tomllib
from prime_rl.configs.entrypoints.rl import RLConfig
cfg = RLConfig.model_validate(tomllib.load(open("/repo/train/rl.toml", "rb")))
src = cfg.orchestrator.train.source[0]
print("rl.toml VALID | algo", cfg.orchestrator.train.algo.type,
      "scale_by_group_std", getattr(cfg.orchestrator.train.algo, "scale_by_group_std", "MISSING"),
      "| harness", src.env.agent.harness.id, "| runtime", type(src.env.agent.runtime).__name__,
      "| max_turns", src.env.agent.max_turns, "| lora r", cfg.trainer.model.lora.rank)
EOF
python -m pytest -q /repo/tests_train
