# Linux dev/test box for the training path (prime-rl configs and the sealed runtime need Linux).
# Sources are mounted at run time (no copy of cache/ or secrets):
#   docker build -t georlm-train-dev -f train/dev.Dockerfile train
#   docker run --rm -v "<repo>:/repo" -v "<repo>/../geo-rlm-deps:/deps:ro" georlm-train-dev /repo/train/dev_check.sh
FROM python:3.12-slim
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends util-linux curl ca-certificates git \
    && rm -rf /var/lib/apt/lists/* && pip install --no-cache-dir uv \
    && for i in $(seq 0 31); do useradd --no-create-home --home-dir /nonexistent --shell /bin/sh rollout$i; done
WORKDIR /repo
