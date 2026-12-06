# Prime Agent + the geo-rlm skill, for a container with no internet route.
# Build context: repo root.  docker compose -f deploy/docker-compose.yml build agent
FROM python:3.11-slim

ARG PRIME_AGENT_VERSION=0.10.7
# sha256 of prime-agent-0.10.7-linux-x64.tar.gz, as pinned by verifiers' prime_agent harness
ARG PRIME_AGENT_SHA256=a14141f82aebc88c98f0bc9c78a3def758c5c9d8851acdddcacae1ea337bd600

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* && pip install --no-cache-dir uv

RUN set -e; cd /tmp; \
    f="prime-agent-${PRIME_AGENT_VERSION}-linux-x64.tar.gz"; \
    curl -fsSL --retry 5 "https://github.com/PrimeIntellect-ai/prime-agent/releases/download/v${PRIME_AGENT_VERSION}/$f" -o "$f"; \
    echo "${PRIME_AGENT_SHA256}  $f" | sha256sum -c -; \
    mkdir -p /opt/prime-agent && tar -xzf "$f" -C /opt/prime-agent && rm "$f"; \
    ln -s /opt/prime-agent/prime-agent /usr/local/bin/prime-agent; \
    [ "$(prime-agent --version)" = "${PRIME_AGENT_VERSION}" ]

# Kernel runtime only. Bootstrap installs every bundled skill (websearch, refine, agent-message,
# rlm-heartbeat, ...) editable into the kernel venv; --no-skills only hides their SKILL.md, the
# Python packages stay importable. Uninstall them and delete their sources so model code can't
# import them. Keep prime-agent-runtime (the `rlm` module our skill uses).
RUN prime-agent --prime-agent-bootstrap
RUN set -e; py=/root/.prime/agent/kernel-venv/bin/python; \
    uv pip uninstall --python "$py" agent-message agent-observe compact edit goal refine \
        rlm-heartbeat prime-agent-skill-attach-image prime-agent-skill-attach-video \
        prime-agent-skill-websearch; \
    rm -rf /opt/prime-agent/skills/*; \
    for m in websearch refine goal compact edit agent_message agent_observe rlm_heartbeat; do \
        ! "$py" -c "import $m" 2>/dev/null || { echo "bundled skill $m still importable"; exit 1; }; \
    done

COPY skill /opt/geo_skill
RUN set -e; py=/root/.prime/agent/kernel-venv/bin/python; \
    uv pip install --python "$py" /opt/geo_skill; \
    "$py" -c "import geo_rlm_skill, rlm"

WORKDIR /work
CMD ["sleep", "infinity"]
