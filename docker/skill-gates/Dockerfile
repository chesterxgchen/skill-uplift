# SkillEvaluator Tier-1 (keyless static checks) for the skill gates stage
# (skill_uplift/skill_gates.py). Everything is pinned and provisioned at build
# time; at scan time the network is used only for vulnerability lookups (OSV.dev).
FROM python:3.12-slim

ARG SKILLEVALUATOR_REF=v1.4.0
ARG SEMGREP_VERSION=1.172.0

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Caches (SkillSpector, Gitleaks) live under this home, shared by any runtime user.
ENV HOME=/opt/gates-home XDG_CACHE_HOME=/opt/gates-home/.cache \
    PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
RUN pip install "skillevaluator[security] @ git+https://github.com/NVIDIA/SkillEvaluator.git@${SKILLEVALUATOR_REF}"
# Semgrep in its own environment, as SkillEvaluator's docs install it (its
# dependencies conflict with SkillEvaluator's).
RUN UV_TOOL_DIR=/opt/tools UV_TOOL_BIN_DIR=/usr/local/bin uv tool install "semgrep==${SEMGREP_VERSION}"

# Warm-up scan: SkillEvaluator provisions its pinned SkillSpector and Gitleaks on
# first use. Doing it here bakes them into the image.
RUN mkdir -p /tmp/warm/demo && printf -- '---\nname: demo\ndescription: Use when testing the gate image.\n---\n\n# Demo\n\n## Instructions\n\nSay hello.\n' > /tmp/warm/demo/SKILL.md \
    && (skillevaluator tier1 /tmp/warm/demo --no-llm -r json -o /tmp/warm/out || true) \
    && test -s /tmp/warm/out/skillevaluator-tier1.json \
    && python -c "import json,sys; d=json.load(open('/tmp/warm/out/skillevaluator-tier1.json')); sys.exit(1 if d['incomplete_scans'] else 0)" \
    && rm -rf /tmp/warm && chmod -R a+rwX /opt/gates-home

WORKDIR /work
ENTRYPOINT ["skillevaluator"]
