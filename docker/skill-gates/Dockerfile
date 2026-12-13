# SkillEvaluator Tier-1 (keyless static checks) for the skill gates stage
# (skill_uplift/skill_gates.py). Everything is pinned and provisioned at build
# time; at scan time the network is used only for vulnerability lookups (OSV.dev),
# never for packages.
FROM python:3.12-slim

ARG SKILLEVALUATOR_REF=v1.4.0
ARG SEMGREP_VERSION=1.172.0
# The SkillSpector version SkillEvaluator 1.4.0 pins (utils/scanner_install.py).
ARG SKILLSPECTOR_VERSION=2.13.7

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Caches (SkillSpector, Gitleaks) live under this home, shared by any runtime user.
ENV HOME=/opt/gates-home XDG_CACHE_HOME=/opt/gates-home/.cache \
    PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
RUN pip install "skillevaluator[security] @ git+https://github.com/NVIDIA/SkillEvaluator.git@${SKILLEVALUATOR_REF}"
# Semgrep in its own environment, as SkillEvaluator's docs install it (its
# dependencies conflict with SkillEvaluator's).
RUN UV_TOOL_DIR=/opt/tools UV_TOOL_BIN_DIR=/usr/local/bin uv tool install "semgrep==${SEMGREP_VERSION}"

# SkillSpector installed here and used directly: SkillEvaluator's managed copy
# runs through `uv tool run`, which fetches dependencies from PyPI at scan time.
RUN UV_TOOL_DIR=/opt/tools UV_TOOL_BIN_DIR=/usr/local/bin UV_PYTHON_INSTALL_DIR=/opt/python \
    uv tool install --python 3.12 "git+https://github.com/NVIDIA/SkillSpector.git@v${SKILLSPECTOR_VERSION}" \
    && skillspector --version
ENV SKILLEVALUATOR_SKILLSPECTOR_PATH=/usr/local/bin/skillspector

# Warm-up scan: SkillEvaluator provisions its pinned Gitleaks on first use;
# doing it here bakes it into the image. The scan must use the installed
# SkillSpector, not a managed copy.
RUN mkdir -p /tmp/warm/demo && printf -- '---\nname: demo\ndescription: Use when testing the gate image.\n---\n\n# Demo\n\n## Instructions\n\nSay hello.\n' > /tmp/warm/demo/SKILL.md \
    && (skillevaluator tier1 /tmp/warm/demo --no-llm -r json -o /tmp/warm/out || true) \
    && test -s /tmp/warm/out/skillevaluator-tier1.json \
    && python -c "import json,sys; d=json.load(open('/tmp/warm/out/skillevaluator-tier1.json')); sys.exit(1 if d['incomplete_scans'] else 0)" \
    && rm -rf /tmp/warm && chmod -R a+rwX /opt/gates-home

WORKDIR /work
ENTRYPOINT ["skillevaluator"]
