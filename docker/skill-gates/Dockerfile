# SkillEvaluator Tier-1 (keyless static checks) for the skill gates stage
# (skill_uplift/skill_gates.py). Everything is pinned and provisioned at build
# time; at scan time the network is used only for vulnerability lookups (OSV.dev),
# never for packages. The base image is pinned by digest, the tools by commit,
# and every Python dependency by the constraints files (frozen from a working
# image), so two builds of this file get the same scanners. To upgrade, change
# the pins, build, and refreeze the constraints from the new image.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

# SkillEvaluator v1.4.0 and the SkillSpector it pins, v2.13.7 (utils/scanner_install.py).
ARG SKILLEVALUATOR_SHA=38ff45ea3e78c87f7f55db996a69ad239ee9cc88
ARG SEMGREP_VERSION=1.172.0
ARG SKILLSPECTOR_SHA=c323ad4c43e3c8f2de051572cc25b2711d11e648

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Caches (SkillSpector, Gitleaks) live under this home, shared by any runtime user.
ENV HOME=/opt/gates-home XDG_CACHE_HOME=/opt/gates-home/.cache \
    PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
COPY constraints*.txt /opt/constraints/
RUN pip install -c /opt/constraints/constraints.txt \
    "skillevaluator[security] @ git+https://github.com/NVIDIA/SkillEvaluator.git@${SKILLEVALUATOR_SHA}"
# Semgrep in its own environment, as SkillEvaluator's docs install it (its
# dependencies conflict with SkillEvaluator's).
RUN UV_TOOL_DIR=/opt/tools UV_TOOL_BIN_DIR=/usr/local/bin uv tool install \
    -c /opt/constraints/constraints-semgrep.txt "semgrep==${SEMGREP_VERSION}"

# SkillSpector installed here and used directly: SkillEvaluator's managed copy
# runs through `uv tool run`, which fetches dependencies from PyPI at scan time.
RUN UV_TOOL_DIR=/opt/tools UV_TOOL_BIN_DIR=/usr/local/bin UV_PYTHON_INSTALL_DIR=/opt/python \
    uv tool install --python 3.12.16 \
    -c /opt/constraints/constraints-skillspector.txt "git+https://github.com/NVIDIA/SkillSpector.git@${SKILLSPECTOR_SHA}" \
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
