# Both arms (with and without skills) run in this same image; only the skills
# Harbor injects into the agent's skills folder differ.
FROM python:3.12-slim

# nodejs, npm and ripgrep are what Harbor's agent setup (e.g. Codex) would
# otherwise apt-get install in every trial container; Harbor skips packages that
# are already present, so they are installed once here, in the cached image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates procps git nodejs npm ripgrep \
    && rm -rf /var/lib/apt/lists/*

# The Codex CLI, so Codex trials skip Harbor's per-trial install (nvm, Node,
# npm; about two minutes each). Harbor accepts any installed version when none
# is pinned and records it as the agent version. The version is whatever npm
# had when this layer was built; it changes only when the image is rebuilt.
RUN npm install -g @openai/codex && codex --version

# CPU PyTorch is preinstalled so trials measure the conversion, not a large
# framework download. The agent still checks requirements as the skill directs.
RUN pip install --no-cache-dir "torch==2.9.1" --index-url https://download.pytorch.org/whl/cpu

# Placed here when the run's task is generated: sdk/ holds the SDK wheels and
# lock.json; source/ is the task's starting project (the user's job folder).
COPY sdk/ /opt/sdk/
RUN pip install --no-cache-dir /opt/sdk/*.whl && nvflare --version

WORKDIR /workspace
COPY source/ /workspace/source/

# The project's own declared dependencies (e.g. pytorch-lightning, transformers)
# are preinstalled for the same reason; CPU torch above already satisfies torch.
RUN if [ -f /workspace/source/requirements.txt ]; then \
      pip install --no-cache-dir -r /workspace/source/requirements.txt \
        --extra-index-url https://download.pytorch.org/whl/cpu; \
    fi

# A requirements file may name the SDK or pull another version of it. Reinstall
# the SDK wheel under test, then fail the build unless every staged wheel is the
# installed distribution. The exact package set is recorded as evidence.
RUN pip install --no-cache-dir --no-deps --force-reinstall /opt/sdk/*.whl \
    && python - <<'EOF'
import json, re, sys
from importlib import metadata
from pathlib import Path
from urllib.parse import unquote

for wheel in sorted(Path("/opt/sdk").glob("*.whl")):
    name = re.sub(r"[-_.]+", "-", wheel.name.split("-")[0]).lower()
    dist = metadata.distribution(name)
    # pip percent-encodes the recorded file URL (a local version "+" becomes "%2B").
    url = unquote(json.loads(dist.read_text("direct_url.json") or "{}").get("url", ""))
    if not url.endswith("/" + wheel.name):
        sys.exit(f"{name} {dist.version} is installed from {url or 'an index'}, not the SDK wheel {wheel.name}")
    print(f"verified {name} {dist.version} from {wheel.name}")
EOF

# An agent that builds its own environment gets the same SDK: `pip install`
# and `uv pip install` resolve the SDK only to the staged wheel file itself.
# Asking for another version fails instead of installing a release from an
# index. (`uv sync` in project mode is not covered.)
RUN python - <<'EOF'
import re
from pathlib import Path
pins = []
for wheel in sorted(Path("/opt/sdk").glob("*.whl")):
    name = wheel.name.split("-")[0]
    pins.append(f"{re.sub(r'[-_.]+', '-', name).lower()} @ {wheel.as_uri()}")
Path("/opt/sdk/constraints.txt").write_text("\n".join(pins) + "\n")
print(*pins)
EOF
ENV PIP_CONSTRAINT=/opt/sdk/constraints.txt UV_CONSTRAINT=/opt/sdk/constraints.txt

# Data fetcher a task's setup may call (the AMES projects).
COPY download_ames.sh ames_holdout_ids.txt /opt/task/

# The task's setup command (e.g. a data generator), run in the project folder
# before the baseline manifest so its output counts as the starting state.
COPY task_setup.sh /opt/task/setup.sh
# What setup created (generated or downloaded inputs) is snapshotted under
# /opt/task/setup_inputs/ before the agent runs; the verifier saves that copy
# with the trial's evidence so reports show the inputs as the agent got them.
# /var/cache/task-data is a BuildKit cache kept between builds on this machine
# (not part of the image), so downloaded data is fetched once.
RUN --mount=type=cache,target=/var/cache/task-data,sharing=locked \
    cd /workspace && find source -type f | sort > /tmp/pre_setup_files.txt \
    && (cd source && bash /opt/task/setup.sh) \
    && find source -type f | sort | comm -13 /tmp/pre_setup_files.txt - \
    | while IFS= read -r rel; do \
        mkdir -p "/opt/task/setup_inputs/$(dirname "$rel")" && cp -p "$rel" "/opt/task/setup_inputs/$rel"; \
    done \
    && rm /tmp/pre_setup_files.txt

# The packages the trial runs with, recorded after setup (which may install more).
RUN mkdir -p /opt/task && pip freeze > /opt/task/pip-freeze.txt

# Baseline manifest for the verifier: which files existed before the agent ran.
RUN mkdir -p /opt/task && python - <<'EOF'
import hashlib, json
from pathlib import Path
root = Path("/workspace")
manifest = {
    str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted(root.rglob("*")) if p.is_file()
}
Path("/opt/task/baseline_manifest.json").write_text(json.dumps(manifest, indent=2))
EOF
