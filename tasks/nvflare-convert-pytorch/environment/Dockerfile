# Both arms (with and without skills) run in this same image; only the skills
# Harbor injects into the agent's skills folder differ.
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates procps git \
    && rm -rf /var/lib/apt/lists/*

# CPU PyTorch is preinstalled so trials measure the conversion, not a large
# framework download. The agent still checks requirements as the skill directs.
RUN pip install --no-cache-dir "torch==2.9.1" --index-url https://download.pytorch.org/whl/cpu

# NVFLARE wheel built by bin/prepare-sdk.sh from the pinned revision.
COPY sdk/ /opt/sdk/
RUN pip install --no-cache-dir /opt/sdk/nvflare-*.whl && nvflare --version

WORKDIR /workspace
COPY source/ /workspace/source/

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
