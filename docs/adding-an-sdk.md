# Adding an SDK

An SDK plugin is one folder under `sdks/`. Nothing else in the repository
changes. `sdks/nvflare/` is a complete example.

## 1. Profile

Create `sdks/<name>/profile.toml`.

Build from a git checkout (the checkout is read with `git archive` and never
modified):

```toml
name = "mysdk"
display_name = "My SDK"
default_task = "first-task"

[source]
type = "repo"
repo = "~/src/mysdk"           # override with --sdk-repo or SDK_REPO
default_ref = "origin/main"

[build]
command = ["uv", "build", "--wheel", "--out-dir", "{dist}"]
wheel_glob = "mysdk-*.whl"
# version_env = "MYSDK_BASE_VERSION"   # only if the build needs a version for untagged commits

[skills]
path = "skills"                 # each child folder contains SKILL.md
```

Or use prebuilt files:

```toml
[source]
type = "wheels"
wheels = ["~/dist/mysdk-1.2.0-py3-none-any.whl"]
skills = "~/src/mysdk/skills"
```

Then run `bin/prepare-sdk.sh --sdk mysdk` and check the printed `lock.json`.

## 2. Task

Create `sdks/<name>/tasks/<task>/` in Harbor's task format.

`instruction.md` is the prompt, given to both arms verbatim. Write it the way a
user would, without naming the skills.

`task.toml`:

```toml
schema_version = "1.4"

[metadata]
description = "What the agent must achieve."

[agent]
timeout_sec = 1800.0

[verifier]
timeout_sec = 300.0

[environment]
build_timeout_sec = 1200.0
workdir = "/workspace"
cpus = 4
memory_mb = 8192
```

`environment/Dockerfile` installs the staged SDK wheels and the starting
project, and records a baseline manifest so the verifier can see what changed:

```dockerfile
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates procps git \
    && rm -rf /var/lib/apt/lists/*
COPY sdk/ /opt/sdk/
RUN pip install --no-cache-dir /opt/sdk/*.whl
WORKDIR /workspace
COPY source/ /workspace/source/
RUN mkdir -p /opt/task && python - <<'EOF'
import hashlib, json
from pathlib import Path
root = Path("/workspace")
manifest = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}
Path("/opt/task/baseline_manifest.json").write_text(json.dumps(manifest, indent=2))
EOF
```

If the starting project lives in the SDK source, put its path in
`source_path.txt` (for example `examples/quickstart/source`); `prepare-sdk.sh`
copies it to `environment/source/`. Otherwise commit the project under
`environment/` and copy it in the Dockerfile.

Preinstall heavy framework dependencies in the image when installing them is
not what the skills are meant to help with; otherwise every trial measures a
download.

## 3. Verifier

`tests/test.sh` runs in the agent's container after the agent finishes. It must
write `/logs/verifier/reward.json`:

```json
{"reward": 1, "output_present": 1, "result_correct": 1}
```

- Use 0/1 values. `reward` is the overall pass, normally all checks passing.
- Every key becomes a report row, labelled by the plugin.
- Check what the agent produced (files, logs, outputs), not what it said.
- Write `/logs/verifier/checks.json` with the facts behind each score, and copy
  useful evidence (created files, SDK logs) into `/logs/verifier/evidence/`
  with a size cap. Harbor keeps both with the trial.
- If the SDK lets the agent choose output locations, search for the output by
  its structure rather than a fixed path.

`sdks/nvflare/tasks/convert-pytorch/tests/check.py` is a complete example.

## 4. Report plugin (optional)

`sdks/<name>/plugin.py`:

```python
SCORE_LABELS = {
    "reward": "Success (all checks)",
    "output_present": "Output written",
    "result_correct": "Result matches ground truth",
}

def describe_trial(checks: dict) -> str:
    return f"{checks.get('summary', '')}"
```

Without a plugin, rows use the score keys and the per-trial summary is empty.

## 5. Check it

```bash
bin/prepare-sdk.sh --sdk mysdk
harbor run -p sdks/mysdk/tasks/first-task -a nop -o jobs/smoke --job-name baseline   # verifier with no agent
bin/run.sh --sdk mysdk --task first-task --agent claude --attempts 1
python3 -m skill_uplift report jobs/<run-folder>
```

A no-op agent run should build the image, run the verifier, and score 0 on
everything the agent must produce.
