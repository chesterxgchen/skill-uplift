# Adding an SDK

An SDK plugin is one folder under `sdks/`; its tasks go in `tasks/<sdk>/`.
Nothing else in the repository changes. `sdks/nvflare/` and `tasks/nvflare/`
are a complete example.

```mermaid
flowchart LR
  subgraph PLUGIN["sdks/{sdk}/ · written once"]
    direction TB
    P1["profile.toml<br/>how to build the SDK"] ~~~ P2["templates/{name}/<br/>Dockerfile · verifier · defaults"] ~~~ P3["plugin.py<br/>report labels (optional)"]
  end
  subgraph TASKS["tasks/{sdk}/ · one folder per task"]
    direction TB
    T1["task.toml<br/>source · checks"] ~~~ T2["prompt.md"]
  end
  PLUGIN --> RUN["uplift run tasks/{sdk}/{task}<br/>or uplift run pair --sdk {sdk} …"]
  TASKS --> RUN
```

## 1. Profile: how to build the SDK

Create `sdks/<name>/profile.toml`.

Build from a git checkout (read with `git archive`, never modified):

```toml
name = "mysdk"
display_name = "My SDK"
default_template = "default"
# analysis_plugin = "mysdk"          # id of the full report's capture spec and report plugin (default: name)
# evaluation_criteria = "skills"     # path in the SDK source to evaluation criteria for the full report
# template_evaluation_tasks = { stats = "federated-statistics" }  # report task by template name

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

Keep `CLAUDE_CODE_OAUTH_TOKEN_FILE` outside the wheel and skill inputs.
Preparation stops before cache lookup if any input points to the token,
including through a linked directory, even when an API key takes priority.

Check it with `uplift sdk prepare --sdk mysdk`, which prints the `lock.json`.

## 2. Template: how every task of this SDK runs

Create `sdks/<name>/templates/<template>/`, a Harbor task without a prompt or
project, and name the default in `profile.toml` (`default_template = "<template>"`).
Add more templates when tasks need different checks; a task picks one with
`template = "…"`. NVFLARE has `train` (conversions) and `fedstats` (statistics).
At run time the engine adds `instruction.md`, `environment/sdk/` (the SDK
wheels and `lock.json`), `environment/source/` (the task's starting project),
and `tests/task_checks.json` (the task's `[checks]`).

`templates/<template>/task.toml`:

```toml
schema_version = "1.4"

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

`templates/<template>/environment/Dockerfile` installs the SDK, copies the
project, runs the task's setup command (`task_setup.sh`, written by the engine),
and records which files existed before the agent ran:

```dockerfile
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates procps git \
    && rm -rf /var/lib/apt/lists/*
COPY sdk/ /opt/sdk/
RUN pip install --no-cache-dir /opt/sdk/*.whl
WORKDIR /workspace
COPY source/ /workspace/source/
RUN if [ -f source/requirements.txt ]; then pip install --no-cache-dir -r source/requirements.txt; fi
COPY task_setup.sh /opt/task/setup.sh
RUN cd /workspace/source && bash /opt/task/setup.sh
RUN mkdir -p /opt/task && python - <<'EOF'
import hashlib, json
from pathlib import Path
root = Path("/workspace")
manifest = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}
Path("/opt/task/baseline_manifest.json").write_text(json.dumps(manifest, indent=2))
EOF
```

Preinstall heavy dependencies when installing them is not what the skills are
meant to help with; otherwise every trial measures a download.

### Verifier

`templates/<template>/tests/test.sh` runs in the agent's container after the agent
finishes. It must write `/logs/verifier/reward.json`:

```json
{"reward": 1, "output_present": 1, "result_correct": 1}
```

- Use 0/1 values. `reward` is the overall pass, normally all required checks passing.
- Report `source_unmodified` if the verifier checks whether the agent left the
  starting project unchanged. The full report shows input edits and uses the
  verifier's verdict to decide whether those edits fail the trial.
- Every key becomes a report row, labelled by the plugin.
- Read per-task settings from `/tests/task_checks.json`.
- A local template can define `validate_checks(checks)` in
  `tests/check_settings.py`. Task generation calls it with template defaults
  and all overrides before preparing the SDK. The validator can import sibling
  modules from the template's `tests/` directory. Raise `ValueError` with the
  setting to fix.
- Check what the agent produced (files, logs, outputs), not what it said.
- Write `/logs/verifier/checks.json` with the facts behind each score, and copy
  useful evidence into `/logs/verifier/evidence/`: created and modified files
  under `evidence/workspace/`, runtime output (run folders, logs, result files)
  under `evidence/runtime/<label>/`, which the full report collects
  with a size cap. Harbor keeps both with the trial.
- If the SDK lets the agent choose output locations, search for the output by
  its structure rather than a fixed path.
- End by running `/tests/task/test.sh` if it exists, so a task can add checks.

`sdks/nvflare/templates/train/tests/check.py` (training jobs) and
`sdks/nvflare/templates/fedstats/tests/check.py` (statistics against ground truth
computed from the task's data) are complete examples.

## 3. Report plugin (optional)

`sdks/<name>/plugin.py`:

```python
SCORE_LABELS = {
    "reward": "Success (all required checks)",
    "output_present": "Output written",
    "result_correct": "Result matches ground truth",
}

def describe_trial(checks: dict) -> str:
    return checks.get("summary", "")
```

Without a plugin, rows use the score keys and the per-trial summary is empty.

### Full report (optional)

The full report (`bench/`) works for any SDK with the generic rules. For
SDK-specific capture (which runtime folders and files to collect) and
interpretation (run status, metrics, structure), add a capture spec and a
report plugin in agent-skills-bench's format and register them under your
`analysis_plugin` id; NVFLARE's are in
`skill_uplift/analysis/harness/sdks/nvflare/` (`capture.py`, `plugin.py`). These
will move into `sdks/<name>/` (see the design roadmap).

## 4. Tasks

Add task inputs under `tasks/<name>/` as described in
[tasks/README.md](../tasks/README.md).

## 5. Check it

```bash
uplift sdk prepare --sdk mysdk
uplift run tasks/mysdk/first-task --agent nop          # image build + verifier, no agent
uplift run tasks/mysdk/first-task --agent claude --attempts 1
```

A no-op run should build the image, run the verifier, and score 0 on
everything the agent must produce.
