"""Agent-driven diagnostics for a run's full report (agent-skills-bench's "why").

Two optional steps from agent-skills-bench, run on the result root the adapter
writes (RUN/bench/):

- root-cause analysis: an investigator agent explains each with-skills
  regression the report flags (failure, failed check, slowdown, more tokens);
- code-quality evaluation: an agent judges each arm's generated code against
  the SDK plugin's criteria.

The evidence was written by the agent under test, so the investigator only runs
in a container (skill-uplift-investigator:<agent>) with the evidence mounted
read-only and the vendor key passed as an environment variable; it never runs on
the host. The image is built here on first use, with the same agent CLI version
as the host. Both steps reuse the copied agent-skills-bench code unchanged and
regenerate the full report when they add a result.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

from skill_uplift.sdk import ROOT

INVESTIGATOR_DOCKERFILE_DIR = ROOT / "docker" / "investigator"
STATUS_FILE = "diagnostics_status.json"
CREDENTIAL_ENV = {
    "claude": ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_AUTH_TOKEN"),
    "codex": ("OPENAI_API_KEY",),
}
_INSTALL_LABEL = "skill-uplift.install"


def host_cli_version(agent: str) -> str:
    """The version of the agent CLI installed on the host, or "" if none."""
    try:
        out = subprocess.run([agent, "--version"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
    match = re.search(r"\d+\.\d+\.\d+", out)
    return match.group(0) if match else ""


def investigator_build(agent: str) -> dict:
    """Image tag and build inputs for an agent's investigator image."""
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter(agent)
    args = adapter.build_args(cli_version=host_cli_version(agent))
    return {
        "image": adapter.image_targets().report,
        "install": args["AGENT_INSTALL_COMMAND"],
        "home": adapter.container_home,
    }


def ensure_investigator_image(agent: str) -> str:
    """Build the investigator image unless one with the same agent install exists."""
    build = investigator_build(agent)
    inspect = subprocess.run(
        ["docker", "image", "inspect", "--format", f'{{{{ index .Config.Labels "{_INSTALL_LABEL}" }}}}', build["image"]],
        capture_output=True,
        text=True,
    )
    if inspect.returncode == 0 and inspect.stdout.strip() == build["install"]:
        return build["image"]
    print(f"Building {build['image']} ({build['install']}) ...", flush=True)
    subprocess.run(
        [
            "docker", "build", "--quiet",
            "--build-arg", f"AGENT_INSTALL_COMMAND={build['install']}",
            "--build-arg", f"AGENT_HOME={build['home']}",
            "--label", f"{_INSTALL_LABEL}={build['install']}",
            "-t", build["image"],
            str(INVESTIGATOR_DOCKERFILE_DIR),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return build["image"]


def diagnose(run_dir: Path, agent: str = "claude") -> Path:
    """Run root-cause analysis and code-quality evaluation on RUN/bench/ and
    refresh its reports. Only diagnostics missing from earlier runs are run.
    Returns the result root; progress is recorded in diagnostics_status.json."""
    from skill_uplift.adapters.bench import build_result_root
    from skill_uplift.analysis.harness.host.runner import (
        autorun_code_quality_evaluations,
        autorun_rca_investigations,
    )

    if agent not in CREDENTIAL_ENV:
        raise SystemExit(f"Investigator agent must be one of {sorted(CREDENTIAL_ENV)}, got {agent!r}")
    if not any(os.environ.get(name) for name in CREDENTIAL_ENV[agent]):
        names = " / ".join(CREDENTIAL_ENV[agent])
        raise SystemExit(
            f"The {agent} investigator needs {names} in the environment (the container gets no host files). "
            "Run bin/diagnose.sh, which discovers them as bin/run.sh does."
        )
    run_dir = Path(run_dir).resolve()
    result_root = run_dir / "bench"
    if not (result_root / "run_plan.json").is_file():
        result_root = build_result_root(run_dir)
    status = result_root / STATUS_FILE
    status.write_text(json.dumps({"status": "running", "agent": agent}) + "\n")
    try:
        ensure_investigator_image(agent)
        # The copied code picks the investigator by this variable (else the first built image).
        os.environ["SKILL_UPLIFT_INVESTIGATOR"] = agent
        logs = (result_root / "diagnostics_console.log",)
        autorun_rca_investigations(result_root, logs=logs, only_missing=True)
        autorun_code_quality_evaluations(result_root, logs=logs, only_missing=True)
    except BaseException as exc:
        status.write_text(json.dumps({"status": "failed", "agent": agent, "error": f"{type(exc).__name__}: {exc}"}) + "\n")
        raise
    status.write_text(json.dumps({"status": "done", "agent": agent}) + "\n")
    return result_root
