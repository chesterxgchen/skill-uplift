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
as the host. Both steps reuse the agent-skills-bench analysis and
regenerate the full report when they add a result.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

from skill_uplift.claude_auth import TOKEN_FILE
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


def _write_status(result_root: Path, payload: dict) -> None:
    """Write diagnostics_status.json without following a link planted at that path."""
    target = result_root / STATUS_FILE
    # The temp file is created exclusively (O_EXCL|O_NOFOLLOW), so a planted link is never
    # followed; os.replace then replaces any link at the target instead of writing through it.
    from skill_uplift.runlock import replacement_temp

    # Private by default (it can hold diagnostic error details); an existing file keeps its mode.
    fd, tmp = replacement_temp(target, new_mode=0o600)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(json.dumps(payload) + "\n")
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _result_root(run_dir: Path) -> Path:
    """RUN/bench/, built (with the adapter's output checks) when missing; never a link.
    The caller holds the run's lock, so the unlocked builder is used."""
    from skill_uplift.adapters.bench import _build_result_root as build_result_root

    result_root = run_dir / "bench"
    if result_root.is_symlink() or (result_root.exists() and not result_root.is_dir()):
        raise SystemExit(f"Refusing to write diagnostics through a symlink or non-folder: {result_root}")
    if not (result_root / "run_plan.json").is_file() or (result_root / "run_plan.json").is_symlink():
        result_root = build_result_root(run_dir)
    return result_root


def run_root_cause_analysis(result_root: Path, invoker, agent: str) -> dict:
    """One investigation per (trial, observation), each trial paired with its own
    peer by run ID; investigations already on disk are kept."""
    from skill_uplift.analysis.harness.rca import _topic_slug, resolve_auto_seeds, run_investigation

    outcome = {"investigated": [], "failed": []}
    plan = json.loads((result_root / "run_plan.json").read_text())
    for entry in plan.get("entries") or []:
        mode, run_id, record = str(entry.get("mode")), str(entry.get("run_id") or ""), entry.get("record_dir")
        if not record:
            continue
        for seed in resolve_auto_seeds(result_root, mode, run_id or None):
            topic = str(seed["topic"])
            label = f"{run_id or mode}:{topic}"
            if (result_root / record / "rca" / f"rca_report_{_topic_slug(topic)}.md").is_file():
                continue
            print(f"RCA {label} ({mode}) ...", flush=True)
            try:
                if run_investigation(result_root, mode, invoker, topic=topic, agent_name=agent, run_id=run_id or None):
                    outcome["investigated"].append(label)
            except Exception as exc:  # recorded and reported, never silently "done"
                outcome["failed"].append(f"{label}: {type(exc).__name__}: {exc}")
    return outcome


def _capture_complete(result_root: Path, record_dir: Path) -> bool:
    from skill_uplift.analysis.harness.common import load_json
    from skill_uplift.analysis.harness.reports._loader import CAPTURE_STATE_COMPLETE, capture_state_for_mode

    mode = record_dir.name.removeprefix("mode=")
    record = load_json(record_dir / "benchmark_record.json", None)
    if not isinstance(record, dict) or not record:
        record = load_json(record_dir / "records" / f"{mode}_record.json", {}) or {}
    state, _reason = capture_state_for_mode(
        record_dir,
        summary=load_json(record_dir / "run_summary.json", {}) or {},
        record=record,
        container_exit=load_json(record_dir / "container_exit_code.json", {}) or {},
    )
    return state == CAPTURE_STATE_COMPLETE


def _assessment_covers(path: Path, requested: set) -> bool:
    """An assessment file (not a link) with a verdict for every requested criterion."""
    if path.is_symlink() or not path.is_file():
        return False
    try:
        assessments = json.loads(path.read_text()).get("assessments") or {}
    except (ValueError, AttributeError):
        return False
    return requested <= {key for key, value in assessments.items() if isinstance(value, dict) and value.get("verdict")}


def run_code_quality_evaluation(result_root: Path, invoker, agent: str) -> dict:
    """Code-quality evaluation of every trial (each attempt of each arm) against
    the SDK criteria; assessments already on disk are kept."""
    from skill_uplift.analysis.harness.code_eval import ASSESSMENT_FILENAME, evaluate_code_quality
    from skill_uplift.analysis.harness.reports.benchmark_insights import _as_run_evidence, collect_benchmark_runs
    from skill_uplift.analysis.harness.sdks.report_registry import resolve_from_result_root

    outcome = {"evaluated": [], "failed": []}
    plugin = resolve_from_result_root(result_root)
    bundles = collect_benchmark_runs(result_root)
    plan = json.loads((result_root / "run_plan.json").read_text())
    for entry in plan.get("entries") or []:
        mode, run_id, record = str(entry.get("mode")), str(entry.get("run_id") or ""), entry.get("record_dir")
        bundle = bundles.get(mode) or {}
        record_dir = result_root / str(record or "")
        if not record or not bundle.get("available") or not _capture_complete(result_root, record_dir):
            continue
        try:
            criteria = plugin.code_quality_criteria(_as_run_evidence(bundle))
        except Exception:
            criteria = []
        if not criteria:
            continue
        requested = {str(c.get("key")) for c in criteria if c.get("key")}
        if _assessment_covers(record_dir / ASSESSMENT_FILENAME, requested):
            continue
        label = f"{run_id or mode} ({mode})"
        print(f"Code quality {label}, {len(criteria)} criteria ...", flush=True)
        try:
            path = evaluate_code_quality(
                result_root,
                mode,
                invoker,
                criteria,
                agent_name=agent,
                task=str(bundle.get("evaluation_task") or ""),
                mode_dir=record_dir,
            )
            if path is None:  # criteria were given, so no assessment means no usable verdicts
                outcome["failed"].append(f"{label}: the evaluator returned no usable verdicts")
            elif not _assessment_covers(path, requested):
                # Partial: not kept, so a retry evaluates again.
                Path(path).unlink(missing_ok=True)
                outcome["failed"].append(f"{label}: the evaluator judged only some of the {len(requested)} criteria")
            else:
                outcome["evaluated"].append(label)
        except Exception as exc:
            outcome["failed"].append(f"{label}: {type(exc).__name__}: {exc}")
    return outcome


def _contained_record(result_root: Path, record: str) -> Path | None:
    """A record folder from the run plan that stays inside the result root, with no link on the way."""
    rel = Path(record)
    if rel.is_absolute() or ".." in rel.parts:
        return None
    path = result_root
    for part in rel.parts:
        path = path / part
        if path.is_symlink():
            return None
    return path if path.is_dir() and path.resolve().is_relative_to(result_root.resolve()) else None


def attempt_diagnostics_section(result_root: Path) -> str:
    """Markdown listing the diagnostics of every attempt after the first of each
    arm (the full report's sections show each arm's first run)."""
    from skill_uplift.analysis.harness.common import load_json

    plan = load_json(result_root / "run_plan.json", {}) or {}  # unreadable plan: no footer
    if not isinstance(plan, dict) or not isinstance(plan.get("entries"), list):
        return ""
    first_seen, lines = set(), []
    for entry in plan.get("entries") or []:
        if not isinstance(entry, dict):  # as the report loader does: skip malformed entries
            continue
        mode, record = str(entry.get("mode")), entry.get("record_dir")
        if not record or mode not in first_seen:
            first_seen.add(mode)
            continue
        record_dir = _contained_record(result_root, str(record))
        if record_dir is None:
            continue
        items = []
        rca_dir = record_dir / "rca"
        reports = sorted(rca_dir.glob("rca_report_*.md")) if rca_dir.is_dir() and not rca_dir.is_symlink() else []
        for report in (r for r in reports if r.is_file() and not r.is_symlink()):
            verdict = ""
            text = report.read_text(errors="replace").split("### Verdict", 1)
            if len(text) == 2:
                verdict = next((line.strip() for line in text[1].splitlines() if line.strip()), "")
            topic = report.stem.removeprefix("rca_report_")
            items.append(f"RCA ({topic}): [{report.name}]({report.relative_to(result_root).as_posix()})" + (f" — {verdict}" if verdict else ""))
        assessment = record_dir / "code_quality_assessment.json"
        if assessment.is_file() and not assessment.is_symlink():
            try:
                verdicts = [str(v.get("verdict")) for v in (json.loads(assessment.read_text()).get("assessments") or {}).values()]
            except (ValueError, AttributeError):
                verdicts = []
            counts = ", ".join(f"{v}: {verdicts.count(v)}" for v in sorted(set(verdicts)))
            items.append(f"code quality: [{assessment.name}]({assessment.relative_to(result_root).as_posix()})" + (f" ({counts})" if counts else ""))
        if items:
            attempt = entry.get("repeat_index") or entry.get("run_id")
            lines.append(f"- **{mode}, attempt {attempt}** (`{entry.get('run_id')}`)")
            lines += [f"  - {item}" for item in items]
    if not lines:
        return ""
    return "\n## Diagnostics for other attempts\n\nThe sections above show each arm's first attempt; these are the agent-driven diagnostics of the others.\n\n" + "\n".join(lines) + "\n"


def _secrets(agent: str) -> list[str]:
    return [os.environ[name] for name in CREDENTIAL_ENV[agent] if len(os.environ.get(name, "")) >= 16]


def redact(value, agent: str):
    """The value with the investigator's credential values replaced (strings, lists, dicts)."""
    if isinstance(value, str):
        for secret in _secrets(agent):
            value = value.replace(secret, "[REDACTED]")
        return value
    if isinstance(value, list):
        return [redact(item, agent) for item in value]
    if isinstance(value, dict):
        return {key: redact(item, agent) for key, item in value.items()}
    return value


def redact_credentials(result_root: Path, agent: str) -> int:
    """Replace the investigator's credential values in every diagnostics output
    (RCA trails and reports, code-quality assessments, logs); returns the files changed."""
    secrets = _secrets(agent)
    changed = 0
    for path in result_root.rglob("*"):
        rel = path.relative_to(result_root)
        if path.is_symlink() or not path.is_file():
            continue
        if not ("rca" in rel.parts[:-1] or path.name in ("code_quality_assessment.json", "diagnostics_console.log")):
            continue
        text = path.read_text(errors="replace")
        redacted = text
        for secret in secrets:
            redacted = redacted.replace(secret, "[REDACTED]")
        if redacted != text:
            from skill_uplift.runlock import write_report_file

            write_report_file(path, redacted)
            changed += 1
    return changed


def diagnose(run_dir: Path, agent: str = "claude") -> Path:
    """Run root-cause analysis and code-quality evaluation on RUN/bench/ and
    refresh its reports. Only diagnostics missing from earlier runs are run.

    bench/diagnostics_status.json ends "done" only when every step succeeded,
    and only after the final reports are written; otherwise "failed" with each
    failure listed, and the reports say so."""
    if agent not in CREDENTIAL_ENV:
        raise SystemExit(f"Investigator agent must be one of {sorted(CREDENTIAL_ENV)}, got {agent!r}")
    has_file = agent == "claude" and os.environ.get(TOKEN_FILE)
    if not has_file and not any(os.environ.get(name) for name in CREDENTIAL_ENV[agent]):
        names = " / ".join(CREDENTIAL_ENV[agent])
        raise SystemExit(
            f"The {agent} investigator needs {names} in the environment (the container gets no host files). "
            "Run `uplift diagnose RUN`, which discovers them as `uplift run` does."
        )
    from skill_uplift.runlock import RUN_MARKER, run_lock

    # The same rule the copied report tools use to find (and lock) a run's report
    # (skill_uplift.runlock.managed_run_dir): a saved bench/ without its run folder
    # is not diagnosed, since its writers could not all agree on a lock.
    if not (Path(run_dir) / RUN_MARKER).is_file():
        raise SystemExit(f"{run_dir} is not a skill-uplift run folder (no task_input.json next to bench/)")

    # One writer per run (skill_uplift.runlock): while diagnostics run, a report
    # rebuild of this run stops at once, and the reverse. Not re-entrant: inside,
    # the report is built with the unlocked builder.
    with run_lock(Path(run_dir), f"running {agent} diagnostics"):
        return _diagnose(Path(run_dir).resolve(), agent)


def _diagnose(run_dir: Path, agent: str) -> Path:
    from skill_uplift.analysis.harness.host.runner import write_benchmark_reports
    from skill_uplift.analysis.harness.rca import auto_diagnostic_step_timeout_seconds, resolve_invoker

    result_root = _result_root(run_dir)

    def status(state: str, **extra) -> None:
        # Provider errors can echo request details; nothing persisted or printed keeps the key.
        _write_status(result_root, redact({**result, **extra, "status": state}, agent))

    def fail(message: str):
        redact_credentials(result_root, agent)
        status("failed", error=message)
        write_benchmark_reports(result_root)  # rendered with the DIAGNOSTICS FAILED state
        raise SystemExit(redact(f"Diagnostics failed: {message}", agent))

    result = {"agent": agent}
    status("running")
    try:
        ensure_investigator_image(agent)
        # The copied code picks the investigator by this variable (else the first built image).
        os.environ["SKILL_UPLIFT_INVESTIGATOR"] = agent
        _name, invoker = resolve_invoker(
            agent, sandbox="docker", step_timeout_seconds=auto_diagnostic_step_timeout_seconds()
        )
        result["root_cause_analysis"] = run_root_cause_analysis(result_root, invoker, agent)
        result["code_quality"] = run_code_quality_evaluation(result_root, invoker, agent)
    except (Exception, SystemExit) as exc:  # the Docker invoker reports a missing image as SystemExit
        fail(f"{type(exc).__name__}: {exc}")
    result["redacted_files"] = redact_credentials(result_root, agent)
    failures = result["root_cause_analysis"]["failed"] + result["code_quality"]["failed"]
    if failures:
        fail(f"{len(failures)} diagnostic step(s) failed:\n  " + "\n  ".join(failures))
    # Final reports first (rendered as final), then the done signal, only if every report rendered.
    status("finalizing")
    rendered = write_benchmark_reports(result_root)
    if any(code != 0 for code in rendered.values()):
        fail(f"report rendering failed: {rendered}")
    status("done")
    return result_root
