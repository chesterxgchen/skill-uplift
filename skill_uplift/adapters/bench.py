"""Write a Harbor run folder as an agent-skills-bench result root.

skill_uplift.analysis (copied from agent-skills-bench) reads a result root:
``run_plan.json`` plus one record folder per run under ``records/``. This
module builds that root from a skill-uplift run folder so the full
agent-skills-bench report (identity, aggregates, winner policy, FL workflow,
RCA, metrics, quality signals, structure, activity, Why, charts) is produced
from Harbor trials. It reuses agent-skills-bench's own code for every step it
can: scenario compilation (``pair_compilation_from_options``), event parsers,
workspace-delta capture, record synthesis, timing, replay, and reports.

Harbor-specific inputs and how they map:

| agent-skills-bench record      | Harbor source                                                    |
|--------------------------------|------------------------------------------------------------------|
| agent_events.jsonl             | agent/claude-code.txt or agent/codex.txt (JSON lines), with      |
|                                | per-event timestamps rebuilt from the agent's session log        |
| agent_stderr.txt               | the non-JSON lines of the same file                              |
| agent_last_message.txt         | Claude's result event, or Codex's last agent_message             |
| workspace_delta/, manifest     | the generated task's starting project + the verifier's evidence  |
|                                | (created/modified files, simulation logs), via capture_workspace_delta |
| timing.json                    | result.json phase timestamps                                     |
| container_exit_code.json       | 0, or 1 when the trial recorded an exception                     |
| skills_list.json (with_skills) | the run's skills/ folder                                         |
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from skill_uplift.analysis.harness.agents.registry import load_agent_adapter
from skill_uplift.analysis.harness.artifacts import (
    capture_workspace_delta,
    iter_files_no_symlink_dirs,
    write_workspace_baseline,
)

from skill_uplift.analysis.harness.host.build import resolve_and_stage_evaluation_criteria
from skill_uplift.analysis.harness.host.common import HostCliOptions
from skill_uplift.analysis.harness.host_environment import write_host_environment
from skill_uplift.analysis.harness.profile_metadata import PROFILE_METADATA_SCHEMA_VERSION, write_root_descriptor
from skill_uplift.analysis.harness.host.runner import (
    pair_compilation_from_options,
    replay_result_root,
    write_benchmark_reports,
)
from skill_uplift.analysis.harness.records import (
    AgentRecordSynthesisInputs,
    merge_record,
    synthesize_agent_record,
    write_run_summary,
)
from skill_uplift.analysis.harness.sdks.capture_spec import resolve_capture_spec
from skill_uplift.analysis.harness.container.agent_run import resolve_runtime_output_roots
from skill_uplift.analysis.harness.timing import LifecycleEpochs, finalize_timing
from skill_uplift.loaders.harbor import rewards_valid
from skill_uplift.sdk import CACHE_DIR, Profile, load_profile

VERIFIER_CHECKS_SCRIPT = Path(__file__).with_name("verifier_checks.py")

ARM_FOR_MODE = {"without_skills": "baseline", "with_skills": "with_skills"}


# ---------- small helpers ----------


def _load(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def _parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def _fmt_ts(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _epoch(value: datetime | None) -> int:
    return int(value.timestamp()) if value else 0


def _bench_agent_name(trial_config: dict) -> str:
    agent = trial_config.get("agent") or {}
    name = (agent.get("name") or "").lower()
    import_path = (agent.get("import_path") or "").lower()
    if "claude" in name or "claude" in import_path:
        return "claude"
    if "codex" in name or "codex" in import_path:
        return "codex"
    raise SystemExit(f"No agent-skills-bench event parser for Harbor agent {name or import_path!r}")


# ---------- agent events ----------


def _split_stream(path: Path) -> tuple[list[dict], list[str]]:
    events, stderr = [], []
    if not path.is_file():
        return events, stderr
    for line in path.read_text(errors="replace").splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            if line.strip():
                stderr.append(line)
            continue
        if isinstance(value, dict):
            events.append(value)
        elif line.strip():
            stderr.append(line)
    return events, stderr


def _fill_timestamps(times: list[datetime | None], start: datetime | None, end: datetime | None) -> list[datetime]:
    """Fill gaps from the previous known time (or the next, or the run start), keeping order."""
    filled: list[datetime | None] = list(times)
    last = start
    for i, value in enumerate(filled):
        if value is None:
            filled[i] = last
        else:
            last = value
    nxt = end
    for i in range(len(filled) - 1, -1, -1):
        if filled[i] is None:
            filled[i] = nxt
        else:
            nxt = filled[i]
    fallback = start or end or datetime.now(timezone.utc)
    return [value or fallback for value in filled]


def _session_logs(agent_dir: Path, folder: str, pattern: str, *, depth: int | None = None) -> Iterator[Path]:
    root = _unlinked_path(agent_dir, folder)
    if root is None or not root.is_dir():
        return
    for path in sorted(iter_files_no_symlink_dirs(root)):
        rel = path.relative_to(root)
        if not rel.match(pattern) or (depth is not None and len(rel.parts) != depth):
            continue
        log = _unlinked_path(root, rel.as_posix())
        if log is not None and log.is_file():
            yield log


def _claude_times(events: list[dict], agent_dir: Path) -> list[datetime | None]:
    by_uuid: dict[str, datetime] = {}
    for session in _session_logs(agent_dir, "sessions/projects", "*.jsonl", depth=2):
        for line in session.read_text(errors="replace").splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            stamp = _parse_ts(entry.get("timestamp")) if isinstance(entry, dict) else None
            if stamp and entry.get("uuid"):
                by_uuid[entry["uuid"]] = stamp
    return [_parse_ts(e.get("written_at")) or by_uuid.get(e.get("uuid") or "") for e in events]


_CODEX_ROLLOUT_KINDS = {"CommandExecution": "command_execution", "FileChange": "file_change", "AgentMessage": "agent_message"}


def _codex_times(events: list[dict], agent_dir: Path) -> list[datetime | None]:
    """Match stream items to the rollout's item_completed entries by per-kind order.

    The stream (item_N ids) and the rollout (exec-<uuid> ids) list the same
    command, file-change, and message items in the same order. A started item
    takes the time of the rollout tool call that launched it.
    """
    completed: dict[str, list[datetime]] = {kind: [] for kind in _CODEX_ROLLOUT_KINDS.values()}
    tool_calls: list[datetime] = []
    session_start = session_end = None
    for rollout in _session_logs(agent_dir, "sessions", "rollout-*.jsonl"):
        for line in rollout.read_text(errors="replace").splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            stamp = _parse_ts(entry.get("timestamp"))
            payload = entry.get("payload") or {}
            if not stamp:
                continue
            if entry.get("type") == "session_meta" and session_start is None:
                session_start = stamp
            ptype = payload.get("type")
            if ptype == "task_complete":
                session_end = stamp
            if ptype in ("custom_tool_call", "function_call"):
                tool_calls.append(stamp)
            if entry.get("type") == "event_msg" and ptype == "item_completed":
                kind = _CODEX_ROLLOUT_KINDS.get((payload.get("item") or {}).get("type"))
                if kind:
                    completed[kind].append(stamp)
    index = {kind: 0 for kind in completed}
    completed_time: dict[str, datetime] = {}
    times: list[datetime | None] = []
    for event in events:
        etype, item = event.get("type"), event.get("item") or {}
        kind, item_id = item.get("type"), item.get("id")
        stamp = None
        if etype == "item.completed" and kind in completed and index[kind] < len(completed[kind]):
            stamp = completed[kind][index[kind]]
            index[kind] += 1
            completed_time[item_id] = stamp
        elif etype in ("thread.started", "turn.started"):
            stamp = session_start
        elif etype == "turn.completed":
            stamp = session_end
        times.append(stamp)
    # A started item: the latest tool call at or before its completion.
    for i, event in enumerate(events):
        item = event.get("item") or {}
        if event.get("type") == "item.started" and item.get("id") in completed_time:
            done = completed_time[item["id"]]
            launched = [t for t in tool_calls if t <= done]
            times[i] = launched[-1] if launched else done
    return times


def write_agent_events(agent: str, trial_dir: Path, record_dir: Path, start: datetime | None, end: datetime | None) -> dict:
    events, stderr, raw_times = [], [], []
    agent_dir = _unlinked_path(trial_dir, "agent")
    if agent_dir is not None:
        stream = _unlinked_path(agent_dir, "claude-code.txt" if agent == "claude" else "codex.txt")
        if stream is not None:
            events, stderr = _split_stream(stream)
        if events:
            timestamp_events = _claude_times if agent == "claude" else _codex_times
            raw_times = timestamp_events(events, agent_dir)
    known = sum(1 for t in raw_times if t is not None)
    times = _fill_timestamps(raw_times, start, end)
    # agent-skills-bench normalizes each line at capture time (event_type,
    # tool_kind, command_text, ...); its parsers read those fields.
    adapter = load_agent_adapter(agent)
    with (record_dir / "agent_events.jsonl").open("w") as out:
        for event, stamp in zip(events, times):
            stamped = {"harness_timestamp": _fmt_ts(stamp), **event}
            stamped.setdefault("timestamp", _fmt_ts(stamp))
            normalized = adapter.normalize_event(json.dumps(stamped)) or stamped
            normalized["harness_timestamp"] = _fmt_ts(stamp)
            out.write(json.dumps(normalized, sort_keys=True) + "\n")
    (record_dir / "agent_stderr.txt").write_text("\n".join(stderr) + ("\n" if stderr else ""))

    last = ""
    if agent == "claude":
        for event in reversed(events):
            if event.get("type") == "result" and isinstance(event.get("result"), str):
                last = event["result"]
                break
    else:
        for event in reversed(events):
            item = event.get("item") or {}
            if event.get("type") == "item.completed" and item.get("type") == "agent_message":
                last = item.get("text") or ""
                break
    (record_dir / "agent_last_message.txt").write_text(last)
    return {"event_count": len(events), "timestamped_from_agent_logs": known, "stderr_lines": len(stderr)}


# ---------- workspace delta ----------


PROJECT_DIR = "source"  # the starting project's folder inside the trial workspace (/workspace/source)
OUTSIDE_PROJECT = "_outside_project"  # agent files written outside the project folder


def _project_rel(rel: str) -> str:
    """Map a /workspace-relative path to one relative to the project folder."""
    parts = Path(rel).parts
    if parts and parts[0] == PROJECT_DIR:
        return Path(*parts[1:]).as_posix()
    return (Path(OUTSIDE_PROJECT) / rel).as_posix()


def _safe_rel(rel) -> bool:
    """A relative path with no '..' parts."""
    return isinstance(rel, str) and bool(rel) and not Path(rel).is_absolute() and ".." not in Path(rel).parts


def _unlinked_path(root: Path, rel: str) -> Path | None:
    """Find a trial artifact without following any links below its root."""
    if root.is_symlink() or not _safe_rel(rel):
        return None
    path = root
    for part in Path(rel).parts:
        path = path / part
        if path.is_symlink():
            return None
    return path


def _contained(root: Path, rel: str) -> Path | None:
    """Keep the parent inside root. The caller can safely unlink a leaf link."""
    path = root / rel
    try:
        resolved_root = root.resolve()
        resolved = path.parent.resolve() / path.name
    except (OSError, RuntimeError):
        return None
    return path if resolved.is_relative_to(resolved_root) and resolved != resolved_root else None


def _remove(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _clear_way(root: Path, dst: Path) -> None:
    """Make room for a file at dst: a file or dangling link where one of its
    folders goes, and whatever is at dst itself, is removed (the agent replaced
    it). Links to folders stay; _contained already kept them inside root."""
    current = root
    for part in dst.relative_to(root).parts[:-1]:
        current = current / part
        if not current.is_dir() and (current.is_symlink() or current.exists()):
            current.unlink()
        current.mkdir(exist_ok=True)
    _remove(dst)


def _selected_result_artifact(checks: dict) -> str | None:
    selected = checks.get("selected_result_artifact")
    if _safe_rel(selected):
        return Path(selected).as_posix()
    # Older FedStats runs saved the same numbered copies but recorded only the
    # original container path of the selected output in checks.json.
    best = checks.get("best_output")
    outputs = checks.get("stats_outputs")
    if isinstance(best, dict) and best.get("path") and isinstance(outputs, list):
        for index, output in enumerate(outputs):
            if isinstance(output, dict) and output.get("path") == best["path"]:
                return f"stats-output/stats-output-{index}.json"
    return None


def _read_verifier_checks(trial_dir: Path) -> dict:
    path = _unlinked_path(trial_dir, "verifier/checks.json")
    checks = _load(path) if path is not None and path.is_file() else None
    return checks if isinstance(checks, dict) else {}


def write_workspace_delta(sdk: str | None, task_dir: Path, trial_dir: Path, record_dir: Path, scratch: Path) -> None:
    """Rebuild the workspace before and after the agent, rooted at the project folder.

    In agent-skills-bench the agent works directly in a copy of the job folder,
    and the job folder itself is a separate, read-only input. Here the agent
    works in /workspace with the project at ./source, so:

    - workspace: the project folder before, and after with the verifier's copies
      of created and modified files (paths relative to the project);
    - input: the project's original files only. Edits to or deletions of them
      are input changes; new files next to them are not.
    """
    checks = _read_verifier_checks(trial_dir)
    delta = checks.get("workspace_delta") or {}
    evidence = _unlinked_path(trial_dir, "verifier/evidence")
    source = task_dir / "environment" / "source"
    before, after, input_after = scratch / "before", scratch / "after", scratch / "input_after"
    legacy = scratch / "legacy-stats-output"
    _remove(legacy)  # this scratch directory is reused by later attempts
    for folder in (before, after, input_after):
        shutil.rmtree(folder, ignore_errors=True)
        if source.is_dir():
            shutil.copytree(source, folder, symlinks=True)
        else:
            folder.mkdir(parents=True)
    # Paths come from the trial's checks.json: never touch anything outside
    # the reconstruction folders or read outside the verifier's evidence.
    # Deletions go first, so a file replaced by a folder (or the reverse) is
    # gone before the new entry is written.
    for rel in delta.get("deleted", []):
        for root in (after, input_after):
            dst = _contained(root, _project_rel(rel)) if _safe_rel(rel) else None
            if dst is not None:
                _remove(dst)
    for kind in ("created", "modified"):
        for rel in delta.get(kind, []):
            src = _unlinked_path(evidence, f"workspace/{rel}") if evidence is not None and _safe_rel(rel) else None
            if src is None or not src.is_file():
                continue
            targets = [after] + ([input_after] if kind == "modified" else [])
            for root in targets:
                dst = _contained(root, _project_rel(rel))
                if dst is None:
                    continue
                _clear_way(root, dst)
                shutil.copy2(src, dst)

    spec = resolve_capture_spec(sdk)
    # Template contract: a verifier puts runtime output (SDK run folders, result
    # files) under evidence/runtime/<label>/. Older NVFLARE verifiers used
    # evidence/simulation-*/ and evidence/stats-output-*.json; read those too.
    runtime_sources = []
    if evidence is not None:
        runtime_dir = _unlinked_path(evidence, "runtime")
        if runtime_dir is not None and runtime_dir.is_dir():
            runtime_sources.extend(
                (path.name, path) for path in sorted(runtime_dir.iterdir()) if not path.is_symlink() and path.is_dir()
            )
        runtime_sources.extend(
            (path.name, path) for path in sorted(evidence.glob("simulation-*")) if not path.is_symlink() and path.is_dir()
        )
        stats_files = [
            path for path in sorted(evidence.glob("stats-output-*.json")) if not path.is_symlink() and path.is_file()
        ]
        # A legacy copy must not overwrite a current verifier artifact.
        if stats_files and not any(label == "stats-output" for label, _ in runtime_sources):
            legacy.mkdir(parents=True)
            for path in stats_files:
                shutil.copy2(path, legacy / path.name)
            runtime_sources.append(("stats-output", legacy))

    # Run/output folders the agent created INSIDE the project are runtime
    # output, not generated source: find them by the SDK capture spec's
    # simulate_job-scoped output markers (as agent-skills-bench does) and
    # capture them as runtime artifacts instead of changed files.
    run_markers = tuple(m for m in spec.runtime_output_markers if "simulate_job" in m)
    in_project_runs = [
        (f"workspace/{root.relative_to(after).as_posix()}", root)
        for _label, root in resolve_runtime_output_roots(run_markers, [after], existing_sources=runtime_sources)
        if root != after
    ]
    runtime_sources += in_project_runs

    baseline = record_dir / "workspace_baseline_manifest.json"
    write_workspace_baseline(before, baseline)
    capture_workspace_delta(
        after,
        baseline,
        record_dir / "workspace_delta",
        record_dir / "workspace_delta_manifest.json",
        scratch / "no-runtime-root",
        delta_scope="agent_workspace",
        extra_runtime_artifact_sources=runtime_sources,
        structure_file_names=spec.structure_file_names,
        exclude_source_dirs=[root for _label, root in in_project_runs],
        selected_result_artifact=_selected_result_artifact(checks),
    )
    input_baseline = record_dir / "input_baseline_manifest.json"
    write_workspace_baseline(before, input_baseline)
    capture_workspace_delta(
        input_after,
        input_baseline,
        record_dir / "input_delta",
        record_dir / "input_delta_manifest.json",
        scratch / "no-runtime-root",
        delta_scope="input_snapshot",
        include_runtime_artifacts=False,
        structure_file_names=spec.structure_file_names,
    )


# ---------- one run ----------


def _arm_trial_dirs(run_dir: Path, arm: str) -> list[Path]:
    arm_dir = _unlinked_path(run_dir, arm)
    if arm_dir is None:
        return []
    return sorted(p for p in arm_dir.glob("*__*") if not p.is_symlink() and p.is_dir())


def _first_trial_config(run_dir: Path) -> Path | None:
    for arm in ARM_FOR_MODE.values():
        for trial in _arm_trial_dirs(run_dir, arm):
            config = _unlinked_path(trial, "config.json")
            if config is not None and config.is_file():
                return config
    return None


def arm_trials(run_dir: Path, arm: str) -> list[Path]:
    """The arm's Harbor trials in the order they started (attempt 1, 2, ...)."""
    trials = []
    for trial in _arm_trial_dirs(run_dir, arm):
        result = _unlinked_path(trial, "result.json")
        if result is not None and result.is_file():
            trials.append(trial)

    def started(trial: Path) -> str:
        return str((_load(trial / "result.json", {}) or {}).get("started_at") or "")

    return sorted(trials, key=lambda t: (started(t), t.name))


def _verifier_source_policy(rewards: dict, valid: bool) -> tuple[str, str]:
    if not valid:
        return "not_captured", "Harbor did not record a valid verifier score."
    if rewards.get("source_unmodified") == 1:
        return "pass", "The task verifier found the starting project unchanged."
    if "source_unmodified" not in rewards or rewards.get("reward") == 1:
        return "not_required", "The task verifier's verdict governs changes to the starting project."
    return "fail", "The task verifier rejected changes to the starting project."


def _fedstats_csv_selectors(checks: dict, trials: Iterable[Path]) -> dict[str, str] | None:
    if checks.get("kind", "tabular") != "tabular":
        return None
    csv_format = checks.get("csv_format")
    if csv_format is None:
        # Runs saved before materialization recorded defaults can still name
        # the effective format in the verifier's own checks.
        for trial in trials:
            expected = _read_verifier_checks(trial).get("expected")
            if isinstance(expected, dict) and expected.get("csv_format") in ("header", "no_header"):
                csv_format = expected["csv_format"]
                break
    if csv_format == "no_header":
        return {"data-format": "no_header"}
    if csv_format == "header":
        return {}
    return None


def write_record(entry: dict, result_root: Path, run_dir: Path, task_dir: Path, sdk: str, identity: dict) -> dict:
    mode = entry["mode"]
    arm = ARM_FOR_MODE[mode]
    trials = arm_trials(run_dir, arm)
    record_dir = result_root / entry["record_dir"]
    record_dir.mkdir(parents=True, exist_ok=True)
    # Repeat k (1-based) is the arm's k-th attempt; a single-attempt plan has no repeat index.
    attempt = (entry.get("repeat_index") or 1) - 1
    if attempt >= len(trials):
        _write(record_dir / "container_exit_code.json", {"exit_code": 1})
        _write(record_dir / "host_case_error.json", {"error": f"no attempt {attempt + 1} under {run_dir / arm}"})
        return {"mode": mode, "trial": None}
    trial = trials[attempt]
    result = _load(trial / "result.json", {}) or {}
    rewards = (result.get("verifier_result") or {}).get("rewards") or {}
    reward_valid = rewards_valid(result)
    _write(record_dir / "sdk_wheel_metadata.json", identity)
    # The task verifier's verdict for this run, for the diagnostics investigator:
    # the facts behind each score, and the scores Harbor recorded. A reward Harbor
    # marked invalid is left out, so nothing compares it as an outcome.
    (record_dir / "verifier").mkdir(exist_ok=True)
    checks = _unlinked_path(trial, "verifier/checks.json")
    if checks is not None and checks.is_file():
        shutil.copyfile(checks, record_dir / "verifier" / "checks.json")
    if reward_valid and rewards:
        _write(record_dir / "verifier" / "reward.json", rewards)
    staged_rules = result_root / "_criteria" / "evaluation_rules"
    if staged_rules.is_dir():
        shutil.copytree(staged_rules, record_dir / "evaluation_rules", dirs_exist_ok=True)
    agent = entry["agent"]
    execution = result.get("agent_execution") or {}
    start, end = _parse_ts(execution.get("started_at")), _parse_ts(execution.get("finished_at"))
    trial_start, trial_end = _parse_ts(result.get("started_at")), _parse_ts(result.get("finished_at"))

    event_info = write_agent_events(agent, trial, record_dir, start, end)
    shutil.copy2(task_dir / "instruction.md", record_dir / "prompt.txt")
    exception = result.get("exception_info")
    agent_exit = 1 if exception else 0
    _write(record_dir / "container_exit_code.json", {"exit_code": agent_exit})
    if exception:
        _write(
            record_dir / "agent_exit_summary.json",
            {
                "classifier": "harbor",
                "failure_category": exception.get("exception_type"),
                "classification_excerpt": (exception.get("exception_message") or "")[:2000],
            },
        )
    if mode == "with_skills":
        skills = sorted(p.name for p in (run_dir / "skills").iterdir() if (p / "SKILL.md").is_file())
        _write(record_dir / "skills_list.json", {"agent": agent, "available": skills})

    adapter = load_agent_adapter(agent)
    events_path = record_dir / "agent_events.jsonl"
    _write(record_dir / "agent_usage.json", adapter.parse_usage(events_path))
    _write(record_dir / "agent_activity.json", adapter.parse_activity(events_path))

    scratch = result_root / "_reconstructed" / mode
    write_workspace_delta(sdk, task_dir, trial, record_dir, scratch)

    model = ((result.get("agent_info") or {}).get("model_info") or {}).get("name") or entry.get("agent_model")
    records_dir = record_dir / "records"
    records_dir.mkdir(exist_ok=True)
    elapsed = int((end - start).total_seconds()) if start and end else 0
    common = dict(
        mode=mode,
        elapsed_seconds=elapsed,
        agent_exit=agent_exit,
        skills_enabled=mode == "with_skills",
        skill_run_mode=mode,
        agent=agent,
        agent_model=model,
        agent_model_source="harbor_result" if model else "adapter_default",
    )
    synthesize_agent_record(
        AgentRecordSynthesisInputs(
            agent_record_path=records_dir / f"{mode}_agent_record.json",
            records_dir=records_dir,
            events_path=events_path,
            usage_path=record_dir / "agent_usage.json",
            activity_path=record_dir / "agent_activity.json",
            last_message_path=record_dir / "agent_last_message.txt",
            input_dir=scratch / "after",
            run_start_time_ns=int(start.timestamp() * 1e9) if start else 0,
            workspace_delta_manifest_path=record_dir / "workspace_delta_manifest.json",
            input_delta_manifest_path=record_dir / "input_delta_manifest.json",
            prompt_path=record_dir / "prompt.txt",
            source_input_policy=_verifier_source_policy(rewards, reward_valid),
            **common,
        )
    )
    final_record = records_dir / f"{mode}_record.json"
    merge_record(agent_record_path=records_dir / f"{mode}_agent_record.json", final_record_path=final_record, usage_path=record_dir / "agent_usage.json", **common)
    write_run_summary(final_record, record_dir / "run_summary.json", print_summary=False)

    env_setup = result.get("environment_setup") or {}
    verifier = result.get("verifier") or {}
    e = lambda span, key: _epoch(_parse_ts((span or {}).get(key)))  # noqa: E731
    epochs = [
        _epoch(trial_start),
        e(env_setup, "started_at"), e(env_setup, "finished_at"),
        e(env_setup, "finished_at"), e(env_setup, "finished_at"),
        e(result.get("agent_setup"), "started_at"), e(result.get("agent_setup"), "finished_at"),
        _epoch(start), _epoch(end),
        e(verifier, "started_at"), e(verifier, "finished_at"),
        e(verifier, "finished_at"), e(verifier, "finished_at"),
        _epoch(trial_end),
    ]
    finalize_timing(
        record_dir / "run_summary.json",
        final_record,
        record_dir / "timing.json",
        record_dir / "agent_activity.json",
        LifecycleEpochs.from_sequence(epochs),
    )
    _write(
        record_dir / "harbor_source.json",
        {
            "trial_dir": str(trial),
            "harbor_rewards": rewards,
            "harbor_reward_valid": reward_valid,
            "harbor_exception": (exception or {}).get("exception_type"),
            **event_info,
        },
    )
    return {"mode": mode, "trial": str(trial), **event_info}


# ---------- whole run ----------


def has_agent_events(run_dir: Path) -> bool:
    """True when the run's trials come from an agent this adapter can parse (Claude, Codex)."""
    config_path = _first_trial_config(run_dir.resolve())
    if config_path is None:
        return False
    try:
        _bench_agent_name(_load(config_path, {}) or {})
    except SystemExit:
        return False
    return True


def _stage_evaluation_criteria(
    profile: Profile | None, lock: dict, sdk: str | None, result_root: Path
) -> dict | None:
    """Stage the SDK's evaluation criteria (e.g. NVFLARE's skill evals) for the report.

    The SDK profile names them with `evaluation_criteria` (a path in the SDK
    source); agent-skills-bench's own staging converts and validates them.
    """
    relative = profile.evaluation_criteria if profile else None
    commit = (lock.get("source") or {}).get("commit")
    if not (profile and relative and commit and sdk):
        return None
    candidate = CACHE_DIR / profile.name / commit / "src" / relative
    if not candidate.exists():
        return None
    staging = result_root / "_criteria"
    prepared = resolve_and_stage_evaluation_criteria(
        sdk=SimpleNamespace(name=sdk),
        source=SimpleNamespace(repo_path=None),
        explicit_path=str(candidate),
        context=staging,
    )
    return {
        "entrypoint": prepared.staged_entrypoint,
        "sha256": prepared.sha256,
        "source_format": prepared.source_format,
        "source_path": str(prepared.source_path),
        "source_type": "sdk_source",
    }



_DIAGNOSTIC_FILES = (
    "diagnostics_status.json",
    "diagnostics_console.log",
    "code_quality_assessment.json",
    "diagnostics_fingerprint.json",
)
_FINGERPRINT_FILE = "diagnostics_fingerprint.json"
_EVIDENCE_FILES = ("harbor_source.json", "agent_events.jsonl", "verifier/checks.json", "verifier/reward.json")


def _evidence_fingerprint(result_root: Path) -> str:
    """A digest of every record's trial evidence (Harbor result, agent events,
    verifier output): diagnostics are reused only while it is unchanged,
    since an investigation reads a run and its peer."""
    import hashlib

    digest = hashlib.sha256()
    plan = _load(result_root / "run_plan.json", {}) or {}
    for entry in sorted(plan.get("entries") or [], key=lambda e: str(e.get("record_dir"))):
        record = _contained(result_root, str(entry.get("record_dir") or "")) if entry.get("record_dir") else None
        for name in _EVIDENCE_FILES:
            path = record / name if record is not None else None
            digest.update(f"{entry.get('record_dir')}/{name}\0".encode())
            if path is not None and path.is_file() and not path.is_symlink():
                digest.update(path.read_bytes())
    return digest.hexdigest()


def _is_diagnostic(rel: Path) -> bool:
    return "rca" in rel.parts[:-1] or rel.name in _DIAGNOSTIC_FILES


def _save_diagnostics(result_root: Path) -> Path:
    """Copy the agent-driven diagnostics (RCA folders, code-quality assessments,
    diagnostics status) out of a result root about to be rebuilt; they cost an
    agent run each and the trial records they describe do not change."""
    saved = Path(tempfile.mkdtemp(prefix="skill_uplift_diagnostics_"))
    # The evidence these diagnostics were made from; a fingerprint carried over
    # from a failed rebuild (restored into a partial tree) is kept as it was.
    fingerprint = _load(result_root / _FINGERPRINT_FILE, {}) or {}
    if not fingerprint.get("evidence"):
        fingerprint = {"evidence": _evidence_fingerprint(result_root)}
    _write(saved / _FINGERPRINT_FILE, fingerprint)
    for path in iter_files_no_symlink_dirs(result_root):
        rel = path.relative_to(result_root)
        if _is_diagnostic(rel) and rel.name != _FINGERPRINT_FILE and not path.is_symlink() and path.is_file():
            (saved / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, saved / rel)
    return saved


def _restore_diagnostics(saved: Path, result_root: Path, *, all_records: bool = False) -> None:
    """Put saved diagnostics back where their record folder still exists (or,
    with all_records, everywhere: after a failed rebuild, so the next rebuild
    still finds them)."""
    try:
        for path in iter_files_no_symlink_dirs(saved):
            rel = path.relative_to(saved)
            parts = rel.parts
            record = Path(*parts[: parts.index("rca")]) if "rca" in parts[:-1] else rel.parent
            dst = _contained(result_root, rel.as_posix())
            if dst is not None and (all_records or (result_root / record).is_dir()):
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dst)
    finally:
        shutil.rmtree(saved, ignore_errors=True)


def build_result_root(run_dir: Path, result_root: Path | None = None) -> Path:
    run_dir = run_dir.resolve()
    output = result_root if result_root is not None else run_dir / "bench"
    if output.is_symlink():
        raise SystemExit(f"Refusing to write a report through a symlink: {output}")
    if output.name in ("", ".."):
        raise SystemExit(f"Give a dedicated report directory: {output}")
    # Resolve the parent but keep the leaf as supplied. rmtree refuses a leaf
    # symlink even if the path has changed since the check above.
    result_root = output.parent.resolve() / output.name
    if run_dir.is_relative_to(result_root):
        raise SystemExit(f"The report directory cannot contain the run directory: {result_root}")
    task_input = _load(run_dir / "task_input.json", {}) or {}
    lock = _load(run_dir / "sdk.lock.json", {}) or {}
    profile = load_profile(lock["sdk"]) if lock.get("sdk") else None
    evaluation_task = task_input.get("evaluation_task")
    if not evaluation_task and profile is not None:
        evaluation_task = profile.template_evaluation_tasks.get(task_input.get("template"))
    task_dir = run_dir / "task" / task_input.get("name", "")
    if not (task_dir / "instruction.md").is_file():
        raise SystemExit(f"{run_dir} has no generated task (task/<name>/instruction.md)")
    first_trial = _first_trial_config(run_dir)
    if first_trial is None:
        raise SystemExit(f"{run_dir} has no Harbor trials")
    trial_config = _load(first_trial, {}) or {}
    agent = _bench_agent_name(trial_config)
    model = (trial_config.get("agent") or {}).get("model_name")
    if model and "/" in model:
        model = model.split("/", 1)[1]

    saved_diagnostics = _save_diagnostics(result_root) if result_root.exists() else None
    try:
        if result_root.exists():
            shutil.rmtree(result_root)
        result_root.mkdir(parents=True)
        # The job is named after the task; its folder is the task's starting project.
        job_input = result_root / "job_input" / task_input["name"]
        shutil.copytree(task_dir / "environment" / "source", job_input, symlinks=True)
        # The guidance the agent had, for the diagnostics investigator: the skills
        # given to the with_skills run and the task prompt both runs received.
        context = result_root / "context"
        if (run_dir / "skills").is_dir():
            shutil.copytree(run_dir / "skills", context / "skills", symlinks=True)
        context.mkdir(exist_ok=True)
        shutil.copyfile(task_dir / "instruction.md", context / "task_prompt.md")
        # One repeat per attempt: agent-skills-bench pairs repeat k of both arms
        # for pass@k and paired deltas with bootstrap confidence intervals.
        trial_lists = [arm_trials(run_dir, arm) for arm in ARM_FOR_MODE.values()]
        attempts = max(map(len, trial_lists))
        options = HostCliOptions(
            job_input=job_input,
            prompt_path=task_dir / "instruction.md",
            result_root=result_root,
            agent=agent,
            model=model or None,
            workflow=task_input.get("workflow") or evaluation_task,
            repeats=attempts,
        )
        selectors = None
        if evaluation_task == "federated-statistics":
            selectors = _fedstats_csv_selectors(task_input.get("checks") or {}, (trial for arm in trial_lists for trial in arm))
        compilation = pair_compilation_from_options(options, evaluation_task=evaluation_task, evaluation_selectors=selectors)
        for entry in compilation.run_plan.get("entries", []):
            entry["acceptance_checks"] = {"script": str(VERIFIER_CHECKS_SCRIPT), "timeout_seconds": 60}
        _write(result_root / "scenario.json", compilation.scenario)
        _write(result_root / "run_plan.json", compilation.run_plan)
        _write(result_root / "skill_uplift_source.json", {"run_dir": str(run_dir), "sdk_lock": lock, "task_input": task_input})

        # The copied analysis resolves SDK-specific capture and report rules by this
        # id; an unknown or absent id gets its generic (empty) rules.
        sdk = lock.get("analysis_plugin") or lock.get("sdk")
        identity = {
            "schema_version": PROFILE_METADATA_SCHEMA_VERSION,
            "sdk_name": sdk,
            "benchmark_profile_id": sdk,
            "report_plugin_id": sdk,
            "capture_spec_version": "1",
        }
        criteria = _stage_evaluation_criteria(profile, lock, sdk, result_root)
        write_root_descriptor(result_root, {**identity, **({"evaluation_criteria": criteria} if criteria else {})})
        write_host_environment(result_root)
        for entry in compilation.run_plan.get("entries", []):
            write_record(entry, result_root, run_dir, task_dir, sdk, identity)
        for scratch in ("_reconstructed", "_criteria"):
            shutil.rmtree(result_root / scratch, ignore_errors=True)
    except BaseException:
        # A failed rebuild leaves bench/ partial: put every saved diagnostic back
        # so the next rebuild still finds it (each cost an agent run).
        if saved_diagnostics is not None:
            result_root.mkdir(parents=True, exist_ok=True)
            _restore_diagnostics(saved_diagnostics, result_root, all_records=True)
        raise
    if saved_diagnostics is not None:
        saved_evidence = (_load(saved_diagnostics / _FINGERPRINT_FILE, {}) or {}).get("evidence")
        if saved_evidence == _evidence_fingerprint(result_root):
            _restore_diagnostics(saved_diagnostics, result_root)
        else:
            # The trial evidence changed: earlier diagnostics describe other runs.
            print("Diagnostics: earlier results dropped (the trial evidence changed); rerun bin/diagnose.sh")
            shutil.rmtree(saved_diagnostics, ignore_errors=True)
    replay_result_root(result_root)
    write_benchmark_reports(result_root)
    from skill_uplift.diagnostics import append_attempt_diagnostics

    append_attempt_diagnostics(result_root)
    return result_root
