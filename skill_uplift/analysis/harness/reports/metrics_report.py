# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Generate record-driven benchmark metrics reports."""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

from ..agent_identity import MAX_AGENT_EVENTS_TEXT_BYTES, resolve_agent_model
from ..common import flatten_numbers, load_json, write_json
from ..host_environment import host_os_display
from ..metric_artifacts import validation_metric_from_workspace_delta_manifest
from ..modes import BENCHMARK_RUNS, NO_SKILLS_MODE, WITH_SKILLS_MODE
from ..quality_signals import canonical_metric_name, is_plausible_metric_value
from ._context import ReportContext
from ._lifecycle import diagnostics_report_state, markdown_report_state_note
from ._loader import (
    CAPTURE_STATE_COMPLETE,
    _combined_rca_reports,
    capture_state_for_mode,
    expected_validation_metric_name,
    filter_mode_console,
    final_record_path,
    first_non_empty,
    mode_dir_for_benchmark,
    validation_metric_from_record,
)
from ._runs import read_text
from .benchmark_insights import (
    _report_context,
    _run_shared_skill_display,
    _run_skill_available_display,
    _run_skill_display,
    _run_skill_inspection_display,
    activity_insights_table,
    comparable_metric_name,
    embedded_bar_chart,
    human_readable_status,
    interpretation_section,
    markdown_cell,
    metric_name_for_runs,
    metric_value,
    outcome_metrics_table,
    run_analysis,
    status_summary,
    why_section,
)
from .evidence import RunEvidence, _run_evidence_from_bundle
from .insights._diagnostics import command_failure_diagnostics_table
from .insights._structure import run_host_os_display

# skill-uplift: writes into a run's RUN/bench/ hold that run's lock, so they never
# interleave with a rebuild or agent-driven diagnostics (skill_uplift.runlock).


def _insights_context(root: Path, insight_runs: dict[str, Any]) -> ReportContext:
    """Resolve the captured plugin and build the render context (Inversion 3).

    Identical resolution to ``benchmark_report``: the plugin comes from the
    result root's captured identity, so the metrics report renders through the
    same plugin sidecar instead of an implicit default.
    """

    from ..sdks.report_registry import resolve_from_result_root

    modes = [spec.mode for spec in BENCHMARK_RUNS if spec.mode in insight_runs]
    return _report_context(insight_runs, modes, resolve_from_result_root(root))


def collect_runs(root: Path) -> list[dict[str, Any]]:
    runs = []
    run_plan = load_json(root / "run_plan.json", {}) or {}
    host_environment = load_json(root / "host_environment.json", {}) or {}
    if not isinstance(host_environment, dict):
        host_environment = {}
    root_host_os = host_os_display(host_environment)
    entries = (
        run_plan.get("entries") if isinstance(run_plan, dict) and isinstance(run_plan.get("entries"), list) else []
    )
    for spec in BENCHMARK_RUNS:
        run_plan_entry = next(
            (entry for entry in entries if isinstance(entry, dict) and str(entry.get("mode")) == spec.mode),
            {},
        )
        mode_dir = mode_dir_for_benchmark(root, spec.mode)
        summary = load_json(mode_dir / "run_summary.json", {}) if mode_dir.exists() else {}
        record = load_json(final_record_path(root, spec.mode), {}) if mode_dir.exists() else {}
        activity = load_json(mode_dir / "agent_activity.json", {}) if mode_dir.exists() else {}
        usage = load_json(mode_dir / "agent_usage.json", {}) if mode_dir.exists() else {}
        runtime_image = load_json(mode_dir / "runtime_image.json", {}) if mode_dir.exists() else {}
        dependency_prewarm = load_json(mode_dir / "dependency_prewarm.json", {}) if mode_dir.exists() else {}
        workspace_delta_path = mode_dir / "workspace_delta_manifest.json"
        workspace_delta = load_json(workspace_delta_path, {}) if mode_dir.exists() else {}
        skills_list = load_json(mode_dir / "skills_list.json", {}) if mode_dir.exists() else {}
        if not isinstance(summary, dict):
            summary = {}
        if not isinstance(record, dict):
            record = {}
        if not isinstance(activity, dict):
            activity = {}
        if mode_dir.exists():
            from skill_uplift import measurable

            activity = measurable.guard_activity(activity, mode_dir)
        if not isinstance(usage, dict):
            usage = {}
        if not isinstance(runtime_image, dict):
            runtime_image = {}
        if not isinstance(dependency_prewarm, dict):
            dependency_prewarm = {}
        if not isinstance(workspace_delta, dict):
            workspace_delta = {}
        if not isinstance(skills_list, dict):
            skills_list = {}
        run_host_environment = (
            summary.get("host_environment") if isinstance(summary.get("host_environment"), dict) else host_environment
        )
        run_host_os = first_non_empty(summary.get("host_os"), run_plan_entry.get("host_os"), root_host_os)
        if run_host_os:
            summary = {**summary, "host_os": run_host_os}
        if run_host_environment:
            summary = {**summary, "host_environment": run_host_environment}
        expected_metric = expected_validation_metric_name(record)
        record_metric = validation_metric_from_record(record)
        artifact_metric = validation_metric_from_workspace_delta_manifest(
            workspace_delta,
            workspace_delta_path,
            expected_metric,
        )
        validation_metric = artifact_metric or record_metric
        agent_events_text = (
            read_text(mode_dir / "agent_events.jsonl", max_bytes=MAX_AGENT_EVENTS_TEXT_BYTES)
            if mode_dir.exists()
            else ""
        )
        agent_stderr_text = (
            read_text(mode_dir / "agent_stderr.txt", max_bytes=MAX_AGENT_EVENTS_TEXT_BYTES) if mode_dir.exists() else ""
        )
        configured_agent_model = first_non_empty(
            summary.get("agent_model"),
            record.get("agent_model"),
            run_plan_entry.get("agent_model"),
        )
        configured_model_source = first_non_empty(
            summary.get("model_source"),
            record.get("model_source"),
            run_plan_entry.get("model_source"),
        )
        agent_model, model_source = resolve_agent_model(
            configured_agent_model,
            configured_model_source,
            agent_events_text,
            agent_stderr_text,
        )
        container_exit = load_json(mode_dir / "container_exit_code.json", {}) if mode_dir.exists() else {}
        capture_state, capture_state_reason = capture_state_for_mode(
            mode_dir,
            summary=summary,
            record=record,
            container_exit=container_exit,
        )
        runs.append(
            {
                "mode": spec.mode,
                "label": spec.label,
                "available": mode_dir.exists(),
                "capture_state": capture_state,
                "capture_state_reason": capture_state_reason,
                "skills_enabled": spec.skills_enabled,
                "agent": first_non_empty(summary.get("agent"), record.get("agent"), run_plan_entry.get("agent")),
                "agent_model": agent_model,
                "model_source": model_source,
                "summary": summary,
                "record": record,
                "activity": activity,
                "usage": usage,
                "runtime_image": runtime_image,
                "dependency_prewarm": dependency_prewarm,
                "host_os": run_host_os,
                "host_environment": run_host_environment,
                "skills_list": skills_list,
                "validation_metric": validation_metric,
                "metrics": flatten_numbers(
                    {
                        "summary": summary,
                        "record": record,
                        "activity": activity,
                        "usage": usage,
                        "validation_metric": validation_metric,
                    }
                ),
            }
        )
    return runs


def runs_by_mode_for_insights(root: Path, rows: list[dict[str, Any]]) -> dict[str, RunEvidence]:
    console_text = read_text(root / "console_output.log")
    rows_by_mode = {row["mode"]: row for row in rows if isinstance(row, dict) and isinstance(row.get("mode"), str)}
    run_plan = load_json(root / "run_plan.json", {}) or {}
    host_environment = load_json(root / "host_environment.json", {}) or {}
    if not isinstance(host_environment, dict):
        host_environment = {}
    root_host_os = host_os_display(host_environment)
    scenario_name = run_plan.get("scenario_name") if isinstance(run_plan, dict) else None
    entries = (
        run_plan.get("entries") if isinstance(run_plan, dict) and isinstance(run_plan.get("entries"), list) else []
    )
    runs: dict[str, dict[str, Any]] = {}
    for spec in BENCHMARK_RUNS:
        mode = spec.mode
        row = rows_by_mode.get(mode) or {}
        run_plan_entry = row.get("run_plan_entry") if isinstance(row.get("run_plan_entry"), dict) else {}
        if not run_plan_entry:
            run_plan_entry = next(
                (entry for entry in entries if isinstance(entry, dict) and str(entry.get("mode")) == mode),
                {},
            )
        mode_dir = mode_dir_for_benchmark(root, mode)
        available = bool(row.get("available")) if "available" in row else mode_dir.exists()
        summary = row.get("summary") if isinstance(row.get("summary"), dict) else {}
        record = row.get("record") if isinstance(row.get("record"), dict) else {}
        usage = row.get("usage") if isinstance(row.get("usage"), dict) else {}
        activity = row.get("activity") if isinstance(row.get("activity"), dict) else {}
        runtime_image = row.get("runtime_image") if isinstance(row.get("runtime_image"), dict) else {}
        dependency_prewarm = (
            row.get("dependency_prewarm")
            if isinstance(row.get("dependency_prewarm"), dict)
            else (load_json(mode_dir / "dependency_prewarm.json", {}) if available else {})
        )
        workspace_delta_path = mode_dir / "workspace_delta_manifest.json"
        workspace_delta = (
            row.get("workspace_delta")
            if isinstance(row.get("workspace_delta"), dict)
            else load_json(workspace_delta_path, {}) if available else {}
        )
        skills_list = (
            row.get("skills_list")
            if isinstance(row.get("skills_list"), dict)
            else load_json(mode_dir / "skills_list.json", {}) if available else {}
        )
        if not isinstance(workspace_delta, dict):
            workspace_delta = {}
        if not isinstance(skills_list, dict):
            skills_list = {}
        run_host_environment = (
            summary.get("host_environment")
            if isinstance(summary.get("host_environment"), dict)
            else row.get("host_environment") if isinstance(row.get("host_environment"), dict) else host_environment
        )
        run_host_os = first_non_empty(
            summary.get("host_os"), row.get("host_os"), run_plan_entry.get("host_os"), root_host_os
        )
        if run_host_os:
            summary = {**summary, "host_os": run_host_os}
        if run_host_environment:
            summary = {**summary, "host_environment": run_host_environment}
        validation_metric = row.get("validation_metric") if isinstance(row.get("validation_metric"), dict) else {}
        if not validation_metric:
            expected_metric = expected_validation_metric_name(record)
            artifact_metric = validation_metric_from_workspace_delta_manifest(
                workspace_delta if isinstance(workspace_delta, dict) else {},
                workspace_delta_path,
                expected_metric,
            )
            validation_metric = artifact_metric or validation_metric_from_record(record)
        mode_console_text = read_text(root / f"{mode}.console.log") or filter_mode_console(console_text, mode)
        agent_events_text = (
            read_text(mode_dir / "agent_events.jsonl", max_bytes=MAX_AGENT_EVENTS_TEXT_BYTES) if available else ""
        )
        agent_stderr_text = (
            read_text(mode_dir / "agent_stderr.txt", max_bytes=MAX_AGENT_EVENTS_TEXT_BYTES) if available else ""
        )
        configured_agent_model = first_non_empty(
            row.get("agent_model"),
            summary.get("agent_model"),
            record.get("agent_model"),
        )
        configured_model_source = first_non_empty(
            row.get("model_source"),
            summary.get("model_source"),
            record.get("model_source"),
        )
        agent_model, model_source = resolve_agent_model(
            configured_agent_model,
            configured_model_source,
            agent_events_text,
            agent_stderr_text,
        )
        container_exit = load_json(mode_dir / "container_exit_code.json", {}) if available else {}
        harness_error = load_json(mode_dir / "host_case_error.json", {}) if available else {}
        if not harness_error and available:
            harness_error = load_json(mode_dir / "early_failure.json", {})
        capture_state = str(row.get("capture_state") or "")
        capture_state_reason = str(row.get("capture_state_reason") or "")
        if not capture_state:
            capture_state, capture_state_reason = capture_state_for_mode(
                mode_dir,
                summary=summary,
                record=record,
                container_exit=container_exit,
            )
        runs[mode] = {
            "available": available,
            "capture_state": capture_state,
            "capture_state_reason": capture_state_reason,
            "mode": mode,
            "label": row.get("label") or spec.label,
            "mode_dir": mode_dir,
            "skills": "with skills" if spec.skills_enabled else "without skills",
            "run_plan_entry": dict(run_plan_entry) if isinstance(run_plan_entry, dict) else {},
            "scenario_name": first_non_empty(
                row.get("scenario_name"), run_plan_entry.get("scenario_name"), scenario_name
            ),
            "job_name": first_non_empty(row.get("job_name"), run_plan_entry.get("job_name")),
            "job_slug": first_non_empty(row.get("job_slug"), run_plan_entry.get("job_slug")),
            "job_path": first_non_empty(row.get("job_path"), run_plan_entry.get("job_path")),
            "workflow": first_non_empty(row.get("workflow"), run_plan_entry.get("workflow")),
            "agent": first_non_empty(row.get("agent"), summary.get("agent"), record.get("agent")),
            "agent_model": agent_model,
            "model_source": model_source,
            "run": summary,
            "record": record,
            "container_exit": container_exit,
            "harness_error": harness_error if isinstance(harness_error, dict) else {},
            "usage": usage,
            "activity": activity,
            "workspace_delta": workspace_delta,
            "skills_list": skills_list,
            "runtime_image": runtime_image,
            "dependency_prewarm": dependency_prewarm,
            "agent_last_message": read_text(mode_dir / "agent_last_message.txt") if available else "",
            "agent_stderr": read_text(mode_dir / "agent_stderr.txt") if available else "",
            "agent_events_text": agent_events_text,
            "console_text": mode_console_text,
            # The agent-authored RCA report drives the "Agent root-cause
            # investigation" body in why_section (_agent_rca_section reads
            # run.raw["rca_report"]). collect_benchmark_runs attaches it too;
            # without it here, the primary metrics report renders the RCA
            # heading/tables but silently drops the investigation itself.
            "rca_report": (
                _combined_rca_reports(mode_dir) if available and capture_state == CAPTURE_STATE_COMPLETE else ""
            ),
            "validation_metric": validation_metric or validation_metric_from_record(record),
        }
    # Render from the typed Contract B spine (Inversion 1): the shared
    # benchmark_insights helpers receive RunEvidence, same as benchmark_report.
    return {mode: _run_evidence_from_bundle(bundle) for mode, bundle in runs.items()}


def _row_validation_metric_value(row: dict[str, Any], metric_name: str) -> Any:
    metric = row.get("validation_metric")
    if not isinstance(metric, dict):
        return None
    if canonical_metric_name(metric.get("name")) != canonical_metric_name(metric_name):
        return None
    value = metric.get("value")
    return value if is_plausible_metric_value(metric_name, value) else None


def _row_comparable_metric_name(rows: list[dict[str, Any]]) -> str | None:
    names = []
    for row in rows:
        metric = row.get("validation_metric") if isinstance(row, dict) else None
        if not isinstance(metric, dict) or not metric.get("name"):
            continue
        name = canonical_metric_name(metric.get("name"))
        if name and name not in names:
            names.append(name)
    return names[0] if len(names) == 1 else None


def numeric_comparison(
    rows: list[dict[str, Any]],
    insight_runs: dict[str, RunEvidence] | None = None,
    ctx: ReportContext | None = None,
) -> dict[str, Any]:
    rows_by_mode = {row.get("mode"): row for row in rows if isinstance(row, dict)}
    without = rows_by_mode.get(NO_SKILLS_MODE)
    with_skills = rows_by_mode.get(WITH_SKILLS_MODE)
    if without is None or with_skills is None:
        return {}
    if any(str(row.get("capture_state") or "complete") != "complete" for row in (without, with_skills)):
        return {}
    result: dict[str, Any] = {}
    for key in ("elapsed_seconds", "token_count"):
        left = without["summary"].get(key)
        right = with_skills["summary"].get(key)
        if (
            isinstance(left, (int, float))
            and not isinstance(left, bool)
            and isinstance(right, (int, float))
            and not isinstance(right, bool)
        ):
            result[f"{key}_with_skills_minus_without_skills"] = right - left
    metric_name = (
        comparable_metric_name(insight_runs, ctx) if insight_runs is not None else _row_comparable_metric_name(rows)
    )
    if metric_name:
        if insight_runs is not None:
            evidence = ctx.evidence if ctx is not None else {}
            left = metric_value(insight_runs[NO_SKILLS_MODE], metric_name, evidence.get(NO_SKILLS_MODE))
            right = metric_value(insight_runs[WITH_SKILLS_MODE], metric_name, evidence.get(WITH_SKILLS_MODE))
        else:
            left = _row_validation_metric_value(without, metric_name)
            right = _row_validation_metric_value(with_skills, metric_name)
        if (
            isinstance(left, (int, float))
            and not isinstance(left, bool)
            and isinstance(right, (int, float))
            and not isinstance(right, bool)
        ):
            result[f"validation_metric_{metric_name}_with_skills_minus_without_skills"] = right - left
    return result


def report_summary(
    root: Path,
    title: str,
    rows: list[dict[str, Any]] | None = None,
    insight_runs: dict[str, RunEvidence] | None = None,
    ctx: ReportContext | None = None,
) -> dict[str, Any]:
    rows = collect_runs(root) if rows is None else rows
    insight_runs = runs_by_mode_for_insights(root, rows) if insight_runs is None else insight_runs
    ctx = ctx if ctx is not None else _insights_context(root, insight_runs)
    metric_name = metric_name_for_runs(insight_runs, ctx)
    modes = [spec.mode for spec in BENCHMARK_RUNS if spec.mode in insight_runs]
    return {
        "title": title,
        "result_root": str(root),
        "status": _display_status_summary(insight_runs, modes, ctx),
        "metric_name": metric_name,
        "runs": rows,
        "comparison": numeric_comparison(rows, insight_runs, ctx),
    }


def fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def comparison_label(key: str) -> str:
    metric_prefix = "validation_metric_"
    metric_suffix = "_with_skills_minus_without_skills"
    if key.startswith(metric_prefix) and key.endswith(metric_suffix):
        metric_name = key[len(metric_prefix) : -len(metric_suffix)]
        return f"Validation metric ({metric_name}) with skills minus without skills"
    return key


PHASE_TIMING_COLUMNS = (
    ("container_elapsed_seconds", "Container"),
    ("setup_elapsed_seconds", "Pre-agent"),
    ("skill_exposure_elapsed_seconds", "Skill exposure"),
    ("input_copy_elapsed_seconds", "Input copy"),
    ("prompt_prepare_elapsed_seconds", "Prompt prep"),
    ("agent_elapsed_seconds", "Agent"),
    ("post_process_elapsed_seconds", "Post-process"),
    ("report_elapsed_seconds", "Report"),
)


def _phase_seconds_for_row(row: dict[str, Any]) -> dict[str, Any]:
    run_summary = row.get("summary") if isinstance(row.get("summary"), dict) else {}
    phase_seconds = run_summary.get("phase_seconds")
    return dict(phase_seconds) if isinstance(phase_seconds, dict) else {}


def _phase_timing_rows(summary: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    rows = []
    for row in summary["runs"]:
        phase_seconds = _phase_seconds_for_row(row)
        if phase_seconds:
            rows.append((str(row.get("label") or row.get("mode") or "run"), phase_seconds))
    return rows


def _phase_timing_section(summary: dict[str, Any]) -> str:
    rows = _phase_timing_rows(summary)
    if not rows:
        return ""
    lines = [
        "## Phase Timing",
        "",
        "Pre-agent is the total host/container setup time before the measured agent process starts; the setup subcolumns show captured pieces of that total.",
        "",
        "| Run | " + " | ".join(label for _key, label in PHASE_TIMING_COLUMNS) + " |",
        "|---|" + "|".join("---:" for _key, _label in PHASE_TIMING_COLUMNS) + "|",
    ]
    for label, phase_seconds in rows:
        cells = [fmt(phase_seconds.get(key)) for key, _label in PHASE_TIMING_COLUMNS]
        lines.append(f"| {markdown_cell(label)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _phase_timing_html(summary: dict[str, Any]) -> str:
    rows = _phase_timing_rows(summary)
    if not rows:
        return ""
    headers = "".join(f"<th>{html.escape(label)}</th>" for _key, label in PHASE_TIMING_COLUMNS)
    body_rows = []
    for label, phase_seconds in rows:
        cells = "".join(f"<td>{html.escape(fmt(phase_seconds.get(key)))}</td>" for key, _label in PHASE_TIMING_COLUMNS)
        body_rows.append(f"<tr><td>{html.escape(label)}</td>{cells}</tr>")
    return (
        "<h2>Phase Timing</h2>"
        "<p>Pre-agent is the total host/container setup time before the measured agent process starts; "
        "the setup subcolumns show captured pieces of that total.</p>"
        f"<table><thead><tr><th>Run</th>{headers}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"
    )


def _dependency_prewarm_warnings_section(summary: dict[str, Any], *, include_heading: bool = True) -> str:
    def duration_text(value: float) -> str:
        return fmt(int(value)) if value.is_integer() else fmt(value)

    failure_rows = []
    successful_by_requirements: dict[str, list[tuple[str, float, float | None]]] = {}
    for run in summary.get("runs") or []:
        payload = run.get("dependency_prewarm") if isinstance(run, dict) else None
        if not isinstance(payload, dict):
            continue
        label = str(run.get("label") or run.get("mode") or "run")
        installs = payload.get("installs")
        for install in installs if isinstance(installs, list) else []:
            if not isinstance(install, dict):
                continue
            requirements = str(install.get("requirements") or "requirements file")
            duration = install.get("duration_seconds")
            if install.get("exit_code") == 0:
                if isinstance(duration, (int, float)) and not isinstance(duration, bool):
                    uv_phase = None
                    match = re.search(
                        r"\bInstalled\s+\d+\s+packages?\s+in\s+([0-9]+(?:\.[0-9]+)?)s\b",
                        str(install.get("stderr_tail") or ""),
                        flags=re.IGNORECASE,
                    )
                    if match:
                        uv_phase = float(match.group(1))
                    successful_by_requirements.setdefault(requirements, []).append((label, float(duration), uv_phase))
                continue
            stderr_lines = [line.strip() for line in str(install.get("stderr_tail") or "").splitlines() if line.strip()]
            decisive = next(
                (
                    line
                    for line in stderr_lines
                    if "Failed to build" in line or "ModuleNotFoundError" in line or "timed out" in line
                ),
                stderr_lines[-1] if stderr_lines else "install failed without captured stderr",
            )
            failure_rows.append(
                (
                    label,
                    requirements,
                    install.get("exit_code"),
                    duration,
                    decisive[:240],
                )
            )

    skew_rows = []
    for requirements, installs in successful_by_requirements.items():
        if len(installs) < 2:
            continue
        fastest = min(installs, key=lambda item: item[1])
        slowest = max(installs, key=lambda item: item[1])
        delta = slowest[1] - fastest[1]
        ratio = slowest[1] / fastest[1] if fastest[1] > 0 else float("inf")
        if slowest[1] < 300 or delta < 120 or ratio < 3:
            continue
        slow_detail = f"{duration_text(slowest[1])}s wall"
        if slowest[2] is not None:
            slow_detail += f" (uv install phase {slowest[2]:g}s)"
        skew_rows.append(
            (
                requirements,
                f"{fastest[0]}: {duration_text(fastest[1])}s",
                f"{slowest[0]}: {slow_detail}",
                f"+{duration_text(delta)}s ({ratio:.1f}x)",
            )
        )

    if not failure_rows and not skew_rows:
        return ""
    lines = []
    if include_heading:
        lines.extend(["## Harness Setup Warnings", ""])
    if failure_rows:
        lines.extend(
            [
                "These failures occurred during best-effort dependency prewarming before the measured agent process. "
                "They are harness setup warnings, not agent failures, and do not change either run's pass/fail status.",
                "",
                "| Run | Requirements | Exit | Setup seconds | Detail |",
                "|---|---|---:|---:|---|",
            ]
        )
        lines.extend(
            f"| {markdown_cell(label)} | `{markdown_cell(requirements)}` | {fmt(exit_code)} | {fmt(duration)} | "
            f"{markdown_cell(detail)} |"
            for label, requirements, exit_code, duration, detail in failure_rows
        )
    if skew_rows:
        if failure_rows:
            lines.append("")
        lines.extend(
            [
                "### Dependency Prewarm Timing Anomalies",
                "",
                "The same successful requirements install had a large mode-to-mode setup-time skew. Prewarm runs "
                "before the measured agent process, so this is harness/cache/container setup noise and must not be "
                "attributed to skills.",
                "",
                "| Requirements | Fastest setup | Slowest setup | Skew |",
                "|---|---:|---:|---:|",
            ]
        )
        lines.extend(
            f"| `{markdown_cell(requirements)}` | {markdown_cell(fastest)} | {markdown_cell(slowest)} | "
            f"{markdown_cell(skew)} |"
            for requirements, fastest, slowest, skew in skew_rows
        )
    return "\n".join(lines)


def _recovered_issue_note(run: RunEvidence, mode: str, ctx: ReportContext, ev: Any = None) -> str:
    job_exec = ctx.job_execution(mode)
    if job_exec.recovered_summary:
        return job_exec.recovered_summary
    if command_failure_diagnostics_table(run, recovered_only=True, ev=ev):
        return "recovered command failures were captured"
    return ""


def _display_status(run: RunEvidence, mode: str, ctx: ReportContext, ev: Any = None) -> str:
    status = human_readable_status(run, ev)
    if status == "passed" and _recovered_issue_note(run, mode, ctx, ev):
        return "passed with recovered issues"
    return status


def _display_analysis(run: RunEvidence, mode: str, ctx: ReportContext, ev: Any = None) -> str:
    status = human_readable_status(run, ev)
    if status == "passed":
        return _recovered_issue_note(run, mode, ctx, ev) or "NA"
    return run_analysis(run, ev)


def _display_status_summary(runs: dict[str, RunEvidence], modes: list[str], ctx: ReportContext) -> str:
    if not modes:
        return status_summary(runs, ctx=ctx)
    parts = []
    for mode in modes:
        run = runs[mode]
        parts.append(f"{run.label or mode}: {_display_status(run, mode, ctx, ctx.evidence.get(mode))}")
    return "; ".join(parts)


def _recovered_issues_section(
    summary: dict[str, Any],
    insight_runs: dict[str, RunEvidence],
    ctx: ReportContext,
    *,
    include_heading: bool = True,
) -> str:
    lines: list[str] = []
    for row in summary["runs"]:
        mode = row["mode"]
        run = insight_runs[mode]
        ev = ctx.evidence.get(mode)
        table = command_failure_diagnostics_table(run, recovered_only=True, ev=ev)
        note = _recovered_issue_note(run, mode, ctx, ev)
        if not table and not note:
            continue
        if not lines:
            if include_heading:
                lines.extend(["## Recovered Issues", ""])
            lines.append(
                "These did not fail the final result gate, but they show errors, retries, or generated-helper failures that should be reviewed."
            )
        lines.extend(["", f"### {row['label']}"])
        if note:
            lines.extend(["", f"- Summary: {note}"])
        if table:
            lines.extend(["", table])
    return "\n".join(lines)


def markdown_report(
    summary: dict[str, Any],
    insight_runs: dict[str, RunEvidence] | None = None,
    ctx: ReportContext | None = None,
) -> str:
    root = Path(summary["result_root"])
    insight_runs = runs_by_mode_for_insights(root, summary["runs"]) if insight_runs is None else insight_runs
    ctx = ctx if ctx is not None else _insights_context(root, insight_runs)
    modes = [spec.mode for spec in BENCHMARK_RUNS if spec.mode in insight_runs]
    lines = [
        f"# {summary['title']}",
        "",
        f"Result root: `{summary['result_root']}`",
        "",
    ]
    report_state_note = markdown_report_state_note(root)
    if report_state_note:
        lines.extend([report_state_note, ""])
    lines.extend(
        [
            f"Status: {_display_status_summary(insight_runs, modes, ctx)}",
            "",
            "## Runs",
            "",
            "| Run | Agent | Model | Host OS | Status | Skills available | Skills inspected | Skills applied/used | Shared refs read | Elapsed seconds | Tokens | Commands | Root cause |",
            "|---|---|---|---|---|---|---|---|---|---:|---:|---:|---|",
        ]
    )
    for row in summary["runs"]:
        run = insight_runs[row["mode"]]
        run_summary = row["summary"]
        activity = row["activity"]
        ev = ctx.evidence.get(row["mode"])
        status = _display_status(run, row["mode"], ctx, ev)
        root_cause = _display_analysis(run, row["mode"], ctx, ev)
        lines.append(
            f"| {markdown_cell(row['label'])} | {markdown_cell(run.agent)} | "
            f"{markdown_cell(run.agent_model)} | {markdown_cell(run_host_os_display(run))} | "
            f"{markdown_cell(status)} | "
            f"{markdown_cell(_run_skill_available_display(run))} | "
            f"{markdown_cell(_run_skill_inspection_display(run))} | "
            f"{markdown_cell(_run_skill_display(run))} | {markdown_cell(_run_shared_skill_display(run))} | "
            f"{fmt(run_summary.get('elapsed_seconds'))} | "
            f"{fmt(run_summary.get('token_count'))} | {fmt(activity.get('command_count'))} | "
            f"{markdown_cell(root_cause)} |"
        )
    phase_timing = _phase_timing_section(summary)
    if phase_timing:
        lines.extend(["", phase_timing])
    setup_warnings = _dependency_prewarm_warnings_section(summary)
    if setup_warnings:
        lines.extend(["", setup_warnings])
    recovered_issues = _recovered_issues_section(summary, insight_runs, ctx)
    if recovered_issues:
        lines.extend(["", recovered_issues])
    lines.extend(
        [
            "",
            "## Metrics",
            "",
            embedded_bar_chart(insight_runs, ctx),
            "",
            outcome_metrics_table(insight_runs, modes, ctx),
        ]
    )
    lines.extend(["", "## Activity Insights", "", activity_insights_table(insight_runs, modes, ctx)])
    lines.extend(["", interpretation_section(insight_runs, modes, ctx)])
    comparison = summary.get("comparison") or {}
    if comparison:
        lines.extend(["", "## Comparison", "", "| Metric | Delta |", "|---|---:|"])
        for key, value in sorted(comparison.items()):
            lines.append(f"| {markdown_cell(comparison_label(str(key)))} | {fmt(value)} |")
    why = why_section(insight_runs, modes, ctx)
    if why:
        lines.extend(["", why])
    return "\n".join(lines) + "\n"


_HTML_CSS = """
/* Same palette, type and hero as the sweep summary (skill_uplift/summary_html.py). */
:root { --bg:#f3f1ec; --card:#fffdf9; --fg:#1b1d22; --muted:#5f6470; --faint:#9096a0; --line:#e3ded4;
  --head:#efebe3; --zebra:#faf8f3; --chip:#ece7dd; --base:#c46a12; --skill:#1f6feb; --accent:#1f6feb; --purple:#7a5bd1; --ph-setup:#00917f; --ph-post:#c2477f;
  --good:#127a46; --good-bg:#dff2e6; --bad:#b4321f; --bad-bg:#fae3de; --warn:#a15c00; --warn-bg:#fdf1dc; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg:#0e1013; --card:#161920; --fg:#e8e6e1; --muted:#9ea3ad; --faint:#6c717b; --line:#262a33;
  --head:#1b1f27; --zebra:#181c23; --chip:#20242c; --base:#c97a22; --skill:#5b9bff; --accent:#5b9bff; --purple:#9a7fe8; --ph-setup:#2aa596; --ph-post:#d8689a;
  --good:#5fd08f; --good-bg:#132a1d; --bad:#ff8f7c; --bad-bg:#351a16; --warn:#f2b45a; --warn-bg:#2f2410; color-scheme:dark } }
:root[data-theme="dark"] {
  --bg:#0e1013; --card:#161920; --fg:#e8e6e1; --muted:#9ea3ad; --faint:#6c717b; --line:#262a33;
  --head:#1b1f27; --zebra:#181c23; --chip:#20242c; --base:#c97a22; --skill:#5b9bff; --accent:#5b9bff; --purple:#9a7fe8; --ph-setup:#2aa596; --ph-post:#d8689a;
  --good:#5fd08f; --good-bg:#132a1d; --bad:#ff8f7c; --bad-bg:#351a16; --warn:#f2b45a; --warn-bg:#2f2410; color-scheme:dark }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--fg);
  font:14px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif; }
code, .mono { font-family:ui-monospace, "SF Mono", Menlo, Consolas, monospace; }
.hero { color:#eef3fb; position:relative; overflow:hidden;
  background:
    radial-gradient(900px 340px at 88% -30%, rgba(88,150,255,.38), transparent 70%),
    radial-gradient(700px 320px at -5% 130%, rgba(64,200,140,.20), transparent 70%),
    linear-gradient(rgba(255,255,255,.035) 1px, transparent 1px) 0 0 / 100% 28px,
    linear-gradient(90deg, rgba(255,255,255,.035) 1px, transparent 1px) 0 0 / 28px 100%,
    linear-gradient(160deg, #0b1626 0%, #10223d 55%, #0c1a2e 100%); }
.hero::after { content:""; position:absolute; left:0; right:0; bottom:0; height:3px;
  background:linear-gradient(90deg, #3f86ff, #35c48a 60%, #f2c14e); }
.wrap { max-width:1240px; margin:0 auto;
  padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); }
.hero .wrap { padding-block:28px 30px; display:grid; gap:12px; position:relative; }
.kicker { font-size:11px; letter-spacing:.2em; text-transform:uppercase; color:#9fb6d8; font-weight:700;
  display:flex; align-items:center; gap:8px; }
.kicker::before { content:""; width:8px; height:8px; border-radius:50%; background:#35c48a;
  box-shadow:0 0 0 4px rgba(53,196,138,.18); }
.hero h1 { margin:0; font:680 clamp(22px, 3vw, 32px)/1.18 -apple-system, "Segoe UI", sans-serif;
  letter-spacing:-.015em; color:#f4f7fc; text-wrap:balance; }
.hero code { font-size:12px; color:#93a3bb; overflow-wrap:anywhere; }
.pills { display:flex; flex-wrap:wrap; gap:8px; }
.pill { display:inline-block; border-radius:999px; padding:2px 10px; font-size:11px; font-weight:700;
  letter-spacing:.04em; }
.hero .pill { border-radius:8px; padding:5px 11px; font-size:12px; font-weight:600; letter-spacing:0;
  background:rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.10); color:#eef3fb; }
.hero .pill.s-pass { border-color:rgba(53,196,138,.45); color:#7ef0b2; }
.hero .pill.s-warn { border-color:rgba(242,193,78,.45); color:#f7d58a; }
.hero .pill.s-fail { border-color:rgba(255,120,100,.45); color:#ffb1a3; }
.s-pass { background:var(--good-bg); color:var(--good); } .s-warn { background:var(--warn-bg); color:var(--warn); }
.s-fail { background:var(--bad-bg); color:var(--bad); }
.state { margin:0 0 8px; padding:10px 14px; border-radius:10px; background:var(--warn-bg); color:var(--warn); font-weight:600; }
main.wrap { padding-block:12px 56px; counter-reset:sec; }
h2 { font:650 17px/1.3 -apple-system, "Segoe UI", sans-serif; margin:34px 0 6px; letter-spacing:-.005em;
  display:flex; align-items:baseline; gap:12px; }
h2::before { counter-increment:sec; content:counter(sec, decimal-leading-zero);
  font:600 11px ui-monospace, Menlo, monospace; color:var(--skill); }
.note { color:var(--muted); font-size:12.5px; margin:2px 0 12px; max-width:84ch; }
.cards { display:grid; grid-template-columns:repeat(auto-fit, minmax(min(380px, 100%), 1fr)); gap:14px; margin-top:12px; }
.card, .panel { background:var(--card); border:1px solid var(--line); border-radius:10px; min-width:0; }
.card { padding:16px 18px; }
.card h3 { margin:0; font-size:15px; display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; }
.facts { display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:1px; margin:14px 0;
  background:var(--line); border:1px solid var(--line); border-radius:8px; overflow:hidden; }
.facts div { min-width:0; background:var(--card); padding:8px 10px; }
.facts dt { color:var(--muted); font-size:10.5px; font-weight:700; text-transform:uppercase; letter-spacing:.1em; }
.facts dd { margin:2px 0 0; font:600 15px/1.3 ui-monospace, "SF Mono", Menlo, monospace; font-variant-numeric:tabular-nums;
  overflow-wrap:anywhere; }
.row { display:grid; grid-template-columns:130px 1fr; gap:4px 12px; padding:6px 0; border-top:1px solid var(--line); font-size:13px; }
.row > span:first-child { color:var(--muted); }
.chips { display:flex; flex-wrap:wrap; gap:4px; }
.chip { background:var(--chip); border-radius:6px; padding:1px 7px; font-size:12px; }
details summary { cursor:pointer; color:var(--accent); font-size:12px; }
.cause { margin-top:10px; padding:10px 12px; border-radius:8px; background:var(--zebra); border:1px solid var(--line);
  border-left:3px solid var(--warn); font-size:13px; overflow-wrap:anywhere; }
.cause b { display:block; font-size:10.5px; color:var(--muted); text-transform:uppercase; letter-spacing:.1em; margin-bottom:2px; }
.panel { padding:14px 18px; overflow-x:auto; }
.panel h3 { font-size:12px; text-transform:uppercase; letter-spacing:.08em; color:var(--muted); margin:14px 0 6px; }
.panel h3:first-child { margin-top:0; }
table { border-collapse:collapse; width:100%; font-size:13px; }
th, td { padding:7px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }
th { background:var(--head); color:var(--muted); font-size:10.5px; font-weight:700; text-transform:uppercase;
  letter-spacing:.08em; white-space:nowrap; }
td.n, th.n { text-align:right; font-family:ui-monospace, "SF Mono", Menlo, monospace; font-variant-numeric:tabular-nums;
  white-space:nowrap; }
tbody tr:nth-child(even) td { background:var(--zebra); }
td code, li code, p code { background:var(--chip); border-radius:4px; padding:0 4px; font-size:12px; overflow-wrap:anywhere; }
td:first-child code { white-space:nowrap; overflow-wrap:normal; }
.timing { display:grid; grid-template-columns:150px 1fr 60px; gap:6px 12px; align-items:center; font-size:13px; }
.timing > :nth-child(3n) { font-family:ui-monospace, Menlo, monospace; text-align:right; }
.stack { display:flex; gap:2px; height:12px; border-radius:6px; overflow:hidden; background:var(--head); }
.stack span { height:100%; }
.tlegend { display:flex; flex-wrap:wrap; gap:12px; font-size:12px; color:var(--muted); margin-top:10px; }
.tlegend i { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:5px; vertical-align:-1px; }
.chart-wrap { margin-top:34px; }
/* The engine's comparison chart: recolor its fixed fills to the page tokens. */
.chart-wrap svg { max-width:100%; height:auto; }
.chart-wrap svg rect[fill="#ffffff"] { fill:var(--card); }
.chart-wrap svg [fill="#16a34a"] { fill:var(--base); }
.chart-wrap svg [fill="#2563eb"] { fill:var(--skill); }
.chart-wrap svg [fill="#e5e7eb"] { fill:var(--head); }
.chart-wrap svg text { fill:var(--fg); font-family:-apple-system, "Segoe UI", sans-serif; }
.chart-wrap svg text[fill="#4b5563"], .chart-wrap svg text[fill="#374151"] { fill:var(--muted); }
.chart-wrap svg text[fill="#b45309"] { fill:var(--warn); }
.chart-wrap svg line, .chart-wrap svg path { stroke:var(--line); }
tr.why td { background:var(--card) !important; border-top:none; padding-top:0; color:var(--muted); font-size:12px; }
tr.why ul { margin:0; padding-left:18px; }
table.trials tbody tr:nth-child(even) td { background:transparent; }
/* Narrow screens: wide tables and code scroll inside their panel, never the page. */
main.wrap > * { min-width:0; max-width:100%; }
.panel table { min-width:720px; }
table.trials td:nth-child(2) code { white-space:nowrap; overflow-wrap:normal; }
.panel pre { overflow-x:auto; max-width:100%; }
@media (max-width:600px) { .facts { grid-template-columns:repeat(2, minmax(0, 1fr)); }
  .row { grid-template-columns:1fr; } .timing { grid-template-columns:1fr 48px; }
  .timing > :nth-child(3n+1) { grid-column:1 / -1; } }
"""

_PHASE_COLORS = {
    "setup_elapsed_seconds": "var(--ph-setup)",
    "agent_elapsed_seconds": "var(--skill)",
    "post_process_elapsed_seconds": "var(--ph-post)",
    "report_elapsed_seconds": "var(--purple)",
}


def _human_count(value: Any) -> str:
    """2322312.0 -> 2.32M; small numbers as integers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return fmt(value)
    for size, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= size:
            return f"{value / size:.3g}{suffix}"
    return f"{value:.0f}" if float(value).is_integer() else f"{value:.2f}"


def _status_class(status: str) -> str:
    text = status.lower()
    if text.startswith("passed") and "recovered" not in text:
        return "s-pass"
    if text.startswith("passed") or "review" in text:
        return "s-warn"
    return "s-fail"


def _inline_md(text: str) -> str:
    """Escape, then render `code` spans and keep <br> breaks."""
    out = html.escape(text).replace("&lt;br&gt;", "<br>")
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", out)


def _md_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split(" | ")]


def _markdown_html(text: str) -> str:
    """The small markdown subset these report sections use: ### headings,
    bullets, pipe tables and paragraphs."""
    out, table, bullets = [], [], []

    def flush():
        if bullets:
            out.append("<ul>" + "".join(f"<li>{_inline_md(b)}</li>" for b in bullets) + "</ul>")
            bullets.clear()
        if table:
            head, *body = [_md_cells(r) for r in table if not re.fullmatch(r"\|?[\s:|-]+\|?", r.strip())]
            numeric = [all(re.fullmatch(r"-?[\d.,]+", c or "x") for c in col) for col in zip(*body)] if body else []
            def cls(i):
                return ' class="n"' if i < len(numeric) and numeric[i] else ""
            rows = "".join("<tr>" + "".join(f"<td{cls(i)}>{_inline_md(c)}</td>" for i, c in enumerate(r)) + "</tr>" for r in body)
            out.append("<table><thead><tr>" + "".join(f"<th{cls(i)}>{_inline_md(c)}</th>" for i, c in enumerate(head))
                       + f"</tr></thead><tbody>{rows}</tbody></table>")
            table.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("|"):
            if bullets:
                flush()
            table.append(stripped)
            continue
        if table:
            flush()
        if stripped.startswith("- "):
            bullets.append(stripped[2:])
        elif stripped.startswith("#"):
            flush()
            out.append(f"<h3>{_inline_md(stripped.lstrip('#').strip())}</h3>")
        elif stripped:
            flush()
            out.append(f"<p>{_inline_md(stripped)}</p>")
    flush()
    return "".join(out)


def _chips(text: str, fold_after: int = 4) -> str:
    items = [part.strip() for part in re.split(r";\s*", text or "") if part.strip()]
    if not items or items in (["none"], ["NA"], ["not enabled"]):
        return f'<span class="note" style="margin:0">{html.escape(text or "none")}</span>'
    chips = [f'<span class="chip">{html.escape(i)}</span>' for i in items]
    if len(chips) <= fold_after:
        return '<div class="chips">' + "".join(chips) + "</div>"
    return (
        '<div class="chips">' + "".join(chips[:fold_after]) + "</div>"
        f'<details><summary>{len(chips) - fold_after} more</summary><div class="chips">'
        + "".join(chips[fold_after:]) + "</div></details>"
    )


def _cause_html(text: str) -> str:
    """The root cause, full width; a long one shows its first clause and folds the rest."""
    if not text or text == "NA":
        return ""
    head, sep, rest = text.partition("; ")
    if len(text) <= 220 or not sep:
        return f'<div class="cause"><b>Root cause</b>{_inline_md(text)}</div>'
    return (
        f'<div class="cause"><b>Root cause</b>{_inline_md(head)}'
        f"<details><summary>Full analysis</summary>{_inline_md(rest)}</details></div>"
    )


def _run_card(row: dict[str, Any], run: RunEvidence, status: str, cause: str) -> str:
    run_summary = row["summary"]
    activity = row.get("activity") or {}
    facts = (
        ("Agent", fmt(run.agent)),
        ("Model", fmt(run.agent_model)),
        ("Host", run_host_os_display(run)),
        ("Elapsed", f"{_human_count(run_summary.get('elapsed_seconds'))}s"),
        ("Tokens", _human_count(run_summary.get("token_count"))),
        ("Commands", _human_count(activity.get("command_count"))),
    )
    fact_html = "".join(f"<div><dt>{k}</dt><dd>{html.escape(v)}</dd></div>" for k, v in facts)
    skills = (
        ("Skills available", _run_skill_available_display(run)),
        ("Skills inspected", _run_skill_inspection_display(run)),
        ("Skills used", _run_skill_display(run)),
        ("Shared refs read", _run_shared_skill_display(run)),
    )
    skill_html = "".join(f'<div class="row"><span>{k}</span>{_chips(v)}</div>' for k, v in skills)
    return (
        f'<section class="card"><h3>{html.escape(row["label"])}'
        f'<span class="pill {_status_class(status)}">{html.escape(status)}</span></h3>'
        f'<dl class="facts">{fact_html}</dl>{skill_html}{_cause_html(cause)}</section>'
    )


def _phase_timing_bars(summary: dict[str, Any]) -> str:
    rows = _phase_timing_rows(summary)
    if not rows:
        return ""
    top = max((p.get("container_elapsed_seconds") or 0) for _, p in rows) or 1
    body = []
    for label, phases in rows:
        segments = "".join(
            f'<span style="width:{(phases.get(key) or 0) / top * 100:.1f}%;background:{color}" '
            f'title="{html.escape(dict(PHASE_TIMING_COLUMNS)[key])} {fmt(phases.get(key))}s"></span>'
            for key, color in _PHASE_COLORS.items()
        )
        body.append(
            f"<span>{html.escape(label)}</span><div class=\"stack\">{segments}</div>"
            f'<span class="n">{html.escape(fmt(phases.get("container_elapsed_seconds")))}s</span>'
        )
    legend = "".join(
        f'<span><i style="background:{color}"></i>{html.escape(dict(PHASE_TIMING_COLUMNS)[key])}</span>'
        for key, color in _PHASE_COLORS.items()
    )
    headers = "".join(f'<th class="n">{html.escape(label)}</th>' for _key, label in PHASE_TIMING_COLUMNS)
    table_rows = "".join(
        f"<tr><td>{html.escape(label)}</td>"
        + "".join(f'<td class="n">{html.escape(fmt(p.get(key)))}</td>' for key, _ in PHASE_TIMING_COLUMNS)
        + "</tr>"
        for label, p in rows
    )
    return (
        "<h2>Phase Timing</h2>"
        '<p class="note">Pre-agent is the total host/container setup time before the measured agent process starts; '
        "the setup subcolumns show captured pieces of that total. Seconds.</p>"
        f'<div class="panel"><div class="timing">{"".join(body)}</div><div class="tlegend">{legend}</div>'
        f"<details><summary>All phases</summary><table><thead><tr><th>Run</th>{headers}</tr></thead>"
        f"<tbody>{table_rows}</tbody></table></details></div>"
    )


def html_report(
    summary: dict[str, Any],
    insight_runs: dict[str, RunEvidence] | None = None,
    ctx: ReportContext | None = None,
    extra_html: str = "",
) -> str:
    root = Path(summary["result_root"])
    insight_runs = runs_by_mode_for_insights(root, summary["runs"]) if insight_runs is None else insight_runs
    ctx = ctx if ctx is not None else _insights_context(root, insight_runs)
    cards, pills = [], []
    for row in summary["runs"]:
        run = insight_runs[row["mode"]]
        ev = ctx.evidence.get(row["mode"])
        status = _display_status(run, row["mode"], ctx, ev)
        pills.append(
            f'<span class="pill {_status_class(status)}">{html.escape(row["label"])}: {html.escape(status)}</span>'
        )
        cards.append(_run_card(row, run, status, _display_analysis(run, row["mode"], ctx, ev)))
    chart = embedded_bar_chart(insight_runs, ctx)
    recovered_issues = _recovered_issues_section(summary, insight_runs, ctx, include_heading=False)
    recovered_html = (
        f'<h2>Recovered Issues</h2><div class="panel">{_markdown_html(recovered_issues)}</div>' if recovered_issues else ""
    )
    setup_warnings = _dependency_prewarm_warnings_section(summary, include_heading=False)
    setup_warnings_html = (
        f'<h2>Harness Setup Warnings</h2><div class="panel">{_markdown_html(setup_warnings)}</div>'
        if setup_warnings
        else ""
    )
    report_state = diagnostics_report_state(root)
    report_state_html = ""
    if report_state:
        report_state_label = {
            "preliminary": (
                "PRELIMINARY — automatic diagnostics are still running; "
                "wait for diagnostics_status.json to report done."
            ),
            "final": "FINAL — automatic diagnostics have been applied.",
            "diagnostics_failed": "DIAGNOSTICS FAILED — inspect diagnostics_status.json.",
        }[report_state]
        report_state_html = f'<p class="state">Report state: {html.escape(report_state_label)}</p>'
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(summary['title'])}</title>
  <style>{_HTML_CSS}</style>
</head>
<body>
  <header class="hero"><div class="wrap">
    <div class="kicker">Skill uplift · run report</div>
    <h1>{html.escape(summary['title'])}</h1>
    <code>{html.escape(summary['result_root'])}</code>
    <div class="pills">{''.join(pills)}</div>
  </div></header>
  <main class="wrap">
  {report_state_html}
  {extra_html}
  <h2>Paired analysis (one trial per arm)</h2>
  <div class="cards">{''.join(cards)}</div>
  {_phase_timing_bars(summary)}
  {setup_warnings_html}
  {recovered_html}
  <div class="panel chart-wrap" style="margin-top:32px">{chart}</div>
  <p style="height:32px"></p>
  </main>
</body>
</html>
"""


def _all_trials(root: Path) -> dict | None:
    """skill-uplift: every trial of the run that owns this report (RUN/bench), or
    None outside a skill-uplift run or if it cannot be read."""
    run_dir = root.parent
    if not (run_dir / "sdk.lock.json").is_file():
        return None
    try:
        from skill_uplift.trial_report import collect

        return collect(run_dir)
    except Exception:  # noqa: BLE001 - the engine report must not depend on it
        return None


def write_reports(root: Path, title: str) -> dict[str, Any]:
    from skill_uplift.runlock import assert_may_write

    assert_may_write(root)  # skill-uplift: under the run lock
    rows = collect_runs(root)
    insight_runs = runs_by_mode_for_insights(root, rows)
    # Resolve the plugin + context once and thread it through every renderer
    # (Inversion 3): all three outputs share one captured-identity plugin.
    ctx = _insights_context(root, insight_runs)
    summary = report_summary(root, title, rows, insight_runs, ctx)
    write_json(root / "metrics_report.json", summary)
    from skill_uplift.runlock import write_report_file  # skill-uplift: regular files, lock-checked

    trials = _all_trials(root)
    markdown = markdown_report(summary, insight_runs, ctx)
    if trials:
        from skill_uplift.trial_report import markdown as trials_markdown

        markdown = markdown.replace("\n## Runs\n", "\n" + trials_markdown(trials) + "\n\n## Runs\n", 1)
    write_report_file(root / "metrics_report.md", markdown)
    extra = ""
    if trials:
        from skill_uplift.trial_report import html_section

        extra = html_section(trials)
    write_report_file(root / "metrics_report.html", html_report(summary, insight_runs, ctx, extra))
    return summary
