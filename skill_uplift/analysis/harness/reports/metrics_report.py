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

import argparse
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
from skill_uplift.runlock import report_lock as _report_lock  # noqa: E402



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


def html_report(
    summary: dict[str, Any],
    insight_runs: dict[str, RunEvidence] | None = None,
    ctx: ReportContext | None = None,
) -> str:
    root = Path(summary["result_root"])
    insight_runs = runs_by_mode_for_insights(root, summary["runs"]) if insight_runs is None else insight_runs
    ctx = ctx if ctx is not None else _insights_context(root, insight_runs)
    modes = [spec.mode for spec in BENCHMARK_RUNS if spec.mode in insight_runs]
    rows = []
    for row in summary["runs"]:
        run = insight_runs[row["mode"]]
        run_summary = row["summary"]
        ev = ctx.evidence.get(row["mode"])
        rows.append(
            "<tr>"
            f"<td>{html.escape(row['label'])}</td>"
            f"<td>{html.escape(fmt(run.agent))}</td>"
            f"<td>{html.escape(fmt(run.agent_model))}</td>"
            f"<td>{html.escape(run_host_os_display(run))}</td>"
            f"<td>{html.escape(_display_status(run, row['mode'], ctx, ev))}</td>"
            f"<td>{html.escape(_run_skill_available_display(run))}</td>"
            f"<td>{html.escape(_run_skill_inspection_display(run))}</td>"
            f"<td>{html.escape(_run_skill_display(run))}</td>"
            f"<td>{html.escape(_run_shared_skill_display(run))}</td>"
            f"<td>{html.escape(fmt(run_summary.get('elapsed_seconds')))}</td>"
            f"<td>{html.escape(fmt(run_summary.get('token_count')))}</td>"
            f"<td>{html.escape(_display_analysis(run, row['mode'], ctx, ev))}</td>"
            "</tr>"
        )
    chart = embedded_bar_chart(insight_runs, ctx)
    phase_timing_html = _phase_timing_html(summary)
    recovered_issues = _recovered_issues_section(summary, insight_runs, ctx, include_heading=False)
    recovered_html = f"<h2>Recovered Issues</h2><pre>{html.escape(recovered_issues)}</pre>" if recovered_issues else ""
    setup_warnings = _dependency_prewarm_warnings_section(summary, include_heading=False)
    setup_warnings_html = (
        f"<h2>Harness Setup Warnings</h2><pre>{html.escape(setup_warnings)}</pre>" if setup_warnings else ""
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
        report_state_html = f"<p><strong>Report state: {html.escape(report_state_label)}</strong></p>"
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>{html.escape(summary['title'])}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 32px; color: #1f2933; }}
    table {{ border-collapse: collapse; width: 100%; margin: 16px 0; table-layout: fixed; }}
    th, td {{ border: 1px solid #d9e2ec; padding: 8px; text-align: left; overflow-wrap: anywhere; vertical-align: top; }}
    th {{ background: #f5f7fa; }}
    .bar-row {{ display: grid; grid-template-columns: 180px 1fr 80px; gap: 12px; align-items: center; margin: 8px 0; }}
    .bar-track {{ background: #e4e7eb; height: 14px; position: relative; }}
    .bar-fill {{ display: block; background: #2f80ed; height: 14px; }}
  </style>
</head>
<body>
  <h1>{html.escape(summary['title'])}</h1>
  <p>Result root: <code>{html.escape(summary['result_root'])}</code></p>
  {report_state_html}
  <p>Status: {html.escape(_display_status_summary(insight_runs, modes, ctx))}</p>
  <table>
    <thead><tr><th>Run</th><th>Agent</th><th>Model</th><th>Host OS</th><th>Status</th><th>Skills available</th><th>Skills inspected</th><th>Skills applied/used</th><th>Shared refs read</th><th>Elapsed seconds</th><th>Tokens</th><th>Root cause</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table>
  {phase_timing_html}
  {setup_warnings_html}
  {recovered_html}
  {chart}
</body>
</html>
"""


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

    write_report_file(root / "metrics_report.md", markdown_report(summary, insight_runs, ctx))
    write_report_file(root / "metrics_report.html", html_report(summary, insight_runs, ctx))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--title", default="Agent Skills Benchmark Metrics")
    parser.add_argument(
        "--plots", action="store_true", help="accepted for compatibility; HTML report is always written"
    )
    args = parser.parse_args()
    with _report_lock(args.root, "writing the metrics report"):
        write_reports(args.root, args.title)
        print(args.root / "metrics_report.html")


if __name__ == "__main__":
    main()
