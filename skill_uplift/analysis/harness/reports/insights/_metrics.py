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

"""E2 split module (mechanical, behavior-preserving)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping

from ...metric_artifacts import (
    metric_is_runtime_result_artifact,
    observed_metric_payloads_from_workspace_delta_manifest,
)
from ...modes import BENCHMARK_RUNS, mode_names
from ...quality_signals import (
    canonical_metric_name,
    is_numeric_metric_value,
    is_plausible_metric_value,
    metric_names_match,
    metric_value_entries,
)
from ...quality_signals import metric_value_label as payload_metric_value_label
from ...quality_signals import refresh_metric_signal_from_final_message, reported_metric_payload
from .._context import AlgorithmSignal, JobExecutionSignal, ReportContext
from .._events import exit_code
from .._loader import (
    CAPTURE_STATE_COMPLETE,
    CAPTURE_STATE_INCOMPLETE,
    expected_validation_metric_name,
    sanitized_validation_metric,
)
from .._runs import combined_text, run_workspace_delta
from .._text import fmt_number
from ..evidence import RunEvidence
from ._diagnostics import failure_root_cause, successful_job_evidence
from ._plugin_view import (
    MODE_LABELS,
    OBSERVED_METRIC_NAMES,
    _as_run_evidence,
    _evidence_or_legacy,
    _execution_atom,
    _execution_run_noun,
    _participant_term,
    _report_context,
    _scalar_term,
    count_map,
    metric_log_lines,
    run_source_input_delta,
    workspace_delta_has_artifact_evidence,
)

__all__ = [
    "metric_reporting_gap_evidence",
    "referenced_requirements_files",
    "path_list_contains_filename",
    "dependency_file_origin",
    "dependency_reference_notes",
    "metric_mismatch_with_reported_scalar",
    "metric_mismatch_issue",
    "result_metric_scalar_available",
    "final_response_metric_reporting_gap",
    "run_quality_issues",
    "run_status_kind",
    "human_readable_status",
    "run_analysis",
    "status_summary",
    "metric_name_for_runs",
    "metric_names_for_runs",
    "metric_comparison_note",
    "comparable_metric_name",
    "metric_value",
    "_metric_value_label",
    "metric_display",
    "metric_reported_value_count",
    "additional_metric_values_display",
    "metric_payload_display",
    "observed_metric_payloads",
    "observed_metric_evidence_display",
    "additional_or_observed_metric_values_display",
    "run_result_metric_status",
    "benchmark_outcome",
    "quality_signal",
]


def metric_reporting_gap_evidence(run: RunEvidence, ev: Any = None, ctx: Any = None) -> str:
    issues = run_quality_issues(run, ev)
    if not issues:
        return ""
    record = run.record if isinstance(run.record, dict) else {}
    expected = quality_signal(record, run.agent_last_message).get("expected_primary_metric") or "target metric"
    success = successful_job_evidence(run, ev, ctx)
    if success and metric_value(run, canonical_metric_name(expected), ev) is None:
        return (
            f"Metric reporting gap: {success}, but the final response/benchmark record did not include one "
            f"aggregate `{expected}` scalar for comparison."
        )
    return ""


def referenced_requirements_files(text: str) -> list[str]:
    names = []
    for match in re.finditer(r"\bpip\s+install\s+-r\s+([A-Za-z0-9_./-]*requirements[A-Za-z0-9_.-]*\.txt)\b", text):
        name = Path(match.group(1)).name
        if name not in names:
            names.append(name)
    return names


def path_list_contains_filename(items: Any, filename: str) -> bool:
    if not isinstance(items, list):
        return False
    for item in items:
        if isinstance(item, dict) and Path(str(item.get("path") or "")).name == filename:
            return True
    return False


def dependency_file_origin(run: RunEvidence, filename: str) -> str:
    source_delta = run_source_input_delta(run)
    workspace_delta = run_workspace_delta(run.raw)
    if path_list_contains_filename(source_delta.get("final_files"), filename):
        return "original input file"
    for key, label in (
        ("workspace_added_files", "agent-generated file"),
        ("changed_files", "agent-created or modified file"),
        ("workspace_modified_files", "agent-modified original file"),
    ):
        if path_list_contains_filename(workspace_delta.get(key), filename):
            return label
    if path_list_contains_filename(workspace_delta.get("final_files"), filename):
        return "present in final agent workspace"
    return "not found in captured input or workspace manifests"


def dependency_reference_notes(run: RunEvidence) -> list[str]:
    notes = []
    for filename in referenced_requirements_files(combined_text(run.raw)):
        notes.append(f"`{filename}` provenance: {dependency_file_origin(run, filename)}.")
    return notes


def metric_mismatch_with_reported_scalar(run: RunEvidence, ev: Any = None) -> bool:
    record = run.record if isinstance(run.record, dict) else {}
    signal = quality_signal(record, run.agent_last_message)
    if not signal.get("mismatch"):
        return False
    metric = run.validation_metric if isinstance(run.validation_metric, dict) else {}
    actual_name = canonical_metric_name(metric.get("name"))
    return bool(actual_name) and metric_value(run, actual_name, ev) is not None


def metric_mismatch_issue(run: RunEvidence, ev: Any = None) -> str:
    record = run.record if isinstance(run.record, dict) else {}
    signal = quality_signal(record, run.agent_last_message)
    expected = signal.get("expected_primary_metric") or "target metric"
    metric = run.validation_metric if isinstance(run.validation_metric, dict) else {}
    actual_name = canonical_metric_name(metric.get("name"))
    actual = metric_display(run, actual_name or None, ev)
    return f"Metric mismatch `primary_metric_reporting`: expected `{expected}`, reported {actual}."


def result_metric_scalar_available(run: RunEvidence, metric_name: str | None = None, ev: Any = None) -> bool:
    return metric_value(run, canonical_metric_name(metric_name) if metric_name else None, ev) is not None


def _scalar_metric_required(ev: Any = None) -> bool:
    assessment = getattr(ev, "metric", None) if ev is not None else None
    if assessment is None:
        return True
    return bool(getattr(assessment, "scalar_required", True))


def _result_artifact_path(ev: Any = None) -> str:
    assessment = getattr(ev, "metric", None) if ev is not None else None
    return str(getattr(assessment, "result_artifact", "") or "")


def _quality_check_sources(run: RunEvidence) -> list[Mapping[str, Any]]:
    sources: list[Mapping[str, Any]] = []
    for source in (run.record, run.summary):
        if isinstance(source, Mapping):
            sources.append(source)
    raw = run.raw if isinstance(run.raw, Mapping) else {}
    for key in ("record", "run", "acceptance_checks"):
        source = raw.get(key)
        if isinstance(source, Mapping):
            sources.append(source)
    return sources


def _failed_critical_quality_check(check: Any) -> bool:
    if not isinstance(check, Mapping):
        return False
    severity = str(check.get("severity") or "").lower()
    status = str(check.get("status") or "").lower()
    return severity == "critical" and (check.get("passed") is False or status in {"fail", "failed", "error"})


def verifier_result_status(run: RunEvidence) -> str | None:
    """Read the verifier verdict independently of whether an artifact was captured."""
    payload = run.raw.get("acceptance_checks")
    checks = payload.get("checks") if isinstance(payload, Mapping) else None
    if not isinstance(checks, list):
        return None
    verifier_checks = [
        check
        for check in checks
        if isinstance(check, Mapping)
        and str(check.get("id", "")).startswith("skill_uplift.")
        and check.get("id") != "skill_uplift.trial_completed"
        and check.get("severity") == "critical"
    ]
    if not verifier_checks:
        return None
    failures = {check["id"] for check in verifier_checks if _failed_critical_quality_check(check)}
    if failures & {"skill_uplift.reward_valid", "skill_uplift.verifier_ran"}:
        return "verifier verdict unavailable"
    return "verifier failed" if failures else "verifier passed"


def _quality_check_detail(value: Any, *, max_chars: int = 600) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _failed_critical_quality_check_issues(run: RunEvidence) -> list[str]:
    issues: list[str] = []
    seen: set[str] = set()
    saw_failed_flag = False
    for source in _quality_check_sources(run):
        saw_failed_flag = saw_failed_flag or source.get("critical_quality_checks_failed") is True
        for key in ("quality_checks", "checks"):
            checks = source.get(key)
            if not isinstance(checks, list):
                continue
            for check in checks:
                if not _failed_critical_quality_check(check):
                    continue
                check_id = _quality_check_detail(check.get("id") or "critical_quality_check", max_chars=80)
                evidence = _quality_check_detail(check.get("evidence"))
                status = _quality_check_detail(check.get("status"), max_chars=80)
                detail = evidence or (f"status={status}" if status else "critical quality check failed")
                issue = f"Failed check `{check_id}`: {detail}"
                if issue not in seen:
                    issues.append(issue)
                    seen.add(issue)
    if not issues and saw_failed_flag:
        issues.append("Failed check `critical_quality_checks`: one or more critical quality checks failed.")
    return issues


def _plugin_metric_quality_issue(run: RunEvidence, ev: Any = None) -> str:
    assessment = getattr(ev, "metric", None) if ev is not None else None
    if assessment is None or not getattr(assessment, "gate_phrase", None):
        return ""
    if not getattr(assessment, "scalar_required", True):
        return ""
    if not (
        getattr(assessment, "reported", False)
        or getattr(assessment, "name", None)
        or getattr(assessment, "scalar_term", None)
    ):
        return ""
    metric = run.validation_metric if isinstance(run.validation_metric, dict) else {}
    metric_name = canonical_metric_name(getattr(assessment, "name", None) or metric.get("name"))
    if result_metric_scalar_available(run, metric_name or None, ev):
        return ""
    scalar_term = getattr(assessment, "scalar_term", None) or "single result scalar"
    if getattr(assessment, "reported", False):
        reported = metric_name or "result metric"
        return f"Failed check `result_metric_scalar`: {reported} was reported, but no {scalar_term} value was found."
    return (
        "Failed check `result_metric_available`: "
        f"{getattr(assessment, 'gate_phrase', None)} was not satisfied; no {scalar_term} value was found."
    )


def final_response_metric_reporting_gap(run: RunEvidence, ev: Any = None) -> str:
    record = run.record if isinstance(run.record, dict) else {}
    signal = quality_signal(record, run.agent_last_message)
    signal_status = str(signal.get("status") or "")
    if signal_status not in {"fail", "missing"} or metric_mismatch_with_reported_scalar(run, ev):
        return ""
    expected = signal.get("expected_primary_metric")
    metric = run.validation_metric if isinstance(run.validation_metric, dict) else {}
    metric_name = canonical_metric_name(expected or metric.get("name"))
    if not result_metric_scalar_available(run, metric_name, ev):
        return ""
    evidence = signal.get("evidence") or "final response did not satisfy the expected validation metric signal"
    metric_text = metric_display(run, metric_name, ev)
    label = _metric_value_label(run, metric_name, ev)
    if label:
        metric_text = f"{metric_text} ({label})"
    return f"Final response reporting gap: artifact/record metric is available ({metric_text}), but {evidence}"


def run_quality_issues(run: RunEvidence, ev: Any = None) -> list[str]:
    if run.capture_state != CAPTURE_STATE_COMPLETE:
        return []
    issues = []
    job_execution = getattr(ev, "job_execution", None) if ev is not None else None
    job_status = str(getattr(job_execution, "status", "") or "")
    if job_status and job_status != "completed":
        reason = str(getattr(job_execution, "status_reason", "") or "").strip()
        detail = f": {reason}" if reason else ""
        issues.append(f"Failed check `job_execution`: job status is `{job_status}`{detail}.")
    issues.extend(_failed_critical_quality_check_issues(run))
    record = run.record if isinstance(run.record, dict) else {}
    signal = quality_signal(record, run.agent_last_message)
    expected = signal.get("expected_primary_metric")
    signal_status = str(signal.get("status") or "")
    if signal_status in {"fail", "missing"}:
        if metric_mismatch_with_reported_scalar(run, ev):
            issues.append(metric_mismatch_issue(run, ev))
        else:
            metric = run.validation_metric if isinstance(run.validation_metric, dict) else {}
            metric_name = canonical_metric_name(expected or metric.get("name"))
            if not result_metric_scalar_available(run, metric_name, ev):
                evidence = (
                    signal.get("evidence") or "final response did not satisfy the expected validation metric signal"
                )
                issues.append(f"Failed check `primary_metric_reporting`: {evidence}")
    metric = run.validation_metric if isinstance(run.validation_metric, dict) else {}
    metric_name = canonical_metric_name(metric.get("name") or expected)
    if expected and metric_value(run, metric_name, ev) is None and reported_expected_metric_value(run, ev) is None:
        # A final-response value reported under the expected metric's own name earns
        # partial credit (benchmark_outcome "partial: ...") instead of a fatal issue.
        issues.append(
            f"Failed check `fl_metric_scalar`: no {_scalar_term(ev)} value was found for expected metric `{expected}`."
        )
    plugin_metric_issue = _plugin_metric_quality_issue(run, ev)
    if plugin_metric_issue and not any("metric" in issue for issue in issues):
        issues.append(plugin_metric_issue)
    delta = record.get("workspace_delta") if isinstance(record.get("workspace_delta"), dict) else {}
    if delta and not workspace_delta_has_artifact_evidence(delta):
        issues.append(
            "Failed check `workspace_delta`: no generated workspace files, final job structure, or runtime artifacts "
            "were captured."
        )
    algorithm_mismatch = (_evidence_or_legacy(ev, run).algorithm or AlgorithmSignal()).recipe_mismatch
    if algorithm_mismatch:
        issues.append(f"Failed check `fl_algorithm_recipe_match`: {algorithm_mismatch}")
    return issues


def run_status_kind(run: RunEvidence, ev: Any = None) -> str:
    if not run.available:
        return "missing"
    if run.capture_state == CAPTURE_STATE_INCOMPLETE:
        return "incomplete"
    code = exit_code(run.raw)
    if code not in (None, 0):
        return "failed"
    if run_quality_issues(run, ev):
        return "needs review"
    return "passed"


def human_readable_status(run: RunEvidence, ev: Any = None) -> str:
    if not run.available:
        return "missing"
    if run.capture_state == CAPTURE_STATE_INCOMPLETE:
        return "incomplete (no terminal run artifacts were captured)"
    code = exit_code(run.raw)
    if code == 0:
        issues = run_quality_issues(run, ev)
        if issues:
            if metric_mismatch_with_reported_scalar(run, ev):
                return f"completed with metric mismatch ({issues[0]})"
            return f"needs review ({issues[0]})"
        return "passed"
    detail = "unknown exit" if code is None else f"container exit {code}"
    return f"failed ({detail}; {failure_root_cause(run)})"


def run_analysis(run: RunEvidence, ev: Any = None) -> str:
    if not run.available:
        return "Run artifacts are missing."
    if run.capture_state == CAPTURE_STATE_INCOMPLETE:
        return run.capture_state_reason or "Run capture stopped before a terminal outcome was recorded."
    issues = run_quality_issues(run, ev)
    if exit_code(run.raw) == 0 and issues:
        return issues[0]
    if exit_code(run.raw) == 0:
        return "No failure detected."
    return failure_root_cause(run)


def status_summary(
    runs: dict[str, RunEvidence | dict[str, Any]], modes: list[str] | None = None, ctx: ReportContext | None = None
) -> str:
    modes = modes or mode_names(BENCHMARK_RUNS)
    ctx = ctx or _report_context(runs, modes)
    parts = []
    for mode in modes:
        run = _as_run_evidence(runs.get(mode, {"available": False, "label": MODE_LABELS.get(mode, mode)}))
        parts.append(
            f"{run.label or MODE_LABELS.get(mode, mode)}: {human_readable_status(run, ctx.evidence.get(mode))}"
        )
    return "; ".join(parts)


def metric_name_for_runs(runs: dict[str, RunEvidence], ctx: ReportContext | None = None) -> str:
    common_name = comparable_metric_name(runs, ctx)
    if common_name:
        return common_name
    names = metric_names_for_runs(runs)
    if len(names) == 1:
        # Same metric name, but a plugin-declared comparison basis may differ.
        # Keep the real name while the scorecard suppresses only its delta.
        return names[0]
    if names:
        return "mixed validation metrics"
    return "result"


def metric_names_for_runs(runs: dict[str, RunEvidence]) -> list[str]:
    names = []
    for run in runs.values():
        metric = run.validation_metric
        if isinstance(metric, dict) and metric.get("name"):
            name = canonical_metric_name(metric["name"])
            if name and name not in names:
                names.append(name)
    return names


def _observed_runtime_metric_payloads(run: RunEvidence) -> list[dict[str, Any]]:
    return [payload for payload in observed_metric_payloads(run) if metric_is_runtime_result_artifact(payload)]


def _observed_runtime_metric_payload(run: RunEvidence, metric_name: str | None) -> dict[str, Any] | None:
    name = canonical_metric_name(metric_name)
    if not name:
        return None
    for payload in _observed_runtime_metric_payloads(run):
        if canonical_metric_name(payload.get("name")) == name:
            return payload
    return None


def common_observed_runtime_metric_name(runs: dict[str, RunEvidence]) -> str | None:
    if not runs:
        return None
    names_by_run = []
    for run in runs.values():
        names = {
            canonical_metric_name(payload.get("name"))
            for payload in _observed_runtime_metric_payloads(run)
            if canonical_metric_name(payload.get("name"))
        }
        if not names:
            return None
        names_by_run.append(names)
    common = set.intersection(*names_by_run)
    if not common:
        return None
    for preferred in OBSERVED_METRIC_NAMES:
        name = canonical_metric_name(preferred)
        if name in common:
            return name
    return sorted(common)[0]


def metric_comparison_note(runs: dict[str, RunEvidence], ctx: ReportContext | None = None) -> str:
    """Explain why same-named metrics use incompatible evaluation cohorts."""

    if ctx is None:
        return ""
    bases = []
    for mode, run in runs.items():
        evidence = ctx.evidence.get(mode)
        assessment = getattr(evidence, "metric", None) if evidence is not None else None
        key = str(getattr(assessment, "comparison_key", None) or "")
        basis = str(getattr(assessment, "comparison_basis", None) or "")
        if not key:
            continue
        bases.append((key, f"{run.label or mode}: {basis or key}"))
    if len(bases) != len(runs) or len({key for key, _label in bases}) <= 1:
        return ""
    return "validation cohorts differ — " + "; ".join(label for _key, label in bases)


def comparable_metric_name(runs: dict[str, RunEvidence], ctx: ReportContext | None = None) -> str | None:
    names = metric_names_for_runs(runs)
    if len(names) == 1:
        candidate = names[0]
    else:
        candidate = common_observed_runtime_metric_name(runs)
    if candidate and metric_comparison_note(runs, ctx):
        return None
    return candidate


def _observed_metric_value(run: RunEvidence, metric_name: str | None) -> Any:
    name = canonical_metric_name(metric_name)
    payload = _observed_runtime_metric_payload(run, name)
    if not payload:
        return None
    value = payload.get("value")
    return value if is_plausible_metric_value(name, value) else None


def _authoritative_assessment_value(assessment: Any, metric_name: str | None) -> Any:
    """The plugin's authoritative scalar, gated by ITS OWN metric name.

    The plugin can recover both name and value from runtime evidence (e.g.
    NVFLARE's server-config key_metric + model-selector log) even when the run
    reported no ``validation_metric`` payload at all — the run payload must not
    be a precondition for consuming that recovery.
    """

    if not getattr(assessment, "value_authoritative", False):
        return None
    name = canonical_metric_name(getattr(assessment, "name", None))
    if not name:
        return None
    if metric_name is not None and name != canonical_metric_name(metric_name):
        return None
    value = getattr(assessment, "value", None)
    return value if is_plausible_metric_value(name, value) else None


def metric_value(run: RunEvidence, metric_name: str | None = None, ev: Any = None) -> Any:
    assessment = getattr(ev, "metric", None) if ev is not None else None
    metric = run.validation_metric
    if not isinstance(metric, dict):
        selected = _authoritative_assessment_value(assessment, metric_name)
        if selected is not None:
            return selected
        return _observed_metric_value(run, metric_name) if metric_name else None
    if metric_name is not None and canonical_metric_name(metric.get("name")) != canonical_metric_name(metric_name):
        # An UNNAMED run payload must not mask a matching authoritative scalar
        # recovered by the plugin; a payload naming a DIFFERENT metric still
        # routes to observed artifacts.
        if not canonical_metric_name(metric.get("name")):
            selected = _authoritative_assessment_value(assessment, metric_name)
            if selected is not None:
                return selected
        return _observed_metric_value(run, metric_name)
    if getattr(assessment, "value_authoritative", False):
        selected = getattr(assessment, "value", None)
        if is_plausible_metric_value(canonical_metric_name(metric.get("name")), selected):
            return selected
        return None
    value = metric.get("value")
    if is_plausible_metric_value(canonical_metric_name(metric.get("name")), value):
        return value
    # The plain value is absent/implausible: the summary-scalar SELECTION is SDK-owned
    # (e.g. NVFLARE's FL-summary fallback), read from the plugin sidecar's
    # ``MetricAssessment.value``. The generic engine no longer FL-selects here. ``ev``
    # is the per-run PluginEvidence; the metric-name filter above still gates the result.
    if ev is not None:
        selected = getattr(assessment, "value", None) if assessment is not None else None
        if is_plausible_metric_value(canonical_metric_name(metric.get("name")), selected):
            return selected
    return None


def _metric_value_label(run: RunEvidence, metric_name: str | None, ev: Any) -> str:
    """The active plugin's metric value-label (Inversion 2), gated to this metric.

    Reads ``ev.metric.value_label`` (the SDK's label via ``assess_metric``) and applies
    the same metric-name filter the engine used before: empty string when the run's
    metric differs from ``metric_name`` or the plugin supplies no label. The label text
    itself is SDK-owned, so a flat/neutral plugin emits nothing here.
    """

    assessment = getattr(ev, "metric", None)
    label = assessment.value_label if assessment else None
    metric = run.validation_metric if isinstance(run.validation_metric, dict) else {}
    if metric_name is not None and canonical_metric_name(metric.get("name")) != canonical_metric_name(metric_name):
        # Match metric_value(): a missing/unnamed run payload defers to the
        # plugin's authoritative recovery (and its label) when the names line up.
        if not canonical_metric_name(metric.get("name")) and (
            _authoritative_assessment_value(assessment, metric_name) is not None
        ):
            return label or ""
        payload = _observed_runtime_metric_payload(run, metric_name)
        return payload_metric_value_label(payload, None) if payload else ""
    if not label:
        return ""
    return label


def metric_display(run: RunEvidence, metric_name: str | None, ev: Any = None) -> str:
    metric = run.validation_metric
    actual_name = None
    if isinstance(metric, dict) and metric.get("name"):
        actual_name = canonical_metric_name(metric["name"])
    display_name = actual_name if metric_name is None else metric_name
    if not display_name:
        record = run.record if isinstance(run.record, dict) else {}
        display_name = quality_signal(record, run.agent_last_message).get("expected_primary_metric")
    if not display_name:
        display_name = "result"
    value = metric_value(run, metric_name, ev)
    if value is None:
        if not _scalar_metric_required(ev):
            artifact = _result_artifact_path(ev)
            if artifact:
                return f"{display_name} artifact `{artifact}`"
            return f"{display_name} not required"
        return f"{display_name} NA"
    return f"{display_name} {fmt_number(value)}"


def reported_expected_metric_value(run: RunEvidence, ev: Any = None) -> tuple[str, Any] | None:
    """Partial credit: the final response reported a value under the expected
    metric's own name, but no single summary scalar was selected (e.g. several
    plausible metrics were listed together). Returns ``(name, value)`` or None."""

    record = run.record if isinstance(run.record, dict) else {}
    expected = canonical_metric_name(quality_signal(record, run.agent_last_message).get("expected_primary_metric"))
    if not expected:
        return None
    metric = run.validation_metric if isinstance(run.validation_metric, dict) else {}
    if not metric_names_match(metric.get("name"), expected):
        return None
    if metric_value(run, expected, ev) is not None:
        return None
    values = metric.get("reported_values")
    labels = metric.get("reported_value_labels")
    if not isinstance(values, list):
        values = metric.get("site_values")
        labels = metric.get("site_value_labels")
    if not isinstance(values, list):
        return None
    for index, value in enumerate(values):
        if not is_numeric_metric_value(value):
            continue
        label = labels[index] if isinstance(labels, list) and index < len(labels) else None
        if label and metric_names_match(label, expected):
            return expected, value
        words = [word for word in re.split(r"[^A-Za-z0-9]+", str(label or "")) if word]
        if any(metric_names_match(word, expected) for word in words):
            return expected, value
    return None


def metric_reported_value_count(metric: dict[str, Any] | None) -> int:
    if not isinstance(metric, dict):
        return 0
    values = metric.get("reported_values")
    if not isinstance(values, list):
        values = metric.get("site_values")
    if not isinstance(values, list):
        return 0
    return sum(1 for value in values if is_numeric_metric_value(value))


def additional_metric_values_display(run: RunEvidence, metric_name: str | None = None) -> str:
    metric = run.validation_metric
    if not isinstance(metric, dict):
        return "NA"
    if metric_name is not None and canonical_metric_name(metric.get("name")) != canonical_metric_name(metric_name):
        return "NA"
    values = metric.get("reported_values")
    labels = metric.get("reported_value_labels")
    if not isinstance(values, list):
        values = metric.get("site_values")
    if not isinstance(labels, list):
        labels = metric.get("site_value_labels")
    if not isinstance(values, list):
        return "NA"
    entries = []
    for index, value in enumerate(values):
        if not is_numeric_metric_value(value):
            continue
        label = labels[index] if isinstance(labels, list) and index < len(labels) else None
        label_text = str(label).strip() if label else f"value-{index + 1}"
        entries.append(f"{label_text}={fmt_number(value)}")
    if len(entries) <= 1:
        return "NA"
    return ", ".join(entries[:8]) + (f", +{len(entries) - 8} more" if len(entries) > 8 else "")


def metric_payload_display(payload: dict[str, Any]) -> str:
    name = canonical_metric_name(payload.get("name"))
    if not name:
        return "NA"
    value = payload.get("value")
    if is_numeric_metric_value(value):
        return f"{name} {fmt_number(value)}"
    values = payload.get("reported_values")
    if isinstance(values, list):
        numeric_values = [item for item in values if is_numeric_metric_value(item)]
        if numeric_values:
            rendered = ", ".join(fmt_number(item) for item in numeric_values[:4])
            suffix = f", +{len(numeric_values) - 4} more" if len(numeric_values) > 4 else ""
            return f"{name} values: {rendered}{suffix}"
    return f"{name} mentioned without numeric value"


def observed_metric_payloads(run: RunEvidence) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    seen: set[str] = set()
    metric = run.validation_metric
    if isinstance(metric, dict) and metric.get("name"):
        name = canonical_metric_name(metric.get("name"))
        if name:
            payloads.append(metric)
            seen.add(name)
    text = str(run.agent_last_message or "")
    for name in OBSERVED_METRIC_NAMES:
        canonical_name = canonical_metric_name(name)
        if canonical_name in seen:
            continue
        entries = metric_value_entries(name, text)
        if not entries:
            continue
        payload = reported_metric_payload(name, entries)
        if payload.get("reported_values"):
            payloads.append(payload)
            seen.add(canonical_name)
    if run.mode_dir is not None and isinstance(run.workspace_delta, dict):
        artifact_payloads = observed_metric_payloads_from_workspace_delta_manifest(
            run.workspace_delta,
            run.mode_dir / "workspace_delta_manifest.json",
            OBSERVED_METRIC_NAMES,
            skip_names=seen,
        )
        payloads.extend(artifact_payloads)
    return payloads


def _plugin_observed_metric_evidence(run: RunEvidence, ctx: Any = None) -> str:
    plugin = getattr(ctx, "plugin", None)
    if plugin is None:
        return ""
    observer = getattr(plugin, "observed_metric_evidence", None)
    if not callable(observer):
        return ""
    return str(observer(run) or "").strip()


def observed_metric_evidence_display(run: RunEvidence, ctx: Any = None) -> str:
    payloads = observed_metric_payloads(run)
    parts = [metric_payload_display(payload) for payload in payloads]
    plugin_evidence = _plugin_observed_metric_evidence(run, ctx)
    if plugin_evidence and plugin_evidence not in parts:
        parts.append(plugin_evidence)
    if not parts:
        return "none"
    return "; ".join(parts)


def additional_or_observed_metric_values_display(
    run: RunEvidence, metric_name: str | None = None, ev: Any = None, ctx: Any = None
) -> str:
    additional = additional_metric_values_display(run, metric_name)
    if additional != "NA":
        return additional
    observed = observed_metric_evidence_display(run, ctx)
    if observed != "none":
        return observed
    last_event = (_evidence_or_legacy(ev, run).job_execution or JobExecutionSignal()).last_successful_job_event or {}
    metric_lines = metric_log_lines(str(last_event.get("output") or ""), ctx=ctx)
    participant = _participant_term(ctx)
    if metric_lines:
        return f"Final {participant} metrics=NA; log/per-{participant} evidence: " + "; ".join(metric_lines)
    simulation_refs = count_map(run, "hint_counts").get("simulation", 0)
    if simulation_refs == 0:
        return (
            f"NA (no {_execution_run_noun(ctx)} run detected; per-round/per-{participant} values "
            f"require the agent to run the {_execution_atom(ctx) or 'job'})"
        )
    return "NA"


def run_result_metric_status(run: RunEvidence, ev: Any = None) -> str:
    if not run.available:
        return "missing"
    if run.capture_state != CAPTURE_STATE_COMPLETE:
        return "not evaluated: run capture incomplete"
    if not _scalar_metric_required(ev):
        status = verifier_result_status(run) or "scalar metric not required"
        artifact = _result_artifact_path(ev)
        if artifact:
            return f"{status}; captured result artifact: `{artifact}`"
        return status
    metric = run.validation_metric
    if not isinstance(metric, dict) or not metric.get("name"):
        return "missing"
    value = metric_value(run, canonical_metric_name(metric.get("name")), ev)
    if value is not None:
        label = _metric_value_label(run, canonical_metric_name(metric.get("name")), ev)
        suffix = f" ({label})" if label else ""
        return f"{canonical_metric_name(metric.get('name'))} {fmt_number(value)}{suffix}"
    count = metric_reported_value_count(metric)
    if count:
        return f"partial: {count} reported values, no {_scalar_term(ev)}"
    return f"missing scalar: {canonical_metric_name(metric.get('name'))} mentioned without value"


def benchmark_outcome(run: RunEvidence, ev: Any = None) -> str:
    if not run.available:
        return "fail: run artifacts missing"
    if run.capture_state != CAPTURE_STATE_COMPLETE:
        return "incomplete: terminal run artifacts missing"
    code = exit_code(run.raw)
    if code not in (None, 0):
        return f"fail: container exit {code}"
    issues = run_quality_issues(run, ev)
    if issues:
        if metric_mismatch_with_reported_scalar(run, ev):
            return "warn: scalar metric reported, but it does not match the target metric instruction"
        return "fail: " + issues[0]
    partial = reported_expected_metric_value(run, ev)
    if partial:
        name, value = partial
        return (
            f"partial: expected metric {name} {fmt_number(value)} reported in the final response, "
            f"but no {_scalar_term(ev)} was selected"
        )
    # The "good result" wording is SDK vocabulary (Inversion 2): the active plugin's
    # MetricAssessment.gate_phrase, with a neutral fallback for a flat/absent SDK.
    metric_assessment = getattr(ev, "metric", None)
    gate_phrase = metric_assessment.gate_phrase if metric_assessment and metric_assessment.gate_phrase else None
    return f"pass: {gate_phrase or 'result metric available'}"


def quality_signal(record: dict[str, Any], final_message: str = "") -> dict[str, Any]:
    quality = record.get("quality_signals")
    if not isinstance(quality, dict):
        return {}
    signal = quality.get("job_guidance_primary_validation_metric") or quality.get("readme_primary_validation_metric")
    if not isinstance(signal, dict):
        return {}
    result = dict(signal)
    expected = result.get("expected_primary_metric") or expected_validation_metric_name(record)
    if expected:
        result["expected_primary_metric"] = expected
    result = refresh_metric_signal_from_final_message(result, final_message)
    metric = result.get("reported_validation_metric")
    if isinstance(metric, dict) and metric.get("name"):
        sanitized = sanitized_validation_metric(metric)
        result["reported_validation_metric"] = sanitized
        values = sanitized.get("reported_values")
        if not isinstance(values, list):
            values = []
        has_numeric = is_numeric_metric_value(sanitized.get("value")) or any(
            is_numeric_metric_value(value) for value in values
        )
        expected = result.get("expected_primary_metric") or sanitized.get("name")
        if not has_numeric and sanitized.get("name"):
            result["status"] = "missing"
            result["metric_value_available"] = False
            result["metric_scalar_available"] = False
            result["aligned_with_job_guidance"] = False
            result["aligned_with_readme"] = False
            result["evidence"] = (
                f"Job guidance declares {expected} as the primary metric, and the final response mentioned "
                f"{sanitized.get('name')} but did not report a plausible numeric value."
            )
    return result
