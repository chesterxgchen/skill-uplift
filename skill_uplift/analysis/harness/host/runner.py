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

"""Host-side benchmark orchestration CLI."""

from __future__ import annotations

import os
import shutil
import traceback
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from ..acceptance import ACCEPTANCE_CHECKS_FILENAME, apply_acceptance_gates
from ..agent_identity import preferred_agent_model
from ..agents.parsers import parse_cached_usage_and_activity
from ..agents.registry import DEFAULT_BENCHMARK_AGENT, load_agent_adapter
from ..common import load_json, write_json
from ..host_environment import host_os_display, read_host_environment
from ..modes import PAIR_RUNS
from ..profile_metadata import MODE_METADATA_FILENAME, write_root_descriptor
from ..reports import benchmark_insights, metrics_report
from ..scenarios import (
    ScenarioCompilation,
    ScenarioValidationError,
    compile_scenario,
    write_scenario_summaries,
)
from .common import (
    emit,
)

# skill-uplift: writes into a run's RUN/bench/ hold that run's lock, so they never
# interleave with a rebuild or agent-driven diagnostics (skill_uplift.runlock).
from skill_uplift.runlock import assert_may_write as _assert_may_write  # noqa: E402
from skill_uplift.runlock import write_report_file as _write_report_file  # noqa: E402


BENCHMARK_METRICS_TITLE = "Agent Skills Benchmark Metrics"


def write_host_error(path: Path, exc: BaseException) -> None:
    write_json(
        path,
        {
            "error_type": type(exc).__name__,
            "message": str(exc),
            "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
        },
    )


def _read_small_text(path: Path, *, max_bytes: int = 64_000) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")[:max_bytes]
    except OSError:
        return ""


def _pair_input_guidance_text(job_input: Path, prompt_path: Path) -> str:
    parts = [job_input.name, _read_small_text(prompt_path)]
    for pattern in ("README*", "readme*"):
        for path in sorted(job_input.glob(pattern)):
            if not path.is_symlink() and path.is_file():
                parts.append(_read_small_text(path))
    return "\n".join(part for part in parts if part)


def _looks_like_site_split_csv_dataset(job_input: Path) -> bool:
    for root in (job_input, job_input / "data"):
        if root.is_symlink():
            continue
        site_csvs = [
            site_dir
            for site_dir in root.glob("site-*")
            if not site_dir.is_symlink()
            and site_dir.is_dir()
            and any(not path.is_symlink() and path.is_file() for path in site_dir.glob("*.csv"))
        ]
        if len(site_csvs) >= 2:
            return True
    return False


def _infer_pair_evaluation_metadata(options) -> dict[str, object]:
    """Infer task routing for ad hoc `pair` runs from prompt + input context."""

    text = _pair_input_guidance_text(options.job_input, options.prompt_path).lower()
    has_fedstats_language = any(
        phrase in text
        for phrase in (
            "federated stats",
            "federated statistics",
            "federated status",
            "fed stats",
            "fedstats",
            "global stats",
            "site stats",
        )
    )
    if not has_fedstats_language or not _looks_like_site_split_csv_dataset(options.job_input):
        return {}

    selectors: dict[str, str] = {}
    if any(
        phrase in text for phrase in ("no header", "no-header", "no_header", "noheader", "headerless", "without header")
    ):
        selectors["data-format"] = "no_header"

    return {
        "evaluation_task": "federated-statistics",
        "evaluation_selectors": selectors,
        "result_artifact": {
            "glob": "**/simulate_job/*stat*.json",
            "format": "json",
            "description": "aggregated federated statistics output from the simulator workspace",
        },
        "quality_gate": {"required_validation_metric_status": ["not_required"]},
        "workflow": "FEDSTATS",
    }


def pair_compilation_from_options(
    options, *, evaluation_task: str | None = None, evaluation_selectors: dict[str, str] | None = None
) -> ScenarioCompilation:
    adapter = agent_adapter_from_options(options)
    agent_model, model_was_explicit = agent_model_from_options(adapter, options)
    agent_entry: dict[str, object] = {"name": adapter.name}
    if model_was_explicit:
        agent_entry["models"] = [agent_model]
    comparison: dict[str, object] = {"type": "mode_ablation", "modes": [spec.mode for spec in PAIR_RUNS]}
    repeats = options.repeats if options.repeats is not None else int(os.environ.get("BENCHMARK_REPEATS") or 1)
    if repeats > 1:
        comparison["repeats"] = repeats
    evaluation = _infer_pair_evaluation_metadata(options)
    if evaluation_task:
        selectors = evaluation.get("evaluation_selectors") if evaluation.get("evaluation_task") == evaluation_task else None
        # Retain compatible selectors. Harbor's verifier supplies the result
        # verdict, so do not inherit the copied runner's simulator-only gate.
        evaluation = {"evaluation_task": evaluation_task}
        if evaluation_selectors is not None:
            evaluation["evaluation_selectors"] = evaluation_selectors
        elif selectors:
            evaluation["evaluation_selectors"] = selectors
    workflow = options.workflow or os.environ.get("BENCHMARK_WORKFLOW") or str(evaluation.get("workflow") or "default")
    raw = {
        "name": f"pair {adapter.name} {options.job_input.name}",
        "prompt": str(options.prompt_path),
        "agents": [agent_entry],
        "comparison": comparison,
        "workflows": [{"name": workflow}],
        "jobs": [
            {
                "name": options.job_input.name,
                "path": str(options.job_input),
                "scale": options.job_scale
                or os.environ.get("BENCHMARK_JOB_SCALE", os.environ.get("JOB_SCALE", "small")),
            }
        ],
    }
    if options.unattended_dependency_install:
        raw["automation"] = {"unattended_dependency_install": True}
    for key in ("evaluation_task", "evaluation_selectors", "result_artifact", "quality_gate"):
        if key in evaluation:
            raw[key] = evaluation[key]
    return compile_scenario(raw, base_dir=Path.cwd(), allow_external_prompt=True)


def copy_file_if_present(source: Path, target: Path) -> bool:
    if not source.is_file():
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != target.resolve():
        shutil.copy2(source, target)
    return True


def canonicalize_entry_artifacts(result_root: Path, entry: dict[str, object], status: int | None) -> None:
    record_dir = result_root / str(entry["record_dir"])
    mode = str(entry["mode"])
    record_dir.mkdir(parents=True, exist_ok=True)
    write_json(record_dir / "run_plan_entry.json", entry)
    copy_file_if_present(record_dir / "records" / f"{mode}_agent_record.json", record_dir / "agent_record.json")
    copy_file_if_present(record_dir / "records" / f"{mode}_record.json", record_dir / "benchmark_record.json")
    copy_file_if_present(record_dir / "run_summary.json", record_dir / "record_summary.json")
    summary = load_json(record_dir / "record_summary.json", {}) or {}
    if not isinstance(summary, dict):
        summary = {}
    runtime_image = load_json(record_dir / "runtime_image.json", {}) or {}
    if not isinstance(runtime_image, dict):
        runtime_image = {}
    activity = load_json(record_dir / "agent_activity.json", {}) or {}
    if not isinstance(activity, dict):
        activity = {}
    host_environment = read_host_environment(result_root)
    host_os = host_os_display(host_environment)
    # The plan entry is authoritative for run identity, except the model: the
    # container resolves the real model after plan time (config file / runtime
    # evidence), so a plan-time sentinel must not clobber a resolved name.
    resolved_model, resolved_source = preferred_agent_model(
        (summary.get("agent_model"), summary.get("model_source")),
        (entry.get("agent_model"), entry.get("model_source")),
    )
    summary.update(
        {
            key: entry.get(key)
            for key in (
                "run_id",
                "scenario_name",
                "comparison_type",
                "comparison_group_id",
                "agent",
                "workflow",
                "job_name",
                "job_slug",
                "job_path",
                "job_scale",
                "evaluation_task",
                "evaluation_selectors",
                "mode",
                "skills_enabled",
                "prompt_hash",
                "prompt_source",
            )
        }
    )
    # Scenario-declared gates (result artifact + acceptance checks) evaluate
    # host-side over the captured record, so a run cannot rewrite its own gate.
    acceptance_payload = apply_acceptance_gates(record_dir, entry, summary)
    if acceptance_payload:
        write_json(record_dir / ACCEPTANCE_CHECKS_FILENAME, acceptance_payload)
    else:
        (record_dir / ACCEPTANCE_CHECKS_FILENAME).unlink(missing_ok=True)
    summary["agent_model"] = resolved_model
    if resolved_source not in (None, ""):
        summary["model_source"] = resolved_source
    summary["host_status"] = status
    summary["artifact_paths"] = entry.get("artifact_paths") or {}
    summary.setdefault("runtime_image", runtime_image.get("runtime_image"))
    summary.setdefault("wheel_variant", runtime_image.get("sdk_image_kind"))
    summary.setdefault("command_count", activity.get("command_count"))
    if host_os:
        summary["host_os"] = host_os
    if host_environment:
        summary["host_environment"] = host_environment
    write_json(record_dir / "record_summary.json", summary)
    run_summary = load_json(record_dir / "run_summary.json", {}) or {}
    if isinstance(run_summary, dict):
        if host_os:
            run_summary["host_os"] = host_os
        if host_environment:
            run_summary["host_environment"] = host_environment
        write_json(record_dir / "run_summary.json", run_summary)

    # Legacy fallback for the §4.3 identity block only: the mode-dir copy sits
    # in the container-writable result mount, so it must not carry the
    # evaluation-criteria anchor into the root descriptor and must not replace
    # a descriptor already anchored from host-side image metadata.
    mode_metadata = load_json(record_dir / MODE_METADATA_FILENAME, {}) or {}
    if isinstance(mode_metadata, dict):
        write_root_descriptor(result_root, mode_metadata, include_criteria=False, overwrite=False)


def refresh_replayed_usage_artifacts(record_dir: Path, mode: str, usage: dict[str, object]) -> None:
    """Propagate reparsed usage into every replayed summary/record view.

    ``report`` reparses the raw event stream, but older code only rewrote
    ``agent_usage.json``.  The report loaders prefer the already-materialized
    ``run_summary.json``/record ``process_metrics``, leaving corrected parser
    values invisible in charts and RCA. Keep those derived views in sync so a
    parser fix actually changes an offline replay.
    """

    metrics_update = {
        key: value
        for key, value in {
            "token_count": usage.get("total_tokens"),
            "cache_tokens": usage.get("cache_tokens"),
            "cost": usage.get("cost"),
            "token_parser": usage.get("token_parser"),
        }.items()
        if value is not None
    }
    warnings = usage.get("parser_warnings") or usage.get("token_parser_warnings")
    record_paths = (
        record_dir / "agent_record.json",
        record_dir / "benchmark_record.json",
        record_dir / "records" / f"{mode}_agent_record.json",
        record_dir / "records" / f"{mode}_record.json",
    )
    for path in record_paths:
        record = load_json(path, None)
        if not isinstance(record, dict):
            continue
        metrics = record.get("process_metrics")
        if not isinstance(metrics, dict):
            metrics = {}
            record["process_metrics"] = metrics
        metrics.update(metrics_update)
        if warnings:
            metrics["token_parser_warning_count"] = len(warnings)
        else:
            metrics.pop("token_parser_warning_count", None)
        record["agent_usage"] = usage
        write_json(path, record)

    for path in (record_dir / "run_summary.json", record_dir / "record_summary.json"):
        summary = load_json(path, None)
        if not isinstance(summary, dict):
            continue
        summary.update(metrics_update)
        process_metrics = summary.get("process_metrics")
        if not isinstance(process_metrics, dict):
            process_metrics = {}
            summary["process_metrics"] = process_metrics
        process_metrics.update(metrics_update)
        if warnings:
            process_metrics["token_parser_warning_count"] = len(warnings)
        else:
            process_metrics.pop("token_parser_warning_count", None)
        summary["agent_usage"] = usage
        write_json(path, summary)


def replay_result_root(result_root: Path, *, logs: Iterable[Path] = ()) -> dict[str, object]:
    _assert_may_write(result_root)  # skill-uplift: under the run lock
    replay_metadata = {
        "schema_version": "1",
        "replayed": True,
        "agent_invocation": "replayed",
        "replayed_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "source_result_root": str(result_root.resolve()),
        "note": "Replay regenerates parser/report artifacts from captured records and does not execute Docker.",
    }
    write_json(result_root / "replay_metadata.json", replay_metadata)
    run_plan = load_json(result_root / "run_plan.json", {}) or {}
    entries = run_plan.get("entries") if isinstance(run_plan.get("entries"), list) else []
    statuses: dict[str, int] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        record_dir = result_root / str(entry["record_dir"])
        events_path = record_dir / "agent_events.jsonl"
        usage: dict[str, object] | None = None
        if events_path.is_file():
            adapter = load_agent_adapter(str(entry["agent"]))
            usage = adapter.parse_usage(events_path)
            write_json(record_dir / "agent_usage.json", usage)
            from skill_uplift import measurable

            write_json(record_dir / "agent_activity.json",
                       measurable.guard_activity(adapter.parse_activity(events_path), record_dir))
            emit(f"Replayed parsers for {entry['run_id']}: {events_path}", logs=logs)
        container_exit = load_json(record_dir / "container_exit_code.json", {}) or {}
        if isinstance(container_exit, dict) and isinstance(container_exit.get("exit_code"), int):
            statuses[str(entry["run_id"])] = int(container_exit["exit_code"])
        canonicalize_entry_artifacts(result_root, entry, statuses.get(str(entry["run_id"])))
        if usage is not None:
            refresh_replayed_usage_artifacts(record_dir, str(entry["mode"]), usage)
    return write_scenario_summaries(result_root, statuses)


def write_report_generator_status(result_root: Path, statuses: dict[str, int]) -> None:
    write_json(
        result_root / "report_generator_status.json",
        {
            "status": "ok" if all(status == 0 for status in statuses.values()) else "failed",
            "exit_codes": statuses,
        },
    )


def write_benchmark_reports(result_root: Path, *, logs: Iterable[Path] = ()) -> dict[str, int]:
    _assert_may_write(result_root)  # skill-uplift: under the run lock
    statuses: dict[str, int] = {}
    try:
        try:
            metrics_report.write_reports(result_root, BENCHMARK_METRICS_TITLE)
        except Exception as exc:
            write_host_error(result_root / "metrics_report_error.json", exc)
            emit(f"Metrics report failed: {type(exc).__name__}: {exc}", logs=logs, stderr=True)
            statuses["metrics_report"] = 1
        else:
            with suppress(OSError):
                (result_root / "metrics_report_error.json").unlink()
            statuses["metrics_report"] = 0

        try:
            runs = benchmark_insights.collect_benchmark_runs(result_root)
            # Persist per-mode SDK quality scores so the SDK-agnostic RCA loop
            # can auto-gate a structure regression; best-effort, never blocks
            # the report.
            with suppress(Exception):
                benchmark_insights.persist_quality_summary(result_root, runs)
            _write_report_file(result_root / "benchmark_insights.md", benchmark_insights.benchmark_report(result_root, runs))
        except Exception as exc:
            write_host_error(result_root / "benchmark_insights_error.json", exc)
            emit(f"Benchmark insights report failed: {type(exc).__name__}: {exc}", logs=logs, stderr=True)
            statuses["benchmark_insights"] = 1
        else:
            with suppress(OSError):
                (result_root / "benchmark_insights_error.json").unlink()
            statuses["benchmark_insights"] = 0

        write_report_generator_status(result_root, statuses)
        return statuses
    finally:
        parse_cached_usage_and_activity.cache_clear()


def agent_adapter_from_options(options):
    agent_name = getattr(options, "agent", None) or os.environ.get("BENCHMARK_AGENT", DEFAULT_BENCHMARK_AGENT)
    try:
        return load_agent_adapter(agent_name)
    except ValueError as exc:
        raise ScenarioValidationError(str(exc)) from exc


def agent_model_from_options(adapter, options) -> tuple[str, bool]:
    env = os.environ if not getattr(options, "model", None) else {**os.environ, "BENCHMARK_AGENT_MODEL": options.model}
    try:
        return adapter.model_from_env(env), adapter.model_was_explicit(env)
    except ValueError as exc:
        raise ScenarioValidationError(str(exc)) from exc


