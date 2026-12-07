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

"""Scenario-level benchmark report rendering."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from ..common import load_json, write_json
from ..host_environment import host_os_display
from ._loader import MAX_AGENT_EVENTS_TEXT_BYTES, read_text
from ._skill_usage import (
    shared_skill_usage_display,
    skill_availability_display,
    skill_inspection_display,
    skill_usage_display,
)


def markdown_cell(value: Any) -> str:
    text = "NA" if value is None or value == "" else str(value)
    return text.replace("|", "\\|").replace("\n", "<br>")


def _run_events_text(result_root: Path, run: Mapping[str, Any]) -> str:
    artifact_paths = run.get("artifact_paths") if isinstance(run.get("artifact_paths"), Mapping) else {}
    events_path = artifact_paths.get("agent_events")
    if events_path:
        return read_text(result_root / str(events_path), max_bytes=MAX_AGENT_EVENTS_TEXT_BYTES)
    if run.get("record_dir"):
        return read_text(
            result_root / str(run.get("record_dir")) / "agent_events.jsonl",
            max_bytes=MAX_AGENT_EVENTS_TEXT_BYTES,
        )
    return ""


def skill_used(result_root: Path, run: Mapping[str, Any]) -> str:
    events_text = _run_events_text(result_root, run)
    observed_skill_name = None
    for key in ("observed_skill_name", "skill_name", "skill"):
        if run.get(key):
            observed_skill_name = run.get(key)
            break
    return skill_usage_display(
        events_text=events_text,
        observed_skill_name=observed_skill_name,
        skills_enabled=run.get("skills_enabled"),
    )


def skills_inspected(result_root: Path, run: Mapping[str, Any]) -> str:
    return skill_inspection_display(_run_events_text(result_root, run))


def shared_skill_refs_used(result_root: Path, run: Mapping[str, Any]) -> str:
    return shared_skill_usage_display(_run_events_text(result_root, run))


def skills_available(result_root: Path, run: Mapping[str, Any]) -> str:
    artifact_paths = run.get("artifact_paths") if isinstance(run.get("artifact_paths"), Mapping) else {}
    skills_path = artifact_paths.get("skills_list")
    if skills_path:
        skills_list = load_json(result_root / str(skills_path), {})
    elif run.get("record_dir"):
        skills_list = load_json(result_root / str(run.get("record_dir")) / "skills_list.json", {})
    else:
        skills_list = {}
    return skill_availability_display(skills_list, skills_enabled=run.get("skills_enabled"))


def scenario_host_os_display(summary: Mapping[str, Any]) -> str:
    host_environment = summary.get("host_environment") if isinstance(summary.get("host_environment"), Mapping) else {}
    return host_os_display(host_environment) or "not captured"


def run_identity_lines(result_root: Path, runs: Any) -> list[str]:
    if not isinstance(runs, list) or not runs:
        return []
    lines = [
        "",
        "## Run Identity",
        "",
        "| Run ID | Label | Agent | Model | Model source | Mode | Host OS | Skills available | Skills inspected | Skills applied/used | Shared refs read |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for run in runs:
        if not isinstance(run, Mapping):
            continue
        label = run.get("label") or run.get("mode") or run.get("run_id")
        lines.append(
            f"| {markdown_cell(run.get('run_id'))} | {markdown_cell(label)} | {markdown_cell(run.get('agent'))} | "
            f"{markdown_cell(run.get('agent_model'))} | {markdown_cell(run.get('model_source'))} | "
            f"{markdown_cell(run.get('mode'))} | {markdown_cell(run.get('host_os') or 'not captured')} | "
            f"{markdown_cell(skills_available(result_root, run))} | "
            f"{markdown_cell(skills_inspected(result_root, run))} | "
            f"{markdown_cell(skill_used(result_root, run))} | "
            f"{markdown_cell(shared_skill_refs_used(result_root, run))} |"
        )
    return lines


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


def run_phase_timing_lines(runs: Any) -> list[str]:
    if not isinstance(runs, list):
        return []
    timing_rows = [
        run
        for run in runs
        if isinstance(run, Mapping) and isinstance(run.get("phase_seconds"), Mapping)
    ]
    if not timing_rows:
        return []
    header = "| Run ID | Label | " + " | ".join(label for _key, label in PHASE_TIMING_COLUMNS) + " |"
    divider = "|---|---|" + "|".join("---:" for _key, _label in PHASE_TIMING_COLUMNS) + "|"
    lines = [
        "",
        "## Run Phase Timing",
        "",
        "Pre-agent is the total host/container setup time before the measured agent process starts; the setup subcolumns show captured pieces of that total.",
        "",
        header,
        divider,
    ]
    for run in timing_rows:
        phase_seconds = run.get("phase_seconds")
        cells = [markdown_cell(phase_seconds.get(key)) for key, _label in PHASE_TIMING_COLUMNS]
        label = run.get("label") or run.get("mode") or run.get("run_id")
        lines.append(
            f"| {markdown_cell(run.get('run_id'))} | {markdown_cell(label)} | " + " | ".join(cells) + " |"
        )
    return lines


def write_scenario_report(result_root: Path, summary: Mapping[str, Any]) -> None:
    reports_dir = result_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    write_json(reports_dir / "scenario_report.json", dict(summary))
    lines = [
        f"# Scenario Report: {summary.get('scenario_name')}",
        "",
        f"Result root: `{result_root}`",
        f"Status: `{summary.get('status')}`",
        f"Agent invocation: `{summary.get('agent_invocation') or 'live'}`",
        f"Host OS: `{scenario_host_os_display(summary)}`",
        f"Runs: {summary.get('completed_run_count')}/{summary.get('expanded_case_count')} completed",
    ]
    replay = summary.get("replay") if isinstance(summary.get("replay"), Mapping) else {}
    if replay.get("replayed"):
        lines.extend(
            [
                "",
                "Replay: `true`",
                f"Replayed at: `{replay.get('replayed_at')}`",
                "This report was regenerated from captured artifacts; no agent or Docker run was executed.",
            ]
        )
    lines.extend(run_identity_lines(result_root, summary.get("runs")))
    lines.extend(run_phase_timing_lines(summary.get("runs")))
    lines.extend(
        [
            "",
            "## Aggregate Results",
            "",
            "| Label | Runs | Quality pass | Median agent seconds | Median tokens |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    aggregates = (summary.get("aggregate_results") or {}).get("by_label") or {}
    for label, data in sorted(aggregates.items()):
        elapsed = data.get("agent_elapsed_seconds", {}).get("median")
        tokens = data.get("token_count", {}).get("median")
        lines.append(
            f"| {markdown_cell(label)} | {markdown_cell(data.get('run_count'))} | "
            f"{markdown_cell(data.get('quality_pass_count'))} | {markdown_cell(elapsed)} | {markdown_cell(tokens)} |"
        )
    winner = (summary.get("aggregate_results") or {}).get("winner")
    lines.extend(["", "## Winner Policy", "", f"`{summary.get('winner_policy')}`"])
    if winner:
        lines.append(f"\nSelected winner: `{winner.get('label')}`.")
    else:
        lines.append("\nNo winner selected because no compared label passed the quality gate with timing data.")
    from skill_uplift.runlock import write_report_file  # skill-uplift: regular file, lock-checked

    write_report_file(reports_dir / "scenario_report.md", "\n".join(lines) + "\n")
