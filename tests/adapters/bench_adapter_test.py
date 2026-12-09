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

"""The Harbor -> agent-skills-bench adapter on synthetic Harbor trials.

Builds a minimal skill-uplift run folder (generated task, two Harbor trials
with Claude stream-json output and verifier evidence) and checks that the
full report is produced with the expected identity, activity, workspace
changes, and quality gate.
"""

import json
import shutil
import os
import runpy
from datetime import datetime
from pathlib import Path

import pytest

from skill_uplift.adapters.bench import arm_trials, build_result_root, has_agent_events, write_agent_events
from skill_uplift.adapters.trajectory import trajectory_events
from skill_uplift.task import TaskInput, materialize

T0 = "2026-12-06T22:00:00.000Z"


def _ts(seconds: int) -> str:
    return f"2026-12-06T22:{seconds // 60:02d}:{seconds % 60:02d}.000Z"


def _trajectory(with_skill: bool, agent: str = "claude-code") -> dict:
    """A Harbor trajectory (agent/trajectory.json): the same format for every agent."""
    steps = [
        {"step_id": 1, "timestamp": _ts(1), "source": "user", "message": "Convert ./source to a federated job."},
        {
            "step_id": 2,
            "timestamp": _ts(2),
            "source": "agent",
            "message": "",
            "model_name": "model-x",
            "metrics": {"prompt_tokens": 10, "completion_tokens": 5, "cached_tokens": 0},
            "tool_calls": [{"tool_call_id": "t1", "function_name": "Bash", "arguments": {"command": "ls -la"}}],
            "observation": {"results": [{"source_call_id": "t1", "content": "train.py"}]},
        },
    ]
    if with_skill:
        steps.append(
            {
                "step_id": 3,
                "timestamp": _ts(4),
                "source": "agent",
                "message": "",
                "tool_calls": [{"tool_call_id": "t2", "function_name": "Skill", "arguments": {"skill": "demo-skill"}}],
            }
        )
    steps.append({"step_id": len(steps) + 1, "timestamp": _ts(30), "source": "agent", "message": "Converted and validated."})
    return {
        "schema_version": "ATIF-v1.6",
        "session_id": "s",
        "agent": {"name": agent, "version": "1.0", "model_name": "model-x"},
        "steps": steps,
        "final_metrics": {"total_prompt_tokens": 10, "total_completion_tokens": 5, "total_cost_usd": 0.01},
    }


def _make_trial(
    run_dir: Path, arm: str, *, modified: list[str], created: list[str], rewards: dict, name: str = "task__abc", start: int = 0
) -> None:
    trial = run_dir / arm / name
    (trial / "agent").mkdir(parents=True)
    (trial / "agent" / "trajectory.json").write_text(json.dumps(_trajectory(arm == "with_skills")))
    (trial / "config.json").write_text(json.dumps({"agent": {"name": "claude-code", "model_name": None}}))
    span = {"started_at": T0, "finished_at": _ts(40)}
    (trial / "result.json").write_text(
        json.dumps(
            {
                "started_at": _ts(start),
                "finished_at": _ts(start + 50),
                "environment_setup": span,
                "agent_setup": span,
                "agent_execution": {"started_at": _ts(1), "finished_at": _ts(31)},
                "verifier": {"started_at": _ts(41), "finished_at": _ts(45)},
                "agent_info": {"name": "claude-code", "model_info": None},
                "verifier_result": {"rewards": rewards},
                "exception_info": None,
            }
        )
    )
    evidence = trial / "verifier" / "evidence" / "workspace" / "source"
    evidence.mkdir(parents=True)
    for name in created + modified:
        (evidence / name).write_text(f"# {name}\n")
    (trial / "verifier" / "checks.json").write_text(
        json.dumps(
            {
                "workspace_delta": {
                    "created": [f"source/{n}" for n in created],
                    "modified": [f"source/{n}" for n in modified],
                    "deleted": [],
                }
            }
        )
    )


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    task = run / "task" / "demo-task"
    (task / "environment" / "source").mkdir(parents=True)
    (task / "environment" / "source" / "train.py").write_text("print('train')\n")
    (task / "environment" / "source" / "README.md").write_text("Train a model.\n")
    (task / "instruction.md").write_text("Convert ./source to a federated job.\n")
    (run / "task_input.json").write_text(json.dumps({"name": "demo-task", "sdk": "demo"}))
    (run / "sdk.lock.json").write_text(json.dumps({"sdk": None, "skills": ["demo-skill"]}))
    (run / "skills" / "demo-skill").mkdir(parents=True)
    (run / "skills" / "demo-skill" / "SKILL.md").write_text("---\nname: demo-skill\n---\n")
    _make_trial(
        run,
        "baseline",
        modified=["train.py"],
        created=["job.py"],
        rewards={"source_unmodified": 0, "job_generated": 1, "reward": 0},
    )
    _make_trial(
        run,
        "with_skills",
        modified=[],
        created=["job.py", "client.py"],
        rewards={"source_unmodified": 1, "job_generated": 1, "reward": 1},
    )
    return run


def test_has_agent_events(run_dir: Path, tmp_path: Path):
    assert has_agent_events(run_dir)
    assert not has_agent_events(tmp_path / "empty")


def test_build_result_root_writes_full_report(run_dir: Path):
    root = build_result_root(run_dir)

    status = json.loads((root / "report_generator_status.json").read_text())
    assert status["status"] == "ok", status
    assert (root / "benchmark_insights.md").is_file()
    assert (root / "metrics_report.md").is_file()
    assert (root / "reports" / "scenario_report.md").is_file()

    summary = json.loads((root / "scenario_summary.json").read_text())
    runs = {run["mode"]: run for run in summary["runs"]}
    # The job is named after the task, not the project folder.
    assert {run["job_name"] for run in runs.values()} == {"demo-task"}
    # The baseline edited an original file and failed a verifier check; the
    # with-skills run only added files and passed every check.
    assert runs["without_skills"]["quality_gate_passed"] is False
    assert "source_input_modified" in runs["without_skills"]["quality_gate_failures"]
    assert runs["with_skills"]["quality_gate_passed"] is True

    record = root / runs["with_skills"]["record_dir"]
    activity = json.loads((record / "agent_activity.json").read_text())
    assert activity["command_count"] == 1  # the Bash tool call, from the trajectory
    assert activity["tool_counts"].get("Skill") == 1
    events = [json.loads(line) for line in (record / "agent_events.jsonl").read_text().splitlines()]
    assert all(e.get("harness_timestamp") for e in events)
    assert (record / "agent_last_message.txt").read_text() == "Converted and validated."
    assert (record / "agent_stderr.txt").read_text() == ""  # the trajectory carries no agent stderr
    manifest = json.loads((record / "workspace_delta_manifest.json").read_text())
    added = sorted(item["path"] if isinstance(item, dict) else item for item in manifest["workspace_added_files"])
    assert added == ["client.py", "job.py"]
    assert json.loads((record / "skills_list.json").read_text())["available"] == ["demo-skill"]
    # Scratch folders are removed.
    assert not (root / "_reconstructed").exists()


@pytest.mark.parametrize(
    "selection_metadata,selected_available", [("current", True), ("legacy", True), ("current", False), ("absent", True)]
)
def test_fedstats_report_uses_task_type_and_verifier_result(
    run_dir: Path, selection_metadata: str, selected_available: bool
):
    legacy_task_input = selection_metadata == "legacy"
    prepared = run_dir.parent / "prepared"
    (prepared / "skills").mkdir(parents=True)
    (prepared / "lock.json").write_text(json.dumps({"sdk": "nvflare", "skills": []}))
    materialize(TaskInput("demo-task", "nvflare", "Summarize the data.", template="fedstats"), prepared, run_dir)
    task_input = run_dir / "task_input.json"
    metadata = json.loads(task_input.read_text())
    assert metadata["evaluation_task"] == "federated-statistics"
    if legacy_task_input:
        del metadata["evaluation_task"]
        del metadata["checks"]["csv_format"]
        task_input.write_text(json.dumps(metadata))
        task_dir = run_dir / "task" / "demo-task"
        (task_dir / "instruction.md").write_text("Compute federated statistics for the headerless CSVs.")
        for name in ("site-1", "site-2"):
            site = task_dir / "environment" / "source" / "data" / name
            site.mkdir(parents=True)
            (site / "data.csv").write_text("1,2\n3,4\n")

    trial = run_dir / "with_skills" / "task__abc"
    result_file = trial / "result.json"
    result = json.loads(result_file.read_text())
    result["verifier_result"]["rewards"] = {"reward": 1, "stats_correct": 1, "source_unmodified": 1}
    result_file.write_text(json.dumps(result))
    verifier = trial / "verifier"
    stats_dir = verifier / "evidence"
    if not legacy_task_input:
        stats_dir = stats_dir / "runtime" / "stats-output"
    stats_dir.mkdir(parents=True, exist_ok=True)
    (stats_dir / "stats-output-0.json").write_text(json.dumps({"value": {"count": {"Global": {"data": 999}}}}))
    if selected_available:
        (stats_dir / "stats-output-1.json").write_text(json.dumps({"value": {"count": {"Global": {"data": 2}}}}))
    if selection_metadata == "current":
        # A leftover legacy copy must not replace the current verifier's artifact.
        (verifier / "evidence" / "stats-output-1.json").write_text("{}\n")
    checks_path = verifier / "checks.json"
    checks = json.loads(checks_path.read_text())
    incorrect = {"path": "/workspace/incorrect.json", "correct": False}
    correct = {"path": "/workspace/correct.json", "correct": True}
    selected = "stats-output/stats-output-1.json"
    if selection_metadata != "absent":
        checks.update(stats_outputs=[incorrect, correct], best_output=correct)
    if selection_metadata == "current":
        checks["selected_result_artifact"] = selected
    checks_path.write_text(json.dumps(checks))

    root = build_result_root(run_dir)

    plan = json.loads((root / "run_plan.json").read_text())
    assert {entry["evaluation_task"] for entry in plan["entries"]} == {"federated-statistics"}
    selectors = {"data-format": "no_header"} if legacy_task_input else {}
    assert all(entry["evaluation_selectors"] == selectors for entry in plan["entries"])
    summary = json.loads((root / "scenario_summary.json").read_text())
    scored = next(run for run in summary["runs"] if run["mode"] == "with_skills")
    assert scored["quality_gate_passed"]
    record = root / scored["record_dir"]
    manifest = json.loads((record / "workspace_delta_manifest.json").read_text())
    assert manifest.get("selected_result_artifact") == (None if selection_metadata == "absent" else selected)
    insights = (root / "benchmark_insights.md").read_text()
    assert "Required federated-statistics job files" in insights
    assert "result artifact `stats-output/stats-output-0.json`" not in insights
    expected_citation = selected_available and selection_metadata != "absent"
    assert (f"result artifact `{selected}`" in insights) is expected_citation
    if expected_citation:
        assert "pass: declared federated-statistics result gate satisfied" in insights
        captured = json.loads((record / "workspace_delta" / "runtime_artifacts" / selected).read_text())
        assert captured["value"]["count"]["Global"]["data"] == 2


@pytest.mark.parametrize(
    "csv_format,accepted,legacy_default",
    [("no_header", True, False), ("no_header", False, False), ("header", True, False), (None, True, False), (None, True, True)],
)
def test_fedstats_csv_settings_and_verdict_reach_the_report(
    run_dir: Path, csv_format: str | None, accepted: bool, legacy_default: bool, monkeypatch: pytest.MonkeyPatch
):
    work = run_dir.parent / "workspace"
    source = work / "source"
    data = source / "data"
    names = ["age", "visits"]
    effective_format = csv_format or "header"
    for label, rows in (("site-1", "20,1\n40,3\n"), ("site-2", "60,5\n80,7\n")):
        site = data / label
        site.mkdir(parents=True)
        header = "age,visits\n" if effective_format == "header" else ""
        (site / "patients.csv").write_text(header + rows)
    settings = {"csv_format": csv_format} if csv_format is not None else {}
    if csv_format == "no_header":
        settings["columns"] = names
    # Old notes must not override a known headered format.
    prompt = "Compute statistics for age and visits."
    if effective_format == "header":
        prompt = "Compute federated statistics for age and visits."
        (source / "README.md").write_text("Older notes called these files headerless.\n")
    prepared = run_dir.parent / "prepared"
    (prepared / "skills").mkdir(parents=True)
    (prepared / "lock.json").write_text(json.dumps({"sdk": "nvflare", "skills": []}))
    task = TaskInput("demo-task", "nvflare", prompt, source_path=source, template="fedstats", checks=settings)
    task_dir, _ = materialize(task, prepared, run_dir)
    checks_file = task_dir / "tests" / "task_checks.json"
    task_checks = json.loads(checks_file.read_text())
    assert task_checks == {**settings, "csv_format": effective_format}
    if legacy_default:
        # The previous verifier recorded its default but the task snapshot did not.
        del task_checks["csv_format"]
        checks_file.write_text(json.dumps(task_checks))
        snapshot = run_dir / "task_input.json"
        metadata = json.loads(snapshot.read_text())
        del metadata["checks"]["csv_format"]
        snapshot.write_text(json.dumps(metadata))

    monkeypatch.syspath_prepend(str(task_dir / "tests"))
    script = task_dir / "tests" / "check.py"
    verifier = runpy.run_path(str(script))
    baseline = run_dir.parent / "baseline.json"
    baseline.write_text(json.dumps({p.relative_to(work).as_posix(): verifier["sha256"](p) for p in data.rglob("*.csv")}))
    os.utime(baseline, (1, 1))
    (source / "job.py").write_text("from nvflare.recipe import FedStatsRecipe\nFedStatsRecipe()\n")
    stats = {
        name: {
            "count": {"site-1": 2, "site-2": 2, "Global": 4 if accepted else 3},
            "mean": {"site-1": first, "site-2": second, "Global": (first + second) / 2},
        }
        for name, first, second in (("age", 30, 70), ("visits", 2, 6))
    }
    (work / "stats.json").write_text(json.dumps(stats))
    trial_dir = run_dir / "with_skills" / "task__abc"
    out = trial_dir / "verifier"
    main = verifier["main"]
    main.__globals__.update(
        CONFIG=task_checks, WORKSPACE=work, SOURCE=source, DATA_DIR=data, BASELINE=baseline,
        OUT=out, EVIDENCE=out / "evidence", SEARCH_ROOTS=(work,),
        INJECTED_SKILLS=run_dir.parent / "runtime-skills",
        SETUP_INPUTS=run_dir.parent / "setup_inputs",
    )
    # A file the task's setup generated at image build, snapshotted before the agent ran.
    # The agent later edits its workspace copy; the report must show the snapshot.
    generated = run_dir.parent / "setup_inputs" / "source" / "notes" / "generated.txt"
    generated.parent.mkdir(parents=True)
    generated.write_text("as built\n")
    (source / "notes").mkdir()
    (source / "notes" / "generated.txt").write_text("edited by the agent\n")
    main()
    # Baseline arm (no injected skills): file names are not enforced.
    assert json.loads((out / "checks.json").read_text())["file_conventions"] == {"enforced": False, "missing": ["client.py"]}
    if accepted and effective_format == "header" and not legacy_default:
        skill = run_dir.parent / "runtime-skills" / "nvflare-fed-stats"
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text("---\nname: nvflare-fed-stats\n---\n")
        main()  # with_skills arm, no client.py
        assert json.loads((out / "reward.json").read_text())["file_conventions"] == 0
        assert json.loads((out / "reward.json").read_text())["reward"] == 0
        (source / "client.py").write_text("")
        main()
        assert json.loads((out / "reward.json").read_text())["file_conventions"] == 1
        shutil.rmtree(skill.parent)
        (source / "client.py").unlink()
        main()

    checks = json.loads((out / "checks.json").read_text())
    assert list(checks["truth"]) == names
    assert checks["truth"]["age"]["count"]["site-1"] == 2
    assert checks["truth"]["age"]["mean"]["Global"] == 50
    assert checks["expected"]["csv_format"] == effective_format
    if csv_format == "no_header":
        assert checks["expected"]["columns"] == names
    assert checks["scores"]["reward"] == int(accepted)

    result_path = trial_dir / "result.json"
    result = json.loads(result_path.read_text())
    result["verifier_result"]["rewards"] = checks["scores"]
    result_path.write_text(json.dumps(result))
    root = build_result_root(run_dir)
    assert (root / "job_input" / "demo-task" / "notes" / "generated.txt").read_text() == "as built\n"

    plan = json.loads((root / "run_plan.json").read_text())
    selectors = {"data-format": "no_header"} if csv_format == "no_header" else {}
    assert all(entry["evaluation_selectors"] == selectors for entry in plan["entries"])
    report_input = json.loads((root / "skill_uplift_source.json").read_text())
    assert report_input["task_input"]["checks"] == task_checks
    summary = json.loads((root / "scenario_summary.json").read_text())
    trial_summary = next(trial for trial in summary["runs"] if trial["mode"] == "with_skills")
    assert trial_summary["quality_gate_passed"] is accepted
    insights = (root / "benchmark_insights.md").read_text()
    status = "verifier passed" if accepted else "verifier failed"
    assert f"{status}; captured result artifact: `stats-output/stats-output-0.json`" in insights
    if not accepted:
        assert "declared federated-statistics result gate satisfied" not in insights


@pytest.mark.parametrize("reward_valid", [True, False])
def test_timed_out_fedstats_trial_reports_verifier_verdict_separately(run_dir: Path, reward_valid: bool):
    (run_dir / "task_input.json").write_text(
        json.dumps({"name": "demo-task", "evaluation_task": "federated-statistics"})
    )
    (run_dir / "sdk.lock.json").write_text(json.dumps({"analysis_plugin": "nvflare", "skills": ["demo-skill"]}))
    trial = run_dir / "with_skills" / "task__abc"
    runtime = trial / "verifier" / "evidence" / "runtime" / "stats-output"
    runtime.mkdir(parents=True)
    (runtime / "stats-output-0.json").write_text("{}\n")
    result_path = trial / "result.json"
    result = json.loads(result_path.read_text())
    result["reward_valid"] = reward_valid
    result["exception_info"] = {"exception_type": "AgentTimeoutError", "exception_message": "Agent timed out."}
    result_path.write_text(json.dumps(result))

    root = build_result_root(run_dir)

    summary = json.loads((root / "scenario_summary.json").read_text())
    timed_out = next(run for run in summary["runs"] if run["mode"] == "with_skills")
    assert not timed_out["quality_gate_passed"]
    insights = (root / "benchmark_insights.md").read_text()
    status = "verifier passed" if reward_valid else "verifier verdict unavailable"
    assert f"{status}; captured result artifact: `stats-output/stats-output-0.json`" in insights
    assert "fail: container exit 1" in insights


@pytest.mark.parametrize("source_score", [{}, {"source_unmodified": 0}])
def test_report_accepts_in_place_edits_allowed_by_verifier(run_dir: Path, source_score: dict):
    prompt = run_dir / "task" / "demo-task" / "instruction.md"
    prompt.write_text("Edit train.py in place.")
    result_path = run_dir / "baseline" / "task__abc" / "result.json"
    result = json.loads(result_path.read_text())
    result["verifier_result"]["rewards"] = {"job_generated": 1, "reward": 1, **source_score}
    result_path.write_text(json.dumps(result))

    root = build_result_root(run_dir)

    summary = json.loads((root / "scenario_summary.json").read_text())
    edited = next(run for run in summary["runs"] if run["mode"] == "without_skills")
    assert edited["quality_gate_passed"]
    record = root / edited["record_dir"]
    artifact = json.loads((record / "run_summary.json").read_text())
    assert artifact["source_input_immutable_policy"]["status"] == "not_required"
    assert artifact["source_input_immutable_policy"]["changed_files"][0]["path"] == "train.py"


def test_legacy_statistics_files_are_isolated_per_attempt(run_dir: Path):
    _make_trial(run_dir, "baseline", modified=[], created=[], rewards={"reward": 1}, name="task__second", start=60)
    for name, filename in (("task__abc", "stats-output-first.json"), ("task__second", "stats-output-second.json")):
        evidence = run_dir / "baseline" / name / "verifier" / "evidence"
        (evidence / filename).write_text("{}\n")

    root = build_result_root(run_dir)

    plan = json.loads((root / "run_plan.json").read_text())
    baseline = [entry for entry in plan["entries"] if entry["mode"] == "without_skills"]
    assert len(baseline) == 2
    for entry in baseline:
        record = root / entry["record_dir"]
        manifest = json.loads((record / "workspace_delta_manifest.json").read_text())
        expected = "first" if entry["repeat_index"] == 1 else "second"
        assert [item["path"] for item in manifest["runtime_artifacts"]] == [f"stats-output/stats-output-{expected}.json"]


@pytest.mark.parametrize("target_exists", [True, False])
def test_report_refuses_a_linked_output(run_dir: Path, target_exists: bool):
    target = run_dir.parent / "other-output"
    if target_exists:
        target.mkdir()
        (target / "keep.txt").write_text("keep")
    output = run_dir / "bench"
    output.symlink_to(target, target_is_directory=True)

    with pytest.raises(SystemExit, match="report through a symlink"):
        build_result_root(run_dir)

    assert output.is_symlink()
    if target_exists:
        assert (target / "keep.txt").read_text() == "keep"
    else:
        assert not target.exists()


@pytest.mark.parametrize("link_arm", [True, False])
def test_linked_trials_do_not_count(tmp_path: Path, link_arm: bool):
    run = tmp_path / "run"
    _make_trial(run, "baseline", modified=[], created=[], rewards={"reward": 1})
    arm = run / "baseline"
    path = arm if link_arm else arm / "task__abc"
    outside = path.rename(tmp_path / "outside")
    path.symlink_to(outside, target_is_directory=True)

    assert not arm_trials(run, "baseline")
    assert not has_agent_events(run)


@pytest.mark.parametrize("link_agent_dir", [True, False])
def test_a_linked_trajectory_is_ignored(tmp_path: Path, link_agent_dir: bool):
    trial = tmp_path / "trial"
    agent_dir = trial / "agent"
    agent_dir.mkdir(parents=True)
    trajectory = agent_dir / "trajectory.json"
    trajectory.write_text(json.dumps(_trajectory(False)))
    path = agent_dir if link_agent_dir else trajectory
    outside = path.rename(tmp_path / "outside")
    path.symlink_to(outside, target_is_directory=link_agent_dir)
    record = tmp_path / "record"
    record.mkdir()

    info = write_agent_events("claude", trial, record, None, None)

    assert info == {"event_count": 0, "timestamped_from_trajectory": 0}
    for name in ("agent_events.jsonl", "agent_stderr.txt", "agent_last_message.txt"):
        assert (record / name).read_text() == ""


def test_parallel_tool_calls_become_one_event_each(tmp_path: Path):
    trajectory = _trajectory(False)
    trajectory["steps"][1]["tool_calls"].append({"tool_call_id": "t9", "function_name": "Bash", "arguments": {"command": "pwd"}})
    trajectory["steps"][1]["observation"]["results"].append({"source_call_id": "t9", "content": "/workspace"})
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps(trajectory))

    events = trajectory_events(path, {})

    calls = [b for e in events if e["type"] == "assistant" for b in e["message"]["content"] if b["type"] == "tool_use"]
    assert [c["input"]["command"] for c in calls] == ["ls -la", "pwd"]
    assert all(len(e["message"]["content"]) == 1 for e in events if e["type"] == "assistant")
    # The step's usage is counted once, on its first event.
    usages = [e["message"]["usage"] for e in events if e["type"] == "assistant" and e["message"]["usage"]]
    assert usages == [{"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}]


def test_a_tool_result_is_stamped_when_the_agent_next_acts(tmp_path: Path):
    trajectory = _trajectory(False)
    trajectory["steps"][1]["observation"]["results"][0]["extra"] = {
        "tool_result_is_error": True,
        "tool_result_metadata": {"tool_use_result": {"stdout": "", "stderr": "boom", "interrupted": False}},
    }
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps(trajectory))

    events = trajectory_events(path, {"agent_execution": {"started_at": _ts(1), "finished_at": _ts(31)}})

    result = next(e for e in events if e["type"] == "user" and e["message"]["content"][0]["type"] == "tool_result")
    assert result["timestamp"] == _ts(30)  # the next step, not the call's own time
    assert result["message"]["content"][0]["is_error"] is True
    assert result["tool_use_result"]["stderr"] == "boom"
    final = events[-1]
    assert final["type"] == "result" and final["result"] == "Converted and validated." and final["duration_ms"] == 30_000


def test_an_unreadable_trajectory_gives_no_events(tmp_path: Path):
    path = tmp_path / "trajectory.json"
    path.write_text("not json")
    assert trajectory_events(path, {}) == []
    assert trajectory_events(None, {}) == []


def test_every_agent_is_parsed_from_its_trajectory(run_dir: Path):
    for trial in (run_dir / "baseline").iterdir():
        (trial / "config.json").write_text(json.dumps({"agent": {"name": "codex", "model_name": None}}))
    for trial in (run_dir / "with_skills").iterdir():
        (trial / "config.json").write_text(json.dumps({"agent": {"name": "codex", "model_name": None}}))
        (trial / "agent" / "trajectory.json").write_text(json.dumps(_trajectory(True, agent="codex")))

    root = build_result_root(run_dir)

    plan = json.loads((root / "run_plan.json").read_text())
    entry = next(e for e in plan["entries"] if e["mode"] == "with_skills")
    record = root / entry["record_dir"]
    activity = json.loads((record / "agent_activity.json").read_text())
    usage = json.loads((record / "agent_usage.json").read_text())
    assert activity["command_count"] == 1 and activity["tool_counts"].get("Skill") == 1
    assert "agent=codex" in entry["record_dir"]
    assert (usage["input_tokens"], usage["output_tokens"], usage["cost"]) == (10, 5, 0.01)
    assert (record / "agent_last_message.txt").read_text() == "Converted and validated."


def test_repeats_map_attempts_and_give_pass_at_k(run_dir: Path):
    # Two more attempts per arm: baseline passes only attempt 2 (1 of 3), with skills 3 of 3.
    for k, start in ((2, 100), (3, 200)):
        passed = int(k == 2)
        modified = [] if passed else ["train.py"]
        rewards = {"source_unmodified": passed, "reward": passed}
        _make_trial(run_dir, "baseline", modified=modified, created=[], rewards=rewards, name=f"task__b{k}", start=start)
        _make_trial(run_dir, "with_skills", modified=[], created=["job.py"], rewards={"source_unmodified": 1, "reward": 1}, name=f"task__w{k}", start=start)
    root = build_result_root(run_dir)
    plan = json.loads((root / "run_plan.json").read_text())
    assert sorted(e["repeat_index"] for e in plan["entries"]) == [1, 1, 2, 2, 3, 3]
    assert all("/repeat=0" in e["record_dir"] for e in plan["entries"])
    # Repeat k is the arm's k-th attempt by start time.
    sources = {
        (e["mode"], e["repeat_index"]): Path(json.loads((root / e["record_dir"] / "harbor_source.json").read_text())["trial_dir"]).name
        for e in plan["entries"]
    }
    assert sources[("without_skills", 1)] == "task__abc" and sources[("with_skills", 3)] == "task__w3"

    summary = json.loads((root / "scenario_summary.json").read_text())
    by_label = summary["aggregate_results"]["by_label"]
    assert by_label["with_skills"]["pass_at_k"]["1"] == 1.0
    assert abs(by_label["without_skills"]["pass_at_k"]["1"] - 1 / 3) < 1e-6
    paired = summary["aggregate_results"]["paired_deltas"]
    # pass@3: with skills always passes; baseline passed one of three attempts.
    assert by_label["with_skills"]["pass_at_k"]["3"] == 1.0 and by_label["without_skills"]["pass_at_k"]["3"] == 1.0
    assert paired, "paired deltas with confidence intervals are expected for repeated attempts"
    assert (root / "reports" / "scenario_report.md").is_file()


def test_result_root_carries_the_guidance_and_verifier_verdicts(run_dir: Path):
    root = build_result_root(run_dir)
    assert (root / "context" / "skills" / "demo-skill" / "SKILL.md").is_file()
    assert (root / "context" / "task_prompt.md").read_text() == (run_dir / "task" / "demo-task" / "instruction.md").read_text()
    plan = json.loads((root / "run_plan.json").read_text())
    for entry in plan["entries"]:
        assert (root / entry["record_dir"] / "verifier" / "checks.json").is_file()


# ---------- agent-driven diagnostics on the result root ----------


def test_invalid_rewards_never_reach_the_rca_evidence(run_dir: Path):
    from skill_uplift.analysis.harness import rca

    trial = run_dir / "with_skills" / "task__abc"
    result = json.loads((trial / "result.json").read_text())
    (trial / "result.json").write_text(json.dumps({**result, "reward_valid": False}))
    (trial / "verifier" / "reward.json").write_text(json.dumps({"reward": 1}))  # as Harbor's verifier wrote it
    root = build_result_root(run_dir)
    by_mode = {e["mode"]: root / e["record_dir"] for e in json.loads((root / "run_plan.json").read_text())["entries"]}
    assert not (by_mode["with_skills"] / "verifier" / "reward.json").exists()
    assert (by_mode["with_skills"] / "verifier" / "checks.json").is_file()
    assert rca._verifier_reward(by_mode["with_skills"]) is None


def test_diagnostics_handle_repeated_trials_by_run_id(run_dir: Path):
    from skill_uplift import diagnostics

    for k, start in ((2, 100),):
        _make_trial(run_dir, "baseline", modified=[], created=["job.py"], rewards={"reward": 1}, name=f"task__b{k}", start=start)
        _make_trial(run_dir, "with_skills", modified=[], created=["job.py"], rewards={"reward": 1}, name=f"task__w{k}", start=start)
    root = build_result_root(run_dir)
    prompts = []

    def invoker(prompt, cwd):
        prompts.append(prompt)
        if "Write the final root-cause analysis" in prompt:
            return "### Verdict\n\nSame outcome."
        return json.dumps({"answer": "Both passed.", "evidence": [], "next_question": None, "conclusion": "Same."})

    from skill_uplift.runlock import run_lock

    with run_lock(run_dir, "test diagnostics"):  # writers of a run's report hold its lock
        outcome = diagnostics.run_root_cause_analysis(root, invoker, "fake")
    assert outcome["failed"] == []
    # Repeat 2: both arms passed, so the with_skills attempt of that repeat is investigated.
    assert any(label.endswith(":no_uplift") for label in outcome["investigated"])


def _fake_diagnose_env(monkeypatch, outcome_rca, outcome_code):
    from skill_uplift import diagnostics
    from skill_uplift.analysis.harness import rca

    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat-test-token-0123456789")
    monkeypatch.setattr(diagnostics, "ensure_investigator_image", lambda agent: "img")
    monkeypatch.setattr(rca, "resolve_invoker", lambda *a, **k: ("claude", lambda prompt, cwd: ""))
    if outcome_rca is not None:
        monkeypatch.setattr(diagnostics, "run_root_cause_analysis", lambda *a: outcome_rca)
    if outcome_code is not None:
        monkeypatch.setattr(diagnostics, "run_code_quality_evaluation", lambda *a: outcome_code)
    return diagnostics


def test_failed_diagnostics_are_reported_as_failed(run_dir: Path, monkeypatch):
    diagnostics = _fake_diagnose_env(monkeypatch, {"investigated": [], "failed": ["run_00002:tokens: boom"]}, {"evaluated": [], "failed": []})
    build_result_root(run_dir)
    with pytest.raises(SystemExit, match="Diagnostics failed"):
        diagnostics.diagnose(run_dir)
    status = json.loads((run_dir / "bench" / "diagnostics_status.json").read_text())
    assert status["status"] == "failed" and status["root_cause_analysis"]["failed"]
    assert "DIAGNOSTICS FAILED" in (run_dir / "bench" / "benchmark_insights.md").read_text()


def test_successful_diagnostics_render_final_reports_before_done(run_dir: Path, monkeypatch):
    diagnostics = _fake_diagnose_env(monkeypatch, {"investigated": [], "failed": []}, {"evaluated": [], "failed": []})
    build_result_root(run_dir)
    diagnostics.diagnose(run_dir)
    assert json.loads((run_dir / "bench" / "diagnostics_status.json").read_text())["status"] == "done"
    insights = (run_dir / "bench" / "benchmark_insights.md").read_text()
    assert "Report state: FINAL" in insights and "PRELIMINARY" not in insights


def test_diagnostics_refuse_a_linked_result_root_and_status(run_dir: Path, monkeypatch, tmp_path: Path):
    diagnostics = _fake_diagnose_env(monkeypatch, {"investigated": [], "failed": []}, {"evaluated": [], "failed": []})
    outside = tmp_path / "outside"
    outside.mkdir()
    (run_dir / "bench").symlink_to(outside, target_is_directory=True)
    with pytest.raises(SystemExit, match="symlink"):
        diagnostics.diagnose(run_dir)
    assert list(outside.iterdir()) == []
    # A link planted at the status path is replaced, never written through.
    (run_dir / "bench").unlink()
    build_result_root(run_dir)
    target = tmp_path / "target.json"
    target.write_text("keep")
    (run_dir / "bench" / "diagnostics_status.json").unlink(missing_ok=True)
    (run_dir / "bench" / "diagnostics_status.json").symlink_to(target)
    diagnostics.diagnose(run_dir)
    assert target.read_text() == "keep"
    assert not (run_dir / "bench" / "diagnostics_status.json").is_symlink()


def test_credentials_are_redacted_from_diagnostics_outputs(run_dir: Path, monkeypatch):
    from skill_uplift import diagnostics

    token = "sk-ant-oat-test-token-0123456789"
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", token)
    root = build_result_root(run_dir)
    record = Path(json.loads((root / "run_plan.json").read_text())["entries"][0]["record_dir"])
    (root / record / "rca").mkdir()
    (root / record / "rca" / "investigation_tokens.jsonl").write_text(f'{{"answer": "env has {token}"}}')
    from skill_uplift.runlock import run_lock

    with run_lock(run_dir, "test redaction"):  # diagnostics hold the run lock
        assert diagnostics.redact_credentials(root, "claude") == 1
    assert token not in (root / record / "rca" / "investigation_tokens.jsonl").read_text()


def test_staged_evidence_is_readable_by_the_container_user_but_private_on_the_host(run_dir: Path):
    import stat

    from skill_uplift.analysis.harness.rca import _remove_staged_copy, _stage_evidence_copy

    root = build_result_root(run_dir)
    staged = _stage_evidence_copy(root)
    try:
        assert stat.S_IMODE(staged.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(staged.stat().st_mode) == 0o755
        files = [p for p in staged.rglob("*") if p.is_file()]
        assert files and all(stat.S_IMODE(p.stat().st_mode) == 0o644 for p in files)
    finally:
        _remove_staged_copy(staged)
    assert not staged.parent.exists()


def test_provider_errors_never_persist_or_print_the_key(run_dir: Path, monkeypatch):
    token = "sk-ant-oat-test-token-0123456789"
    diagnostics = _fake_diagnose_env(monkeypatch, None, None)
    monkeypatch.setattr(diagnostics, "run_root_cause_analysis", lambda *a: (_ for _ in ()).throw(RuntimeError(f"401 for key {token}")))
    build_result_root(run_dir)
    with pytest.raises(SystemExit) as raised:
        diagnostics.diagnose(run_dir)
    assert token not in str(raised.value) and "[REDACTED]" in str(raised.value)
    status = (run_dir / "bench" / "diagnostics_status.json").read_text()
    assert token not in status and json.loads(status)["status"] == "failed"


def test_an_evaluation_without_usable_verdicts_or_a_failed_render_is_not_done(run_dir: Path, monkeypatch):
    from skill_uplift.analysis.harness.host import runner

    diagnostics = _fake_diagnose_env(monkeypatch, {"investigated": [], "failed": []}, {"evaluated": [], "failed": ["with_skills: the evaluator returned no usable verdicts"]})
    build_result_root(run_dir)
    with pytest.raises(SystemExit, match="no usable verdicts"):
        diagnostics.diagnose(run_dir)
    diagnostics = _fake_diagnose_env(monkeypatch, {"investigated": [], "failed": []}, {"evaluated": [], "failed": []})
    monkeypatch.setattr(runner, "write_benchmark_reports", lambda root, **k: {"metrics": 1})
    with pytest.raises(SystemExit, match="report rendering failed"):
        diagnostics.diagnose(run_dir)
    assert json.loads((run_dir / "bench" / "diagnostics_status.json").read_text())["status"] == "failed"


def test_no_usable_verdicts_counts_as_a_failed_evaluation(run_dir: Path, monkeypatch):
    from skill_uplift import diagnostics
    from skill_uplift.analysis.harness import code_eval
    from skill_uplift.analysis.harness.sdks import report_registry

    root = build_result_root(run_dir)

    class Plugin:
        def code_quality_criteria(self, run):
            return [{"key": "k", "label": "K"}]

    monkeypatch.setattr(report_registry, "resolve_from_result_root", lambda root: Plugin())
    monkeypatch.setattr(code_eval, "evaluate_code_quality", lambda *a, **k: None)
    outcome = diagnostics.run_code_quality_evaluation(root, lambda p, c: "", "fake")
    assert outcome["failed"] and all("no usable verdicts" in f for f in outcome["failed"])


def test_rca_output_is_never_written_through_a_link(tmp_path: Path):
    from skill_uplift.analysis.harness import rca

    mode_dir = tmp_path / "mode"
    mode_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (mode_dir / "rca").symlink_to(outside, target_is_directory=True)
    with pytest.raises(RuntimeError, match="symlink"):
        rca._rca_dir(mode_dir)
    (mode_dir / "rca").unlink()
    target = tmp_path / "target.md"
    target.write_text("keep")
    link = rca._rca_dir(mode_dir) / "rca_report_tokens.md"
    link.symlink_to(target)
    rca._drop_link(link).write_text("new")
    assert target.read_text() == "keep" and not link.is_symlink()


def test_every_attempt_is_evaluated_and_later_attempts_are_listed_in_the_report(run_dir: Path, monkeypatch):
    from skill_uplift import diagnostics
    from skill_uplift.analysis.harness import code_eval
    from skill_uplift.analysis.harness.sdks import report_registry

    _make_trial(run_dir, "baseline", modified=[], created=["job.py"], rewards={"reward": 1}, name="task__b2", start=100)
    _make_trial(run_dir, "with_skills", modified=[], created=["job.py"], rewards={"reward": 1}, name="task__w2", start=100)
    root = build_result_root(run_dir)

    class Plugin:
        def code_quality_criteria(self, run):
            return [{"key": "k", "label": "K"}]

    evaluated = []

    def fake_evaluate(result_root, mode, invoker, criteria, *, agent_name, task, mode_dir):
        evaluated.append(mode_dir.relative_to(result_root).as_posix())
        out = mode_dir / "code_quality_assessment.json"
        out.write_text(json.dumps({"agent": agent_name, "assessments": {"k": {"verdict": "met", "evidence": ""}}}))
        return out

    monkeypatch.setattr(report_registry, "resolve_from_result_root", lambda root: Plugin())
    monkeypatch.setattr(code_eval, "evaluate_code_quality", fake_evaluate)
    from skill_uplift.analysis.harness.host.runner import write_benchmark_reports
    from skill_uplift.runlock import run_lock

    with run_lock(run_dir, "test diagnostics"):  # writers of a run's report hold its lock
        outcome = diagnostics.run_code_quality_evaluation(root, lambda p, c: "", "fake")
    plan = json.loads((root / "run_plan.json").read_text())["entries"]
    assert outcome["failed"] == [] and sorted(evaluated) == sorted(e["record_dir"] for e in plan)
    monkeypatch.undo()  # the real report plugin renders the rebuilt report

    later = next(e for e in plan if e["mode"] == "with_skills" and e.get("repeat_index") == 2)
    (root / later["record_dir"] / "rca").mkdir()
    (root / later["record_dir"] / "rca" / "rca_report_no_uplift.md").write_text("**x**\n\n### Verdict\n\nSame outcome both ways.\n")
    with run_lock(run_dir, "test render"):
        write_benchmark_reports(root)  # the insights renderer itself lists later attempts
    insights = (root / "benchmark_insights.md").read_text()
    assert "## Diagnostics for other attempts" in insights
    assert "with_skills, attempt 2" in insights and "rca_report_no_uplift.md" in insights
    assert "Same outcome both ways." in insights and "met: 1" in insights


def test_rebuilding_the_report_clears_diagnostics(run_dir: Path):
    root = build_result_root(run_dir)
    record = Path(json.loads((root / "run_plan.json").read_text())["entries"][0]["record_dir"])
    (root / record / "rca").mkdir()
    (root / record / "rca" / "rca_report_tokens.md").write_text("old")
    (root / "diagnostics_status.json").write_text('{"status": "done"}')
    build_result_root(run_dir)
    assert not (root / record / "rca").exists() and not (root / "diagnostics_status.json").exists()


def test_the_attempts_list_reads_only_inside_bench(run_dir: Path, tmp_path: Path):
    from skill_uplift import diagnostics

    root = build_result_root(run_dir)
    outside = tmp_path / "outside"
    (outside / "rca").mkdir(parents=True)
    (outside / "rca" / "rca_report_tokens.md").write_text("### Verdict\n\nSECRET-OUTSIDE\n")
    plan = json.loads((root / "run_plan.json").read_text())
    plan["entries"].append({"mode": "with_skills", "run_id": "run_x", "record_dir": str(outside)})
    plan["entries"].append({"mode": "with_skills", "run_id": "run_y", "record_dir": "../outside"})
    (root / "linked").symlink_to(outside, target_is_directory=True)
    plan["entries"].append({"mode": "with_skills", "run_id": "run_z", "record_dir": "linked"})
    (root / "run_plan.json").write_text(json.dumps(plan))
    assert "SECRET-OUTSIDE" not in diagnostics.attempt_diagnostics_section(root)


def test_investigator_startup_failure_is_recorded_as_failed(run_dir: Path, monkeypatch):
    from skill_uplift.analysis.harness import rca

    diagnostics = _fake_diagnose_env(monkeypatch, {"investigated": [], "failed": []}, {"evaluated": [], "failed": []})

    def no_image(*a, **k):
        raise SystemExit("--sandbox docker requested but no built image for 'claude' was found")

    monkeypatch.setattr(rca, "resolve_invoker", no_image)
    build_result_root(run_dir)
    with pytest.raises(SystemExit, match="no built image"):
        diagnostics.diagnose(run_dir)
    assert json.loads((run_dir / "bench" / "diagnostics_status.json").read_text())["status"] == "failed"


def test_partial_assessments_fail_and_are_retried(run_dir: Path, monkeypatch):
    from skill_uplift import diagnostics
    from skill_uplift.analysis.harness import code_eval
    from skill_uplift.analysis.harness.sdks import report_registry

    root = build_result_root(run_dir)

    class Plugin:
        def code_quality_criteria(self, run):
            return [{"key": "a", "label": "A"}, {"key": "b", "label": "B"}]

    calls = []

    def partial(result_root, mode, invoker, criteria, *, agent_name, task, mode_dir):
        calls.append(mode_dir)
        out = mode_dir / "code_quality_assessment.json"
        out.write_text(json.dumps({"assessments": {"a": {"verdict": "met"}}}))  # b missing
        return out

    monkeypatch.setattr(report_registry, "resolve_from_result_root", lambda root: Plugin())
    monkeypatch.setattr(code_eval, "evaluate_code_quality", partial)
    first = diagnostics.run_code_quality_evaluation(root, lambda p, c: "", "fake")
    assert first["failed"] and all("only some of the 2 criteria" in f for f in first["failed"])
    assert not any((d / "code_quality_assessment.json").exists() for d in calls)
    diagnostics.run_code_quality_evaluation(root, lambda p, c: "", "fake")
    assert len(calls) == 2 * len(first["failed"])  # retried, not skipped


def test_any_harbor_agent_with_a_trajectory_gets_the_full_report(run_dir: Path):
    for arm in ("baseline", "with_skills"):
        for trial in (run_dir / arm).iterdir():
            (trial / "config.json").write_text(json.dumps({"agent": {"name": "opencode", "model_name": None}}))
            trajectory = _trajectory(arm == "with_skills", agent="opencode")
            # opencode names its shell tool "bash".
            trajectory["steps"][1]["tool_calls"][0]["function_name"] = "bash"
            (trial / "agent" / "trajectory.json").write_text(json.dumps(trajectory))
    assert has_agent_events(run_dir)

    root = build_result_root(run_dir)

    plan = json.loads((root / "run_plan.json").read_text())
    entry = next(e for e in plan["entries"] if e["mode"] == "with_skills")
    assert "agent=opencode" in entry["record_dir"]
    activity = json.loads((root / entry["record_dir"] / "agent_activity.json").read_text())
    assert activity["command_count"] == 1
    assert (root / "benchmark_insights.md").is_file()


def test_runs_without_trajectories_get_the_summary_only(run_dir: Path):
    for trial in (*(run_dir / "baseline").iterdir(), *(run_dir / "with_skills").iterdir()):
        (trial / "agent" / "trajectory.json").unlink()
        (trial / "config.json").write_text(json.dumps({"agent": {"name": "oracle"}}))

    assert not has_agent_events(run_dir)


def test_a_malformed_trial_artifact_does_not_abort_the_rebuild(run_dir: Path):
    trial = next((run_dir / "with_skills").iterdir())
    trajectory = json.loads((trial / "agent" / "trajectory.json").read_text())
    trajectory["steps"].insert(1, None)
    (trial / "agent" / "trajectory.json").write_text(json.dumps(trajectory))
    (trial / "trajectory_ext.json").write_text(json.dumps({"schema_version": 2, "tool_calls": []}))

    root = build_result_root(run_dir)

    assert (root / "benchmark_insights.md").is_file()


@pytest.mark.parametrize("agent", ["opencode", "hermes", "openclaw"])
def test_a_generic_agent_builds_and_replays_in_a_fresh_process(run_dir: Path, agent: str):
    import subprocess
    import sys

    for arm in ("baseline", "with_skills"):
        for trial in (run_dir / arm).iterdir():
            (trial / "config.json").write_text(json.dumps({"agent": {"name": agent, "model_name": None}}))
            (trial / "agent" / "trajectory.json").write_text(json.dumps(_trajectory(arm == "with_skills", agent=agent)))
    root = build_result_root(run_dir)

    # Replay in a new interpreter: nothing registered in this process carries over.
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from skill_uplift.runlock import run_lock\n"
        "from skill_uplift.analysis.harness.host.runner import replay_result_root\n"
        "with run_lock(Path(sys.argv[1]), 'replay test'):\n"
        "    replay_result_root(Path(sys.argv[2]))\n"
    )
    done = subprocess.run([sys.executable, "-c", script, str(run_dir), str(root)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    plan = json.loads((root / "run_plan.json").read_text())
    assert {e["agent"] for e in plan["entries"]} == {agent}


def test_a_read_only_trial_still_gets_the_full_report(run_dir: Path):
    trial = next((run_dir / "with_skills").iterdir())
    stream = [{"type": "result", "subtype": "success", "total_cost_usd": 0.61, "duration_api_ms": 9000,
               "usage": {"input_tokens": 3, "output_tokens": 4}, "result": "Converted and validated.", "written_at": _ts(31)}]
    (trial / "agent" / "claude-code.txt").write_text("\n".join(json.dumps(e) for e in stream) + "\n")
    trial.chmod(0o555)
    try:
        root = build_result_root(run_dir)
    finally:
        trial.chmod(0o755)

    assert (root / "benchmark_insights.md").is_file()
    assert not (trial / "trajectory_ext.json").exists()
    entry = next(e for e in json.loads((root / "run_plan.json").read_text())["entries"] if e["mode"] == "with_skills")
    assert json.loads((root / entry["record_dir"] / "agent_usage.json").read_text())["cost"] == 0.61


def test_an_unreadable_extension_does_not_stop_the_rebuild(run_dir: Path):
    trial = next((run_dir / "with_skills").iterdir())
    extension = trial / "trajectory_ext.json"
    extension.write_text(json.dumps({"schema_version": 2}))
    extension.chmod(0o000)
    try:
        root = build_result_root(run_dir)
    finally:
        extension.chmod(0o644)

    assert (root / "benchmark_insights.md").is_file()


def test_an_unreadable_trajectory_does_not_stop_the_rebuild(run_dir: Path):
    trial = next((run_dir / "with_skills").iterdir())
    trajectory = trial / "agent" / "trajectory.json"
    trajectory.chmod(0o000)
    try:
        root = build_result_root(run_dir)
    finally:
        trajectory.chmod(0o644)

    assert (root / "benchmark_insights.md").is_file()
