"""Graded outcome and overall scores."""

from skill_uplift import scoring
from skill_uplift.loaders.harbor import TrialEvidence


def _graded(privacy=1, gate=1, layout=1.0, model=None):
    parts = {
        "correct_statistics": {"score": 1, "weight": 0.6},
        "privacy": {"score": privacy, "weight": 0.4, "reason": "" if privacy else "no privacy filter"},
    }
    if model is not None:
        parts["model_quality"] = model
    return {"gates": {"job_generated": gate, "stats_correct": 1}, "parts": parts, "layout": {"score": layout, "reason": ""}}


def _trial(arm, graded, seconds=100, tokens=1000, name=None):
    return TrialEvidence(
        arm=arm, task="t", trial=name or arm, agent="codex", agent_version=None, model=None, skills=(),
        rewards={"reward": int(bool(graded["gates"]["job_generated"]))}, reward_valid=True, agent_seconds=seconds,
        total_seconds=None, input_tokens=tokens, cache_tokens=None, output_tokens=0, cost_usd=None, exception=None,
        checks={"graded": graded},
    )


def test_missing_privacy_costs_its_weight():
    assert scoring.outcome(_trial("baseline", _graded(privacy=0))).outcome == 0.6
    assert scoring.outcome(_trial("with_skills", _graded())).outcome == 1.0


def test_failed_gate_scores_zero_and_earns_no_time_or_tokens():
    run = scoring.score_run([_trial("baseline", _graded(gate=0), seconds=10), _trial("with_skills", _graded(), 200)])
    base, skill = run["trials"]
    assert base.outcome == 0 and base.overall_parts["time"]["score"] == 0
    # The failed trial was faster but never sets the benchmark.
    assert skill.overall_parts["time"]["score"] == 1.0


def test_time_and_tokens_are_relative_to_best_qualifying_trial():
    run = scoring.score_run([_trial("baseline", _graded(), 200, 2000), _trial("with_skills", _graded(), 100, 1000)])
    base = run["trials"][0]
    assert base.overall_parts["time"]["score"] == 0.5 and base.overall_parts["tokens"]["score"] == 0.5


def test_required_part_without_score_is_na_not_rescaled():
    unmeasured = {"score": None, "weight": 0.7, "reason": "no oracle reference"}
    s = scoring.outcome(_trial("baseline", _graded(model=unmeasured)))
    assert s.outcome is None and "no oracle reference" in s.outcome_reason


def test_part_that_does_not_apply_is_dropped_and_rescaled():
    dropped = {"applies": False, "weight": 0.7}
    s = scoring.outcome(_trial("baseline", _graded(privacy=0, model=dropped)))
    assert s.outcome == 0.6 and "model_quality" in s.dropped


def test_framework_subclass_is_counted(tmp_path):
    code = "from nvflare.apis.impl.controller import Controller\nclass Mine(Controller):\n    pass\n"
    metrics = scoring.code_metrics([("ctl.py", code)])
    assert metrics["framework_subclasses"] == ["ctl.py:2 Mine(Controller)"] and metrics["python_lines"] == 3


def test_project_edits_are_a_note_not_a_score_change():
    edited = _graded(privacy=0)
    edited["source_edits"] = {"files": ["source/train.py"], "reason": "modified project files"}
    s = scoring.outcome(_trial("with_skills", edited))
    assert s.outcome == 0.6 and s.source_modified and any("source modified" in r for r in s.reasons)


def test_legacy_source_gate_failure_needs_a_rerun():
    legacy = _graded()
    legacy["gates"]["source_unmodified"] = 0
    s = scoring.outcome(_trial("baseline", legacy))
    assert s.outcome is None and "re-run needed" in s.outcome_reason


def test_without_graded_evidence_outcome_is_na():
    from dataclasses import replace

    s = scoring.outcome(replace(_trial("baseline", _graded()), checks={}))
    assert s.outcome is None and "no graded parts" in s.outcome_reason


def test_incomplete_review_falls_back_to_metrics(tmp_path, monkeypatch):
    trial = _trial("baseline", _graded())
    (tmp_path / scoring.CODE_REVIEW_FILE).write_text('{"trials": {"baseline": {"score": null}}}')
    monkeypatch.setattr(scoring, "created_files", lambda t: [("x.py", "a = 1\n")])
    run = scoring.score_run([trial], tmp_path)
    part = run["trials"][0].overall_parts["code_quality"]
    assert part["source"] == "metrics" and part["score"] is not None


def test_evidence_links_are_never_followed(tmp_path):
    from dataclasses import replace

    secret = tmp_path / "secret.py"
    secret.write_text("TOKEN = 'host secret'\n")
    workspace = tmp_path / "trial" / "verifier" / "evidence" / "workspace"
    (workspace / "source").mkdir(parents=True)
    (workspace / "source" / "job.py").write_text("x = 1\n")
    (workspace / "source" / "leak.py").symlink_to(secret)
    (workspace / "linked").symlink_to(tmp_path)  # a linked ancestor folder
    t = replace(
        _trial("baseline", _graded()),
        trial_dir=tmp_path / "trial",
        checks={"workspace_delta": {"created": ["source/job.py", "source/leak.py", "linked/secret.py", "../secret.py"]}},
    )
    assert scoring.created_files(t) == [("source/job.py", "x = 1\n")]


def test_fifo_in_evidence_does_not_hang(tmp_path):
    import os

    fifo = tmp_path / "pipe.py"
    os.mkfifo(fifo)
    assert scoring._read_no_follow(fifo, 1000) is None


def test_declared_model_quality_accepts_only_the_host_result():
    graded = _graded(model={"score": 1.0, "weight": 0.7})  # a trial-written score
    assert scoring.outcome(_trial("baseline", graded), None, quality_declared=True).outcome is None
    host = scoring.outcome(_trial("baseline", graded), {"score": 0.5, "reason": "auroc low"}, quality_declared=True)
    assert host.outcome == round((0.6 + 0.4 + 0.35) / 1.7, 3)

def test_review_output_replaces_a_planted_link(tmp_path, monkeypatch):
    from skill_uplift import code_review

    run = tmp_path / "run"
    run.mkdir()
    target = tmp_path / "victim.txt"
    target.write_text("keep")
    (run / scoring.CODE_REVIEW_FILE).symlink_to(target)
    trial = _trial("baseline", _graded())
    monkeypatch.setattr(code_review, "load_run", lambda _: [trial])
    monkeypatch.setattr(code_review, "created_files", lambda t: [("job.py", "x = 1\n")])
    monkeypatch.setattr(code_review, "_task_prompt", lambda _: "task")

    monkeypatch.setattr(code_review.judges, "ask", lambda *a, **k: '{"S1": {"summary": "ok"}}')
    out = code_review.review_run(run, "claude", seed=1)
    assert target.read_text() == "keep" and not out.is_symlink()


def test_loader_rejects_linked_and_oversized_checks(tmp_path, monkeypatch):
    import json as _json

    from skill_uplift.loaders import harbor

    trial = tmp_path / "baseline" / "t1"
    (trial / "verifier").mkdir(parents=True)
    (trial / "result.json").write_text(_json.dumps({"trial_name": "t1", "verifier_result": {"rewards": {"reward": 1}}}))
    secret = tmp_path / "secret.json"
    secret.write_text('{"graded": {"stolen": true}}')
    (trial / "verifier" / "checks.json").symlink_to(secret)
    assert harbor.load_run(tmp_path)[0].checks == {}
    (trial / "verifier" / "checks.json").unlink()
    (trial / "verifier" / "checks.json").write_text('{"a": "' + "x" * 100 + '"}')
    monkeypatch.setattr(harbor, "MAX_JSON_BYTES", 50)
    assert harbor.read_json_in(trial, "verifier/checks.json", 50) is None


def test_host_spec_fixes_weights_and_parts_whatever_the_trial_writes():
    import importlib.util

    from skill_uplift.sdk import SDKS_DIR

    loaded = importlib.util.spec_from_file_location("nvflare_plugin", SDKS_DIR / "nvflare" / "plugin.py")
    plugin = importlib.util.module_from_spec(loaded)
    loaded.loader.exec_module(plugin)
    spec = plugin.graded_spec("train", {"model_quality": "ames"})
    forged = {
        "gates": {"job_generated": 1, "simulation_completed": 1},
        "parts": {
            "model_quality": {"score": 1.0, "weight": 0.001},  # trial claims a perfect model, tiny weight
            "best_model_selection": {"score": 1.0, "weight": 100, "applies": True},
            "bonus": {"score": 1.0, "weight": 50},
        },
    }
    s = scoring.outcome(_trial_with(forged), {"score": 0.2}, True, spec)
    assert s.outcome == 0.2  # host model score at the spec's weight; selection does not apply; bonus ignored


def _trial_with(graded, rewards=None):
    from dataclasses import replace

    rewards = rewards if rewards is not None else {
        "reward": 1, "job_generated": 1, "simulation_completed": 1, "input_data_unchanged": 1,
    }
    return replace(_trial("baseline", _graded()), checks={"graded": graded}, rewards=rewards)


def _train_spec():
    import importlib.util

    from skill_uplift.sdk import SDKS_DIR

    loaded = importlib.util.spec_from_file_location("nvflare_plugin", SDKS_DIR / "nvflare" / "plugin.py")
    plugin = importlib.util.module_from_spec(loaded)
    loaded.loader.exec_module(plugin)
    return plugin.graded_spec("train", {"model_quality": "ames"})


def test_gates_come_from_harbor_rewards_not_checks():
    graded = {"gates": {"job_generated": 1, "simulation_completed": 1}, "parts": {}}
    failed = _trial_with(graded, {"reward": 0, "job_generated": 1, "simulation_completed": 0})
    s = scoring.outcome(failed, {"score": 1.0}, True, _train_spec())
    assert s.outcome == 0 and not s.gates_passed and "simulation_completed" in s.outcome_reason


def test_host_training_spec_requires_recorded_input_integrity():
    # The task spec must reject both a failed check and older results with no check,
    # even if the trial's graded evidence omits the gate and claims perfect quality.
    graded = {"gates": {"job_generated": 1, "simulation_completed": 1}, "parts": {}}
    for integrity in (0, None):
        rewards = {"reward": 0, "job_generated": 1, "simulation_completed": 1}
        if integrity is not None:
            rewards["input_data_unchanged"] = integrity
        score = scoring.outcome(_trial_with(graded, rewards), {"score": 1.0}, True, _train_spec())
        assert score.outcome == 0 and not score.gates_passed
        assert "input_data_unchanged" in score.outcome_reason


def test_overall_uses_the_clamped_layout(tmp_path):
    graded = {"gates": {}, "parts": {}, "layout": {"score": 50.0}}
    s = scoring.outcome(_trial_with(graded), {"score": 1.0}, True, _train_spec())
    assert s.graded["layout"]["score"] == 1.0


def test_task_prompt_is_not_read_through_a_link(tmp_path):
    from skill_uplift import code_review

    secret = tmp_path / "secret.md"
    secret.write_text("host secret")
    run = tmp_path / "run"
    (run / "task" / "t").mkdir(parents=True)
    (run / "task" / "t" / "instruction.md").symlink_to(secret)
    assert code_review._task_prompt(run) == "(task prompt unavailable)"
    (run / "task" / "t" / "instruction.md").unlink()
    (run / "task" / "t" / "instruction.md").write_text("Convert the project")
    assert code_review._task_prompt(run) == "Convert the project"


def test_commands_and_retries_make_skill_quality(tmp_path, monkeypatch):
    counts = {
        "baseline": {"commands": 60, "failed_commands": 3, "job_runs": 2, "retries": 4},
        "with_skills": {"commands": 30, "failed_commands": 0, "job_runs": 1, "retries": 0},
    }
    monkeypatch.setattr(scoring, "process_counts", lambda _: counts)
    run = scoring.score_run([_trial("baseline", _graded()), _trial("with_skills", _graded())], tmp_path)
    base, skill = run["trials"]
    # Same right result and speed; the baseline took twice the commands and four retries.
    assert base.outcome == skill.outcome == 1.0
    # Retries only deduct: none scores 1, four cost 0.1 each.
    assert base.overall_parts["commands"]["score"] == 0.5 and base.overall_parts["retries"]["score"] == 0.6
    assert skill.overall_parts["retries"]["score"] == 1.0
    assert skill.skill_quality == 1.0 and base.skill_quality == round((0.1 + 0.1 + 0.08 * 0.5 + 0.08 * 0.6) / 0.36, 3)
    assert base.process == counts["baseline"]


def test_without_engine_records_commands_and_retries_are_dropped():
    run = scoring.score_run([_trial("baseline", _graded()), _trial("with_skills", _graded())])
    base = run["trials"][0]
    assert base.overall_parts["retries"]["applies"] is False and base.skill_quality == 1.0


def test_process_counts_use_the_engine_records(tmp_path):
    import json

    record = tmp_path / "bench" / "records" / "mode=with_skills"
    record.mkdir(parents=True)
    (record / "harbor_source.json").write_text(json.dumps({"trial_dir": "/x/with_skills/t__abc"}))
    (record / "run_summary.json").write_text(json.dumps({"command_count": 7}))
    (record / "agent_events.jsonl").write_text(json.dumps({"event_type": "assistant", "message": {"content": [
        {"type": "tool_use", "name": "Bash", "input": {"command": "ls"}}]}}))  # a readable trace
    assert scoring.process_counts(tmp_path) == {
        "t__abc": {"commands": 7, "failed_commands": 0, "job_runs": 0, "retries": 0}
    }


def test_source_edits_cost_a_small_overall_part_not_the_outcome():
    clean, edited = _graded(), _graded()
    clean["source_edits"] = {"files": []}
    edited["source_edits"] = {"files": ["source/train.py"]}
    run = scoring.score_run([_trial("baseline", edited), _trial("with_skills", clean)])
    base, skill = run["trials"]
    assert base.outcome == skill.outcome == 1.0
    assert base.overall_parts["source_unmodified"]["score"] == 0 and skill.overall_parts["source_unmodified"]["score"] == 1
    # Only the small part differs (rescaled here, as commands and retries are not recorded).
    assert 0 < skill.overall - base.overall < 0.03


def test_help_and_export_commands_are_not_job_retries():
    from skill_uplift.analysis.harness.sdks.nvflare import _logic

    assert _logic.is_job_run_command("python job.py")
    assert not _logic.is_job_run_command("python job.py --help")
    assert not _logic.is_job_run_command("python job.py --export --export-dir /tmp/x")


def test_failed_gate_still_records_the_source_edit():
    edited = _graded(gate=0)
    edited["source_edits"] = {"files": ["source/train.py"]}
    s = scoring.outcome(_trial("baseline", edited))
    assert s.outcome == 0 and s.source_modified


def test_a_failed_job_run_and_its_rerun_count_one_retry(tmp_path, monkeypatch):
    import json

    from skill_uplift.analysis.harness.reports import _events
    from skill_uplift.analysis.harness.sdks.nvflare import _logic

    job_fail = {"command": "python job.py", "exit_code": 1}
    job_ok = {"command": "python job.py", "exit_code": 0}
    other_fail = {"command": "pip install foo", "exit_code": 1}
    monkeypatch.setattr(_events, "agent_command_events", lambda run: [job_fail, other_fail, job_ok])
    monkeypatch.setattr(_logic, "command_failure_events", lambda run: [job_fail, other_fail])
    (tmp_path / "run_summary.json").write_text(json.dumps({"command_count": 3}))
    (tmp_path / "agent_events.jsonl").write_text(json.dumps({"event_type": "assistant", "message": {"content": [
        {"type": "tool_use", "name": "Bash", "input": {"command": "ls"}}]}}))  # a readable trace
    counts = scoring._process(tmp_path)
    # The failed job run is counted once, by its rerun; the failed install is one more.
    assert counts == {"commands": 3, "failed_commands": 2, "job_runs": 2, "retries": 2}


def test_direct_simulator_runs_count_as_job_runs():
    from skill_uplift.analysis.harness.sdks.nvflare import _logic

    assert _logic.is_job_run_command("nvflare simulator /tmp/job -w /tmp/ws -n 2 -t 2")
    assert _logic.is_job_run_command("python -m nvflare.cli simulator jobs/stats -n 3")
    assert not _logic.is_job_run_command("nvflare simulator --help")


def test_a_script_whose_output_shows_a_simulator_run_is_a_job_run():
    from skill_uplift.analysis.harness.sdks.nvflare import _logic

    output = "INFO - End the Simulator run.\n"
    assert _logic.is_job_run_command("python -B run_federated_statistics.py", output)
    assert not _logic.is_job_run_command("python -B run_federated_statistics.py --help", "usage: ...")
    assert not _logic.is_job_run_command("python - <<'PY'\nprint(1)\nPY", output)  # inline check script


def test_partial_engine_records_drop_commands_and_retries_for_every_trial(tmp_path, monkeypatch):
    counts = {"baseline": {"commands": 10, "failed_commands": 0, "job_runs": 1, "retries": 0}}  # with_skills missing
    monkeypatch.setattr(scoring, "process_counts", lambda _: counts)
    run = scoring.score_run([_trial("baseline", _graded()), _trial("with_skills", _graded())], tmp_path)
    for s in run["trials"]:
        assert s.overall_parts["commands"]["applies"] is False and s.overall_parts["retries"]["applies"] is False
        assert "incomplete" in s.overall_parts["commands"]["reason"]


def test_an_inspection_script_printing_a_simulate_job_path_is_not_a_job_run():
    from skill_uplift.analysis.harness.sdks.nvflare import _logic

    assert not _logic.is_job_run_command("python show_results.py", "/tmp/x/server/simulate_job/statistics.json\n")


def test_unmeasurable_model_leaves_the_outcome_unmeasured_with_the_reason():
    # evaluate.py exit 4 (a vocabulary fixed in code and never saved): model
    # quality stays required, so the outcome is n/a (never 0, never 1) with the cause.
    na = {"score": None, "reason": "model not measurable: the job saved no vocab.json"}
    s = scoring.outcome(_trial_with({"gates": {"job_generated": 1, "simulation_completed": 1}, "parts": {}}), na, True, _train_spec())
    assert s.outcome is None
    assert "model not measurable" in s.outcome_reason


def test_arm_means_cover_measured_trials_and_say_how_many():
    from skill_uplift.report import graded_means, measured_mean

    def ts(trial, arm, outcome):
        return scoring.TrialScore(trial=trial, arm=arm, outcome=outcome, overall=outcome, skill_quality=1.0,
                                  process={"commands": 1, "retries": 0})

    trials = [ts("a", "with_skills", 0.8), ts("b", "with_skills", 1.0), ts("c", "with_skills", None),
              ts("d", "baseline", None)]
    m = graded_means({"trials": trials})
    assert m[("with_skills", "outcome")] == 0.9 and m[("with_skills", "outcome_measured")] == 2
    assert measured_mean(m, "with_skills", "outcome", 3) == "0.90 (2 of 3 measured)"
    assert measured_mean(m, "with_skills", "skill_quality", 3) == "1.00"
    # No measured trial: the arm stays n/a.
    assert m[("baseline", "outcome")] is None and measured_mean(m, "baseline", "outcome", 1) == "n/a"


def test_one_unreadable_trial_drops_commands_and_retries_for_every_trial(tmp_path, monkeypatch):
    counts = {
        "baseline": {"commands": None, "failed_commands": None, "job_runs": None, "retries": None, "unreadable": 0.9},
        "with_skills": {"commands": 30, "failed_commands": 0, "job_runs": 1, "retries": 0},
    }
    monkeypatch.setattr(scoring, "process_counts", lambda _: counts)
    run = scoring.score_run([_trial("baseline", _graded()), _trial("with_skills", _graded())], tmp_path)
    for s in run["trials"]:  # one scale for both arms: neither is scored on commands or retries
        assert s.overall_parts["commands"]["applies"] is False and s.overall_parts["retries"]["applies"] is False
        assert "could not be read" in s.overall_parts["commands"]["reason"]


def test_unreadable_trial_keeps_its_reason_when_the_stored_count_is_missing(tmp_path):
    import json

    (tmp_path / "run_summary.json").write_text(json.dumps({"command_count": None}))
    (tmp_path / "agent_events.jsonl").write_text("\n".join(json.dumps({
        "event_type": "assistant",
        "message": {"content": [{"type": "tool_use", "name": "exec", "input": {"input": 'await eval(load("cmd"))(`ls`)'}}]}}) for _ in range(4)))
    assert scoring._process(tmp_path)["unreadable"] == 1.0


def test_a_missing_or_empty_trace_is_not_scored_as_zero_commands(tmp_path):
    import json

    (tmp_path / "run_summary.json").write_text(json.dumps({"command_count": 0}))
    assert scoring._process(tmp_path)["unreadable"] == 1.0  # no events file
    (tmp_path / "agent_events.jsonl").write_text("")
    assert scoring._process(tmp_path)["unreadable"] == 1.0  # empty trace
