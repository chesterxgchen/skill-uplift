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
    code = tmp_path / "ctl.py"
    code.write_text("from nvflare.apis.impl.controller import Controller\nclass Mine(Controller):\n    pass\n")
    metrics = scoring.code_metrics([code])
    assert metrics["framework_subclasses"] == ["ctl.py:2 Mine(Controller)"] and metrics["python_lines"] == 3


def test_project_edits_are_a_deduction_not_a_gate():
    docs = _graded()
    docs["source_edits"] = {"penalty": 0.1, "files": ["source/README.md"], "reason": "changed project documentation"}
    code = _graded(privacy=0)
    code["source_edits"] = {"penalty": 0.3, "files": ["source/train.py"], "reason": "changed project code"}
    assert scoring.outcome(_trial("baseline", docs)).outcome == 0.9
    assert scoring.outcome(_trial("baseline", code)).outcome == 0.42


def test_legacy_source_gate_failure_needs_a_rerun():
    legacy = _graded()
    legacy["gates"]["source_unmodified"] = 0
    s = scoring.outcome(_trial("baseline", legacy))
    assert s.outcome is None and "re-run needed" in s.outcome_reason
