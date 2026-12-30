"""All Trials section: same pass definition and averaging as the short report."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from skill_uplift import loaders, plugins, scoring, trial_report
from skill_uplift.loaders.harbor import TrialEvidence


def _trial(name, arm, reward, exception=None, seconds=None):
    return TrialEvidence(
        trial=name, arm=arm, rewards={"reward": reward}, reward_valid=True, exception=exception, agent_seconds=seconds,
        task="t", agent="codex", agent_version="1", model="m", skills=[], total_seconds=None, input_tokens=None,
        cache_tokens=None, output_tokens=None, cost_usd=None,
    )


def test_passes_follow_the_verifier_and_averages_skip_unrecorded(tmp_path, monkeypatch):
    trials = [
        _trial("t1", "with_skills", 1, exception="AgentTimeoutError", seconds=None),
        _trial("t2", "with_skills", 1, seconds=100.0),
    ]
    score = lambda t: SimpleNamespace(  # noqa: E731
        trial=t.trial, arm=t.arm, outcome=1.0 if t.trial == "t2" else None, outcome_reason="", parts={}, graded={}, skill_quality=None, overall=None,
        process={}, source_modified=False,
    )
    monkeypatch.setattr(loaders.harbor, "load_run", lambda _: trials)
    monkeypatch.setattr(plugins, "load_plugin", lambda _: SimpleNamespace(label=str))
    monkeypatch.setattr(scoring, "score_run", lambda ts, _: {"trials": [score(t) for t in ts]})
    data = trial_report.collect(tmp_path)
    arm = data["arms"]["with_skills"]
    assert arm["passed"] == 2  # verifier reward 1 passes, as in report.md
    # One n/a outcome: the arm averages the measured trial and counts it, as in report.md.
    assert arm["outcome"] == 1.0 and arm["outcome_measured"] == 1
    assert "1.00 (1 of 2 measured)" in trial_report.markdown(data)
    assert arm["seconds"] == 100.0  # the unrecorded trial is skipped, not n/a for the arm
    timed_out = next(r for r in data["trials"] if r["trial"] == "t1")
    assert any("AgentTimeoutError" in w for w in timed_out["why"])


@pytest.mark.parametrize("settings,required", [({}, False), ({"require_source_unmodified": False}, False),
                                              ({"require_source_unmodified": True}, True), (None, True)])
def test_failed_checks_respect_source_policy_and_keep_edit_notes(tmp_path, monkeypatch, settings, required):
    trial = replace(_trial("t1", "with_skills", 0), rewards={"reward": 0, "source_unmodified": 0,
                                                          "simulation_completed": 0})
    score = scoring.TrialScore(trial="t1", arm="with_skills", outcome=0, source_modified=True,
                               graded={"source_edits": {"files": ["source/train.py"]}})
    monkeypatch.setattr(loaders.harbor, "load_run", lambda _: [trial])
    monkeypatch.setattr(scoring, "score_run", lambda *_: {"trials": [score]})
    (tmp_path / "sdk.lock.json").write_text('{"sdk": "nvflare"}')
    if settings is not None:
        config = tmp_path / "task" / "t" / "tests" / "task_checks.json"
        config.parent.mkdir(parents=True)
        config.write_text(json.dumps(settings))
    row = trial_report.collect(tmp_path)["trials"][0]
    assert "Simulation completed" in row["failed_checks"]
    assert ("Source unmodified" in row["failed_checks"]) is required
    assert any("lowers the overall score" in w for w in row["why"]) is not required
    assert any("source/train.py" in w for w in row["why"])
