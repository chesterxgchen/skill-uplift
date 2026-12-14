import json
from types import SimpleNamespace

from skill_uplift import issues


def _trial(name, rewards, checks=None, exception=None):
    return SimpleNamespace(arm="with_skills", trial=name, exception=exception, valid_rewards=rewards,
                           checks=checks or {})


def _tasks(tmp_path, monkeypatch, trials, opened=None, suggestions=None):
    run = tmp_path / "run1"
    run.mkdir()
    (run / "sdk.lock.json").write_text(json.dumps({"sdk": "nvflare"}))
    monkeypatch.setattr("skill_uplift.loaders.harbor.load_run", lambda _: trials)
    monkeypatch.setattr("skill_uplift.scoring.score_run", lambda *_: {"trials": []})
    monkeypatch.setattr("skill_uplift.why._records", lambda _: {"with_skills": [(n, n) for n in (opened or {})]})
    monkeypatch.setattr("skill_uplift.why.trial_breakdown", lambda rec: {"skills_opened": (opened or {})[rec]})
    monkeypatch.setattr("skill_uplift.why_judge.load", lambda _: {"suggestions": suggestions or []})
    return [{"task": "convert-lightning", "run": "run1", "run_dir": run}]


def test_counted_issues_come_first_with_their_evidence(tmp_path, monkeypatch):
    edited = {"workspace_delta": {"modified": ["source/README.md", "source/train.py"]}}
    tasks = _tasks(tmp_path, monkeypatch,
                   [_trial("t1", {"reward": 0, "source_unmodified": 0}, edited), _trial("t2", {"reward": 1})],
                   opened={"t1": ["nvflare-orient", "nvflare-convert-huggingface", "nvflare-convert-lightning"],
                           "t2": ["nvflare-convert-lightning"]},
                   suggestions=[{"target": "skill", "title": "Route by framework", "evidence": ["x"]}])
    found = issues.collect(tasks)
    assert [i["title"] for i in found] == ["Agent changed the user's existing files",
                                           "Agent opened another converter before the right one",
                                           "Route by framework"]
    assert found[0]["trials"][0]["detail"] == "edited README.md, train.py"
    assert found[1]["trials"][0]["detail"] == ("opened nvflare-convert-huggingface before nvflare-convert-lightning")


def test_a_clean_sweep_says_no_issues(tmp_path, monkeypatch):
    tasks = _tasks(tmp_path, monkeypatch, [_trial("t1", {"reward": 1})])
    assert issues.markdown(issues.collect(tasks), tmp_path, {})[2].startswith("No issues")


def test_the_merge_drops_issues_that_cite_no_given_suggestion(tmp_path, monkeypatch):
    suggestions = [{"target": "skill", "title": "Route A", "evidence": ["e1"]},
                   {"target": "skill", "title": "Route B", "evidence": ["e2"]}]
    tasks = _tasks(tmp_path, monkeypatch, [_trial("t1", {"reward": 1})], suggestions=suggestions)
    reply = {"issues": [{"title": "Route by framework", "fix_in": "skill", "suggestions": [1, 2], "evidence": "both"},
                        {"title": "Invented", "fix_in": "harness", "suggestions": [9]}]}
    monkeypatch.setattr("skill_uplift.judge.resolve", lambda *a: ("codex", "m"))
    monkeypatch.setattr("skill_uplift.judge.ask", lambda *a: json.dumps(reply))
    issues.merge(tasks, tmp_path)
    found = issues.collect(tasks, tmp_path)
    assert [i["title"] for i in found] == ["Route by framework"] and len(found[0]["trials"]) == 2
    # New suggestions make the merge stale: they are listed per run again.
    monkeypatch.setattr("skill_uplift.why_judge.load", lambda _: {"suggestions": suggestions[:1]})
    assert [i["title"] for i in issues.collect(tasks, tmp_path)] == ["Route A"]
