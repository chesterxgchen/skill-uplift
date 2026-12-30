import json
from types import SimpleNamespace

import pytest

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
                                           "Agent read more than one alternative skill",
                                           "Route by framework"]
    assert found[0]["trials"][0]["detail"] == "edited README.md, train.py"
    assert found[1]["trials"][0]["detail"] == "read nvflare-convert-huggingface, then nvflare-convert-lightning"


def test_a_clean_sweep_says_no_issues(tmp_path, monkeypatch):
    tasks = _tasks(tmp_path, monkeypatch, [_trial("t1", {"reward": 1})])
    assert issues.markdown(issues.collect(tasks), tmp_path, {})[2] == "No issues found in the recorded evidence."


def test_the_merge_drops_issues_that_cite_no_given_suggestion(tmp_path, monkeypatch):
    suggestions = [{"target": "skill", "title": "Route A", "evidence": ["e1"]},
                   {"target": "skill", "title": "Route B", "evidence": ["e2"]}]
    tasks = _tasks(tmp_path, monkeypatch, [_trial("t1", {"reward": 1})], suggestions=suggestions)
    reply = {"issues": [{"title": "Route by framework", "fix_in": "skill", "suggestions": [1, 2], "evidence": "both"},
                        {"title": "Invented", "fix_in": "harness", "suggestions": [9]}]}
    monkeypatch.setattr("skill_uplift.judge.resolve", lambda *a: ("codex", "m"))
    monkeypatch.setattr("skill_uplift.judge.ask", lambda *a: json.dumps(reply))
    merged = issues.merge_file(tmp_path / "summary.md")
    issues.merge(tasks, merged)
    found = issues.collect(tasks, merged)
    assert [i["title"] for i in found] == ["Route by framework"] and len(found[0]["trials"]) == 2
    # New suggestions make the merge stale: they are listed per run again.
    monkeypatch.setattr("skill_uplift.why_judge.load", lambda _: {"suggestions": suggestions[:1]})
    assert [i["title"] for i in issues.collect(tasks, merged)] == ["Route A"]


def test_only_reads_count_as_opening_a_skill():
    from skill_uplift.why import _skills_opened

    def cmd(text):
        return {"is_command": True, "command": text}

    actions = [cmd("ls /root/.agents/skills/nvflare-convert-huggingface/SKILL.md"),
               cmd("rg --files skills | grep nvflare-convert-lightning/SKILL.md"),
               cmd("cd x && sed -n 1,80p /root/.agents/skills/nvflare-convert-pytorch/SKILL.md"),
               {"is_command": False, "command": "Read", "skill_text": "/s/nvflare-orient/SKILL.md"},
               {"is_command": False, "command": "Glob", "skill_text": "/s/nvflare-shared/SKILL.md"}]
    assert _skills_opened(actions) == ["nvflare-convert-pytorch", "nvflare-orient"]


def test_a_rejected_trial_without_a_named_check_is_an_issue(tmp_path, monkeypatch):
    tasks = _tasks(tmp_path, monkeypatch, [_trial("t1", {"reward": 0})])
    found = issues.collect(tasks)
    assert [i["title"] for i in found] == ["Trial failed without a named check"]


def test_a_partial_merge_keeps_the_uncited_suggestion_and_counts_runs_once(tmp_path, monkeypatch):
    suggestions = [{"target": "skill", "title": t, "evidence": ["e"]} for t in ("A", "B", "C")]
    tasks = _tasks(tmp_path, monkeypatch, [_trial("t1", {"reward": 1})], suggestions=suggestions)
    reply = {"issues": [{"title": "A and B", "fix_in": "skill", "suggestions": [1, 2]}]}
    monkeypatch.setattr("skill_uplift.judge.resolve", lambda *a: ("codex", "m"))
    monkeypatch.setattr("skill_uplift.judge.ask", lambda *a: json.dumps(reply))
    merged = issues.merge_file(tmp_path / "summary.md")
    issues.merge(tasks, merged)
    found = issues.collect(tasks, merged)
    assert [i["title"] for i in found] == ["A and B", "C"]
    text = "\n".join(issues.markdown(found, tmp_path, {"run1": tmp_path / "run1"}))
    assert "1 run(s) in convert-lightning" in text and "2 run(s)" not in text


def test_the_merge_never_writes_through_a_link(tmp_path, monkeypatch):
    tasks = _tasks(tmp_path, monkeypatch, [_trial("t1", {"reward": 1})],
                   suggestions=[{"target": "skill", "title": "A", "evidence": ["e"]}])
    target = tmp_path / "fixture.txt"
    target.write_text("keep")
    merged = issues.merge_file(tmp_path / "summary.md")
    merged.symlink_to(target)
    monkeypatch.setattr("skill_uplift.judge.resolve", lambda *a: ("codex", "m"))
    monkeypatch.setattr("skill_uplift.judge.ask", lambda *a: json.dumps({"issues": []}))
    try:
        issues.merge(tasks, merged)
    except (SystemExit, OSError):
        pass
    assert target.read_text() == "keep"


def test_two_summaries_in_one_folder_keep_their_own_merge(tmp_path):
    assert issues.merge_file(tmp_path / "a.md") != issues.merge_file(tmp_path / "b.md")


def test_a_failed_read_is_not_a_read():
    from skill_uplift.why import _skills_opened

    actions = [{"is_command": True, "failed": True, "command": "cat /s/nvflare-convert-huggingface/SKILL.md",
                "output": "cat: /s/nvflare-convert-huggingface/SKILL.md: No such file or directory"},
               {"is_command": True, "failed": False, "command": "cat /s/nvflare-convert-pytorch/SKILL.md",
                "output": "# PyTorch"}]
    assert _skills_opened(actions) == ["nvflare-convert-pytorch"]


def test_a_fractional_reward_is_not_a_pass(tmp_path, monkeypatch):
    tasks = _tasks(tmp_path, monkeypatch, [_trial("t1", {"reward": 0.5})])
    assert [i["title"] for i in issues.collect(tasks)] == ["Trial failed without a named check"]


def test_a_failed_read_tool_call_is_not_a_read(tmp_path):
    from skill_uplift.why import trial_breakdown

    def assistant(tool_id, path):
        return {"event_type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": tool_id, "name": "Read", "input": {"file_path": path}}]}}

    def result(tool_id, text, error=False):
        return {"event_type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": tool_id, "content": text, "is_error": error}]}}

    events = [assistant("a", "/s/nvflare-convert-huggingface/SKILL.md"),
              result("a", "File does not exist.", True),
              assistant("b", "/s/nvflare-convert-pytorch/SKILL.md"),
              result("b", "# PyTorch\nIf the checkpoint does not exist, stop."),  # succeeded: its text is no error
              assistant("c", "/s/nvflare-convert-lightning/SKILL.md"), result("c", "# Lightning")]
    (tmp_path / "agent_events.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    assert trial_breakdown(tmp_path)["skills_opened"] == ["nvflare-convert-pytorch", "nvflare-convert-lightning"]


def test_two_cut_reads_in_one_trial_count_one_trial(tmp_path, monkeypatch):
    tasks = _tasks(tmp_path, monkeypatch, [_trial("t1", {"reward": 1})], opened={"t1": []})
    cuts = [{"files": ["a/SKILL.md"], "cut": "10 tokens"}, {"files": ["b/x.md"], "cut": "20 tokens"}]
    monkeypatch.setattr("skill_uplift.why.trial_breakdown", lambda rec: {"skills_opened": [], "skill_text_cut": cuts})
    (cut,) = [i for i in issues.collect(tasks) if i["title"] == "Skill text was cut off when the agent read it"]
    assert len(cut["trials"]) == 1
    assert cut["trials"][0]["detail"] == "10 tokens cut from a/SKILL.md; 20 tokens cut from b/x.md"


def test_a_partly_reread_cut_names_the_files_never_read_again(tmp_path, monkeypatch):
    # convert-huggingface__GF5q2kB: four SKILL.md files in one read, the converter's re-read later.
    tasks = _tasks(tmp_path, monkeypatch, [_trial("t1", {"reward": 1})], opened={"t1": []})
    cuts = [{"files": ["a/SKILL.md", "b/SKILL.md", "c/SKILL.md"], "cut": "7035 tokens", "recovered": False,
             "not_reread": ["a/SKILL.md", "c/SKILL.md"]}]
    monkeypatch.setattr("skill_uplift.why.trial_breakdown", lambda rec: {"skills_opened": [], "skill_text_cut": cuts})
    (cut,) = [i for i in issues.collect(tasks) if i["title"] == "Skill text was cut off when the agent read it"]
    assert cut["trials"][0]["detail"] == (
        "7035 tokens cut from a/SKILL.md, b/SKILL.md, c/SKILL.md; not read again: a/SKILL.md, c/SKILL.md")


@pytest.mark.parametrize("settings,required", [({}, False), ({"require_source_unmodified": False}, False),
                                              ({"require_source_unmodified": True}, True), (None, True)])
def test_source_edit_impact_uses_task_policy_when_another_check_fails(tmp_path, monkeypatch, settings, required):
    edited = {"workspace_delta": {"modified": ["source/train.py"]}}
    tasks = _tasks(tmp_path, monkeypatch, [_trial("t1", {"reward": 0, "source_unmodified": 0,
                                                      "simulation_completed": 0}, edited)])
    if settings is not None:
        config = tasks[0]["run_dir"] / "task" / "t" / "tests" / "task_checks.json"
        config.parent.mkdir(parents=True)
        config.write_text(json.dumps(settings))
    found = issues.collect(tasks)
    edit = next(i for i in found if i["title"] == "Agent changed the user's existing files")
    assert edit["impact"] == ("pass lost" if required else "overall score lowered")
    assert edit["rank"] == (0 if required else 2)
    simulation = next(i for i in found if i["title"] == "Simulation completed check failed")
    assert simulation["impact"] == "pass lost"


def test_optional_source_edit_does_not_hide_an_unexplained_failure(tmp_path, monkeypatch):
    tasks = _tasks(tmp_path, monkeypatch, [_trial("t1", {"reward": 0, "source_unmodified": 0})])
    config = tasks[0]["run_dir"] / "task" / "t" / "tests" / "task_checks.json"
    config.parent.mkdir(parents=True)
    config.write_text("{}")
    assert any(i["title"] == "Trial failed without a named check" for i in issues.collect(tasks))
