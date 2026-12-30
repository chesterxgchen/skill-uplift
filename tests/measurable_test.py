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
import json

from skill_uplift import measurable, why


def _event(name, tool_input):
    return json.dumps({"event_type": "assistant",
                       "message": {"content": [{"type": "tool_use", "name": name, "input": tool_input}]}})


def test_code_mode_scripts_without_a_command_count_as_unread(tmp_path):
    lines = [_event("exec", {"input": 'await eval(load("cmd"))(`ls`)'}) for _ in range(9)]
    lines += [_event("Bash", {"command": "cat a"}), _event("apply_patch", {}), _event("Read", {"path": "x"})]
    assert measurable.unreadable_calls("\n".join(lines)) == (9, 10)  # patches and reads are not commands
    (tmp_path / "agent_events.jsonl").write_text("\n".join(lines))
    assert measurable.share(tmp_path) == 0.9 and not measurable.readable(0.9)
    assert measurable.readable(0.1) and measurable.readable(None)
    assert measurable.share(tmp_path / "missing") == 1.0


def test_unreadable_runs_give_no_process_explanations_or_fixes():
    phases = {p: {"seconds": 1.0, "tokens": 10.0, "commands": 1.0, "retries": 0.0} for p in why.PHASES}
    worse = {p: {**v, "commands": 5.0, "retries": 2.0} for p, v in phases.items()}

    def arm(ph, unread):
        return {"trials": 3, "phases": ph, "carry_tokens": 1000, "skill_text_tokens": 0, "retry_classes": {},
                "simulator_seconds": 0, "wait_stopped": {"seconds": 0, "tokens": 0}, "unreadable": unread,
                "totals": {k: sum(ph[p][k] for p in why.PHASES) for k in ("seconds", "tokens", "commands", "retries")},
                "measured": {"seconds": 100, "tokens": 1000}}

    data = {"arms": {"without_skills": arm(phases, 0.9), "with_skills": {**arm(worse, 0.9),
                                                                         "measured": {"seconds": 200, "tokens": 3000}}},
            "loops": {"without_skills": [], "with_skills": []}, "missing_skill_files": {}, "measurable": False}
    explained = why.explain(data)
    assert {x["measure"] for x in explained} == {"time", "tokens"}
    assert all(x["drivers"] == [] for x in explained)
    assert why.suggest(data, None) == []


def test_measurable_is_decided_per_trial_unrounded(tmp_path, monkeypatch):
    shares = iter([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])  # one trial at 20%: arm max, not a 7% mean
    monkeypatch.setattr(why, "_unreadable", lambda record: next(shares))
    monkeypatch.setattr(why, "_records", lambda run_dir: {arm: [(f"{arm}{i}", tmp_path) for i in range(3)]
                                                         for arm in why.ARMS})
    phases = {p: {"seconds": 0.0, "tokens": 0.0, "new_tokens": 0.0, "cached_tokens": 0.0, "output_tokens": 0.0,
                  "commands": 0.0, "retries": 0.0} for p in why.PHASES}
    monkeypatch.setattr(why, "trial_breakdown", lambda record: {
        "phases": phases, "loops": [], "carry_tokens": 0, "skill_text_tokens": 0, "missing_skill_files": [],
        "retry_classes": {}, "waits": [], "simulator_seconds": 0, "retries": [], "skill_reads": 0,
        "skill_text_cut": [], "skills_opened": [], "unreadable": why._unreadable(record)})
    data = why.analyze(tmp_path)
    assert data["measurable"] is False
    assert max(data["arms"][a]["unreadable"] for a in why.ARMS) == 0.2
    assert not measurable.readable(3 / 29)  # 10.3% is over the line, though it rounds to 10%


def test_report_markdown_shows_no_phases_when_not_measured():
    arm = {"trials": 3, "unreadable": 0.96, "phases": {}, "loops": []}
    data = {"arms": {"without_skills": arm, "with_skills": arm}, "measurable": False, "why": [],
            "loops": {"without_skills": [], "with_skills": []}, "suggestions": []}
    text = "\n".join(why.markdown(data))
    assert "Not measured" in text and "96%" in text
    assert "| Phase |" not in text and "no worse than the baseline" in text


def test_stored_activity_drops_command_counts_when_unreadable(tmp_path):
    activity = {"command_count": 2, "unique_command_count": 2, "commands": ["ls"]}
    (tmp_path / "agent_events.jsonl").write_text("\n".join(_event("exec", {"input": 'await eval(load("cmd"))(`ls`)'}) for _ in range(5)))
    guarded = measurable.guard_activity(activity, tmp_path)
    assert guarded["command_count"] is None and guarded["unique_command_count"] is None
    assert guarded["commands_unreadable"] == 1.0 and activity["command_count"] == 2  # stored file unchanged
    (tmp_path / "agent_events.jsonl").write_text(_event("Bash", {"command": "ls"}))
    assert measurable.guard_activity(activity, tmp_path) is activity


def test_an_older_breakdown_is_recomputed_in_memory_and_its_judge_results_retired(tmp_path, monkeypatch):
    from skill_uplift import summary, why_judge

    old = json.dumps({"schema": why.SCHEMA - 1, "arms": {}})
    (tmp_path / why.RESULT_FILE).write_text(old)
    assert why.load(tmp_path) is None  # older schema: not used as is
    judged = {"schema": why_judge.SCHEMA, "based_on": why_judge._fingerprint(tmp_path), "suggestions": [{"title": "x"}]}
    (tmp_path / why_judge.RESULT_FILE).write_text(json.dumps(judged))
    assert why_judge.load(tmp_path) is None  # made from the outdated breakdown
    source = open(summary.__file__).read()
    assert "why.load(run_dir) or why.analyze(run_dir)" in source and "why.write(" not in source
    assert (tmp_path / why.RESULT_FILE).read_text() == old  # nothing written to the run folder


def test_activity_signals_and_skill_inspection_show_na_when_unreadable():
    from skill_uplift.analysis.harness.reports import benchmark_insights
    from skill_uplift.analysis.harness.reports.insights import _sections

    class Run:
        raw = {"activity": {"commands_unreadable": 0.98, "hint_counts": {"py_compile": 0}},
               "agent_events_text": ""}

    assert _sections._activity_cell(Run(), "py_compile") == "NA"
    assert benchmark_insights._run_skill_inspection_display(Run()).startswith("NA")
    assert benchmark_insights._run_shared_skill_display(Run()).startswith("NA")


def test_skill_usage_displays_show_na_for_unreadable_events():
    from skill_uplift.analysis.harness.reports import _skill_usage

    text = "\n".join(_event("exec", {"input": 'await eval(load("cmd"))(`cat x`)'}) for _ in range(4))
    assert _skill_usage.skill_usage_display(events_text=text).startswith("NA")
    assert _skill_usage.skill_inspection_display(text).startswith("NA")
    assert _skill_usage.shared_skill_usage_display(text).startswith("NA")
    assert _skill_usage.skill_inspection_display("") == "none"


def _no_trace(record_dir, kind):
    record_dir.mkdir(parents=True, exist_ok=True)
    if kind == "empty":
        (record_dir / "agent_events.jsonl").write_text("")


def test_missing_and_empty_traces_are_unmeasured_in_reports(tmp_path):
    activity = {"command_count": 0, "unique_command_count": 0, "commands": []}
    for kind in ("missing", "empty"):
        record_dir = tmp_path / kind
        _no_trace(record_dir, kind)
        assert measurable.share(record_dir) == 1.0 and not measurable.readable(measurable.share(record_dir))
        guarded = measurable.guard_activity(activity, record_dir)
        assert guarded["command_count"] is None and guarded["unique_command_count"] is None, kind
        assert guarded["commands_unreadable"] == 1.0, kind


def test_missing_and_empty_traces_make_the_breakdown_unmeasured(tmp_path, monkeypatch):
    for kind in ("missing", "empty"):
        dirs = {arm: [(f"{arm}{i}", tmp_path / kind / arm / str(i)) for i in range(2)] for arm in why.ARMS}
        for arm in why.ARMS:
            for _, record_dir in dirs[arm]:
                record_dir.mkdir(parents=True)
                (record_dir / "agent_events.jsonl").write_text(_event("Bash", {"command": "ls"}))
        bad = dirs["with_skills"][1][1]
        (bad / "agent_events.jsonl").unlink()
        _no_trace(bad, kind)
        monkeypatch.setattr(why, "_records", lambda run_dir, d=dirs: d)
        data = why.analyze(tmp_path / kind)
        assert data["measurable"] is False, kind
        if kind == "missing":
            assert data["unmeasured_trials"] == ["with_skills1"]
        else:
            assert data["arms"]["with_skills"]["unreadable"] == 1.0


def test_a_script_that_runs_no_command_is_not_an_unread_command():
    from skill_uplift.measurable import unreadable_calls

    clock = _event("exec", {"input": "text(await tools.clock__curr_time({}))"})
    shown = _event("exec_command", {"cmd": "ls"})
    assert unreadable_calls("\n".join([clock, clock, shown])) == (0, 1)
    assert unreadable_calls(_event("exec", {"input": 'await eval(load("cmd"))(`ls`)'})) == (1, 1)


def test_helper_definitions_and_quoted_command_names_are_not_unread_commands(tmp_path):
    scripts = [
        'store("cmd", `async (cmd)=>tools.exec_command({cmd})`)',
        'store("poll", "async (id)=>tools.write_stdin({session_id:id})")',
        'store("nested", `async (c)=>eval(load("cmd"))(c)`)',
        'text("tools.exec_command({cmd: \'ls\'})")',
        'text(/exec_command|write_stdin|eval\\(/)',
    ]
    events = [_event("exec", {"input": script}) for script in scripts]
    events.append(_event("Bash", {"command": "pwd"}))
    text = "\n".join(events)
    assert measurable.unreadable_calls(text) == (0, 1)
    (tmp_path / "agent_events.jsonl").write_text(text)
    assert measurable.share(tmp_path) == 0.0
    assert measurable.readable(measurable.share(tmp_path))
    # An unresolved invocation must still count as unread.
    assert measurable.unreadable_calls(_event("exec", {"input": 'await eval(load("missing"))("pwd")'})) == (1, 1)
