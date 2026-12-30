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
from pathlib import Path

import pytest

from skill_uplift import why


@pytest.mark.parametrize(
    "command, phase",
    [
        ("cat /root/.agents/skills/nvflare-convert-pytorch/SKILL.md", "read skills"),
        ("python -m pip install torch==2.4", "install"),
        ("PYTHONDONTWRITEBYTECODE=1 python -u federated_job.py --sites 3", "run and validate"),
        ("tr '\\r' '\\n' < /tmp/run.log | tail -20", "run and validate"),
        ("python -B - <<'PY'\nfrom pathlib import Path\nPath('job.py').write_text('x')\nPY", "write"),
        ("python -B - <<'PY'\nfor f in ('job.py',):\n    compile(open(f).read(), f, 'exec')\nPY", "run and validate"),
        ("python -B - <<'PY'\nimport inspect\nfrom nvflare.recipe import SimEnv\nprint(inspect.signature(SimEnv))\nPY",
         "explore"),
        ("rg -n 'def main' --glob '*.py'", "explore"),
        ("nvflare agent inspect source /workspace/source --format json", "explore"),
        ("mktemp -d /tmp/x.XXXX", "other"),
    ],
)
def test_phase_rules(command, phase):
    assert why.phase_of(command) == phase


def test_tool_calls_and_polls_take_a_phase():
    assert why.tool_phase("Read", {"file_path": "/root/.claude/skills/x/SKILL.md"}) == "read skills"
    assert why.tool_phase("Edit", {"file_path": "job.py"}) == "write"
    assert why.tool_phase("Grep", {"pattern": "main"}) == "explore"
    assert why.tool_phase("write_stdin", {"chars": ""}) is None  # a poll keeps the running command's phase


def _events(steps):
    """Engine agent events: each step is (command, exit code, output)."""
    lines = []
    for i, (command, code, output) in enumerate(steps):
        stamp = f"2026-12-13T10:00:{i * 5:02d}.000Z"
        lines.append({"event_type": "assistant", "timestamp": stamp, "message": {
            "role": "assistant", "usage": {"input_tokens": 1000, "cache_read_input_tokens": 9000, "output_tokens": 100},
            "content": [{"type": "tool_use", "id": f"c{i}", "name": "Bash", "input": {"command": command}}]}})
        lines.append({"event_type": "user", "timestamp": stamp, "tool_use_result": {"exit_code": code}, "message": {
            "role": "user", "content": [{"type": "tool_result", "tool_use_id": f"c{i}", "content": output,
                                         "is_error": code != 0}]}})
    return "\n".join(json.dumps(x) for x in lines) + "\n"


def _record(root: Path, arm: str, trial: str, steps) -> None:
    rec = root / "bench" / "records" / f"repeat={trial}" / f"mode={arm}"
    rec.mkdir(parents=True)
    (rec / "agent_events.jsonl").write_text(_events(steps))
    (rec / "harbor_source.json").write_text(json.dumps({"trial_dir": f"/x/{arm}/{trial}"}))


SKILL_READ = ("cat /root/.agents/skills/nvflare-convert-pytorch/SKILL.md", 0, "# Convert\n" + "step " * 400)
MISSING = ("cat /root/.agents/skills/nvflare-convert-pytorch/assets/job.py", 1,
           "cat: /root/.agents/skills/nvflare-convert-pytorch/assets/job.py: No such file or directory")
EXPLORE = ("rg -n 'def main' --glob '*.py'", 0, "train.py:10:def main():")
RUN_FAIL = ("python -u federated_job.py", 1, "Traceback\nFileNotFoundError: [Errno 2] No such file: 'config.json'")
RUN_OK = ("python -u federated_job.py", 0, "Finished FedAvg.\nsimulation completed")


def test_a_run_explains_what_got_worse_by_phase_and_suggests_fixes(tmp_path):
    for t in ("a", "b"):
        _record(tmp_path, "without_skills", t, [EXPLORE] * 2 + [RUN_OK])
        _record(tmp_path, "with_skills", t, [SKILL_READ, MISSING, EXPLORE, RUN_FAIL, RUN_OK])
    data = why.analyze(tmp_path)
    b, s = data["arms"]["without_skills"], data["arms"]["with_skills"]
    assert b["phases"]["explore"]["commands"] == 2 and s["phases"]["read skills"]["commands"] == 2
    # Totals are the summary's counts: every Bash call; the rerun of the job is the retry.
    assert b["totals"]["commands"] == 3 and s["totals"]["commands"] == 5
    assert s["phases"]["recover"]["commands"] >= 1 and s["totals"]["retries"] >= 1
    commands = next(x for x in data["why"] if x["measure"] == "commands")
    assert commands["delta"] == 2 and commands["drivers"][0] == {"phase": "read skills", "delta": 2.0}
    loop = data["loops"]["with_skills"][0]
    assert loop["trigger"] == "missing file" and loop["fixed"] and loop["after_skills"] and loop["phase"] == "run and validate"
    titles = [x["title"] for x in data["suggestions"]]
    assert "missing file after following the skills" in titles
    assert all(x["target"] in why.TARGETS and x.get("action") for x in data["suggestions"])
    text = "\n".join(why.markdown(data))
    assert "## Why the arms differ" in text and "### Suggested fixes" in text and "**Fix:**" in text
    assert why.summary_line(data).startswith("commands +2.0 (+2.0 read skills")


def test_only_what_got_worse_with_skills_is_explained(tmp_path):
    for t in ("a", "b"):
        _record(tmp_path, "without_skills", t, [EXPLORE] * 6 + [RUN_OK])
        _record(tmp_path, "with_skills", t, [SKILL_READ, RUN_OK])
    data = why.analyze(tmp_path)
    assert not any(x["measure"] == "commands" for x in data["why"])  # fewer commands with skills


def test_a_guessed_skill_path_is_a_failed_lookup_not_a_skill_fix(tmp_path):
    for t in ("a", "b"):
        _record(tmp_path, "without_skills", t, [EXPLORE, RUN_OK])
        _record(tmp_path, "with_skills", t, [SKILL_READ, MISSING, RUN_OK])
    skill = tmp_path / "skills" / "nvflare-convert-pytorch"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("# Convert\nGenerate `job.py` next to client.py.\n")
    other = tmp_path / "skills" / "nvflare-convert-huggingface"
    other.mkdir()
    (other / "SKILL.md").write_text("Copy assets/job.py.\n")  # another skill's file is not this skill's reference
    data = why.analyze(tmp_path)
    assert "a skill points at a file it does not ship" not in [x["title"] for x in data["suggestions"]]
    assert "Failed skill-file lookups" in "\n".join(why.markdown(data))
    # The same lookup, when the skill does refer to the path, is a skill fix with the reference as evidence.
    (skill / "SKILL.md").write_text("# Convert\nCopy assets/job.py next to client.py.\n")
    fix = why.analyze(tmp_path)["suggestions"][0]
    assert fix["title"] == "a skill points at a file it does not ship"
    assert fix["evidence"][0].startswith("nvflare-convert-pytorch/SKILL.md:2")


def test_measured_difference_shows_what_the_phases_leave_out(tmp_path, monkeypatch):
    for t in ("a", "b"):
        _record(tmp_path, "without_skills", t, [EXPLORE, RUN_OK])
        _record(tmp_path, "with_skills", t, [SKILL_READ, EXPLORE, RUN_OK])
    monkeypatch.setattr(why, "_measured", lambda run_dir: {"without_skills": {"seconds": 100.0, "tokens": 1000},
                                                           "with_skills": {"seconds": 300.0, "tokens": 5000}})
    data = why.analyze(tmp_path)
    time = next(x for x in data["why"] if x["measure"] == "time")
    assert time["delta"] == 200 and time["delta"] == time["phases_delta"] + time["unattributed"]
    assert "outside the tool actions" in "\n".join(why.why_lines(data))


def test_skill_text_advice_uses_the_text_estimate_not_the_turn_context(tmp_path):
    big_turn = 200_000  # the whole context of the turn that read a one-line skill
    for t in ("a", "b"):
        _record(tmp_path, "without_skills", t, [EXPLORE, RUN_OK])
        _record(tmp_path, "with_skills", t, [("cat /root/.agents/skills/x/SKILL.md", 0, "# one line"), EXPLORE, RUN_OK])
    data = why.analyze(tmp_path)
    data["arms"]["with_skills"]["phases"]["read skills"]["tokens"] = big_turn
    assert "skill text is a large share of tokens" not in [x["title"] for x in why.suggest(data)]


def test_an_error_the_baseline_also_hits_points_at_the_task(tmp_path):
    for t in ("a", "b"):
        _record(tmp_path, "without_skills", t, [EXPLORE, RUN_FAIL, RUN_OK])
        _record(tmp_path, "with_skills", t, [SKILL_READ, RUN_FAIL, RUN_OK])
    found = {x["title"]: x for x in why.analyze(tmp_path)["suggestions"]}
    assert found["missing file: also in the baseline"]["target"] == "task"
    assert "missing file after following the skills" not in found


def test_write_and_load_round_trip_and_refuse_links(tmp_path):
    _record(tmp_path, "without_skills", "a", [EXPLORE, RUN_OK])
    _record(tmp_path, "with_skills", "a", [SKILL_READ, RUN_OK])
    out = why.write(tmp_path)
    assert why.load(tmp_path)["arms"]["with_skills"]["trials"] == 1
    target = tmp_path / "planted.json"
    target.write_text(out.read_text())
    out.unlink()
    out.symlink_to(target)
    assert why.load(tmp_path) is None
    with pytest.raises(SystemExit):
        why.write(tmp_path)


def test_no_records_for_an_arm_means_no_why(tmp_path):
    _record(tmp_path, "without_skills", "a", [EXPLORE])
    assert why.analyze(tmp_path) is None
    assert "Not available" in "\n".join(why.markdown(None))


def test_needs_attention_items_carry_the_fix_and_links_and_merge_repeats(tmp_path):
    from skill_uplift.summary_html import render_html

    arm = {"trials": 1, "pass": "1/1", "pass_rate": 1.0, "seconds": 10, "tokens": 100, "cost": None,
           "code_quality": None, "layout": None, "failures": 0, "outcome": 1.0, "skill_quality": None,
           "overall": None, "commands": None, "retries": None, "source_modified": 0}
    fix = {"target": "skill", "title": "skills did not shorten exploration", "text": "Run and validate adds 9.0 commands.",
           "action": "Consider one combined validation step.", "evidence": []}
    lone = {"target": "skill", "title": "a skill points at a file it does not ship", "text": "x is missing.",
            "action": "Add `x` to the skill.", "evidence": []}

    def task(name, fixes):
        run = tmp_path / name
        run.mkdir()
        (run / "report.md").write_text("# r\n")
        return {"task": name, "agent": "codex", "run": name, "run_dir": run, "commit": "c",
                "arms": {"baseline": arm, "with_skills": arm}, "weights": {}, "gaps": [],
                "why": {"why": [], "suggestions": fixes}}

    page = render_html([task("a", [fix, lone]), task("b", [fix])], tmp_path)
    assert "<b>2 tasks</b> [skill]: skills did not shorten exploration (a, b)" in page  # one item for a repeated fix
    assert '<span class="fix"><b>Fix</b> Consider one combined validation step.</span>' in page
    assert '<b>a</b> [skill]: a skill points at a file it does not ship' in page
    assert '<a href="a/report.md">report.md (Why)</a>' in page


def test_a_reference_must_cite_the_exact_path_of_a_file_the_skill_does_not_ship(tmp_path):
    path = "/root/.agents/skills/nvflare-convert-pytorch/assets/job.py"
    skill = tmp_path / "skills" / "nvflare-convert-pytorch"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("Copy assets/job.py.example next to client.py.\n")
    assert why._skill_reference(tmp_path, path) is None  # a longer name is not this path
    (skill / "SKILL.md").write_text("Copy `assets/job.py` next to client.py.\n")
    assert why._skill_reference(tmp_path, path) == "nvflare-convert-pytorch/SKILL.md:1"
    (skill / "assets").mkdir()
    (skill / "assets" / "job.py").write_text("x\n")
    assert why._skill_reference(tmp_path, path) is None  # shipped: read from the wrong place


@pytest.mark.parametrize("command,only", [
    ("cat /root/.agents/skills/x/SKILL.md", True),
    ("sed -n 1,80p /root/.agents/skills/x/references/a.md", True),
    ("cat /root/.agents/skills/x/SKILL.md train.py", False),
    ("cat /root/.agents/skills/x/SKILL.md ./train.py", False),
    ("cat /root/.agents/skills/x/SKILL.md && cat train.py", False),
    ("rg -n recipe /root/.agents/skills", False),
])
def test_only_unambiguous_skill_reads_count_as_skill_text(command, only):
    assert why._only_skill_read(command) is only


# --- phase bar (full report) -------------------------------------------------
def test_phase_bar_is_as_long_as_the_trials_share_of_the_longest_and_names_every_phase():
    from skill_uplift.trial_report import phase_bar, phase_text

    phases = {"explore": {"commands": 6, "seconds": 40.0}, "recover": {"commands": 2, "seconds": 9.0}}
    bar = phase_bar(phases, most=16)
    assert 'style="width:50%"' in bar and bar.count('class="pb-seg"') == 2
    assert 'title="explore: 6 commands, 40s"' in bar
    assert phase_text(phases) == "explore 6, recover 2"
    assert "n/a" in phase_bar(None) and phase_text(None) == "n/a"


# --- model suggestions (--judge) ----------------------------------------------
def _judged_run(tmp_path):
    for t in ("a", "b"):
        _record(tmp_path, "without_skills", t, [EXPLORE, RUN_OK])
        _record(tmp_path, "with_skills", t, [SKILL_READ, RUN_FAIL, RUN_OK])
    why.write(tmp_path)
    return tmp_path


def test_judge_keeps_only_cited_known_target_suggestions_and_labels_hypotheses():
    from skill_uplift import why_judge

    reply = {"suggestions": [
        {"target": "skill", "title": "Config path", "text": "The skill omits config.json.", "action": "Say where it goes.",
         "evidence": ["a: FileNotFoundError config.json"], "hypothesis": True},
        {"target": "skill", "title": "No evidence", "text": "x", "evidence": []},
        {"target": "agent", "title": "Bad target", "text": "x", "evidence": ["e"]},
        {"target": "task", "title": "validation adds commands", "text": "repeat of a rule", "evidence": ["e"]},
    ] + [{"target": "sdk", "title": f"t{i}", "text": "x", "evidence": ["e"]} for i in range(6)]}
    kept = why_judge.validate(reply, ["validation adds commands"])
    assert len(kept) == 4 and kept[0]["text"].startswith("Hypothesis: ")
    assert {k["title"] for k in kept}.isdisjoint({"No evidence", "Bad target", "validation adds commands"})


def test_judge_prompt_never_substitutes_placeholders_inside_the_data():
    from skill_uplift import why_judge

    prompt = why_judge.build_prompt('{"note": "{task}"}', "TASK", "SKILLS {why}")
    assert '{"note": "{task}"}' in prompt and "SKILLS {why}" in prompt and '{"suggestions": [' in prompt


def test_judge_suggestions_reach_the_report_and_go_stale_with_the_breakdown(tmp_path, monkeypatch):
    from skill_uplift import judge as judges
    from skill_uplift import why_judge
    run = _judged_run(tmp_path)
    reply = {"suggestions": [{"target": "task", "title": "config.json missing", "text": "Hypothesis: the image lacks it.",
                              "action": "Add it to the task.", "evidence": ["a: FileNotFoundError"]}]}

    seen = {}
    monkeypatch.setattr(judges, "ask", lambda judge, prompt, model=None: seen.update(judge=judge, input=prompt)
                        or json.dumps(reply))
    why_judge.judge(run, "claude")
    assert seen["judge"] == "claude" and "WHY.JSON" in seen["input"]
    lines = "\n".join(why_judge.markdown(why_judge.load(run)))
    assert "### Model suggestions" in lines and "[task] config.json missing" in lines
    (run / why.RESULT_FILE).write_text((run / why.RESULT_FILE).read_text().replace('"schema"', '"schema" ', 1))
    assert why_judge.load(run) is None  # a new breakdown: the old suggestions are not shown


def test_judge_text_is_cut_at_a_sentence_end():
    from skill_uplift import why_judge

    text = "First point is here. " * 100
    out = why_judge._clip(text, 1500)
    assert len(out) <= 1500 and out.endswith("here.")


@pytest.mark.parametrize("text", ["See ./assets/job.py.", "Copy ../assets/job.py here.", "Use assets/job.py"])
def test_a_relative_reference_from_the_citing_file_counts(tmp_path, text):
    path = "/root/.agents/skills/nvflare-convert-pytorch/assets/job.py"
    skill = tmp_path / "skills" / "nvflare-convert-pytorch"
    where = skill / "references" if text.startswith("Copy ../") else skill
    where.mkdir(parents=True)
    (where / "guide.md").write_text(text + "\n")
    assert why._skill_reference(tmp_path, path).endswith("guide.md:1")


def test_mixed_reads_count_toward_neither_skill_text_nor_carry_over(tmp_path):
    mixed = ("cat /root/.agents/skills/x/SKILL.md train.py", 0, "# one line\n" + "code " * 4000)
    for t in ("a", "b"):
        _record(tmp_path, "without_skills", t, [EXPLORE, RUN_OK])
        _record(tmp_path, "with_skills", t, [mixed, EXPLORE, RUN_OK])
    s = why.analyze(tmp_path)["arms"]["with_skills"]
    assert s["skill_text_tokens"] == 0 and s["carry_tokens"] == 0


def test_a_single_citation_given_as_a_string_stays_one_citation():
    from skill_uplift import why_judge

    kept = why_judge.validate({"suggestions": [{"target": "skill", "title": "t", "text": "x",
                                                "evidence": "SKILL.md:23"}]}, [])
    assert kept[0]["evidence"] == ["SKILL.md:23"]


def test_a_breakdown_that_cannot_be_rebuilt_is_removed(tmp_path, monkeypatch):
    import shutil
    import sys

    from skill_uplift import __main__ as cli
    from skill_uplift import why_judge

    run = _judged_run(tmp_path)
    assert (run / why.RESULT_FILE).is_file()
    shutil.rmtree(run / "bench" / "records" / "repeat=a" / "mode=with_skills")
    shutil.rmtree(run / "bench" / "records" / "repeat=b" / "mode=with_skills")
    asked = []
    monkeypatch.setattr(why_judge, "judge", lambda *a: asked.append(a))
    monkeypatch.setattr(cli, "render", lambda run_dir, **_: "report\n", raising=False)
    monkeypatch.setattr(sys, "argv", ["skill_uplift", "report", str(run), "--no-bench"])
    try:
        cli.main()
    except Exception:  # noqa: BLE001 - rendering a synthetic run is not what this test checks
        pass
    assert not (run / why.RESULT_FILE).exists() and not asked  # report itself never calls a model


def test_a_report_that_could_not_rebuild_the_breakdown_omits_earlier_model_suggestions(tmp_path, monkeypatch):
    from skill_uplift import judge as judges
    from skill_uplift import why_judge
    from skill_uplift.report import why_section

    run = _judged_run(tmp_path)
    reply = {"suggestions": [{"target": "task", "title": "old advice", "text": "x", "evidence": ["e"]}]}

    monkeypatch.setattr(judges, "ask", lambda *a, **k: json.dumps(reply))
    why_judge.judge(run, "claude")
    assert "old advice" in "\n".join(why_section(run, why_current=True))
    assert "old advice" not in "\n".join(why_section(run, why_current=False))


def test_the_judge_gets_each_trials_result_and_the_input_rules(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from skill_uplift import why_judge
    from skill_uplift.loaders import harbor

    trial = SimpleNamespace(trial="t1", arm="with_skills", exception=None,
                            valid_rewards={"reward": 0.0, "job_generated": 1.0, "source_unmodified": 0.0})
    monkeypatch.setattr(harbor, "load_run", lambda _: [trial])
    rows = why_judge.trial_results(tmp_path, {"trials": {"with_skills": [{"trial": "t1", "skills_opened": ["s"]}]}})
    assert rows == [{"trial": "t1", "arm": "with_skills", "passed": False, "failed_checks": ["source_unmodified"],
                     "exception": None, "skills_opened": ["s"]}]
    prompt = why_judge.build_prompt("{}", "task", "skills", '[{"trial": "t1"}]')
    assert 'TRIALS:\n<<<\n[{"trial": "t1"}]' in prompt
    assert "Never suggest giving the agent more" in prompt and "same task image" in prompt


def test_a_skill_fix_citing_only_baseline_trials_is_dropped():
    from skill_uplift import why_judge

    arms = {"convert-pytorch__Np5ZFwJ": "baseline", "convert-pytorch__9BUftTS": "with_skills"}

    def item(target, evidence):
        return {"target": target, "title": f"{target} {evidence}", "text": "x", "evidence": [evidence]}

    reply = {"suggestions": [item("skill", "trial Np5ZFwJ raised KeyError"),        # baseline only: dropped
                             item("sdk", "convert-pytorch__Np5ZFwJ failed"),          # baseline only: dropped
                             item("skill", "trial 9BUftTS hit ConfigError"),          # with skills: kept
                             item("harness", "trial Np5ZFwJ log"),                    # not a skill fix: kept
                             item("skill", "SKILL.md:12 says y")]}                    # cites no trial: kept
    kept = why_judge.validate(reply, [], arms)
    assert [k["evidence"][0] for k in kept] == ["trial 9BUftTS hit ConfigError", "trial Np5ZFwJ log", "SKILL.md:12 says y"]
    assert "must cite a with-skills trial" in why_judge.build_prompt("{}", "t", "s")


def test_a_loop_error_takes_the_detail_its_later_commands_printed():
    from skill_uplift.why import _last_error_line

    failing = "Traceback ...\nAlso reported  nvflare.fuel.common.excepts.ConfigError: bad parameterized"
    log = ("2026 ERROR ConfigError: bad parameterized expression '{\"<pad>\":0}' in "
           "'config_fed_client.json': path: 'executors.#1.executor.args.task_script_args.#8'")
    assert _last_error_line(failing) == "Also reported  nvflare.fuel.common.excepts.ConfigError: bad parameterized"
    detailed = _last_error_line(failing, ["ls -la", log])
    assert "task_script_args.#8" in detailed and "<pad>" in detailed
    # A later line about another exception is not taken.
    assert "KeyError" not in _last_error_line(failing, ["KeyError: 'site_weights' and much more text here"])


def test_the_report_shows_the_whole_recovered_error_excerpt(tmp_path):
    detail = ("ConfigError: bad parameterized expression '{\"<pad>\":0,\"<unk>\":1}' in "
              "'site-2/config/config_fed_client.json': path: 'executors.#1.executor.args.task_script_args.#8'")
    fail = ("python -u job.py", 1, "Traceback\nAlso reported  ConfigError: bad parameterized")
    log = ("grep -r ConfigError /tmp/run/log.txt", 0, detail)
    for t in ("a", "b"):
        _record(tmp_path, "without_skills", t, [EXPLORE, ("python -u job.py", 0, "ok")])
        _record(tmp_path, "with_skills", t, [SKILL_READ, fail, log, ("python -u job.py", 0, "ok")])
    data = why.analyze(tmp_path)
    assert data["loops"]["with_skills"][0]["error"] == detail  # from the log read after the failure
    text = "\n".join(why.markdown(data))
    assert "config_fed_client.json" in text and "task_script_args.#8" in text  # not cut in the report


def test_a_generic_wrapper_or_source_line_never_replaces_the_specific_error():
    from skill_uplift.why import _last_error_line

    specific = "Also reported  RuntimeError: site-3 completed 6 of 3 local epochs"
    wrapper = "RuntimeError: Simulation failed with return code 2; see the simulator log for details of every site run"
    assert _last_error_line(wrapper + "\n" + specific) == specific
    resolved = "ValueError: bad lr 0.5"
    source = 'raise ValueError(f"bad lr {lr}: expected a value below 0.1 for this optimizer and scheduler")'
    assert _last_error_line(f'File "train.py", line 9\n{source}\n{resolved}') == resolved
    fuller = "ERROR ValueError: bad lr 0.5 in client.py --lr (site-2, round 3)"
    assert _last_error_line(resolved, [fuller]) == fuller  # repeats the message and adds detail


def test_a_failed_read_is_not_classed_by_the_text_it_printed():
    from skill_uplift.why import _retry_class

    doc = "If import fails with No module named 'nvflare', install it first."
    read = {"job": False, "phase": "read skills", "base_phase": "read skills", "output": doc}
    assert _retry_class(read) == "read or search failed"
    assert _retry_class({**read, "output": doc + "\ncat: x.md: No such file or directory"}) == "missing file"
    run = {"job": False, "phase": "run and validate", "base_phase": "run and validate",
           "output": "ModuleNotFoundError: No module named 'nvflare'"}
    assert _retry_class(run) == "missing module"


def test_a_gate_suggestion_uses_the_scanner_note(tmp_path, monkeypatch):
    from skill_uplift import skill_gates, why

    skill = {"name": "nvflare-autofl", "scanner_notes": ["scanner size limit: scripts/x.py is 193 KB; split the file"],
             "top_findings": [{"severity": "high", "check": "AE1", "area": "security", "file": "SKILL.md", "line": 17,
                               "suggestion": "Referenced artifact scripts/x.py was not completely inspected."}]}
    monkeypatch.setattr(skill_gates, "load", lambda run_dir: {"skills": [skill]})
    (fix,) = why._gate_suggestions(tmp_path)
    assert fix["text"] == fix["action"] == "scanner size limit: scripts/x.py is 193 KB; split the file"


def test_a_scanner_note_does_not_replace_an_unrelated_findings_fix(tmp_path, monkeypatch):
    from skill_uplift import skill_gates, why

    skill = {"name": "s", "scanner_notes": ["scanner size limit: scripts/x.py is 193 KB; split the file"],
             "top_findings": [{"severity": "high", "check": "Secret", "area": "security", "file": "config.yaml",
                               "message": "hardcoded token in config.yaml", "suggestion": "Remove the token."}]}
    monkeypatch.setattr(skill_gates, "load", lambda run_dir: {"skills": [skill]})
    (fix,) = why._gate_suggestions(tmp_path)
    assert "split the file" not in fix["text"]
    skill["top_findings"][0].update(file="scripts/x.py", message="hardcoded token in scripts/x.py")
    (fix,) = why._gate_suggestions(tmp_path)
    assert fix["text"] == "Remove the token."


def test_reading_install_help_is_not_an_install():
    from skill_uplift.why import phase_of

    assert phase_of("uv --version && uv pip install --help | rg -A 6 -e '--only-binary'") == "explore"
    assert phase_of("uv help pip install | sed -n '/--python/,+31p'") == "explore"
    assert phase_of("uv pip install --help && uv pip install -r requirements.txt") == "install"
    assert phase_of("python -m pip install pandas") == "install"
    assert phase_of("uv pip install pandas && uv pip install --help") == "install"
    assert phase_of("uv pip install pandas\nuv pip install --help") == "install"


def test_skill_reads_cut_by_the_agents_tool_are_recorded():
    from skill_uplift.why import _skill_text_cut

    cut = {"is_command": True, "phase": "read skills", "base_phase": "read skills", "failed": False,
           "command": "cat /root/.agents/skills/nvflare-shared/references/conversion-common.md "
                      "/root/.agents/skills/nvflare-shared/references/dependency-install.md",
           "output": "# Common Conversion Rules\nobey: code…689 tokens truncated… product-owned"}
    whole = {**cut, "output": "# Common Conversion Rules\n..."}
    run = {**cut, "phase": "run and validate", "base_phase": "run and validate"}
    assert _skill_text_cut([cut, whole, run]) == [{
        "files": ["nvflare-shared/references/conversion-common.md", "nvflare-shared/references/dependency-install.md"],
        "cut": "689 tokens", "recovered": True, "not_reread": []}]
    # Not read again whole: the cut part never reached the agent.
    assert _skill_text_cut([cut, run])[0]["recovered"] is False
    assert _skill_text_cut([cut, cut])[0]["recovered"] is False
    # A loop over several SKILL.md files names none; a later whole SKILL.md read recovers it.
    survey = {**cut, "command": "for p in /root/.agents/skills/nvflare-{orient,shared}/SKILL.md; do sed -n 1,220p $p; done"}
    chosen = {**whole, "command": "cat /root/.agents/skills/nvflare-shared/SKILL.md"}
    assert _skill_text_cut([survey, chosen])[0]["recovered"] is True
    assert _skill_text_cut([survey, run])[0]["recovered"] is False
    # Only a successful whole read recovers: not a listing, a head, or a failed cat.
    path = "/root/.agents/skills/nvflare-shared/SKILL.md"
    for partial in ({**whole, "command": f"ls -l {path}"}, {**whole, "command": f"head -n 3 {path}"},
                    {**whole, "command": f"cat {path} | head -n 3"},
                    {**whole, "command": f"cat {path}", "failed": True},
                    {**whole, "command": f"cat {path}", "status_failed": True},
                    {**whole, "command": f"cat {path} > /tmp/skill.md && wc -l /tmp/skill.md"},
                    {**whole, "command": f"test -f setup.complete && cat {path}; echo checked", "output": "checked"},
                    {**whole, "command": f"cat {path}.bak"},
                    {**whole, "command": f"cat {path}", "output": ""},
                    {"is_command": False, "command": "Read", "output": "", "failed": False,
                     "skill_text": path, "phase": "read skills"}):
        assert _skill_text_cut([survey, partial])[0]["recovered"] is False, partial["command"]


def test_attention_lists_only_items_that_need_a_fix():
    from skill_uplift.summary import score_worse, tokens_worse

    assert not tokens_worse(100, 115) and tokens_worse(100, 125)
    assert not score_worse(0.92, 0.88) and score_worse(0.92, 0.80)


def test_each_retry_records_its_command_and_error():
    from skill_uplift.why import _retries

    failed = {"phase": "recover", "base_phase": "explore", "job": False, "retry": True, "failed": True,
              "command": "rg -n '^## Small-site'   SKILL.md", "output": "rg: SKILL.md: No such file or directory"}
    ok = {**failed, "retry": False}
    assert _retries([ok, failed]) == [{"phase": "explore", "class": "missing file",
                                       "command": "rg -n '^## Small-site' SKILL.md",
                                       "error": "rg: SKILL.md: No such file or directory"}]
    read = {**failed, "command": "cat a.md", "output": "raise ValueError for bad args"}
    assert _retries([read])[0]["error"] == ""
    rerun = {"phase": "recover", "base_phase": "run and validate", "job": True, "retry": True, "failed": False,
             "job_failed": False, "command": "python job.py", "output": "FINISHED:COMPLETED"}
    assert _retries([rerun]) == [{"phase": "run and validate", "class": "job rerun", "command": "python job.py",
                                  "error": ""}]


def test_file_text_naming_a_missing_file_error_is_not_a_missing_file():
    from skill_uplift.why import _retry_class

    read = {"job": False, "base_phase": "explore", "phase": "recover",
            "output": "    except (FileNotFoundError, OSError, ValueError):\n        pass"}
    assert _retry_class(read) == "read or search failed"
    assert _retry_class({**read, "output": "cat: README.md: No such file or directory"}) == "missing file"
    assert _retry_class({**read, "output": "ls: cannot access '/mnt/data': No such file or directory"}) == "missing file"


def test_a_wait_the_agents_tool_stopped_is_not_a_failed_command():
    from skill_uplift.analysis.harness.sdks.nvflare._logic import is_stopped_wait

    timed_out = {"command": 'until ! pgrep -f "python job.py" >/dev/null; do sleep 3; done; tail -15 run.log',
                 "output": '[metadata] {"timedOutAfterMs": 600000}'}
    blocked = {"command": "sleep 100; tail -5 /tmp/run.log",
               "output": "<tool_use_error>Blocked: sleep 100 followed by: tail -5 /tmp/run.log."}
    assert is_stopped_wait(timed_out) and is_stopped_wait(blocked)
    assert not is_stopped_wait({**timed_out, "output": "Traceback ... KeyError"})
    assert not is_stopped_wait({"command": "python job.py", "output": "Command timed out"})


def test_stopped_waits_and_simulator_time_are_recorded():
    from skill_uplift.why import _simulator_seconds, _stopped_waits

    def act(t, command, output="", job=False):
        return {"t": t, "command": command, "output": output, "is_command": True, "job": job,
                "tokens": {"new": 10, "cached": 90, "output": 0}}

    actions = [act(0, "python job.py &", job=True),
               act(5, "until ! pgrep -f job.py; do sleep 3; done", '{"timedOutAfterMs": 600000}'),
               act(605, "until ! pgrep -f job.py; do sleep 3; done"),
               act(700, "cat result.json")]
    assert _stopped_waits(actions) == [{"command": "until ! pgrep -f job.py; do sleep 3; done",
                                        "seconds": 600.0, "tokens": 100}]
    assert _simulator_seconds(actions) == 700.0


def test_a_wait_followed_by_real_work_is_not_a_stopped_wait():
    from skill_uplift.analysis.harness.sdks.nvflare._logic import is_stopped_wait

    out = '[metadata] {"timedOutAfterMs": 600000}'
    assert not is_stopped_wait({"command": "sleep 5; python job.py", "output": out})
    assert not is_stopped_wait({"command": "sleep 2 && cd x && python job.py", "output": out})
    assert is_stopped_wait({"command": "while pgrep -f job.py; do sleep 5; done; grep -c epoch run.log",
                            "output": out})
    # A loop body that does work, or a status command that writes, is not a wait.
    assert not is_stopped_wait({"command": "while pgrep -f worker.py; do python job.py; sleep 1; done",
                                "output": out})
    assert not is_stopped_wait({"command": "sleep 1; find . -name output.tmp -delete", "output": out})
    assert not is_stopped_wait({"command": "sleep 3; tail run.log > copy.log", "output": out})
    assert not is_stopped_wait({"command": 'sleep 1; echo "$(python job.py)"', "output": out})
    assert not is_stopped_wait({"command": "sleep 1; echo `python job.py`", "output": out})
    assert not is_stopped_wait({"command": "sleep 1; tail run.log 2> errors.log", "output": out})
    assert not is_stopped_wait({"command": "until ! pgrep -f job.py > pids.txt; do sleep 1; done", "output": out})
    assert is_stopped_wait({"command": "sleep 1; tail run.log 2>&1; grep -c x run.log 2>/dev/null", "output": out})
    # Shell tokens as the shell sees them: quotes stripped, 2>&1 in a loop condition.
    assert not is_stopped_wait({"command": 'sleep 1; find . "-delete"', "output": out})
    assert is_stopped_wait({"command": 'until ! pgrep -f "python job.py" >/dev/null 2>&1; do sleep 3; done',
                            "output": out})


def test_a_permission_error_is_not_a_missing_file():
    from skill_uplift.why import _retry_class

    read = {"job": False, "base_phase": "explore", "phase": "recover",
            "output": "head: cannot open 'sample.py' for reading: Permission denied"}
    assert _retry_class(read) == "read or search failed"


def test_why_json_trial_rows_carry_the_simulator_total(tmp_path, monkeypatch):
    from skill_uplift import why

    def breakdown(seconds):
        return {"phases": {p: {"seconds": 0, "tokens": 0, "commands": 0, "retries": 0} for p in why.PHASES},
                "loops": [], "carry_tokens": 0, "skill_text_tokens": 0, "missing_skill_files": [],
                "retry_classes": {}, "retries": [], "waits": [], "simulator_seconds": seconds,
                "skill_reads": 0, "skill_text_cut": [], "skills_opened": []}

    monkeypatch.setattr(why, "_records", lambda run_dir: {"without_skills": [("b1", 100)], "with_skills": [("s1", 40)]})
    monkeypatch.setattr(why, "trial_breakdown", lambda record: breakdown(record))
    monkeypatch.setattr(why, "_measured", lambda run_dir: {})
    monkeypatch.setattr(why, "suggest", lambda data, run_dir: [])
    data = why.analyze(tmp_path)
    assert data["trials"]["with_skills"][0]["simulator_seconds"] == 40
    assert data["arms"]["without_skills"]["simulator_seconds"] == 100


def test_a_wait_after_an_install_is_not_simulator_time():
    from skill_uplift.why import _simulator_seconds

    def act(t, command, job=False):
        return {"t": t, "command": command, "output": "", "is_command": True, "job": job,
                "tokens": {"new": 0, "cached": 0, "output": 0}}

    install = [act(0, "pip install -r requirements.txt > pip-install.log 2>&1 &"),
               act(1, "sleep 30; tail -n 20 pip-install.log"), act(31, "ls")]
    assert _simulator_seconds(install) == 0.0
    job = [act(0, "python job.py &", job=True), act(2, "sleep 30; tail -n 20 run.log"), act(32, "ls")]
    assert _simulator_seconds(job) == 32.0
    # A job started inside a longer command: the wait names it.
    named = [act(0, "cat > client.py <<'EOF'\nx\nEOF\nnohup python job.py > run.log 2>&1 &"),
             act(1, 'until ! pgrep -f "python job.py" >/dev/null; do sleep 3; done'), act(601, "ls")]
    assert _simulator_seconds(named) == 600.0
    # nvflare in an install log's name is not the job.
    nvflare_log = [act(0, "pip install nvflare > nvflare-install.log 2>&1 &"),
                   act(1, "sleep 30; tail -n 20 nvflare-install.log"), act(31, "ls")]
    assert _simulator_seconds(nvflare_log) == 0.0


def test_a_quoted_pipe_in_a_status_check_keeps_a_wait_a_wait():
    from skill_uplift.analysis.harness.sdks.nvflare._logic import is_stopped_wait

    blocked = "<tool_use_error>Blocked: sleep 90 followed by: grep"
    assert is_stopped_wait({"command": 'sleep 90; grep -E "Traceback|ERROR" run.log | head -5', "output": blocked})
    assert is_stopped_wait({"command": 'until ! pgrep -f "job.py" >/dev/null; do sleep 3; done; '
                                       'grep -E "global valid|Result|Error" /tmp/run.log | tail',
                            "output": '{"timedOutAfterMs": 600000}'})
    assert not is_stopped_wait({"command": 'sleep 1; grep x "a;b" ; python job.py', "output": blocked})


def test_a_comment_ends_at_its_line_and_a_quoted_pipe_is_an_argument():
    from skill_uplift.analysis.harness.sdks.nvflare._logic import is_stopped_wait

    out = '{"timedOutAfterMs": 600000}'
    assert not is_stopped_wait({"command": "sleep 1; tail run.log # last output\npython job.py", "output": out})
    assert is_stopped_wait({"command": "sleep 90; grep -F '|' run.log | head -5", "output": out})
    assert is_stopped_wait({"command": "sleep 1; tail run.log # last output", "output": out})


def test_wait_checks_split_words_as_bash_does():
    from skill_uplift.analysis.harness.sdks.nvflare._logic import _shell_segments, is_stopped_wait

    out = '{"timedOutAfterMs": 600000}'
    # A # inside a word is part of a file name, not a comment.
    assert not is_stopped_wait({"command": "sleep 1; tail run#1.log; python job.py", "output": out})
    # Adjacent quoted and unquoted pieces are one word.
    assert not is_stopped_wait({"command": 'sleep 1; find . "-ex"ec python job.py {} +', "output": out})
    assert is_stopped_wait({"command": "sleep 1; grep -e'global valid' run.log", "output": out})
    assert _shell_segments("""grep -e'a b' x | head; find . "-ex"ec""") == [
        ["grep", "-ea b", "x"], ["head"], ["find", ".", "-exec"]]


def test_loop_command_drops_env_settings_before_the_cut():
    from skill_uplift.why import _short

    cmd = "PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 A='x y' python /workspace/source/job.py --n 2"
    assert _short(cmd, 160) == "python /workspace/source/job.py --n 2"
    assert _short("env TOKENIZERS_PARALLELISM=false python job.py", 20) == "python job.py"
    assert _short("python job.py X=1", 160) == "python job.py X=1"


def test_failed_job_error_comes_from_the_log_read_next():
    from skill_uplift.why import _last_error_line

    out = "Running job...\nsee simulation.log"
    log = "INFO start\nRuntimeError: CUDA out of memory\nINFO stop"
    assert "RuntimeError: CUDA out of memory" in _last_error_line(out, [log])
    assert _last_error_line("Traceback\nValueError: bad", [log]) == "ValueError: bad"


def test_failed_log_lookup_is_not_the_jobs_error():
    from skill_uplift.why import _loops

    def act(command, output, failed=False, job=False):
        return {"t": None, "command": command, "output": output, "is_command": True, "job": job,
                "failed": failed, "job_failed": failed and job, "phase": "run and validate",
                "tokens": {"new": 0, "cached": 0, "output": 0}}

    actions = [act("python job.py > sim.log 2>&1", "", failed=True, job=True),
               act("tail -20 /tmp/x/missing.log", "tail: cannot open '/tmp/x/missing.log': No such file or directory",
                   failed=True),
               # Exited 1, but not a counted retry: its recorded status still marks it failed.
               {**act("tail /tmp/run.log", "tail: cannot open '/tmp/run.log': No such file or directory"),
                "status_failed": True},
               # Succeeded, but read another file: not the failed job's log.
               act("cat notes.txt", "ValueError: unrelated"),
               act("tail -20 sim.log", "INFO start\nRuntimeError: CUDA out of memory"),
               act("python job.py > sim.log 2>&1", "done", job=True)]
    (loop,) = _loops(actions)
    assert "CUDA out of memory" in loop["error"]


def test_attention_skips_notes_and_scanner_limits_only():
    from skill_uplift.summary import is_note, scanner_limit_only, score_worse

    assert not score_worse(1.00, 0.95) and score_worse(1.00, 0.94)
    assert is_note({"title": "validation adds commands"})  # older why.json, no note field
    assert is_note({"title": "x", "note": True}) and not is_note({"title": "x"})
    gate = {"scanner_notes": ["scanner output limit ..."], "incomplete": ["skillspector"],
            "security": {"incomplete_checks": ["Security Scan"]},
            "unresolved_references": [{"at": "SKILL.md:3", "false_positive": True}]}
    assert scanner_limit_only(gate, "security")
    missing = {**gate, "unresolved_references": [{"at": "SKILL.md:9", "false_positive": False}]}
    assert not scanner_limit_only(missing, "security")
    assert not scanner_limit_only({**gate, "security": {"incomplete_checks": ["Dependency Vulnerability Audit"]}},
                                  "security")
    # The stored list is capped: the decision uses the full count when recorded ...
    capped = [{"at": f"SKILL.md:{i}", "false_positive": True} for i in range(20)]
    assert not scanner_limit_only({**gate, "unresolved_references": capped, "real_missing_references": 1}, "security")
    assert scanner_limit_only({**gate, "unresolved_references": capped, "real_missing_references": 0}, "security")
    # ... and an older, capped result without it is not assumed clean.
    assert not scanner_limit_only({**gate, "unresolved_references": capped}, "security")


def test_job_log_evidence_needs_the_exact_path():
    from skill_uplift.why import _log_evidence

    def act(command, output):
        return {"command": command, "output": output, "is_command": True, "failed": False, "job_failed": False}

    job = act("python job.py > current/simulation.log 2>&1", "")
    old = act("tail old/simulation.log", "ValueError: old run")
    cur = act("tail -n 50 current/simulation.log", "RuntimeError: CUDA out of memory")
    assert _log_evidence(job, [old, cur]) == ["RuntimeError: CUDA out of memory"]
    assert _log_evidence(job, [old]) == []  # ambiguous: no evidence rather than the wrong log
    both = act("tail -20 old/simulation.log current/simulation.log", "ValueError: old run")
    grep = act("grep current/simulation.log notes.txt", "ValueError: notes")
    assert _log_evidence(job, [both, grep]) == []
    quoted = act('python job.py > "/tmp/run dir/sim.log" 2>&1', "")
    assert _log_evidence(quoted, [act('tail "/tmp/run dir/sim.log"', "KeyError: x")]) == ["KeyError: x"]


def test_line_range_rereads_recover_a_cut_only_when_they_cover_it():
    from skill_uplift.why import _skill_text_cut

    path = "/root/.agents/skills/nvflare-x/references/guide.md"
    head = "".join(f"line {i}\n" for i in range(1, 11))
    tail = "".join(f"line {i}\n" for i in range(91, 101))
    cut = {"is_command": True, "phase": "read skills", "base_phase": "read skills", "failed": False,
           "command": f"cat {path}", "output": head + "…500 tokens truncated…\n" + tail}

    def sed(a, b, where=path):
        return {**cut, "command": f"sed -n '{a},{b}p' {where}", "output": "x\n" * (b - a + 1)}

    lines = {"nvflare-x/references/guide.md": 100}.get
    assert _skill_text_cut([cut, sed(5, 60), sed(61, 95)], lines)[0]["recovered"] is True
    assert _skill_text_cut([cut, sed(5, 60)], lines)[0]["recovered"] is False  # lines 61-91 unseen
    assert _skill_text_cut([cut, sed(5, 95)], None)[0]["recovered"] is False  # file length unknown
    assert _skill_text_cut([cut, {**sed(1, 100), "status_failed": True}], lines)[0]["recovered"] is False
    # Another checkout with the same skills/... suffix, or a short output, does not count.
    assert _skill_text_cut([cut, sed(5, 95, "/old/skills/nvflare-x/references/guide.md")],
                           lines)[0]["recovered"] is False
    assert _skill_text_cut([cut, {**sed(5, 95), "output": "x\nx\n"}], lines)[0]["recovered"] is False


def test_bare_assertion_gets_its_source_line_and_lookups_are_not_skill_reads():
    from skill_uplift.why import _retries, _with_source

    command = "python - <<'PY'\nx = 1\nassert x == 2\nPY"
    output = 'Traceback (most recent call last):\n  File "<stdin>", line 2, in <module>\nAssertionError'
    assert _with_source("AssertionError", command, output) == "AssertionError at line 2: assert x == 2"
    assert _with_source("ValueError: bad", command, output) == "ValueError: bad"

    lookup = {"is_command": True, "retry": True, "failed": True, "job": False, "job_failed": False,
              "phase": "read skills", "base_phase": "read skills",
              "command": "ls -a /root/.agents/skills/nvflare-x && ls -la /mnt/data",
              "output": "ls: cannot access '/mnt/data': No such file or directory"}
    missing_skill = {**lookup, "command": "cat /root/.agents/skills/nvflare-x/a.md",
                     "output": "cat: /root/.agents/skills/nvflare-x/a.md: No such file or directory"}
    assert _retries([lookup])[0]["phase"] == "explore"
    assert _retries([missing_skill])[0]["phase"] == "read skills"


def test_review_round_one_cases_for_cut_ranges_heredocs_and_lookup_phases():
    from skill_uplift.why import _retries, _skill_text_cut, _with_source

    path = "/root/.agents/skills/nvflare-x/SKILL.md"
    head = "".join(f"line {i}\n" for i in range(1, 11))
    tail = "the word truncated here\n" + "".join(f"line {i}\n" for i in range(91, 101))
    cut = {"is_command": True, "phase": "read skills", "base_phase": "read skills", "failed": False,
           "command": f"cat {path}", "output": head + "…5 tokens truncated…\n" + tail}
    lines = {"nvflare-x/SKILL.md": 100}.get
    sed = {**cut, "command": f"sed -n '11,83p' {path}", "output": "text\n"}
    # A "truncated" word in the shown text does not move the tail boundary (lines 84-90 unseen).
    assert _skill_text_cut([{**cut, "output": head + "a truncated word\n…5 tokens truncated…\n" + tail}, sed],
                           lines)[0]["recovered"] is False
    two = {**cut, "command": f"cat {path} notes.txt"}
    assert _skill_text_cut([two, {**sed, "command": f"sed -n '1,100p' {path}"}], lines)[0]["recovered"] is False
    assert _skill_text_cut([cut, {**sed, "command": f"sed -n '11,95p' {path}", "output": "x\n" * 85}],
                           lines)[0]["recovered"] is True

    command = "python - <<'PY'\nx = 1\nassert x == 1\nPY\npython - <<'PY'\nx = 2\nassert x == 3\nPY"
    output = 'File "<stdin>", line 2, in <module>\nAssertionError'
    assert _with_source("AssertionError", command, output) == "AssertionError"  # two heredocs: ambiguous
    redirected = "python - <<'PY'\nx = 1\nassert x == 1\nPY\npython - <<'PY' 2>&1\nx = 2\nassert x == 3\nPY"
    assert _with_source("AssertionError", redirected, output) == "AssertionError"
    one_line = ("python3 - <<'FIRST' && python3 - <<'SECOND' 2>&1\n"
                "x = 1\nassert x == 1\nFIRST\nx = 2\nassert x == 3\nSECOND")
    assert _with_source("AssertionError", one_line, output) == "AssertionError"
    assert _with_source("AssertionError", "python - <<'PY'\nx = 1\nassert x == 2\nPY",
                        output) == "AssertionError at line 2: assert x == 2"

    retry = {"is_command": True, "retry": True, "failed": True, "job": False, "job_failed": False,
             "phase": "read skills", "base_phase": "read skills",
             "command": f"cat {path} ./missing-data",
             "output": "# Skill\nsee skills/a: No such file or directory\n"
                       "cat: ./missing-data: No such file or directory"}
    assert _retries([retry])[0]["phase"] == "explore"
    for prefix in ("LC_ALL=C ", "command ", "env LC_ALL=C "):
        missing = {**retry, "command": f"{prefix}cat /root/.agents/skills/x/missing.md",
                   "output": "cat: /root/.agents/skills/x/missing.md: No such file or directory"}
        assert _retries([missing])[0]["phase"] == "read skills", prefix


def test_rereads_recover_a_cut_only_when_the_text_was_printed():
    from skill_uplift.why import _skill_text_cut

    path = "/root/.agents/skills/nvflare-x/references/guide.md"
    body = "".join(f"line {i}\n" for i in range(1, 101))
    head = "".join(f"line {i}\n" for i in range(1, 11))
    tail = "".join(f"line {i}\n" for i in range(91, 101))
    cut = {"is_command": True, "phase": "read skills", "base_phase": "read skills", "failed": False,
           "command": f"cat {path}", "output": head + "…500 tokens truncated…\n" + tail}
    lines = {"nvflare-x/references/guide.md": 100}.get
    texts = {"nvflare-x/references/guide.md": body}.get
    span = "".join(f"line {i}\n" for i in range(5, 96))
    # sed -n 'a,bp' file; other: the range prints first (seen in convert-huggingface__NXwkoj3).
    chained = {**cut, "command": f"sed -n '5,95p' {path}; cat /sys/fs/cgroup/cpu.max", "output": span + "max\n"}
    assert _skill_text_cut([cut, chained], lines, texts)[0]["recovered"] is True
    assert _skill_text_cut([cut, {**chained, "status_failed": True}], lines, texts)[0]["recovered"] is False
    assert _skill_text_cut([cut, {**chained, "output": "x\n" * 92}], lines, texts)[0]["recovered"] is False
    # A range read in a code-mode script whose plain-text output shows the lines (FdvyoJd).
    in_script = {**cut, "command": f"sed -n '5,95p' {path}", "output": "", "script_text": "== a\n" + span}
    assert _skill_text_cut([cut, in_script], lines, texts)[0]["recovered"] is True
    # The script printed other results, not this one (PYkgi9U): not recovered.
    unprinted = {**in_script, "script_text": "== a\nother\n"}
    assert _skill_text_cut([cut, unprinted], lines, texts)[0]["recovered"] is False
    assert _skill_text_cut([cut, {**in_script, "script_text": ""}], lines, texts)[0]["recovered"] is False
    # A whole re-read in such a script recovers only if the whole file was printed.
    whole = {**cut, "output": "", "script_text": "== b\n" + body}
    assert _skill_text_cut([cut, whole], lines, texts)[0]["recovered"] is True
    failed = {**whole, "script_text": "cat: x: No such file"}
    assert _skill_text_cut([cut, failed], lines, texts)[0]["recovered"] is False
    assert _skill_text_cut([cut, {**whole, "failed": True}], lines, texts)[0]["recovered"] is False


def test_a_shell_variable_is_not_a_skill_name():
    from skill_uplift.why import _SKILL_FILE

    assert _SKILL_FILE.findall('for skill in a b; do sed -n 1,9p "/r/skills/$skill/SKILL.md"; done') == []
    assert _SKILL_FILE.findall("cat ${root}/x/SKILL.md /r/skills/nvflare-orient/SKILL.md") == ["x", "nvflare-orient"]


def test_a_cut_read_of_several_files_lists_those_never_read_again():
    from skill_uplift.why import _skill_text_cut

    base = "/root/.agents/skills/"
    cut = {"is_command": True, "phase": "read skills", "base_phase": "read skills", "failed": False,
           "command": f"cat {base}a/SKILL.md {base}b/SKILL.md", "output": "x\n…500 tokens truncated…\ny\n"}
    reread = {**cut, "command": f"cat {base}b/SKILL.md", "output": "whole b\n"}
    (only_b,) = _skill_text_cut([cut, reread])
    assert only_b["recovered"] is False and only_b["not_reread"] == ["a/SKILL.md"]
    both = {**reread, "command": f"cat {base}a/SKILL.md"}
    assert _skill_text_cut([cut, reread, both])[0] == {**only_b, "recovered": True, "not_reread": []}
