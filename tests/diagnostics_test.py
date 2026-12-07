"""Agent-driven diagnostics: investigator image, credentials, and selection."""

import os
import subprocess

import pytest

from skill_uplift import diagnostics
from skill_uplift.analysis.harness import rca


def test_investigator_image_and_install_follow_the_host_cli(monkeypatch):
    monkeypatch.setattr(diagnostics, "host_cli_version", lambda agent: "9.9.9")
    build = diagnostics.investigator_build("claude")
    assert build["image"] == "skill-uplift-investigator:claude"
    assert build["install"] == 'npm install -g "@anthropic-ai/claude-code@9.9.9"'
    assert build["home"] == "/workspace/.claude"


def test_existing_image_with_the_same_install_is_not_rebuilt(monkeypatch):
    monkeypatch.setattr(
        diagnostics,
        "investigator_build",
        lambda agent: {"image": "skill-uplift-investigator:claude", "install": "npm install -g x@1", "home": "/h"},
    )
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd[:2])
        return subprocess.CompletedProcess(cmd, 0, stdout="npm install -g x@1\n")

    monkeypatch.setattr(diagnostics.subprocess, "run", fake_run)
    assert diagnostics.ensure_investigator_image("claude") == "skill-uplift-investigator:claude"
    assert calls == [["docker", "image"]]  # inspected, not built


def test_changed_cli_version_rebuilds(monkeypatch):
    monkeypatch.setattr(
        diagnostics,
        "investigator_build",
        lambda agent: {"image": "skill-uplift-investigator:claude", "install": "npm install -g x@2", "home": "/h"},
    )
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="npm install -g x@1\n")

    monkeypatch.setattr(diagnostics.subprocess, "run", fake_run)
    diagnostics.ensure_investigator_image("claude")
    build = calls[-1]
    assert build[:2] == ["docker", "build"] and "AGENT_INSTALL_COMMAND=npm install -g x@2" in build
    assert str(diagnostics.INVESTIGATOR_DOCKERFILE_DIR) == build[-1]


def test_missing_credentials_stop_before_any_work(monkeypatch, tmp_path):
    for name in diagnostics.CREDENTIAL_ENV["claude"]:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit, match="bin/diagnose.sh"):
        diagnostics.diagnose(tmp_path, agent="claude")
    assert not (tmp_path / "bench").exists()


def test_investigator_is_chosen_by_the_caller(monkeypatch):
    monkeypatch.setenv("SKILL_UPLIFT_INVESTIGATOR", "codex")
    assert rca._select_agent(None, "docker") == "codex"


# ---------- deeper root-cause analysis ----------

import json  # noqa: E402
from pathlib import Path  # noqa: E402


def _codex_command(command: str, exit_code: int, output: str = "") -> dict:
    return {
        "type": "item.completed",
        "item": {"type": "command_execution", "command": command, "exit_code": exit_code, "aggregated_output": output},
    }


def _two_arm_root(tmp_path: Path, events: dict, rewards: dict) -> Path:
    from skill_uplift.analysis.harness.common import write_json

    entries = []
    for mode in ("with_skills", "without_skills"):
        mode_dir = tmp_path / "records" / f"mode={mode}"
        (mode_dir / "verifier").mkdir(parents=True)
        (mode_dir / "agent_events.jsonl").write_text("\n".join(json.dumps(e) for e in events[mode]))
        write_json(mode_dir / "run_summary.json", {"mode": mode})
        if rewards.get(mode) is not None:
            write_json(mode_dir / "verifier" / "reward.json", {"reward": rewards[mode]})
        entries.append({"mode": mode, "record_dir": str(mode_dir.relative_to(tmp_path))})
    write_json(tmp_path / "run_plan.json", {"entries": entries})
    return tmp_path


def test_recovered_failures_are_not_a_failure_topic_but_retries_are(tmp_path):
    failing = _codex_command("ls /mnt/data", 2, "ls: cannot access '/mnt/data': No such file or directory")
    root = _two_arm_root(
        tmp_path,
        {"with_skills": [failing, _codex_command("python job.py", 0)], "without_skills": [_codex_command("python job.py", 0)]},
        {"with_skills": 1, "without_skills": 1},
    )
    assert rca.seed_failure_context(root, "with_skills") is None  # the run passed: the agent recovered
    retry = rca.seed_retry_context(root, "with_skills")
    assert retry is not None and "1 failed command" in retry["headline"] and "/mnt/data" in retry["headline"]
    assert rca.seed_retry_context(root, "without_skills") is None


def test_no_uplift_topic_when_both_arms_reach_the_same_outcome(tmp_path):
    ok = [_codex_command("python job.py", 0)]
    same = _two_arm_root(tmp_path / "same", {"with_skills": ok, "without_skills": ok}, {"with_skills": 0, "without_skills": 0})
    seed = rca.seed_no_uplift_context(same, "with_skills")
    assert seed is not None and "both failed" in seed["headline"]
    differ = _two_arm_root(tmp_path / "differ", {"with_skills": ok, "without_skills": ok}, {"with_skills": 1, "without_skills": 0})
    assert rca.seed_no_uplift_context(differ, "with_skills") is None


def test_follow_ups_and_gap_closing_deepen_the_investigation(tmp_path):
    root = _two_arm_root(
        tmp_path,
        {"with_skills": [_codex_command("python job.py", 0)] * 2, "without_skills": [_codex_command("python job.py", 0)]},
        {"with_skills": 1, "without_skills": 1},
    )
    (root / "context" / "skills").mkdir(parents=True)
    answers = iter(
        [
            # The first answer admits a gap; the harness asks to close it before following up.
            {"answer": "The agent guessed the path. I did not open the skill files.", "conclusion": "Guesswork."},
            {"answer": "No skill mentions /mnt/data.", "conclusion": "Guesswork, not guidance."},
            {"answer": "SKILL.md says nothing about data paths; unclear for this case.", "conclusion": None},
            {"answer": "Exploration 40s vs 10s.", "conclusion": None},
            {"answer": "Add to SKILL.md: data lives under ./data.", "conclusion": None},
        ]
    )
    prompts = []

    def invoker(prompt, cwd):
        prompts.append(prompt)
        if "Write the final root-cause analysis" in prompt:
            return "### Verdict\n\nGuesswork.\n\n### Fix\n\n- **Skill:** `SKILL.md` — say where the data is."
        return json.dumps({"evidence": [], "next_question": None, **next(answers)})

    report = rca.run_investigation(root, "with_skills", invoker, topic="no_uplift", agent_name="fake")
    assert report is not None
    assert "Close this gap" in prompts[1] and "I did not open the skill files." in prompts[1]
    assert "Audit the proposed causal chain" in prompts[2]
    assert "Where did the time and tokens go" in prompts[3]
    assert "exact edit" in prompts[4]
    assert "### Fix" in prompts[5] and "### Skill guidance" in prompts[5]
    assert "context/skills/" in prompts[0]  # the investigator is pointed at the skills


def test_gap_follow_ups_are_bounded():
    step = rca.InvestigationStep(question="q", answer="This is unproven.")
    assert rca.gap_question(step) is not None
    assert rca.gap_question(rca.InvestigationStep(question="q", answer="Verified in both runs.")) is None
    assert rca.MAX_GAP_FOLLOWUPS == 2


def test_follow_ups_only_for_the_with_skills_run():
    assert rca.followup_questions({"mode": "without_skills", "topic": "slowdown"}) == []
    assert len(rca.followup_questions({"mode": "with_skills", "topic": "failure"})) == 2
    assert len(rca.followup_questions({"mode": "with_skills", "topic": "tokens"})) == 3


# ---------- one writer per run ----------


def test_a_rebuild_and_diagnostics_never_overlap(tmp_path, monkeypatch):
    import multiprocessing

    from skill_uplift.adapters import bench
    from skill_uplift.runlock import run_lock

    run = tmp_path / "run"
    run.mkdir()
    (run / "task_input.json").write_text("{}")  # a skill-uplift run folder
    ready, release = multiprocessing.Event(), multiprocessing.Event()
    holder = multiprocessing.get_context("fork").Process(target=_hold_lock, args=(str(run), ready, release))
    holder.start()
    try:
        assert ready.wait(10)
        monkeypatch.setattr(bench, "_build_result_root", lambda *a: pytest.fail("rebuilt while diagnostics held the run"))
        with pytest.raises(SystemExit, match="busy .*running claude diagnostics"):
            bench.build_result_root(run)
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat-test-token-0123456789")
        with pytest.raises(SystemExit, match="busy"):
            diagnostics.diagnose(run)
    finally:
        release.set()
        holder.join(10)
    with run_lock(run, "next"):  # free again once the holder finishes
        pass


def _hold_lock(run, ready, release):
    from skill_uplift.runlock import run_lock

    with run_lock(Path(run), "running claude diagnostics"):
        ready.set()
        release.wait(10)


def test_the_lock_is_not_shared_with_other_threads(tmp_path):
    import threading

    from skill_uplift.runlock import run_lock

    outcome = []

    def second_writer():
        try:
            with run_lock(tmp_path, "rebuild"):
                outcome.append("entered")
        except SystemExit as exc:
            outcome.append(str(exc))

    with run_lock(tmp_path, "diagnostics"):
        thread = threading.Thread(target=second_writer)
        thread.start()
        thread.join(10)
    assert outcome and "busy" in outcome[0]


def test_report_out_inside_bench_is_rejected_before_writing(tmp_path, monkeypatch):
    from skill_uplift import __main__ as cli

    # This run's full report, and another run's: --out may point into neither.
    for source, target in (("run", "run"), ("run_a", "run_b")):
        (tmp_path / source).mkdir(exist_ok=True)
        (tmp_path / target / "bench").mkdir(parents=True, exist_ok=True)
        (tmp_path / target / "task_input.json").write_text("{}")  # a skill-uplift run folder
        full = tmp_path / target / "bench" / "benchmark_insights.md"
        full.write_text("full report")
        monkeypatch.setattr("sys.argv", ["skill_uplift", "report", str(tmp_path / source), "--out", str(full)])
        with pytest.raises(SystemExit, match="must not be inside"):
            cli.main()
        assert full.read_text() == "full report"


def test_a_linked_lock_file_is_refused(tmp_path):
    from skill_uplift.runlock import LOCK_FILE, run_lock

    target = tmp_path / "target"
    target.write_text("keep")
    (tmp_path / LOCK_FILE).symlink_to(target)
    with pytest.raises(OSError):
        with run_lock(tmp_path, "x"):
            pass
    assert target.read_text() == "keep"


def test_out_is_rejected_in_a_report_being_built_but_not_elsewhere(tmp_path, monkeypatch):
    from skill_uplift import __main__ as cli

    run = tmp_path / "run"
    (run / "bench" / "context").mkdir(parents=True)  # mid-build: staged, no run_plan.json yet
    (run / "task_input.json").write_text("{}")
    prompt = run / "bench" / "context" / "task_prompt.md"
    prompt.write_text("the prompt")
    monkeypatch.setattr("sys.argv", ["skill_uplift", "report", str(run), "--out", str(prompt)])
    with pytest.raises(SystemExit, match="must not be inside"):
        cli.main()
    assert prompt.read_text() == "the prompt"

    # An unrelated folder holding some experiment's run_plan.json is not a managed report.
    other = tmp_path / "exports"
    other.mkdir()
    (other / "run_plan.json").write_text("{}")
    rendered = []
    monkeypatch.setattr(cli, "render", lambda run_dir: rendered.append(run_dir) or "summary")
    monkeypatch.setattr("sys.argv", ["skill_uplift", "report", str(run), "--out", str(other / "summary.md"), "--no-bench"])
    cli.main()
    assert (other / "summary.md").read_text() == "summary"


def test_harness_report_writers_hold_the_run_lock(tmp_path):
    import multiprocessing

    from skill_uplift.analysis.harness.host import runner
    from skill_uplift.runlock import managed_run_dir

    run = tmp_path / "run"
    (run / "bench").mkdir(parents=True)
    (run / "bench" / "run_plan.json").write_text('{"entries": []}')
    (run / "task_input.json").write_text("{}")
    assert managed_run_dir(run / "bench") == run.resolve()
    assert managed_run_dir(tmp_path / "plain-result-root") is None  # agent-skills-bench layout: no lock
    ready, release = multiprocessing.Event(), multiprocessing.Event()
    holder = multiprocessing.get_context("fork").Process(target=_hold_lock, args=(str(run), ready, release))
    holder.start()
    try:
        assert ready.wait(10)
        with pytest.raises(SystemExit, match="busy"):
            runner.run_report([str(run / "bench")])
    finally:
        release.set()
        holder.join(10)


def _managed_run(tmp_path):
    run = tmp_path / "run"
    (run / "bench").mkdir(parents=True)
    (run / "bench" / "run_plan.json").write_text('{"entries": []}')
    (run / "bench" / "benchmark_insights.md").write_text("full report")
    (run / "task_input.json").write_text("{}")
    return run


def test_harness_pair_refuses_a_managed_report_before_cleanup(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from skill_uplift.analysis.harness.host import runner

    run = _managed_run(tmp_path)
    monkeypatch.setattr(runner, "parse_host_cli_options", lambda argv, command: SimpleNamespace())
    monkeypatch.setattr(runner, "comparison_result_root", lambda options: run / "bench")
    monkeypatch.setattr(runner, "clean_pair_result_root", lambda root: pytest.fail("cleaned a managed report"))
    with pytest.raises(SystemExit, match="must not be inside"):
        runner.run_pair(["--output-dir", str(run / "bench")])
    assert (run / "bench" / "run_plan.json").is_file() and (run / "bench" / "benchmark_insights.md").is_file()


def test_diagnostics_refuse_a_saved_report_without_its_run_folder(tmp_path, monkeypatch):
    archived = tmp_path / "archive"
    (archived / "bench").mkdir(parents=True)
    (archived / "bench" / "run_plan.json").write_text('{"entries": []}')
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat-test-token-0123456789")
    with pytest.raises(SystemExit, match="not a skill-uplift run folder"):
        diagnostics.diagnose(archived)


def test_insights_collect_evidence_under_the_source_runs_lock(tmp_path, monkeypatch):
    from skill_uplift.analysis.harness.reports import benchmark_insights
    from skill_uplift.runlock import run_lock

    run = _managed_run(tmp_path)
    held = []

    def collect(root):
        try:
            with run_lock(run, "probe"):
                held.append(False)
        except SystemExit:
            held.append(True)  # the source run is locked while evidence is collected
        return {}

    monkeypatch.setattr(benchmark_insights, "collect_benchmark_runs", collect)
    monkeypatch.setattr(benchmark_insights, "benchmark_report", lambda root, runs: "report")
    monkeypatch.setattr("sys.argv", ["benchmark_insights", str(run / "bench")])
    benchmark_insights.main()
    assert held == [True]


# ---------- write discipline for RUN/bench ----------


def test_no_new_result_tree_inside_a_runs_report(tmp_path):
    from skill_uplift.analysis.harness.scenario_run_plan import ScenarioCompilation

    run = _managed_run(tmp_path)
    plan = (run / "bench" / "run_plan.json").read_text()
    with pytest.raises(SystemExit, match="must not be inside"):
        ScenarioCompilation(scenario={}, run_plan={"entries": []}).write(run / "bench")  # the scenario compiler's writer
    assert (run / "bench" / "run_plan.json").read_text() == plan


def test_report_writes_need_the_run_lock_in_this_thread(tmp_path):
    import threading

    from skill_uplift.analysis.harness.common import write_json_atomic
    from skill_uplift.runlock import UnlockedWrite, run_lock

    run = _managed_run(tmp_path)
    target = run / "bench" / "records" / "x.json"
    with pytest.raises(UnlockedWrite):
        write_json_atomic(target, {})  # any copied command writing without the lock
    write_json_atomic(tmp_path / "elsewhere" / "x.json", {})  # outside a run's report: unrestricted
    other_thread = []
    with run_lock(run, "test"):
        write_json_atomic(target, {"ok": 1})
        thread = threading.Thread(target=lambda: _try_write(write_json_atomic, target, other_thread))
        thread.start()
        thread.join(10)
    assert json.loads(target.read_text()) == {"ok": 1}
    assert other_thread == ["refused"]  # holding the lock in one thread does not license another


def _try_write(writer, target, outcome):
    from skill_uplift.runlock import UnlockedWrite

    try:
        writer(target, {"other": 1})
        outcome.append("written")
    except UnlockedWrite:
        outcome.append("refused")


def _child_write(target, go, result):
    from skill_uplift.analysis.harness.common import write_json_atomic
    from skill_uplift.runlock import UnlockedWrite

    go.wait(10)
    try:
        write_json_atomic(Path(target), {"child": 1})
        result.put("written")
    except UnlockedWrite:
        result.put("refused")


def test_a_forked_child_does_not_inherit_write_authorization(tmp_path):
    import multiprocessing

    from skill_uplift.runlock import run_lock

    run = _managed_run(tmp_path)
    target = run / "bench" / "records" / "x.json"
    ctx = multiprocessing.get_context("fork")
    go, result = ctx.Event(), ctx.Queue()
    with run_lock(run, "parent"):
        child = ctx.Process(target=_child_write, args=(str(target), go, result))
        child.start()
    with run_lock(run, "parent again"):  # released and re-acquired: the child holds nothing
        go.set()
        outcome = result.get(timeout=10)
    child.join(10)
    assert outcome == "refused" and not target.exists()


def test_standalone_events_parser_takes_the_run_lock(tmp_path, monkeypatch):
    import multiprocessing

    from skill_uplift.analysis.harness import events

    run = _managed_run(tmp_path)
    record = run / "bench" / "records" / "mode=with_skills"
    record.mkdir(parents=True)
    (record / "agent_events.jsonl").write_text("")
    usage = record / "agent_usage.json"
    usage.write_text('{"kept": 1}')
    ready, release = multiprocessing.Event(), multiprocessing.Event()
    holder = multiprocessing.get_context("fork").Process(target=_hold_lock, args=(str(run), ready, release))
    holder.start()
    try:
        assert ready.wait(10)
        argv = ["events", "parse", str(record / "agent_events.jsonl"), str(usage), str(record / "agent_activity.json")]
        monkeypatch.setattr("sys.argv", argv)
        with pytest.raises(SystemExit, match="busy"):
            events.main()
        assert usage.read_text() == '{"kept": 1}'
    finally:
        release.set()
        holder.join(10)
    events.main()  # free now: written through the shared writer
    assert json.loads(usage.read_text()) != {"kept": 1}


def test_an_unreadable_run_plan_omits_only_the_attempts_footer(tmp_path):
    run = _managed_run(tmp_path)
    (run / "bench" / "run_plan.json").write_text('{"entries": [')  # truncated
    assert diagnostics.attempt_diagnostics_section(run / "bench") == ""


def test_an_atomic_write_through_a_link_inside_a_report_needs_the_lock(tmp_path):
    from skill_uplift.analysis.harness.common import write_json_atomic
    from skill_uplift.runlock import UnlockedWrite

    run = _managed_run(tmp_path)
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    link = run / "bench" / "linked.json"
    link.symlink_to(outside)  # the entry is in bench/; its target is not
    with pytest.raises(UnlockedWrite):
        write_json_atomic(link, {"x": 1})
    assert link.is_symlink() and outside.read_text() == "{}"


def test_a_link_outside_pointing_into_a_report_is_managed_too(tmp_path):
    from skill_uplift.runlock import managed_run_dir

    run = _managed_run(tmp_path)
    link = tmp_path / "summary.md"
    link.symlink_to(run / "bench" / "benchmark_insights.md")  # a plain write follows it into bench/
    assert managed_run_dir(link) == run.resolve()


def test_command_lock_considers_only_path_arguments(tmp_path, monkeypatch):
    from skill_uplift.runlock import command_lock

    run = _managed_run(tmp_path)
    monkeypatch.chdir(run / "bench")  # a string like "summary" would resolve inside bench/
    import multiprocessing

    ready, release = multiprocessing.Event(), multiprocessing.Event()
    holder = multiprocessing.get_context("fork").Process(target=_hold_lock, args=(str(run), ready, release))
    holder.start()
    try:
        assert ready.wait(10)
        with command_lock(["summary", tmp_path / "out.json"], "records summary"):  # no run is locked
            pass
    finally:
        release.set()
        holder.join(10)


def test_non_object_plan_entries_are_skipped_in_the_footer(tmp_path):
    run = _managed_run(tmp_path)
    (run / "bench" / "run_plan.json").write_text(json.dumps({"entries": [None, {"mode": "with_skills", "record_dir": "r1"}]}))
    assert diagnostics.attempt_diagnostics_section(run / "bench") == ""


def test_a_link_between_two_reports_needs_both_runs_locked(tmp_path, monkeypatch):
    import multiprocessing

    from skill_uplift.analysis.harness.reports import benchmark_insights
    from skill_uplift.runlock import managed_run_dirs

    run_a, run_b = _managed_run(tmp_path / "a"), _managed_run(tmp_path / "b")
    link = run_a / "bench" / "insights_link.md"
    link.symlink_to(run_b / "bench" / "benchmark_insights.md")  # output link from run A into run B
    assert set(managed_run_dirs(link)) == {run_a.resolve(), run_b.resolve()}
    ready, release = multiprocessing.Event(), multiprocessing.Event()
    holder = multiprocessing.get_context("fork").Process(target=_hold_lock, args=(str(run_b), ready, release))
    holder.start()
    try:
        assert ready.wait(10)  # run B's diagnostics hold its lock
        monkeypatch.setattr(benchmark_insights, "collect_benchmark_runs", lambda root: {})
        monkeypatch.setattr(benchmark_insights, "benchmark_report", lambda root, runs: "from run A")
        monkeypatch.setattr("sys.argv", ["benchmark_insights", str(run_a / "bench"), "--output", str(link)])
        with pytest.raises(SystemExit, match="busy"):
            benchmark_insights.main()
        assert (run_b / "bench" / "benchmark_insights.md").read_text() == "full report"
    finally:
        release.set()
        holder.join(10)


def test_generated_report_files_are_never_written_through_a_link(tmp_path):
    from skill_uplift.runlock import UnlockedWrite, run_lock, write_report_file

    run_a, run_b = _managed_run(tmp_path / "a"), _managed_run(tmp_path / "b")
    fixed_name = run_a / "bench" / "metrics_report.md"
    fixed_name.symlink_to(run_b / "bench" / "benchmark_insights.md")  # planted: A's report file links into B
    with run_lock(run_a, "rendering A"):  # A's writer holds only A
        with pytest.raises(UnlockedWrite):
            write_report_file(fixed_name, "A's metrics")
    assert (run_b / "bench" / "benchmark_insights.md").read_text() == "full report"
    with run_lock(run_a, "rendering A"), run_lock(run_b, "and B"):
        write_report_file(fixed_name, "A's metrics")
    assert not fixed_name.is_symlink() and fixed_name.read_text() == "A's metrics"
    assert (run_b / "bench" / "benchmark_insights.md").read_text() == "full report"  # B untouched either way


def test_no_writer_may_replace_a_lock_file(tmp_path, monkeypatch):
    from skill_uplift.analysis.harness.reports import benchmark_insights
    from skill_uplift.runlock import LOCK_FILE, UnlockedWrite, write_report_file

    run_a, run_b = _managed_run(tmp_path / "a"), _managed_run(tmp_path / "b")
    lock_b = run_b / LOCK_FILE
    lock_b.write_text("running claude diagnostics, pid 1")
    with pytest.raises(UnlockedWrite, match="reserved"):
        write_report_file(lock_b, "export")
    monkeypatch.setattr(benchmark_insights, "collect_benchmark_runs", lambda root: {})
    monkeypatch.setattr(benchmark_insights, "benchmark_report", lambda root, runs: "export")
    monkeypatch.setattr("sys.argv", ["benchmark_insights", str(run_a / "bench"), "--output", str(lock_b)])
    with pytest.raises(UnlockedWrite, match="reserved"):
        benchmark_insights.main()
    assert lock_b.read_text() == "running claude diagnostics, pid 1"


def test_regenerated_reports_keep_their_mode_and_new_ones_follow_the_umask(tmp_path):
    import stat

    from skill_uplift.runlock import run_lock, write_report_file

    run = _managed_run(tmp_path)
    existing = run / "bench" / "benchmark_insights.md"
    existing.chmod(0o644)
    old_umask = os.umask(0o022)
    try:
        with run_lock(run, "refresh"):
            write_report_file(existing, "refreshed")
            write_report_file(run / "bench" / "new_report.md", "new")
    finally:
        os.umask(old_umask)
    assert stat.S_IMODE(existing.stat().st_mode) == 0o644
    assert stat.S_IMODE((run / "bench" / "new_report.md").stat().st_mode) == 0o644


def test_report_writes_never_change_the_process_umask(tmp_path, monkeypatch):
    from skill_uplift.runlock import run_lock, write_report_file

    run = _managed_run(tmp_path)
    calls = []
    monkeypatch.setattr(os, "umask", lambda *a: calls.append(a) or 0o022)
    with run_lock(run, "refresh"):
        write_report_file(run / "bench" / "new_report.md", "new")
    assert calls == []  # the OS applies the umask when the temp file is created


def test_a_refresh_keeps_the_reports_group(tmp_path):
    import grp

    from skill_uplift.runlock import run_lock, write_report_file

    run = _managed_run(tmp_path)
    report = run / "bench" / "benchmark_insights.md"
    other = next((g for g in os.getgroups() if g != os.stat(report.parent).st_gid), None)
    if other is None:
        pytest.skip("needs membership in a second group")
    os.chown(report, -1, other)
    report.chmod(0o640)
    with run_lock(run, "refresh"):
        write_report_file(report, "refreshed")
    assert os.stat(report).st_gid == other and (os.stat(report).st_mode & 0o777) == 0o640


def test_a_new_status_file_is_private(tmp_path):
    import stat

    old_umask = os.umask(0o022)
    try:
        (tmp_path / "bench").mkdir()
        diagnostics._write_status(tmp_path / "bench", {"status": "running"})
    finally:
        os.umask(old_umask)
    assert stat.S_IMODE((tmp_path / "bench" / "diagnostics_status.json").stat().st_mode) == 0o600


def test_a_failed_temp_file_setup_leaves_no_file_or_descriptor(tmp_path, monkeypatch):
    from skill_uplift import runlock

    target = tmp_path / "report.md"
    target.write_text("old\n")
    opened = []
    real_open = os.open

    def recording_open(*args, **kwargs):
        fd = real_open(*args, **kwargs)
        opened.append(fd)
        return fd

    def failing_fchmod(fd, mode):
        raise OSError("injected")

    monkeypatch.setattr(runlock.os, "open", recording_open)
    monkeypatch.setattr(runlock.os, "fchmod", failing_fchmod)
    with pytest.raises(OSError, match="injected"):
        runlock.replacement_temp(target)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["report.md"]
    assert len(opened) == 1
    with pytest.raises(OSError):
        os.fstat(opened[0])


def test_a_failed_status_write_leaves_no_temp_file(tmp_path, monkeypatch):
    def failing_replace(src, dst):
        raise OSError("injected")

    (tmp_path / "bench").mkdir()
    monkeypatch.setattr(diagnostics.os, "replace", failing_replace)
    with pytest.raises(OSError, match="injected"):
        diagnostics._write_status(tmp_path / "bench", {"status": "running"})
    assert list((tmp_path / "bench").iterdir()) == []


def test_a_private_report_is_never_staged_with_wider_permissions(tmp_path, monkeypatch):
    import stat

    from skill_uplift import runlock

    target = tmp_path / "report.md"
    target.write_text("old\n")
    target.chmod(0o600)
    staged_modes = []
    real_fchmod = os.fchmod
    real_fchown = os.fchown

    def recording_fchown(fd, uid, gid):
        staged_modes.append(stat.S_IMODE(os.fstat(fd).st_mode))
        return real_fchown(fd, uid, gid)

    def recording_fchmod(fd, mode):
        staged_modes.append(stat.S_IMODE(os.fstat(fd).st_mode))
        return real_fchmod(fd, mode)

    monkeypatch.setattr(runlock.os, "fchown", recording_fchown)
    monkeypatch.setattr(runlock.os, "fchmod", recording_fchmod)
    old_umask = os.umask(0o022)
    try:
        fd, tmp = runlock.replacement_temp(target)
    finally:
        os.umask(old_umask)
    os.close(fd)
    assert staged_modes and all(mode & 0o077 == 0 for mode in staged_modes), staged_modes
    assert stat.S_IMODE(tmp.stat().st_mode) == 0o600


def test_a_report_whose_group_cannot_be_kept_is_not_refreshed(tmp_path, monkeypatch):
    from skill_uplift import runlock

    target = tmp_path / "report.md"
    target.write_text("old\n")
    target.chmod(0o640)
    real_fstat = os.fstat
    other_gid = target.stat().st_gid + 1

    class _OtherGroup:
        def __init__(self, result):
            self._result = result

        def __getattr__(self, name):
            return other_gid if name == "st_gid" else getattr(self._result, name)

    def failing_fchown(fd, uid, gid):
        raise PermissionError("injected")

    # The temp file lands in another group (the folder's default) and cannot be moved back.
    monkeypatch.setattr(runlock.os, "fstat", lambda fd: _OtherGroup(real_fstat(fd)))
    monkeypatch.setattr(runlock.os, "fchown", failing_fchown)
    with pytest.raises(PermissionError, match="group"):
        runlock.write_report_file(target, "new\n")
    assert target.read_text() == "old\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["report.md"]


def test_a_failed_refresh_keeps_a_link_at_the_report_name(tmp_path, monkeypatch):
    from skill_uplift import runlock

    real = tmp_path / "shared.md"
    real.write_text("old\n")
    link = tmp_path / "report.md"
    link.symlink_to(real)

    class _DiskFull:
        def __init__(self, stream):
            self._stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._stream.close()

        def write(self, text):
            raise OSError(28, "No space left on device")

    real_fdopen = os.fdopen
    monkeypatch.setattr(runlock.os, "fdopen", lambda *a, **k: _DiskFull(real_fdopen(*a, **k)))
    with pytest.raises(OSError, match="No space"):
        runlock.write_report_file(link, "new\n")
    assert link.is_symlink() and real.read_text() == "old\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["report.md", "shared.md"]


def _case_insensitive(folder):
    probe = folder / "case-probe"
    probe.write_text("")
    try:
        return (folder / "CASE-PROBE").exists()
    finally:
        probe.unlink()


def test_a_case_alias_of_bench_still_needs_the_runs_lock(tmp_path):
    from skill_uplift.runlock import UnlockedWrite, managed_run_dirs, run_lock, write_report_file

    run = _managed_run(tmp_path)
    if not _case_insensitive(tmp_path):
        pytest.skip("needs a case-insensitive filesystem")
    alias = run / "BENCH" / "benchmark_insights.md"
    assert managed_run_dirs(alias) == [run.resolve()]
    with pytest.raises(UnlockedWrite):
        write_report_file(alias, "unlocked\n")
    assert (run / "bench" / "benchmark_insights.md").read_text() == "full report"
    with run_lock(run, "test"):
        write_report_file(alias, "locked\n")
    assert (run / "bench" / "benchmark_insights.md").read_text() == "locked\n"


def test_an_alias_of_the_lock_file_is_refused(tmp_path):
    from skill_uplift.runlock import LOCK_FILE, UnlockedWrite, refuse_lock_file, run_lock

    run = _managed_run(tmp_path)
    with run_lock(run, "test"):
        pass
    # A second name for the same file (an uppercase spelling on a case-insensitive
    # filesystem is one; a hard link is the portable equivalent).
    os.link(run / LOCK_FILE, run / "lock-alias")
    with pytest.raises(UnlockedWrite):
        refuse_lock_file(run / "lock-alias")
    if _case_insensitive(tmp_path):
        with pytest.raises(UnlockedWrite):
            refuse_lock_file(run / LOCK_FILE.upper())


def test_two_spellings_of_one_run_take_its_lock_once(tmp_path):
    from skill_uplift.runlock import command_lock, write_report_file

    run = _managed_run(tmp_path)
    if not _case_insensitive(tmp_path):
        pytest.skip("needs a case-insensitive filesystem")
    upper = tmp_path / "RUN"
    with command_lock([run / "bench", upper / "bench" / "out.md"], "test"):
        write_report_file(upper / "bench" / "benchmark_insights.md", "locked\n")
    assert (run / "bench" / "benchmark_insights.md").read_text() == "locked\n"


def test_a_link_to_a_run_is_the_same_run_for_the_lock(tmp_path):
    from skill_uplift.runlock import command_lock, run_lock, write_report_file

    run = _managed_run(tmp_path)
    alias = tmp_path / "alias"
    alias.symlink_to(run)
    with command_lock([run / "bench", alias / "bench"], "test"):
        pass
    with run_lock(alias, "test"):
        write_report_file(run / "bench" / "benchmark_insights.md", "locked\n")
    assert (run / "bench" / "benchmark_insights.md").read_text() == "locked\n"


def test_a_run_inside_another_runs_report_cannot_be_locked(tmp_path):
    from skill_uplift.runlock import run_lock

    outer = _managed_run(tmp_path)
    nested = _managed_run(outer / "bench")
    with pytest.raises(SystemExit, match="inside the full report"):
        with run_lock(nested, "running claude diagnostics"):
            pass
    assert not (nested / ".skill-uplift.lock").exists()
    with run_lock(outer, "rebuild"):  # the enclosing run is unaffected
        pass
