import json

from skill_uplift.progress import describe, trial_phase


def test_trial_phases_follow_harbor_files(tmp_path):
    t = tmp_path / "task__abc"
    t.mkdir()
    assert trial_phase(t) == "starting environment"
    (t / "agent" / "setup").mkdir(parents=True)
    assert trial_phase(t) == "installing agent"
    (t / "agent" / "codex.txt").write_text("")
    assert trial_phase(t) == "running agent"
    (t / "verifier").mkdir()
    (t / "verifier" / "test-stdout.txt").write_text("")
    assert trial_phase(t) == "verifying"
    (t / "result.json").write_text(json.dumps({"verifier_result": {"rewards": {"reward": 1.0}}}))
    assert trial_phase(t) == "finished, reward 1"
    (t / "result.json").write_text(json.dumps({"exception_info": {"exception_type": "NetworkConnectionError"}}))
    assert trial_phase(t) == "failed: NetworkConnectionError"


def test_an_agent_that_logs_only_at_the_end_shows_as_running(tmp_path):
    t = tmp_path / "task__abc"
    (t / "agent" / "setup").mkdir(parents=True)
    (t / "trial.log").write_text("Running command: mkdir -p $CLAUDE_CONFIG_DIR/skills\n")
    assert trial_phase(t) == "installing agent"
    (t / "trial.log").write_text("Running command: mkdir -p x\nRunning command: printf x | claude --verbose "
                                 "--output-format=stream-json --print 2>&1 | tee /logs/agent/claude-code.txt\n")
    assert trial_phase(t) == "running agent"
    (t / "trial.log").write_text("Running command: CODEX_API_KEY= codex exec --json\n")
    assert trial_phase(t) == "running agent"


def test_run_summary_names_arm_and_waiting_trials(tmp_path):
    run = tmp_path / "20261212_140449-fedstats-tabular-codex-f1ZE"
    (run / "baseline" / "fedstats-tabular__abc").mkdir(parents=True)
    lines = describe(run, attempts=3)
    assert lines[0] == "fedstats-tabular: arm 1/2 (baseline), 0/3 trials finished"
    assert "starting environment" in lines[1] and lines[-1] == "    (2 waiting to start)"
    (run / "report.md").write_text("")
    assert describe(run, attempts=3) == ["fedstats-tabular: done (report.md written)"]
