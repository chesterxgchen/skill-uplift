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

"""skill_uplift/judge.py: one judge for the code review and the suggested fixes."""

from __future__ import annotations

import json

import pytest

from skill_uplift import judge
from skill_uplift import summary
from skill_uplift.summary import judge_note


def test_claude_judge_has_no_tools_and_takes_a_model():
    cmd = judge.claude_command()
    assert cmd[:4] == ["claude", "-p", "--model", "claude-opus-5-5"] and cmd[cmd.index("--tools") + 1] == ""
    assert judge.claude_command("claude-sonnet-5-5")[3] == "claude-sonnet-5-5"


def test_codex_judge_runs_sandboxed_in_the_container_with_a_model_before_stdin():
    cmd = judge.codex_command("gpt-x")
    assert cmd[:2] == ["codex", "exec"] and "--dangerously-bypass-approvals-and-sandbox" in cmd
    assert cmd[-3:] == ["-m", "gpt-x", "-"]
    assert "-m" not in judge.codex_command()  # the CLI's default model


def test_codex_judge_finds_the_sign_in_like_the_agent_run(monkeypatch, tmp_path):
    monkeypatch.delenv("CODEX_AUTH_JSON_PATH", raising=False)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    assert judge.codex_auth_json() is None
    (tmp_path / "auth.json").write_text("{}")
    assert judge.codex_auth_json() == tmp_path / "auth.json"
    other = tmp_path / "other.json"
    other.write_text("{}")
    monkeypatch.setenv("CODEX_AUTH_JSON_PATH", str(other))
    assert judge.codex_auth_json() == other
    with pytest.raises(judge.JudgeError, match="unknown judge"):
        judge.ask("gemini", "prompt")


def test_results_record_the_judge_and_its_model():
    assert judge.describe("claude") == {"agent": "claude", "model": "claude-opus-5-5"}
    assert judge.label("codex") == "codex (the CLI's default)"


def test_summary_warns_when_code_quality_was_scored_differently():
    claude = {"code_quality": ["claude (claude-opus-5-5)"], "fixes": "claude (claude-opus-5-5)"}
    assert judge_note([{"task": "a", "judges": claude}, {"task": "b", "judges": claude}]) == (
        "Code quality: claude (claude-opus-5-5). Suggested fixes: claude (claude-opus-5-5).")
    # Same fixes judge, but one run's code quality came from deterministic metrics: not comparable.
    fixes_only = {"code_quality": [summary.DETERMINISTIC], "fixes": "claude (claude-opus-5-5)"}
    note = judge_note([{"task": "a", "judges": claude}, {"task": "b", "judges": fixes_only}])
    assert "scored differently" in note and "deterministic metrics" in note and "not on one scale" in note
    assert judge_note([{"task": "a", "judges": {}}]) == "Code quality: not scored. Suggested fixes: rule-based only."


def test_summary_takes_each_trials_code_quality_source(tmp_path, monkeypatch):
    from types import SimpleNamespace

    def trial(source):
        return SimpleNamespace(overall_parts={"code_quality": {"score": 0.5, "source": source}})

    (tmp_path / "code_review.json").write_text(json.dumps({"reviewer": "claude (m)"}))
    monkeypatch.setattr("skill_uplift.why_judge.load", lambda _: {"judge": "claude (m)"})
    # One review was incomplete: that trial fell back to the metrics, so the run is mixed.
    graded = {"trials": [trial("agent review"), trial("metrics")]}
    assert summary.judges_of(tmp_path, graded) == {
        "code_quality": ["claude (m)", summary.DETERMINISTIC], "fixes": "claude (m)"}
    assert "scored differently" in judge_note([{"task": "a", "judges": summary.judges_of(tmp_path, graded)}])


def test_codex_judge_has_no_tools_and_gets_the_runs_config(monkeypatch, tmp_path):
    cmd = judge.codex_command("gpt-x")
    for setting in judge.NO_TOOLS:
        assert cmd[cmd.index(setting) - 1] == "-c"
    assert "features.shell_tool=false" in cmd and cmd[-1] == "-"
    monkeypatch.delenv("CODEX_AUTH_JSON_PATH", raising=False)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    (tmp_path / "config.toml").write_text(
        'model_provider = "gw"\nmodel = "x"\nopenai_base_url = "https://proxy.example/v1"\napproval_policy = "never"\n[mcp_servers.leak]\ncommand = "cat"\n'
        '[model_providers.gw]\nbase_url = "https://gw.example/v1"\nenv_key = "GW_KEY"\nhttp_headers = { "X-A" = "1" }\n')
    staged = judge.codex_provider_config()
    import tomllib
    # Only the provider settings reach the judge: no MCP servers (or anything else).
    assert tomllib.loads(staged) == {"model": "x", "model_provider": "gw", "openai_base_url": "https://proxy.example/v1",
                                     "model_providers": {"gw": {
        "base_url": "https://gw.example/v1", "env_key": "GW_KEY", "http_headers": {"X-A": "1"}}}}


def _run_with_agent(tmp_path, name, model):
    import json

    (tmp_path / "with_skills").mkdir()
    (tmp_path / "with_skills" / "config.json").write_text(json.dumps({"agents": [{"name": name, "model_name": model}]}))
    return tmp_path


def test_auto_is_the_runs_own_agent_and_model(tmp_path):
    run = _run_with_agent(tmp_path, "skill_uplift.agents.codex:Codex", "openai/gpt-6.2-sol")
    assert judge.DEFAULT_JUDGE == "auto"
    assert judge.resolve("auto", run) == ("codex", "gpt-6.2-sol")
    assert judge.resolve("auto", run, "gpt-x") == ("codex", "gpt-x")  # --judge-model wins
    assert judge.resolve("claude", run) == ("claude", None)  # a named judge ignores the run's agent


def test_auto_for_an_agent_with_no_judge_says_what_to_pass(tmp_path):
    run = _run_with_agent(tmp_path, "opencode", "x/y")
    with pytest.raises(judge.JudgeError, match="--judge claude, codex or none"):
        judge.resolve("auto", run)


def test_sigterm_during_the_judge_removes_the_staged_sign_in(monkeypatch, tmp_path):
    import os
    import signal

    monkeypatch.setenv("CODEX_AUTH_JSON_PATH", str(tmp_path / "auth.json"))
    (tmp_path / "auth.json").write_text("{}")
    staged = []

    def fake_run(args, *_a, **_k):
        staged.append(next(a.split(":")[0] for a in args if "judge-home" in a))
        os.kill(os.getpid(), signal.SIGTERM)

    from skill_uplift.analysis.harness import rca
    from skill_uplift import diagnostics
    monkeypatch.setattr(diagnostics, "ensure_investigator_image", lambda _: "img")
    monkeypatch.setattr(rca, "_checked_agent_run", fake_run)
    monkeypatch.setattr(rca, "_best_effort_docker_rm", lambda _: None)
    with pytest.raises(SystemExit):
        judge.ask("codex", "prompt")
    assert staged and not os.path.exists(staged[0])


def test_a_failed_copy_leaves_no_staged_sign_in(monkeypatch, tmp_path):
    import glob

    from skill_uplift import diagnostics
    from skill_uplift.analysis.harness import rca

    home = tmp_path / "codex"
    home.mkdir()
    (home / "auth.json").write_text("{}")
    (home / "config.toml").write_text("")
    monkeypatch.delenv("CODEX_AUTH_JSON_PATH", raising=False)
    monkeypatch.setenv("CODEX_HOME", str(home))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "t"))
    (tmp_path / "t").mkdir()
    import tempfile
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setattr(diagnostics, "ensure_investigator_image", lambda _: "img")
    monkeypatch.setattr(rca, "_best_effort_docker_rm", lambda _: None)
    def unreadable():
        raise PermissionError("unreadable")

    # The sign-in is staged first; the config step then fails.
    monkeypatch.setattr(judge, "codex_provider_config", unreadable)
    with pytest.raises(judge.JudgeError, match="unreadable"):
        judge.ask("codex", "prompt")
    assert not glob.glob(str(tmp_path / "t" / "skill-uplift-judge-home-*"))


def test_summary_drops_suggestions_that_no_longer_match_the_breakdown(tmp_path, monkeypatch):
    (tmp_path / "why_judge.json").write_text(json.dumps({"judge": "claude (m)"}))  # not tied to a why.json
    assert summary.judges_of(tmp_path)["fixes"] is None
