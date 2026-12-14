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

import pytest

from skill_uplift import judge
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


def test_codex_judge_uses_the_container_with_a_key_and_the_host_sandbox_without(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    assert judge.codex_mode() == "container"
    monkeypatch.delenv("OPENAI_API_KEY")
    assert judge.codex_mode() == "host, read-only sandbox"
    host = judge.codex_command("gpt-x", str(tmp_path))
    assert host[host.index("--sandbox") + 1] == "read-only" and "--ignore-rules" in host
    assert host[host.index("--cd") + 1] == str(tmp_path) and host[-3:] == ["-m", "gpt-x", "-"]
    assert judge.describe("codex")["sandbox"] == "host, read-only sandbox"
    with pytest.raises(judge.JudgeError, match="unknown judge"):
        judge.ask("gemini", "prompt")


def test_results_record_the_judge_and_its_model():
    assert judge.describe("claude") == {"agent": "claude", "model": "claude-opus-5-5"}
    assert judge.label("codex") == "codex (the CLI's default)"


def test_summary_names_the_judge_and_flags_mixed_judges():
    one = [{"task": "a", "judges": ["claude (claude-opus-5-5)"]}, {"task": "b", "judges": ["claude (claude-opus-5-5)"]}]
    assert judge_note(one) == "Judge: claude (claude-opus-5-5)."
    mixed = one + [{"task": "c", "judges": ["codex (gpt-x)"]}, {"task": "d", "judges": []}]
    note = judge_note(mixed)
    assert "Judges differ" in note and "not on one scale" in note and "No judge for: d" in note
    assert judge_note([{"task": "a", "judges": []}]).startswith("Judge: none")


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
