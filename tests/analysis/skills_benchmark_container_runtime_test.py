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


def test_agent_config_rejects_prompt_text_placeholder(tmp_path):
    from skill_uplift.analysis.harness.agents.config import AgentConfig

    config_path = tmp_path / "unsafe.yaml"
    config_path.write_text(
        json.dumps(
            {
                "name": "unsafe",
                "display_name": "Unsafe Agent",
                "default_model": "default",
                "agent_home_env": "UNSAFE_HOME",
                "container_home": "/workspace/.unsafe",
                "launch": {"argv": ["unsafe", "run", "{prompt_text}"]},
            }
        ),
        encoding="utf-8",
    )

    try:
        AgentConfig.load(config_path)
    except ValueError as exc:
        assert "must not use {prompt_text}" in str(exc)
    else:
        raise AssertionError("agent adapter config must reject prompt_text injection paths")


def test_agent_config_rejects_file_arg_without_prompt_file_placeholder(tmp_path):
    from skill_uplift.analysis.harness.agents.config import AgentConfig

    config_path = tmp_path / "missing_prompt_file.yaml"
    config_path.write_text(
        json.dumps(
            {
                "name": "unsafe",
                "display_name": "Unsafe Agent",
                "default_model": "default",
                "agent_home_env": "UNSAFE_HOME",
                "container_home": "/workspace/.unsafe",
                "launch": {"argv": ["unsafe", "run"], "prompt_input_mode": "file_arg"},
                "skill_exposure": {"mechanism_type": "none"},
                "final_message": {"source_type": "not_available"},
                "events": {"parser": "generic_jsonl"},
                "usage": {"parser": "generic_cli_usage"},
                "activity": {"parser": "generic_jsonl_activity"},
                "exit": {"classifier": "generic_cli"},
            }
        ),
        encoding="utf-8",
    )

    try:
        AgentConfig.load(config_path)
    except ValueError as exc:
        assert "must include {prompt_file}" in str(exc)
    else:
        raise AssertionError("file_arg prompt delivery must include the prompt file in argv")


def test_codex_adapter_launch_spec_uses_prompt_file_without_prompt_text(tmp_path):
    from skill_uplift.analysis.harness.agents.base import AgentLaunchContext
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    result_dir = tmp_path / "results"
    workspace_dir = tmp_path / "workspace"
    prompt_file = tmp_path / "prompt.txt"
    result_dir.mkdir()
    workspace_dir.mkdir()
    prompt_file.write_text("Convert this job. Do not leak prompt text into argv.\n", encoding="utf-8")
    config = AgentLaunchContext(
        model="test-model",
        model_was_explicit=True,
        result_dir=result_dir,
        workspace_dir=workspace_dir,
        prompt_file=prompt_file,
        events_dest=result_dir / "agent_events.jsonl",
        stderr_dest=result_dir / "agent_stderr.txt",
        final_message_dest=result_dir / "agent_last_message.txt",
    )

    spec = load_agent_adapter("codex").launch_spec(config)

    rendered_argv = " ".join(spec.argv)
    assert spec.prompt_file == prompt_file
    assert spec.prompt_input_mode == "stdin"
    assert spec.final_message_dest == result_dir / "agent_last_message.txt"
    assert "{prompt_text}" not in rendered_argv
    assert "Convert this job" not in rendered_argv
    assert spec.argv[-1] == "-"
    assert spec.argv[-3:] == ["-m", "test-model", "-"]
    assert "--dangerously-bypass-approvals-and-sandbox" in spec.sandbox_flags
    assert spec.bypass_reason


def test_codex_adapter_runtime_env_sets_generic_agent_model_and_home(tmp_path):
    from types import SimpleNamespace

    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    agent_home = tmp_path / ".codex"
    env = load_agent_adapter("codex").runtime_env(
        SimpleNamespace(
            agent_model="test-model",
            agent_home=agent_home,
            model_was_explicit=True,
        )
    )

    assert env["BENCHMARK_AGENT"] == "codex"
    assert env["BENCHMARK_AGENT_MODEL"] == "test-model"
    assert env["CODEX_HOME"] == "/workspace/.codex"


































