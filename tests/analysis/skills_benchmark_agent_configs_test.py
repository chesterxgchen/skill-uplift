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
import re
from pathlib import Path

import pytest

BENCHMARK_ROOT = Path(__file__).resolve().parents[2] / "skill_uplift" / "analysis"  # copied package root


def test_codex_event_normalizer_returns_agent_event():
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    event = load_agent_adapter("codex").normalize_event('{"type": "turn", "message": "ok"}')

    assert event["type"] == "turn"
    assert event["message"] == "ok"
    assert re.match(r"\d{4}-\d{2}-\d{2}T", event["harness_timestamp"])


def test_an_agent_without_its_own_profile_uses_the_generic_harbor_profile():
    # skill-uplift: every agent runs under Harbor and is read from its trajectory.
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter("hermes")
    assert adapter.name == "hermes"
    assert adapter._cfg.events.parser == "claude_stream_json"
    try:
        load_agent_adapter("Not An Agent!")
    except ValueError as exc:
        assert "BENCHMARK_AGENT='Not An Agent!'" in str(exc)
    else:
        raise AssertionError("a name that is not an agent id should still be rejected")


def test_codex_agent_config_loads_parser_and_classifier_ids():
    from skill_uplift.analysis.harness.agents.config import AgentConfig

    config_path = BENCHMARK_ROOT / "config" / "agents" / "codex.yaml"

    config = AgentConfig.load(config_path)

    assert config.name == "codex"
    # skill-uplift builds every agent's events from Harbor's trajectory, so
    # Codex uses the same parsers as Claude.
    assert config.events.parser == "claude_stream_json"
    assert config.usage.parser == "claude_stream_usage"
    assert config.activity.parser == "claude_stream_activity"
    assert config.exit_classifier == "stderr_patterns"
    assert config.exit_config["rules"]
    assert "{prompt_text}" not in json.dumps(config.raw)


def test_codex_agent_config_mounts_workspace_policy_caches():
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter("codex")
    mounts = adapter.auth_mounts(type("HostConfig", (), {"host_agent_home": Path("/host/.codex")})())
    mounts_by_name = {mount.host_path.name: mount for mount in mounts}

    assert set(mounts_by_name) == {
        "auth.json",
        "config.toml",
        "cloud-config-bundle-cache.json",
        "cloud-requirements-cache.json",
    }
    for name in ("cloud-config-bundle-cache.json", "cloud-requirements-cache.json"):
        assert mounts_by_name[name].read_only
        assert mounts_by_name[name].container_path == f"/workspace/.codex/{name}"


def test_claude_agent_config_uses_config_dir_and_valid_final_message_source():
    from skill_uplift.analysis.harness.agents.config import AgentConfig

    config_path = BENCHMARK_ROOT / "config" / "agents" / "claude.yaml"

    config = AgentConfig.load(config_path)

    assert config.agent_home_env == "CLAUDE_CONFIG_DIR"
    assert config.requires_explicit_model is False
    assert config.final_message["source_type"] == "structured_event"
    assert config.events.parser == "claude_stream_json"
    assert config.usage.parser == "claude_stream_usage"
    assert config.activity.parser == "claude_stream_activity"
    assert config.exit_classifier == "stderr_patterns"
    assert config.exit_config["rules"]
    assert config.launch["model_argv"] == ["--model", "{model}"]
    assert config.launch["model_argv_position"] == "before_final_arg"


def test_adapter_template_rejects_positional_placeholders():
    from skill_uplift.analysis.harness.agents.config import render_string

    try:
        render_string("agent {}", {"agent": "codex"})
    except ValueError as exc:
        assert "positional" in str(exc)
    else:
        raise AssertionError("adapter templates should reject positional placeholders")


def test_adapter_template_rejects_attribute_and_index_access():
    from skill_uplift.analysis.harness.agents.config import render_string

    for template in ("{workspace_dir.parent}", "{argv[0]}"):
        try:
            render_string(template, {"workspace_dir": "workspace", "argv": ["agent"]})
        except ValueError as exc:
            assert "attribute or index access" in str(exc)
        else:
            raise AssertionError("adapter templates should reject attribute and index access")


def test_claude_adapter_launch_spec_uses_stream_json_without_prompt_text(tmp_path):
    from skill_uplift.analysis.harness.agents.base import AgentLaunchContext
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    result_dir = tmp_path / "results"
    workspace_dir = tmp_path / "workspace"
    prompt_file = tmp_path / "prompt.txt"
    result_dir.mkdir()
    workspace_dir.mkdir()
    prompt_file.write_text("Convert this job.\n", encoding="utf-8")
    config = AgentLaunchContext(
        model="claude-test",
        model_was_explicit=True,
        result_dir=result_dir,
        workspace_dir=workspace_dir,
        prompt_file=prompt_file,
        events_dest=result_dir / "agent_events.jsonl",
        stderr_dest=result_dir / "agent_stderr.txt",
        final_message_dest=result_dir / "agent_last_message.txt",
    )

    spec = load_agent_adapter("claude").launch_spec(config)

    rendered_argv = " ".join(spec.argv)
    assert spec.prompt_input_mode == "stdin"
    assert "--output-format" in spec.argv
    assert "stream-json" in spec.argv
    assert "--dangerously-skip-permissions" in spec.sandbox_flags
    assert "Convert this job" not in rendered_argv
    assert "claude-test" in spec.argv
    assert spec.argv[spec.argv.index("--model") + 1] == "claude-test"
    assert spec.argv.index("--model") < spec.argv.index("--print")
    assert spec.argv[-1] == "--print"


def test_claude_adapter_uses_cli_default_model_when_unspecified():
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter("claude")

    assert adapter.model_from_env({}) == "unspecified_default"
    assert adapter.model_was_explicit({}) is False


def test_codex_adapter_reads_model_from_config_when_unspecified(tmp_path):
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    codex_home = tmp_path / "codex"
    codex_home.mkdir()
    (codex_home / "config.toml").write_text('model = "gpt-5.5"\n', encoding="utf-8")
    env = {"CODEX_HOME": str(codex_home)}

    adapter = load_agent_adapter("codex")

    assert adapter.model_from_env(env) == "gpt-5.5"
    assert adapter.model_source_from_env(env) == "agent_config"
    assert adapter.model_was_explicit(env) is False


def test_runtime_env_uses_agent_run_config_model_explicit_field():
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    class Config:
        agent_model = "claude-test"
        agent_model_was_explicit = True

    env = load_agent_adapter("claude").runtime_env(Config())

    assert env["BENCHMARK_AGENT_MODEL"] == "claude-test"


def test_runtime_env_omits_agent_model_when_not_explicit():
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    class Config:
        agent_model = "unspecified_default"
        agent_model_was_explicit = False

    env = load_agent_adapter("claude").runtime_env(Config())

    assert "BENCHMARK_AGENT_MODEL" not in env


@pytest.mark.parametrize("agent", ["codex", "claude"])
def test_runtime_env_declares_noninteractive_container_context(agent):
    # These values describe the no-follow-up container context. They are not
    # dependency-install authorization; that must be in the measured prompt.
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    class Config:
        agent_model = "unspecified_default"
        agent_model_was_explicit = False

    env = load_agent_adapter(agent).runtime_env(Config())

    assert env["AGENT_HARNESS_UNATTENDED"] == "1"
    assert env["AGENT_HARNESS_SANDBOX"] == "disposable-container"
    if agent == "claude":
        assert env["IS_SANDBOX"] == "1"


@pytest.mark.parametrize("agent", ["codex", "claude"])
def test_runtime_env_omits_noninteractive_context_for_interactive_shell(agent):
    # InteractiveRuntimeConfig reports unattended=False because a debug shell
    # has a follow-up channel.
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter
    from skill_uplift.analysis.harness.host.runner import InteractiveRuntimeConfig

    env = load_agent_adapter(agent).runtime_env(
        InteractiveRuntimeConfig(agent=agent, agent_model="unspecified_default", model_was_explicit=False)
    )

    assert "AGENT_HARNESS_UNATTENDED" not in env
    assert "AGENT_HARNESS_SANDBOX" not in env
    assert "IS_SANDBOX" not in env
    # The ordinary runtime_env (agent home) still applies to the interactive shell.
    assert env  # non-empty: home var present


def test_claude_launch_spec_omits_model_flag_when_not_explicit(tmp_path):
    from skill_uplift.analysis.harness.agents.base import AgentLaunchContext
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    result_dir = tmp_path / "results"
    workspace_dir = tmp_path / "workspace"
    prompt_file = tmp_path / "prompt.txt"
    result_dir.mkdir()
    workspace_dir.mkdir()
    prompt_file.write_text("Convert this job.\n", encoding="utf-8")
    context = AgentLaunchContext(
        model="unspecified_default",
        model_was_explicit=False,
        result_dir=result_dir,
        workspace_dir=workspace_dir,
        prompt_file=prompt_file,
        events_dest=result_dir / "agent_events.jsonl",
        stderr_dest=result_dir / "agent_stderr.txt",
        final_message_dest=result_dir / "agent_last_message.txt",
    )

    spec = load_agent_adapter("claude").launch_spec(context)

    assert "--model" not in spec.argv
    assert spec.argv[-1] == "--print"



def test_claude_stream_parser_normalizes_event_usage_and_activity(tmp_path):
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter("claude")
    events_path = tmp_path / "agent_events.jsonl"
    raw_events = [
        {
            "type": "system",
            "subtype": "init",
            "session_id": "session-1",
        },
        {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "text", "text": "running"},
                    {"type": "tool_use", "name": "Bash", "input": {"command": "python job.py --export"}},
                ],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        },
        {
            "type": "result",
            "subtype": "success",
            "result": "Final AUROC 0.75",
            "total_cost_usd": 0.01,
            "message": {
                "usage": {
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                }
            },
            "usage": {
                "input_tokens": 100,
                "output_tokens": 20,
                "cache_creation_input_tokens": 3,
                "cache_read_input_tokens": 7,
            },
        },
    ]
    with events_path.open("w", encoding="utf-8") as stream:
        for raw_event in raw_events:
            normalized = adapter.normalize_event(json.dumps(raw_event))
            stream.write(json.dumps(normalized) + "\n")

    usage = adapter.parse_usage(events_path)
    activity = adapter.parse_activity(events_path)

    assert usage["parser_id"] == "claude_stream_usage"
    assert usage["total_tokens"] == 130
    assert usage["cache_tokens"] == 10
    assert usage["cost"] == 0.01
    assert usage["parser_warnings"] == []
    assert usage["total_cost_usd"] == 0.01
    assert activity["parser_id"] == "claude_stream_activity"
    assert activity["event_types"]["result.success"] == 1
    assert activity["tool_counts"]["Bash"] == 1
    assert activity["commands"] == ["python job.py --export"]
    result_event = json.loads(events_path.read_text(encoding="utf-8").splitlines()[-1])
    assert result_event["final_message"] == "Final AUROC 0.75"
    assistant_event = json.loads(events_path.read_text(encoding="utf-8").splitlines()[1])
    assert assistant_event.get("command_text") == "python job.py --export"
    assert "command" not in assistant_event


def test_generic_event_usage_and_activity_share_cached_parse(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from skill_uplift.analysis.harness.agents import parsers

    events_path = tmp_path / "agent_events.jsonl"
    events_path.write_text("{}\n", encoding="utf-8")
    calls = {"count": 0}

    def counted_parse(path):
        calls["count"] += 1
        assert path == events_path
        return {"total_tokens": 7}, {"event_count": 1}

    parsers.parse_cached_usage_and_activity.cache_clear()
    monkeypatch.setattr(parsers, "parse_usage_and_activity_data", counted_parse)

    usage = parsers.parse_usage_from_events(events_path, SimpleNamespace(parser="codex_cumulative_usage"))
    activity = parsers.parse_activity_from_events(events_path, SimpleNamespace(parser="codex_jsonl_activity"))

    assert usage == {"total_tokens": 7, "parser_id": "codex_cumulative_usage"}
    assert activity == {"event_count": 1, "parser_id": "codex_jsonl_activity"}
    assert calls["count"] == 1
    parsers.parse_cached_usage_and_activity.cache_clear()


def test_claude_stream_usage_falls_back_when_result_usage_is_zero(tmp_path):
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter("claude")
    events_path = tmp_path / "agent_events.jsonl"
    raw_events = [
        {
            "type": "assistant",
            "message": {
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "cache_creation_input_tokens": 2,
                    "cache_read_input_tokens": 3,
                }
            },
        },
        {
            "type": "result",
            "subtype": "success",
            "usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
            },
        },
    ]
    with events_path.open("w", encoding="utf-8") as stream:
        for raw_event in raw_events:
            stream.write(json.dumps(adapter.normalize_event(json.dumps(raw_event))) + "\n")

    usage = adapter.parse_usage(events_path)

    assert usage["total_tokens"] == 20
    assert usage["cache_tokens"] == 5
    assert "no nonzero token fields" in usage["parser_warnings"][0]


def test_claude_stream_usage_deduplicates_requests_and_isolates_tools_changed_cache_miss(tmp_path):
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter("claude")
    events_path = tmp_path / "agent_events.jsonl"

    def assistant_event(request_id, usage, tool_name=None):
        content = [{"type": "text", "text": "working"}]
        if tool_name:
            content.append({"type": "tool_use", "name": tool_name, "input": {}})
        return {
            "type": "assistant",
            "request_id": request_id,
            "message": {"content": content, "usage": usage},
        }

    initial_usage = {
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_creation_input_tokens": 100,
        "cache_read_input_tokens": 0,
    }
    tool_search_usage = {
        "input_tokens": 2,
        "output_tokens": 3,
        "cache_creation_input_tokens": 20,
        "cache_read_input_tokens": 100,
    }
    rebuilt_usage = {
        "input_tokens": 2,
        "output_tokens": 4,
        "cache_creation_input_tokens": 150,
        "cache_read_input_tokens": 0,
    }
    raw_events = [
        assistant_event("request-1", initial_usage),
        # Multiple stream events for one response must still count once.
        assistant_event("request-1", initial_usage, "Bash"),
        assistant_event("request-2", tool_search_usage, "ToolSearch"),
        assistant_event("request-3", rebuilt_usage, "Read"),
        {
            "type": "result",
            "subtype": "success",
            "usage": {
                "input_tokens": 14,
                "output_tokens": 12,
                "cache_creation_input_tokens": 270,
                "cache_read_input_tokens": 100,
            },
        },
    ]
    with events_path.open("w", encoding="utf-8") as stream:
        for raw_event in raw_events:
            stream.write(json.dumps(adapter.normalize_event(json.dumps(raw_event))) + "\n")

    usage = adapter.parse_usage(events_path)

    assert usage["model_request_count"] == 3
    assert usage["model_request_count_source"] == "unique Claude assistant request_id values"
    assert usage["total_tokens"] == 396
    assert usage["tokens_per_model_request"] == 132
    assert usage["tools_changed_cache_miss_count"] == 1
    assert usage["tools_changed_cache_creation_input_tokens"] == 150
    assert "immediately after ToolSearch" in usage["tools_changed_cache_miss_detection"]


def test_claude_stream_usage_fallback_does_not_sum_duplicate_request_events(tmp_path):
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter("claude")
    events_path = tmp_path / "agent_events.jsonl"
    request_1 = {
        "type": "assistant",
        "request_id": "request-1",
        "message": {
            "content": [{"type": "text", "text": "working"}],
            "usage": {
                "input_tokens": 10,
                "output_tokens": 5,
                "cache_creation_input_tokens": 2,
                "cache_read_input_tokens": 3,
            },
        },
    }
    request_2 = {
        "type": "assistant",
        "request_id": "request-2",
        "message": {
            "content": [{"type": "text", "text": "done"}],
            "usage": {
                "input_tokens": 20,
                "output_tokens": 4,
                "cache_creation_input_tokens": 1,
                "cache_read_input_tokens": 5,
            },
        },
    }
    with events_path.open("w", encoding="utf-8") as stream:
        for raw_event in (request_1, request_1, request_2):
            stream.write(json.dumps(adapter.normalize_event(json.dumps(raw_event))) + "\n")

    usage = adapter.parse_usage(events_path)

    assert usage["model_request_count"] == 2
    assert usage["total_tokens"] == 50
    assert usage["tokens_per_model_request"] == 25
    assert usage["usage_objects_seen"] == 3
    assert "No Claude result usage object" in usage["parser_warnings"][0]


def test_claude_stream_usage_accumulates_multiple_result_events(tmp_path):
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter("claude")
    events_path = tmp_path / "agent_events.jsonl"
    raw_events = [
        {
            "type": "assistant",
            "message": {
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 50,
                    "cache_creation_input_tokens": 10,
                    "cache_read_input_tokens": 20,
                }
            },
        },
        {
            "type": "result",
            "subtype": "success",
            "usage": {
                "input_tokens": 10,
                "output_tokens": 5,
                "cache_creation_input_tokens": 1,
                "cache_read_input_tokens": 2,
            },
        },
        {
            "type": "result",
            "subtype": "success",
            "usage": {
                "input_tokens": 20,
                "output_tokens": 7,
                "cache_creation_input_tokens": 3,
                "cache_read_input_tokens": 4,
            },
        },
    ]
    with events_path.open("w", encoding="utf-8") as stream:
        for raw_event in raw_events:
            stream.write(json.dumps(adapter.normalize_event(json.dumps(raw_event))) + "\n")

    usage = adapter.parse_usage(events_path)

    assert usage["total_tokens"] == 52
    assert usage["input_tokens"] == 30
    assert usage["output_tokens"] == 12
    assert usage["cache_tokens"] == 10
    assert usage["result_usage_objects_seen"] == 2
    assert usage["is_cumulative"] is True
    assert usage["usage_source"] == "sum of incremental Claude result usage objects"
    assert "incremental result usage objects were summed" in usage["parser_warnings"][0]


def test_claude_stream_usage_prefers_primary_model_cumulative_usage_across_continuations(tmp_path):
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter("claude")
    events_path = tmp_path / "agent_events.jsonl"
    raw_events = [
        {
            "type": "system",
            "subtype": "init",
            "model": "claude-opus-4-8[1m]",
        },
        {
            "type": "result",
            "subtype": "success",
            "duration_api_ms": 841998,
            "total_cost_usd": 5.599895,
            "usage": {
                "input_tokens": 3358,
                "output_tokens": 57382,
                "cache_creation_input_tokens": 197792,
                "cache_read_input_tokens": 5823492,
            },
            "modelUsage": {
                "claude-haiku-4-5-20251001": {
                    "inputTokens": 509,
                    "outputTokens": 20,
                    "cacheCreationInputTokens": 0,
                    "cacheReadInputTokens": 0,
                },
                "claude-opus-4-8[1m]": {
                    "inputTokens": 3358,
                    "outputTokens": 57382,
                    "cacheCreationInputTokens": 197792,
                    "cacheReadInputTokens": 5823492,
                },
            },
        },
        {
            "type": "system",
            "subtype": "init",
            "model": "claude-opus-4-8[1m]",
        },
        {
            "type": "result",
            "subtype": "success",
            "duration_api_ms": 912138,
            "total_cost_usd": 6.35008725,
            "usage": {
                "input_tokens": 437,
                "output_tokens": 4881,
                "cache_creation_input_tokens": 7109,
                "cache_read_input_tokens": 1163102,
            },
            "modelUsage": {
                "claude-haiku-4-5-20251001": {
                    "inputTokens": 509,
                    "outputTokens": 20,
                    "cacheCreationInputTokens": 0,
                    "cacheReadInputTokens": 0,
                },
                "claude-opus-4-8[1m]": {
                    "inputTokens": 3795,
                    "outputTokens": 62263,
                    "cacheCreationInputTokens": 204901,
                    "cacheReadInputTokens": 6986594,
                },
            },
        },
    ]
    with events_path.open("w", encoding="utf-8") as stream:
        for raw_event in raw_events:
            stream.write(json.dumps(adapter.normalize_event(json.dumps(raw_event))) + "\n")

    usage = adapter.parse_usage(events_path)

    assert usage["input_tokens"] == 3795
    assert usage["output_tokens"] == 62263
    assert usage["cache_creation_input_tokens"] == 204901
    assert usage["cache_read_input_tokens"] == 6986594
    assert usage["total_tokens"] == 7257553
    assert usage["cost"] == 6.35008725
    assert usage["model_usage_primary_model"] == "claude-opus-4-8[1m]"
    assert usage["usage_source"] == "final cumulative modelUsage for the primary Claude model"
    assert usage["is_cumulative"] is True
    assert usage["provider_api_seconds"] == 912.138
    assert usage["parser_warnings"] == []


def test_claude_stream_parser_ignores_non_shell_tool_command_fields(tmp_path):
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter("claude")
    raw_event = {
        "type": "assistant",
        "message": {
            "content": [
                {"type": "tool_use", "name": "Notebook", "input": {"command": "not a shell command"}},
            ],
        },
    }

    normalized = adapter.normalize_event(json.dumps(raw_event))

    assert "command_text" not in normalized


def test_claude_stream_parser_uses_exact_shell_tool_allowlist():
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter("claude")
    raw_event = {
        "type": "assistant",
        "message": {
            "content": [
                {"type": "tool_use", "name": "BashRunner", "input": {"command": "python job.py"}},
            ],
        },
    }

    normalized = adapter.normalize_event(json.dumps(raw_event))

    assert "command_text" not in normalized


def test_claude_final_message_source_materializes_structured_result_event(tmp_path):
    from collections import deque

    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    agent_run = pytest.importorskip("skill_uplift.analysis.harness.container.agent_run")
    AgentRunConfig = agent_run.AgentRunConfig
    materialize_final_message = agent_run.materialize_final_message

    adapter = load_agent_adapter("claude")
    result_dir = tmp_path / "results"
    result_dir.mkdir()
    config = AgentRunConfig(
        mode="with_skills",
        use_preinstalled_skills=True,
        job_input_dir=tmp_path / "job",
        result_dir=result_dir,
        records_dir=result_dir / "records",
        run_root=tmp_path / "run",
        prompt_source=tmp_path / "prompt.txt",
        progress_interval_seconds=0,
        sdk_image_kind="test-skills",
        agent="claude",
        agent_model="claude-test",
        agent_home=tmp_path / ".claude",
        agent_model_was_explicit=True,
    )
    with config.agent_events_path.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(adapter.normalize_event(json.dumps({"type": "assistant", "message": {}}))) + "\n")
        stream.write(
            json.dumps(
                adapter.normalize_event(
                    json.dumps({"type": "result", "subtype": "success", "result": "Final Claude response"})
                )
            )
            + "\n"
        )

    materialize_final_message(config, adapter, deque())

    assert config.agent_last_message_path.read_text(encoding="utf-8") == "Final Claude response"
    metadata = json.loads((result_dir / "final_message_source.json").read_text(encoding="utf-8"))
    assert metadata["source_type"] == "structured_event"
    assert metadata["status"] == "materialized"
    assert metadata["parser_warnings"]


def test_structured_final_message_not_read_when_stdout_reader_active(tmp_path):
    from collections import deque

    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    agent_run = pytest.importorskip("skill_uplift.analysis.harness.container.agent_run")
    AgentRunConfig = agent_run.AgentRunConfig
    materialize_final_message = agent_run.materialize_final_message

    adapter = load_agent_adapter("claude")
    result_dir = tmp_path / "results"
    result_dir.mkdir()
    config = AgentRunConfig(
        mode="with_skills",
        use_preinstalled_skills=True,
        job_input_dir=tmp_path / "job",
        result_dir=result_dir,
        records_dir=result_dir / "records",
        run_root=tmp_path / "run",
        prompt_source=tmp_path / "prompt.txt",
        progress_interval_seconds=0,
        sdk_image_kind="test-skills",
        agent="claude",
        agent_model="claude-test",
        agent_home=tmp_path / ".claude",
        agent_model_was_explicit=True,
    )
    with config.agent_events_path.open("w", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                adapter.normalize_event(
                    json.dumps({"type": "result", "subtype": "success", "result": "Final Claude response"})
                )
            )
            + "\n"
        )

    materialize_final_message(config, adapter, deque(), stdout_tail_truncated=True)

    assert config.agent_last_message_path.read_text(encoding="utf-8") == ""
    metadata = json.loads((result_dir / "final_message_source.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "missing"
    assert metadata["stdout_tail_truncated"] is True
    assert "still active" in metadata["message"]


def test_launch_spec_metadata_records_sandbox_flags_and_bypass_reason(tmp_path):
    from skill_uplift.analysis.harness.agents.base import AgentLaunchSpec, SkillExposureResult

    agent_run = pytest.importorskip("skill_uplift.analysis.harness.container.agent_run")
    AgentRunConfig = agent_run.AgentRunConfig
    write_launch_spec_metadata = agent_run.write_launch_spec_metadata

    result_dir = tmp_path / "results"
    result_dir.mkdir()
    config = AgentRunConfig(
        mode="with_skills",
        use_preinstalled_skills=True,
        job_input_dir=tmp_path / "job",
        result_dir=result_dir,
        records_dir=result_dir / "records",
        run_root=tmp_path / "run",
        prompt_source=tmp_path / "prompt.txt",
        progress_interval_seconds=0,
        sdk_image_kind="test-skills",
        agent="claude",
        agent_model="claude-test",
        agent_home=tmp_path / ".claude",
        agent_model_was_explicit=True,
    )
    launch = AgentLaunchSpec(
        argv=["claude", "--dangerously-skip-permissions", "--print"],
        cwd=tmp_path,
        prompt_file=tmp_path / "prompt.txt",
        prompt_input_mode="stdin",
        stdout_events_dest=result_dir / "agent_events.jsonl",
        stderr_dest=result_dir / "agent_stderr.txt",
        final_message_dest=result_dir / "agent_last_message.txt",
        environment={"CLAUDE_CONFIG_DIR": "/workspace/.claude"},
        sandbox_flags=["--dangerously-skip-permissions"],
        bypass_reason="isolated benchmark container",
        launch_timeout=10,
    )
    skill_exposure = SkillExposureResult(
        status="prepared",
        mechanism_type="launch_flag",
        launch_args=["--add-dir", "/workspace/.claude/skills"],
        environment={"CLAUDE_CONFIG_DIR": "/workspace/.claude"},
    )

    write_launch_spec_metadata(
        config,
        [*launch.argv, *skill_exposure.launch_args],
        {**launch.environment, **skill_exposure.environment},
        launch,
        skill_exposure,
    )

    metadata = json.loads((result_dir / "launch_spec_metadata.json").read_text(encoding="utf-8"))
    assert metadata["sandbox_flags"] == ["--dangerously-skip-permissions"]
    assert metadata["bypass_reason"] == "isolated benchmark container"
    assert metadata["skill_launch_args"] == ["--add-dir", "/workspace/.claude/skills"]
    assert metadata["environment_keys"] == ["CLAUDE_CONFIG_DIR"]


def test_claude_exit_classifier_detects_auth_and_model_failures(tmp_path):
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter("claude")
    stderr = tmp_path / "stderr.txt"
    stderr.write_text("Authentication failed: please login to Claude Code.\n", encoding="utf-8")

    auth_summary = adapter.exit_summary(1, stderr)
    stderr.write_text("", encoding="utf-8")
    last_message = tmp_path / "agent_last_message.txt"
    last_message.write_text("Not logged in - Please run /login\n", encoding="utf-8")
    auth_from_last_message = adapter.exit_summary(1, stderr, evidence_paths=(last_message,))
    stderr.write_text("Model is not supported in this account.\n", encoding="utf-8")
    model_summary = adapter.exit_summary(1, stderr)
    stderr.write_text("Permission approval is required.\n", encoding="utf-8")
    permission_summary = adapter.exit_summary(1, stderr)
    stderr.write_text(
        "Sandbox disabled: sandbox is enabled but dependencies are missing: "
        "bubblewrap (bwrap) not installed, socat not installed.\n",
        encoding="utf-8",
    )
    sandbox_dependency_summary = adapter.exit_summary(1, stderr)
    stderr.write_text("", encoding="utf-8")
    benign_permission_metadata = tmp_path / "permission_metadata.jsonl"
    benign_permission_metadata.write_text(
        '{"permissionMode":"bypassPermissions","permission_denials":[]}\n',
        encoding="utf-8",
    )
    benign_metadata_summary = adapter.exit_summary(1, stderr, evidence_paths=(benign_permission_metadata,))
    api_socket_error = tmp_path / "agent_last_message.txt"
    api_socket_error.write_text(
        "API Error: The socket connection was closed unexpectedly. "
        "For more information, pass `verbose: true` in the second argument to fetch()\n"
        '{"permissionMode":"bypassPermissions","permission_denials":[]}\n',
        encoding="utf-8",
    )
    api_transport_summary = adapter.exit_summary(1, stderr, evidence_paths=(api_socket_error,))

    assert auth_summary["classifier"] == "stderr_patterns"
    assert auth_summary["failure_category"] == "agent_auth_failure"
    assert auth_from_last_message["failure_category"] == "agent_auth_failure"
    assert "Not logged in" in auth_from_last_message["classification_excerpt"]
    assert model_summary["failure_category"] == "agent_model_unsupported"
    assert permission_summary["failure_category"] == "agent_sandbox_or_approval_failure"
    assert sandbox_dependency_summary["failure_category"] == "agent_sandbox_or_approval_failure"
    assert benign_metadata_summary["failure_category"] == "agent_unknown_failure"
    assert api_transport_summary["failure_category"] == "agent_api_transport_failure"


def test_codex_exit_classifier_prioritizes_missing_cli_over_stderr_text(tmp_path):
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter("codex")
    stderr = tmp_path / "stderr.txt"
    stderr.write_text("Authentication failed because command was not found.\n", encoding="utf-8")

    summary = adapter.exit_summary(127, stderr)

    assert summary["failure_category"] == "agent_cli_missing"


@pytest.mark.parametrize(
    ("stderr_text", "expected_category"),
    [
        (
            "Error: Failed to load cloud config bundle (workspace-managed policies).\n",
            "agent_cloud_config_failure",
        ),
        (
            "The 'gpt-test' model requires a newer version of Codex. Please upgrade the CLI.\n",
            "agent_cli_version_incompatible",
        ),
    ],
)
def test_codex_exit_classifier_detects_startup_configuration_failures(
    tmp_path, stderr_text, expected_category
):
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    stderr = tmp_path / "stderr.txt"
    stderr.write_text(stderr_text, encoding="utf-8")

    summary = load_agent_adapter("codex").exit_summary(1, stderr)

    assert summary["failure_category"] == expected_category


def test_claude_exit_classifier_prefers_final_structured_artifact_authorization_block(tmp_path):
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter("claude")
    stderr = tmp_path / "agent_stderr.txt"
    stderr.write_text("", encoding="utf-8")
    last_message = tmp_path / "agent_last_message.txt"
    last_message.write_text("The first command failed.\n", encoding="utf-8")
    events = tmp_path / "agent_events.jsonl"
    raw_events = [
        {
            "type": "user",
            "message": {"content": [{"type": "tool_result", "content": "Error: first command failed"}]},
        },
        {
            "type": "assistant",
            "request_id": "request-earlier",
            "message": {"diagnostics": {"cache_miss_reason": {"type": "missing_artifact_authorization"}}},
        },
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "retrying"}]}},
        {
            "type": "result",
            "subtype": "error_during_execution",
            "request_id": "request-final",
            "diagnostics": {"cache_miss_reason": {"type": "missing_artifact_authorization"}},
        },
    ]
    with events.open("w", encoding="utf-8") as stream:
        for event in raw_events:
            stream.write(json.dumps(adapter.normalize_event(json.dumps(event))) + "\n")

    summary = adapter.exit_summary(1, stderr, evidence_paths=(last_message, events))

    assert summary["failure_category"] == "blocked_missing_artifact_authorization"
    causal_event = summary["causal_event"]
    assert causal_event["source"] == "agent_events.jsonl"
    assert causal_event["line"] == 4
    assert causal_event["reference"] == "agent_events.jsonl:4"
    assert causal_event["json_path"] == "diagnostics.cache_miss_reason.type"
    assert causal_event["reason"] == "missing_artifact_authorization"
    assert causal_event["evidence"] == "diagnostics.cache_miss_reason.type=missing_artifact_authorization"
    assert causal_event["event_type"] == "result.error_during_execution"
    assert causal_event["request_id"] == "request-final"
    assert summary["classification_excerpt"] == (
        "Final causal event agent_events.jsonl:4: "
        "diagnostics.cache_miss_reason.type=missing_artifact_authorization"
    )
    assert "first command" not in summary["classification_excerpt"]


def test_claude_exit_classifier_ignores_cache_miss_superseded_by_terminal_failure(tmp_path):
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter("claude")
    stderr = tmp_path / "agent_stderr.txt"
    stderr.write_text("", encoding="utf-8")
    events = tmp_path / "agent_events.jsonl"
    raw_events = [
        {
            "type": "assistant",
            "diagnostics": {"cache_miss_reason": {"type": "missing_artifact_authorization"}},
        },
        {
            "type": "result",
            "subtype": "error_during_execution",
            "is_error": True,
            "result": "Model gpt-test is unsupported for this account.",
        },
    ]
    with events.open("w", encoding="utf-8") as stream:
        for event in raw_events:
            stream.write(json.dumps(adapter.normalize_event(json.dumps(event))) + "\n")

    summary = adapter.exit_summary(1, stderr, evidence_paths=(events,))

    assert summary["failure_category"] == "agent_model_unsupported"
    assert "causal_event" not in summary


@pytest.mark.parametrize("reason_field", ["reason", "code"])
def test_claude_structured_cache_miss_preserves_reason_field_path(tmp_path, reason_field):
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter("claude")
    stderr = tmp_path / "agent_stderr.txt"
    stderr.write_text("", encoding="utf-8")
    events = tmp_path / "agent_events.jsonl"
    event = {
        "type": "result",
        "subtype": "error_during_execution",
        "is_error": True,
        "diagnostics": {"cache_miss_reason": {reason_field: "missing_artifact_authorization"}},
    }
    events.write_text(json.dumps(adapter.normalize_event(json.dumps(event))) + "\n", encoding="utf-8")

    summary = adapter.exit_summary(1, stderr, evidence_paths=(events,))

    causal_event = summary["causal_event"]
    expected_path = f"diagnostics.cache_miss_reason.{reason_field}"
    assert summary["failure_category"] == "blocked_missing_artifact_authorization"
    assert causal_event["json_path"] == expected_path
    assert causal_event["evidence"] == f"{expected_path}=missing_artifact_authorization"


def test_claude_structured_artifact_authorization_signal_does_not_fail_successful_exit(tmp_path):
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter("claude")
    stderr = tmp_path / "agent_stderr.txt"
    stderr.write_text("", encoding="utf-8")
    events = tmp_path / "agent_events.jsonl"
    events.write_text(
        json.dumps(
            adapter.normalize_event(
                json.dumps(
                    {
                        "type": "assistant",
                        "diagnostics": {"cache_miss_reason": {"type": "missing_artifact_authorization"}},
                    }
                )
            )
        )
        + "\n",
        encoding="utf-8",
    )

    summary = adapter.exit_summary(0, stderr, evidence_paths=(events,))

    assert summary["passed"] is True
    assert summary["failure_category"] is None
    assert "causal_event" not in summary


def test_agent_config_rejects_unknown_parser_id(tmp_path):
    from skill_uplift.analysis.harness.agents.config import AgentConfig

    source_path = BENCHMARK_ROOT / "config" / "agents" / "codex.yaml"
    config_path = tmp_path / "bad_parser.yaml"
    config_path.write_text(source_path.read_text(encoding="utf-8").replace("parser: claude_stream_json", "parser: missing_parser", 1))

    try:
        AgentConfig.load(config_path)
    except ValueError as exc:
        assert "Unknown agent event parser: missing_parser" in str(exc)
    else:
        raise AssertionError("unknown adapter event parser should fail during config load")


def test_agent_config_rejects_unknown_exit_classifier(tmp_path):
    from skill_uplift.analysis.harness.agents.config import AgentConfig

    source_path = BENCHMARK_ROOT / "config" / "agents" / "codex.yaml"
    config_path = tmp_path / "bad_exit.yaml"
    config_path.write_text(
        source_path.read_text(encoding="utf-8").replace("classifier: stderr_patterns", "classifier: bad")
    )

    try:
        AgentConfig.load(config_path)
    except ValueError as exc:
        assert "Unknown agent exit classifier: bad" in str(exc)
    else:
        raise AssertionError("unknown adapter exit classifier should fail during config load")


def test_agent_config_rejects_unknown_final_message_source_type(tmp_path):
    from skill_uplift.analysis.harness.agents.config import AgentConfig

    source_path = BENCHMARK_ROOT / "config" / "agents" / "codex.yaml"
    config_path = tmp_path / "bad_final_source.yaml"
    config_path.write_text(source_path.read_text(encoding="utf-8").replace("source_type: structured_event", "source_type: bad"))

    try:
        AgentConfig.load(config_path)
    except ValueError as exc:
        assert "Unknown final message source_type: bad" in str(exc)
    else:
        raise AssertionError("unknown final message source type should fail during config load")


def test_agent_config_rejects_unknown_final_message_parser(tmp_path):
    from skill_uplift.analysis.harness.agents.config import AgentConfig

    source_path = BENCHMARK_ROOT / "config" / "agents" / "claude.yaml"
    config_path = tmp_path / "bad_final_parser.yaml"
    config_path.write_text(
        source_path.read_text(encoding="utf-8").replace(
            "parser: generic_structured_event_message", "parser: missing_final_parser"
        )
    )

    try:
        AgentConfig.load(config_path)
    except ValueError as exc:
        assert "Unknown final message parser: missing_final_parser" in str(exc)
    else:
        raise AssertionError("unknown final message parser should fail during config load")


def test_agent_config_rejects_model_argv_without_explicit_position(tmp_path):
    from skill_uplift.analysis.harness.agents.config import AgentConfig

    source_path = BENCHMARK_ROOT / "config" / "agents" / "codex.yaml"
    config_path = tmp_path / "bad_model_argv.yaml"
    config_path.write_text(
        source_path.read_text(encoding="utf-8").replace("  model_argv_position: before_stdin_sentinel\n", ""),
        encoding="utf-8",
    )

    try:
        AgentConfig.load(config_path)
    except ValueError as exc:
        assert "launch.model_argv_position" in str(exc)
    else:
        raise AssertionError("model_argv must declare an explicit placement policy")


def test_agent_config_rejects_append_model_argv_for_stdin_prompt(tmp_path):
    from skill_uplift.analysis.harness.agents.config import AgentConfig

    source_path = BENCHMARK_ROOT / "config" / "agents" / "codex.yaml"
    config_path = tmp_path / "bad_model_argv_position.yaml"
    config_path.write_text(
        source_path.read_text(encoding="utf-8").replace(
            "model_argv_position: before_stdin_sentinel", "model_argv_position: append"
        ),
        encoding="utf-8",
    )

    try:
        AgentConfig.load(config_path)
    except ValueError as exc:
        assert "launch.model_argv_position=append is not valid with stdin prompt delivery" in str(exc)
    else:
        raise AssertionError("stdin model_argv must not append after the prompt sentinel")


def test_agent_config_rejects_unknown_when_condition(tmp_path):
    from skill_uplift.analysis.harness.agents.config import AgentConfig

    source_path = BENCHMARK_ROOT / "config" / "agents" / "codex.yaml"
    config_path = tmp_path / "bad_when.yaml"
    config_path.write_text(
        source_path.read_text(encoding="utf-8").replace(
            "  argv:\n",
            "  argv:\n" "    - when: use_stict_mode\n" "      args:\n" "        - --strict\n",
        ),
        encoding="utf-8",
    )

    try:
        AgentConfig.load(config_path)
    except ValueError as exc:
        assert "unknown condition 'use_stict_mode'" in str(exc)
    else:
        raise AssertionError("unknown when conditions should fail during adapter config load")


def test_agent_adapter_cache_can_be_cleared_for_tests():
    from skill_uplift.analysis.harness.agents.registry import clear_agent_adapter_cache, load_agent_adapter

    first = load_agent_adapter("codex")
    clear_agent_adapter_cache()
    second = load_agent_adapter("codex")

    assert first is not second


def test_codex_adapter_build_args_come_from_profile():
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter("codex")
    build_args = adapter.build_args()
    assert build_args["BENCHMARK_DOCKER_AGENT"] == "codex"
    assert build_args["BENCHMARK_AGENT_HOME"] == "/workspace/.codex"
    assert build_args["AGENT_CLI_NAME"] == "codex"
    # No caller-supplied version -> the profile default pin.
    assert build_args["AGENT_INSTALL_COMMAND"] == 'npm install -g "@openai/codex@0.142.5"'
    assert build_args["AGENT_VERSION_COMMAND"] == "codex --version"


def test_codex_adapter_tracks_caller_supplied_cli_version():
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter("codex")
    # The build passes the host's installed codex version so the container CLI
    # matches it and accepts the same host config (e.g. newer reasoning tiers).
    build_args = adapter.build_args(cli_version="0.142.5")
    assert build_args["AGENT_INSTALL_COMMAND"] == 'npm install -g "@openai/codex@0.142.5"'
    # A blank version falls back to the profile default rather than producing
    # an unpinned "@openai/codex@".
    assert 'codex@0.142.5"' in adapter.build_args(cli_version="")["AGENT_INSTALL_COMMAND"]


def test_claude_adapter_build_auth_and_skill_exposure_contract(tmp_path):
    from types import SimpleNamespace

    from skill_uplift.analysis.harness.agents.base import SkillExposureContext
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter("claude")
    build_args = adapter.build_args()

    assert build_args["BENCHMARK_DOCKER_AGENT"] == "claude"
    assert build_args["BENCHMARK_AGENT_HOME"] == "/workspace/.claude"
    assert build_args["AGENT_CLI_NAME"] == "claude"
    assert build_args["AGENT_INSTALL_COMMAND"] == 'npm install -g "@anthropic-ai/claude-code@2.1.247"'
    assert build_args["AGENT_VERSION_COMMAND"] == "claude --version"
    assert "ANTHROPIC_API_KEY" in adapter.passthrough_env_names()

    host_home = tmp_path / ".claude"
    host_home.mkdir()
    (host_home / ".credentials.json").write_text("{}\n", encoding="utf-8")
    mounts = adapter.auth_mounts(SimpleNamespace(host_agent_home=host_home))
    assert any(mount.container_path == "/workspace/.claude/.credentials.json" for mount in mounts)

    spec = adapter.skill_exposure(
        SkillExposureContext(
            result_dir=tmp_path / "results",
            container_home=tmp_path / ".claude-container",
            mode="with_skills",
            skills_enabled=True,
            sdk_image_kind="test-skills",
        )
    )
    assert spec.mechanism_type == "launch_flag"
    assert spec.launch_args == ["--add-dir", str(tmp_path / ".claude-container" / "skills")]
    assert spec.metadata_files == []


def test_claude_adapter_tracks_caller_supplied_cli_version():
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter("claude")

    build_args = adapter.build_args(cli_version="2.1.250")

    assert build_args["AGENT_INSTALL_COMMAND"] == 'npm install -g "@anthropic-ai/claude-code@2.1.250"'



def test_sdk_skills_setup_default_agent_home_is_neutral(monkeypatch):
    from skill_uplift.analysis.harness.container import sdk_skills_setup

    monkeypatch.delenv("BENCHMARK_AGENT_HOME", raising=False)

    assert sdk_skills_setup.agent_home() == Path("/workspace/agent-home")


def test_adapter_auth_mounts_reject_path_components(tmp_path):
    from types import SimpleNamespace

    import yaml

    from skill_uplift.analysis.harness.agents.config import ConfigurableAgentAdapter

    config_path = tmp_path / "bad-agent.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "name": "bad",
                "display_name": "Bad",
                "agent_home_env": "BAD_HOME",
                "container_home": "/workspace/.bad",
                "launch": {
                    "argv": ["bad", "{prompt_file}"],
                    "prompt_input_mode": "file_arg",
                },
                "skill_exposure": {"mechanism_type": "none"},
                "final_message": {"source_type": "not_available"},
                "events": {"parser": "generic_jsonl"},
                "usage": {"parser": "generic_cli_usage"},
                "activity": {"parser": "generic_jsonl_activity"},
                "exit": {"classifier": "generic_cli"},
                "auth": {"files": [{"source": "../token.json", "target": "token.json"}]},
            }
        ),
        encoding="utf-8",
    )
    adapter = ConfigurableAgentAdapter(config_path)

    try:
        adapter.auth_mounts(SimpleNamespace(host_agent_home=tmp_path))
    except ValueError as exc:
        assert "auth file source must be a file name" in str(exc)
    else:
        raise AssertionError("auth mount source paths should not escape the configured agent home")


def test_agent_config_rejects_unknown_skill_exposure_mechanism(tmp_path):
    import yaml

    from skill_uplift.analysis.harness.agents.config import AgentConfig

    config_path = tmp_path / "bad-agent.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "name": "bad",
                "display_name": "Bad",
                "agent_home_env": "BAD_HOME",
                "container_home": "/workspace/.bad",
                "launch": {
                    "argv": ["bad", "{prompt_file}"],
                    "prompt_input_mode": "file_arg",
                },
                "skill_exposure": {"mechanism_type": "magic_marketplace"},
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
        assert "skill_exposure.mechanism_type" in str(exc)
        assert "preinstalled_home" in str(exc)
        assert "launch_flag" in str(exc)
    else:
        raise AssertionError("adapter configs should reject unsupported skill exposure mechanisms")


def test_agent_config_rejects_unsafe_legacy_artifact_prefix(tmp_path):
    import yaml

    from skill_uplift.analysis.harness.agents.config import AgentConfig

    config_path = tmp_path / "bad-agent.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "name": "bad",
                "display_name": "Bad",
                "agent_home_env": "BAD_HOME",
                "container_home": "/workspace/.bad",
                "legacy_artifact_prefixes": ["../../escape"],
                "launch": {
                    "argv": ["bad", "{prompt_file}"],
                    "prompt_input_mode": "file_arg",
                },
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
        assert "legacy_artifact_prefixes" in str(exc)
        assert "bare file prefixes" in str(exc)
    else:
        raise AssertionError("legacy artifact prefixes must not contain path separators")


def test_codex_model_recovered_from_session_rollout_evidence(tmp_path, monkeypatch):
    import json as json_module

    from skill_uplift.analysis.harness.agent_identity import (
        OBSERVED_SESSION_MODEL_SOURCE,
        agent_session_file_snapshot,
        observed_agent_model_from_events_text,
        observed_agent_session_evidence_from_files,
    )

    agent_run = pytest.importorskip("skill_uplift.analysis.harness.container.agent_run")

    rollout_lines = [
        {"type": "session_meta", "payload": {"model_provider": "openai"}},
        {"type": "turn_context", "payload": {"turn_id": "t1", "model": "gpt-5.5"}},
    ]
    rollout_text = "\n".join(json_module.dumps(line) for line in rollout_lines) + "\n"
    assert observed_agent_model_from_events_text(rollout_text) == "gpt-5.5"

    agent_home = tmp_path / ".codex"
    rollout_path = agent_home / "sessions" / "2026" / "07" / "03" / "rollout-2026-07-03.jsonl"
    rollout_path.parent.mkdir(parents=True)
    rollout_path.write_text(rollout_text, encoding="utf-8")
    evidence, evidence_path = observed_agent_session_evidence_from_files(agent_home / "sessions")
    assert evidence.get("model") == "gpt-5.5"
    assert evidence_path == rollout_path

    snapshot = agent_session_file_snapshot(agent_home / "sessions")
    stale_evidence, stale_path = observed_agent_session_evidence_from_files(
        agent_home / "sessions", previous_snapshot=snapshot
    )
    assert stale_evidence == {}
    assert stale_path is None

    result_dir = tmp_path / "results"
    result_dir.mkdir()
    config = agent_run.AgentRunConfig(
        mode="without_skills",
        use_preinstalled_skills=False,
        job_input_dir=tmp_path / "job",
        result_dir=result_dir,
        records_dir=result_dir / "records",
        run_root=tmp_path / "run",
        prompt_source=tmp_path / "prompt.txt",
        progress_interval_seconds=0,
        sdk_image_kind="test",
        agent="codex",
        agent_model="unspecified_default",
        agent_home=agent_home,
        agent_model_was_explicit=False,
    )
    rollout_path.write_text(rollout_text + "\n", encoding="utf-8")
    resolved = agent_run.resolve_model_from_session_evidence(config, snapshot)
    assert resolved.agent_model == "gpt-5.5"
    assert resolved.agent_model_source == OBSERVED_SESSION_MODEL_SOURCE
    captured = json_module.loads((result_dir / "agent_session_evidence.json").read_text(encoding="utf-8"))
    assert captured["model_source"] == OBSERVED_SESSION_MODEL_SOURCE
    assert captured["session_file"].startswith("sessions/")
    assert captured["turn_context"]["model"] == "gpt-5.5"
    assert "source_line_sha256" in captured["turn_context"]
    assert "model_provider" not in json_module.dumps(captured)

    explicit = agent_run.resolve_model_from_session_evidence(
        agent_run.AgentRunConfig(
            mode="without_skills",
            use_preinstalled_skills=False,
            job_input_dir=tmp_path / "job",
            result_dir=result_dir,
            records_dir=result_dir / "records",
            run_root=tmp_path / "run",
            prompt_source=tmp_path / "prompt.txt",
            progress_interval_seconds=0,
            sdk_image_kind="test",
            agent="codex",
            agent_model="gpt-5.6",
            agent_home=agent_home,
            agent_model_was_explicit=True,
        )
    )
    assert explicit.agent_model == "gpt-5.6"

    failed_result_dir = tmp_path / "failed-results"
    failed_result_dir.mkdir()
    failed_config = agent_run.replace(config, result_dir=failed_result_dir)

    def fail_evidence_write(*_args, **_kwargs):
        raise OSError("evidence destination is unavailable")

    monkeypatch.setattr(agent_run, "write_json", fail_evidence_write)
    unresolved = agent_run.resolve_model_from_session_evidence(failed_config)
    assert unresolved.agent_model == "unspecified_default"
    assert unresolved.agent_model_source == "adapter_default"


def test_codex_model_extractor_rejects_unrelated_payload_model():
    import json as json_module

    from skill_uplift.analysis.harness.agent_identity import observed_agent_model_from_events_text

    event = {"type": "tool_result", "payload": {"model": "application-model"}}

    assert observed_agent_model_from_events_text(json_module.dumps(event)) == ""


def test_codex_session_evidence_uses_latest_turn_context(tmp_path):
    import json as json_module

    from skill_uplift.analysis.harness.agent_identity import observed_agent_session_evidence_from_path

    rollout = tmp_path / "rollout.jsonl"
    rollout.write_text(
        "\n".join(
            [
                json_module.dumps(
                    {"timestamp": "2026-07-03T01:00:00Z", "type": "turn_context", "payload": {"model": "gpt-old"}}
                ),
                json_module.dumps(
                    {"timestamp": "2026-07-03T01:01:00Z", "type": "turn_context", "payload": {"model": "gpt-new"}}
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    evidence = observed_agent_session_evidence_from_path(rollout)

    assert evidence["model"] == "gpt-new"
    assert evidence["timestamp"] == "2026-07-03T01:01:00Z"
