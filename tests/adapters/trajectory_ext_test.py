import json
from pathlib import Path

from skill_uplift.adapters.trajectory import trajectory_events
from skill_uplift.adapters.trajectory_ext import EXTENSION_FILE, ensure_extension, load_extension


def _ts(seconds: int) -> str:
    return f"2026-12-06T22:{seconds // 60:02d}:{seconds % 60:02d}.000Z"


def _claude_trial(tmp_path: Path, agent: str = "claude-code") -> Path:
    trial = tmp_path / "trial"
    (trial / "agent" / "sessions" / "projects" / "-workspace").mkdir(parents=True)
    trajectory = {
        "session_id": "s",
        "agent": {"name": agent, "model_name": "m"},
        "steps": [
            {"step_id": 1, "timestamp": _ts(1), "source": "user", "message": "Do it."},
            {
                "step_id": 2,
                "timestamp": _ts(2),
                "source": "agent",
                "message": "",
                "tool_calls": [{"tool_call_id": "t1", "function_name": "Bash", "arguments": {"command": "python job.py"}}],
                "observation": {"results": [{"source_call_id": "t1", "content": "done"}]},
            },
            {"step_id": 3, "timestamp": _ts(50), "source": "agent", "message": "Finished."},
        ],
        "final_metrics": {"total_cost_usd": 0.5},
    }
    (trial / "agent" / "trajectory.json").write_text(json.dumps(trajectory))
    session = [
        {"type": "assistant", "uuid": "a1", "timestamp": _ts(2), "requestId": "req-1",
         "message": {"content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}]}},
        {"type": "user", "uuid": "u1", "timestamp": _ts(42),
         "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "done"}]}},
        {"type": "assistant", "uuid": "a2", "timestamp": _ts(50), "requestId": "req-2",
         "message": {"content": [{"type": "text", "text": "Finished."}]}},
    ]
    (trial / "agent" / "sessions" / "projects" / "-workspace" / "s.jsonl").write_text(
        "\n".join(json.dumps(e) for e in session) + "\n"
    )
    stream = [
        {"type": "tool_progress", "tool_use_id": "t1", "tool_name": "Bash", "elapsed_time_seconds": 20},
        {"type": "system", "subtype": "task_started", "task_id": "bg1", "tool_use_id": "t1", "description": "run job",
         "written_at": _ts(3)},
        {"type": "system", "subtype": "task_notification", "task_id": "bg1", "status": "completed", "written_at": _ts(40)},
        {"type": "system", "subtype": "thinking_tokens", "estimated_tokens": 7, "written_at": _ts(2)},
        {"type": "result", "subtype": "success", "duration_ms": 49000, "duration_api_ms": 9000, "num_turns": 2,
         "total_cost_usd": 0.61, "usage": {"input_tokens": 3, "output_tokens": 4}, "result": "Finished.",
         "written_at": _ts(51)},
    ]
    (trial / "agent" / "claude-code.txt").write_text("\n".join(json.dumps(e) for e in stream) + "\nnot json\n")
    return trial


def test_the_claude_extension_records_what_the_trajectory_lacks(tmp_path: Path):
    trial = _claude_trial(tmp_path)

    assert ensure_extension(trial) == trial / EXTENSION_FILE
    ext = load_extension(trial)

    assert ext["steps"] == {"2": {"request_id": "req-1"}, "3": {"request_id": "req-2"}}
    assert ext["tool_calls"]["t1"] == {"started_at": _ts(2), "finished_at": _ts(42)}
    # Progress without its own time is placed at the call's start plus the elapsed time.
    assert ext["progress"] == [{"tool_call_id": "t1", "tool_name": "Bash", "elapsed_seconds": 20, "timestamp": _ts(22)}]
    assert ext["background_tasks"][0] == {
        "task_id": "bg1", "tool_call_id": "t1", "description": "run job",
        "started_at": _ts(3), "status": "completed", "finished_at": _ts(40),
    }
    assert ext["results"][0]["total_cost_usd"] == 0.61 and ext["results"][0]["duration_api_ms"] == 9000
    assert ext["reasoning"] == [{"timestamp": _ts(2), "estimated_tokens": 7}]


def test_events_use_the_extension_when_present(tmp_path: Path):
    trial = _claude_trial(tmp_path)
    ensure_extension(trial)

    events = trajectory_events(trial / "agent" / "trajectory.json", {}, load_extension(trial))

    result = next(e for e in events if e["type"] == "user" and e["message"]["content"][0]["type"] == "tool_result")
    assert result["timestamp"] == _ts(42)  # the recorded finish, not the next step's time
    assert {e.get("request_id") for e in events if e["type"] == "assistant"} == {"req-1", "req-2"}
    assert [e["type"] for e in events if e["type"] == "tool_progress"] == ["tool_progress"]
    assert {e["subtype"] for e in events if e["type"] == "system"} >= {"task_started", "task_notification", "thinking_tokens"}
    finals = [e for e in events if e["type"] == "result"]
    assert len(finals) == 1 and finals[0]["total_cost_usd"] == 0.61  # the agent's own cost
    assert [e["timestamp"] for e in events] == sorted(e["timestamp"] for e in events)


def test_the_extension_is_written_once(tmp_path: Path):
    trial = _claude_trial(tmp_path)
    path = ensure_extension(trial)
    path.write_text(json.dumps({"schema_version": 2, "results": []}))

    ensure_extension(trial)

    assert json.loads(path.read_text()) == {"schema_version": 2, "results": []}


def test_an_agent_without_an_extractor_gets_no_extension(tmp_path: Path):
    trial = _claude_trial(tmp_path, agent="opencode")

    assert ensure_extension(trial) is None
    assert not (trial / EXTENSION_FILE).exists()
    assert load_extension(trial) == {}


def test_the_extension_is_never_written_or_read_through_a_link(tmp_path: Path):
    trial = _claude_trial(tmp_path)
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"schema_version": 2, "results": [{"total_cost_usd": 9}]}))
    (trial / EXTENSION_FILE).symlink_to(outside)

    assert ensure_extension(trial) is None
    assert load_extension(trial) == {}
    assert json.loads(outside.read_text())["results"][0]["total_cost_usd"] == 9


def test_an_unknown_extension_version_is_ignored(tmp_path: Path):
    trial = _claude_trial(tmp_path)
    (trial / EXTENSION_FILE).write_text(json.dumps({"schema_version": 99, "results": [{"total_cost_usd": 9}]}))

    assert load_extension(trial) == {}


# ---------- agent-neutral events (any Harbor agent) ----------

FIXTURES = Path(__file__).parent / "fixtures"


def _events_text(events: list[dict]) -> str:
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter

    adapter = load_agent_adapter("codex")
    lines = []
    for event in events:
        normalized = adapter.normalize_event(json.dumps(event)) or event
        normalized["harness_timestamp"] = event.get("timestamp")
        lines.append(json.dumps(normalized))
    return "\n".join(lines) + "\n"


def test_codex_commands_and_exit_codes_from_harbor_output():
    # Produced by Harbor 0.27.0's own Codex converter (Codex.convert_trajectory)
    # from a rollout with two exec_command calls; the second exited with code 1.
    events = trajectory_events(FIXTURES / "harbor_codex_trajectory.json", {})

    from skill_uplift.analysis.harness.reports._events import agent_command_spans

    spans = agent_command_spans({"agent_events_text": _events_text(events)})
    assert [(s["command"], s["exit_code"]) for s in spans] == [("ls -la", 0), ("python job.py", 1)]
    assert [s["status"] for s in spans] == ["completed", "failed"]


def test_malformed_trajectory_parts_are_skipped(tmp_path: Path):
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps({
        "session_id": "s",
        "agent": "not an object",
        "steps": [
            None,
            "text",
            {"step_id": 2, "timestamp": _ts(2), "source": "agent", "message": "",
             "tool_calls": [None, {"tool_call_id": "t1", "function_name": "Bash", "arguments": {"command": "ls"}}],
             "observation": {"results": [None, {"source_call_id": "t1", "content": "ok"}]},
             "metrics": "bad"},
        ],
        "final_metrics": [],
    }))

    events = trajectory_events(path, {"agent_execution": "bad"}, {"tool_calls": []})

    assert [b["input"]["command"] for e in events if e["type"] == "assistant" for b in e["message"]["content"] if b["type"] == "tool_use"] == ["ls"]


def test_an_invalid_extension_falls_back_to_the_trajectory(tmp_path: Path):
    trial = _claude_trial(tmp_path)
    (trial / EXTENSION_FILE).write_text(json.dumps({"schema_version": 2, "tool_calls": ["not", "a", "map"]}))

    assert load_extension(trial) == {}
    assert trajectory_events(trial / "agent" / "trajectory.json", {}, load_extension(trial))


def test_a_missing_timestamp_keeps_the_command_span(tmp_path: Path):
    trajectory = {
        "session_id": "s",
        "steps": [
            {"step_id": 1, "timestamp": _ts(1), "source": "agent", "message": "",
             "tool_calls": [{"tool_call_id": "t1", "function_name": "Bash", "arguments": {"command": "sleep 5"}}],
             "observation": {"results": [{"source_call_id": "t1", "content": "done"}]}},
            {"step_id": 2, "source": "agent", "message": "Done."},  # no timestamp
        ],
    }
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps(trajectory))

    events = trajectory_events(path, {"agent_execution": {"finished_at": _ts(9)}})

    from skill_uplift.analysis.harness.reports._events import agent_command_spans

    order = [(e["type"], (e.get("message") or {}).get("content", [{}])[0].get("type")) for e in events]
    assert order.index(("assistant", "tool_use")) < order.index(("user", "tool_result"))
    assert [s["command"] for s in agent_command_spans({"agent_events_text": _events_text(events)})] == ["sleep 5"]


def _spans(events: list[dict]) -> list[tuple]:
    from skill_uplift.analysis.harness.reports._events import agent_command_spans

    return [(s["command"], s["exit_code"], s["status"]) for s in agent_command_spans({"agent_events_text": _events_text(events)})]


def _one_call_trajectory(tmp_path: Path, name: str, arguments: dict, result: dict) -> Path:
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps({"session_id": "s", "steps": [
        {"step_id": 1, "timestamp": _ts(1), "source": "agent", "message": "",
         "tool_calls": [{"tool_call_id": "t1", "function_name": name, "arguments": arguments}],
         "observation": {"results": [{"source_call_id": "t1", **result}]}},
        {"step_id": 2, "timestamp": _ts(5), "source": "agent", "message": "Done."},
    ]}))
    return path


def test_printed_exit_text_never_overrides_the_codex_header(tmp_path: Path):
    content = "Chunk ID: a1\nWall time: 0.1 seconds\nProcess exited with code 0\nOriginal token count: 4\nOutput:\nExit code 7\n"
    path = _one_call_trajectory(tmp_path, "exec_command", {"cmd": "echo 'Exit code 7'"}, {"content": content})

    assert _spans(trajectory_events(path, {})) == [("echo 'Exit code 7'", 0, "completed")]


def test_exit_text_outside_a_recognized_header_is_ignored(tmp_path: Path):
    path = _one_call_trajectory(tmp_path, "bash", {"command": "cat log"}, {"content": "Process exited with code 3\n"})

    assert _spans(trajectory_events(path, {})) == [("cat log", 0, "completed")]


def test_an_opencode_tool_error_fails_the_command(tmp_path: Path):
    # Harbor's OpenCode converter records a failed tool in the result's extra.error.
    path = _one_call_trajectory(tmp_path, "bash", {"command": "python job.py"},
                                {"content": "No such file", "extra": {"error": "No such file"}})

    assert _spans(trajectory_events(path, {})) == [("python job.py", 1, "failed")]


def test_a_structured_exit_code_wins(tmp_path: Path):
    path = _one_call_trajectory(tmp_path, "run_shell_command", {"command": "make"},
                                {"content": "Exit code 0", "extra": {"metadata": {"exit_code": 2}}})

    assert _spans(trajectory_events(path, {})) == [("make", 2, "failed")]


def test_the_extractor_skips_a_null_step(tmp_path: Path):
    trial = _claude_trial(tmp_path)
    trajectory = json.loads((trial / "agent" / "trajectory.json").read_text())
    trajectory["steps"].insert(1, None)
    (trial / "agent" / "trajectory.json").write_text(json.dumps(trajectory))

    assert ensure_extension(trial) == trial / EXTENSION_FILE
    assert load_extension(trial)["steps"] == {"2": {"request_id": "req-1"}, "3": {"request_id": "req-2"}}


def test_a_wrongly_typed_extension_field_falls_back_to_the_trajectory(tmp_path: Path):
    trial = _claude_trial(tmp_path)
    (trial / EXTENSION_FILE).write_text(json.dumps({"schema_version": 2, "results": [{"result": 42}]}))

    assert load_extension(trial) == {}


def test_a_codex_command_that_finishes_after_polling_takes_the_final_exit():
    # Harbor 0.27.0's Codex converter on a rollout where exec_command returned a
    # running session, one write_stdin poll was still running, and the next
    # poll reported exit code 2.
    events = trajectory_events(FIXTURES / "harbor_codex_polling_trajectory.json", {})

    assert ("python job.py", 2, "failed") in _spans(events)


def test_a_command_never_seen_to_finish_has_no_exit_code(tmp_path: Path):
    content = "Chunk ID: c1\nWall time: 1.0 seconds\nProcess running with session ID 9\nOriginal token count: 1\nOutput:\nstarting\n"
    path = _one_call_trajectory(tmp_path, "exec_command", {"cmd": "python serve.py"}, {"content": content})

    events = trajectory_events(path, {})

    results = [e for e in events if e["type"] == "user" and e["message"]["content"][0]["type"] == "tool_result"]
    assert [r["tool_use_result"]["exit_status"] for r in results] == ["unknown"]  # no outcome recorded
    assert "starting" in results[0]["message"]["content"][0]["content"]


def test_a_pi_tool_error_fails_the_command(tmp_path: Path):
    # Harbor's Pi converter records a failed tool as extra.is_error.
    path = _one_call_trajectory(tmp_path, "bash", {"command": "pytest"},
                                {"content": "1 failed", "extra": {"tool_name": "bash", "is_error": True}})

    assert _spans(trajectory_events(path, {})) == [("pytest", 1, "failed")]


def test_printed_exit_text_in_a_successful_command_is_ignored(tmp_path: Path):
    path = _one_call_trajectory(tmp_path, "bash", {"command": "cat run.log"}, {"content": "step 3\nExit code 7\n"})

    assert _spans(trajectory_events(path, {})) == [("cat run.log", 0, "completed")]


def test_claudes_error_header_gives_the_exit_code(tmp_path: Path):
    path = _one_call_trajectory(tmp_path, "Bash", {"command": "false"},
                                {"content": "Exit code 3\nboom", "extra": {"tool_result_is_error": True}})

    assert _spans(trajectory_events(path, {})) == [("false", 3, "failed")]


def test_an_extension_that_cannot_be_saved_is_used_in_memory(tmp_path: Path):
    from skill_uplift.adapters.trajectory_ext import trial_extension

    trial = _claude_trial(tmp_path)
    trial.chmod(0o555)
    try:
        extension = trial_extension(trial)
    finally:
        trial.chmod(0o755)

    assert extension["results"][0]["total_cost_usd"] == 0.61
    assert not (trial / EXTENSION_FILE).exists()


def _codex_chunk(chunk: str, status: str, output: str) -> str:
    return f"Chunk ID: {chunk}\nWall time: 1.0 seconds\n{status}\nOriginal token count: 1\nOutput:\n{output}\n"


def test_every_polled_chunk_stays_in_the_command_record(tmp_path: Path):
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps({"session_id": "s", "steps": [{
        "step_id": 1, "timestamp": _ts(1), "source": "agent", "message": "",
        "tool_calls": [
            {"tool_call_id": "c1", "function_name": "exec_command", "arguments": {"cmd": "python job.py"}},
            {"tool_call_id": "c2", "function_name": "write_stdin", "arguments": {"session_id": 7, "chars": ""}},
            {"tool_call_id": "c3", "function_name": "write_stdin", "arguments": {"session_id": 7, "chars": ""}},
        ],
        "observation": {"results": [
            {"source_call_id": "c1", "content": _codex_chunk("a", "Process running with session ID 7", "starting")},
            {"source_call_id": "c2", "content": _codex_chunk("b", "Process running with session ID 7", "nvflare ConfigError: bad job")},
            {"source_call_id": "c3", "content": _codex_chunk("c", "Process exited with code 0", "done")},
        ]},
    }]}))

    events = trajectory_events(path, {})

    command = next(e for e in events if e["type"] == "user" and e["message"]["content"][0]["tool_use_id"] == "c1")
    output = command["message"]["content"][0]["content"]
    assert "starting" in output and "ConfigError: bad job" in output and "done" in output


def test_a_codex_like_header_in_another_agents_output_is_not_read(tmp_path: Path):
    # OpenCode's bash printed a saved Codex log; only Codex's own tools carry that header.
    content = _codex_chunk("x", "Process exited with code 7", "old log")
    path = _one_call_trajectory(tmp_path, "bash", {"command": "cat codex.log"}, {"content": content})

    assert _spans(trajectory_events(path, {})) == [("cat codex.log", 0, "completed")]


def test_an_unreadable_extension_is_ignored(tmp_path: Path):
    from skill_uplift.adapters.trajectory_ext import trial_extension

    trial = _claude_trial(tmp_path)
    ensure_extension(trial)
    (trial / EXTENSION_FILE).chmod(0o000)
    try:
        assert load_extension(trial) == {}
        extension = trial_extension(trial)  # extracted again, in memory
    finally:
        (trial / EXTENSION_FILE).chmod(0o644)

    assert extension["results"][0]["total_cost_usd"] == 0.61


def test_claudes_camel_case_exit_code_is_read(tmp_path: Path):
    # Harbor keeps Claude's tool result metadata, which spells it exitCode.
    path = _one_call_trajectory(tmp_path, "Bash", {"command": "make"}, {
        "content": "build failed",
        "extra": {"tool_result_metadata": {"tool_use_result": {"stdout": "build failed", "exitCode": 7}}},
    })

    assert _spans(trajectory_events(path, {})) == [("make", 7, "failed")]


def test_polled_stdout_fragments_are_joined_as_written(tmp_path: Path):
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps({"session_id": "s", "steps": [{
        "step_id": 1, "timestamp": _ts(1), "source": "agent", "message": "",
        "tool_calls": [
            {"tool_call_id": "c1", "function_name": "exec_command", "arguments": {"cmd": "python job.py"}},
            {"tool_call_id": "c2", "function_name": "write_stdin", "arguments": {"session_id": 7, "chars": ""}},
            {"tool_call_id": "c3", "function_name": "write_stdin", "arguments": {"session_id": 7, "chars": ""}},
        ],
        "observation": {"results": [
            {"source_call_id": "c1", "content": "Chunk ID: a\nWall time: 1 seconds\nProcess running with session ID 7\nOutput:\nnvflare Config"},
            {"source_call_id": "c2", "content": "Chunk ID: b\nWall time: 1 seconds\nProcess running with session ID 7\nOutput:\nError: bad job\n"},
            {"source_call_id": "c3", "content": "Chunk ID: c\nWall time: 1 seconds\nProcess exited with code 0\nOutput:\ndone\n"},
        ]},
    }]}))

    events = trajectory_events(path, {})

    command = next(e for e in events if e["type"] == "user" and e["message"]["content"][0]["tool_use_id"] == "c1")
    output = command["message"]["content"][0]["content"]
    assert output.endswith("Output:\nnvflare ConfigError: bad job\ndone\n")
    assert [h.split("\n")[0] for h in command["tool_use_result"]["codex_poll_headers"]] == ["Chunk ID: b", "Chunk ID: c"]


def test_a_structured_poll_exit_closes_the_codex_session():
    # Harbor 0.27.0's Codex converter on a rollout whose final poll returned
    # structured output ({"output", "metadata": {"exit_code": 2}}) with no text
    # header; Harbor keeps that metadata in the step's tool_call_details.
    events = trajectory_events(FIXTURES / "harbor_codex_structured_poll_trajectory.json", {})

    assert ("python job.py", 2, "failed") in _spans(events)


def test_per_model_usage_survives_the_extension(tmp_path: Path):
    from skill_uplift.analysis.harness.agents.parsers import parse_claude_stream_usage

    trial = _claude_trial(tmp_path)
    stream = [json.loads(line) for line in (trial / "agent" / "claude-code.txt").read_text().splitlines() if line.startswith("{")]
    for event in stream:
        if event["type"] == "result":
            event["usage"] = {"input_tokens": 50, "output_tokens": 50}
            event["modelUsage"] = {
                "m": {"inputTokens": 10, "outputTokens": 10, "cacheReadInputTokens": 0, "cacheCreationInputTokens": 0},
                "aux": {"inputTokens": 40, "outputTokens": 40, "cacheReadInputTokens": 0, "cacheCreationInputTokens": 0},
            }
    (trial / "agent" / "claude-code.txt").write_text("\n".join(json.dumps(e) for e in stream) + "\n")
    ensure_extension(trial)

    events = trajectory_events(trial / "agent" / "trajectory.json", {}, load_extension(trial))
    events_path = tmp_path / "events.jsonl"
    events_path.write_text(_events_text(events))

    usage = parse_claude_stream_usage(events_path)
    assert (usage["input_tokens"], usage["output_tokens"]) == (10, 10)  # the primary model's, not 100 in total


def test_a_structured_launch_session_is_tracked_until_its_exit(tmp_path: Path):
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps({"session_id": "s", "steps": [{
        "step_id": 1, "timestamp": _ts(1), "source": "agent", "message": "",
        "tool_calls": [
            {"tool_call_id": "c1", "function_name": "exec_command", "arguments": {"cmd": "python job.py"}},
            {"tool_call_id": "c2", "function_name": "write_stdin", "arguments": {"session_id": 19, "chars": ""}},
        ],
        "observation": {"results": [
            {"source_call_id": "c1", "content": "starting\n"},
            {"source_call_id": "c2", "content": "nvflare ConfigError: bad job\n"},
        ]},
        # Harbor's per-call metadata: the launch's session, the poll's exit.
        "extra": {"tool_call_details": {"c1": {"metadata": {"session_id": 19}}, "c2": {"metadata": {"exit_code": 2}}}},
    }]}))

    events = trajectory_events(path, {})

    assert ("python job.py", 2, "failed") in _spans(events)
    command = next(e for e in events if e["type"] == "user" and e["message"]["content"][0]["tool_use_id"] == "c1")
    assert "ConfigError: bad job" in command["message"]["content"][0]["content"]  # headerless poll output kept


def test_an_older_extension_is_extracted_again_and_replaced(tmp_path: Path):
    trial = _claude_trial(tmp_path)
    # The saved summary is the same session summary (same time) as the one in the logs.
    (trial / EXTENSION_FILE).write_text(json.dumps({"schema_version": 1, "results": [{"timestamp": _ts(51), "total_cost_usd": 9.0}]}))

    from skill_uplift.adapters.trajectory_ext import trial_extension

    extension = trial_extension(trial)

    assert [r["total_cost_usd"] for r in extension["results"]] == [0.61]  # replaced from the original logs
    assert json.loads((trial / EXTENSION_FILE).read_text())["schema_version"] == 2


def test_a_command_still_running_at_the_end_keeps_its_output_with_an_unknown_exit(tmp_path: Path):
    content = "Chunk ID: a\nWall time: 1 seconds\nProcess running with session ID 4\nOutput:\nnvflare ConfigError: bad job\n"
    path = _one_call_trajectory(tmp_path, "exec_command", {"cmd": "python job.py"}, {"content": content})

    events = trajectory_events(path, {"agent_execution": {"finished_at": _ts(40)}})

    from skill_uplift.analysis.harness.reports._events import agent_command_spans

    spans = agent_command_spans({"agent_events_text": _events_text(events)})
    assert [(s["command"], s["exit_code"], s["status"]) for s in spans] == [("python job.py", None, "unknown")]
    assert "ConfigError: bad job" in spans[0]["output"]


def test_a_malformed_extension_version_is_ignored(tmp_path: Path):
    from skill_uplift.adapters.trajectory_ext import trial_extension

    trial = _claude_trial(tmp_path)
    (trial / EXTENSION_FILE).write_text(json.dumps({"schema_version": [], "results": []}))

    assert load_extension(trial) == {}
    assert trial_extension(trial)["results"][0]["total_cost_usd"] == 0.61


def test_a_command_with_an_unknown_exit_is_never_a_success(tmp_path: Path):
    from skill_uplift.analysis.harness.reports._events import command_succeeded

    content = "Chunk ID: a\nWall time: 1 seconds\nProcess running with session ID 4\nOutput:\nSimulation workspace: /tmp/simulation\n"
    path = _one_call_trajectory(tmp_path, "exec_command", {"cmd": "python job.py"}, {"content": content})

    from skill_uplift.analysis.harness.reports._events import agent_command_spans

    span = agent_command_spans({"agent_events_text": _events_text(trajectory_events(path, {}))})[0]
    assert "Simulation workspace" in span["output"]  # kept as evidence
    assert not command_succeeded(span)


def test_a_pending_retry_does_not_hide_an_earlier_failure(tmp_path: Path):
    from skill_uplift.analysis.harness.reports._events import event_timeline_from_text, terminal_failure_anchor

    failed = "Chunk ID: a\nWall time: 3 seconds\nProcess exited with code 1\nOutput:\nTraceback (most recent call last):\nModuleNotFoundError: No module named 'nvflare.app_opt.pt.recipes'\n"
    pending = "Chunk ID: b\nWall time: 1 seconds\nProcess running with session ID 4\nOutput:\nSimulation workspace: /tmp/simulation\n"
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps({"session_id": "s", "steps": [
        {"step_id": 1, "timestamp": _ts(1), "source": "agent", "message": "",
         "tool_calls": [{"tool_call_id": "c1", "function_name": "exec_command", "arguments": {"cmd": "python job.py"}}],
         "observation": {"results": [{"source_call_id": "c1", "content": failed}]}},
        {"step_id": 2, "timestamp": _ts(5), "source": "agent", "message": "",
         "tool_calls": [{"tool_call_id": "c2", "function_name": "exec_command", "arguments": {"cmd": "python job.py"}}],
         "observation": {"results": [{"source_call_id": "c2", "content": pending}]}},
    ]}))

    timeline = event_timeline_from_text(_events_text(trajectory_events(path, {"agent_execution": {"finished_at": _ts(9)}})))

    assert terminal_failure_anchor(timeline) is not None  # the failure still stands


def test_an_older_extension_without_logs_is_ignored(tmp_path: Path):
    from skill_uplift.adapters.trajectory_ext import trial_extension

    trial = _claude_trial(tmp_path)
    (trial / "agent" / "claude-code.txt").unlink()
    (trial / "agent" / "sessions" / "projects" / "-workspace" / "s.jsonl").unlink()
    (trial / EXTENSION_FILE).write_text(json.dumps({"schema_version": 1, "results": [{"total_cost_usd": 0.61}]}))

    assert trial_extension(trial) == {}  # the report uses the trajectory alone


def _failed_codex_command(output: str) -> str:
    return f"Chunk ID: a\nWall time: 2 seconds\nProcess exited with code 1\nOutput:\n{output}"


def test_a_file_edit_never_erases_the_previous_commands_failure(tmp_path: Path):
    from skill_uplift.analysis.harness.reports._events import event_timeline_from_text, terminal_failure_anchor

    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps({"session_id": "s", "steps": [
        {"step_id": 1, "timestamp": _ts(1), "source": "agent", "message": "",
         "tool_calls": [{"tool_call_id": "c1", "function_name": "exec_command", "arguments": {"cmd": "python job.py"}}],
         "observation": {"results": [{"source_call_id": "c1", "content": _failed_codex_command(
             "Traceback (most recent call last):\nModuleNotFoundError: No module named 'torchvision'\n")}]}},
        {"step_id": 2, "timestamp": _ts(3), "source": "agent", "message": "",
         "tool_calls": [{"tool_call_id": "c2", "function_name": "apply_patch", "arguments": {"input": "*** Begin Patch"}}],
         "observation": {"results": [{"source_call_id": "c2", "content": "Success. Updated the following files: job.py"}]}},
    ]}))

    timeline = event_timeline_from_text(_events_text(trajectory_events(path, {})))

    command = next(item for item in timeline if item["kind"] == "command")
    assert "ModuleNotFoundError" in command["output"]
    assert terminal_failure_anchor(timeline) is not None


def test_the_task_prompt_is_not_the_agents_prediction(tmp_path: Path):
    from skill_uplift.analysis.harness.reports._events import predicted_failure_message

    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps({"session_id": "s", "steps": [
        {"step_id": 1, "timestamp": _ts(1), "source": "user", "message": "Convert the code. The job will fail if nvflare is missing."},
        {"step_id": 2, "timestamp": _ts(2), "source": "agent", "message": "",
         "tool_calls": [{"tool_call_id": "c1", "function_name": "exec_command", "arguments": {"cmd": "python job.py"}}],
         "observation": {"results": [{"source_call_id": "c1", "content": _failed_codex_command(
             "ModuleNotFoundError: No module named 'nvflare'\n")}]}},
    ]}))
    events_text = _events_text(trajectory_events(path, {}))

    assert predicted_failure_message(events_text) is None
    # The same words from the agent are its prediction.
    agent_said = events_text.replace('"type": "user"', '"type": "assistant"', 1)
    assert predicted_failure_message(agent_said) is not None


def test_the_task_prompt_is_not_the_agents_intent(tmp_path: Path):
    from skill_uplift.analysis.harness.sdks.nvflare._logic import _recent_command_intent

    output = "usage: job.py [-h] [--epochs EPOCHS]\njob.py: error: unrecognized arguments: --epcohs 3\n"
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps({"session_id": "s", "steps": [
        {"step_id": 1, "timestamp": _ts(1), "source": "user",
         "message": "Convert the code. The argument parser should reject invalid arguments."},
        {"step_id": 2, "timestamp": _ts(2), "source": "agent", "message": "",
         "tool_calls": [{"tool_call_id": "c1", "function_name": "exec_command", "arguments": {"cmd": "python job.py --epcohs 3"}}],
         "observation": {"results": [{"source_call_id": "c1", "content":
             f"Chunk ID: a\nWall time: 1 seconds\nProcess exited with code 2\nOutput:\n{output}"}]}},
    ]}))

    intents = _recent_command_intent({"agent_events_text": _events_text(trajectory_events(path, {}))})

    assert all("argument parser should reject" not in text for texts in intents.values() for text in texts)


def test_subagent_commands_are_reported_with_namespaced_call_ids(tmp_path: Path):
    path = tmp_path / "trajectory.json"
    failed = "Chunk ID: a\nWall time: 1 seconds\nProcess exited with code 1\nOutput:\nTraceback: boom\n"
    passed = "Chunk ID: b\nWall time: 1 seconds\nProcess exited with code 0\nOutput:\nfiles\n"
    path.write_text(json.dumps({"session_id": "s", "steps": [
        {"step_id": 1, "timestamp": _ts(1), "source": "agent", "message": "",
         "tool_calls": [{"tool_call_id": "call_1", "function_name": "exec_command", "arguments": {"cmd": "ls"}}],
         "observation": {"results": [{"source_call_id": "call_1", "content": passed}]}},
    ], "subagent_trajectories": [{"trajectory_id": "child-1", "session_id": "s", "steps": [
        # The subagent reuses the root's call ID; the two must not be confused.
        {"step_id": 1, "timestamp": _ts(3), "source": "agent", "message": "",
         "tool_calls": [{"tool_call_id": "call_1", "function_name": "exec_command", "arguments": {"cmd": "python job.py"}}],
         "observation": {"results": [{"source_call_id": "call_1", "content": failed}]}},
    ]}]}))

    spans = _spans(trajectory_events(path, {}))

    assert spans == [("ls", 0, "completed"), ("python job.py", 1, "failed")]


def test_a_system_note_is_not_the_agents_prediction(tmp_path: Path):
    from skill_uplift.analysis.harness.reports._events import predicted_failure_message

    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps({"session_id": "s", "steps": [
        {"step_id": 1, "timestamp": _ts(1), "source": "system", "message": "Note: the job will fail if nvflare is missing."},
        {"step_id": 2, "timestamp": _ts(2), "source": "agent", "message": "",
         "tool_calls": [{"tool_call_id": "c1", "function_name": "bash", "arguments": {"command": "python job.py"}}],
         "observation": {"results": [{"source_call_id": "c1", "content": "ModuleNotFoundError: No module named 'nvflare'\n",
                                      "extra": {"is_error": True}}]}},
    ]}))

    events = trajectory_events(path, {})

    assert [e["type"] for e in events if "Note:" in json.dumps(e)] == ["system"]
    assert predicted_failure_message(_events_text(events)) is None


def test_a_parent_message_is_not_a_subagent_commands_intent(tmp_path: Path):
    from skill_uplift.analysis.harness.sdks.nvflare._logic import _recent_command_intent

    output = "usage: job.py [-h] [--epochs EPOCHS]\njob.py: error: unrecognized arguments: --epcohs 3\n"
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps({"session_id": "s", "steps": [
        {"step_id": 1, "timestamp": _ts(1), "source": "agent",
         "message": "Preflight: the argument parser should reject invalid arguments."},
    ], "subagent_trajectories": [{"trajectory_id": "child-1", "steps": [
        {"step_id": 1, "timestamp": _ts(2), "source": "agent", "message": "",
         "tool_calls": [{"tool_call_id": "c1", "function_name": "exec_command", "arguments": {"cmd": "python job.py --epcohs 3"}}],
         "observation": {"results": [{"source_call_id": "c1", "content":
             f"Chunk ID: a\nWall time: 1 seconds\nProcess exited with code 2\nOutput:\n{output}"}]}},
    ]}]}))

    intents = _recent_command_intent({"agent_events_text": _events_text(trajectory_events(path, {}))})

    assert all("Preflight" not in text for texts in intents.values() for text in texts)


def test_copied_context_from_a_resumed_session_does_not_count(tmp_path: Path):
    from skill_uplift.analysis.harness.agents.parsers import parse_claude_stream_usage
    from skill_uplift.analysis.harness.reports._events import event_timeline_from_text, terminal_failure_anchor

    failed = "Traceback (most recent call last):\nModuleNotFoundError: No module named 'torchvision'\n"
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps({"session_id": "s", "steps": [
        # History from the earlier session that Pi resumed.
        {"step_id": 1, "timestamp": "2026-12-06T21:00:01.000Z", "source": "agent", "message": "Running the job.", "is_copied_context": True,
         "metrics": {"prompt_tokens": 40, "completion_tokens": 20},
         "tool_calls": [{"tool_call_id": "old", "function_name": "bash", "arguments": {"command": "python job.py"}}],
         "observation": {"results": [{"source_call_id": "old", "content": failed, "extra": {"is_error": True}}]}},
        {"step_id": 2, "timestamp": _ts(5), "source": "agent", "message": "Done.",
         "metrics": {"prompt_tokens": 0, "completion_tokens": 0}},
    ], "final_metrics": {"total_prompt_tokens": 0, "total_completion_tokens": 0}}))

    events = trajectory_events(path, {})
    events_path = tmp_path / "events.jsonl"
    events_path.write_text(_events_text(events))

    assert _spans(events) == []  # the historical command is not this run's activity
    assert terminal_failure_anchor(event_timeline_from_text(events_path.read_text())) is None
    usage = parse_claude_stream_usage(events_path)
    assert (usage["input_tokens"], usage["output_tokens"]) == (0, 0)
    # An hour-old copied step neither anchors the run's start nor shows as activity.
    assert all(e.get("timestamp") != "2026-12-06T21:00:01.000Z" for e in events)
    assert events[0]["subtype"] == "init" and events[0]["timestamp"] == _ts(5)


def _code_mode_step(step_id: int, call_id: str, script: str, printed: list[dict]) -> dict:
    """A Codex code-mode step: one exec call whose script runs the commands,
    and the JSON lines the script printed."""
    content = "Script completed\nWall time 0.1 seconds\nOutput:\n\n" + "\n".join(json.dumps(p) for p in printed)
    return {"step_id": step_id, "timestamp": _ts(step_id), "source": "agent", "message": "",
            "tool_calls": [{"tool_call_id": call_id, "function_name": "exec", "arguments": {"input": script}}],
            "observation": {"results": [{"source_call_id": call_id, "content": content}]}}


def test_codex_code_mode_commands_are_reported_with_their_exit_codes(tmp_path: Path):
    script = (
        'const r=await Promise.allSettled([tools.exec_command({cmd:"ls -la",workdir:"/w"}),'
        'tools.exec_command({cmd:"python -c \\"import pandas\\"","max_output_tokens":100}),'
        'tools.exec_command({cmd:"cat missing.txt"})]);for(const x of r)text(x);\n'
    )
    printed = [
        {"status": "fulfilled", "value": {"chunk_id": "a", "exit_code": 0, "output": "total 0\n"}},
        {"status": "fulfilled", "value": {"chunk_id": "b", "exit_code": 1, "output": "ModuleNotFoundError\n"}},
        {"status": "rejected", "reason": "sandbox denied"},
    ]
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps({"session_id": "s", "steps": [
        _code_mode_step(1, "c1", script, printed),
        {"step_id": 2, "timestamp": _ts(5), "source": "agent", "message": "Done."},
    ]}))

    assert _spans(trajectory_events(path, {})) == [
        ("ls -la", 0, "completed"), ('python -c "import pandas"', 1, "failed"), ("cat missing.txt", 1, "failed"),
    ]


def test_codex_code_mode_running_command_takes_the_exit_of_its_poll(tmp_path: Path):
    launch = 'const t=await tools.exec_command({cmd:"python job.py > run.log 2>&1","yield_time_ms":1000});text(t);\n'
    poll = 'const r=await Promise.allSettled([tools.write_stdin({session_id:91124,chars:""})]);for(const x of r)text(x);\n'
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps({"session_id": "s", "steps": [
        _code_mode_step(1, "c1", launch, [{"chunk_id": "a", "session_id": 91124, "output": ""}]),
        _code_mode_step(3, "c2", poll, [{"status": "fulfilled", "value": {"chunk_id": "b", "exit_code": 0, "output": "done\n"}}]),
        {"step_id": 4, "timestamp": _ts(6), "source": "agent", "message": "Done."},
    ]}))

    spans = _spans(trajectory_events(path, {}))
    assert ("python job.py > run.log 2>&1", 0, "completed") in spans


def test_codex_code_mode_reads_template_and_single_quoted_commands(tmp_path: Path):
    # Codex writes multi-line commands as `...` template literals; a background
    # job launched that way must not vanish from the run's commands.
    launch = (
        "text(await tools.exec_command({cmd:`mkdir -p /tmp/fs\nlog=\"$(mktemp /tmp/fs/sim.XXXXXX.log)\"\n"
        "printf 'Simulation log %s\\\\n' \"$log\"\npython job.py >\"$log\" 2>&1`,workdir:\"/w\",yield_time_ms:1000}))\n"
    )
    listing = "text(await tools.exec_command({cmd:'ls -la',workdir:'/w'}))\n"
    poll = 'const r=await Promise.allSettled([tools.write_stdin({session_id:31160,chars:""})]);for(const x of r)text(x);\n'
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps({"session_id": "s", "steps": [
        _code_mode_step(1, "c1", launch, [{"chunk_id": "a", "session_id": 31160, "output": "Simulation log /tmp/fs/sim.ab.log\n"}]),
        _code_mode_step(2, "c2", listing, [{"chunk_id": "b", "exit_code": 0, "output": "total 0\n"}]),
        _code_mode_step(3, "c3", poll, [{"status": "fulfilled", "value": {"chunk_id": "c", "exit_code": 0, "output": "done\n"}}]),
        {"step_id": 4, "timestamp": _ts(6), "source": "agent", "message": "Done."},
    ]}))

    spans = _spans(trajectory_events(path, {}))
    command = 'mkdir -p /tmp/fs\nlog="$(mktemp /tmp/fs/sim.XXXXXX.log)"\nprintf \'Simulation log %s\\n\' "$log"\npython job.py >"$log" 2>&1'
    assert (command, 0, "completed") in spans
    assert ("ls -la", 0, "completed") in spans


def test_code_mode_lists_mapped_to_exec_command_become_one_call_each():
    from skill_uplift.adapters.trajectory import _code_mode_calls

    objects = ('const cmds = [\n{cmd:"cat /root/.agents/skills/a/SKILL.md",workdir:"/w"},\n{cmd:"ls",workdir:"/w"}\n];'
               " await Promise.allSettled(cmds.map(x=>tools.exec_command(x)))")
    strings = ('const cmds=[\n"cat /root/.agents/skills/b/SKILL.md",\n"sed -n \'1,5p\' train.py"\n];'
               'await Promise.allSettled(cmds.map(cmd=>tools.exec_command({cmd,workdir:"/w"})))')
    assert _code_mode_calls(objects) == [("exec_command", {"cmd": "cat /root/.agents/skills/a/SKILL.md"}),
                                         ("exec_command", {"cmd": "ls"})]
    assert _code_mode_calls(strings) == [("exec_command", {"cmd": "cat /root/.agents/skills/b/SKILL.md"}),
                                         ("exec_command", {"cmd": "sed -n '1,5p' train.py"})]
    # Commands named at each call are unchanged.
    direct = 'await tools.exec_command({cmd:"pwd"}); await tools.exec_command({cmd:"ls"})'
    assert [a["cmd"] for _, a in _code_mode_calls(direct)] == ["pwd", "ls"]


def test_a_patch_beside_a_direct_command_is_not_read_as_a_mapped_batch():
    from skill_uplift.adapters.trajectory import _code_mode_calls

    script = ('const patch = ["*** Begin Patch", "*** End Patch"].join("\\n"); await tools.apply_patch(patch);\n'
              'text(await tools.exec_command({cmd:"python -B generate_job.py"}))')
    assert _code_mode_calls(script) == [("apply_patch", {}), ("exec_command", {"cmd": "python -B generate_job.py"})]


def test_a_patch_in_a_script_counts_as_a_write_and_takes_no_command_result():
    from skill_uplift.adapters.trajectory import _expand_code_mode
    from skill_uplift.why import tool_phase

    script = ('text(await tools.exec_command({cmd:"cat train.py"}));\n'
              'await tools.apply_patch("*** Begin Patch\\n*** End Patch");\n'
              'text(await tools.exec_command({cmd:"python job.py"}))')
    step = {"tool_calls": [{"tool_call_id": "c", "function_name": "exec", "arguments": {"input": script}}],
            "observation": {"results": [{"source_call_id": "c", "content":
                'Script ran\nOutput:\n{"exit_code": 0, "output": "src"}\n{"exit_code": 1, "output": "sim failed"}'}]}}
    out = _expand_code_mode(step)
    assert [c["function_name"] for c in out["tool_calls"]] == ["exec_command", "apply_patch", "exec_command"]
    assert [r["source_call_id"] for r in out["observation"]["results"]] == ["c#0", "c#2"]
    assert out["extra"]["tool_call_details"]["c#2"]["metadata"]["exit_code"] == 1
    assert tool_phase("apply_patch", {}) == "write"


def test_a_patch_only_script_becomes_a_write():
    from skill_uplift.adapters.trajectory import _expand_code_mode

    step = {"tool_calls": [{"tool_call_id": "c", "function_name": "exec",
                            "arguments": {"input": 'await tools.apply_patch("*** Begin Patch")'}}],
            "observation": {"results": [{"source_call_id": "c", "content": "Script ran"}]}}
    assert [c["function_name"] for c in _expand_code_mode(step)["tool_calls"]] == ["apply_patch"]


def test_batch_results_are_not_assigned_when_some_are_missing():
    from skill_uplift.adapters.trajectory import _expand_code_mode

    script = ('const cmds=[{cmd:"cat /root/.agents/skills/a/SKILL.md"},{cmd:"python job.py"}];'
              "await Promise.allSettled(cmds.map(x=>tools.exec_command(x)))")
    step = {"tool_calls": [{"tool_call_id": "c", "function_name": "exec", "arguments": {"input": script}}],
            "observation": {"results": [{"source_call_id": "c",
                                         "content": 'Script ran\nOutput:\n{"exit_code": 1, "output": "sim failed"}'}]}}
    out = _expand_code_mode(step)
    assert [c["arguments"]["cmd"] for c in out["tool_calls"]] == ["cat /root/.agents/skills/a/SKILL.md", "python job.py"]
    assert out["observation"]["results"] == []  # one result for two commands: none is guessed


def test_a_failed_patch_keeps_its_error():
    from skill_uplift.adapters.trajectory import _expand_code_mode

    script = ('text(await tools.exec_command({cmd:"cat train.py"}));\n'
              'text(await tools.apply_patch("*** Begin Patch"));\n'
              'text(await tools.exec_command({cmd:"python job.py"}))')
    error = "apply_patch verification failed: Failed to find expected lines in /workspace/source/train.py:\n    x = 1"
    step = {"tool_calls": [{"tool_call_id": "c", "function_name": "exec", "arguments": {"input": script}}],
            "observation": {"results": [{"source_call_id": "c", "content":
                'Script failed\nWall time 0.0 seconds\nOutput:\n{"exit_code": 0, "output": "src"}\n\nScript error:\n'
                + error}]}}
    out = _expand_code_mode(step)
    assert [c["function_name"] for c in out["tool_calls"]] == ["exec_command", "apply_patch", "exec_command"]
    results = {r["source_call_id"]: r for r in out["observation"]["results"]}
    assert results["c#0"]["content"] == "src"  # the command before it keeps its own result
    assert results["c#1"]["content"] == error and results["c#1"]["extra"]["is_error"] is True
    assert out["extra"]["tool_call_details"]["c#1"]["metadata"]["exit_code"] == 1
    assert "c#2" not in results  # never ran


def test_a_patch_call_with_spaces_is_recognized():
    from skill_uplift.adapters.trajectory import _code_mode_calls

    script = 'text(await tools.apply_patch ("*** Begin Patch")); text(await tools.exec_command({cmd:"ls"}))'
    assert [n for n, _ in _code_mode_calls(script)] == ["apply_patch", "exec_command"]


def test_a_failed_patch_that_is_not_recognized_keeps_the_script_and_its_error():
    from skill_uplift.adapters.trajectory import _expand_code_mode

    script = 'const t = tools; text(await t.apply_patch("*** Begin Patch")); text(await tools.exec_command({cmd:"ls"}))'
    content = "Script failed\nOutput:\n\nScript error:\napply_patch verification failed: Failed to find expected lines"
    step = {"tool_calls": [{"tool_call_id": "c", "function_name": "exec", "arguments": {"input": script}}],
            "observation": {"results": [{"source_call_id": "c", "content": content}]}}
    out = _expand_code_mode(step)
    assert [c["tool_call_id"] for c in out["tool_calls"]] == ["c"]
    assert out["observation"]["results"][0]["content"] == content


def test_codex_code_mode_reads_each_mapped_list_shape(tmp_path: Path):
    from skill_uplift.adapters.trajectory import _code_mode_commands

    def commands(script):
        return [arguments.get("cmd") for _, (_, arguments) in _code_mode_commands(script)]

    # [label, command] pairs: the label is not a command (it once shifted every result by one).
    assert commands('const calls=[["lightning","cat /s/a/SKILL.md"],["common","cat /s/b.md"]];'
                    'await Promise.allSettled(calls.map(async([k,cmd])=>[k,await tools.exec_command({cmd})]));'
                    ) == ["cat /s/a/SKILL.md", "cat /s/b.md"]
    assert commands('const xs=[["a","ls"],["b","pwd"]];'
                    'await Promise.allSettled(xs.map(([,cmd])=>tools.exec_command({cmd,workdir:"/w"})));'
                    ) == ["ls", "pwd"]
    assert commands('const xs=[["n",{cmd:"ls -la"}],["m",{cmd:"pwd"}]];'
                    'await Promise.all(xs.map(async ([k,a])=>text([k,await tools.exec_command(a)])));'
                    ) == ["ls -la", "pwd"]
    # A template over the mapped value and a string constant.
    assert commands('const root="/r/skills";await Promise.allSettled(["x/SKILL.md","y.md"].map('
                    'f=>tools.exec_command({cmd:`cat ${root}/${f}`})));'
                    ) == ["cat /r/skills/x/SKILL.md", "cat /r/skills/y.md"]
    # A .map formatting text inside a template is not a command list (zHiXjaH).
    assert commands('const r=await tools.exec_command({cmd:"ls /s"});'
                    'text(`${["a","b"].map(x=>`- ${x}`).join("\\n")}`);') == ["ls /s"]
    # "cat "+p, and a spread of mapped commands, keep their file names (uCkaqE6).
    assert commands('await Promise.allSettled(["/s/a.md","/s/b.md"].map(p=>tools.exec_command({cmd:"cat "+p})));'
                    ) == ["cat /s/a.md", "cat /s/b.md"]
    assert commands('const p="/s/x.md";await tools.exec_command({cmd:"cat "+p});') == ["cat /s/x.md"]
    # Mapped reads next to direct calls keep every command, in order (sgJHodZ, f49PTxV).
    assert commands('const ps=["/s/a.md","/s/b.md"];await Promise.allSettled([...ps.map(p=>tools.exec_command('
                    '{cmd:`cat ${p}`})),tools.exec_command({cmd:"ls"})]);') == ["cat /s/a.md", "cat /s/b.md", "ls"]
    assert commands('const ps=["/s/a.md"];const r=ps.map(p=>tools.exec_command({cmd:`cat ${p}`}));'
                    'r.push(tools.exec_command({cmd:"pwd"}));') == ["cat /s/a.md", "pwd"]
    assert commands('await tools.exec_command({cmd:"ls"});await Promise.all(["x"].map(f=>tools.exec_command('
                    '{cmd:`cat ${f}`})));') == ["ls", "cat x"]
    # Plain lists keep working.
    assert commands('await Promise.all([{cmd:"ls"},{cmd:"pwd"}].map(x=>tools.exec_command(x)));') == ["ls", "pwd"]
    assert commands('await Promise.all(["ls","pwd"].map(cmd=>tools.exec_command({cmd})));') == ["ls", "pwd"]


def test_codex_code_mode_fills_string_constants_in_templates_only(tmp_path: Path):
    from skill_uplift.adapters.trajectory import _code_mode_commands

    script = ('const p="/s/hf.md";await Promise.allSettled([tools.exec_command({cmd:`sed -n \'60,225p\' ${p}`}),'
              'tools.exec_command({cmd:"echo ${p}"})]);')
    assert [a.get("cmd") for _, (_, a) in _code_mode_commands(script)] == [
        "sed -n '60,225p' /s/hf.md", "echo ${p}"]  # a "..." string is not a template: the shell reads ${p}


def test_codex_code_mode_plain_text_output_is_shared_only_when_uncut(tmp_path: Path):
    script = ('const r=await Promise.allSettled([tools.exec_command({cmd:"cat /s/a.md"}),'
              'tools.exec_command({cmd:"ls"})]);for(const x of r)text(x.value?.output ?? x);\n')

    def step(content):
        return {"step_id": 1, "timestamp": _ts(1), "source": "agent", "message": "",
                "tool_calls": [{"tool_call_id": "c1", "function_name": "exec", "arguments": {"input": script}}],
                "observation": {"results": [{"source_call_id": "c1", "content": content}]}}

    def flags(content):
        path = tmp_path / "trajectory.json"
        path.write_text(json.dumps({"session_id": "s", "steps": [step(content)]}))
        return [((c.get("input") or {}).get("script_output_id"), (c.get("input") or {}).get("script_output"))
                for e in trajectory_events(path, {}) for c in (e.get("message") or {}).get("content") or []
                if isinstance(c, dict) and c.get("type") == "tool_use"]

    shown = flags("Script completed\nWall time 0.1 seconds\nOutput:\n# A\ntext\nfile.txt\n")
    assert [i for i, _ in shown] == ["c1", "c1"]
    assert [o for _, o in shown] == ["\n# A\ntext\nfile.txt\n", None]
    cut = "Script completed\nOutput:\nWarning: truncated output (original token count: 12431)\n# A\n"
    assert flags(cut) == [(None, None), (None, None)]


def test_codex_code_mode_reads_commands_run_through_stored_helpers():
    # gpt-6.3-astra (sweep 2026-12-17 Q5cb) stores helpers once and calls them in
    # later scripts: store("cmd", `async (cmd, args={}) => ...`); await eval(load("cmd"))(`ls`).
    from skill_uplift.adapters.trajectory import _code_mode_calls

    store: dict = {}

    def calls(script):
        return [(name, args) for name, args in _code_mode_calls(script, store)]

    assert calls('store("lib","/usr/lib/nvflare")\nstore("cmd",`async (cmd, args={})=>{let r=await '
                 'tools.exec_command({cmd,...args});text(r.output)}`)\nawait eval(load("cmd"))(`cd ${load(\'lib\')}; ls`)'
                 ) == [("exec_command", {"cmd": "cd /usr/lib/nvflare; ls"})]
    # A helper built on another: a template ${load("cmd")} and a concatenated prefix.
    assert calls('store("fl",`async (cmd,args={})=>(${load("cmd")})(\'cd ${load("lib")}; \'+cmd,args)`)\n'
                 'await eval(load(\'fl\'))(`ls recipe`)') == [("exec_command", {"cmd": "cd /usr/lib/nvflare; ls recipe"})]
    # A helper that calls another through eval(load(...)) in its own body, a line break before (.
    assert calls('store("skill",`async (p)=>eval(load("cmd"))("cat /s/"+p,{max_output_tokens:9})`)') == []
    assert calls("await eval(load\n('skill'))('x/SKILL.md')") == [("exec_command", {"cmd": "cat /s/x/SKILL.md"})]
    # A helper stored under "" and built by joining strings; write_stdin through a helper.
    assert calls('store("","async (c)=>("+load("cmd")+")(c)");await eval(load(""))("pwd")') == [
        ("exec_command", {"cmd": "pwd"})]
    assert calls('store("poll",`async (id,ms=1)=>text(await tools.write_stdin({session_id:id,chars:""}))`);'
                 'await eval(load("poll"))(93029,8500)') == [("write_stdin", {"session_id": 93029})]
    # A direct call beside a helper call keeps its place.
    assert calls("text(await tools.write_stdin({session_id:5,chars:''}));await eval(load('cmd'))(`ls /d`)") == [
        ("write_stdin", {"session_id": 5}), ("exec_command", {"cmd": "ls /d"})]
    # A stored command output is unknown: the call counts, its text keeps the placeholder.
    calls('const r=await tools.exec_command({cmd:"mktemp -d"});store("tmp",r.output.trim())')
    assert "tmp" not in store
    assert len(calls('await eval(load("cmd"))(`ls ${load("tmp")}`)')) == 1
    # The helper's own definition (a string) is not a command.
    assert calls('store("x",`async (c)=>tools.exec_command({cmd:c})`)') == []


def test_codex_stored_helpers_with_choices_locals_flags_and_regexes():
    # Shapes from sweep 2026-12-17 Q5cb: a path chosen with ?: and a flag, a local const
    # with .slice, an unknown stored value, a regex holding quotes, a direct load().
    from skill_uplift.adapters.trajectory import _code_mode_calls, _js_scan

    store: dict = {}
    _code_mode_calls('store("sh",`async (cmd,o={})=>{const r=await tools.exec_command({cmd,...o});text(r.output)}`)', store)
    assert _code_mode_calls('store("ref",`async (n,hf=false)=>(${load("sh")})("cat /s/"+(hf?"hf":"shared")+"/"+n+".md")`);'
                            'await eval(load("ref"))("a",true)', store) == [("exec_command", {"cmd": "cat /s/hf/a.md"})]
    assert _code_mode_calls('await eval(load("ref"))("b")', store) == [("exec_command", {"cmd": "cat /s/shared/b.md"})]
    assert _code_mode_calls("store('r',`async (ref)=>{const p=ref.startsWith('hf/')?'conv/'+ref.slice(3):'ref/'+ref;"
                            "await tools.exec_command({cmd:'cat '+p})}`);await eval(load('r'))('hf/x.py')", store) == [
        ("exec_command", {"cmd": "cat conv/x.py"})]
    assert _code_mode_calls("await eval(load('r'))(`n.md`)", store) == [("exec_command", {"cmd": "cat ref/n.md"})]
    # `${name.includes('/')?name:...}` in a template.
    assert _code_mode_calls("store('t',`async (name)=>(${load('sh')})(`cat ${name.includes('/')?name:'r/'+name}`)`)", store) == []
    _code_mode_calls('const x=await tools.exec_command({cmd:"mktemp -d"});store("root",x.output)', store)
    assert _code_mode_calls('store("out",`async (c)=>(${load("sh")})("cd ${load("root")} && "+c)`);'
                            'await eval(load("out"))(`ls`)', store) == [("exec_command", {"cmd": "cd <root> && ls"})]
    # A helper that runs output through a stored regex function with quotes inside its regexes.
    _code_mode_calls('store("redact", `v=>v.replace(/[^\\\\s\'"]+/g,"x")`)', store)
    assert _code_mode_calls('store("safe",`async (cmd)=>{let r=await tools.exec_command({cmd});'
                            'text((${load("redact")})(r.output))}`);await eval(load("safe"))("pwd")', store) == [
        ("exec_command", {"cmd": "pwd"})]
    assert "".join(c for _, c in _js_scan('a.replace(/[\'"]/g,"q"); b = c / d / e')) == "a.replace(,); b = c / d / e"
    _code_mode_calls('store("run","bash run.sh")', store)
    assert _code_mode_calls("const t=await tools.exec_command({cmd:load('run')})", store) == [
        ("exec_command", {"cmd": "bash run.sh"})]


def test_stored_helper_preserves_neighboring_mapped_commands_and_results(tmp_path):
    from skill_uplift.measurable import unreadable_calls

    setup = 'store("cmd", `async (cmd)=>text(await tools.exec_command({cmd}))`)'
    batch = ('await eval(load("cmd"))("pwd");'
             'const cmds=["cat /s/a/SKILL.md", "pytest"];'
             'await Promise.allSettled(cmds.map(async cmd=>tools.exec_command({cmd})));'
             'await eval(load("cmd"))("ls")')
    printed = [{"exit_code": code, "output": output} for code, output in
               [(0, "/workspace"), (0, "skill text"), (1, "test failed"), (0, "train.py")]]
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps({"session_id": "s", "steps": [
        _code_mode_step(1, "setup", setup, []),
        _code_mode_step(2, "batch", batch, printed),
    ]}))
    events = trajectory_events(path, {})
    assert _spans(events) == [("pwd", 0, "completed"), ("cat /s/a/SKILL.md", 0, "completed"),
                              ("pytest", 1, "failed"), ("ls", 0, "completed")]
    assert unreadable_calls(_events_text(events)) == (0, 4)


def test_store_updates_take_effect_at_their_call_sites():
    from skill_uplift.adapters.trajectory import _code_mode_calls

    store = {}
    script = ('store("run","pwd");text(await tools.exec_command({cmd:load("run")}));'
              'store("run","ls");text(await tools.exec_command({cmd:load("run")}));'
              'store("run","pytest")')
    assert _code_mode_calls(script, store) == [("exec_command", {"cmd": "pwd"}),
                                               ("exec_command", {"cmd": "ls"})]
    assert store == {"run": "pytest"}
    assert _code_mode_calls('text(await tools.exec_command({cmd:load("run")}))', store) == [
        ("exec_command", {"cmd": "pytest"})]


def test_helper_redefinition_and_unknown_store_preserve_earlier_calls():
    from skill_uplift.adapters.trajectory import _code_mode_calls

    store = {"cmd": 'async (c)=>tools.exec_command({cmd:"first "+c})', "root": "/before"}
    script = ('await eval(load("cmd"))(load("root"));'
              'store("cmd",`async (c)=>tools.exec_command({cmd:"second "+c})`);'
              'store("root","/after");await eval(load("cmd"))(load("root"));'
              'store("root",result.output)')
    assert _code_mode_calls(script, store) == [("exec_command", {"cmd": "first /before"}),
                                               ("exec_command", {"cmd": "second /after"})]
    assert "root" not in store


def test_storing_a_command_result_keeps_the_command_and_forgets_the_old_value():
    from skill_uplift.adapters.trajectory import _code_mode_calls

    store = {"run": "pwd"}
    assert _code_mode_calls('store("run",await tools.exec_command({cmd:load("run")}))', store) == [
        ("exec_command", {"cmd": "pwd"})]
    assert "run" not in store


def test_mapped_commands_inside_a_helper_use_its_bound_arguments():
    from skill_uplift.adapters.trajectory import _code_mode_calls

    store = {}
    _code_mode_calls('store("read",`async (root)=>["a.md","b.md"].map(p=>'
                     'tools.exec_command({cmd:"cat "+root+"/"+p}))`)', store)
    assert _code_mode_calls('await eval(load("read"))("/skills")', store) == [
        ("exec_command", {"cmd": "cat /skills/a.md"}), ("exec_command", {"cmd": "cat /skills/b.md"})]


def test_helper_reassignment_keeps_results_but_marks_commands_unreadable(tmp_path):
    from skill_uplift.measurable import unreadable_calls

    script = ('store("run", `async (p)=>{let cmd="cat "+p;'
              'text(await tools.exec_command({cmd})); cmd="pytest";'
              'text(await tools.exec_command({cmd}));}`);'
              'await eval(load("run"))("/skills/SKILL.md");'
              'text(await tools.exec_command({cmd:"pwd"}))')
    path = tmp_path / "trajectory.json"
    path.write_text(json.dumps({"session_id": "s", "steps": [
        _code_mode_step(1, "batch", script, [
            {"exit_code": 0, "output": "skill text"},
            {"exit_code": 1, "output": "test failed"},
            {"exit_code": 0, "output": "/workspace"},
        ]),
    ]}))
    events = trajectory_events(path, {})
    assert unreadable_calls(_events_text(events)) == (2, 3)
    assert _spans(events) == [("pwd", 0, "completed")]
    # The failed test must not become a failed skill read; its result is kept.
    assert "test failed" in _events_text(events)


def test_helper_mutations_are_unreadable_including_derived_commands():
    from skill_uplift.adapters.trajectory import _code_mode_calls

    for mutation in ('p="pytest"', 'p+=" --help"', 'p||="pytest"', 'p++', '++p'):
        store = {"run": 'async (p)=>{' + mutation + '; const cmd="cat "+p;'
                 'await tools.exec_command({cmd})}'}
        assert _code_mode_calls('await eval(load("run"))("SKILL.md")', store) == [("exec_command", {})]
    store = {"run": 'async (p)=>{const note="p=pytest"; const regex=/p=pytest/;'
             'const cmd="cat "+p; await tools.exec_command({cmd})}'}
    assert _code_mode_calls('await eval(load("run"))("SKILL.md")', store) == [
        ("exec_command", {"cmd": "cat SKILL.md"})]


def test_unresolved_helpers_keep_the_whole_script_unreadable(tmp_path):
    from skill_uplift.measurable import unreadable_calls

    # This helper is valid at runtime, but its construction is not statically read.
    setup = ('store("known", `async (cmd)=>text(await tools.exec_command({cmd}))`);'
             'store("dynamic", ["async (cmd)=>text(await tools.exec_command({cmd}))"].join(""));'
             'store("nested", `async ()=>{text(await tools.exec_command({cmd:"pwd"}));'
             'await eval(load("dynamic"))("pytest")}`)')
    known = 'await eval(load("known"))("pwd");'
    unknown = 'await eval(load("dynamic"))("pytest");'
    for index, script in enumerate((known + unknown, unknown + known,
                                    'text(await tools.exec_command({cmd:"pwd"}));' + unknown,
                                    'await eval(load("nested"))()')):
        path = tmp_path / f"trajectory-{index}.json"
        path.write_text(json.dumps({"session_id": "s", "steps": [
            _code_mode_step(1, "setup", setup, []),
            _code_mode_step(2, "batch", script, [
                {"exit_code": 0, "output": "first result"},
                {"exit_code": 1, "output": "second result"},
            ]),
            # Falling back must retain the session's known helpers for later scripts.
            _code_mode_step(3, "later", known, [{"exit_code": 0, "output": "/workspace"}]),
        ]}))
        events = trajectory_events(path, {})
        text = _events_text(events)
        assert unreadable_calls(text) == (1, 2)
        assert _spans(events) == [("pwd", 0, "completed")]
        blocks = [b for e in events for b in (e.get("message") or {}).get("content", [])
                  if b.get("type") == "tool_use" and b.get("id") == "batch"]
        assert len(blocks) == 1 and blocks[0]["input"] == {"input": script}
        assert "first result" in text and "second result" in text


def test_quoted_eval_does_not_prevent_helper_reconstruction():
    from skill_uplift.adapters.trajectory import _code_mode_calls

    store = {"known": 'async (cmd)=>tools.exec_command({cmd})'}
    assert _code_mode_calls('const note="eval(load(unknown))"; const regex=/eval\\(/;'
                            'await eval(load("known"))("pwd")', store) == [
        ("exec_command", {"cmd": "pwd"})]
