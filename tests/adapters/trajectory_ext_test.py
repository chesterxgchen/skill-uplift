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
    path.write_text(json.dumps({"schema_version": 1, "results": []}))

    ensure_extension(trial)

    assert json.loads(path.read_text()) == {"schema_version": 1, "results": []}


def test_an_agent_without_an_extractor_gets_no_extension(tmp_path: Path):
    trial = _claude_trial(tmp_path, agent="opencode")

    assert ensure_extension(trial) is None
    assert not (trial / EXTENSION_FILE).exists()
    assert load_extension(trial) == {}


def test_the_extension_is_never_written_or_read_through_a_link(tmp_path: Path):
    trial = _claude_trial(tmp_path)
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"schema_version": 1, "results": [{"total_cost_usd": 9}]}))
    (trial / EXTENSION_FILE).symlink_to(outside)

    assert ensure_extension(trial) is None
    assert load_extension(trial) == {}
    assert json.loads(outside.read_text())["results"][0]["total_cost_usd"] == 9


def test_an_unknown_extension_version_is_ignored(tmp_path: Path):
    trial = _claude_trial(tmp_path)
    (trial / EXTENSION_FILE).write_text(json.dumps({"schema_version": 99, "results": [{"total_cost_usd": 9}]}))

    assert load_extension(trial) == {}
