"""Agent events from Harbor's trajectory (agent/trajectory.json) instead of an
agent's own log.

Harbor writes the same trajectory format for every agent it runs. Each step
maps to the event shape the copied report's parsers read (assistant messages
with one text or tool_use block each, user messages with tool_result blocks,
a closing result event), so every agent is parsed the same way.
"""

from __future__ import annotations

import json
from pathlib import Path


def _usage(metrics: dict | None) -> dict:
    """Claude-style usage from a trajectory step's metrics: prompt_tokens there
    includes cached and cache-creation tokens, which Claude reports separately."""
    if not metrics:
        return {}
    extra = metrics.get("extra") or {}
    cache_read = int(metrics.get("cached_tokens") or extra.get("cache_read_input_tokens") or 0)
    cache_creation = int(extra.get("cache_creation_input_tokens") or 0)
    prompt = int(metrics.get("prompt_tokens") or 0)
    return {
        "input_tokens": max(prompt - cache_read - cache_creation, 0),
        "output_tokens": int(metrics.get("completion_tokens") or 0),
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_creation,
    }


def _text(message) -> str:
    if isinstance(message, str):
        return message
    if isinstance(message, list):
        return "\n".join(str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in message)
    return "" if message is None else str(message)


def trajectory_events(path: Path | None, result: dict, extension: dict | None = None) -> list[dict]:
    """Events for one trial from its trajectory file (the caller resolves the
    path without following links), each with a timestamp. A missing or
    unreadable trajectory gives no events. ``extension`` is the trial's
    trajectory extension (skill_uplift.adapters.trajectory_ext), when present:
    tool call start and finish times, request IDs, progress, background tasks,
    and the agent's own result summaries."""
    extension = extension or {}
    ext_steps = extension.get("steps") or {}
    ext_calls = extension.get("tool_calls") or {}
    if path is None or not path.is_file():
        return []
    try:
        trajectory = json.loads(path.read_text(errors="replace"))
    except ValueError:
        return []
    if not isinstance(trajectory, dict):
        return []
    agent = trajectory.get("agent") or {}
    session = trajectory.get("session_id") or ""
    steps = trajectory.get("steps") or []
    events: list[dict] = []
    first = steps[0].get("timestamp") if steps else None
    events.append(
        {
            "type": "system",
            "subtype": "init",
            "session_id": session,
            "model": agent.get("model_name"),
            "claude_code_version": agent.get("version"),
            "cwd": ((agent.get("extra") or {}).get("cwds") or [None])[0],
            "timestamp": first,
            "uuid": f"{session}-init",
        }
    )
    last_text = ""
    end_stamp = None
    execution = result.get("agent_execution") or {}
    if execution.get("finished_at"):
        end_stamp = str(execution["finished_at"])
    for position, step in enumerate(steps):
        stamp = step.get("timestamp")
        # A step has one timestamp (when the agent acted). The trajectory does not
        # record when each tool result came back, so take the next step's time
        # (the agent's next action after reading it); this includes model latency.
        # With the extension, each tool call has its own start and finish times.
        result_stamp = steps[position + 1].get("timestamp") if position + 1 < len(steps) else end_stamp or stamp
        request_id = (ext_steps.get(str(step.get("step_id"))) or {}).get("request_id")
        uuid = f"{session}-{step.get('step_id')}"
        text = _text(step.get("message"))
        if step.get("source") == "user":
            events.append(
                {
                    "type": "user",
                    "session_id": session,
                    "timestamp": stamp,
                    "uuid": uuid,
                    "message": {"role": "user", "content": [{"type": "text", "text": text}]},
                }
            )
            continue
        # One event per content block, as Claude's own log does: a step with
        # parallel tool calls becomes one event per call (the report's parsers
        # read one tool call per event). The step's usage goes on the first.
        blocks = [{"type": "text", "text": text}] if text else []
        for call in step.get("tool_calls") or []:
            blocks.append(
                {
                    "type": "tool_use",
                    "id": call.get("tool_call_id"),
                    "name": call.get("function_name"),
                    "input": call.get("arguments") or {},
                }
            )
        if text:
            last_text = text
        for index, block in enumerate(blocks or [{"type": "text", "text": ""}]):
            call_times = ext_calls.get(block.get("id") or "") or {}
            event = {
                    "type": "assistant",
                    "session_id": session,
                    "timestamp": call_times.get("started_at") or stamp,
                    "uuid": f"{uuid}-{index}",
                    "message": {
                        "role": "assistant",
                        "model": step.get("model_name") or agent.get("model_name"),
                        "content": [block],
                        "usage": _usage(step.get("metrics")) if index == 0 else {},
                        "stop_reason": (step.get("extra") or {}).get("stop_reason"),
                    },
                }
            if request_id:
                event["request_id"] = request_id
            events.append(event)
        for index, r in enumerate((step.get("observation") or {}).get("results") or []):
            metadata = (r.get("extra") or {}).get("tool_result_metadata") or {}
            event = {
                "type": "user",
                "session_id": session,
                "timestamp": (ext_calls.get(r.get("source_call_id") or "") or {}).get("finished_at") or result_stamp,
                "uuid": f"{uuid}-result-{index}",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": r.get("source_call_id"),
                            "content": _text(r.get("content")),
                            "is_error": bool((r.get("extra") or {}).get("tool_result_is_error")),
                        }
                    ],
                },
            }
            if isinstance(metadata.get("tool_use_result"), dict):
                event["tool_use_result"] = metadata["tool_use_result"]
            events.append(event)
    for index, item in enumerate(extension.get("progress") or []):
        if item.get("timestamp"):
            events.append(
                {
                    "type": "tool_progress",
                    "session_id": session,
                    "timestamp": item["timestamp"],
                    "uuid": f"{session}-progress-{index}",
                    "tool_use_id": item.get("tool_call_id"),
                    "tool_name": item.get("tool_name"),
                    "elapsed_time_seconds": item.get("elapsed_seconds"),
                }
            )
    for task in extension.get("background_tasks") or []:
        if task.get("started_at"):
            events.append(
                {
                    "type": "system",
                    "subtype": "task_started",
                    "session_id": session,
                    "timestamp": task["started_at"],
                    "uuid": f"{session}-task-{task.get('task_id')}-start",
                    "task_id": task.get("task_id"),
                    "tool_use_id": task.get("tool_call_id"),
                    "description": task.get("description"),
                }
            )
        if task.get("finished_at"):
            events.append(
                {
                    "type": "system",
                    "subtype": "task_notification",
                    "session_id": session,
                    "timestamp": task["finished_at"],
                    "uuid": f"{session}-task-{task.get('task_id')}-end",
                    "task_id": task.get("task_id"),
                    "status": task.get("status"),
                }
            )
    for index, item in enumerate(extension.get("reasoning") or []):
        events.append(
            {
                "type": "system",
                "subtype": "thinking_tokens",
                "session_id": session,
                "timestamp": item.get("timestamp"),
                "uuid": f"{session}-reasoning-{index}",
                "estimated_tokens": item.get("estimated_tokens"),
            }
        )
    results = [r for r in extension.get("results") or [] if isinstance(r, dict)]
    if results:
        # The agent's own session summaries: its cost and provider API time.
        for index, item in enumerate(results):
            events.append(
                {
                    "type": "result",
                    "session_id": session,
                    "timestamp": item.get("timestamp") or (steps[-1].get("timestamp") if steps else None),
                    "uuid": f"{session}-result-{index}",
                    **{k: item.get(k) for k in ("subtype", "is_error", "duration_ms", "duration_api_ms", "num_turns", "total_cost_usd", "usage")},
                    "result": item.get("result") or last_text,
                }
            )
    else:
        events.append(_result_from_trajectory(trajectory, result, steps, session, last_text))
    # Merged sources: keep the stream in time order (stable for equal times).
    return sorted(events, key=lambda e: str(e.get("timestamp") or ""))


def _result_from_trajectory(trajectory: dict, result: dict, steps: list, session: str, last_text: str) -> dict:
    execution = result.get("agent_execution") or {}
    final = trajectory.get("final_metrics") or {}
    extra = final.get("extra") or {}
    duration_ms = None
    try:
        from datetime import datetime

        start = datetime.fromisoformat(str(execution.get("started_at")).replace("Z", "+00:00"))
        end = datetime.fromisoformat(str(execution.get("finished_at")).replace("Z", "+00:00"))
        duration_ms = int((end - start).total_seconds() * 1000)
    except (TypeError, ValueError):
        pass
    cache_read = int(final.get("total_cached_tokens") or 0)
    cache_creation = int(extra.get("total_cache_creation_input_tokens") or 0)
    return (
        {
            "type": "result",
            "subtype": "error" if result.get("exception_info") else "success",
            "is_error": bool(result.get("exception_info")),
            "session_id": session,
            "timestamp": steps[-1].get("timestamp") if steps else None,
            "uuid": f"{session}-result",
            "num_turns": sum(1 for s in steps if s.get("source") == "agent"),
            "duration_ms": duration_ms,
            "total_cost_usd": final.get("total_cost_usd"),
            "usage": {
                "input_tokens": max(int(final.get("total_prompt_tokens") or 0) - cache_read - cache_creation, 0),
                "output_tokens": int(final.get("total_completion_tokens") or 0),
                "cache_read_input_tokens": cache_read,
                "cache_creation_input_tokens": cache_creation,
            },
            "result": last_text,
        }
    )
