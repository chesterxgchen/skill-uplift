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

"""Enforce noninteractive Claude lifecycle and permission behavior."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

# A settings hook is launched from the agent's task workspace, not the harness
# source root. Make the baked-in /workspace package importable without relying
# on the measured job's Python environment.
HARNESS_ROOT = Path(__file__).resolve().parents[3]
if str(HARNESS_ROOT) not in sys.path:
    sys.path.insert(0, str(HARNESS_ROOT))

from skill_uplift.analysis.harness.background_tasks import active_background_tasks, iter_jsonl_objects  # noqa: E402


def _has_unquoted_background_operator(command: str) -> bool:
    """Return whether a shell command contains a standalone, unquoted ``&``."""

    quote = ""
    escaped = False
    for index, char in enumerate(command):
        if escaped:
            escaped = False
            continue
        if char == "\\" and quote != "'":
            escaped = True
            continue
        if quote:
            if char == quote:
                quote = ""
            continue
        if char in {"'", '"'}:
            quote = char
            continue
        if char != "&":
            continue
        previous = command[index - 1] if index else ""
        following = command[index + 1] if index + 1 < len(command) else ""
        if previous not in {"&", ">", "<"} and following not in {"&", ">"}:
            return True
    return False


def pre_tool_use_decision(hook_input: dict[str, Any]) -> dict[str, Any] | None:
    """Reject Bash calls that create an untrackable second background layer."""

    if str(hook_input.get("tool_name") or "").lower() not in {"bash", "shell"}:
        return None
    tool_input = hook_input.get("tool_input")
    if not isinstance(tool_input, dict) or tool_input.get("run_in_background") is not True:
        return None
    command = str(tool_input.get("command") or "")
    if not _has_unquoted_background_operator(command):
        return None
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": (
                "Do not combine Bash run_in_background=true with a shell-level '&'. "
                "That detaches the real process from Claude's tracked task. Remove the shell '&' "
                "and let run_in_background own the task lifecycle, then wait for its terminal status."
            ),
        }
    }


def permission_request_decision(hook_input: dict[str, Any]) -> dict[str, Any] | None:
    """Turn an unserviceable Bash prompt into an actionable policy denial."""

    if str(hook_input.get("tool_name") or "").lower() not in {"bash", "shell"}:
        return None
    return {
        "hookSpecificOutput": {
            "hookEventName": "PermissionRequest",
            "decision": {
                "behavior": "deny",
                "message": (
                    "Benchmark policy denial: this unattended run cannot grant the requested Bash permission. "
                    "Do not ask the user or retry the same command. Retry with a non-destructive shape: use a "
                    "fresh workspace path (for example, one created by mktemp -d), split compound operations into "
                    "separate Bash calls, and leave cleanup to isolated-container teardown instead of using rm -rf."
                ),
            },
        }
    }


def _event_source(hook_input: dict[str, Any], environ: dict[str, str]) -> Path | None:
    harness_events_path = environ.get("AGENT_HARNESS_EVENTS_PATH")
    if harness_events_path:
        path = Path(harness_events_path)
        if path.is_file():
            return path
    result_dir = environ.get("RESULT_DIR")
    if result_dir:
        events_path = Path(result_dir) / "agent_events.jsonl"
        if events_path.is_file():
            return events_path
    transcript_path = hook_input.get("transcript_path")
    if isinstance(transcript_path, str) and transcript_path:
        path = Path(transcript_path)
        if path.is_file():
            return path
    return None


def _has_tool_use(event: dict[str, Any]) -> bool:
    message = event.get("message")
    if not isinstance(message, dict):
        return False
    content = message.get("content")
    return isinstance(content, list) and any(
        isinstance(item, dict) and item.get("type") == "tool_use" for item in content
    )


def _permission_denial_retry_reason(events: list[dict[str, Any]]) -> str:
    denial_index = -1
    denial_message = ""
    for index, event in enumerate(events):
        if (
            event.get("type") == "system"
            and event.get("subtype") == "permission_denied"
            and str(event.get("tool_name") or "").lower() in {"bash", "shell"}
        ):
            denial_index = index
            denial_message = str(event.get("message") or "").strip()
    if denial_index < 0 or any(_has_tool_use(event) for event in events[denial_index + 1 :]):
        return ""
    detail = f" Claude Code reported: {denial_message}" if denial_message else ""
    return (
        "Benchmark policy denied the previous Bash command shape."
        + detail
        + " Do not ask the user or retry the same command. Retry now with a non-destructive shape: use a fresh "
        "workspace path (for example, one created by mktemp -d), split compound operations into separate Bash "
        "calls, and leave cleanup to isolated-container teardown instead of using rm -rf."
    )


def stop_decision(hook_input: dict[str, Any], environ: dict[str, str] | None = None) -> dict[str, str] | None:
    """Keep Claude working for live tasks or one safe retry after a denial."""

    source = _event_source(hook_input, environ if environ is not None else os.environ)
    if source is None:
        return None
    events = list(iter_jsonl_objects(source))
    pending = active_background_tasks(events)
    if not pending:
        # stop_hook_active prevents an endless continuation if the model chooses
        # not to act on the one retry instruction.
        if not hook_input.get("stop_hook_active"):
            retry_reason = _permission_denial_retry_reason(events)
            if retry_reason:
                return {"decision": "block", "reason": retry_reason}
        return None
    labels = []
    for task in pending[:3]:
        task_id = task.get("task_id") or task.get("tool_use_id") or "unknown"
        detail = task.get("description") or task.get("command") or "background command"
        labels.append(f"{task_id} ({detail})")
    more = f" and {len(pending) - len(labels)} more" if len(pending) > len(labels) else ""
    reason = (
        "The benchmark still has active background work: "
        + "; ".join(labels)
        + more
        + ". Do not finish yet. Wait for each task to reach a terminal status, inspect its result, "
        "and explicitly stop any task that is intentionally no longer needed before answering."
    )
    return {"decision": "block", "reason": reason}


def main() -> int:
    try:
        hook_input = json.load(sys.stdin)
    except (OSError, TypeError, ValueError):
        return 0
    if not isinstance(hook_input, dict):
        return 0
    try:
        event_name = hook_input.get("hook_event_name")
        if event_name == "PreToolUse":
            decision = pre_tool_use_decision(hook_input)
        elif event_name == "PermissionRequest":
            decision = permission_request_decision(hook_input)
        elif event_name == "Stop":
            decision = stop_decision(hook_input)
        else:
            decision = None
    except Exception as exc:  # Hooks must fail open; post-processing is the backstop.
        print(f"Claude benchmark hook failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 0
    if decision:
        print(json.dumps(decision, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
