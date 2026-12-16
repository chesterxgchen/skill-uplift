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
"""Whether the harness could read an agent's commands.

Pass, outcome and tokens come from the verifier and the agent's usage records, so
they are always measured. Commands, phases, retries, recovery loops and skill-read
checks come from parsing the agent's tool calls. When an agent runs its commands in
a form the parser cannot read (e.g. Codex code-mode scripts that call their own
stored helpers), those numbers would be wrong, not just incomplete: they are
reported as not measured instead.
"""

from __future__ import annotations

import json
from pathlib import Path

# Above this share of command-running tool calls left unread, process numbers are not reported.
UNREADABLE_SHARE = 0.10
# Tool calls that run commands, and the input keys that hold the command.
_COMMAND_TOOLS = {"bash", "exec", "exec_command", "shell", "local_shell"}
_COMMAND_KEYS = ("command", "cmd")


def unreadable_calls(events_text: str) -> tuple[int, int]:
    """(unread, total) command-running tool calls in an agent_events.jsonl text."""
    unread = total = 0
    for line in events_text.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict) or event.get("event_type") != "assistant":
            continue
        message = event.get("message") if isinstance(event.get("message"), dict) else {}
        for block in message.get("content") or []:
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            if str(block.get("name") or "").lower() not in _COMMAND_TOOLS:
                continue
            total += 1
            tool_input = block.get("input") if isinstance(block.get("input"), dict) else {}
            if not any(str(tool_input.get(k) or "").strip() for k in _COMMAND_KEYS):
                unread += 1
    return unread, total


def share(record_dir: Path) -> float | None:
    """Share of a trial's command-running tool calls the harness could not read;
    None without an events file."""
    events = Path(record_dir) / "agent_events.jsonl"
    if not events.is_file():
        return None
    unread, total = unreadable_calls(events.read_text(errors="replace"))
    return unread / total if total else 0.0


def scored_share(record_dir: Path) -> float | None:
    """share() for scoring and the breakdown: a missing or empty trace (no agent events)
    is wholly unread (1.0), as nothing parsed would score as zero commands and retries."""
    events = Path(record_dir) / "agent_events.jsonl"
    if not events.is_file() or not _has_agent_events(events.read_text(errors="replace")):
        return 1.0
    return share(record_dir)


def _has_agent_events(text: str) -> bool:
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("event_type") == "assistant":
            return True
    return False


def readable(value: float | None) -> bool:
    """A trial's (or arm's mean) unread share is within what the numbers can bear."""
    return value is None or value <= UNREADABLE_SHARE


def note(value: float) -> str:
    return (f"{value:.0%} of the agent's command tool calls could not be read (the agent's tool format), "
            "so commands, phases, retries and skill-read checks are not measured")


def guard_activity(activity: dict, record_dir: Path) -> dict:
    """A stored agent_activity.json for reporting: when the trial's commands could not
    be read, its command counts are not reported (None, shown as n/a)."""
    unread = share(record_dir)
    if readable(unread):
        return activity
    return {**activity, "command_count": None, "unique_command_count": None, "commands_unreadable": unread}
