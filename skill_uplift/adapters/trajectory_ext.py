"""The trajectory extension: details Harbor's trajectory does not record.

Harbor's ``agent/trajectory.json`` has one timestamp per step and Harbor's
cost estimate. The report also uses when each tool call started and finished,
progress during long commands, background tasks, provider request IDs and API
time, and the agent's own cost. This module writes those, in one format for
every agent, to ``trajectory_ext.json`` next to the trial's ``result.json``.
``skill_uplift.adapters.trajectory`` merges the file when it is present.

Format (``schema_version`` 2; every section optional)::

    {
      "schema_version": 2,
      "agent": "claude-code",
      "steps": {"<step_id>": {"request_id": "..."}},
      "tool_calls": {"<tool_call_id>": {"started_at": "<ISO time>", "finished_at": "<ISO time>"}},
      "progress": [{"tool_call_id": "...", "tool_name": "...", "elapsed_seconds": 12.0, "timestamp": "..."}],
      "background_tasks": [{"task_id": "...", "tool_call_id": "...", "description": "...",
                            "started_at": "...", "finished_at": "...", "status": "completed"}],
      "reasoning": [{"timestamp": "...", "estimated_tokens": 50}],
      "results": [{"timestamp": "...", "subtype": "success", "is_error": false, "duration_ms": 0,
                   "duration_api_ms": 0, "num_turns": 0, "total_cost_usd": 0.0, "usage": {},
                   "model_usage": {"<model>": {...}}, "result": "..."}]
    }

Each agent with more detail than its trajectory gets an extractor here that
reads the agent's own output once. Agents without one get no file, and the
report uses the trajectory alone.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

EXTENSION_FILE = "trajectory_ext.json"
# 2: results carry model_usage. A valid file of an earlier version is
# upgraded: its sections are kept, and sections that can be extracted again
# from the agent's own output replace them.
SCHEMA_VERSION = 2
_UPGRADABLE_VERSIONS = {1}
_SECTIONS = ("steps", "tool_calls", "progress", "background_tasks", "reasoning", "results")


def _no_links(root: Path, rel: str) -> Path | None:
    path = root
    if root.is_symlink():
        return None
    for part in Path(rel).parts:
        path = path / part
        if path.is_symlink():
            return None
    return path


def _json_lines(path: Path | None) -> list[dict]:
    if path is None or not path.is_file():
        return []
    values = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            values.append(value)
    return values


def _parse(value) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _fmt(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _content(entry: dict) -> list[dict]:
    content = (entry.get("message") or {}).get("content")
    return [c for c in content if isinstance(c, dict)] if isinstance(content, list) else []


def _claude_session_entries(agent_dir: Path) -> list[dict]:
    sessions = _no_links(agent_dir, "sessions/projects")
    if sessions is None or not sessions.is_dir():
        return []
    entries = []
    for project in sorted(sessions.iterdir()):
        if project.is_symlink() or not project.is_dir():
            continue
        for log in sorted(project.glob("*.jsonl")):
            if not log.is_symlink():
                entries += _json_lines(log)
    return entries


def claude_extension(trial_dir: Path) -> dict | None:
    """Claude Code: its stream (agent/claude-code.txt) and session log."""
    agent_dir = _no_links(trial_dir, "agent")
    if agent_dir is None or not agent_dir.is_dir():
        return None
    stream = _json_lines(_no_links(agent_dir, "claude-code.txt"))
    session = _claude_session_entries(agent_dir)
    if not stream and not session:
        return None
    session_time = {e.get("uuid"): e.get("timestamp") for e in session if e.get("uuid")}

    def when(event: dict) -> str | None:
        stamp = event.get("written_at") or session_time.get(event.get("uuid") or "")
        return _fmt(_parse(stamp)) if _parse(stamp) else None

    # Requests and tool call times from the session log, which Harbor's
    # trajectory steps share their timestamps with.
    requests_by_time: dict[str, str] = {}
    tool_calls: dict[str, dict] = {}
    for entry in session:
        stamp = _parse(entry.get("timestamp"))
        if stamp is None:
            continue
        for block in _content(entry):
            if entry.get("type") == "assistant" and block.get("type") == "tool_use" and block.get("id"):
                tool_calls.setdefault(block["id"], {})["started_at"] = _fmt(stamp)
            if entry.get("type") == "user" and block.get("type") == "tool_result" and block.get("tool_use_id"):
                tool_calls.setdefault(block["tool_use_id"], {})["finished_at"] = _fmt(stamp)
        if entry.get("type") == "assistant" and entry.get("requestId"):
            requests_by_time.setdefault(_fmt(stamp), entry["requestId"])

    steps: dict[str, dict] = {}
    trajectory_path = _no_links(agent_dir, "trajectory.json")
    if trajectory_path is not None and trajectory_path.is_file():
        try:
            trajectory = json.loads(trajectory_path.read_text(errors="replace"))
        except ValueError:
            trajectory = {}
        steps_list = trajectory.get("steps") if isinstance(trajectory, dict) else None
        for step in steps_list if isinstance(steps_list, list) else []:
            if not isinstance(step, dict):
                continue
            stamp = _parse(step.get("timestamp"))
            request = requests_by_time.get(_fmt(stamp)) if stamp else None
            if request:
                steps[str(step.get("step_id"))] = {"request_id": request}

    progress, tasks, results, reasoning = [], {}, [], []
    previous = None  # the last known time in the stream, for events without their own
    for event in stream:
        kind, subtype = event.get("type"), event.get("subtype")
        previous = when(event) or previous
        if kind == "tool_progress" and event.get("tool_use_id"):
            stamp = when(event)
            started = _parse((tool_calls.get(event["tool_use_id"]) or {}).get("started_at"))
            elapsed = event.get("elapsed_time_seconds")
            if stamp is None and started and isinstance(elapsed, (int, float)):
                stamp = _fmt(started + timedelta(seconds=float(elapsed)))
            progress.append(
                {
                    "tool_call_id": event["tool_use_id"],
                    "tool_name": event.get("tool_name"),
                    "elapsed_seconds": elapsed,
                    "timestamp": stamp,
                }
            )
        elif kind == "system" and subtype == "task_started" and event.get("task_id"):
            task = tasks.setdefault(event["task_id"], {"task_id": event["task_id"]})
            task.update(
                {
                    "tool_call_id": event.get("tool_use_id"),
                    "description": event.get("description"),
                    "started_at": when(event),
                }
            )
        elif kind == "system" and subtype in ("task_updated", "task_notification") and event.get("task_id"):
            task = tasks.setdefault(event["task_id"], {"task_id": event["task_id"]})
            status = event.get("status") or (event.get("patch") or {}).get("status")
            if status:
                task["status"] = status
                if status in ("completed", "failed", "killed", "stopped"):
                    task["finished_at"] = when(event)
        elif kind == "system" and subtype == "thinking_tokens":
            reasoning.append({"timestamp": previous, "estimated_tokens": event.get("estimated_tokens")})
        elif kind == "result":
            results.append(
                {
                    "timestamp": when(event),
                    "subtype": subtype,
                    "is_error": bool(event.get("is_error")),
                    "duration_ms": event.get("duration_ms"),
                    "duration_api_ms": event.get("duration_api_ms"),
                    "num_turns": event.get("num_turns"),
                    "total_cost_usd": event.get("total_cost_usd"),
                    "usage": event.get("usage") or {},
                    # Per-model totals: the report counts the primary model's.
                    "model_usage": event.get("modelUsage") if isinstance(event.get("modelUsage"), dict) else None,
                    "result": event.get("result") if isinstance(event.get("result"), str) else "",
                }
            )
    return {
        "schema_version": SCHEMA_VERSION,
        "agent": "claude-code",
        "steps": steps,
        "tool_calls": tool_calls,
        "progress": progress,
        "background_tasks": list(tasks.values()),
        "reasoning": reasoning,
        "results": results,
    }


EXTRACTORS = {"claude-code": claude_extension}


def _extract(trial_dir: Path) -> dict | None:
    """A validated extension from the agent's own output, or None (no
    extractor for the agent, or its output could not be read)."""
    trajectory_path = _no_links(trial_dir, "agent/trajectory.json")
    try:
        agent = json.loads(trajectory_path.read_text(errors="replace")).get("agent", {}).get("name")
    except (AttributeError, OSError, ValueError):
        return None
    extractor = EXTRACTORS.get(agent if isinstance(agent, str) else "")
    try:
        extension = extractor(trial_dir) if extractor else None
    except Exception:  # noqa: BLE001 - a malformed agent log must not stop the report
        return None
    return extension if extension and _valid(extension) else None


def _save(path: Path, extension: dict) -> None:
    from skill_uplift.runlock import replacement_temp

    fd, tmp = replacement_temp(path)  # exclusive, never through a planted link
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(json.dumps(extension, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def trial_extension(trial_dir: Path) -> dict:
    """The trial's extension for the report: the saved file when valid and
    current; otherwise extracted from the agent's own output and merged over
    the saved sections of an earlier version (nothing saved is lost when the
    original logs are gone or partial), then saved next to result.json. When
    it cannot be saved (a read-only trial, a link at the name), it is used in
    memory; when there is nothing, the report uses the trajectory alone ({})."""
    saved = load_extension(trial_dir)
    if saved:
        return saved
    earlier = _load_earlier(trial_dir)
    extracted = _extract(trial_dir) or {}
    if not earlier and not extracted:
        return {}
    extension = {"schema_version": SCHEMA_VERSION, "agent": extracted.get("agent") or earlier.get("agent")}
    for section in _SECTIONS:
        extension[section] = _merge_section(section, earlier.get(section), extracted.get(section))
    if not _valid(extension):
        return {}
    try:
        path = _no_links(trial_dir, EXTENSION_FILE)
        if path is not None:
            _save(path, extension)  # new, or replacing an earlier version
    except OSError:
        pass  # optional: the report uses the data either way
    return extension


# How records of each list section are matched when merging (fresh records
# replace the saved record with the same key; unmatched saved records stay).
_RECORD_KEYS = {
    "progress": lambda r: (r.get("tool_call_id"), r.get("timestamp"), r.get("elapsed_seconds")),
    "background_tasks": lambda r: r.get("task_id"),
    "reasoning": lambda r: (r.get("timestamp"), r.get("estimated_tokens")),
    "results": lambda r: r.get("timestamp"),
}


def _merge_section(section: str, saved, fresh):
    """Saved records with freshly extracted ones merged over them, record by
    record: a partly recovered section never drops saved records."""
    if section in ("steps", "tool_calls"):
        merged = {key: dict(value) for key, value in (saved or {}).items()}
        for key, value in (fresh or {}).items():
            merged[key] = {**merged.get(key, {}), **value}
        return merged
    key_of = _RECORD_KEYS[section]
    merged: list[dict] = []
    positions: dict = {}
    for record in [*(saved or []), *(fresh or [])]:
        key = key_of(record)
        if key is None or (isinstance(key, tuple) and all(part is None for part in key)):
            merged.append(record)  # no identity: kept as is
        elif key in positions:
            merged[positions[key]] = record  # the fresh record replaces the saved one
        else:
            positions[key] = len(merged)
            merged.append(record)
    return merged


def _load_earlier(trial_dir: Path) -> dict:
    """A valid extension of an earlier, upgradable version, or {}."""
    try:
        path = _no_links(trial_dir, EXTENSION_FILE)
        if path is None or not path.is_file():
            return {}
        value = json.loads(path.read_text(errors="replace"))
    except (OSError, ValueError):
        return {}
    if not isinstance(value, dict):
        return {}
    version = value.get("schema_version")
    if not isinstance(version, int) or isinstance(version, bool) or version not in _UPGRADABLE_VERSIONS or not _valid(value):
        return {}
    return value


def ensure_extension(trial_dir: Path) -> Path | None:
    """The trial's extension file, written once when it is missing and the
    agent has an extractor; None when there is no file (or it cannot be
    written). Never written through a link."""
    path = _no_links(trial_dir, EXTENSION_FILE)
    if path is None:
        return None
    if path.is_file():
        return path
    trial_extension(trial_dir)
    return path if path.is_file() else None


def load_extension(trial_dir: Path) -> dict:
    """The saved extension when it is readable and valid; {} otherwise (the
    report then uses the trajectory alone or a fresh extraction)."""
    try:
        path = _no_links(trial_dir, EXTENSION_FILE)
        if path is None or not path.is_file():
            return {}
        value = json.loads(path.read_text(errors="replace"))
    except (OSError, ValueError):
        return {}
    if not isinstance(value, dict) or value.get("schema_version") != SCHEMA_VERSION or not _valid(value):
        return {}  # the report uses the trajectory alone
    return value


_STR = (str, type(None))
_NUM = (int, float, type(None))
_BOOL = (bool, type(None))
# The documented field types of each section's items.
_FIELDS = {
    "steps": {"request_id": _STR},
    "tool_calls": {"started_at": _STR, "finished_at": _STR},
    "progress": {"tool_call_id": _STR, "tool_name": _STR, "elapsed_seconds": _NUM, "timestamp": _STR},
    "background_tasks": {
        "task_id": _STR, "tool_call_id": _STR, "description": _STR,
        "started_at": _STR, "finished_at": _STR, "status": _STR,
    },
    "reasoning": {"timestamp": _STR, "estimated_tokens": _NUM},
    "results": {
        "timestamp": _STR, "subtype": _STR, "is_error": _BOOL, "duration_ms": _NUM, "duration_api_ms": _NUM,
        "num_turns": _NUM, "total_cost_usd": _NUM, "usage": (dict, type(None)), "result": _STR,
        "model_usage": (dict, type(None)),
    },
}


def _valid(extension: dict) -> bool:
    """Every present section has its documented shape and field types; one
    malformed value invalidates the file (the report then uses the trajectory
    alone)."""
    for key, fields in _FIELDS.items():
        default = {} if key in ("steps", "tool_calls") else []
        section = extension.get(key, default)
        if not isinstance(section, type(default)):
            return False
        items = section.values() if isinstance(section, dict) else section
        for item in items:
            if not isinstance(item, dict):
                return False
            for name, types in fields.items():
                value = item.get(name)
                if not isinstance(value, types) or (types is _NUM and isinstance(value, bool)):
                    return False
    return True
