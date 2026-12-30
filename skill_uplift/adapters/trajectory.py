"""Agent events from Harbor's trajectory (agent/trajectory.json).

Harbor writes the same trajectory format for every agent it runs. Each step
maps to one event shape that the copied report's parsers read, whatever the
agent: assistant messages with one text or tool_use block each, user messages
with tool_result blocks, and closing result events. Agent differences are
normalized here, at the boundary:

- A shell call is a ``Bash`` tool call with ``{"command": ...}``, whatever
  the agent names it (Codex ``exec_command`` with ``cmd``, ``shell``,
  ``bash``, ``run_shell_command``, ...).
- A command's outcome comes from Harbor's structured fields (error flags such
  as ``tool_result_is_error``, ``is_error``, or ``error``, and an ``exit_code``
  in the result metadata). Text is read only from a recognized tool header:
  Codex's "Process exited with code N" above its "Output:" line, and Claude's
  "Exit code N" opening a result Claude flagged as an error. What a command
  printed is never read. Every result carries an explicit
  ``tool_use_result.exit_code``, so the report never falls back to text.
- A Codex command still running when ``exec_command`` returns ("Process
  running with session ID N", or a structured session ID) is resolved by the
  later ``write_stdin`` poll of that session that reports its exit. A command
  still running when the trajectory ends keeps its output, with its exit
  marked unknown (``tool_use_result.exit_status``).
- Codex code mode runs commands from a script (an ``exec`` call whose input
  calls ``tools.exec_command`` and ``tools.write_stdin``). Each of those calls
  becomes its own call, matched in order to the result lines the script
  printed, so it is handled like a direct Codex call.
- Steps Harbor marks ``is_copied_context`` (history from an earlier session
  of a resumed run) are dropped: they belong to that session.
- Every event records the agent that issued it (``agent_scope``: "" for the
  root, the subagent's ID prefix otherwise), so intent is matched per agent.
- Malformed parts of a trajectory (a step, call, or result that is not an
  object) are skipped, and a step without a timestamp takes its neighbor's,
  in trajectory order, so the events keep their order.

``trajectory_ext.json`` (``skill_uplift.adapters.trajectory_ext``) adds what
the trajectory lacks when it is present.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

# Tool names agents use for running a shell command.
_SHELL_TOOLS = {
    "bash", "shell", "exec_command", "local_shell", "local_shell_call", "run_shell_command",
    "shell_command", "run_command", "execute_command", "terminal", "run_terminal_cmd",
}
_COMMAND_KEYS = ("command", "cmd")
# Codex's exec_command output header: "Chunk ID: ...", "Wall time: ...",
# "Process exited with code N", ..., then "Output:" and what the command printed.
_CODEX_HEADER_EXIT = re.compile(r"^Process exited with code (-?\d+)$", re.MULTILINE)
_CODEX_HEADER_RUNNING = re.compile(r"^Process running with session ID (\S+)$", re.MULTILINE)
_CLAUDE_ERROR_HEADER = re.compile(r"\AExit code (\d+)\b")
_HEADER_LINES = 8


def _dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _dicts(value) -> list[dict]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _int(value) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _usage(metrics) -> dict:
    """Usage from a trajectory step's metrics: prompt_tokens there includes
    cached and cache-creation tokens, which the event shape counts separately."""
    metrics = _dict(metrics)
    if not metrics:
        return {}
    extra = _dict(metrics.get("extra"))
    cache_read = _int(metrics.get("cached_tokens") or extra.get("cache_read_input_tokens"))
    cache_creation = _int(extra.get("cache_creation_input_tokens"))
    return {
        "input_tokens": max(_int(metrics.get("prompt_tokens")) - cache_read - cache_creation, 0),
        "output_tokens": _int(metrics.get("completion_tokens")),
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_creation,
    }


def _text(message) -> str:
    if isinstance(message, str):
        return message
    if isinstance(message, list):
        return "\n".join(str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in message)
    return "" if message is None else str(message)


def _command(arguments: dict) -> str | None:
    for key in _COMMAND_KEYS:
        value = arguments.get(key)
        if isinstance(value, str) and value:
            return value
        if isinstance(value, list) and value and all(isinstance(part, str) for part in value):
            return " ".join(value)
    return None


def _tool_block(call: dict, prefix: str = "") -> dict:
    """A tool_use block; a shell call from any agent becomes Bash/command."""
    name = str(call.get("function_name") or "")
    arguments = _dict(call.get("arguments"))
    command = _command(arguments)
    call_id = call.get("tool_call_id")
    call_id = f"{prefix}{call_id}" if prefix and call_id else call_id
    if command is not None and (name.lower() in _SHELL_TOOLS or name == "Bash"):
        return {"type": "tool_use", "id": call_id, "name": "Bash",
                "input": {**arguments, "command": command, "agent_tool": name}}
    return {"type": "tool_use", "id": call_id, "name": name, "input": arguments}


def _structured_exit(extra: dict, tool_result: dict) -> int | None:
    for source in (tool_result, extra, _dict(extra.get("metadata")), _dict(extra.get("tool_result_metadata"))):
        for key in ("exit_code", "exitCode"):  # Claude's tool results use exitCode
            value = source.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    return None


def _codex_header(content: str) -> str | None:
    """Codex's exec_command output header (above its "Output:" line), or None."""
    header, separator, _ = content.partition("\nOutput:")
    if not separator or header.count("\n") >= _HEADER_LINES or not header.startswith("Chunk ID:"):
        return None
    return header


def _flagged_error(extra: dict, tool_result: dict) -> bool:
    for value in (extra.get("tool_result_is_error"), extra.get("is_error"), tool_result.get("is_error")):
        if value is True:
            return True
    return extra.get("error") not in (None, "", False)


_CODEX_TOOLS = {"exec_command", "write_stdin"}


def _result_event(
    result: dict, session: str, stamp, uuid: str, agent_tool: str, call_metadata: dict | None = None
) -> tuple[dict, str | None, bool]:
    """A tool_result event with the command's outcome as structured fields, and
    the Codex session ID when the command is still running. A text header is
    read only from the tool that writes it: Codex's from its exec_command and
    write_stdin results, Claude's from its Bash results."""
    extra = _dict(result.get("extra"))
    content = _text(result.get("content"))
    tool_result = dict(_dict(_dict(extra.get("tool_result_metadata")).get("tool_use_result")))
    is_error = _flagged_error(extra, tool_result)
    # Harbor keeps a call's structured metadata (Codex: exit_code) on the step.
    code = _structured_exit(extra, tool_result)
    if code is None:
        code = _structured_exit(_dict(call_metadata), {})
    exit_known = code is not None
    running = None
    header = _codex_header(content) if agent_tool in _CODEX_TOOLS else None
    if code is None and header is not None:
        exited = _CODEX_HEADER_EXIT.search(header)
        if exited:
            code = int(exited.group(1))
            exit_known = True
        else:
            match = _CODEX_HEADER_RUNNING.search(header)
            running = match.group(1) if match else None
    if code is None and running is None and agent_tool in _CODEX_TOOLS:
        # Harbor's structured launch metadata: a session ID and no exit yet.
        session_id = _dict(call_metadata).get("session_id")
        if isinstance(session_id, (int, str)) and not isinstance(session_id, bool) and str(session_id):
            running = str(session_id)
    if code is None and is_error:
        claude = _CLAUDE_ERROR_HEADER.match(content) if agent_tool == "Bash" else None
        code = int(claude.group(1)) if claude else 1
    if code is None and running is None and not tool_result.get("interrupted"):
        code = 0  # no failure signal: the report must not read the output for one
    if code is not None:
        tool_result["exit_code"] = code
        is_error = is_error or code != 0
    if is_error:
        tool_result["is_error"] = True
    event = {
        "type": "user",
        "session_id": session,
        "timestamp": stamp,
        "uuid": uuid,
        "message": {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": result.get("source_call_id"), "content": content, "is_error": is_error}],
        },
        "tool_use_result": tool_result,
    }
    return event, running, exit_known


def _resolve_poll(event: dict, pending: dict, poll_session, exit_known: bool) -> dict | None:
    """A write_stdin poll's result. Its output is added to the pending command
    of that session (every chunk, so nothing the command printed is lost);
    when it reports an exit, the command takes this result's time and outcome
    and is returned. Otherwise None (still running)."""
    if poll_session is None or str(poll_session) not in pending:
        return None
    tool_result = event["tool_use_result"]
    content = event["message"]["content"][0]["content"]
    command = pending[str(poll_session)]
    item = command["message"]["content"][0]
    header, separator, output = content.partition("\nOutput:\n")
    if not separator or not header.startswith("Chunk ID:"):
        header, output = "", content  # no tool header: the whole result is output
    # The command's output is its stdout fragments joined as written, so text
    # split across polls stays whole; each poll's header is kept apart.
    polls = command["tool_use_result"].setdefault("codex_poll_headers", [])
    polls.append(header)
    item["content"] = item["content"] + output
    if not exit_known:
        return None  # still running (no structured exit, no exit header)
    del pending[str(poll_session)]
    command["timestamp"] = event["timestamp"]
    command["tool_use_result"] = {**tool_result, "codex_poll_headers": polls}
    item["is_error"] = bool(tool_result.get("is_error"))
    return command


def _call_metadata(step: dict, call_id: str) -> dict:
    """Harbor's per-call metadata: extra.tool_call_details[call_id].metadata
    on a step with several calls, extra.tool_metadata on a single-call step."""
    extra = _dict(step.get("extra"))
    details = _dict(_dict(_dict(extra.get("tool_call_details")).get(call_id)).get("metadata"))
    if details:
        return details
    calls = _dicts(step.get("tool_calls"))
    if len(calls) == 1 and str(calls[0].get("tool_call_id")) == call_id:
        return _dict(extra.get("tool_metadata"))
    return {}


def _filled_times(steps: list[dict], end: str | None) -> list[str | None]:
    """Each step's timestamp; a missing one takes the previous step's (or the
    next one's), so events keep the trajectory's order."""
    times: list[str | None] = [step.get("timestamp") if isinstance(step.get("timestamp"), str) else None for step in steps]
    known = None
    for index, value in enumerate(times):
        if value:
            known = value
        else:
            times[index] = known
    following = end
    for index in range(len(times) - 1, -1, -1):
        if times[index]:
            following = times[index]
        else:
            times[index] = following
    return times


def _steps_events(
    steps: list[dict], times: list, agent: dict, session: str, prefix: str,
    ext_steps: dict, ext_calls: dict, end_stamp,
) -> tuple[list[dict], str]:
    """Events for one trajectory's steps (the root, or an embedded subagent
    trajectory whose call IDs carry ``prefix``), and the last agent message."""
    events: list[dict] = []
    last_text = ""
    call_names: dict[str, tuple[str, dict]] = {}
    pending: dict[str, dict] = {}  # running Codex commands by session ID
    for position, step in enumerate(steps):
        stamp = times[position]
        # Without the extension, a tool result is stamped with the next step's
        # time (the agent's next action after reading it), including model latency.
        result_stamp = times[position + 1] if position + 1 < len(times) else end_stamp or stamp
        uuid = f"{session}-{prefix}{step.get('step_id')}"
        text = _text(step.get("message"))
        if step.get("source") in ("user", "system"):
            # The task prompt (user) and environment notes (system) are never
            # the agent's own words.
            kind = str(step.get("source"))
            events.append(
                {
                    "type": kind,
                    **({"subtype": "message"} if kind == "system" else {}),
                    "session_id": session,
                    "timestamp": stamp,
                    "uuid": uuid,
                    "message": {"role": kind, "content": [{"type": "text", "text": text}]},
                }
            )
            continue
        request_id = _dict(ext_steps.get(str(step.get("step_id")))).get("request_id")
        # One event per content block: a step with parallel tool calls becomes
        # one event per call (the parsers read one tool call per event). The
        # step's usage goes on the first.
        blocks = [{"type": "text", "text": text}] if text else []
        blocks += [_tool_block(call, prefix) for call in _dicts(step.get("tool_calls"))]
        for block in blocks:
            if block.get("type") == "tool_use":
                call_names[str(block.get("id"))] = (str(block.get("name")), _dict(block.get("input")))
        if text:
            last_text = text
        for index, block in enumerate(blocks or [{"type": "text", "text": ""}]):
            call_times = _dict(ext_calls.get(str(block.get("id") or "")[len(prefix):] if prefix else block.get("id") or ""))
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
                    "stop_reason": _dict(step.get("extra")).get("stop_reason"),
                },
            }
            if request_id:
                event["request_id"] = request_id
            events.append(event)
        for index, item in enumerate(_dicts(_dict(step.get("observation")).get("results"))):
            call_id = str(item.get("source_call_id") or "")
            finished = _dict(ext_calls.get(call_id)).get("finished_at")
            item = {**item, "source_call_id": f"{prefix}{call_id}" if call_id else item.get("source_call_id")}
            name, arguments = call_names.get(f"{prefix}{call_id}", ("", {}))
            agent_tool = str(arguments.get("agent_tool") or name) if name == "Bash" else name
            event, running, exit_known = _result_event(
                item, session, finished or result_stamp, f"{uuid}-result-{index}", agent_tool,
                _call_metadata(step, call_id),
            )
            if running is not None and name == "Bash":
                pending[running] = event  # resolved by a later poll, or left pending
                continue
            events.append(event)
            if name == "write_stdin":
                # A command resolved by this poll goes in at the poll's time.
                resolved = _resolve_poll(event, pending, arguments.get("session_id"), exit_known)
                if resolved is not None:
                    events.append(resolved)

    for command in pending.values():
        # Still running when the trajectory ended: keep everything it printed,
        # with its exit unknown (the report shows neither success nor failure).
        command["timestamp"] = end_stamp or (times[-1] if times else None) or command["timestamp"]
        polls = command["tool_use_result"].get("codex_poll_headers")
        command["tool_use_result"] = {"exit_status": "unknown", **({"codex_poll_headers": polls} if polls else {})}
        command["message"]["content"][0]["is_error"] = False
        events.append(command)
    for event in events:
        # Which agent issued it: the root ("") or a subagent (its ID prefix).
        event["agent_scope"] = prefix
    return events, last_text


_CODE_MODE_CALL = re.compile(r"\btools\.(exec_command|write_stdin)\(\{")
# A file edit made from the script: tools.apply_patch(...). It prints no
# command result, so it takes no part in matching results to commands.
_CODE_MODE_PATCH = re.compile(r"\btools\s*\.\s*apply_patch\s*\(")
# A list mapped one by one to exec_command: .map(x => tools.exec_command(x)),
# .map(cmd => tools.exec_command({cmd, ...})) or .map(async ([n, a]) => ...).
# A JavaScript string literal in any of its three forms: "...", '...' or a
# `...` template literal (Codex writes multi-line commands as templates).
_JS_STRING = r"""("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|`(?:[^`\\]|\\.)*`)"""
_CODE_MODE_CMD = re.compile(r"""["']?cmd["']?\s*:\s*""" + _JS_STRING, re.DOTALL)
_JS_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "v": "\v", "0": "\0"}


def _js_string_value(literal: str) -> str:
    """The value of a JavaScript string literal, quotes included. A template's
    ${...} placeholders stay as written: the command text is what matters."""
    body, out, i = literal[1:-1], [], 0
    while i < len(body):
        char = body[i]
        if char != "\\" or i + 1 == len(body):
            out.append(char)
            i += 1
            continue
        nxt = body[i + 1]
        if nxt == "u" and re.fullmatch(r"[0-9a-fA-F]{4}", body[i + 2: i + 6]):
            out.append(chr(int(body[i + 2: i + 6], 16)))
            i += 6
        elif nxt == "x" and re.fullmatch(r"[0-9a-fA-F]{2}", body[i + 2: i + 4]):
            out.append(chr(int(body[i + 2: i + 4], 16)))
            i += 4
        elif nxt == "\n":  # a line continuation adds nothing
            i += 2
        else:
            out.append(_JS_ESCAPES.get(nxt, nxt))
            i += 2
    return "".join(out)
_CODE_MODE_SESSION = re.compile(r"""["']?session_id["']?\s*:\s*(\d+)""")
_CODE_MODE_RESULT_KEYS = ("chunk_id", "exit_code", "session_id", "output")


# A string constant the script defines: const p = "...". Codex reuses one in
# later templates: `sed -n '60,225p' ${p}`.
_JS_CONST = re.compile(r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*" + _JS_STRING)
_JS_PLACEHOLDER = re.compile(r"\$\{\s*([A-Za-z_$][\w$]*)\s*\}")
_JS_NAME = r"[A-Za-z_$][\w$]*"
_MAP_PARAM = re.compile(r"\.map\(\s*(?:async\s*)?(\([^)]*\)|" + _JS_NAME + r")\s*=>")


def _js_constants(script: str) -> dict[str, str]:
    return {m.group(1): _js_string_value(m.group(2)) for m in _JS_CONST.finditer(script)}


def _js_value(literal: str, values: dict[str, str]) -> str:
    """A string literal's value; a template's ${name} placeholders are filled from
    values (the script's string constants, or the mapped item); others stay."""
    value = _js_string_value(literal)
    if literal.startswith("`"):
        value = _JS_PLACEHOLDER.sub(lambda m: values.get(m.group(1), m.group(0)), value)
        # A placeholder holding an expression (a choice, a concatenation) whose value is known.
        value = re.sub(r"\$\{([^{}]*)\}", lambda m: _js_full("(" + m.group(1) + ")", values) or m.group(0)
                       if not _JS_PLACEHOLDER.fullmatch(m.group(0)) else m.group(0), value)
    return value


# A regular expression literal, /.../flags: its quotes are not strings.
_JS_REGEX = re.compile(r"/(?![*/])(?:[^/\\\[\n]|\\.|\[(?:[^\]\\\n]|\\.)*\])+/[a-z]*")


def _js_scan(text: str):
    """(index, char) of the script text outside string and regular expression literals."""
    i, last = 0, ""
    while i < len(text):
        char = text[i]
        if char in "\"'`":
            end = re.match(_JS_STRING, text[i:], re.DOTALL)
            i += end.end() if end else 1
            last = "a"
            continue
        if char == "/" and (not last or last in "(,=:[!&|?{};+-*%<>~^"):
            regex = _JS_REGEX.match(text, i)
            if regex:
                i, last = regex.end(), "a"
                continue
        yield i, char
        if not char.isspace():
            last = char
        i += 1


def _js_brackets(text: str) -> dict[int, int]:
    """Matching [ ] positions outside string literals: {close: open}."""
    pairs, stack = {}, []
    for i, char in _js_scan(text):
        if char == "[":
            stack.append(i)
        elif char == "]" and stack:
            pairs[i] = stack.pop()
    return pairs


def _js_items(text: str) -> list[str]:
    """The top-level items of an array literal's inside, as text."""
    items, depth, start = [], 0, 0
    for i, char in _js_scan(text):
        if char in "[{(":
            depth += 1
        elif char in "]})":
            depth -= 1
        elif char == "," and depth == 0:
            items.append(text[start:i].strip())
            start = i + 1
    items.append(text[start:].strip())
    return [item for item in items if item]


def _mapped_list(head: str) -> list[str] | None:
    """Items of the array the script maps over: a literal just before .map, or a
    name assigned one earlier (const cmds = [...]; ... cmds.map(...))."""
    stripped = head.rstrip()
    pairs = _js_brackets(stripped)
    if stripped.endswith("]") and len(stripped) - 1 in pairs:
        return _js_items(stripped[pairs[len(stripped) - 1] + 1:-1])
    name = re.search("(" + _JS_NAME + r")$", stripped)
    assigned = None
    if name:
        for m in re.finditer(r"\b" + re.escape(name.group(1)) + r"\s*=\s*\[", stripped):
            assigned = m
    if assigned:
        start = assigned.end() - 1
        end = next((close for close, opening in pairs.items() if opening == start), None)
        if end is not None:
            return _js_items(stripped[start + 1:end])
    return None


def _js_expr(text: str, values: dict[str, str]) -> tuple[str | None, int]:
    """A string expression at the start of text: literals and names joined by +
    ("cat " + p, `cat ${p}`, root + "/" + f). Returns its value and length; the
    value is None when a name is not a known string."""
    out, i, expect_term = [], 0, True
    while True:
        rest = text[i:]
        space = len(rest) - len(rest.lstrip())
        i += space
        rest = text[i:]
        if expect_term:
            literal = re.match(_JS_STRING, rest, re.DOTALL)
            name = re.match(_JS_NAME, rest)
            group = _js_group(rest, values) if rest.startswith("(") else None
            if group is not None:
                out.append(group[0])
                i += group[1]
            elif literal:
                out.append(_js_value(literal.group(0), values))
                i += literal.end()
            elif name and name.group(0) in values:
                value, i = values[name.group(0)], i + name.end()
                cut = re.match(r"\s*\.\s*slice\(\s*(-?\d+)\s*(?:,\s*(-?\d+)\s*)?\)", text[i:])
                if cut:
                    value = value[int(cut.group(1)):int(cut.group(2)) if cut.group(2) else None]
                    i += cut.end()
                out.append(value)
            else:
                return None, i
            expect_term = False
        elif rest.startswith("+"):
            i += 1
            expect_term = True
        else:
            return "".join(out), i - space


_JS_TEST = re.compile(r"\s*(!?)\s*(.+?)\s*\.\s*(includes|startsWith|endsWith)\s*\(\s*(.+?)\s*\)\s*$", re.DOTALL)


def _js_condition(text: str, values: dict[str, str]) -> bool | None:
    """x.includes(s), x.startsWith(s) or x.endsWith(s), optionally negated, on known
    strings; None for anything else."""
    m = _JS_TEST.match(text)
    if not m:
        # A flag: true, false, or a name holding one, optionally negated.
        flag = re.fullmatch(r"\s*(!?)\s*(" + _JS_NAME + r")\s*", text)
        value = values.get(flag.group(2), flag.group(2)) if flag else None
        return None if value not in ("true", "false") else (value == "true") != bool(flag.group(1))
    subject, needle = _js_full(m.group(2), values), _js_full(m.group(4), values)
    if subject is None or needle is None:
        return None
    test = {"includes": needle in subject, "startsWith": subject.startswith(needle),
            "endsWith": subject.endswith(needle)}[m.group(3)]
    return test != bool(m.group(1))


def _js_group(text: str, values: dict[str, str]) -> tuple[str, int] | None:
    """A parenthesised string expression at the start of text, (a + b) or a choice
    (cond ? a : b) with a condition _js_condition reads: its value and length."""
    close = _js_parens(text).get(0)
    if close is None:
        return None
    inner, depth, question, colon = text[1:close], 0, None, None
    for i, char in _js_scan(inner):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif depth == 0 and char == "?" and question is None:
            question = i
        elif depth == 0 and char == ":" and question is not None and colon is None:
            colon = i
    if question is None:
        value = _js_full(inner, values)
    elif colon is None:
        return None
    else:
        test = _js_condition(inner[:question], values)
        value = None if test is None else _js_full(inner[question + 1:colon] if test else inner[colon + 1:], values)
    return None if value is None else (value, close + 1)


def _js_full(text: str, values: dict[str, str]) -> str | None:
    """The value of text when all of it is one string expression."""
    value, used = _js_expr(text, values)
    return value if value is not None and not text[used:].strip() else None


class _MapCall:
    """A .map() whose callback calls tools.exec_command: where the .map starts,
    where the exec_command argument starts, and where the .map's call closes."""

    def __init__(self, start: int, end: int, close: int = 0):
        self._start, self._end, self.close = start, end, close

    def start(self) -> int:
        return self._start

    def end(self) -> int:
        return self._end


def _map_calls(script: str) -> list[_MapCall]:
    """Each .map() in the script's code (not inside a string) whose own callback
    calls tools.exec_command; a map that only formats text does not count."""
    code = dict(_js_scan(script))
    found: list[_MapCall] = []
    for m in _MAP_PARAM.finditer(script):
        if m.start() not in code or any(c.start() < m.start() < c.close for c in found):
            continue
        depth, i, at = 0, m.start() + len(".map"), None
        while i < len(script):
            if i in code:
                char = code[i]
                if char == "(":
                    depth += 1
                elif char == ")":
                    depth -= 1
                    if depth == 0:
                        break
                elif at is None and char == "t" and script.startswith("tools.exec_command(", i):
                    at = i + len("tools.exec_command(")
            i += 1
        if at is not None:
            found.append(_MapCall(m.start(), at, i))
    return found


def _spread_items(item: str, constants: dict[str, str]) -> list[str] | None:
    """A spread item's values: ...[a, b].map(x => "prefix" + x)."""
    m = re.fullmatch(r"\.\.\.\s*\[(.*)\]\s*\.map\(\s*\(?\s*(" + _JS_NAME + r")\s*\)?\s*=>\s*(.*)\)", item, re.DOTALL)
    if not m:
        return None
    values = [_js_full(x, constants) for x in _js_items(m.group(1))]
    if any(v is None for v in values):
        return None
    out = [_js_full(m.group(3), {**constants, m.group(2): v}) for v in values]
    return None if any(v is None for v in out) else out


def _mapped_by_shape(script: str, mapped, values: dict[str, str] | None = None) -> list[str] | None:
    """Commands of a mapped list, read from the callback's shape: its parameter
    (an item, or a destructured [label, cmd] pair) and what it passes as cmd
    (a name, the shorthand {cmd}, an expression such as `cat ${p}` or "cat " + p,
    or the item itself)."""
    param = _MAP_PARAM.match(script, mapped.start())
    items = _mapped_list(script[:mapped.start()])
    if param is None or not items:
        return None
    constants = {**_js_constants(script), **(values or {})}
    raw = param.group(1).strip()
    if raw.startswith("("):
        raw = raw[1:-1].strip()
    destructured = raw.startswith("[")
    names = [n.strip() for n in raw.strip("[]").split(",")] if destructured else [raw.split(",")[0].strip()]
    call = script[mapped.end(): mapped.end() + 600]
    keyed = re.match(r"\s*\{(?:[^{}]*?,)?\s*[\"']?cmd[\"']?\s*:", call)
    shorthand = re.match(r"\s*\{(?:[^{}]*?,)?\s*cmd\s*[,}]", call)
    expression = call[keyed.end():] if keyed else "cmd" if shorthand else None
    # exec_command(a): the whole item, or the destructured part named a, is the call's argument.
    bare = re.match(r"\s*(" + _JS_NAME + r")\s*[,)]", call)
    bare_at = names.index(bare.group(1)) if bare and destructured and bare.group(1) in names else 0

    def argument_command(text: str) -> str | None:
        if text.startswith("{"):
            found = re.search(r"[\"']?cmd[\"']?\s*:", text)
            return _js_expr(text[found.end():], constants)[0] if found else None
        return _js_full(text, constants)

    expanded = []
    for item in items:
        if item.startswith("..."):
            spread = _spread_items(item, constants)
            if spread is None:
                return None
            expanded += [_js_string_literal(v) for v in spread]
        else:
            expanded.append(item)
    commands = []
    for item in expanded:
        parts = _js_items(item[1:-1]) if destructured and item.startswith("[") else [item]
        bound = {n: _js_full(p, constants) for n, p in zip(names, parts) if n and _js_full(p, constants) is not None}
        if expression is not None:
            command, _ = _js_expr(expression, {**constants, **bound})
        else:
            command = argument_command(parts[bare_at]) if bare_at < len(parts) else None
        if command is None:
            return None
        commands.append(command)
    return commands


def _js_string_literal(value: str) -> str:
    return json.dumps(value)


def _code_mode_calls(script: str, store: dict[str, str] | None = None) -> list[tuple[str, dict]]:
    """The exec_command, write_stdin and apply_patch calls in a Codex
    code-mode script, in order. store: the session's stored strings, which the
    script's own store() calls update; a script that calls a stored helper is
    read through it."""
    inlined = False
    if store is not None:
        script, inlined = _resolve_stores(script, store)
    # Partial expansion would drop unresolved calls and mark the remaining
    # commands as fully read. Retain the original script (and its results) as
    # unreadable whenever an eval invocation remains after resolving helpers.
    code = dict(_js_scan(script))
    if any(m.start() in code for m in re.finditer(r"\beval\s*\(", script)):
        return []
    if inlined:
        commands = _helper_calls(script, _js_constants(script))
        patches = [(m.start(), ("apply_patch", {})) for m in _CODE_MODE_PATCH.finditer(script)
                   if m.start() in dict(_js_scan(script))]
        return [call for _, call in sorted(commands + patches, key=lambda item: item[0])]
    commands = _code_mode_commands(script)
    patches = [(m.start(), ("apply_patch", {})) for m in _CODE_MODE_PATCH.finditer(script)]
    return [call for _, call in sorted(commands + patches, key=lambda item: item[0])]


def _code_mode_commands(script: str) -> list[tuple[int, tuple[str, dict]]]:
    """The exec_command and write_stdin calls, each with its script position. A
    mapped list (cmds.map(x => tools.exec_command(...))) gives one call per item at
    the .map; calls outside every map keep their own place, so a batch that mixes
    mapped reads with direct calls keeps them all, in order."""
    # A call written inside a string (a stored helper's text) does not run.
    in_code = dict(_js_scan(script))
    starts = [m for m in _CODE_MODE_CALL.finditer(script) if m.start() in in_code]
    calls = []
    inside: list[_MapCall] = []
    for mapped in _map_calls(script):
        commands = _mapped_by_shape(script, mapped)
        if commands is None:
            continue  # unreadable list: its one call is read where it stands
        inside.append(mapped)
        calls += [(mapped.start(), ("exec_command", {"cmd": cmd})) for cmd in commands]
    constants = _js_constants(script)
    for index, match in enumerate(starts):
        if any(m.start() < match.start() < m.close for m in inside):
            continue
        body = script[match.end(): starts[index + 1].start() if index + 1 < len(starts) else len(script)]
        arguments: dict = {}
        cmd = _CODE_MODE_CMD.search(body)
        if cmd:
            key = re.search(r"""["']?cmd["']?\s*:\s*""", body)
            value, _ = _js_expr(body[key.end():], constants)
            arguments["cmd"] = value if value is not None else _js_value(cmd.group(1), constants)
        session = _CODE_MODE_SESSION.search(body)
        if session:
            arguments["session_id"] = int(session.group(1))
        calls.append((match.start(), (match.group(1), arguments)))
    return sorted(calls, key=lambda item: item[0])


# Codex code mode keeps values between scripts: store(name, value) and load(name).
# Newer models define small helpers once, store("cmd", `async (cmd, args={}) =>
# {... tools.exec_command({cmd, ...args}) ...}`), and run each later command as
# await eval(load("cmd"))(`ls`). The session's stored strings are kept here, and
# each helper call is read by binding its arguments to the helper's parameters.
_STORE = re.compile(r"""\bstore\s*\(\s*(["'])([\w$]*)\1\s*,\s*""")
_LOAD_IN_TEMPLATE = re.compile(r"""\$\{\s*load\s*\(\s*(["'])([\w$]*)\1\s*\)\s*\}""")
_EVAL_LOAD = re.compile(r"""\beval\s*\(\s*load\s*\(\s*(["'])([\w$]*)\1\s*\)\s*\)""")
_LOAD = re.compile(r"""(?<![\w$.])load\s*\(\s*(["'])([\w$]*)\1\s*\)""")
_ARROW = re.compile(r"\s*(?:async\s*)?(?:\(([^()]*)\)|(" + _JS_NAME + r"))\s*=>\s*")


def _in_template(value: str) -> str:
    """value as it may sit inside a template literal's text."""
    return value.replace("\\", "\\\\").replace("`", "\\`").replace("${", "\\${")


def _with_loads(text: str, store: dict[str, str]) -> str:
    """text with load(name) of stored strings written in: inside a template as its
    text, elsewhere as a string literal; unknown names are left as they are."""
    # An unknown value (a command's output, say) shows as <name>: left as ${load("name")}
    # its quotes would end the string it sits in once a helper is inlined.
    text = _LOAD_IN_TEMPLATE.sub(
        lambda m: _in_template(store[m.group(2)]) if m.group(2) in store else f"<{m.group(2)}>", text)
    code = dict(_js_scan(text))
    return _LOAD.sub(
        lambda m: json.dumps(store[m.group(2)], ensure_ascii=False)
        if m.group(2) in store and m.start() in code else m.group(0), text)


def _resolve_stores(script: str, store: dict[str, str]) -> tuple[str, bool]:
    """Resolve loads and helpers against the stores preceding each call site.

    Keep the resolved pieces in one script so a mapped list can still refer to
    a constant defined before a store. Keep store arguments in the script:
    storing a command's output still executes that command.
    """
    code = dict(_js_scan(script))
    parens = _js_parens(script)
    parts, start, inlined = [], 0, False

    def resolve(text: str) -> str:
        nonlocal inlined
        expanded = _inline_stored(text, store)
        if expanded is not None:
            inlined = True
            return expanded
        return _with_loads(text, store)

    for m in _STORE.finditer(script):
        if m.start() not in code or m.start() < start:
            continue
        open_at = script.index("(", m.start())
        close = parens.get(open_at)
        if close is None:
            continue
        parts.append(resolve(script[start:m.start()]))
        parts.append(resolve(script[m.start():close + 1]))
        value = _js_full(_with_loads(script[m.end():close], store), _js_constants(script[:m.start()]))
        if value is None:
            store.pop(m.group(2), None)
        else:
            store[m.group(2)] = value
        start = close + 1
    parts.append(resolve(script[start:]))
    return "".join(parts), inlined


def _inline_stored(script: str, store: dict[str, str]) -> str | None:
    """The script with eval(load(name)) replaced by the stored helper (and the
    helpers those call, a few levels deep) and load(name) by its stored string;
    None when the script calls no stored helper."""
    code = {i for i, _ in _js_scan(script)}
    if not any(m.start() in code and m.group(2) in store for m in _EVAL_LOAD.finditer(script)):
        return None
    for _ in range(6):
        code = {i for i, _ in _js_scan(script)}
        inlined = _EVAL_LOAD.sub(
            lambda m: f"({store[m.group(2)]})" if m.start() in code and m.group(2) in store else m.group(0), script)
        if inlined == script:
            break
        script = inlined
    return _with_loads(script, store)


def _js_parens(text: str) -> dict[int, int]:
    """Matching ( ) positions outside string literals: {open: close}."""
    pairs, stack = {}, []
    for i, char in _js_scan(text):
        if char == "(":
            stack.append(i)
        elif char == ")" and stack:
            pairs[stack.pop()] = i
    return pairs


def _js_args(text: str) -> list[str]:
    """Top-level comma-separated items of an argument list or object body."""
    items, depth, start = [], 0, 0
    for i, char in _js_scan(text):
        if char in "[{(":
            depth += 1
        elif char in "]})":
            depth -= 1
        elif char == "," and depth == 0:
            items.append(text[start:i].strip())
            start = i + 1
    last = text[start:].strip()
    return items + [last] if last else items


def _js_arg_value(text: str, values: dict[str, str]) -> str | None:
    text = text.strip()
    if re.fullmatch(r"-?\d+|true|false", text):
        return text
    return _js_full(text, values)


def _tool_arguments(body: str, values: dict[str, str]) -> dict:
    """cmd and session_id from a tools call's object argument: {cmd: expr},
    the shorthand {cmd}, session_id: number or name."""
    body = body.strip()
    if not (body.startswith("{") and body.endswith("}")):
        value = _js_arg_value(body, values)
        return {"cmd": value} if value is not None else {}
    arguments: dict = {}
    for item in _js_args(body[1:-1]):
        key = re.match(r"""["']?([\w$]+)["']?\s*(?::\s*(.*))?$""", item, re.DOTALL)
        if not key or key.group(1) not in ("cmd", "session_id"):
            continue
        value = _js_arg_value(key.group(2) if key.group(2) is not None else key.group(1), values)
        if value is None:
            continue
        if key.group(1) == "session_id":
            if value.lstrip("-").isdigit():
                arguments["session_id"] = int(value)
        else:
            arguments["cmd"] = value
    return arguments


def _helper_calls(code: str, values: dict[str, str], at: int | None = None,
                  depth: int = 0) -> list[tuple[int, tuple[str, dict]]]:
    """The exec_command and write_stdin calls a script makes, reading through
    applied helpers ((params) => body)(args) with their arguments bound. at: the
    script position every call inside a helper reports (its call site)."""
    parens = _js_parens(code)
    in_code = {i for i, _ in _js_scan(code)}
    mapped_calls = {}
    for mapped in _map_calls(code):
        commands = _mapped_by_shape(code, mapped, values)
        if commands is not None:
            mapped_calls[mapped.start()] = (mapped.close, commands)
    calls, i = [], 0
    while i < len(code):
        if i not in in_code:
            i += 1
            continue
        if i in mapped_calls:
            close, commands = mapped_calls[i]
            calls += [(i if at is None else at, ("exec_command", {"cmd": cmd})) for cmd in commands]
            i = close + 1
            continue
        tool = re.match(r"tools\s*\.\s*(exec_command|write_stdin)\s*\(", code[i:])
        if tool and (i == 0 or not re.match(r"[\w$.]", code[i - 1])):
            open_at = i + tool.end() - 1
            close = parens.get(open_at, len(code))
            calls.append((i if at is None else at, (tool.group(1), _tool_arguments(code[open_at + 1:close], values))))
            i = close + 1
            continue
        if code[i] == "(" and i in parens and depth < 8:
            close = parens[i]
            arrow = _ARROW.match(code, i + 1)
            call = re.match(r"\s*\(", code[close + 1:])
            if arrow and call and close + call.end() in parens:
                args_open = close + call.end()
                args = [_js_arg_value(a, values) for a in _js_args(code[args_open + 1:parens[args_open]])]
                bound = dict(values)
                for index, param in enumerate(_js_args(arrow.group(1) or arrow.group(2) or "")):
                    name, _, default = param.partition("=")
                    name = name.strip()
                    if not re.fullmatch(_JS_NAME, name):
                        continue
                    value = args[index] if index < len(args) else _js_arg_value(default, values) if default else None
                    if value is None:
                        bound.pop(name, None)
                    else:
                        bound[name] = value
                body = code[arrow.end():close]
                for local in re.finditer(r"\b(?:const|let|var)\s+(" + _JS_NAME + r")\s*=\s*([^;\n]+)", body):
                    value = _js_full("(" + local.group(2) + ")", bound)
                    if value is None:
                        bound.pop(local.group(1), None)
                    else:
                        bound[local.group(1)] = value
                calls += _helper_calls(body, bound, i if at is None else at, depth + 1)
                i = parens[args_open] + 1
                continue
        i += 1
    if depth:
        # Local values above are resolved once, not by executing statements.
        # A reassignment can invalidate both a binding and values derived from
        # it. Keep the calls/results, but do not claim their arguments are read.
        assignment = re.compile(r"(?<![\w$.])" + _JS_NAME +
                                r"\s*(?:(?:\*\*|>>>?|<<|&&|\|\||\?\?|[+\-*/%&|^])?=(?![=>])|\+\+|--)")
        prefix = re.compile(r"(?:\+\+|--)\s*" + _JS_NAME)
        parameters = [(m.start(1), m.end(1)) for m in _ARROW.finditer(code) if m.group(1) is not None]
        reassigned = any(m.start() in in_code
                         and not re.search(r"\b(?:const|let|var)\s+$", code[:m.start()])
                         and not any(start <= m.start() < end for start, end in parameters)
                         for m in assignment.finditer(code))
        if reassigned or any(m.start() in in_code for m in prefix.finditer(code)):
            return [(pos, (name, {})) for pos, (name, _) in calls]
    return calls


def _code_mode_results(content: str) -> list[dict]:
    """The command results a code-mode script printed: one JSON object per
    line, either a Promise.allSettled entry or the result itself."""
    results = []
    for line in content.partition("\nOutput:")[2].splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if not isinstance(value, dict):
            continue
        if value.get("status") == "rejected":
            results.append({"exit_code": 1, "output": str(value.get("reason") or "")})
        elif value.get("status") == "fulfilled" and isinstance(value.get("value"), dict):
            results.append(value["value"])
        elif any(key in value for key in _CODE_MODE_RESULT_KEYS):
            results.append(value)
    return results


_CODE_MODE_SCRIPT_ERROR = "\nScript error:\n"
# Codex's notes that it cut output: on the whole script ("Warning: truncated output
# (original token count: N)") or inside it ("…N tokens truncated…").
_CODE_MODE_TRUNCATED = re.compile(r"truncated output \(original token count|\u2026\d+ tokens truncated\u2026")


def _code_mode_patch_error(content: str) -> str | None:
    """The error a failed apply_patch stopped the script with, if any."""
    error = content.partition(_CODE_MODE_SCRIPT_ERROR)[2].strip()
    return error if error.startswith("apply_patch") else None


def _expand_code_mode(step: dict, store: dict[str, str] | None = None) -> dict:
    """Codex code mode runs commands from a script: an ``exec`` call whose
    input calls tools.exec_command and tools.write_stdin. Each of those becomes
    its own call, with its result and exit code, as if Codex had made it
    directly. Results are matched to calls in order."""
    calls = _dicts(step.get("tool_calls"))
    if not any(call.get("function_name") == "exec" for call in calls):
        return step
    results = {str(item.get("source_call_id")): item for item in _dicts(_dict(step.get("observation")).get("results"))}
    new_calls, new_results, details = [], [], {}
    for call in calls:
        call_id = str(call.get("tool_call_id") or "")
        script = _dict(call.get("arguments")).get("input")
        inner = _code_mode_calls(script, store) \
            if call.get("function_name") == "exec" and isinstance(script, str) else []
        if not inner:
            new_calls.append(call)
            if call_id in results:
                new_results.append(results[call_id])
            continue
        content = _text(_dict(results.get(call_id)).get("content"))
        outputs = _code_mode_results(content)
        # A patch prints nothing when it applies; when it fails, the script stops
        # with the patch's error. The script runs in order, so the failed patch is
        # the first one after the commands that printed results, and nothing after
        # it ran.
        failed_patch, error = None, _code_mode_patch_error(content)
        if error is not None and not any(name == "apply_patch" for name, _ in inner):
            # A patch failed but none was recognized in the script: keep the
            # script as one call with its whole output rather than lose the error.
            new_calls.append(call)
            if call_id in results:
                new_results.append(results[call_id])
            continue
        if error is not None:
            before = 0
            for index, (name, _) in enumerate(inner):
                if name == "apply_patch" and before >= len(outputs):
                    failed_patch = index
                    break
                before += name != "apply_patch"
            if failed_patch is None:
                failed_patch = max(i for i, (name, _) in enumerate(inner) if name == "apply_patch")
        ran = inner if failed_patch is None else inner[:failed_patch]
        if len(outputs) != sum(name != "apply_patch" for name, _ in ran):
            # Some results are missing (truncated output): matching in order could
            # give one command another's exit code, so none is assigned.
            outputs = []
        # With no per-command results (the script printed plain text), the script's
        # uncut printed text is kept with its commands (once, on the first): which
        # command printed what cannot be told apart, but a reader can check whether a
        # given text was shown at all.
        shared = None
        if (not outputs and error is None and _CODE_MODE_SCRIPT_ERROR not in content
                and "\nOutput:" in content and not _CODE_MODE_TRUNCATED.search(content)):
            shared = content.partition("\nOutput:")[2]
        outputs = iter(outputs)
        for index, (name, arguments) in enumerate(inner):
            inner_id = f"{call_id}#{index}"
            if shared is not None and name == "exec_command":
                arguments = {**arguments, "script_output_id": call_id}
                if shared:
                    arguments["script_output"], shared = shared, ""
            new_calls.append({"tool_call_id": inner_id, "function_name": name, "arguments": arguments})
            if index == failed_patch:
                details[inner_id] = {"metadata": {"exit_code": 1}}
                new_results.append({"source_call_id": inner_id, "content": error, "extra": {"is_error": True}})
                continue
            output = None if name == "apply_patch" or (failed_patch is not None and index > failed_patch) \
                else next(outputs, None)
            if output is not None:
                details[inner_id] = {"metadata": {k: output[k] for k in ("exit_code", "session_id") if k in output}}
                new_results.append({"source_call_id": inner_id, "content": _text(output.get("output"))})
    extra = _dict(step.get("extra"))
    return {
        **step,
        "tool_calls": new_calls,
        "observation": {**_dict(step.get("observation")), "results": new_results},
        "extra": {**extra, "tool_call_details": {**_dict(extra.get("tool_call_details")), **details}},
    }


def _run_steps(trajectory: dict) -> list[dict]:
    """The trajectory's steps from this run, without history copied from an
    earlier session (``is_copied_context``), with Codex code-mode scripts
    expanded into their commands. Values a script stores (store/load) carry
    over to the session's later scripts, in order."""
    store: dict[str, str] = {}
    return [
        _expand_code_mode(step, store)
        for step in _dicts(trajectory.get("steps"))
        if step.get("is_copied_context") is not True
    ]


def _subagent_events(trajectory: dict, session: str, prefix: str, end_stamp) -> list[dict]:
    """Events of the subagent trajectories Harbor embeds (subagent_trajectories),
    recursively; each one's call IDs are namespaced by its trajectory ID."""
    events: list[dict] = []
    for index, sub in enumerate(_dicts(trajectory.get("subagent_trajectories"))):
        sub_prefix = f"{prefix}{sub.get('trajectory_id') or sub.get('session_id') or index}:"
        steps = _run_steps(sub)
        sub_events, _ = _steps_events(
            steps, _filled_times(steps, end_stamp), _dict(sub.get("agent")), session, sub_prefix, {}, {}, end_stamp
        )
        events += sub_events + _subagent_events(sub, session, sub_prefix, end_stamp)
    return events


def trajectory_events(path: Path | None, result: dict, extension: dict | None = None) -> list[dict]:
    """Events for one trial from its trajectory file (the caller resolves the
    path without following links), each with a timestamp. A missing or
    unreadable trajectory gives no events. ``extension`` is the trial's
    trajectory extension (skill_uplift.adapters.trajectory_ext), when present:
    tool call start and finish times, request IDs, progress, background tasks,
    and the agent's own result summaries."""
    if path is None or not path.is_file():
        return []
    try:
        trajectory = json.loads(path.read_text(errors="replace"))
    except (OSError, ValueError):
        return []  # unreadable: like a missing trajectory, the other trials still report
    if not isinstance(trajectory, dict):
        return []
    result = _dict(result)
    extension = _dict(extension)
    ext_steps = _dict(extension.get("steps"))
    ext_calls = _dict(extension.get("tool_calls"))
    agent = _dict(trajectory.get("agent"))
    session = str(trajectory.get("session_id") or "")
    steps = _run_steps(trajectory)
    execution = _dict(result.get("agent_execution"))
    end_stamp = execution.get("finished_at") if isinstance(execution.get("finished_at"), str) else None
    times = _filled_times(steps, end_stamp)

    events: list[dict] = [
        {
            "type": "system",
            "subtype": "init",
            "session_id": session,
            "model": agent.get("model_name"),
            "claude_code_version": agent.get("version"),
            "cwd": (_dict(agent.get("extra")).get("cwds") or [None])[0] if isinstance(_dict(agent.get("extra")).get("cwds"), list) else None,
            "timestamp": times[0] if times else end_stamp,
            "uuid": f"{session}-init",
        }
    ]
    root_events, last_text = _steps_events(steps, times, agent, session, "", ext_steps, ext_calls, end_stamp)
    events += root_events + _subagent_events(trajectory, session, "", end_stamp)
    for index, item in enumerate(_dicts(extension.get("progress"))):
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
    for task in _dicts(extension.get("background_tasks")):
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
    for index, item in enumerate(_dicts(extension.get("reasoning"))):
        if item.get("timestamp"):
            events.append(
                {
                    "type": "system",
                    "subtype": "thinking_tokens",
                    "session_id": session,
                    "timestamp": item["timestamp"],
                    "uuid": f"{session}-reasoning-{index}",
                    "estimated_tokens": item.get("estimated_tokens"),
                }
            )
    last_stamp = (times[-1] if times else None) or end_stamp
    results = _dicts(extension.get("results"))
    if results:
        # The agent's own session summaries: its cost and provider API time.
        for index, item in enumerate(results):
            events.append(
                {
                    "type": "result",
                    "session_id": session,
                    "timestamp": item.get("timestamp") or last_stamp,
                    "uuid": f"{session}-result-{index}",
                    **{k: item.get(k) for k in ("subtype", "is_error", "duration_ms", "duration_api_ms", "num_turns", "total_cost_usd", "usage")},
                    "result": item.get("result") or last_text,
                    **({"modelUsage": item["model_usage"]} if isinstance(item.get("model_usage"), dict) else {}),
                }
            )
    else:
        events.append(_result_from_trajectory(trajectory, result, steps, session, last_text, last_stamp))
    # Merged sources in time order; equal times keep their trajectory order.
    return sorted(events, key=_sort_time)


def _sort_time(event: dict) -> float:
    try:
        stamp = datetime.fromisoformat(str(event.get("timestamp")).replace("Z", "+00:00"))
    except ValueError:
        return float("-inf")
    return stamp.timestamp() if stamp.tzinfo else stamp.replace(tzinfo=None).timestamp()


def _result_from_trajectory(trajectory: dict, result: dict, steps: list, session: str, last_text: str, stamp) -> dict:
    execution = _dict(result.get("agent_execution"))
    final = _dict(trajectory.get("final_metrics"))
    extra = _dict(final.get("extra"))
    duration_ms = None
    try:
        start = datetime.fromisoformat(str(execution.get("started_at")).replace("Z", "+00:00"))
        end = datetime.fromisoformat(str(execution.get("finished_at")).replace("Z", "+00:00"))
        duration_ms = int((end - start).total_seconds() * 1000)
    except (TypeError, ValueError):
        pass
    cache_read = _int(final.get("total_cached_tokens"))
    cache_creation = _int(extra.get("total_cache_creation_input_tokens"))
    return {
        "type": "result",
        "subtype": "error" if result.get("exception_info") else "success",
        "is_error": bool(result.get("exception_info")),
        "session_id": session,
        "timestamp": stamp,
        "uuid": f"{session}-result",
        "num_turns": sum(1 for s in steps if s.get("source") == "agent"),
        "duration_ms": duration_ms,
        "total_cost_usd": final.get("total_cost_usd"),
        "usage": {
            "input_tokens": max(_int(final.get("total_prompt_tokens")) - cache_read - cache_creation, 0),
            "output_tokens": _int(final.get("total_completion_tokens")),
            "cache_read_input_tokens": cache_read,
            "cache_creation_input_tokens": cache_creation,
        },
        "result": last_text,
    }
