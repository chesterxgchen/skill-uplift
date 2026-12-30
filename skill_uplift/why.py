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
"""Why an arm differs: a phase breakdown of every trial (docs/design.md,
"Why an arm differs").

Every agent action of a trial is put in one phase by deterministic rules on its
tool call, and gets the time until the next action, the tokens of the turn that
issued it, and whether it counts as a command and a retry. Commands and retries
follow the summary's own definitions (Bash calls; a failed command that is not a
job run, and every job run after the first), so phase totals add up to the
summary's numbers. The arms are then compared phase by phase, recovery loops
get their trigger and cost, and rule-based suggested fixes cite the evidence.

Input: the engine's records (bench/records/**/mode=*/agent_events.jsonl), the
same events the summary counts. Output: RUN/why.json, and the report sections.
Reported beside the scores, never in them.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path

RESULT_FILE = "why.json"
# 3: per-trial unreadable share and the run's measurable flag (skill_uplift/measurable.py).
SCHEMA = 3
ARMS = ("without_skills", "with_skills")
PHASES = ("read skills", "explore", "install", "write", "run and validate", "recover", "other")
TARGETS = ("skill", "sdk", "task", "harness")
CHARS_PER_TOKEN = 4  # skill text's token estimate for carry-over

# --- phase rules ------------------------------------------------------------
_SKILLS = re.compile(r"/skills/|\.agents/skills|\.claude/skills")
_INSTALL = re.compile(
    r"\b(pip3?|uv|apt(-get)?|conda|mamba)\s+(install|add|sync)\b|\bpip3?\s+download\b|"
    r"snapshot_download|\bhf\s+download\b|huggingface-cli\s+download"
)
_RUN = re.compile(
    r"py_compile|pytest|python3?(\s+-[A-Za-z]+)*\s+\S*(job|train|simulat|validate|test|fedstats|run_)\S*\.py|"
    r"nvflare\s+(simulator|job|recipe)|\bps\s+-e|site-\d|validated-workspace|fl_workspace|"
    r"<\s*\S+\.log\b|\btail\b[^|]*\.log\b|\.log\s*\|"
)
_WRITE = re.compile(r"apply_patch|cat\s*>|\btee\s|>\s*\S+\.(py|json|txt|md|ya?ml|toml|cfg)\b|sed\s+-i|perl\s+-pi")
_INLINE = re.compile(r"python3?\b[^\n]*\s-\s*<<|python3?\s+-c\b")
_INLINE_WRITE = re.compile(r"write_text\(|write_bytes\(|open\([^)]*['\"][wa]['\"]|json\.dump\(")
_INLINE_RUN = re.compile(
    r"compile\(|\bassert\b|unittest|subprocess\.run|simulat|\.log\b|app_server|site-\d|best_|metrics|"
    r"evaluate|torch\.load|state_dict|workspace"
)
_INLINE_EXPLORE = re.compile(
    r"read_text\(|\bcsv\.|\bast\.|\.open\(\)|from nvflare|import nvflare|\binspect\.|__version__|"
    r"metadata\.version|importlib|\bhelp\(|signature\("
)
_EXPLORE = re.compile(
    r"^\s*(cat|sed\s+-n|head|tail|ls|find|rg|grep|wc|tree|pwd|git\s+(status|diff|log|show))\b|--help\b|"
    r"\b(nproc|pip3?\s+(config|list|show|freeze|check)|which|uname|nvidia-smi|python3?\s+(-V|--version))\b|"
    r"nvflare\s+(agent\s+inspect|--version)|AGENTS\.md|\bstat\s|\b(curl|wget)\b|\benv\b"
)
_WRITE_TOOLS = {"edit", "write", "multiedit", "notebookedit", "apply_patch", "str_replace_based_edit_tool"}
_EXPLORE_TOOLS = {"read", "grep", "glob", "ls", "websearch", "webfetch", "view"}
_CONTINUE_TOOLS = {"write_stdin", "bashoutput"}  # polls of a running command

# --- error classes (recovery-loop triggers) ---------------------------------
_ERROR_CLASSES = (
    ("missing file", re.compile(r"FileNotFoundError|No such file or directory")),
    ("missing module", re.compile(r"ModuleNotFoundError|ImportError|No module named")),
    ("missing command", re.compile(r"command not found|not recognized as")),
    ("wrong argument or API", re.compile(r"TypeError|AttributeError|unexpected keyword|unrecognized arguments|"
                                         r"invalid choice|has no attribute")),
    ("bad value or key", re.compile(r"KeyError|ValueError|IndexError")),
    ("out of memory or killed", re.compile(r"MemoryError|Killed|OOM|out of memory|exit code 137|\b137\b")),
    ("timeout", re.compile(r"[Tt]imed? ?out|TimeoutError|DeadlineExceeded")),
    ("job run failed", re.compile(r"FATAL_SYSTEM_ERROR|EXECUTION_EXCEPTION|SimulatorClientRunner - ERROR|ERROR -")),
    ("syntax error", re.compile(r"SyntaxError|IndentationError")),
    ("not a git repository", re.compile(r"not a git repository")),
)


_HELP = re.compile(r"(^|\s)(--help|-h)(\s|$)|\b(uv|pip|nvflare|python -m pip)\s+help\b")
_SEGMENT = re.compile(r"&&|\|\||;|\||\n")


def _help_only(command: str) -> bool:
    """A help read with no real install in any chained command."""
    return bool(_HELP.search(command)) and not any(
        _INSTALL.search(seg) and not _HELP.search(seg) for seg in _SEGMENT.split(command))


def phase_of(command: str, output: str = "", job_run: bool = False) -> str:
    """The phase of one shell command (before retries are marked as recover)."""
    if _SKILLS.search(command):
        return "read skills"
    if _help_only(command):
        return "explore"  # reading a tool's help (uv pip install --help) installs nothing
    if _INSTALL.search(command):
        return "install"
    if job_run or _RUN.search(command):
        return "run and validate"
    if _INLINE.search(command):
        if _INLINE_WRITE.search(command):
            return "write"
        if _INLINE_RUN.search(command):
            return "run and validate"
        if _INLINE_EXPLORE.search(command):
            return "explore"
    if _WRITE.search(command):
        return "write"
    if _EXPLORE.search(command):
        return "explore"
    return "other"


def tool_phase(name: str, tool_input: dict) -> str | None:
    """The phase of a non-shell tool call; None for a poll of a running command."""
    low = name.lower()
    path = " ".join(str(v) for v in tool_input.values() if isinstance(v, str))
    if low in _CONTINUE_TOOLS:
        return None
    if low == "skill" or _SKILLS.search(path):
        return "read skills"
    if low in _WRITE_TOOLS:
        return "write"
    if low in _EXPLORE_TOOLS:
        return "explore"
    return "other"


def error_class(text: str) -> str:
    for name, pattern in _ERROR_CLASSES:
        if pattern.search(text or ""):
            return name
    return "command failed"


def _stamp(value) -> float | None:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return None


def _usage(message: dict) -> dict:
    u = message.get("usage") or {}

    def num(k):
        return int(u.get(k) or 0)

    return {"new": num("input_tokens") + num("cache_creation_input_tokens"), "cached": num("cache_read_input_tokens"),
            "output": num("output_tokens")}


def _key(command: str, job: bool) -> str:
    """What makes a later command the fix of a failed one: a job run fixes a job
    run, otherwise the same program."""
    if job:
        return "job run"
    words = [w for w in command.split() if "=" not in w.split("/")[0]]
    return words[0] if words else ""


def trial_breakdown(record: Path) -> dict | None:
    """Phases, recovery loops and skill reads of one trial, from its engine record."""
    from skill_uplift.analysis.harness.reports._events import agent_command_events
    from skill_uplift.analysis.harness.sdks.nvflare import _logic

    path = record / "agent_events.jsonl"
    if path.is_symlink() or not path.is_file():
        return None
    text = path.read_text(errors="replace")
    run = {"agent_events_text": text}
    results = {e["id"]: e for e in agent_command_events(run)}
    errored = _errored_tools(text)
    counted = {e.get("id") for e in _logic.command_failure_events(run)}
    actions: list[dict] = []
    pending = {"new": 0, "cached": 0, "output": 0}
    script_texts = _script_texts(text)
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict) or event.get("event_type") != "assistant":
            continue
        message = event.get("message") if isinstance(event.get("message"), dict) else {}
        for k, v in _usage(message).items():
            pending[k] += v
        stamp = _stamp(event.get("timestamp") or event.get("harness_timestamp"))
        for block in message.get("content") or []:
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            tool_input = block.get("input") if isinstance(block.get("input"), dict) else {}
            if block.get("name") == "Bash":
                result = results.get(str(block.get("id") or ""))
                command = str(tool_input.get("command") or "")
                output = str((result or {}).get("output") or "")
                # As the summary counts: only a command with a result counts as a job run.
                job = result is not None and _logic.is_job_run_command(command, output)
                result = result or {}
                act = {"t": stamp, "command": command, "output": output, "is_command": True, "job": job,
                       # A code-mode script command with no result of its own: the uncut text
                       # its script printed, shared by the script's commands (adapters/trajectory.py).
                       "script_text": "" if output
                       else script_texts.get(str(tool_input.get("script_output_id") or ""), ""),
                       "failed": block.get("id") in counted,
                       "status_failed": result.get("status") == "failed",
                       "job_failed": job and result.get("status") == "failed",
                       "phase": phase_of(command, output, job)}
            else:
                phase = tool_phase(str(block.get("name") or ""), tool_input)
                if phase is None and actions:
                    phase = actions[-1]["phase"]
                act = {"t": stamp, "command": str(block.get("name") or ""), "output": "", "is_command": False,
                       "partial": bool(tool_input.get("offset") or tool_input.get("limit")),
                       "job": False, "failed": str(block.get("id") or "") in errored, "job_failed": False,
                       "phase": phase or "other",
                       # A Read of skills/x/SKILL.md, or the Skill tool's skill name, for skills_opened.
                       "skill_text": " ".join(str(v) for v in tool_input.values() if isinstance(v, str))
                       + (f" /{tool_input.get('skill')}/SKILL.md" if str(block.get("name")).lower() == "skill"
                          and tool_input.get("skill") else "")}
            act["tokens"], pending = pending, {"new": 0, "cached": 0, "output": 0}
            actions.append(act)
    _mark_retries(actions)
    loops = _loops(actions)
    return {"phases": _phase_totals(actions), "loops": loops, "carry_tokens": _carry(actions),
            "skill_text_tokens": _skill_text(actions),
            "missing_skill_files": _missing_skill_files(actions),
            "retry_classes": _retry_classes(actions),
            "waits": _stopped_waits(actions),
            "simulator_seconds": _simulator_seconds(actions),
            "retries": _retries(actions),
            "skill_reads": sum(a["phase"] == "read skills" for a in actions),
            "skill_text_cut": _skill_text_cut(actions, _line_counter(record), _skill_reader(record)),
            "unreadable": _unreadable(record),
            "skills_opened": _skills_opened(actions)}


# A skill's SKILL.md by name; not a shell variable ($skill/SKILL.md, ${s}/SKILL.md).
_SKILL_FILE = re.compile(r"(?<![$\w{.-])([A-Za-z0-9_.-]+)/SKILL\.md\b")
# Commands that print a file's text; a listing (ls, find, rg --files) or a search is not a read.
_READERS = {"cat", "sed", "head", "tail", "less", "more", "bat", "nl", "awk"}
_READ_TOOLS = {"read", "view", "skill"}


# The agent's tool shortened the output: Codex "…1234 tokens truncated…", or a
# characters/lines count. Seen on skill reads that join several files.
_TRUNCATED = re.compile(r"(\d[\d,]*) (tokens|characters|chars|lines) truncated")
_SKILL_DOC = re.compile(r"skills/([A-Za-z0-9_-]+/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_.-]+\.md)")


# A whole-file print the output can be attributed to: the command is only cat of
# files (chained with &&), nothing conditional, piped on, redirected or added.
_CAT_ONLY = re.compile(r"^cat\s+[^;&|<>`$()\n]+(?:\s*&&\s*cat\s+[^;&|<>`$()\n]+)*$")


def _script_texts(text: str) -> dict[str, str]:
    """script_output_id -> the uncut plain text a code-mode script printed, from the one
    command of that script that carries it (adapters/trajectory.py)."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        message = event.get("message") if isinstance(event, dict) else None
        for block in (message or {}).get("content") or [] if isinstance(message, dict) else []:
            given = block.get("input") if isinstance(block, dict) else None
            if isinstance(given, dict) and given.get("script_output_id") and given.get("script_output"):
                out[str(given["script_output_id"])] = str(given["script_output"])
    return out


def _full_reads(a: dict, texts=None) -> set[str]:
    """Skill files this action read whole and successfully, with the text recorded: a
    shell cat that printed it (not piped on or redirected). A listing, head, sed range,
    failed read, or a tool Read (its result is not recorded) is not one. A cat in a
    code-mode script with no result of its own counts only for the files whose whole
    text (texts: path -> the run's copy) appears in what the script printed."""
    own = a["output"].strip()
    if (not a["is_command"] or a["failed"] or a.get("status_failed")
            or not (own or a.get("script_text")) or _TRUNCATED.search(a["output"])):
        return set()
    command = a["command"].strip()
    if not _CAT_ONLY.match(command):
        return set()
    # Whole operands only: SKILL.md.bak is not SKILL.md.
    found = set()
    for part in command.split("&&"):
        for operand in (_words(part) or [])[1:]:
            m = re.search(_SKILL_DOC.pattern + "$", operand)
            if m:
                found.add(m.group(1))
    if own:
        return found
    shown = a["script_text"]
    return {f for f in found if texts and (texts(f) or "").strip() and texts(f).strip() in shown}


def _unreadable(record: Path) -> float | None:
    from skill_uplift import measurable

    return measurable.scored_share(record)


def _skill_reader(record: Path):
    """The text of a skill file (path below skills/), from the run's copy of the
    skills; None when the run has no copy or the file is not in it."""
    root = next((p / "skills" for p in Path(record).resolve().parents if (p / "skills").is_dir()
                 and (p / "bench").is_dir()), None)

    def read(path: str) -> str | None:
        f = root / path if root is not None else None
        try:
            inside = f is not None and f.resolve().is_relative_to(root.resolve()) and f.is_file()
            return f.read_text(errors="replace") if inside else None
        except OSError:
            return None
    return read


def _line_counter(record: Path):
    """Lines in a skill file (path below skills/), from the run's copy of the skills;
    None when the run has no copy or the file is not in it."""
    read = _skill_reader(record)

    def count(path: str) -> int | None:
        text = read(path)
        return None if text is None else len(text.splitlines())
    return count


# sed -n 'a,bp' <one file>, nothing else in the command.
_SED_RANGE = re.compile(r"""^sed\s+-n\s+['"]?(\d+),(\d+)p['"]?\s+(\S+)$""")


def _missing_lines(a: dict, path: str, lines) -> tuple[int, int] | None:
    """The lines a cut whole-file read did not show: after the complete lines before
    the cut, up to the complete lines after it. Only for a cat of that one file."""
    total = lines(path) if lines else None
    words = _words(a["command"]) or []
    if (total is None or len(words) != 2 or words[0] != "cat" or _full_reads({**a, "output": "x"}) != {path}
            or len(_TRUNCATED.findall(a["output"])) != 1):
        return None
    marker = _TRUNCATED.search(a["output"])
    head, tail = a["output"][:marker.start()], a["output"][marker.end():]
    first, last = head.count("\n") + 1, total - tail.count("\n") + 1  # partial lines count as missing
    return (max(first, 1), min(last, total))


def _range_reads(actions: list[dict], operand: str, path: str = "", texts=None) -> list[tuple[int, int]]:
    """Line ranges of the same file (the cut read's exact operand) that later sed -n 'a,bp'
    reads printed. A read with its own output, nothing else in the command: from a, as
    many lines as the output holds, never past b. Otherwise (a range read chained before
    other commands, sed -n '198,300p' f; cat g, or one in a code-mode script that printed
    plain text) the range counts only when the file's lines a..b (texts: path -> the
    run's copy) appear in what was printed."""
    body = texts(path) if texts and path else None
    file_lines = body.splitlines() if body is not None else None
    out = []
    for b in actions:
        if not b["is_command"] or b["failed"] or b.get("status_failed") or _TRUNCATED.search(b["output"]):
            continue
        shown = b["output"] if b["output"].strip() else b.get("script_text") or ""
        if not shown.strip():
            continue
        command = " ".join(b["command"].split())
        m = _SED_RANGE.match(command)
        if m and m.group(3).strip("'\"") == operand and b["output"].strip():
            start = int(m.group(1))
            count = len(b["output"].rstrip("\n").splitlines())
            out.append((start, min(int(m.group(2)), start + count - 1)))
            continue
        m = m or _SED_RANGE.match(re.split(r"\s*(?:;|&&)\s*", command, maxsplit=1)[0])
        if not m or m.group(3).strip("'\"") != operand or file_lines is None:
            continue
        start, end = int(m.group(1)), min(int(m.group(2)), len(file_lines))
        if start <= end and "\n".join(file_lines[start - 1:end]) in shown:
            out.append((start, end))
    return out


def _covered(span: tuple[int, int], ranges: list[tuple[int, int]]) -> bool:
    at = span[0]
    for a, b in sorted(ranges):
        if a <= at <= b:
            at = b + 1
    return at > span[1]


def _skill_text_cut(actions: list[dict], lines=None, texts=None) -> list[dict]:
    """Skill reads whose output the agent's tool cut: the files read and how
    much was cut. The agent did not see that part of the skills."""
    out = []
    for i, a in enumerate(actions):
        if not a["is_command"] or a.get("base_phase", a["phase"]) != "read skills":
            continue
        cuts = _TRUNCATED.findall(a["output"])
        if cuts:
            files = sorted(set(_SKILL_DOC.findall(a["command"])))
            # Recovered: every cut file was read again later, whole and successfully. A read
            # naming no file (a loop or glob over skills) is recovered by a later whole SKILL.md read.
            later = set().union(set(), *[_full_reads(b, texts) for b in actions[i + 1:]])
            recovered = all(f in later for f in files) if files else any(f.endswith("/SKILL.md") for f in later)
            if not recovered and len(files) == 1:
                # A cut single-file read is also recovered by later line-range reads of the cut part.
                span = _missing_lines(a, files[0], lines)
                operand = (_words(a["command"]) or ["", ""])[-1]
                recovered = span is not None and _covered(span, _range_reads(actions[i + 1:], operand, files[0], texts))
            # Per file, which ones were never read again whole: a read of several files
            # can be partly recovered (the one that mattered re-read, the rest not).
            out.append({"files": files, "cut": ", ".join(f"{n} {unit}" for n, unit in cuts),
                        "recovered": recovered,
                        "not_reread": [] if recovered else [f for f in files if f not in later]})
    return out


def _skills_opened(actions: list[dict]) -> list[str]:
    """Skills whose SKILL.md the agent read, in first-read order."""
    seen: list[str] = []
    for a in actions:
        if a["is_command"]:
            texts = [seg for seg in re.split(r"[;&|\n]+", a["command"]) if _reads(seg)]
        elif a["command"].lower() in _READ_TOOLS and not a.get("failed"):  # a failed Read read nothing
            texts = [a.get("skill_text") or ""]
        else:
            texts = []
        output = a.get("output") or ""
        for text in texts:
            for name in _SKILL_FILE.findall(text):
                # A read that failed (the file was not there) read nothing.
                missing = re.search(re.escape(name) + r"/SKILL\.md['\"]?: No such file", output)
                if name not in seen and not missing and not (a.get("failed") and len(texts) == 1):
                    seen.append(name)
    return seen


def _errored_tools(text: str) -> set[str]:
    """Ids of non-shell tool calls whose result is an error (e.g. a Read of a missing file)."""
    from skill_uplift.analysis.harness.reports._events import _event_payloads, message_content_items

    found = set()
    for payload in _event_payloads(text):
        for item in message_content_items(payload):
            if item.get("type") != "tool_result":
                continue
            # The structured flag only: a skill's own text may well say "does not exist".
            if item.get("is_error"):
                found.add(str(item.get("tool_use_id") or ""))
    return found


def _reads(segment: str) -> bool:
    words = [w for w in segment.split() if "=" not in w.split("/")[0]]  # skip VAR=value prefixes
    return bool(words) and words[0].rsplit("/", 1)[-1] in _READERS


def _mark_retries(actions: list[dict]) -> None:
    """The summary's retries are the recover phase: a failed command that is not
    a job run, and every job run after the first."""
    runs = 0
    for a in actions:
        a["retry"] = False
        if not a["is_command"]:
            continue
        if a["job"]:
            runs += 1
            a["retry"] = runs > 1
        else:
            a["retry"] = a["failed"]
        if a["retry"]:
            a["phase"] = "recover"


# Readers whose output is the file's text: a search (grep, rg) or edit (sed) has a
# pattern operand and is not one.
_LOG_READERS = {"cat", "tail", "head", "less"}
_VALUE_OPTIONS = {"-n", "-c", "--lines", "--bytes"}


def _single_operand(words: list[str]) -> str | None:
    """A reader's one file operand, or None when it reads none or several files."""
    operands, skip = [], False
    for w in words[1:]:
        if skip:
            skip = False
        elif w in _VALUE_OPTIONS:
            skip = True
        elif not w.startswith("-"):
            operands.append(w)
    return operands[0] if len(operands) == 1 else None


def _words(command: str) -> list[str] | None:
    import shlex

    try:
        return shlex.split(command)
    except ValueError:
        return None


def _log_targets(command: str) -> set[str] | None:
    """Files the command's output went to (> path, >> path, tee path); None if unparsable."""
    words = _words(command)
    if words is None:
        return None
    out = set()
    for i, w in enumerate(words):
        if w in (">", ">>", "1>", "1>>") and i + 1 < len(words):
            out.add(words[i + 1])
        elif re.fullmatch(r"1?>>?[^&>].*", w):
            out.add(re.sub(r"^1?>>?", "", w))
        elif w == "tee":
            out.update(x for x in words[i + 1:i + 3] if not x.startswith("-"))
    return {p for p in out if p != "/dev/null"}


def _log_evidence(failed: dict, later: list[dict]) -> list[str]:
    """What later commands printed that can explain a failure: commands whose recorded
    result succeeded. When the failed command wrote to a log, only a single read of that
    exact path counts; anything less certain gives no evidence (the error stays its own)."""
    ok = [x for x in later if x["is_command"] and not (x["failed"] or x.get("status_failed") or x["job_failed"])]
    logs = _log_targets(failed["command"])
    if logs is None:
        return []
    if not logs:
        return [x["output"] for x in ok]
    out = []
    for x in ok:
        words = _words(x["command"])
        # Output attributable to one file: a single reader of exactly one log path.
        if words and words[0] in _LOG_READERS and not set("|;&<>") & set(x["command"]) \
                and _single_operand(words) in logs:
            out.append(x["output"])
    return out


_LOOP_PHASES = {"run and validate", "write", "install"}
_LOOP_WINDOW = 12  # commands; a "fix" further away is a new attempt, not this loop's end


def _loops(actions: list[dict]) -> list[dict]:
    """Recovery loops: a failed job run, write, install or result check, until
    the next command of the same kind succeeds (within a window), with what
    they cost. A failed probe while exploring is a counted retry, not a loop."""
    for a in actions:
        a["base_phase"] = phase_of(a["command"], a["output"], a["job"]) if a["is_command"] else a["phase"]
    loops, i = [], 0
    while i < len(actions):
        a = actions[i]
        if not ((a["failed"] or a["job_failed"]) and a["is_command"] and a["base_phase"] in _LOOP_PHASES):
            i += 1
            continue
        key = _key(a["command"], a["job"])
        window = [j for j in range(i + 1, len(actions)) if actions[j]["is_command"]][:_LOOP_WINDOW]
        end = next((j for j in window if _key(actions[j]["command"], actions[j]["job"]) == key
                    and not (actions[j]["failed"] or actions[j]["job_failed"])), None)
        last = end if end is not None else i
        span = actions[i:last + 1]
        stop = actions[last + 1]["t"] if last + 1 < len(actions) else span[-1]["t"]
        loops.append({
            "trigger": error_class(a["output"]),
            # Evidence only from later commands that succeeded: a failed lookup (a missing log)
            # prints its own error, not the job's.
            "error": _with_source(_last_error_line(a["output"], _log_evidence(a, span[1:])), a["command"], a["output"]),
            "command": _short(a["command"], 160),
            "phase": a["base_phase"],
            "fixed": end is not None,
            "after_skills": any(x["phase"] == "read skills" for x in actions[:i]),
            "commands": sum(x["is_command"] for x in span),
            "seconds": max(0.0, stop - a["t"]) if stop is not None and a["t"] is not None else 0.0,
            "tokens": sum(sum(x["tokens"].values()) for x in span),
        })
        i = last + 1
    return loops


# A tool's own message that a path it was given does not exist ("cat: x: No such file
# or directory", "ls: cannot access 'x': No such file or directory"; not "Permission denied"), not file text that mentions FileNotFoundError.
_MISSING_ARGUMENT = re.compile(r"^(<tool_use_error>)?[\w./-]+: .*No such file or directory|"
                               r"^(<tool_use_error>)?File does not exist", re.M)


def _retry_class(a: dict) -> str:
    """A counted retry's class. A failed read or search prints file text, so
    its output says what the files contain, not why the command failed:
    only a missing file is taken from it."""
    if a["job"]:
        return "job rerun"
    if a.get("base_phase", a["phase"]) in ("read skills", "explore"):
        return "missing file" if _MISSING_ARGUMENT.search(a["output"]) else "read or search failed"
    return error_class(a["output"])


def _retry_classes(actions: list[dict]) -> dict[str, int]:
    """What the counted retries were: a job rerun, or the error class of a failed command."""
    out: dict[str, int] = {}
    for a in actions:
        if a.get("retry"):
            name = _retry_class(a)
            out[name] = out.get(name, 0) + 1
    return out


_ENV_PREFIX = re.compile(r"^(?:env\s+)?(?:[A-Za-z_][A-Za-z0-9_]*=(?:'[^']*'|\"[^\"]*\"|\S*)\s+)+")


def _short(command: str, n: int) -> str:
    """A command on one line, without leading VAR=value settings, cut to n characters:
    the settings can fill the whole cut and hide what was run."""
    one = " ".join(command.split())
    return _ENV_PREFIX.sub("", one)[:n]


def _executable(segment: str) -> str:
    """The program a shell segment runs: past VAR=value settings and env/command/exec."""
    words = _ENV_PREFIX.sub("", " ".join(segment.split())).split()
    while words and words[0] in ("env", "command", "exec", "builtin"):
        words = words[1:]
    return words[0].rsplit("/", 1)[-1] if words else ""


def _missing_in_skills(command: str, output: str) -> bool:
    """Every missing-path diagnostic from a tool the command ran ("cat: <path>: No such
    file or directory", not printed file text) names a path under skills/."""
    tools = {t for seg in re.split(r"[;&|\n]+", command) if (t := _executable(seg))}
    paths = []
    for line in output.splitlines():
        head, _, rest = line.partition(": ")
        if head in tools and "No such file or directory" in rest:
            paths.append(rest.split("No such file or directory")[0])
    return bool(paths) and all("skills/" in p for p in paths)


def _with_source(error: str, command: str, output: str) -> str:
    """A bare exception name (a plain assert in a heredoc script) with the failing source
    line, when the command has exactly one heredoc and the traceback names its line."""
    from skill_uplift.analysis.harness.reports._events import _python_heredoc_lines, _stdin_traceback_line

    if not error or not re.fullmatch(r"[\w.]*(Error|Exception)", error.strip()):
        return error
    n, lines = _stdin_traceback_line(output), _python_heredoc_lines(command)
    return f"{error.strip()} at line {n}: {lines[n - 1].strip()}"[:200] if n and 0 < n <= len(lines) else error


def _retries(actions: list[dict]) -> list[dict]:
    """Each counted retry with its phase, class, command and error line, so a
    retry outside a recovery loop can still be traced to what failed."""
    out = []
    for a in actions:
        if a.get("retry"):
            kind = _retry_class(a)
            # Only a failed command has an error line: a successful rerun counts as a retry but
            # did not fail, and a failed read prints file text, no line of which is its error.
            failed = a.get("failed") or a.get("job_failed")
            error = _last_error_line(a["output"])[:200] if failed and kind != "read or search failed" else ""
            error = _with_source(error, a["command"], a["output"])
            phase = a.get("base_phase", a["phase"])
            if phase == "read skills" and kind == "missing file" and not _missing_in_skills(a["command"], a["output"]):
                phase = "explore"  # a skills command that failed on another path (a data folder) is a lookup
            out.append({"phase": phase, "class": kind,
                        "command": _short(a["command"], 200), "error": error})
    return out


def _seconds(actions: list[dict], i: int) -> float:
    """An action's wall time: until the next action starts."""
    a = actions[i]
    nxt = next((x["t"] for x in actions[i + 1:] if x["t"] is not None), None)
    return max(0.0, nxt - a["t"]) if nxt is not None and a["t"] is not None else 0.0


def _stopped_waits(actions: list[dict]) -> list[dict]:
    """Waits the agent's tool cut off or refused (not failures): what they cost."""
    from skill_uplift.analysis.harness.sdks.nvflare import _logic

    return [{"command": _short(a["command"], 160), "seconds": round(_seconds(actions, i), 1),
             "tokens": sum(a["tokens"].values())}
            for i, a in enumerate(actions)
            if a["is_command"] and _logic.is_stopped_wait({"command": a["command"], "output": a["output"]})]


# A wait names the job by its invocation (python job.py, nvflare simulator), not
# by any mention of nvflare: nvflare-install.log is an install's log.
_JOB_NAMED = re.compile(r"\bpython[\d.]*\s+(-\S+\s+)*(\S*/)?job\.py\b|\bnvflare\s+simulator\b")


def _simulator_seconds(actions: list[dict]) -> float:
    """Time in job runs and in waits for them, first run and reruns alike. A wait
    counts when it names the job's invocation, or while a job run is the latest work it can
    be waiting on (after an install, say, it waits for the install)."""
    from skill_uplift.analysis.harness.sdks.nvflare import _logic

    total, after_job = 0.0, False
    for i, a in enumerate(actions):
        if not a["is_command"]:
            continue
        if a["job"]:
            total += _seconds(actions, i)
            after_job = True
        elif _logic._wait_only(a["command"]):
            # Tied to a simulator run: one came before it, or the wait names the job itself
            # (a job started inside a longer command is not flagged as a job run).
            total += _seconds(actions, i) if after_job or _JOB_NAMED.search(a["command"]) else 0.0
        elif phase_of(a["command"], a["output"]) in ("install", "write"):
            after_job = False  # new work started: a later wait is for it
    return round(total, 1)


def _missing_skill_files(actions: list[dict]) -> list[str]:
    """Skill files the agent tried to read that do not exist: the skill points
    at a file it does not ship."""
    missing = []
    for a in actions:
        if a["is_command"] and _SKILLS.search(a["command"]):
            for m in re.finditer(r"(/\S*skills/\S+?): No such file or directory", a["output"]):
                missing.append(m.group(1))
    return sorted(set(missing))


_EXCEPTION = re.compile(r"\b\w+(?:Error|Exception)\b")
_ERROR_CHARS = 300


_SOURCE_LINE = re.compile(r'^(raise\b|File "|Traceback\b|\^+$|~+$)')


def _last_error_line(output: str, later: list[str] | None = None) -> str:
    """The last error line, or a fuller report of the same error: a line that
    repeats its message and adds detail (a config path, the bad value), from
    this output or what the recovery's later commands printed (e.g. a log the
    agent read after the failure). Source lines (raise ..., File "...") and
    lines that do not repeat the message, such as a generic wrapper, never
    replace it. Clipped around the message."""
    lines = [x.strip() for x in (output or "").splitlines() if x.strip()]
    extra = [x.strip() for o in later or [] for x in (o or "").splitlines() if x.strip()]
    pattern = r"Error|ERROR|error:|Exception|not found|No such|Killed"
    # No error in the command's own output (the job wrote to a log): take it from the log the
    # recovery read next.
    last = next((x for x in reversed(lines) if re.search(pattern, x)),
                next((x for x in extra if re.search(pattern, x)), lines[-1] if lines else ""))
    name = _EXCEPTION.search(last)
    if not name:
        return last[:_ERROR_CHARS]
    message = last[name.end():].lstrip(":' ").strip()[:40]
    fuller = [x for x in lines + extra
              if message and message in x and name.group(0) in x and len(x) > len(last) and not _SOURCE_LINE.match(x)]
    chosen = max(fuller, key=len) if fuller else last
    start = max(0, chosen.find(name.group(0)) - _ERROR_CHARS // 2)
    return chosen[start:start + _ERROR_CHARS]


def _phase_totals(actions: list[dict]) -> dict:
    out = {p: {"seconds": 0.0, "tokens": 0, "new_tokens": 0, "cached_tokens": 0, "output_tokens": 0,
               "commands": 0, "retries": 0} for p in PHASES}
    for i, a in enumerate(actions):
        nxt = actions[i + 1]["t"] if i + 1 < len(actions) else None
        o = out[a["phase"]]
        if a["t"] is not None and nxt is not None:
            o["seconds"] += max(0.0, nxt - a["t"])
        o["new_tokens"] += a["tokens"]["new"]
        o["cached_tokens"] += a["tokens"]["cached"]
        o["output_tokens"] += a["tokens"]["output"]
        o["tokens"] += sum(a["tokens"].values())
        o["commands"] += a["is_command"]
        o["retries"] += a.get("retry", False)
    return out


def _skill_text(actions: list[dict]) -> int:
    """Estimated tokens of the skill text the agent read (chars/4 of read outputs),
    from unambiguous skill reads only: a command that also reads project files
    would count their text as skill text."""
    return sum(len(a["output"]) // CHARS_PER_TOKEN for a in actions
               if a["phase"] == "read skills" and a["is_command"] and _only_skill_read(a["command"]))


_SKILL_READERS = {"cat", "sed", "head", "tail", "nl", "less", "more"}


def _only_skill_read(command: str) -> bool:
    """One reader (cat, sed, ...) whose every file argument is under a skills folder."""
    if re.search(r"[;&|<>`$\n]", command):
        return False
    words = command.split()
    if not words or words[0] not in _SKILL_READERS:
        return False
    # Every other argument is a file, except a sed line range such as 1,80p.
    files = [w for w in words[1:] if not w.startswith("-") and not re.fullmatch(r"['\"]?[\d,$]+p['\"]?", w)]
    return bool(files) and all("skills/" in w.strip("'\"") for w in files)


def _carry(actions: list[dict]) -> int:
    """Estimated tokens of skill text sent again with later turns: each turn
    after a skill read re-sends what was read so far (as cached input at best),
    capped by that turn's input."""
    loaded, carried = 0, 0
    for a in actions:
        turn_input = a["tokens"]["new"] + a["tokens"]["cached"]
        if loaded and turn_input:
            carried += min(loaded, turn_input)
        if a["phase"] == "read skills" and a["is_command"] and _only_skill_read(a["command"]):
            loaded += len(a["output"]) // CHARS_PER_TOKEN
    return carried


# --- arms -------------------------------------------------------------------
def _records(run_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    found: dict[str, list[tuple[str, Path]]] = {arm: [] for arm in ARMS}
    root = run_dir / "bench" / "records"
    for source in sorted(root.glob("**/harbor_source.json")):
        arm = source.parent.name.split("=", 1)[-1]
        if arm not in found:
            continue
        try:
            trial = Path(json.loads(source.read_text())["trial_dir"]).name
        except (OSError, ValueError, KeyError, TypeError):
            trial = source.parent.parent.name
        found[arm].append((trial, source.parent))
    return found


def _measured(run_dir: Path) -> dict:
    """The summary's own time and tokens per arm (mean per trial), so the
    breakdown can say how much of a difference its phases account for."""
    try:
        from skill_uplift.loaders.harbor import load_run
        from skill_uplift.report import summarize

        s = summarize(load_run(run_dir))
    except Exception:  # noqa: BLE001 - the breakdown still stands without it
        return {}
    out = {}
    for arm, key in (("without_skills", "baseline"), ("with_skills", "with_skills")):
        a = s.get(key) or {}
        if not a.get("trials"):
            continue
        tokens = None
        if a.get("input_tokens") is not None or a.get("output_tokens") is not None:
            tokens = (a.get("input_tokens") or 0) + (a.get("output_tokens") or 0)
        out[arm] = {"seconds": a.get("agent_seconds"), "tokens": tokens}
    return out


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def analyze(run_dir: Path) -> dict | None:
    """The phase breakdown of every trial and the comparison of the arms."""
    trials: dict[str, list[dict]] = {arm: [] for arm in ARMS}
    missing = []  # trials with no breakdown (no events): the arms would compare unequal sets
    for arm, items in _records(run_dir).items():
        for name, record in items:
            found = trial_breakdown(record)
            if found is not None:
                trials[arm].append({"trial": name, **found})
            else:
                missing.append(name)
    if not trials["without_skills"] or not trials["with_skills"]:
        return None
    arms = {}
    for arm, ts in trials.items():
        arms[arm] = {
            "trials": len(ts),
            "phases": {p: {k: round(_mean([t["phases"][p][k] for t in ts]), 2) for k in ts[0]["phases"][p]}
                       for p in PHASES},
            "carry_tokens": round(_mean([t["carry_tokens"] for t in ts])),
            "skill_text_tokens": round(_mean([t["skill_text_tokens"] for t in ts])),
            "retry_classes": {c: round(_mean([t["retry_classes"].get(c, 0) for t in ts]), 2)
                              for c in sorted({c for t in ts for c in t["retry_classes"]})},
            "simulator_seconds": round(_mean([t.get("simulator_seconds", 0) for t in ts]), 1),
            "wait_stopped": {k: round(_mean([sum(w[k] for w in t.get("waits", [])) for t in ts]), 1)
                             for k in ("seconds", "tokens")},
            # The highest share of command tool calls the harness could not read in any trial
            # (skill_uplift/measurable.py); rounded for display only.
            "unreadable": round(max([t["unreadable"] for t in ts if t.get("unreadable") is not None] or [0.0]), 2),
        }
        totals = {k: round(sum(arms[arm]["phases"][p][k] for p in PHASES), 2)
                  for k in ("seconds", "tokens", "commands", "retries")}
        arms[arm]["totals"] = totals
    measured = _measured(run_dir)
    for arm in ARMS:
        arms[arm]["measured"] = measured.get(arm)
    data = {"schema": SCHEMA, "phases": list(PHASES), "arms": arms,
            "loops": {arm: [{"trial": t["trial"], **lp} for t in ts for lp in t["loops"]] for arm, ts in trials.items()},
            # Failed lookups of skill files; "reference" is where a skill names the path (None: the agent guessed).
            "missing_skill_files": {f: {"trials": sorted(t["trial"] for t in trials["with_skills"]
                                                         if f in t["missing_skill_files"]),
                                        "reference": _skill_reference(run_dir, f)}
                                    for f in sorted({f for t in trials["with_skills"] for f in t["missing_skill_files"]})},
            "trials": {arm: [{"trial": t["trial"], "phases": t["phases"], "skills_opened": t["skills_opened"],
                              "retries": t.get("retries", []), "waits": t.get("waits", []),
                              "simulator_seconds": t.get("simulator_seconds", 0),
                              "unreadable": t.get("unreadable")}
                             for t in ts]
                       for arm, ts in trials.items()}}
    from skill_uplift import measurable

    # Decided per trial on the unrounded share, as scoring does: one unreadable trial in
    # either arm makes the run's process comparison unmeasurable.
    data["measurable"] = not missing and all(measurable.readable(t.get("unreadable"))
                                             for ts in trials.values() for t in ts)
    if missing:
        data["unmeasured_trials"] = sorted(missing)
    data["why"] = explain(data)
    data["suggestions"] = suggest(data, run_dir)
    return data


_MEASURES = (("commands", "commands", "{:+.1f}"), ("seconds", "time", "{:+.0f}s"),
             ("tokens", "tokens", "{:+,.0f}"), ("retries", "retries", "{:+.1f}"))


def explain(data: dict) -> list[dict]:
    """For each measure the arms differ on: the difference and the phases behind it."""
    b, s = data["arms"]["without_skills"], data["arms"]["with_skills"]
    out = []
    readable = data.get("measurable", True)
    for key, label, fmt in _MEASURES:
        if not readable and key not in ("seconds", "tokens"):
            continue  # commands and retries were not read: no difference to explain
        phase_delta = s["totals"][key] - b["totals"][key]
        mb, ms = (b.get("measured") or {}).get(key), (s.get("measured") or {}).get(key)
        # Time and tokens: the summary's measured difference is the headline; the
        # phases cover only the tool actions, so say what they leave out.
        measured = mb is not None and ms is not None and key in ("seconds", "tokens")
        delta = ms - mb if measured else phase_delta
        # Only what got worse with skills is explained: more time, tokens, commands or retries.
        if delta <= 0 or (key == "seconds" and delta < 1):
            continue
        parts = sorted(((s["phases"][p][key] - b["phases"][p][key], p) for p in PHASES),
                       key=lambda x: -abs(x[0]))
        drivers = [{"phase": p, "delta": round(d, 2)} for d, p in parts if abs(d) >= _threshold(key, delta)][:4]
        if not readable:
            drivers = []  # phases come from the commands, which were not read
        if key == "retries":  # say what the retries were, not just that they are the recover phase
            names = set(b["retry_classes"]) | set(s["retry_classes"])
            diffs = sorted(((s["retry_classes"].get(c, 0) - b["retry_classes"].get(c, 0), c) for c in names),
                           key=lambda x: -abs(x[0]))
            drivers = [{"phase": c, "delta": round(d, 2)} for d, c in diffs if abs(d) >= 0.3][:4]
        item = {"measure": label, "baseline": mb if measured else b["totals"][key],
                "with_skills": ms if measured else s["totals"][key],
                "delta": round(delta, 2), "text": fmt.format(delta), "drivers": drivers}
        if not readable and not measured:
            continue
        if measured and readable:
            item["phases_delta"] = round(phase_delta, 2)
            item["unattributed"] = round(delta - phase_delta, 2)
        out.append(item)
    if readable and s["carry_tokens"] and any(x["measure"] == "tokens" for x in out):
        out.append({"measure": "skill text carried", "baseline": 0, "with_skills": s["carry_tokens"],
                    "delta": s["carry_tokens"], "text": f"~{s['carry_tokens']:,.0f} tokens", "drivers": []})
    return out


def _threshold(key: str, delta: float) -> float:
    return {"seconds": 5, "tokens": 20_000, "commands": 0.5, "retries": 0.3}[key]


def _fmt_delta(key: str, value: float) -> str:
    if key == "seconds":
        return f"{value:+.0f}s"
    if key == "tokens":
        return f"{value / 1000:+,.0f}k"
    return f"{value:+.1f}"


def why_lines(data: dict) -> list[str]:
    """One sentence per measure: the difference and the phases behind it."""
    keys = {label: key for key, label, _ in _MEASURES}
    lines = []
    for item in data.get("why") or []:
        key = keys.get(item["measure"])
        if key is None:
            lines.append(f"With skills, about {item['with_skills']:,.0f} tokens per trial were skill text sent "
                         "again with later turns (estimated).")
            continue
        drivers = ", ".join(f"{_fmt_delta(key, d['delta'])} {d['phase']}" for d in item["drivers"])
        if "unattributed" in item:
            line = (f"{item['measure'].capitalize()} {_fmt_delta(key, item['delta'])} per trial with skills "
                    f"(measured); the phases account for {_fmt_delta(key, item['phases_delta'])}"
                    + (f" ({drivers})" if drivers else "")
                    + f", and {_fmt_delta(key, item['unattributed'])} is outside the tool actions "
                    "(before the first, after the last) and not broken down")
        else:
            line = (f"{item['measure'].capitalize()} {_fmt_delta(key, item['delta'])} per trial with skills"
                    + (f": {drivers}" if drivers else ""))
        lines.append(line)
    return lines


# --- suggested fixes ---------------------------------------------------------
def suggest(data: dict, run_dir: Path | None = None) -> list[dict]:
    """Rule-based fixes for what the breakdown found, each with its evidence
    and target (skill, sdk, task, harness). No model."""
    if not data.get("measurable", True):
        # Every rule below reads the agent's commands, which the harness could not read.
        return _gate_suggestions(run_dir) if run_dir is not None else []
    b, s = data["arms"]["without_skills"], data["arms"]["with_skills"]
    loops_b, loops_s = data["loops"]["without_skills"], data["loops"]["with_skills"]
    n_b, n_s = b["trials"], s["trials"]
    out: list[dict] = []
    triggers = sorted({lp["trigger"] for lp in loops_s})
    for trig in triggers:
        mine = [lp for lp in loops_s if lp["trigger"] == trig]
        trials_s = sorted({lp["trial"] for lp in mine})
        trials_b = sorted({lp["trial"] for lp in loops_b if lp["trigger"] == trig})
        cost = f"{sum(lp['commands'] for lp in mine) / n_s:.1f} commands and {sum(lp['seconds'] for lp in mine) / n_s:.0f}s per trial"
        example = mine[0]
        evidence = [f"{lp['trial']}: `{' '.join(lp['command'].split())[:80]}`" + (f" -> {lp['error']}" if lp["error"] else "")
                    for lp in mine[:2]]
        if len(trials_s) * 2 < n_s:
            continue  # one trial's loop is not a pattern
        if len(trials_b) * 2 >= n_b:
            out.append({"target": "task", "title": f"{trig}: also in the baseline",
                        "action": "Check the task's starting project and image before changing the skills.",
                        "text": f"Both arms hit '{trig}' ({len(trials_s)}/{n_s} with skills, {len(trials_b)}/{n_b} "
                                "baseline): likely the task or its environment, not the skills.",
                        "evidence": evidence})
        elif all(lp["after_skills"] for lp in mine):
            out.append({"target": "skill", "title": f"{trig} after following the skills",
                        "action": "Fix or clarify the skill step the agents followed before the error.",
                        "text": f"{len(trials_s)}/{n_s} with-skills trials hit '{trig}' after reading the skills "
                                f"({cost}); check the step they followed (e.g. `{example['command'][:60]}`).",
                        "evidence": evidence})
    for path, found in (data.get("missing_skill_files") or {}).items():
        names, ref = found["trials"], found["reference"]
        if ref is None:
            continue  # the agent guessed the path; markdown lists it as a failed lookup
        out.insert(0, {"target": "skill", "title": "a skill points at a file it does not ship",
                       "action": f"Add `{_skill_relative(path)[1]}` to the skill or fix the reference at {ref}.",
                       "text": f"`{path}` does not exist, but {ref} refers to it and {len(names)}/{n_s} with-skills "
                               "trials tried to read it; add the file to the skill or fix the reference.",
                       "evidence": [f"{ref} refers to `{_skill_relative(path)[1]}`"]
                                   + [f"{n}: No such file or directory" for n in names[:3]]})
    d_run = s["phases"]["run and validate"]["commands"] - b["phases"]["run and validate"]["commands"]
    worse = {x["measure"] for x in data.get("why") or []}
    if d_run >= 5 and "commands" in worse:
        out.append({"target": "skill", "title": "validation adds commands", "note": True,
                    "action": "Consider one combined validation step in the skill (a tradeoff, not a defect).",
                    "text": f"Run and validate adds {d_run:.1f} commands per trial with skills; if the skill asks "
                            "for several separate checks, one combined check would cut commands (a tradeoff, not "
                            "a defect).",
                    "evidence": [f"run and validate: {b['phases']['run and validate']['commands']:.1f} -> "
                                 f"{s['phases']['run and validate']['commands']:.1f} commands"]})
    total_s = (s.get("measured") or {}).get("tokens") or s["totals"]["tokens"] or 1
    skill_tokens = s.get("skill_text_tokens", 0) + s["carry_tokens"]
    skill_share = skill_tokens / total_s
    if skill_share >= 0.25 and "tokens" in worse:
        out.append({"target": "skill", "title": "skill text is a large share of tokens", "note": True,
                    "action": "Shorten SKILL.md and move details to references read on demand.",
                    "text": f"The skill text read, and sent again with later turns, is about {skill_share:.0%} of "
                            "with-skills tokens (estimated); shorter SKILL.md files, with details in references "
                            "read on demand, would cut it.",
                    "evidence": [f"skill text read ~{s.get('skill_text_tokens', 0):,.0f} tokens, carried "
                                 f"~{s['carry_tokens']:,.0f} (estimated, chars/4), of {total_s:,.0f}"]})
    if (s["phases"]["explore"]["commands"] >= b["phases"]["explore"]["commands"] and s["phases"]["read skills"]["commands"]
            and "commands" in worse):
        out.append({"target": "skill", "title": "skills did not shorten exploration",
                    "action": "Say in the skill where the entry points, APIs and data are.",
                    "text": "With skills the agent explored as much as without; the skills may not say where to "
                            "find what the task needs (entry points, APIs, data).",
                    "evidence": [f"explore: {b['phases']['explore']['commands']:.1f} -> "
                                 f"{s['phases']['explore']['commands']:.1f} commands"]})
    if s["phases"]["install"]["commands"] > b["phases"]["install"]["commands"] + 0.5 and "commands" in worse:
        out.append({"target": "skill", "title": "skills lead to installs",
                    "action": "Check the skills' dependency steps against what the task image already has.",
                    "text": "The with-skills arm installs packages the baseline did not; check the skills' "
                            "dependency steps against what the task image already has.",
                    "evidence": [f"install: {b['phases']['install']['commands']:.1f} -> "
                                 f"{s['phases']['install']['commands']:.1f} commands"]})
    if run_dir is not None:
        out += _gate_suggestions(run_dir)
    return out


def _skill_relative(path: str) -> tuple[str, str]:
    """(skill name, path inside the skill) of a path under a skills folder."""
    tail = path.rsplit("/skills/", 1)[-1]
    name, _, rel = tail.partition("/")
    return name, rel


def _skill_reference(run_dir: Path | None, path: str) -> str | None:
    """Where the run's own copy of the skills refers to a missing path (file:line),
    or None: then the agent guessed the path and no skill change follows."""
    name, rel = _skill_relative(path)
    if run_dir is None or not rel:
        return None
    root = run_dir / "skills"
    skill = root / name  # only the skill whose folder the agent read: another skill's file does not count
    if not name or root.is_symlink() or skill.is_symlink() or not skill.is_dir():
        return None
    if (skill / rel).exists():
        return None  # the skill ships it: the agent read it from the wrong place
    want = os.path.normpath(rel)
    for f in sorted(skill.rglob("*")):
        if f.is_symlink() or not f.is_file() or f.stat().st_size > 1_000_000:
            continue
        try:
            text = f.read_text(errors="replace")
        except OSError:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if _cites(line, want, skill, f.parent):
                return f"{f.relative_to(root)}:{n}"
    return None


def _cites(line: str, want: str, skill: Path, here: Path) -> bool:
    """Whether a line cites the exact path, written from the skill folder or
    relative to the citing file (./assets/job.py, ../assets/job.py)."""
    for token in re.findall(r"[\w./-]+", line):
        token = token.rstrip(".")  # a sentence end, not part of the path
        if not token or os.path.basename(token) != os.path.basename(want):
            continue
        for base in (skill, here):
            if os.path.relpath(os.path.normpath(base / token), skill) == want:
                return True
    return False


# Findings that say the scanner could not finish a file: the ones a scanner limit explains.
_INCOMPLETE_ANALYSIS = re.compile(r"\bAE\d+\b|analysis-evasion|incomplete .*analysis", re.I)


def _gate_suggestions(run_dir: Path) -> list[dict]:
    """The skill gates' own fix suggestions for critical and high findings."""
    from skill_uplift import skill_gates

    data = skill_gates.load(run_dir) or {}
    out = []
    for skill in data.get("skills") or []:
        for f in skill.get("top_findings") or []:
            if f.get("severity") in ("critical", "high") and f.get("suggestion"):
                where = f"{f['file']}:{f['line']}" if f.get("line") else f.get("file", "")
                # A known scanner limit explains the finding better than the scanner's own text.
                # A scanner limit explains only an incomplete-analysis finding on a path the note
                # names; any other finding (a secret in the same file, say) keeps its own fix.
                paths = re.findall(r"[\w./-]+\.\w+", f"{f.get('message') or ''} {f['suggestion']}")
                incomplete = _INCOMPLETE_ANALYSIS.search(f"{f.get('check', '')} {f.get('message') or ''}")
                notes = [n for n in skill.get("scanner_notes") or [] if incomplete and any(x in n for x in paths)]
                text = "; ".join(notes) or skill_gates.short_suggestion(f["suggestion"])
                out.append({"target": "skill", "title": f"{skill['name']}: {f['check']}",
                            "action": text, "text": text,
                            "evidence": [f"{f['severity']} {f.get('area', '')} finding at {where} (SkillEvaluator Tier-1)"]})
    return out


# --- run entry points --------------------------------------------------------
def write(run_dir: Path) -> Path | None:
    """Write RUN/why.json; None when the run has no engine records for both arms."""
    data = analyze(run_dir)
    out = run_dir / RESULT_FILE
    if data is None:
        # No breakdown now: an earlier why.json would describe records that are gone.
        if out.is_file() and not out.is_symlink():
            out.unlink()
        return None
    if out.is_symlink():
        raise SystemExit(f"Refusing to write {out}: it is a link")
    from skill_uplift.runlock import write_report_file

    # Exclusive temp file, never through a link, replaced atomically.
    write_report_file(out, json.dumps(data, indent=2) + "\n")
    return out


def load(run_dir: Path) -> dict | None:
    path = run_dir / RESULT_FILE
    if path.is_symlink() or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("schema") == SCHEMA else None


def markdown(data: dict | None) -> list[str]:
    """The Why section of report.md."""
    lines = ["", "## Why the arms differ", ""]
    if not data:
        return lines + ["Not available for this run (no engine records for both arms)."]
    b, s = data["arms"]["without_skills"], data["arms"]["with_skills"]
    if data.get("measurable") is False:
        from skill_uplift import measurable

        share = max(b.get("unreadable") or 0, s.get("unreadable") or 0)
        lines += [f"Not measured: in at least one trial {measurable.note(share)}. Pass, outcome, time and "
                  "tokens are measured; the measured time and token differences follow.", ""]
        lines += [f"- {x}" for x in why_lines(data)] or ["- With skills, time and tokens were no worse than "
                                                         "the baseline."]
        return lines + _suggestion_lines(data)
    lines += [
        "Every agent action of every trial is put in one phase; means per trial, "
        f"{b['trials']} baseline and {s['trials']} with-skills trials. Commands and retries are the summary's own "
        "counts; time is until the next action; tokens are the turn that issued the action, so the phases "
        "cover only the tool actions (the measured totals also include the time and tokens before the first "
        "and after the last). "
        "Only measures that got worse with skills are explained. Reported, never scored (docs/design.md, \"Why an arm differs\").",
        "",
    ]
    lines += [f"- {x}" for x in why_lines(data)] or ["- With skills, time, tokens, commands and retries were no worse than the baseline: nothing to explain."]
    lines += ["", "| Phase | Commands (baseline) | Commands (skills) | Time (baseline) | Time (skills) | "
                  "Tokens (baseline) | Tokens (skills) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for p in PHASES:
        pb, ps = b["phases"][p], s["phases"][p]
        if not any((pb["commands"], ps["commands"], pb["tokens"], ps["tokens"])):
            continue
        lines.append(f"| {p} | {pb['commands']:.1f} | {ps['commands']:.1f} | {pb['seconds']:.0f}s | {ps['seconds']:.0f}s "
                     f"| {pb['tokens'] / 1000:,.0f}k | {ps['tokens'] / 1000:,.0f}k |")
    loops = [lp for arm in ARMS for lp in data["loops"][arm]]
    if loops:
        lines += ["", "Recovery loops (a failed job run, write, install or result check, until the same kind of "
                  "command succeeds):", ""]
        for arm, label in (("without_skills", "baseline"), ("with_skills", "with skills")):
            for lp in data["loops"][arm][:6]:
                fixed = "fixed" if lp["fixed"] else "not fixed"
                skills = ", after reading the skills" if lp["after_skills"] else ""
                cmd = " ".join(lp["command"].split())[:80]
                lines.append(f"- {label}, {lp['trial']}: {lp['trigger']} in {lp['phase']} ({fixed}{skills}; "
                             f"{lp['commands']} commands, {lp['seconds']:.0f}s): `{cmd}`"
                             + (f" -> {lp['error']}" if lp.get("error") else ""))
    guessed = {p: f for p, f in (data.get("missing_skill_files") or {}).items() if f["reference"] is None}
    if guessed:
        lines += ["", "Failed skill-file lookups (no skill refers to these paths, so they are the agent's guesses, "
                  "not skill defects):", ""]
        lines += [f"- `{p}` ({len(f['trials'])}/{s['trials']} with-skills trials)" for p, f in guessed.items()]
    return lines + _suggestion_lines(data)


def _suggestion_lines(data: dict) -> list[str]:
    lines = ["", "### Suggested fixes", ""]
    if not data.get("suggestions"):
        lines.append("None from the rules.")
    for item in data.get("suggestions") or []:
        lines.append(f"- **[{item['target']}] {item['title']}.** {item['text']}"
                     + (f" **Fix:** {item['action']}" if item.get("action") else ""))
        lines += [f"  - {e}" for e in item.get("evidence") or []]
    return lines


def summary_line(data: dict | None) -> str:
    """One line for the sweep summary: the commands and time differences with their main phases."""
    if not data:
        return ""
    parts = []
    for item in data.get("why") or []:
        if item["measure"] in ("commands", "time") and item["drivers"]:
            key = "commands" if item["measure"] == "commands" else "seconds"
            top = ", ".join(f"{_fmt_delta(key, d['delta'])} {d['phase']}" for d in item["drivers"][:2])
            parts.append(f"{item['measure']} {_fmt_delta(key, item['delta'])} ({top})")
    return "; ".join(parts)
