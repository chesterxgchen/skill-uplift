"""Blind agent review of the code each trial created (docs/design.md, "Graded scores").

All trials of a run go to one reviewer session, shuffled and renamed S1..Sn so
the reviewer never sees the arm, the transcript or the skills. The reviewer
scores each solution 0-1 on a fixed rubric, citing file:line, and the result is
saved as RUN_DIR/code_review.json, which scoring.py reads for the code-quality
part. It never changes a gate or the outcome score.
"""

from __future__ import annotations

import json
import random
import re
import subprocess
import tempfile
from pathlib import Path

from skill_uplift.adapters.bench import _unlinked_path
from skill_uplift.loaders.harbor import load_run, read_bytes_no_follow
from skill_uplift.runlock import run_lock, write_report_file
from skill_uplift.scoring import CODE_REVIEW_FILE, code_metrics, created_files, required_bases

RUBRIC = ("framework_fit", "simplicity", "readability", "correctness_risks")
REVIEWERS = {
    # Fixed reviewer command; the model is part of the scoring version. The
    # prompt (task prompt plus the trials' code, which is untrusted) goes only to
    # the named provider. Claude runs from an empty temporary folder with no
    # tools, no MCP servers, no host settings, skills or commands, and no saved
    # session, so trial content in the prompt cannot reach host files.
    # Codex is not offered: it has no mode without tools or host file reads.
    "claude": [
        "claude", "-p", "--model", "claude-opus-5-5", "--tools", "", "--strict-mcp-config",
        "--setting-sources", "", "--disable-slash-commands", "--no-session-persistence",
    ],
}
REVIEW_VERSION = "review-2"
MAX_FILE_CHARS = 20_000
MAX_PROMPT_BYTES = 200_000
MAX_SOLUTION_CHARS = 120_000  # per trial; files past it are listed, not shown
PROMPT = """You review code written by different solvers for the same task. The solvers are
anonymous (S1, S2, ...) and listed in random order. Compare them against each other.

Score every solution from 0 to 1 on each criterion:
- framework_fit: uses the SDK's built-in components and recipes where they exist,
  instead of re-implementing controllers, executors or aggregators. Custom code
  the task prompt asks for (for example a custom aggregator) is intended: never
  lower any score for writing it, only judge how well it is written.
- simplicity: no code, files or configuration the task does not need.
- readability: clear names and structure; easy for a maintainer to follow.
- correctness_risks: 1 when no risk is visible; lower for swallowed exceptions,
  hardcoded paths, silent fallbacks, or logic that only works for this data.

Every score below 1 must cite at least one file:line. Judge only the code shown.
Reply with JSON only, no prose, in this shape:
{"S1": {"framework_fit": {"score": 0.0, "cite": "file:line", "why": "..."}, ...,
        "summary": "one sentence"}, ...}

TASK PROMPT:
<<<
{task}
>>>

SOLUTIONS:
{solutions}
"""


def _solution(label: str, files: list[tuple[str, str]], metrics: dict) -> str:
    """One solution's checked file contents (from created_files), never re-read from disk."""
    parts = [f"=== {label} ===", f"metrics: {json.dumps(metrics)}"]
    budget, omitted = MAX_SOLUTION_CHARS, []
    for rel, text in files:
        text = text[:MAX_FILE_CHARS]
        if len(text) > budget:
            omitted.append(rel)
            continue
        budget -= len(text)
        numbered = "\n".join(f"{i:4d} {line}" for i, line in enumerate(text.splitlines(), 1))
        parts.append(f"--- {rel} ---\n{numbered}")
    if omitted:
        parts.append("(also created, not shown for length: " + ", ".join(omitted) + ")")
    return "\n".join(parts)


def _task_prompt(run_dir: Path) -> str:
    """The task prompt, read link-safe and bounded: no link in any component
    (bench.py's _unlinked_path) and no link, FIFO or oversized file at the leaf."""
    task = run_dir / "task"
    names = sorted(p.name for p in task.iterdir() if not p.is_symlink() and p.is_dir()) if task.is_dir() and not task.is_symlink() else []
    for rel in ["task/instruction.md", *(f"task/{name}/instruction.md" for name in names)]:
        path = _unlinked_path(run_dir, rel)
        content = read_bytes_no_follow(path, MAX_PROMPT_BYTES) if path else None
        if content is not None:
            return content.decode("utf-8", errors="replace")
    return "(task prompt unavailable)"


def parse_reply(text: str) -> dict:
    """The JSON object in the reviewer's reply (it may be wrapped in a code fence)."""
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("reviewer reply has no JSON object")
    return json.loads(match.group(0))


def score_solution(review: dict) -> float | None:
    values = []
    for key in RUBRIC:
        item = review.get(key)
        value = item.get("score") if isinstance(item, dict) else item
        if not isinstance(value, (int, float)):
            return None
        values.append(min(1.0, max(0.0, float(value))))
    return round(sum(values) / len(values), 3)


def review_run(run_dir: Path, reviewer: str, seed: int | None = None) -> Path:
    checked = {t.trial: (t, created_files(t)) for t in load_run(run_dir)}
    trials = [t for t, files in checked.values() if files]
    if not trials:
        raise SystemExit(f"No trial in {run_dir} created code to review")
    seed = random.randrange(1 << 30) if seed is None else seed
    order = list(trials)
    random.Random(seed).shuffle(order)
    labels = {t.trial: f"S{i}" for i, t in enumerate(order, 1)}
    solutions = []
    for t in order:
        files = checked[t.trial][1]
        solutions.append(_solution(labels[t.trial], files, code_metrics(files, required_bases(t))))
    prompt = PROMPT.replace("{task}", _task_prompt(run_dir)).replace("{solutions}", "\n\n".join(solutions))
    command = REVIEWERS[reviewer]
    with tempfile.TemporaryDirectory(prefix="skill-uplift-review-") as empty:
        done = subprocess.run(command, input=prompt, capture_output=True, text=True, timeout=1800, cwd=empty)
    if done.returncode != 0:
        detail = (done.stderr.strip() or done.stdout.strip())[-2000:]
        raise SystemExit(f"Reviewer {reviewer} failed ({done.returncode}): {detail}")
    reply = parse_reply(done.stdout)
    result = {
        "review_version": REVIEW_VERSION,
        "reviewer": f"{reviewer} ({' '.join(command[:4])})",
        "rubric": list(RUBRIC),
        "seed": seed,
        "trials": {},
    }
    for t in order:
        review = reply.get(labels[t.trial], {})
        result["trials"][t.trial] = {
            "label": labels[t.trial],
            "score": score_solution(review),
            "summary": review.get("summary", ""),
            "rubric": {k: review.get(k) for k in RUBRIC},
        }
    out = run_dir / CODE_REVIEW_FILE
    # Under the run lock, never through a link, replaced atomically.
    with run_lock(run_dir, "writing the code review"):
        write_report_file(out, json.dumps(result, indent=2) + "\n")
    return out
