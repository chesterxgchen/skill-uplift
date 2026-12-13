"""Graded outcome and overall scores (docs/design.md, "Graded scores").

The verifier writes the task's gates and graded parts to checks.json under
"graded"; this module combines them with run-level measurements (time,
tokens, code quality) into two 0-1 scores per trial. reward.json stays the
pass/fail record; "success" still means every check passed.
"""

from __future__ import annotations

import ast
import json
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path

from skill_uplift.adapters.bench import _unlinked_path
from skill_uplift.loaders.harbor import TrialEvidence

SCORING_VERSION = "graded-3"
OVERALL_WEIGHTS = {"outcome": 0.60, "code_quality": 0.15, "time": 0.10, "tokens": 0.10, "layout": 0.05}
CODE_REVIEW_FILE = "code_review.json"
# Base classes whose custom subclass replaces a built-in NVFLARE component. (A
# Statistics subclass is the task's own data adapter, so it is not listed.)
FRAMEWORK_BASES = {"Controller", "ModelController", "Executor", "Aggregator", "ModelAggregator"}


@dataclass
class TrialScore:
    trial: str
    arm: str
    outcome: float | None
    outcome_reason: str = ""
    gates_passed: bool = False
    parts: dict = field(default_factory=dict)  # name -> {"score", "weight", "reason"}
    overall: float | None = None
    overall_parts: dict = field(default_factory=dict)
    dropped: list = field(default_factory=list)
    reasons: list = field(default_factory=list)


def _combine(parts: dict) -> tuple[float | None, list[str], list[str]]:
    """Weighted mean of parts. A part with "applies": False is dropped and the
    rest rescaled; a required part without a score makes the result None."""
    used = {n: p for n, p in parts.items() if p.get("applies", True)}
    dropped = [n for n in parts if n not in used]
    missing = [n for n, p in used.items() if p.get("score") is None]
    if missing or not used:
        return None, dropped, [f"{n}: {used[n].get('reason') or 'not measured'}" for n in missing]
    total = sum(p["weight"] for p in used.values())
    score = sum(p["score"] * p["weight"] for p in used.values()) / total
    return round(score, 3), dropped, []


def outcome(t: TrialEvidence) -> TrialScore:
    """Gates first, then weighted parts. Without graded output (older verifiers
    or a trial that never reached the verifier) the outcome is the binary reward."""
    score = TrialScore(trial=t.trial, arm=t.arm, outcome=None)
    graded = (t.checks or {}).get("graded")
    if not t.valid_rewards:
        score.outcome, score.outcome_reason = 0.0, t.exception or "no valid verifier score"
        return score
    if not graded:
        # No graded evidence (a verifier from before graded scores): keep the
        # pass/fail result in the check rows and show the graded outcome as n/a.
        score.outcome_reason = "n/a: verifier wrote no graded parts (pass/fail only)"
        return score
    gates = dict(graded.get("gates", {}))
    # Verifiers before graded-2 gated on source_unmodified and skipped the
    # graded parts of a trial that edited the project: those trials cannot be re-scored.
    legacy_source_failure = "source_edits" not in graded and gates.pop("source_unmodified", 1) == 0
    failed = [name for name, ok in gates.items() if not ok]
    score.parts = graded.get("parts", {})
    if failed:
        score.outcome, score.outcome_reason = 0.0, "gate failed: " + ", ".join(failed)
        return score
    if legacy_source_failure:
        score.outcome_reason = "re-run needed: verified before project edits became a deduction (graded-3)"
        return score
    score.gates_passed = True
    value, score.dropped, missing = _combine(score.parts)
    edits = graded.get("source_edits") or {}
    if value is not None and edits.get("deduction"):
        value = round(max(0.0, value - edits["deduction"]), 3)
        score.reasons.append(f"source modified (-{edits['deduction']}): {edits.get('reason', '')}")
    score.outcome = value
    score.reasons += [
        f"{n}: {p['reason']}" for n, p in score.parts.items() if p.get("applies", True) and p.get("reason") and p.get("score") != 1
    ]
    score.outcome_reason = "; ".join(missing) if missing else ""
    return score


# --- deterministic code metrics ---------------------------------------------------------


CODE_SUFFIXES = {".py", ".sh", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ipynb"}
# Run output the agent left in the project (simulation workspaces, exported job
# copies, logs, data): not code the agent wrote.
OUTPUT_PARTS = {
    "outputs", "output", "workspace", "workspaces", "simulation", "simulate_job", "results",
    "runs", "logs", "lightning_logs", "data", "__pycache__", ".ipynb_checkpoints", "jobs_export",
}
MAX_CODE_FILE_BYTES = 100_000


def _read_no_follow(path: Path, limit: int) -> bytes | None:
    """Read a regular file without following a link at the leaf (ancestors are
    checked by the caller); None if it is a link, not a file, or too large."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            return None
        with os.fdopen(fd, "rb") as handle:
            fd = None
            return handle.read(limit + 1)[:limit]
    finally:
        if fd is not None:
            os.close(fd)


def created_files(t: TrialEvidence) -> list[tuple[str, str]]:
    """(path, text) of the code and configuration the agent created or changed,
    read from the verifier evidence. The verifier folder is writable from the
    trial container, so paths come from the trial: each is checked for '..' and
    links in every component (bench.py's _unlinked_path) and read once without
    following links; callers use only this checked content. Run output, data and
    duplicate copies are left out."""
    if not t.trial_dir:
        return []
    delta = (t.checks or {}).get("workspace_delta", {})
    rels = [r for r in list(delta.get("created", [])) + list(delta.get("modified", [])) if isinstance(r, str)]
    files, seen = [], set()
    for rel in sorted(rels, key=lambda r: (len(Path(r).parts), r)):
        parts = {part.lower() for part in Path(rel).parts[:-1]}
        if Path(rel).suffix not in CODE_SUFFIXES or parts & OUTPUT_PARTS or any(p.startswith("app_") for p in parts):
            continue
        path = _unlinked_path(t.trial_dir, f"verifier/evidence/workspace/{rel}")
        content = _read_no_follow(path, MAX_CODE_FILE_BYTES) if path else None
        if content is None or content in seen:
            continue
        seen.add(content)
        files.append((rel, content.decode("utf-8", errors="replace")))
    return files


def _complexity(func: ast.AST) -> int:
    branches = (ast.If, ast.For, ast.While, ast.Try, ast.With, ast.BoolOp, ast.IfExp, ast.comprehension, ast.Match)
    return 1 + sum(isinstance(node, branches) for node in ast.walk(func))


def required_bases(t: TrialEvidence) -> frozenset:
    expected = (t.checks or {}).get("expected", {})
    return frozenset({"Aggregator", "ModelAggregator"}) if expected.get("custom_aggregator") else frozenset()


def code_metrics(files: list[tuple[str, str]], required: frozenset = frozenset()) -> dict:
    """`required`: framework bases the task asks the agent to subclass (e.g. an
    Aggregator for a custom-aggregator task); those subclasses are not penalized."""
    lines, complexity, subclasses = 0, 0, []
    for rel, text in files:
        if not rel.endswith(".py"):
            continue
        lines += sum(1 for line in text.splitlines() if line.strip() and not line.strip().startswith("#"))
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                complexity = max(complexity, _complexity(node))
            if isinstance(node, ast.ClassDef):
                for base in node.bases:
                    name = base.attr if isinstance(base, ast.Attribute) else getattr(base, "id", "")
                    if name in FRAMEWORK_BASES and name not in required:
                        subclasses.append(f"{Path(rel).name}:{node.lineno} {node.name}({name})")
    return {"python_lines": lines, "max_complexity": complexity, "framework_subclasses": subclasses}


# --- overall -----------------------------------------------------------------------------


def _relative(value, benchmark, qualified: bool, what: str) -> tuple[float, str]:
    if not qualified:
        return 0.0, "outcome gate failed"
    if not value or value <= 0:
        return 0.0, "not measured"
    return round(min(1.0, benchmark / value), 3), ""


def _tokens(t: TrialEvidence) -> float | None:
    if t.input_tokens is None and t.output_tokens is None:
        return None
    return (t.input_tokens or 0) + (t.output_tokens or 0)


def _deterministic_code(metrics: dict, bench: dict) -> float:
    ratios = []
    for key in ("python_lines", "max_complexity"):
        value = metrics[key]
        ratios.append(1.0 if value <= 0 else min(1.0, bench[key] / value) if bench[key] else 1.0)
    # A custom subclass of a framework component halves the score: the built-in one exists.
    return round(sum(ratios) / len(ratios) * (0.5 if metrics["framework_subclasses"] else 1.0), 3)


def load_review(run_dir: Path) -> dict:
    path = run_dir / CODE_REVIEW_FILE
    try:
        return json.loads(path.read_text()) if path.is_file() else {}
    except ValueError:
        return {}


def score_run(trials: list[TrialEvidence], run_dir: Path | None = None) -> dict:
    """Outcome and overall scores for every trial of one run."""
    scores = [outcome(t) for t in trials]
    review = load_review(run_dir) if run_dir else {}
    reviewed = review.get("trials", {})
    qualified = [(t, s) for t, s in zip(trials, scores) if s.gates_passed]
    metrics = {t.trial: code_metrics(created_files(t), required_bases(t)) for t in trials}

    def best(values):
        values = [v for v in values if v and v > 0]
        return min(values) if values else None

    bench_time = best(t.agent_seconds for t, _ in qualified)
    bench_tokens = best(_tokens(t) for t, _ in qualified)
    bench_code = {
        key: best(metrics[t.trial][key] for t, _ in qualified) or 0 for key in ("python_lines", "max_complexity")
    }

    for t, s in zip(trials, scores):
        ok = s.gates_passed
        graded = (t.checks or {}).get("graded") or {}
        parts = {"outcome": {"score": s.outcome, "weight": OVERALL_WEIGHTS["outcome"], "reason": s.outcome_reason}}
        for name, value, bench in (("time", t.agent_seconds, bench_time), ("tokens", _tokens(t), bench_tokens)):
            if bench is None:
                parts[name] = {"applies": False, "weight": OVERALL_WEIGHTS[name], "reason": "no trial passed the gates"}
            else:
                v, reason = _relative(value, bench, ok, name)
                parts[name] = {"score": v, "weight": OVERALL_WEIGHTS[name], "reason": reason}
        m = metrics[t.trial]
        # An incomplete review (a rubric item missing) has no score: use the metrics.
        if t.trial in reviewed and reviewed[t.trial].get("score") is not None:
            r = reviewed[t.trial]
            parts["code_quality"] = {
                "score": r.get("score"),
                "weight": OVERALL_WEIGHTS["code_quality"],
                "reason": r.get("summary", ""),
                "source": "agent review",
            }
        elif not created_files(t):
            parts["code_quality"] = {"score": 0.0, "weight": OVERALL_WEIGHTS["code_quality"], "reason": "no code created"}
        else:
            reason = "deterministic metrics (no agent review)"
            if m["framework_subclasses"]:
                reason += "; custom framework subclasses: " + ", ".join(m["framework_subclasses"])
            parts["code_quality"] = {
                "score": _deterministic_code(m, bench_code),
                "weight": OVERALL_WEIGHTS["code_quality"],
                "reason": reason,
                "source": "metrics",
            }
        layout = graded.get("layout")
        if layout:
            parts["layout"] = {"score": layout["score"], "weight": OVERALL_WEIGHTS["layout"], "reason": layout.get("reason", "")}
        else:
            parts["layout"] = {"applies": False, "weight": OVERALL_WEIGHTS["layout"], "reason": "verifier wrote no layout"}
        s.overall, dropped, missing = _combine(parts)
        s.overall_parts = parts
        if missing:
            s.reasons.append("overall n/a: " + "; ".join(missing))
        s.reasons += [
            f"{n}: {p['reason']}"
            for n, p in parts.items()
            if n != "outcome" and p.get("applies", True) and p.get("reason") and p.get("score", 1) != 1
        ]
        s.dropped = sorted(set(s.dropped) | set(dropped))

    return {
        "scoring_version": SCORING_VERSION,
        "weights": OVERALL_WEIGHTS,
        "code_review": {k: v for k, v in review.items() if k != "trials"} or None,
        "metrics": metrics,
        "trials": scores,
    }
