"""Graded outcome and overall scores (docs/design.md, "Graded scores").

The verifier writes the task's gates and graded parts to checks.json under
"graded"; this module combines them with run-level measurements (time,
tokens, code quality) into two 0-1 scores per trial. reward.json stays the
pass/fail record; "success" still means every check passed.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass, field
from pathlib import Path

from skill_uplift.adapters.bench import _unlinked_path
from skill_uplift.loaders.harbor import TrialEvidence, read_bytes_no_follow

SCORING_VERSION = "graded-4"
# Result first, then how directly it was reached; code review and layout are minor.
OVERALL_WEIGHTS = {
    "outcome": 0.55,
    "time": 0.10, "tokens": 0.10, "commands": 0.08, "retries": 0.08,
    "code_quality": 0.06, "source_unmodified": 0.02, "layout": 0.01,
}
# Retries only take away: no retry scores 1, each one costs this much (floor 0).
RETRY_DEDUCTION = 0.1
# Skill quality: how directly the agent reached the result. A correct result
# reached through many commands or retries still means the skills were unclear.
SKILL_QUALITY_PARTS = ("time", "tokens", "commands", "retries")
CODE_REVIEW_FILE = "code_review.json"
MODEL_QUALITY_FILE = "model_quality.json"  # written by model_eval.py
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
    skill_quality: float | None = None
    source_modified: bool = False  # a note, never a score change
    process: dict = field(default_factory=dict)  # commands, failed_commands, job_runs, retries
    overall_parts: dict = field(default_factory=dict)
    dropped: list = field(default_factory=list)
    reasons: list = field(default_factory=list)
    graded: dict = field(default_factory=dict)  # after the host spec: what the overall score uses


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


def _with_host_quality(graded: dict, host: dict | None, declared: bool) -> dict:
    """When the run's task declares model quality, only the host evaluation
    counts: whatever the trial's checks.json says about it is ignored."""
    parts = graded.get("parts") or {}
    if not declared:
        return graded
    result = host if host is not None else {
        "score": None, "reason": "host model evaluation not run (skill_uplift evaluate-models)"
    }
    part = {**parts.get("model_quality", {}), "weight": 0.7, "score": result.get("score"), "reason": result.get("reason", "")}
    part.pop("applies", None)
    return {**graded, "parts": {**parts, "model_quality": part}}


def _clamp(value) -> float | None:
    if isinstance(value, bool):
        value = int(value)
    if not isinstance(value, (int, float)) or value != value:  # None, non-numbers, NaN
        return None
    return min(1.0, max(0.0, float(value)))


def apply_spec(graded: dict, spec: dict, host_quality: dict | None, rewards: dict | None = None) -> dict:
    """Rebuild the graded record from the host's spec: only the spec's gates and
    parts, its weights and applicability; from the trial only 0-1 values
    (missing gates fail, missing part scores are 0). A host part takes only the
    host's result (None: n/a)."""
    trial_parts = graded.get("parts") or {}
    # Gate verdicts are Harbor's recorded per-check scores (reward.json, as Harbor
    # validated it); a gate Harbor did not record fails.
    rewards = rewards or {}
    gates = {name: int(_clamp(rewards.get(name)) == 1.0) for name in spec["gates"]}
    parts = {}
    for name, rule in spec["parts"].items():
        part = {"weight": rule["weight"]}
        if rule.get("applies") is False:
            parts[name] = {**part, "applies": False, "reason": "does not apply to this task"}
            continue
        if rule.get("host"):
            result = host_quality or {"score": None, "reason": "host model evaluation not run (skill_uplift evaluate-models)"}
            parts[name] = {**part, "score": _clamp(result.get("score")), "reason": str(result.get("reason", ""))}
            continue
        if "host" in rule:  # model quality with no evaluation declared: unmeasured
            parts[name] = {**part, "score": None, "reason": "no evaluation for this task yet"}
            continue
        trial = trial_parts.get(name) if isinstance(trial_parts.get(name), dict) else {}
        score = _clamp(trial.get("score"))
        parts[name] = {**part, "score": 0.0 if score is None else score, "reason": str(trial.get("reason", ""))[:500]}
    edits = graded.get("source_edits") if isinstance(graded.get("source_edits"), dict) else {}
    files = edits.get("files") if isinstance(edits.get("files"), list) else []
    layout = graded.get("layout") if isinstance(graded.get("layout"), dict) else None
    return {
        "gates": gates,
        "parts": parts,
        "source_edits": {"files": files, "reason": str(edits.get("reason", ""))[:500]},
        **({"layout": {"score": _clamp(layout.get("score")) or 0.0, "reason": str(layout.get("reason", ""))[:500]}} if layout else {}),
        "spec_applied": True,
    }


def outcome(
    t: TrialEvidence, host_quality: dict | None = None, quality_declared: bool = False, spec: dict | None = None
) -> TrialScore:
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
    if spec is not None:
        graded = apply_spec(graded, spec, host_quality, t.valid_rewards)
    else:
        graded = _with_host_quality(graded, host_quality, quality_declared)
    score.graded = graded
    edits = graded.get("source_edits") or {}
    if edits.get("files"):
        score.source_modified = True
        score.reasons.append("note: source modified: " + ", ".join(edits["files"][:5]))
    # Verifiers before graded-2 gated on source_unmodified and skipped the graded
    # parts of a trial that edited the project: those trials cannot be re-scored.
    raw = (t.checks or {}).get("graded") or {}
    legacy_source_failure = "source_edits" not in raw and (raw.get("gates") or {}).get("source_unmodified") == 0
    gates = {k: v for k, v in (graded.get("gates") or {}).items() if k != "source_unmodified"}
    failed = [name for name, ok in gates.items() if not ok]
    score.parts = graded.get("parts", {})
    if failed:
        score.outcome, score.outcome_reason = 0.0, "gate failed: " + ", ".join(failed)
        return score
    if legacy_source_failure:
        score.outcome_reason = "re-run needed: verified before project edits stopped gating the outcome (graded-3)"
        return score
    score.gates_passed = True
    value, score.dropped, missing = _combine(score.parts)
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


_read_no_follow = read_bytes_no_follow  # bounded, link-safe, nonblocking (loaders/harbor.py)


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


def _process(record_dir: Path) -> dict | None:
    """Commands and retries of one trial, from the bench engine's own record and
    its command-failure analysis (the counts the engine report shows)."""
    from skill_uplift.analysis.harness.reports._events import agent_command_events
    from skill_uplift.analysis.harness.sdks.nvflare import _logic

    from skill_uplift import measurable

    summary = json.loads((record_dir / "run_summary.json").read_text())
    events_path = record_dir / "agent_events.jsonl"
    # Readability first: an unreadable trial's stored command count may be None too, and the
    # reason it is not scored is that its commands could not be read.
    unread = measurable.scored_share(record_dir)
    if not measurable.readable(unread):
        return {"commands": None, "failed_commands": None, "job_runs": None, "retries": None, "unreadable": unread}
    if summary.get("command_count") is None or not events_path.is_file():
        return None
    run = {"agent_events_text": events_path.read_text(errors="replace")}
    events = agent_command_events(run)
    # The same failures the engine report lists (command_failure_rows uses this selection).
    failed_events = _logic.command_failure_events(run)
    failed = len(failed_events)
    def job_run(e: dict) -> bool:
        return _logic.is_job_run_command(str(e.get("command") or ""), str(e.get("output") or ""))

    job_runs = sum(job_run(e) for e in events)
    # A retry is a failed command that is not a job run, or a job run after the
    # first. A failed job run is already counted by the rerun that follows it.
    failed_other = sum(not job_run(e) for e in failed_events)
    return {
        "commands": int(summary["command_count"]),
        "failed_commands": failed,
        "job_runs": job_runs,
        "retries": failed_other + max(0, job_runs - 1),
    }


def process_counts(run_dir: Path) -> dict:
    """Trial name -> its process counts, for every trial the bench engine recorded."""
    counts = {}
    for source in (run_dir / "bench" / "records").glob("**/harbor_source.json"):
        try:
            trial = Path(json.loads(source.read_text())["trial_dir"]).name
            found = _process(source.parent)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if found is not None:
            counts[trial] = found
    return counts


def load_review(run_dir: Path) -> dict:
    path = run_dir / CODE_REVIEW_FILE
    try:
        return json.loads(path.read_text()) if path.is_file() else {}
    except ValueError:
        return {}


def task_spec(run_dir: Path, task_dir: Path) -> dict | None:
    """The graded spec from the SDK plugin, for the run's own task settings."""
    import tomllib

    from skill_uplift.plugins import load_plugin

    lock = json.loads((run_dir / "sdk.lock.json").read_text()) if (run_dir / "sdk.lock.json").is_file() else {}
    template = tomllib.loads((task_dir / "task.toml").read_text()).get("metadata", {}).get("template", "")
    checks = json.loads((task_dir / "tests" / "task_checks.json").read_text())
    return load_plugin(lock.get("sdk")).graded_spec(template, checks)


def score_run(trials: list[TrialEvidence], run_dir: Path | None = None) -> dict:
    """Outcome and overall scores for every trial of one run."""
    host, declared, spec = {}, False, None
    if run_dir:
        from skill_uplift.model_eval import _task_dir, declared_evaluator

        try:
            task_dir = _task_dir(run_dir)
            declared = declared_evaluator(task_dir) is not None
            spec = task_spec(run_dir, task_dir)
        except (OSError, SystemExit, ValueError):
            declared = False
        path = _unlinked_path(run_dir, MODEL_QUALITY_FILE)
        content = _read_no_follow(path, 10_000_000) if path else None
        try:
            host = json.loads(content).get("trials", {}) if content else {}
        except (ValueError, AttributeError):
            host = {}
    scores = [outcome(t, host.get(t.trial), declared, spec) for t in trials]
    review = load_review(run_dir) if run_dir else {}
    reviewed = review.get("trials", {})
    qualified = [(t, s) for t, s in zip(trials, scores) if s.gates_passed]
    metrics = {t.trial: code_metrics(created_files(t), required_bases(t)) for t in trials}
    process = process_counts(run_dir) if run_dir else {}
    # A partial engine build (some trials without a record) would set the
    # benchmark from the trials it reached and zero the rest: use all or none.
    process_missing = bool(process) and any(t.trial not in process for t in trials)
    # The same for unreadable commands: when any trial's commands could not be read, no
    # trial in either arm is scored on commands or retries, so all compare on one scale.
    unread_shares = [p["unreadable"] for p in process.values() if p.get("unreadable") is not None]
    run_unread = max(unread_shares) if unread_shares else None
    if process_missing:
        process = {}

    def best(values):
        values = [v for v in values if v and v > 0]
        return min(values) if values else None

    bench_time = best(t.agent_seconds for t, _ in qualified)
    bench_tokens = best(_tokens(t) for t, _ in qualified)
    bench_commands = best((process.get(t.trial) or {}).get("commands") for t, _ in qualified)
    bench_code = {
        key: best(metrics[t.trial][key] for t, _ in qualified) or 0 for key in ("python_lines", "max_complexity")
    }

    for t, s in zip(trials, scores):
        ok = s.gates_passed
        graded = s.graded or {}  # normalized by the host spec (clamped layout, etc.)
        parts = {"outcome": {"score": s.outcome, "weight": OVERALL_WEIGHTS["outcome"], "reason": s.outcome_reason}}
        s.process = process.get(t.trial, {})
        unread = run_unread
        for name, value, bench in (
            ("time", t.agent_seconds, bench_time),
            ("tokens", _tokens(t), bench_tokens),
            ("commands", s.process.get("commands"), bench_commands),
        ):
            if name == "commands" and unread is not None:
                from skill_uplift import measurable

                parts[name] = {"applies": False, "weight": OVERALL_WEIGHTS[name], "reason": measurable.note(unread)}
                continue
            if bench is None:
                why = (
                    "no trial passed the gates" if not qualified
                    else "bench engine records incomplete for this run" if process_missing
                    else "not recorded by the bench engine"
                )
                parts[name] = {"applies": False, "weight": OVERALL_WEIGHTS[name], "reason": why}
            else:
                v, reason = _relative(value, bench, ok, name)
                parts[name] = {"score": v, "weight": OVERALL_WEIGHTS[name], "reason": reason}
        retries = s.process.get("retries")
        if unread is not None:
            from skill_uplift import measurable

            parts["retries"] = {"applies": False, "weight": OVERALL_WEIGHTS["retries"],
                                "reason": measurable.note(unread)}
        elif retries is None:
            parts["retries"] = {"applies": False, "weight": OVERALL_WEIGHTS["retries"], "reason": "not recorded by the bench engine"}
        elif not ok:
            parts["retries"] = {"score": 0.0, "weight": OVERALL_WEIGHTS["retries"], "reason": "outcome gate failed"}
        else:
            v = round(max(0.0, 1 - RETRY_DEDUCTION * retries), 3)
            parts["retries"] = {"score": v, "weight": OVERALL_WEIGHTS["retries"], "reason": f"{retries} retries" if retries else ""}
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
        # Editing the user's project never changes the outcome; it costs this small part.
        if "source_edits" in graded:
            edited = (graded.get("source_edits") or {}).get("files") or []
            parts["source_unmodified"] = {
                "score": 0.0 if edited else 1.0,
                "weight": OVERALL_WEIGHTS["source_unmodified"],
                "reason": "modified: " + ", ".join(edited[:5]) if edited else "",
            }
        else:
            parts["source_unmodified"] = {
                "applies": False, "weight": OVERALL_WEIGHTS["source_unmodified"], "reason": "verifier did not record source edits",
            }
        layout = graded.get("layout")
        if layout:
            parts["layout"] = {"score": layout["score"], "weight": OVERALL_WEIGHTS["layout"], "reason": layout.get("reason", "")}
        else:
            parts["layout"] = {"applies": False, "weight": OVERALL_WEIGHTS["layout"], "reason": "verifier wrote no layout"}
        s.overall, dropped, missing = _combine(parts)
        s.overall_parts = parts
        s.skill_quality, _, _ = _combine({n: parts[n] for n in SKILL_QUALITY_PARTS})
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
        "skill_quality_parts": SKILL_QUALITY_PARTS,
        "code_review": {k: v for k, v in review.items() if k != "trials"} or None,
        "metrics": metrics,
        "trials": scores,
    }
