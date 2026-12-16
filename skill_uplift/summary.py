"""One table across runs: effectiveness and efficiency of the skills per task.

Each run folder already has its own two-arm comparison (report.py). This puts
several runs side by side, typically every task run against one SDK commit, so
a skill change can be judged across tasks at once.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from skill_uplift import skill_gates, why
from skill_uplift.loaders.harbor import load_run
from skill_uplift.plugins import load_plugin
from skill_uplift.report import _delta, _fmt, graded_means, score_keys, summarize
from skill_uplift.scoring import score_run


def _lock(run_dir: Path) -> dict:
    path = run_dir / "sdk.lock.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def find_runs(jobs_dir: Path, commit: str | None = None, agent: str | None = None) -> list[Path]:
    """Run folders under jobs_dir, optionally only those built from `commit`
    (a prefix of the SDK commit in sdk.lock.json) and run by `agent`."""
    runs = []
    for run_dir in sorted(p for p in jobs_dir.iterdir() if p.is_dir()):
        lock = _lock(run_dir)
        if not lock:
            continue
        if commit and not str(lock.get("source", {}).get("commit", "")).startswith(commit):
            continue
        if agent and not run_dir.name.split("-")[-2:-1] == [agent]:
            continue
        runs.append(run_dir)
    return runs


def _rate(arm: dict, key: str) -> str:
    if not arm["trials"]:
        return "n/a"
    # An arm whose trials all failed before scoring has no score keys: 0 passes.
    return f"{arm.get(f'{key}_passes', 0)}/{arm['trials']}"


def _pass_rate(arm: dict, key: str) -> float | None:
    return arm.get(key, 0.0) if arm["trials"] else None


def _tokens(arm: dict) -> float | None:
    """Mean input plus output tokens per trial."""
    if arm.get("input_tokens") is None and arm.get("output_tokens") is None:
        return None
    return (arm.get("input_tokens") or 0) + (arm.get("output_tokens") or 0)


def _change_pct(base: float | None, skill: float | None) -> str:
    return f"{(skill - base) / base * 100:+.0f}%" if base and skill is not None else ""


def _part_mean(graded: dict, arm: str, name: str) -> float | None:
    values = [
        (s.overall_parts.get(name) or {}).get("score")
        for s in graded["trials"]
        if s.arm == arm and (s.overall_parts.get(name) or {}).get("applies", True)
    ]
    return sum(values) / len(values) if values and None not in values else None


DETERMINISTIC = "deterministic metrics"
# Documented run-to-run variation: differences inside it are noise, not issues.
SCORE_NOISE = 0.05
TOKEN_NOISE = 0.20


def tokens_worse(base, skills) -> bool:
    return bool(base and skills and skills > base * (1 + TOKEN_NOISE))


def score_worse(base, skills) -> bool:
    # A small tolerance: 1.00 - 0.95 is 0.050000000000000044 in floating point.
    return base is not None and skills is not None and base - skills > SCORE_NOISE + 1e-9


# Suggestions that are notes (a tradeoff or cost), not fixes; titles cover why.json files
# written before the note field.
NOTE_TITLES = {"validation adds commands", "skill text is a large share of tokens"}


def is_note(fix: dict) -> bool:
    return bool(fix.get("note")) or fix.get("title") in NOTE_TITLES


def scanner_limit_only(skill: dict, area: str) -> bool:
    """An incomplete gate that scanner limits alone explain: notes present, no unresolved
    reference that may be a real missing file, and no incomplete check besides the scan."""
    if not skill.get("scanner_notes"):
        return False
    from skill_uplift.skill_gates import MAX_UNRESOLVED

    shown = skill.get("unresolved_references") or []
    real = skill.get("real_missing_references")
    if real is None:  # older results: only the capped list, so a full list is unknown
        real = 1 if len(shown) >= MAX_UNRESOLVED else sum(not r.get("false_positive") for r in shown)
    if real:
        return False
    return (set(skill.get("incomplete") or []) <= {"skillspector"}
            and set((skill.get(area) or {}).get("incomplete_checks") or []) <= {"Security Scan"})


def _recorded(path: Path, key: str) -> str | None:
    if path.is_symlink() or not path.is_file():
        return None
    try:
        value = json.loads(path.read_text()).get(key)
    except (OSError, ValueError, AttributeError):
        return None
    return str(value) if value else None


def judges_of(run_dir: Path, graded: dict | None = None) -> dict:
    """Who scored the run's code quality, from each trial's recorded source (the
    judge, or deterministic metrics when a review was missing or incomplete),
    and who wrote its suggested fixes (None: rule-based only)."""
    from skill_uplift import why_judge
    from skill_uplift.scoring import CODE_REVIEW_FILE

    reviewer = _recorded(run_dir / CODE_REVIEW_FILE, "reviewer") or "agent review"
    names = {"agent review": reviewer, "metrics": DETERMINISTIC}
    sources = {(s.overall_parts.get("code_quality") or {}).get("source") for s in (graded or {}).get("trials", [])}
    scorers = sorted(names[x] for x in sources if x in names)
    return {"code_quality": scorers, "fixes": (why_judge.load(run_dir) or {}).get("judge")}  # only while current, as report.md


def judge_note(tasks: list[dict]) -> str:
    """Who scored code quality, warning when trials were scored differently; and who wrote the fixes."""
    scorers = sorted({c for t in tasks for c in (t.get("judges") or {}).get("code_quality") or []})
    if not scorers:
        text = "Code quality: not scored."
    elif len(scorers) == 1:
        text = f"Code quality: {scorers[0]}."
    else:
        text = f"Code quality scored differently across trials ({'; '.join(scorers)}): not on one scale."
    fixers = sorted({f for t in tasks if (f := (t.get("judges") or {}).get("fixes"))})
    return text + (f" Suggested fixes: {'; '.join(fixers)}." if fixers else " Suggested fixes: rule-based only.")


def collect(run_dirs: list[Path]) -> list[dict]:
    """Per task: everything the markdown and HTML summaries show."""
    tasks = []
    for run_dir in run_dirs:
        trials = load_run(run_dir)
        if not trials:
            continue
        lock = _lock(run_dir)
        plugin = load_plugin(lock.get("sdk"))
        s = summarize(trials)
        base, skill = s["baseline"], s["with_skills"]
        graded = score_run(trials, run_dir)
        m = graded_means(graded)
        arms = {}
        for arm, data in (("baseline", base), ("with_skills", skill)):
            arms[arm] = {
                "trials": data["trials"],
                "pass": _rate(data, "reward"),
                "pass_rate": _pass_rate(data, "reward"),
                "seconds": data["agent_seconds"],
                "tokens": _tokens(data),
                "cost": data["cost_usd"],
                "code_quality": _part_mean(graded, arm, "code_quality"),
                "layout": _part_mean(graded, arm, "layout"),
                "failures": data["agent_failures"] + data["infrastructure_failures"],
                **{k: m[(arm, k)] for k in ("outcome", "skill_quality", "overall", "commands", "retries", "source_modified")},
                **{f"{k}_measured": m[(arm, f"{k}_measured")] for k in ("outcome", "skill_quality", "overall")},
            }
        tasks.append(
            {
                "task": trials[0].task,
                "agent": trials[0].agent,
                "run": run_dir.name,
                "run_dir": run_dir,
                "commit": str(lock.get("source", {}).get("commit", ""))[:12] or "unknown",
                "arms": arms,
                "weights": graded["weights"],
                # SkillEvaluator Tier-1 on the run's skills (None when not run).
                "gates": skill_gates.load(run_dir),
                # An older breakdown (no readability check) is recomputed in memory; the run
                # folder is not written (it may be archived or read-only). why_judge.load then
                # gives no results, as they were made from the outdated file.
                "why": why.load(run_dir) or why.analyze(run_dir),
                # Who judged the code review and the suggested fixes (None: no judge ran).
                "judges": judges_of(run_dir, graded),
                # Effectiveness gaps: with-skills checks that did not pass in every trial.
                "gaps": [
                    f"{plugin.label(k)} {_rate(skill, k)}"
                    for k in score_keys(trials)
                    if k != "reward" and skill["trials"] and skill.get(f"{k}_passes", 0) < skill["trials"]
                ],
            }
        )
    return tasks


def gate_sets(tasks: list[dict]) -> list[dict]:
    """Distinct skill-gate results across the runs, each with the tasks that
    reported it. Identical results merge; the same skills can still differ
    (a scan error in one run, a pass in a retry), and then each result shows."""
    by_key: dict[str, dict] = {}
    for t in tasks:
        gates = t.get("gates")
        if not gates:
            continue
        key = json.dumps([gates.get("skills_digest"), gates.get("skills")], sort_keys=True, default=str)
        entry = by_key.setdefault(key, {**gates, "tasks": []})
        entry["tasks"].append(run_label(t))
    return list(by_key.values())


def run_label(t: dict) -> str:
    """A task and its run ID: a sweep may hold several runs of one task."""
    return f"{t['task']} ({t['run']})" if t.get("run") and t["run"] != t["task"] else t["task"]


def ungated(tasks: list[dict]) -> list[str]:
    """Runs with no skill-gate result (the scan failed, timed out or never ran)."""
    return [run_label(t) for t in tasks if not t.get("gates")]


def to_json(tasks: list[dict]) -> str:
    """The summary's numbers for tools (summary.json)."""
    return json.dumps({"tasks": tasks}, indent=2, default=str) + "\n"


def _run_links(t: dict, out_dir: Path | None) -> str:
    """The run name, linked to its report and full report where they exist (agents read this file)."""
    run_dir = t.get("run_dir")
    if run_dir is None:
        return t["run"]
    base = (out_dir or Path.cwd()).resolve()
    links = [f"[{text}](<{os.path.relpath(Path(run_dir).resolve() / rel, base)}>)"
             for rel, text in (("report.md", "report"), ("bench/metrics_report.html", "full report"))
             if (Path(run_dir) / rel).is_file()]
    return f"{t['run']} " + " · ".join(links) if links else t["run"]


def _graded(arm: dict, key: str) -> str:
    """A graded average, with the measured count when it covers only some trials."""
    measured = arm.get(f"{key}_measured")
    if arm[key] is None or measured is None or measured >= arm["trials"]:
        return _fmt(arm[key])
    return f"{_fmt(arm[key])} ({measured} of {arm['trials']} measured)"


def console(tasks: list[dict]) -> str:
    """A few terminal lines, one per task; the full table is in the summary files."""
    names = [t["task"] for t in tasks]
    # A task that appears more than once (e.g. two agents) is told apart by its run.
    labels = [f"{t['task']} ({t['run']})" if names.count(t["task"]) > 1 else t["task"] for t in tasks]
    width = max((len(label) for label in labels), default=4)
    lines = [judge_note(tasks)]
    for t, label in zip(tasks, labels):
        b, k = t["arms"]["baseline"], t["arms"]["with_skills"]
        failures = b["failures"] + k["failures"]
        lines.append(
            f"  {label:<{width}}  pass {b['pass']} -> {k['pass']}  "
            f"overall {_graded(b, 'overall')} -> {_graded(k, 'overall')}  "
            f"time {_fmt(b['seconds'], 'sec')} -> {_fmt(k['seconds'], 'sec')}  "
            f"tokens {_change_pct(b['tokens'], k['tokens'])}"
            + (f"  failures {failures}" if failures else "")
        )
    return "\n".join(lines)


def render(run_dirs: list[Path], tasks: list[dict] | None = None, out_dir: Path | None = None,
           merge_file: Path | None = None) -> str:
    tasks = collect(run_dirs) if tasks is None else tasks
    rows, gaps, token_flags = [], [], []
    commits = {t["commit"] for t in tasks}
    for t in tasks:
        b, k, task = t["arms"]["baseline"], t["arms"]["with_skills"], t["task"]
        if tokens_worse(b["tokens"], k["tokens"]):
            token_flags.append(
                f"- **{task}**: {_fmt(k['tokens'], 'int')} tokens with skills vs {_fmt(b['tokens'], 'int')} "
                f"baseline ({_change_pct(b['tokens'], k['tokens'])})"
            )
        rows.append(
            f"| {task} | {t['agent']} "
            f"| {b['pass']} | {k['pass']} | {_delta(b['pass_rate'], k['pass_rate'], 'pct')} "
            f"| {_graded(b, 'outcome')} | {_graded(k, 'outcome')} "
            f"| {_graded(b, 'skill_quality')} | {_graded(k, 'skill_quality')} "
            f"| {_graded(b, 'overall')} | {_graded(k, 'overall')} "
            f"| {_fmt(b['seconds'], 'sec')} | {_fmt(k['seconds'], 'sec')} "
            f"| {_delta(b['seconds'], k['seconds'], 'sec')} "
            f"| {_fmt(b['commands'], 'cnt')} | {_fmt(k['commands'], 'cnt')} "
            f"| {_fmt(b['retries'], 'cnt')} | {_fmt(k['retries'], 'cnt')} "
            f"| {_fmt(b['tokens'], 'int')} | {_fmt(k['tokens'], 'int')} | {_change_pct(b['tokens'], k['tokens'])} "
            f"| {_delta(b['cost'], k['cost'], 'usd')} "
            f"| {b['source_modified']}/{b['trials']} | {k['source_modified']}/{k['trials']} "
            f"| {b['failures'] + k['failures']} | {_run_links(t, out_dir)} |"
        )
        if t["gaps"]:
            gaps.append(f"- **{task}**: " + "; ".join(t["gaps"]))

    if not rows:
        return "No runs with trials found.\n"
    lines = [
        "# Skill uplift summary",
        "",
        f"- SDK commit(s): {', '.join(sorted(commits))}",
        "- Effectiveness: trials that passed every check, baseline vs with skills.",
        "- Outcome (result accuracy), skill quality and overall: mean graded scores, 0-1 (docs/design.md, \"Graded scores\"); averaged over the measured trials, with the count when some were not; n/a when none was measured.",
        "- Skill quality: time, tokens and commands against the best trial that passed every gate, minus 0.1 per retry (no retries, no deduction). A good result reached through many retries still means unclear skills.",
        "- Efficiency: average agent time, commands, retries (a job run after the first, or a failed non-job command) and tokens (input plus output) per trial, and the with-skills change in tokens and cost. Skills that need more tokens than the baseline are flagged below.",
        "- Source modified: trials that edited the user's project. It never changes the outcome; it costs the small source-unmodified part of overall.",
        "- Failures: agent and infrastructure failures across both arms (these trials count as not passing).",
        f"- {judge_note(tasks)}",
        "",
        "| Task | Agent | Pass (baseline) | Pass (skills) | Change | Outcome (baseline) | Outcome (skills) "
        "| Skill quality (baseline) | Skill quality (skills) "
        "| Overall (baseline) | Overall (skills) | Time (baseline) | Time (skills) "
        "| Time change | Commands (baseline) | Commands (skills) | Retries (baseline) | Retries (skills) "
        "| Tokens (baseline) | Tokens (skills) | Token change | Cost change | Source modified (baseline) | Source modified (skills) | Failures | Run |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        *rows,
        "",
    ]
    from skill_uplift import issues as found_issues

    lines += found_issues.markdown(found_issues.collect(tasks, merge_file), out_dir, {t["run"]: t["run_dir"] for t in tasks})
    unread = [t for t in tasks if (t.get("why") or {}).get("measurable") is False]
    if unread:
        from skill_uplift import measurable

        lines += ["", "## Not measured", "",
                  "Pass, outcome and tokens are measured for every task. For these tasks the harness could not "
                  "read most of the agent's commands, so commands, retries, phases and skill-read checks are not "
                  "reported (and skill quality and overall leave out commands and retries):", ""]
        lines += [f"- **{t['task']}**: " + measurable.note(max((t['why']['arms'][a].get('unreadable') or 0)
                                                              for a in t['why']['arms'])) for t in unread]
    if token_flags:
        lines += ["", "## With skills used more tokens than baseline (beyond run-to-run variation)", "", *token_flags]
    if gaps:
        lines += ["", "## With-skills checks that did not always pass", "", *gaps]
    why_rows = [(t["task"], why.summary_line(t.get("why")), t.get("why")) for t in tasks if t.get("why")]
    if why_rows:
        lines += ["", "## Why the arms differ", "",
                  "The phases behind each difference, means per trial (each run's report.md has the details).", ""]
        for task, line, data in why_rows:
            # Gate findings are listed once, under Skill gates below, not per task.
            fixes = [f for f in data.get("suggestions") or []
                     if not (f["target"] == "skill" and "SkillEvaluator" in " ".join(f.get("evidence") or []))]
            if line or fixes:
                lines.append(f"- **{task}**: {line}" if line else f"- **{task}**")
            for fix in fixes[:3]:
                lines.append(f"  - Suggested fix [{fix['target']}]: {fix['title']}. {fix['text']}")
    lines += ["", "## Skill gates (SkillEvaluator Tier-1)", ""]
    sets = gate_sets(tasks)
    if not sets:
        lines.append("Not run for these runs.")
    missing = ungated(tasks)
    if sets and missing:
        lines.append(f"Not run for {len(missing)} of {len(tasks)} runs: {', '.join(missing)}. "
                     "The counts below cover only the scanned runs.")
        lines.append("")
    if len(sets) > 1:
        lines.append("Gate results differ between runs; each is listed with its runs.")
    for gates in sets:
        if len(sets) > 1:
            lines += ["", f"Runs: {', '.join(gates['tasks'])}"]
        bad = skill_gates.failed(gates)
        c = skill_gates.counts(gates)
        lines.append(
            f"SkillEvaluator {gates.get('version')} Tier-1, static checks with no LLM; reported, never scored. "
            f"Security: **{c['security_passed']} of {c['skills']}** skills passed. "
            f"Quality: **{c['quality_passed']} of {c['skills']}** passed."
        )
        lines += [f"- {skill_gates.describe(s)}" for s in bad]
    return "\n".join(lines) + "\n"
