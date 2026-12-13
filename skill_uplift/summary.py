"""One table across runs: effectiveness and efficiency of the skills per task.

Each run folder already has its own two-arm comparison (report.py). This puts
several runs side by side, typically every task run against one SDK commit, so
a skill change can be judged across tasks at once.
"""

from __future__ import annotations

import json
from pathlib import Path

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


def render(run_dirs: list[Path]) -> str:
    rows, gaps, commits, token_flags = [], [], set(), []
    for run_dir in run_dirs:
        trials = load_run(run_dir)
        if not trials:
            continue
        lock = _lock(run_dir)
        commits.add(str(lock.get("source", {}).get("commit", ""))[:12] or "unknown")
        plugin = load_plugin(lock.get("sdk"))
        s = summarize(trials)
        base, skill = s["baseline"], s["with_skills"]
        task = trials[0].task
        m = graded_means(score_run(trials, run_dir))
        base_tokens, skill_tokens = _tokens(base), _tokens(skill)
        if base_tokens and skill_tokens and skill_tokens > base_tokens:
            token_flags.append(
                f"- **{task}**: {_fmt(skill_tokens, 'int')} tokens with skills vs {_fmt(base_tokens, 'int')} "
                f"baseline ({_change_pct(base_tokens, skill_tokens)})"
            )
        failures = sum(arm[k] for arm in (base, skill) for k in ("agent_failures", "infrastructure_failures"))
        rows.append(
            f"| {task} | {trials[0].agent} "
            f"| {_rate(base, 'reward')} | {_rate(skill, 'reward')} | {_delta(_pass_rate(base, 'reward'), _pass_rate(skill, 'reward'), 'pct')} "
            f"| {_fmt(m[('baseline', 'outcome')])} | {_fmt(m[('with_skills', 'outcome')])} "
            f"| {_fmt(m[('baseline', 'skill_quality')])} | {_fmt(m[('with_skills', 'skill_quality')])} "
            f"| {_fmt(m[('baseline', 'overall')])} | {_fmt(m[('with_skills', 'overall')])} "
            f"| {_fmt(base['agent_seconds'], 'sec')} | {_fmt(skill['agent_seconds'], 'sec')} "
            f"| {_delta(base['agent_seconds'], skill['agent_seconds'], 'sec')} "
            f"| {_fmt(m[('baseline', 'commands')], 'cnt')} | {_fmt(m[('with_skills', 'commands')], 'cnt')} "
            f"| {_fmt(m[('baseline', 'retries')], 'cnt')} | {_fmt(m[('with_skills', 'retries')], 'cnt')} "
            f"| {_fmt(base_tokens, 'int')} | {_fmt(skill_tokens, 'int')} | {_change_pct(base_tokens, skill_tokens)} "
            f"| {_delta(base['cost_usd'], skill['cost_usd'], 'usd')} "
            f"| {m[('baseline', 'source_modified')]}/{base['trials']} | {m[('with_skills', 'source_modified')]}/{skill['trials']} "
            f"| {failures} | {run_dir.name} |"
        )
        # Effectiveness gaps: with-skills checks that did not pass in every trial.
        missed = [
            f"{plugin.label(k)} {_rate(skill, k)}"
            for k in score_keys(trials)
            if k != "reward" and skill["trials"] and skill.get(f"{k}_passes", 0) < skill["trials"]
        ]
        if missed:
            gaps.append(f"- **{task}**: " + "; ".join(missed))

    if not rows:
        return "No runs with trials found.\n"
    lines = [
        "# Skill uplift summary",
        "",
        f"- SDK commit(s): {', '.join(sorted(commits))}",
        "- Effectiveness: trials that passed every check, baseline vs with skills.",
        "- Outcome (result accuracy), skill quality and overall: mean graded scores, 0-1 (docs/design.md, \"Graded scores\"); n/a when a required part is unmeasured.",
        "- Skill quality: time, tokens and commands against the best trial that passed every gate, minus 0.1 per retry (no retries, no deduction). A good result reached through many retries still means unclear skills.",
        "- Efficiency: average agent time, commands, retries (a failed command or a job run after the first) and tokens (input plus output) per trial, and the with-skills change in tokens and cost. Skills that need more tokens than the baseline are flagged below.",
        "- Source modified: trials that edited the user's project (a note, not a score change).",
        "- Failures: agent and infrastructure failures across both arms (these trials count as not passing).",
        "",
        "| Task | Agent | Pass (baseline) | Pass (skills) | Change | Outcome (baseline) | Outcome (skills) "
        "| Skill quality (baseline) | Skill quality (skills) "
        "| Overall (baseline) | Overall (skills) | Time (baseline) | Time (skills) "
        "| Time change | Commands (baseline) | Commands (skills) | Retries (baseline) | Retries (skills) "
        "| Tokens (baseline) | Tokens (skills) | Token change | Cost change | Source modified (baseline) | Source modified (skills) | Failures | Run |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        *rows,
    ]
    if token_flags:
        lines += ["", "## With skills used more tokens than baseline", "", *token_flags]
    if gaps:
        lines += ["", "## With-skills checks that did not always pass", "", *gaps]
    return "\n".join(lines) + "\n"
