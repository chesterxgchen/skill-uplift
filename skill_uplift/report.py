"""Compare the baseline and with-skills arms of one run folder.

This is the first, minimal report: outcome scores, cost, and per-trial facts.
The "why" analysis from agent-skills-bench will be ported onto the same
TrialEvidence records.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from skill_uplift.loaders.harbor import ARMS, TrialEvidence, load_run

SCORES = ("reward", "source_unmodified", "job_generated", "simulation_completed")


def _avg(values) -> float | None:
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def _fmt(value, kind: str = "num") -> str:
    if value is None:
        return "n/a"
    if kind == "pct":
        return f"{value * 100:.0f}%"
    if kind == "sec":
        return f"{value:.0f}s"
    if kind == "usd":
        return f"${value:.2f}"
    if kind == "int":
        return f"{value:,.0f}"
    return f"{value:.2f}"


def _delta(base, skill, kind: str) -> str:
    if base is None or skill is None:
        return ""
    diff = skill - base
    if kind == "pct":
        return f"{diff * 100:+.0f} pts"
    if kind == "sec":
        return f"{diff:+.0f}s"
    if kind == "usd":
        return f"{diff:+.2f}"
    return f"{diff:+,.0f}"


def summarize(trials: list[TrialEvidence]) -> dict:
    by_arm = {arm: [t for t in trials if t.arm == arm] for arm in ARMS}
    summary = {}
    for arm, items in by_arm.items():
        summary[arm] = {
            "trials": len(items),
            "exceptions": sum(1 for t in items if t.exception),
            **{score: _avg(t.rewards.get(score) for t in items) for score in SCORES},
            "agent_seconds": _avg(t.agent_seconds for t in items),
            "input_tokens": _avg(t.input_tokens for t in items),
            "output_tokens": _avg(t.output_tokens for t in items),
            "cost_usd": _avg(t.cost_usd for t in items),
        }
    return summary


def render(run_dir: Path) -> str:
    trials = load_run(run_dir)
    if not trials:
        return f"No trials found under {run_dir}\n"
    summary = summarize(trials)
    base, skill = summary["baseline"], summary["with_skills"]
    first = trials[0]
    lock_path = run_dir / "sdk.lock.json"
    lock = json.loads(lock_path.read_text()) if lock_path.is_file() else {}

    lines = [
        f"# Skill uplift: {first.task}",
        "",
        f"- Agent: {first.agent} {first.agent_version or ''} · model: {first.model or 'agent default'}",
        f"- NVFLARE: {lock.get('wheel', 'unknown')} ({lock.get('nvflare_commit', '')[:12]})",
        f"- Trials: baseline {base['trials']}, with skills {skill['trials']}",
        "",
        "| Measure | Baseline | With skills | Change |",
        "|---|---:|---:|---:|",
    ]
    rows = [
        ("Success (all checks)", "reward", "pct"),
        ("Source unmodified", "source_unmodified", "pct"),
        ("Job generated", "job_generated", "pct"),
        ("Simulation completed (2 sites, ≥2 rounds)", "simulation_completed", "pct"),
        ("Agent time", "agent_seconds", "sec"),
        ("Input tokens", "input_tokens", "int"),
        ("Output tokens", "output_tokens", "int"),
        ("Cost", "cost_usd", "usd"),
    ]
    for label, key, kind in rows:
        lines.append(
            f"| {label} | {_fmt(base[key], kind)} | {_fmt(skill[key], kind)} | {_delta(base[key], skill[key], kind)} |"
        )
    lines.append(f"| Exceptions | {base['exceptions']} | {skill['exceptions']} | |")

    lines += ["", "## Trials", "", "| Arm | Trial | Reward | Agent time | Job files | Simulation | Exception |", "|---|---|---:|---:|---|---|---|"]
    for t in trials:
        sims = t.checks.get("simulations") or []
        sim = next((s for s in sims if s.get("completed")), sims[0] if sims else None)
        sim_text = (
            f"rounds {sim['rounds_started']}, finished={sim['finished_fedavg']}, errors={sim['server_errors']}"
            if sim
            else "none found"
        )
        jobs = ", ".join(t.checks.get("job_files") or []) or "none"
        lines.append(
            f"| {t.arm} | {t.trial} | {_fmt(t.rewards.get('reward'))} | {_fmt(t.agent_seconds, 'sec')} "
            f"| {jobs} | {sim_text} | {t.exception or ''} |"
        )
    return "\n".join(lines) + "\n"
