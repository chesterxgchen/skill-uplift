"""Compare the baseline and with-skills arms of one run folder.

SDK-neutral: score rows come from whatever keys the task's verifier wrote to
reward.json, labelled and summarized by the SDK's report plugin. This is the
first, minimal report (outcomes, cost, per-trial facts); the "why" analysis
from agent-skills-bench will be ported onto the same TrialEvidence records.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from skill_uplift.loaders.harbor import ARMS, TrialEvidence, load_run
from skill_uplift.plugins import load_plugin

COST_ROWS = (
    ("Agent time", "agent_seconds", "sec"),
    ("Input tokens", "input_tokens", "int"),
    ("Output tokens", "output_tokens", "int"),
    ("Cost", "cost_usd", "usd"),
)


def _avg(values) -> float | None:
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def _fmt(value, kind: str = "num") -> str:
    if value is None:
        return "n/a"
    return {
        "pct": lambda v: f"{v * 100:.0f}%",
        "sec": lambda v: f"{v:.0f}s",
        "usd": lambda v: f"${v:.2f}",
        "int": lambda v: f"{v:,.0f}",
    }.get(kind, lambda v: f"{v:.2f}")(value)


def _delta(base, skill, kind: str) -> str:
    if base is None or skill is None:
        return ""
    diff = skill - base
    return {
        "pct": lambda d: f"{d * 100:+.0f} pts",
        "sec": lambda d: f"{d:+.0f}s",
        "usd": lambda d: f"{d:+.2f}",
    }.get(kind, lambda d: f"{d:+,.0f}")(diff)


def score_keys(trials: list[TrialEvidence]) -> list[str]:
    keys = {key for t in trials for key in t.rewards}
    return (["reward"] if "reward" in keys else []) + sorted(keys - {"reward"})


def summarize(trials: list[TrialEvidence]) -> dict:
    scores = score_keys(trials)
    summary = {}
    for arm in ARMS:
        items = [t for t in trials if t.arm == arm]
        summary[arm] = {
            "trials": len(items),
            "exceptions": sum(1 for t in items if t.exception),
            **{s: _avg(t.rewards.get(s) for t in items) for s in scores},
            **{key: _avg(getattr(t, key) for t in items) for _, key, _ in COST_ROWS},
        }
    return summary


def render(run_dir: Path) -> str:
    trials = load_run(run_dir)
    if not trials:
        return f"No trials found under {run_dir}\n"
    lock_path = run_dir / "sdk.lock.json"
    lock = json.loads(lock_path.read_text()) if lock_path.is_file() else {}
    plugin = load_plugin(lock.get("sdk"))
    summary = summarize(trials)
    base, skill = summary["baseline"], summary["with_skills"]
    first = trials[0]
    source = lock.get("source", {})
    wheels = ", ".join(w["name"] for w in lock.get("wheels", [])) or "unknown"
    revision = f" ({source['commit'][:12]})" if source.get("commit") else ""

    lines = [
        f"# Skill uplift: {lock.get('display_name', 'SDK')} · {first.task}",
        "",
        f"- Agent: {first.agent} {first.agent_version or ''} · model: {first.model or 'agent default'}",
        f"- SDK: {wheels}{revision}",
        f"- Trials: baseline {base['trials']}, with skills {skill['trials']}",
        "",
        "| Measure | Baseline | With skills | Change |",
        "|---|---:|---:|---:|",
    ]
    for key in score_keys(trials):
        lines.append(
            f"| {plugin.label(key)} | {_fmt(base[key], 'pct')} | {_fmt(skill[key], 'pct')} "
            f"| {_delta(base[key], skill[key], 'pct')} |"
        )
    for label, key, kind in COST_ROWS:
        lines.append(
            f"| {label} | {_fmt(base[key], kind)} | {_fmt(skill[key], kind)} | {_delta(base[key], skill[key], kind)} |"
        )
    lines.append(f"| Exceptions | {base['exceptions']} | {skill['exceptions']} | |")

    lines += [
        "",
        "## Trials",
        "",
        "| Arm | Trial | Reward | Agent time | Details | Exception |",
        "|---|---|---:|---:|---|---|",
    ]
    for t in trials:
        lines.append(
            f"| {t.arm} | {t.trial} | {_fmt(t.rewards.get('reward'))} | {_fmt(t.agent_seconds, 'sec')} "
            f"| {plugin.describe_trial(t.checks)} | {t.exception or ''} |"
        )
    return "\n".join(lines) + "\n"
