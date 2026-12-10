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


# Harbor exception types by who caused them. A trial that ends in an exception
# usually has no verifier score; it still counts as an attempt that did not pass.
_AGENT_FAILURES = ("AgentTimeoutError", "NonZeroAgentExitCodeError")
# Agent setup installs the agent CLI in the environment before the agent runs,
# so a setup timeout says nothing about the agent or the skills.
_INFRASTRUCTURE_HINTS = (
    "AgentSetup",
    "Environment",
    "Docker",
    "Build",
    "Healthcheck",
    "Verifier",
    "Upload",
    "Download",
    "RateLimit",
    "Api",
    "Provider",
    "Network",
)


def failure_kind(exception: str | None) -> str | None:
    """'agent', 'infrastructure', or 'other' for a Harbor exception type."""
    if not exception:
        return None
    if any(hint in exception for hint in _INFRASTRUCTURE_HINTS):
        return "infrastructure"
    if exception in _AGENT_FAILURES or exception.startswith("Agent"):
        return "agent"
    return "other"


def _pass_count(items: list[TrialEvidence], score: str) -> int:
    """Passes among valid rewards only; Harbor-invalidated rewards never pass."""
    return sum(1 for t in items if (t.valid_rewards.get(score) or 0) >= 1)


def summarize(trials: list[TrialEvidence]) -> dict:
    """Per arm. Score rates are passes out of ALL attempted trials: a trial with
    no score (it ended in an exception) counts as not passing."""
    scores = score_keys(trials)
    summary = {}
    for arm in ARMS:
        items = [t for t in trials if t.arm == arm]
        attempted = len(items)
        kinds = [failure_kind(t.exception) for t in items]
        summary[arm] = {
            "trials": attempted,
            "scored": sum(1 for t in items if t.valid_rewards),
            "exceptions": sum(1 for t in items if t.exception),
            "agent_failures": kinds.count("agent"),
            "infrastructure_failures": kinds.count("infrastructure"),
            "other_failures": kinds.count("other"),
            **{f"{s}_passes": _pass_count(items, s) for s in scores},
            **{s: (_pass_count(items, s) / attempted if attempted else None) for s in scores},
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
    if source.get("type") == "release":
        revision = f" (release {source.get('version')}, PyPI; skills from tag {source.get('tag')})"

    lines = [
        f"# Skill uplift: {lock.get('display_name', 'SDK')} · {first.task}",
        "",
        f"- Agent: {first.agent} {first.agent_version or ''} · model: {first.model or 'agent default'}",
        f"- SDK: {wheels}{revision}",
        f"- Trials: baseline {base['trials']}, with skills {skill['trials']}",
        "- Check rates are passes out of attempted trials; a trial without a valid score (none written, or "
        "invalidated by Harbor, e.g. after a rate limit) counts as not passing.",
        "",
        "| Measure | Baseline | With skills | Change |",
        "|---|---:|---:|---:|",
    ]
    def rate(arm: dict, key: str) -> str:
        if not arm["trials"]:
            return "n/a"
        return f"{arm[f'{key}_passes']}/{arm['trials']} ({_fmt(arm[key], 'pct')})"

    for key in score_keys(trials):
        lines.append(f"| {plugin.label(key)} | {rate(base, key)} | {rate(skill, key)} | {_delta(base[key], skill[key], 'pct')} |")
    for label, key, kind in COST_ROWS:
        lines.append(
            f"| {label} | {_fmt(base[key], kind)} | {_fmt(skill[key], kind)} | {_delta(base[key], skill[key], kind)} |"
        )
    lines.append(
        f"| Trials without a valid score | {base['trials'] - base['scored']} | {skill['trials'] - skill['scored']} | |"
    )
    lines.append(f"| Agent failures (e.g. timeout) | {base['agent_failures']} | {skill['agent_failures']} | |")
    lines.append(
        f"| Infrastructure failures | {base['infrastructure_failures']} | {skill['infrastructure_failures']} | |"
    )
    if base["other_failures"] or skill["other_failures"]:
        lines.append(f"| Other errors | {base['other_failures']} | {skill['other_failures']} | |")

    lines += [
        "",
        "## Trials",
        "",
        "| Arm | Trial | Reward | Agent time | Details | Exception |",
        "|---|---|---:|---:|---|---|",
    ]
    for t in trials:
        lines.append(
            f"| {t.arm} | {t.trial} | {_fmt(t.rewards.get('reward'))}{'' if t.reward_valid else ' (invalid)'} "
            f"| {_fmt(t.agent_seconds, 'sec')} "
            f"| {plugin.describe_trial(t.checks)} | {t.exception or ''} |"
        )
    return "\n".join(lines) + "\n"
