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
from skill_uplift.scoring import score_run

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
        "cnt": lambda v: f"{v:.1f}",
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


def graded_means(graded: dict) -> dict:
    """Per arm: mean outcome, skill quality and overall over the trials that
    have the score (None when none has it), with that count as
    (arm, key + "_measured"); mean commands and retries (None when any trial's
    value is n/a); and trials that edited the source."""
    out = {}
    for arm in ARMS:
        items = [s for s in graded["trials"] if s.arm == arm]
        for key in ("outcome", "skill_quality", "overall"):
            # A trial left n/a (e.g. a model the evaluator cannot measure) stays
            # n/a itself; the arm averages the trials that were measured.
            values = [v for v in (getattr(s, key) for s in items) if v is not None]
            out[(arm, key)] = mean(values) if values else None
            out[(arm, f"{key}_measured")] = len(values)
        for key in ("commands", "retries"):
            values = [s.process.get(key) for s in items]
            out[(arm, key)] = mean(values) if items and None not in values else None
        out[(arm, "source_modified")] = sum(s.source_modified for s in items)
    return out


def measured_mean(means: dict, arm: str, key: str, trials: int) -> str:
    """A graded mean, labelled when it covers only some of the arm's trials."""
    value, measured = means[(arm, key)], means[(arm, f"{key}_measured")]
    if value is None or measured >= trials:
        return _fmt(value)
    return f"{_fmt(value)} ({measured} of {trials} measured)"


def render(run_dir: Path, why_current: bool = True) -> str:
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
    graded = score_run(trials, run_dir)
    means = graded_means(graded)
    for label, key in (
        ("Outcome score (mean, 0-1)", "outcome"),
        ("Skill quality (mean, 0-1)", "skill_quality"),
        ("Overall score (mean, 0-1)", "overall"),
    ):
        b, k = means[("baseline", key)], means[("with_skills", key)]
        change = f"{k - b:+.2f}" if b is not None and k is not None else ""
        lines.append(f"| {label} | {measured_mean(means, 'baseline', key, base['trials'])} "
                     f"| {measured_mean(means, 'with_skills', key, skill['trials'])} | {change} |")
    for label, key in (("Commands (mean)", "commands"), ("Retries (mean)", "retries")):
        b, k = means[("baseline", key)], means[("with_skills", key)]
        change = f"{k - b:+.1f}" if b is not None and k is not None else ""
        lines.append(f"| {label} | {_fmt(b, 'cnt')} | {_fmt(k, 'cnt')} | {change} |")
    lines.append(
        f"| Trials that modified the source (note) | {means[('baseline', 'source_modified')]} "
        f"| {means[('with_skills', 'source_modified')]} | |"
    )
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
    lines += _graded_section(graded)
    lines += gates_section(run_dir)
    lines += why_section(run_dir, why_current)
    return "\n".join(lines) + "\n"


def why_section(run_dir: Path, why_current: bool = True) -> list[str]:
    """The Why, and the model suggestions only for a breakdown this report rebuilt:
    when it could not (e.g. a read-only folder), earlier suggestions may describe older data."""
    from skill_uplift import why, why_judge

    lines = why.markdown(why.load(run_dir))
    if why_current:
        lines += why_judge.markdown(why_judge.load(run_dir))
    return lines


def gates_section(run_dir: Path) -> list[str]:
    """SkillEvaluator Tier-1 on the skills this run injected: reported, never scored."""
    from skill_uplift import skill_gates

    data = skill_gates.load(run_dir)
    lines = ["", "## Skill gates (SkillEvaluator Tier-1)", ""]
    if data is None:
        return lines + ["Not run for this run (`uplift rescore RUN --gates`)."]
    c = skill_gates.counts(data)
    lines.append(
        f"SkillEvaluator {data.get('version')} Tier-1, static checks with no LLM, on the {c['skills']} skills this "
        "run injected. **Security** covers the security scan, secrets, code risk, PII, Unicode smuggling, dependency "
        "audit and code integrity; **quality** covers schema, the quality score, script lint, license and harness "
        "compatibility. Gates are reported, never scored."
    )
    lines += [
        "",
        f"- Security: **{c['security_passed']} of {c['skills']}** skills passed",
        f"- Quality: **{c['quality_passed']} of {c['skills']}** skills passed",
        "",
        "| Skill | Security | Quality | Quality score | Critical | High | Medium | Notes |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for skill in data["skills"]:
        sev = skill.get("severity_counts") or {}
        q = skill.get("quality") or {}
        score = f"{q['score']:.0f} ({q.get('grade') or '-'})" if isinstance(q.get("score"), (int, float)) else "n/a"
        failed_checks = (skill.get("security") or {}).get("failed_checks", []) + q.get("failed_checks", [])
        note = ", ".join(failed_checks or skill.get("failed_checks") or []) or skill_gates.short_reason(skill)
        lines.append(
            f"| {skill['name']} | {skill_gates.area_status(skill, 'security')} | {skill_gates.area_status(skill, 'quality')} "
            f"| {score} | {sev.get('critical', 0)} | {sev.get('high', 0)} | {sev.get('medium', 0)} | {note} |"
        )
    findings = [(s["name"], f) for s in data["skills"] for f in s.get("top_findings") or [] if f["severity"] in ("critical", "high")]
    if findings:
        lines += ["", "Critical and high findings:", ""]
        for name, f in findings:
            where = f"{f['file']}:{f['line']}" if f.get("line") else f.get("file", "")
            area = f" {f['area']}" if f.get("area") else ""
            lines.append(f"- **{name}** ({f['severity']}{area}) {f['check']}: {f['message']} (`{where}`)")
            if f.get("suggestion"):
                lines.append(f"  - Suggested fix (SkillEvaluator): {skill_gates.short_suggestion(f['suggestion'])}")
    return lines


def _part(p: dict) -> str:
    return "dropped" if not p.get("applies", True) else _fmt(p.get("score"))


def _count(process: dict, key: str, part: dict) -> str:
    """Raw count and its score, e.g. "53 (0.64)"."""
    if process.get(key) is None:
        return "n/a"
    return f"{process[key]} ({_part(part)})"


def _graded_section(graded: dict) -> list[str]:
    w = graded["weights"]
    review = graded.get("code_review")
    lines = [
        "",
        "## Graded scores",
        "",
        f"Scoring version {graded['scoring_version']}: overall = "
        + ", ".join(f"{name} {weight:g}" for name, weight in w.items())
        + ". Skill quality = " + ", ".join(graded["skill_quality_parts"]) + " (weighted as in overall); a retry costs 0.1, none costs nothing. "
        + "Time, tokens and commands are scored against the best trial that passed every outcome gate; "
        + "a retry is a job run after the first, or a failed command that is not a job run. Source edits never change the outcome; they cost the source-unmodified part of overall. "
        + (
            f"Code quality: blind agent review ({review.get('reviewer', 'unknown reviewer')})."
            if review
            else "Code quality: deterministic metrics (no agent review recorded)."
        ),
        "",
        "| Arm | Trial | Outcome | Skill quality | Overall | Code | Time | Tokens | Commands | Retries | Layout | Notes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in graded["trials"]:
        p = s.overall_parts
        why = "; ".join(([s.outcome_reason] if s.outcome_reason else []) + s.reasons)
        lines.append(
            f"| {s.arm} | {s.trial} | {_fmt(s.outcome)} | {_fmt(s.skill_quality)} | {_fmt(s.overall)} "
            f"| {_part(p.get('code_quality', {}))} | {_part(p.get('time', {}))} | {_part(p.get('tokens', {}))} "
            f"| {_count(s.process, 'commands', p.get('commands', {}))} | {_count(s.process, 'retries', p.get('retries', {}))} "
            f"| {_part(p.get('layout', {}))} | {why.replace('|', '/')} |"
        )
    return lines
