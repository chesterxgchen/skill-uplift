"""Every trial of a run, for the full report (RUN/bench/metrics_report.*).

The engine's own analysis compares one trial per arm. This covers all of them:
per trial its checks, graded scores, cost and work, and why it failed; per arm
the averages. Built from the Harbor trials and the scoring module, so it shows
the same numbers as report.md and the sweep summary.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

ARMS = (("baseline", "No skills baseline"), ("with_skills", "With skills"))


def _record_dirs(run_dir: Path) -> dict[str, Path]:
    """Trial name -> its bench record folder (from harbor_source.json)."""
    found = {}
    for source in (run_dir / "bench" / "records").glob("**/harbor_source.json"):
        try:
            found[Path(json.loads(source.read_text())["trial_dir"]).name] = source.parent
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return found


def _unrecovered_failures(record_dir: Path | None, limit: int = 3) -> list[str]:
    """Commands that failed and were never recovered, from the engine's analysis."""
    if record_dir is None or not (record_dir / "agent_events.jsonl").is_file():
        return []
    from skill_uplift.analysis.harness.sdks.nvflare import _logic

    run = {"agent_events_text": (record_dir / "agent_events.jsonl").read_text(errors="replace")}
    rows = [r for r in _logic.command_failure_rows(run) if r.get("recovery") == "not recovered in this run"]
    return [f"`{r['command']}` (exit {r['exit']}): {r['root_cause']}" for r in rows[:limit]]


def _phases(record_dir: Path | None) -> dict | None:
    """Commands and time per phase of one trial, from the same breakdown as why.json."""
    if record_dir is None:
        return None
    from skill_uplift import why

    found = why.trial_breakdown(record_dir)
    if found is None:
        return None
    return {p: {"commands": v["commands"], "seconds": round(v["seconds"], 1)}
            for p, v in found["phases"].items() if v["commands"] or v["seconds"] >= 1}


def phase_text(phases: dict | None) -> str:
    """Commands per phase, in the fixed phase order: 'read skills 9, explore 6, ...'."""
    from skill_uplift.why import PHASES

    if not phases:
        return "n/a"
    return ", ".join(f"{p} {phases[p]['commands']}" for p in PHASES if phases.get(p, {}).get("commands"))


# One fixed hue per phase, in phase order (Okabe-Ito, colorblind-safe); "other" is grey.
PHASE_COLORS = {
    "read skills": "#0072B2", "explore": "#56B4E9", "install": "#E69F00", "write": "#009E73",
    "run and validate": "#CC79A7", "recover": "#D55E00", "other": "#9AA0A6",
}


def phase_bar(phases: dict | None, most: int = 0) -> str:
    """A stacked bar of the trial's commands by phase, as long as its share of the run's longest trial
    (most), so trials compare; each segment's tooltip gives commands and time."""
    from skill_uplift.why import PHASES

    total = sum(v["commands"] for v in (phases or {}).values())
    if not total:
        return '<span class="pb-na">n/a</span>'
    segs = []
    for p in PHASES:
        v = (phases or {}).get(p)
        if not v or not v["commands"]:
            continue
        tip = f"{p}: {v['commands']} commands, {v['seconds']:.0f}s"
        segs.append(f'<span class="pb-seg" style="flex:{v["commands"]};background:{PHASE_COLORS[p]}" '
                    f'title="{html.escape(tip)}" aria-label="{html.escape(tip)}"></span>')
    label = html.escape(phase_text(phases))
    width = 100 * total / max(most, total)
    return (f'<span class="pb" style="width:{width:.0f}%" role="img" '
            f'aria-label="Commands by phase: {label}">{"".join(segs)}</span>')


PHASE_CSS = (
    "<style>.pb{display:flex;gap:2px;max-width:100%;height:10px}td.pbc{width:170px;min-width:120px}"
    ".pb-seg{min-width:3px;height:100%;border-radius:2px}.pb-na{color:var(--muted)}"
    ".pb-legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12px;color:var(--muted);margin:2px 0 8px}"
    ".pb-legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}"
    "</style>"
)


def collect(run_dir: Path) -> dict | None:
    """Per trial and per arm; None when the run has no trials."""
    from skill_uplift.loaders.harbor import load_run
    from skill_uplift.plugins import load_plugin, source_unmodified_policy
    from skill_uplift.scoring import score_run

    trials = load_run(run_dir)
    if not trials:
        return None
    lock_path = run_dir / "sdk.lock.json"
    lock = json.loads(lock_path.read_text()) if lock_path.is_file() else {}
    plugin = load_plugin(lock.get("sdk"))
    source_policy = source_unmodified_policy(run_dir)
    graded = score_run(trials, run_dir)
    scores = {s.trial: s for s in graded["trials"]}
    records = _record_dirs(run_dir)
    from skill_uplift import measurable

    # As scoring and why.json: one trial whose commands could not be read makes every
    # trial's phases and failed-command lists unmeasured, so trials compare on one scale.
    readable = all(measurable.readable(measurable.share(r)) for r in records.values())
    rows = []
    for t in trials:
        s = scores[t.trial]
        passed = (t.valid_rewards.get("reward") or 0) >= 1
        source_required = source_policy if source_policy is not None else not passed
        failed = [plugin.label(k) for k, v in sorted(t.valid_rewards.items())
                  if k != "reward" and not v and not passed
                  and (k != "source_unmodified" or source_required)]
        tokens = None if t.input_tokens is None and t.output_tokens is None else (t.input_tokens or 0) + (t.output_tokens or 0)
        why = []
        if t.exception:
            why.append(f"agent or infrastructure failure: {t.exception}")
        elif not t.reward_valid:
            why.append("the verifier wrote no valid score")
        edited = ((s.graded or {}).get("source_edits") or {}).get("files") or []
        if failed:
            text = "failed checks: " + ", ".join(failed)
            if edited and plugin.label("source_unmodified") in failed:
                text += f" (edited {', '.join(edited[:4])})"
            why.append(text)
        if edited and plugin.label("source_unmodified") not in failed:
            why.append(f"edited the user's files (lowers the overall score): {', '.join(edited[:4])}")
        if s.outcome_reason:
            why.append(s.outcome_reason)
        # Outcome parts that cost points (e.g. "privacy: exact min/max published"),
        # not the overall-score notes (code review, time, retries...).
        why += [
            f"{name}: {part['reason']}"
            for name, part in (s.parts or {}).items()
            if part.get("applies", True) and part.get("reason") and part.get("score") not in (None, 1)
        ][:3]
        if not t.succeeded and readable:
            why += [f"unrecovered: {f}" for f in _unrecovered_failures(records.get(t.trial))]
        phases = _phases(records.get(t.trial)) if readable else None
        rows.append(
            {
                "arm": t.arm,
                "trial": t.trial,
                # The short report's definition: the verifier's valid reward
                # (an agent exception is listed under why, not counted twice).
                "passed": (t.valid_rewards.get("reward") or 0) >= 1,
                "failed_checks": failed,
                "outcome": s.outcome,
                "skill_quality": s.skill_quality,
                "overall": s.overall,
                "seconds": t.agent_seconds,
                "tokens": tokens,
                "cost": t.cost_usd,
                "commands": s.process.get("commands"),
                "retries": s.process.get("retries"),
                "source_modified": s.source_modified,
                "why": why,
                # Commands and time per phase (docs/design.md, "Why an arm differs"); None without records.
                "phases": phases,
            }
        )
    from skill_uplift.report import graded_means

    means = graded_means(graded)
    arms = {}
    for arm, _ in ARMS:
        items = [r for r in rows if r["arm"] == arm]
        arms[arm] = {"trials": len(items), "passed": sum(r["passed"] for r in items)}
        # Graded scores, commands and retries: the short report's own aggregation
        # (graded scores over measured trials; commands and retries n/a when any trial's is).
        for key in ("outcome", "skill_quality", "overall", "commands", "retries"):
            arms[arm][key] = means[(arm, key)]
        for key in ("outcome", "skill_quality", "overall"):
            arms[arm][f"{key}_measured"] = means[(arm, f"{key}_measured")]
        for key in ("seconds", "tokens", "cost"):
            # Recorded measurements only, as in the short report.
            values = [r[key] for r in items if r[key] is not None]
            arms[arm][key] = sum(values) / len(values) if values else None
    return {"trials": rows, "arms": arms}


def _fmt(value, kind: str = "num") -> str:
    if value is None:
        return "n/a"
    if kind == "sec":
        return f"{value:.0f}s"
    if kind == "usd":
        return f"${value:.2f}"
    if kind == "big":
        for size, suffix in ((1e6, "M"), (1e3, "K")):
            if value >= size:
                return f"{value / size:.3g}{suffix}"
        return f"{value:.0f}"
    if kind == "cnt":
        return f"{value:.1f}" if not float(value).is_integer() else f"{value:.0f}"
    return f"{value:.2f}"


COLUMNS = (
    ("Outcome", "outcome", "num"),
    ("Skill quality", "skill_quality", "num"),
    ("Overall", "overall", "num"),
    ("Time", "seconds", "sec"),
    ("Tokens", "tokens", "big"),
    ("Cost", "cost", "usd"),
    ("Commands", "commands", "cnt"),
    ("Retries", "retries", "cnt"),
)

PHASE_NOTE = (
    "Commands by phase: every command of the trial in one phase (read skills, explore, install, write, "
    "run and validate, recover, other), as in report.md's \"Why the arms differ\"."
)

NOTE = (
    "Every trial of this run. The sections below the run cards compare one trial per arm; "
    "these averages and rows cover all trials, with the same scores as report.md."
)


def _arm_value(a: dict, key: str, kind: str) -> str:
    """An arm average, labelled when it covers only some of the arm's trials."""
    measured = a.get(f"{key}_measured")
    if a[key] is None or measured is None or measured >= a["trials"]:
        return _fmt(a[key], kind)
    return f"{_fmt(a[key], kind)} ({measured} of {a['trials']} measured)"


def markdown(data: dict) -> str:
    head = "| Arm | Passed | " + " | ".join(c[0] for c in COLUMNS) + " |"
    sep = "|---|---:|" + "---:|" * len(COLUMNS)
    lines = ["## All Trials", "", NOTE, "", "### Arm averages", "", head, sep]
    for arm, label in ARMS:
        a = data["arms"][arm]
        values = " | ".join(_arm_value(a, k, f) for _, k, f in COLUMNS)
        lines.append(f"| {label} | {a['passed']}/{a['trials']} | {values} |")
    lines += ["", "### Trials", "", PHASE_NOTE, "",
              "| Arm | Trial | Result | " + " | ".join(c[0] for c in COLUMNS) + " | Commands by phase | Why |",
              "|---|---|---|" + "---:|" * len(COLUMNS) + "---|---|"]
    for r in data["trials"]:
        why = "; ".join(r["why"]).replace("|", "/") if not r["passed"] or r["why"] else ""
        lines.append(
            f"| {dict(ARMS)[r['arm']]} | {r['trial']} | {'pass' if r['passed'] else 'fail'} | "
            + " | ".join(_fmt(r[k], f) for _, k, f in COLUMNS)
            + f" | {phase_text(r.get('phases'))} | {why} |"
        )
    return "\n".join(lines)


def html_section(data: dict) -> str:
    e = html.escape
    num_heads = "".join(f'<th class="n">{e(c[0])}</th>' for c in COLUMNS)
    arm_rows = "".join(
        f"<tr><td>{e(label)}</td><td class=\"n\">{data['arms'][arm]['passed']}/{data['arms'][arm]['trials']}</td>"
        + "".join(f'<td class="n">{e(_arm_value(data["arms"][arm], k, f))}</td>' for _, k, f in COLUMNS)
        + "</tr>"
        for arm, label in ARMS
    )
    trial_rows = []
    most = max((sum(v["commands"] for v in (r.get("phases") or {}).values()) for r in data["trials"]), default=0)
    for r in data["trials"]:
        pill = '<span class="pill s-pass">pass</span>' if r["passed"] else '<span class="pill s-fail">fail</span>'
        why = ""
        if r["why"]:
            items = "".join(f"<li>{e(w)}</li>" for w in r["why"])
            why = f'<tr class="why"><td></td><td colspan="{len(COLUMNS) + 3}"><ul>{items}</ul></td></tr>'
        trial_rows.append(
            f"<tr><td>{e(dict(ARMS)[r['arm']])}</td><td><code>{e(r['trial'])}</code></td><td>{pill}</td>"
            + "".join(f'<td class="n">{e(_fmt(r[k], f))}</td>' for _, k, f in COLUMNS)
            + f'<td class="pbc">{phase_bar(r.get("phases"), most)}</td>'
            + "</tr>"
            + why
        )
    from skill_uplift.why import PHASES

    legend = '<div class="pb-legend">' + "".join(
        f'<span><i style="background:{PHASE_COLORS[p]}"></i>{e(p)}</span>' for p in PHASES) + "</div>"
    return (
        PHASE_CSS
        + f'<h2>All Trials</h2><p class="note">{e(NOTE)}</p>'
        f'<div class="panel"><h3>Arm averages</h3><table><thead><tr><th>Arm</th><th class="n">Passed</th>{num_heads}'
        f"</tr></thead><tbody>{arm_rows}</tbody></table>"
        f'<h3>Trials</h3><p class="note">{e(PHASE_NOTE)}</p>{legend}'
        f'<table class="trials"><thead><tr><th>Arm</th><th>Trial</th><th>Result</th>{num_heads}'
        f"<th>Commands by phase</th></tr></thead>"
        f"<tbody>{''.join(trial_rows)}</tbody></table></div>"
    )
