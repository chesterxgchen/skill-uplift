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


def collect(run_dir: Path) -> dict | None:
    """Per trial and per arm; None when the run has no trials."""
    from skill_uplift.loaders.harbor import load_run
    from skill_uplift.plugins import load_plugin
    from skill_uplift.scoring import score_run

    trials = load_run(run_dir)
    if not trials:
        return None
    lock_path = run_dir / "sdk.lock.json"
    lock = json.loads(lock_path.read_text()) if lock_path.is_file() else {}
    plugin = load_plugin(lock.get("sdk"))
    graded = score_run(trials, run_dir)
    scores = {s.trial: s for s in graded["trials"]}
    records = _record_dirs(run_dir)
    rows = []
    for t in trials:
        s = scores[t.trial]
        failed = [plugin.label(k) for k, v in sorted(t.valid_rewards.items()) if k != "reward" and not v]
        tokens = None if t.input_tokens is None and t.output_tokens is None else (t.input_tokens or 0) + (t.output_tokens or 0)
        why = []
        if t.exception:
            why.append(f"agent or infrastructure failure: {t.exception}")
        elif not t.reward_valid:
            why.append("the verifier wrote no valid score")
        if failed:
            edited = ((s.graded or {}).get("source_edits") or {}).get("files") or []
            text = "failed checks: " + ", ".join(failed)
            if edited and plugin.label("source_unmodified") in failed:
                text += f" (edited {', '.join(edited[:4])})"
            why.append(text)
        if s.outcome_reason:
            why.append(s.outcome_reason)
        # Outcome parts that cost points (e.g. "privacy: exact min/max published"),
        # not the overall-score notes (code review, time, retries...).
        why += [
            f"{name}: {part['reason']}"
            for name, part in (s.parts or {}).items()
            if part.get("applies", True) and part.get("reason") and part.get("score") not in (None, 1)
        ][:3]
        if not t.succeeded:
            why += [f"unrecovered: {f}" for f in _unrecovered_failures(records.get(t.trial))]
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
            }
        )
    from skill_uplift.report import graded_means

    means = graded_means(graded)
    arms = {}
    for arm, _ in ARMS:
        items = [r for r in rows if r["arm"] == arm]
        arms[arm] = {"trials": len(items), "passed": sum(r["passed"] for r in items)}
        # Graded scores, commands and retries: the short report's own aggregation
        # (n/a when any trial's value is n/a).
        for key in ("outcome", "skill_quality", "overall", "commands", "retries"):
            arms[arm][key] = means[(arm, key)]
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

NOTE = (
    "Every trial of this run. The sections below the run cards compare one trial per arm; "
    "these averages and rows cover all trials, with the same scores as report.md."
)


def markdown(data: dict) -> str:
    head = "| Arm | Passed | " + " | ".join(c[0] for c in COLUMNS) + " |"
    sep = "|---|---:|" + "---:|" * len(COLUMNS)
    lines = ["## All Trials", "", NOTE, "", "### Arm averages", "", head, sep]
    for arm, label in ARMS:
        a = data["arms"][arm]
        lines.append(f"| {label} | {a['passed']}/{a['trials']} | " + " | ".join(_fmt(a[k], f) for _, k, f in COLUMNS) + " |")
    lines += ["", "### Trials", "", "| Arm | Trial | Result | " + " | ".join(c[0] for c in COLUMNS) + " | Why |",
              "|---|---|---|" + "---:|" * len(COLUMNS) + "---|"]
    for r in data["trials"]:
        why = "; ".join(r["why"]).replace("|", "/") if not r["passed"] or r["why"] else ""
        lines.append(
            f"| {dict(ARMS)[r['arm']]} | {r['trial']} | {'pass' if r['passed'] else 'fail'} | "
            + " | ".join(_fmt(r[k], f) for _, k, f in COLUMNS)
            + f" | {why} |"
        )
    return "\n".join(lines)


def html_section(data: dict) -> str:
    e = html.escape
    num_heads = "".join(f'<th class="n">{e(c[0])}</th>' for c in COLUMNS)
    arm_rows = "".join(
        f"<tr><td>{e(label)}</td><td class=\"n\">{data['arms'][arm]['passed']}/{data['arms'][arm]['trials']}</td>"
        + "".join(f'<td class="n">{e(_fmt(data["arms"][arm][k], f))}</td>' for _, k, f in COLUMNS)
        + "</tr>"
        for arm, label in ARMS
    )
    trial_rows = []
    for r in data["trials"]:
        pill = '<span class="pill s-pass">pass</span>' if r["passed"] else '<span class="pill s-fail">fail</span>'
        why = ""
        if r["why"]:
            items = "".join(f"<li>{e(w)}</li>" for w in r["why"])
            why = f'<tr class="why"><td></td><td colspan="{len(COLUMNS) + 2}"><ul>{items}</ul></td></tr>'
        trial_rows.append(
            f"<tr><td>{e(dict(ARMS)[r['arm']])}</td><td><code>{e(r['trial'])}</code></td><td>{pill}</td>"
            + "".join(f'<td class="n">{e(_fmt(r[k], f))}</td>' for _, k, f in COLUMNS)
            + "</tr>"
            + why
        )
    return (
        f'<h2>All Trials</h2><p class="note">{e(NOTE)}</p>'
        f'<div class="panel"><h3>Arm averages</h3><table><thead><tr><th>Arm</th><th class="n">Passed</th>{num_heads}'
        f"</tr></thead><tbody>{arm_rows}</tbody></table>"
        f'<h3>Trials</h3><table class="trials"><thead><tr><th>Arm</th><th>Trial</th><th>Result</th>{num_heads}</tr></thead>'
        f"<tbody>{''.join(trial_rows)}</tbody></table></div>"
    )
