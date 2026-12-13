"""HTML version of the sweep summary: an overview first, then one section per
category (result accuracy, skill quality, code, notes), then the runs.

Built from summary.collect(), so it shows the same numbers as the markdown.
Self-contained: inline CSS, no scripts, light and dark themes.
"""

from __future__ import annotations

import html
import os
from pathlib import Path

from skill_uplift.report import _fmt

ARMS = ("baseline", "with_skills")
WEIGHT_LABELS = {
    "outcome": "Outcome",
    "time": "Time",
    "tokens": "Tokens",
    "commands": "Commands",
    "retries": "Retries",
    "code_quality": "Code quality",
    "source_unmodified": "Source unmodified",
    "layout": "Layout",
}

CSS = """
:root { --bg:#f7f8f6; --card:#fff; --fg:#1c211d; --muted:#5d665f; --line:#dfe3dd;
  --good:#1f7a43; --good-bg:#e3f3e8; --bad:#a63a2b; --bad-bg:#f8e4e0; --head:#eef1ec; --accent:#3d6b4f; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg:#141815; --card:#1c211d; --fg:#e6ebe6;
  --muted:#9aa59c; --line:#2f3731; --good:#7fd19c; --good-bg:#1d3325; --bad:#f19a8b; --bad-bg:#3a221e; --head:#232a25;
  --accent:#8fc4a2; color-scheme: dark } }
:root[data-theme="dark"] { --bg:#141815; --card:#1c211d; --fg:#e6ebe6; --muted:#9aa59c; --line:#2f3731;
  --good:#7fd19c; --good-bg:#1d3325; --bad:#f19a8b; --bad-bg:#3a221e; --head:#232a25; --accent:#8fc4a2; color-scheme: dark }
body { background:var(--bg); color:var(--fg); margin:0;
  font:14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif; }
main { max-width:1200px; margin:0 auto; padding-block:24px 48px;
  padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); }
h1 { font-size:24px; margin:0 0 4px; } h2 { font-size:18px; margin:32px 0 8px; text-wrap:balance; }
.sub, .note { color:var(--muted); } .note { font-size:13px; max-width:75ch; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit, minmax(170px, 1fr)); gap:12px; margin:20px 0; }
.tile { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:12px 14px; }
.tile .label { color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.04em; }
.tile .value { font-size:22px; font-weight:600; font-variant-numeric:tabular-nums; }
.tile .from { color:var(--muted); font-size:13px; }
.scroll + .scroll { margin-top:12px; }
.scroll { overflow-x:auto; background:var(--card); border:1px solid var(--line); border-radius:8px; }
table { border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; }
th, td { padding:6px 10px; border-bottom:1px solid var(--line); text-align:right; white-space:nowrap; }
th { background:var(--head); font-weight:600; font-size:12px; }
th.group { text-align:center; border-left:1px solid var(--line); }
td.l, th.l { text-align:left; } td.sep, th.sep { border-left:1px solid var(--line); }
tr:last-child td { border-bottom:none; }
.d { display:inline-block; min-width:52px; padding:1px 6px; border-radius:4px; font-size:12px; text-align:center; }
.good { color:var(--good); background:var(--good-bg); } .bad { color:var(--bad); background:var(--bad-bg); }
.flat { color:var(--muted); }
ul.attn { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:10px 14px 10px 32px; margin:0; }
ul.attn li { margin:2px 0; }
a { color:var(--accent); }
"""


def _e(value) -> str:
    return html.escape(str(value))


def _delta(base, skill, kind: str, lower_is_better: bool = False) -> str:
    """A change badge: green when skills improve on the baseline, red when worse."""
    if base is None or skill is None:
        return '<span class="d flat">n/a</span>'
    diff = skill - base
    text = {
        "score": f"{diff:+.2f}",
        "pct": f"{diff * 100:+.0f} pts",
        "sec": f"{diff:+.0f}s",
        "cnt": f"{diff:+.1f}",
        "usd": f"{diff:+.2f}",
        "rel": f"{diff / base * 100:+.0f}%" if base else "n/a",
    }[kind]
    if text.lstrip("+-").rstrip("%spt ").strip("0.") == "":  # rounds to no change
        return f'<span class="d flat">{_e(text)}</span>'
    better = diff < 0 if lower_is_better else diff > 0
    arrow = "▲" if diff > 0 else "▼"
    return f'<span class="d {"good" if better else "bad"}">{arrow} {_e(text)}</span>'


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _pair_table(tasks: list[dict], columns: list[tuple]) -> str:
    """One row per task; each column shows baseline, skills and the change.

    columns: (header, key, fmt_kind, delta_kind, lower_is_better)."""
    head1 = '<th class="l" rowspan="2">Task</th>' + "".join(
        f'<th class="group" colspan="3">{_e(c[0])}</th>' for c in columns
    )
    head2 = "".join('<th class="sep">Baseline</th><th>Skills</th><th>Change</th>' for _ in columns)
    body = []
    for t in tasks:
        b, k = t["arms"]["baseline"], t["arms"]["with_skills"]
        cells = [f'<td class="l">{_e(t["task"])}</td>']
        for _, key, kind, dkind, lower in columns:
            cells.append(
                f'<td class="sep">{_e(_fmt(b[key], kind))}</td><td>{_e(_fmt(k[key], kind))}</td>'
                f"<td>{_delta(b[key], k[key], dkind, lower)}</td>"
            )
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (
        f'<div class="scroll"><table><thead><tr>{head1}</tr><tr>{head2}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def _tile(label: str, base, skill, kind: str, dkind: str, lower: bool = False) -> str:
    return (
        f'<div class="tile"><div class="label">{_e(label)}</div>'
        f'<div class="value">{_e(_fmt(skill, kind))} {_delta(base, skill, dkind, lower)}</div>'
        f'<div class="from">baseline {_e(_fmt(base, kind))}</div></div>'
    )


def _attention(tasks: list[dict]) -> list[str]:
    items = []
    for t in tasks:
        b, k, name = t["arms"]["baseline"], t["arms"]["with_skills"], _e(t["task"])
        if b["tokens"] and k["tokens"] and k["tokens"] > b["tokens"]:
            items.append(
                f"<b>{name}</b>: skills used more tokens than baseline "
                f"({_e(_fmt(k['tokens'], 'int'))} vs {_e(_fmt(b['tokens'], 'int'))})"
            )
        if k["overall"] is not None and b["overall"] is not None and k["overall"] < b["overall"]:
            items.append(f"<b>{name}</b>: skills scored below baseline overall ({k['overall']:.2f} vs {b['overall']:.2f})")
        if k["outcome"] is not None and b["outcome"] is not None and k["outcome"] < b["outcome"]:
            items.append(f"<b>{name}</b>: skills outcome below baseline ({k['outcome']:.2f} vs {b['outcome']:.2f})")
        for arm, label in (("baseline", "baseline"), ("with_skills", "skills")):
            if t["arms"][arm]["outcome"] is None and t["arms"][arm]["trials"]:
                items.append(f"<b>{name}</b>: {label} outcome is n/a (a required part was not measured)")
        if t["gaps"]:
            items.append(f"<b>{name}</b>: with-skills checks that did not always pass: " + _e("; ".join(t["gaps"])))
        failures = b["failures"] + k["failures"]
        if failures:
            items.append(f"<b>{name}</b>: {failures} agent or infrastructure failure(s)")
    return items


def _link(out_dir: Path, target: Path, text: str) -> str:
    if not target.is_file():
        return ""
    return f'<a href="{_e(os.path.relpath(target, out_dir))}">{_e(text)}</a>'


def render_html(tasks: list[dict], out_dir: Path) -> str:
    commits = ", ".join(sorted({t["commit"] for t in tasks}))
    agents = ", ".join(sorted({t["agent"] for t in tasks}))
    weights = tasks[0]["weights"] if tasks else {}

    def paired(key: str) -> tuple:
        """Baseline and skills means over the same tasks: those measured in both
        arms, so a task with n/a in one arm never shifts only the other average.
        A zero token count is a missing measurement, not a value."""
        def ok(value):
            return value is not None and (key != "tokens" or value > 0)

        both = [t for t in tasks if ok(t["arms"]["baseline"][key]) and ok(t["arms"]["with_skills"][key])]
        return (
            _mean(t["arms"]["baseline"][key] for t in both),
            _mean(t["arms"]["with_skills"][key] for t in both),
        )

    def pass_rates() -> tuple:
        """Pass rate over all trials of the tasks that ran both arms."""
        both = [t for t in tasks if t["arms"]["baseline"]["trials"] and t["arms"]["with_skills"]["trials"]]

        def rate(arm):
            trials = sum(t["arms"][arm]["trials"] for t in both)
            passed = sum(round((t["arms"][arm]["pass_rate"] or 0) * t["arms"][arm]["trials"]) for t in both)
            return passed / trials if trials else None

        return rate("baseline"), rate("with_skills")

    tiles = "".join(
        [
            _tile("Pass rate", *pass_rates(), "pct", "pct"),
            _tile("Outcome", *paired("outcome"), "num", "score"),
            _tile("Skill quality", *paired("skill_quality"), "num", "score"),
            _tile("Overall", *paired("overall"), "num", "score"),
            _tile("Tokens per task", *paired("tokens"), "int", "rel", True),
            _tile("Retries per trial", *paired("retries"), "cnt", "cnt", True),
        ]
    )
    attention = _attention(tasks)
    attention_html = (
        '<ul class="attn">' + "".join(f"<li>{i}</li>" for i in attention) + "</ul>"
        if attention
        else '<p class="note">Nothing flagged.</p>'
    )

    overview = _pair_table(
        tasks,
        [
            ("Pass", "pass_rate", "pct", "pct", False),
            ("Outcome", "outcome", "num", "score", False),
            ("Skill quality", "skill_quality", "num", "score", False),
            ("Overall", "overall", "num", "score", False),
        ],
    )
    accuracy = _pair_table(
        tasks,
        [
            ("Pass", "pass_rate", "pct", "pct", False),
            ("Outcome", "outcome", "num", "score", False),
        ],
    )
    skill_quality = _pair_table(
        tasks,
        [
            ("Skill quality", "skill_quality", "num", "score", False),
            ("Time", "seconds", "sec", "sec", True),
            ("Tokens", "tokens", "int", "rel", True),
            ("Commands", "commands", "cnt", "cnt", True),
            ("Retries", "retries", "cnt", "cnt", True),
        ],
    )
    code = _pair_table(
        tasks,
        [
            ("Code quality", "code_quality", "num", "score", False),
            ("Layout", "layout", "num", "score", False),
        ],
    )
    notes = _pair_table(
        tasks,
        [
            ("Cost", "cost", "usd", "usd", True),
            ("Source modified (trials)", "source_modified", "int", "cnt", True),
            ("Failures", "failures", "int", "cnt", True),
        ],
    )
    gap_rows = "".join(
        f'<tr><td class="l">{_e(t["task"])}</td><td class="l">{_e("; ".join(t["gaps"]))}</td></tr>'
        for t in tasks
        if t["gaps"]
    )
    gaps = (
        '<div class="scroll"><table><thead><tr><th class="l">Task</th><th class="l">With-skills checks that did not '
        f"always pass</th></tr></thead><tbody>{gap_rows}</tbody></table></div>"
        if gap_rows
        else '<p class="note">Every with-skills check passed in every trial.</p>'
    )
    run_rows = "".join(
        f'<tr><td class="l">{_e(t["task"])}</td><td class="l">{_e(t["agent"])}</td><td class="l">{_e(t["run"])}</td>'
        f'<td class="l">{_link(out_dir, t["run_dir"] / "report.md", "report")} '
        f'{_link(out_dir, t["run_dir"] / "bench" / "metrics_report.html", "engine report")}</td></tr>'
        for t in tasks
    )
    weight_text = ", ".join(f"{WEIGHT_LABELS.get(n, n)} {w:g}" for n, w in weights.items())

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Skill Uplift Summary</title>
<style>{CSS}</style></head><body>
<main>
<h1>Skill uplift summary</h1>
<div class="sub">SDK commit {_e(commits)} · agent {_e(agents)} · {len(tasks)} task(s)</div>

<div class="tiles">{tiles}</div>
<p class="note">Large numbers show the with-skills arm; the badge is the change from baseline
(green better, red worse; for time, tokens, commands and retries lower is better). Each headline compares
the same tasks in both arms: those measured in both.</p>

<h2>Needs attention</h2>
{attention_html}

<h2>Overview</h2>
{overview}

<h2>Result accuracy</h2>
<p class="note">Pass: trials that passed every check. Outcome: the graded result (0-1): the task's gates, then
its graded parts such as model quality, best-model selection, correct statistics and privacy.</p>
{accuracy}
{gaps}

<h2>Skill quality</h2>
<p class="note">How directly the agent reached the result. Time, tokens and commands are scored against the
best trial in the run that passed every gate; each retry (a job run after the first, or a failed non-job command) costs 0.1.
A right result reached through many retries still means unclear skills, and skills that need more tokens than
the baseline have a problem.</p>
{skill_quality}

<h2>Code quality and layout</h2>
<p class="note">Code quality: the judge's blind review of the code each trial created (or deterministic metrics
without a judge). Layout: standard file names and places.</p>
{code}

<h2>Notes</h2>
<p class="note">Source modified never changes the outcome; it costs the small "source unmodified" part of the overall
score, and "source unmodified" stays a pass/fail check.</p>
{notes}

<h2>Runs</h2>
<div class="scroll"><table><thead><tr><th class="l">Task</th><th class="l">Agent</th><th class="l">Run</th>
<th class="l">Reports</th></tr></thead><tbody>{run_rows}</tbody></table></div>

<h2>Scoring</h2>
<p class="note">Overall weights: {_e(weight_text)}. Skill quality combines time, tokens, commands and retries
in the same ratio (docs/design.md, "Graded scores").</p>
</main>
</body></html>
"""
