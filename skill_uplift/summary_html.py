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
:root { --bg:#f4f6f8; --card:#ffffff; --fg:#17202a; --muted:#5b6672; --faint:#8a94a0; --line:#e1e6eb;
  --head:#f1f4f7; --zebra:#fafbfc; --hover:#eef4fb;
  --base:#9aa4af; --skill:#2f6fd6; --skill-soft:#e4edfb;
  --good:#1b7f48; --good-bg:#e2f4ea; --bad:#b23a2a; --bad-bg:#fbe5e1; --warn:#a86200; --warn-bg:#fff4e0;
  --hero-a:#1d3b66; --hero-b:#2f6fd6; --hero-fg:#ffffff; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg:#0f1419; --card:#171e26; --fg:#e4e9ef; --muted:#9aa6b2; --faint:#6f7b87; --line:#28323d;
  --head:#1c2530; --zebra:#19212a; --hover:#1f2b38;
  --base:#6f7b87; --skill:#6ea2f5; --skill-soft:#1c2c44;
  --good:#6fd39a; --good-bg:#16301f; --bad:#f39a8a; --bad-bg:#3a1f1b; --warn:#f0b35a; --warn-bg:#33270f;
  --hero-a:#13263f; --hero-b:#1f4d93; --hero-fg:#f2f6fb; color-scheme: dark } }
:root[data-theme="dark"] {
  --bg:#0f1419; --card:#171e26; --fg:#e4e9ef; --muted:#9aa6b2; --faint:#6f7b87; --line:#28323d;
  --head:#1c2530; --zebra:#19212a; --hover:#1f2b38;
  --base:#6f7b87; --skill:#6ea2f5; --skill-soft:#1c2c44;
  --good:#6fd39a; --good-bg:#16301f; --bad:#f39a8a; --bad-bg:#3a1f1b; --warn:#f0b35a; --warn-bg:#33270f;
  --hero-a:#13263f; --hero-b:#1f4d93; --hero-fg:#f2f6fb; color-scheme: dark }
* { box-sizing:border-box; }
body { background:var(--bg); color:var(--fg); margin:0;
  font:14px/1.55 Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
.hero { background:linear-gradient(120deg, var(--hero-a), var(--hero-b)); color:var(--hero-fg); }
.hero .in, main { max-width:1200px; margin:0 auto;
  padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); }
.hero .in { padding-block:28px 64px; }
.hero .kicker { font-size:12px; letter-spacing:.12em; text-transform:uppercase; opacity:.8; }
.hero h1 { font:700 30px/1.2 "Space Grotesk", Inter, sans-serif; margin:4px 0 12px; text-wrap:balance; }
.chips { display:flex; flex-wrap:wrap; gap:8px; }
.chip { background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.22); border-radius:999px;
  padding:2px 10px; font-size:12px; }
main { padding-block:0 56px; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit, minmax(175px, 1fr)); gap:12px; margin-top:-44px; }
.tile { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px;
  box-shadow:0 1px 2px rgba(16,24,40,.06), 0 4px 12px rgba(16,24,40,.05); }
.tile .label { color:var(--muted); font-size:11px; font-weight:600; text-transform:uppercase; letter-spacing:.06em; }
.tile .value { font:700 26px/1.2 "Space Grotesk", Inter, sans-serif; font-variant-numeric:tabular-nums; margin:4px 0 8px;
  display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
.mini { display:grid; grid-template-columns:52px 1fr; gap:3px 8px; align-items:center; font-size:11px; color:var(--muted); }
.track { height:6px; border-radius:3px; background:var(--head); overflow:hidden; }
.fill { height:100%; border-radius:3px; }
.fill.b { background:var(--base); } .fill.s { background:var(--skill); }
.legend { display:flex; gap:16px; font-size:12px; color:var(--muted); margin:6px 0 10px; }
.legend i { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:6px; vertical-align:-1px; }
section { margin-top:36px; }
h2 { font:600 19px/1.3 "Space Grotesk", Inter, sans-serif; margin:0 0 4px; text-wrap:balance;
  padding-left:10px; border-left:3px solid var(--skill); }
.note { color:var(--muted); font-size:13px; max-width:78ch; margin:4px 0 12px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:12px; }
.chart { padding:12px 16px 4px; }
.crow { display:grid; grid-template-columns:minmax(120px, 170px) repeat(3, minmax(0, 1fr)); gap:6px 18px;
  align-items:center; padding:10px 0; border-bottom:1px solid var(--line); }
.crow:last-child { border-bottom:none; }
.crow.head { font-size:11px; font-weight:600; color:var(--muted); text-transform:uppercase; letter-spacing:.06em; padding-top:4px; }
.crow .task { font-weight:600; min-width:0; overflow-wrap:anywhere; }
.pair { display:grid; grid-template-columns:1fr 38px; gap:3px 8px; align-items:center; font-size:12px;
  font-variant-numeric:tabular-nums; }
.pair .track { height:9px; }
.pair .v { text-align:right; color:var(--muted); } .pair .v.s { color:var(--fg); font-weight:600; }
@media (max-width:700px) { .crow { grid-template-columns:1fr; } .crow.head { display:none; }
  .crow .pair::before { content:attr(data-label); grid-column:1 / -1; font-size:11px; color:var(--muted); } }
.scroll { overflow-x:auto; }
.scroll + .scroll { margin-top:12px; }
table { border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; }
th, td { padding:8px 12px; border-bottom:1px solid var(--line); text-align:right; white-space:nowrap; }
th { background:var(--head); font-weight:600; font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:.05em; }
thead tr:first-child th:first-child { border-top-left-radius:12px; } thead tr:first-child th:last-child { border-top-right-radius:12px; }
th.group { text-align:center; border-left:1px solid var(--line); color:var(--fg); }
td.l, th.l { text-align:left; } td.sep, th.sep { border-left:1px solid var(--line); }
td.l { font-weight:600; }
tbody tr:nth-child(even) td { background:var(--zebra); } tbody tr:hover td { background:var(--hover); }
tr:last-child td { border-bottom:none; }
td.sk { font-weight:600; }
.d { display:inline-block; min-width:56px; padding:2px 8px; border-radius:999px; font-size:12px; font-weight:600;
  text-align:center; font-family:Inter, sans-serif; }
.good { color:var(--good); background:var(--good-bg); } .bad { color:var(--bad); background:var(--bad-bg); }
.flat { color:var(--faint); background:var(--head); }
.attn { background:var(--warn-bg); border:1px solid var(--line); border-left:4px solid var(--warn); border-radius:12px;
  padding:12px 16px; }
.attn ul { margin:0; padding-left:20px; } .attn li { margin:3px 0; }
.ok { background:var(--good-bg); border-left:4px solid var(--good); border-radius:12px; padding:12px 16px; color:var(--good); }
a { color:var(--skill); font-weight:600; text-decoration:none; } a:hover { text-decoration:underline; }
.weights { display:flex; flex-wrap:wrap; gap:8px; }
.weights span { background:var(--card); border:1px solid var(--line); border-radius:999px; padding:3px 10px; font-size:12px; }
.weights b { font-variant-numeric:tabular-nums; }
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
                f'<td class="sep">{_e(_fmt(b[key], kind))}</td><td class="sk">{_e(_fmt(k[key], kind))}</td>'
                f"<td>{_delta(b[key], k[key], dkind, lower)}</td>"
            )
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (
        f'<div class="card scroll"><table><thead><tr>{head1}</tr><tr>{head2}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def _compact(value) -> str:
    """Large counts in a headline tile: 1.36M, 845K."""
    if value is None:
        return "n/a"
    for size, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= size:
            return f"{value / size:.3g}{suffix}"
    return f"{value:.0f}"


def _width(value, top) -> str:
    if value is None or not top:
        return "0%"
    return f"{max(0.0, min(1.0, value / top)) * 100:.1f}%"


def _tile(label: str, base, skill, kind: str, dkind: str, lower: bool = False) -> str:
    """Headline: the skills value, its change, and both arms as bars (scores and
    rates on a 0-1 scale, counts against the larger of the two)."""
    top = 1.0 if kind in ("num", "pct") else max(v for v in (base, skill, 0) if v is not None)
    show = _compact if kind == "int" else (lambda v: _fmt(v, kind))
    return (
        f'<div class="tile"><div class="label">{_e(label)}</div>'
        f'<div class="value">{_e(show(skill))} {_delta(base, skill, dkind, lower)}</div>'
        '<div class="mini">'
        f'<span>Skills</span><div class="track"><div class="fill s" style="width:{_width(skill, top)}"></div></div>'
        f'<span>Baseline</span><div class="track"><div class="fill b" style="width:{_width(base, top)}"></div></div>'
        f'</div><div class="note" style="margin:6px 0 0">baseline {_e(show(base))}</div></div>'
    )


def _score_chart(tasks: list[dict]) -> str:
    """Outcome, skill quality and overall per task, baseline and skills as bars (0-1)."""
    metrics = (("outcome", "Outcome"), ("skill_quality", "Skill quality"), ("overall", "Overall"))
    rows = ['<div class="crow head"><span>Task</span>' + "".join(f"<span>{m}</span>" for _, m in metrics) + "</div>"]
    for t in tasks:
        cells = [f'<span class="task">{_e(t["task"])}</span>']
        for key, label in metrics:
            b, k = t["arms"]["baseline"][key], t["arms"]["with_skills"][key]
            cells.append(
                f'<div class="pair" data-label="{_e(label)}" role="img" '
                f'aria-label="{_e(label)}: skills {_e(_fmt(k))}, baseline {_e(_fmt(b))}">'
                f'<div class="track"><div class="fill s" style="width:{_width(k, 1)}"></div></div>'
                f'<span class="v s">{_e(_fmt(k))}</span>'
                f'<div class="track"><div class="fill b" style="width:{_width(b, 1)}"></div></div>'
                f'<span class="v">{_e(_fmt(b))}</span></div>'
            )
        rows.append('<div class="crow">' + "".join(cells) + "</div>")
    return '<div class="card chart">' + "".join(rows) + "</div>"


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
        '<div class="attn"><ul>' + "".join(f"<li>{i}</li>" for i in attention) + "</ul></div>"
        if attention
        else '<div class="ok">Nothing flagged: skills matched or beat the baseline everywhere.</div>'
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
        '<div class="card scroll"><table><thead><tr><th class="l">Task</th><th class="l">With-skills checks that did not '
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
    weight_chips = "".join(f"<span>{_e(WEIGHT_LABELS.get(n, n))} <b>{w:g}</b></span>" for n, w in weights.items())
    legend = '<div class="legend"><span><i style="background:var(--skill)"></i>With skills</span>' \
        '<span><i style="background:var(--base)"></i>Baseline</span></div>'

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Skill Uplift Summary</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Space+Grotesk:wght@600;700&display=swap">
<style>{CSS}</style></head><body>
<header class="hero"><div class="in">
<div class="kicker">Skill uplift</div>
<h1>Do the skills help the agent?</h1>
<div class="chips"><span class="chip">Agent {_e(agents)}</span><span class="chip">SDK commit {_e(commits)}</span>
<span class="chip">{len(tasks)} task(s)</span><span class="chip">Baseline vs with skills</span></div>
</div></header>
<main>
<div class="tiles">{tiles}</div>
<p class="note">Large numbers show the with-skills arm; the badge is the change from baseline
(green better, red worse; for time, tokens, commands and retries lower is better). Each headline compares
the same tasks in both arms: those measured in both.</p>

<section><h2>Needs attention</h2>
{attention_html}</section>

<section><h2>Scores by task</h2>
<p class="note">Outcome is result accuracy; skill quality is how directly the agent got there; overall weighs both,
plus code quality, source edits and layout. All on a 0-1 scale.</p>
{legend}
{_score_chart(tasks)}</section>

<section><h2>Overview</h2>
{overview}</section>

<section><h2>Result accuracy</h2>
<p class="note">Pass: trials that passed every check. Outcome: the graded result (0-1): the task's gates, then
its graded parts such as model quality, best-model selection, correct statistics and privacy.</p>
{accuracy}
{gaps}</section>

<section><h2>Skill quality</h2>
<p class="note">How directly the agent reached the result. Time, tokens and commands are scored against the
best trial in the run that passed every gate; each retry (a job run after the first, or a failed non-job command) costs 0.1.
A right result reached through many retries still means unclear skills, and skills that need more tokens than
the baseline have a problem.</p>
{skill_quality}</section>

<section><h2>Code quality and layout</h2>
<p class="note">Code quality: the judge's blind review of the code each trial created (or deterministic metrics
without a judge). Layout: standard file names and places.</p>
{code}</section>

<section><h2>Notes</h2>
<p class="note">Source modified never changes the outcome; it costs the small "source unmodified" part of the overall
score, and "source unmodified" stays a pass/fail check.</p>
{notes}</section>

<section><h2>Runs</h2>
<div class="card scroll"><table><thead><tr><th class="l">Task</th><th class="l">Agent</th><th class="l">Run</th>
<th class="l">Reports</th></tr></thead><tbody>{run_rows}</tbody></table></div></section>

<section><h2>Scoring</h2>
<p class="note">Overall weights (docs/design.md, "Graded scores"). Skill quality combines time, tokens, commands
and retries in the same ratio.</p>
<div class="weights">{weight_chips}</div></section>
</main>
</body></html>
"""
