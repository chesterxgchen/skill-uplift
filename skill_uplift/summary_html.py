"""HTML version of the sweep summary: a verdict and headline tiles, what needs
attention, an uplift matrix (every task against every measure), score
dumbbells, then the exact numbers as folded tables, the weights and the runs.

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
:root { --bg:#f3f1ec; --card:#fffdf9; --fg:#1b1d22; --muted:#5f6470; --faint:#9096a0; --line:#e3ded4;
  --head:#efebe3; --zebra:#faf8f3; --hover:#f1ede4;
  --base:#c46a12; --skill:#1f6feb; --skill-soft:#e3ecfb;
  --good:#127a46; --good-bg:#dff2e6; --bad:#b4321f; --bad-bg:#fae3de; --warn:#a15c00; --warn-bg:#fdf1dc;
  --na:#e9e5dc; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg:#0e1013; --card:#161920; --fg:#e8e6e1; --muted:#9ea3ad; --faint:#6c717b; --line:#262a33;
  --head:#1b1f27; --zebra:#181c23; --hover:#1f2430;
  --base:#c97a22; --skill:#5b9bff; --skill-soft:#18253b;
  --good:#5fd08f; --good-bg:#132a1d; --bad:#ff8f7c; --bad-bg:#351a16; --warn:#f2b45a; --warn-bg:#2f2410;
  --na:#20242c; color-scheme: dark } }
:root[data-theme="dark"] {
  --bg:#0e1013; --card:#161920; --fg:#e8e6e1; --muted:#9ea3ad; --faint:#6c717b; --line:#262a33;
  --head:#1b1f27; --zebra:#181c23; --hover:#1f2430;
  --base:#c97a22; --skill:#5b9bff; --skill-soft:#18253b;
  --good:#5fd08f; --good-bg:#132a1d; --bad:#ff8f7c; --bad-bg:#351a16; --warn:#f2b45a; --warn-bg:#2f2410;
  --na:#20242c; color-scheme: dark }
* { box-sizing:border-box; }
body { background:var(--bg); color:var(--fg); margin:0;
  font:14px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif; }
.mono, .num { font-family:ui-monospace, "SF Mono", Menlo, Consolas, monospace; font-variant-numeric:tabular-nums; }
.hero { color:#eef3fb; position:relative; overflow:hidden;
  background:
    radial-gradient(900px 340px at 88% -30%, rgba(88,150,255,.38), transparent 70%),
    radial-gradient(700px 320px at -5% 130%, rgba(64,200,140,.20), transparent 70%),
    linear-gradient(rgba(255,255,255,.035) 1px, transparent 1px) 0 0 / 100% 28px,
    linear-gradient(90deg, rgba(255,255,255,.035) 1px, transparent 1px) 0 0 / 28px 100%,
    linear-gradient(160deg, #0b1626 0%, #10223d 55%, #0c1a2e 100%); }
.hero::after { content:""; position:absolute; left:0; right:0; bottom:0; height:3px;
  background:linear-gradient(90deg, #3f86ff, #35c48a 60%, #f2c14e); }
.hero .in, main { max-width:1240px; margin:0 auto;
  padding-left:max(16px, env(safe-area-inset-left, 0px)); padding-right:max(16px, env(safe-area-inset-right, 0px)); }
.hero .in { padding-block:28px 32px; display:grid; gap:18px 40px; position:relative;
  grid-template-columns:minmax(0, 1fr) minmax(240px, 320px); align-items:center; }
.hero .lead { display:grid; gap:14px; min-width:0; }
@media (max-width:820px) { .hero .in { grid-template-columns:1fr; } }
.board { background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.12); border-radius:12px; padding:14px 16px;
  display:grid; gap:10px; backdrop-filter:blur(2px); }
.board .cap { font-size:10.5px; letter-spacing:.14em; text-transform:uppercase; color:#93a3bb; font-weight:700; }
.brd small { display:block; font:11px ui-monospace, Menlo, monospace; color:#93a3bb; }
.brd { display:grid; grid-template-columns:96px 1fr 46px; gap:10px; align-items:center; font-size:12px; color:#c3cfe0; }
.brd .bar { height:10px; border-radius:5px; background:rgba(255,255,255,.08); overflow:hidden; }
.brd .bar i { display:block; height:100%; border-radius:5px; }
.brd.b .bar i { background:#d98a2e; } .brd.s .bar i { background:linear-gradient(90deg, #3f86ff, #35c48a); }
.brd b { font:650 14px ui-monospace, Menlo, monospace; color:#f4f7fc; text-align:right; }
.meta { display:flex; flex-wrap:wrap; gap:6px 18px; font-size:12px; color:#93a3bb; letter-spacing:.04em; }
.meta b { color:#eef3fb; font-weight:600; }
.kicker { font-size:11px; letter-spacing:.2em; text-transform:uppercase; color:#9fb6d8; font-weight:700;
  display:flex; align-items:center; gap:8px; }
.kicker::before { content:""; width:8px; height:8px; border-radius:50%; background:#35c48a;
  box-shadow:0 0 0 4px rgba(53,196,138,.18); }
.verdict { font:680 clamp(22px, 3.3vw, 36px)/1.18 -apple-system, "Segoe UI", sans-serif; margin:0; max-width:32ch;
  text-wrap:balance; letter-spacing:-.015em; color:#f4f7fc; }
.verdict em { font-style:normal; padding:0 .12em; border-radius:6px; }
.verdict em.good { color:#7ef0b2; background:rgba(53,196,138,.14); }
.verdict em.bad { color:#ffb1a3; background:rgba(255,120,100,.14); }
.sub { display:flex; flex-wrap:wrap; gap:8px; margin:0; }
.stat { display:inline-flex; align-items:baseline; gap:8px; padding:5px 11px; border-radius:8px; font-size:12px;
  background:rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.10); color:#a9b8cf; }
.stat b { font:650 13px ui-monospace, Menlo, monospace; color:#eef3fb; }
.stat > span { color:#a9b8cf; }
.stat.good b { color:#7ef0b2; } .stat.bad b { color:#ffb1a3; }
.stat.good { border-color:rgba(53,196,138,.35); } .stat.bad { border-color:rgba(255,120,100,.38); }
main { padding-block:24px 56px; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit, minmax(170px, 1fr)); gap:1px; background:var(--line);
  border:1px solid var(--line); border-radius:10px; overflow:hidden; }
.tile { background:var(--card); padding:14px 16px; min-width:0; }
.tile .label { color:var(--muted); font-size:10.5px; font-weight:700; text-transform:uppercase; letter-spacing:.1em; }
.tile .value { font:600 26px/1.15 ui-monospace, "SF Mono", Menlo, monospace; font-variant-numeric:tabular-nums;
  margin:6px 0 8px; display:flex; align-items:baseline; gap:8px; flex-wrap:wrap; }
.mini { display:grid; grid-template-columns:48px 1fr; gap:3px 8px; align-items:center; font-size:10.5px; color:var(--muted); }
.track { height:5px; border-radius:3px; background:var(--head); overflow:hidden; }
.fill { height:100%; border-radius:3px; }
.fill.b { background:var(--base); } .fill.s { background:var(--skill); }
section { margin-top:34px; }
.sh { display:flex; align-items:baseline; gap:12px; flex-wrap:wrap; margin-bottom:6px; }
h2 { font:650 17px/1.3 -apple-system, "Segoe UI", sans-serif; margin:0; letter-spacing:-.005em; }
.sh .idx { font:600 11px ui-monospace, Menlo, monospace; color:var(--skill); }
.note { color:var(--muted); font-size:12.5px; max-width:84ch; margin:2px 0 12px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:10px; }
.scroll { overflow-x:auto; }
/* uplift matrix */
.matrix { border-collapse:separate; border-spacing:3px; width:100%; min-width:960px; }
.matrix th { font-size:10px; font-weight:700; text-transform:uppercase; letter-spacing:.08em; color:var(--muted);
  padding:4px 6px; text-align:center; white-space:nowrap; }
.matrix th.grp { color:var(--fg); border-bottom:2px solid var(--line); }
.matrix th.l, .matrix td.l { text-align:left; }
.matrix td.l { font-weight:650; padding:0 10px 0 4px; white-space:nowrap; }
.cell { border-radius:6px; padding:7px 8px 6px; text-align:center; min-width:76px;
  background:color-mix(in srgb, var(--tone) calc(var(--a) * 42%), var(--card)); }
.cell.good { --tone:var(--good); } .cell.bad { --tone:var(--bad); } .cell.flat { --tone:var(--base); --a:.15; }
.cell.na { background:repeating-linear-gradient(135deg, var(--na) 0 6px, transparent 6px 10px); color:var(--faint); }
.cell .v { font:600 14px/1.2 ui-monospace, Menlo, monospace; font-variant-numeric:tabular-nums; display:block; }
.cell .f { font:11px/1.3 ui-monospace, Menlo, monospace; color:var(--muted); display:block; }
.cell .f::before { content:"from "; font-family:-apple-system, sans-serif; }
.mkey { display:flex; flex-wrap:wrap; align-items:center; gap:8px 14px; font-size:11.5px; color:var(--muted); margin:10px 2px 0; }
.ramp { display:inline-flex; gap:2px; vertical-align:middle; }
.ramp i { width:16px; height:10px; border-radius:2px; display:inline-block; }
/* dumbbells */
.bells { display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:14px; }
@media (max-width:860px) { .bells { grid-template-columns:1fr; } }
.bell { padding:14px 16px 10px; min-width:0; }
.bell h3 { margin:0 0 10px; font-size:12px; text-transform:uppercase; letter-spacing:.08em; color:var(--muted); }
.brow { display:grid; grid-template-columns:minmax(0, 118px) 1fr 40px; gap:8px; align-items:center; height:30px; }
.brow .t { font-size:12px; font-weight:600; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.rail { position:relative; height:16px; }
.rail::before { content:""; position:absolute; left:0; right:0; top:50%; border-top:1px dashed var(--line); }
.seg { position:absolute; top:calc(50% - 2px); height:4px; border-radius:2px; }
.seg.good { background:var(--good); } .seg.bad { background:var(--bad); } .seg.flat { background:var(--base); }
.dot { position:absolute; top:50%; width:12px; height:12px; margin:-6px 0 0 -6px; border-radius:50%;
  border:2px solid var(--card); }
.dot.b { background:var(--base); } .dot.s { background:var(--skill); width:14px; height:14px; margin:-7px 0 0 -7px; }
.brow .v { font:600 12px ui-monospace, Menlo, monospace; text-align:right; }
.brow .na { font-size:11px; color:var(--faint); }
.axis { display:grid; grid-template-columns:minmax(0, 118px) 1fr 40px; gap:8px; font:10px ui-monospace, Menlo, monospace;
  color:var(--faint); margin-top:2px; }
.axis span:nth-child(2) { display:flex; justify-content:space-between; }
.legend { display:flex; gap:16px; font-size:11.5px; color:var(--muted); margin:0 0 10px; flex-wrap:wrap; }
.legend i { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; vertical-align:-1px; }
/* skill gates */
.gates { display:grid; grid-template-columns:repeat(auto-fill, minmax(230px, 1fr)); gap:10px; }
.gate { padding:11px 13px; min-width:0; border-left:3px solid var(--good); }
.gate.fail { border-left-color:var(--bad); } .gate.other { border-left-color:var(--warn); }
.gate .top { display:flex; justify-content:space-between; gap:8px; align-items:center; }
.gate .n { font-weight:650; font-size:13px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.pill { font:700 10px/1.8 ui-monospace, Menlo, monospace; padding:0 7px; border-radius:4px; text-transform:uppercase;
  letter-spacing:.06em; }
.pill.pass { color:var(--good); background:var(--good-bg); } .pill.fail { color:var(--bad); background:var(--bad-bg); }
.pill.other { color:var(--warn); background:var(--warn-bg); }
.sev { display:flex; gap:10px; margin-top:6px; font:11.5px ui-monospace, Menlo, monospace; color:var(--muted); }
.sev b { color:var(--fg); }
.arow { display:flex; align-items:center; gap:8px; margin-top:6px; font-size:12px; color:var(--muted); }
.arow > span:first-child { flex:1; }
.arow .score { font:650 12.5px ui-monospace, Menlo, monospace; color:var(--fg); }
.arow .score small { font-weight:400; color:var(--muted); margin-left:2px; }
.gmeters { display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:10px 28px; padding:12px 16px;
  margin-bottom:10px; }
.gm { display:grid; grid-template-columns:70px 1fr auto; gap:10px; align-items:center; font-size:12.5px; }
.gm .gl { font-weight:650; }
.gm .track { height:8px; } .fill.good { background:var(--good); } .fill.bad { background:var(--bad); }
.gm b { font:650 12.5px ui-monospace, Menlo, monospace; }
.gate .why { margin-top:6px; font-size:12px; color:var(--muted); overflow-wrap:anywhere; }
/* attention */
.attn { display:grid; gap:8px; }
.agroups { display:grid; gap:14px; }
.agroup > summary { cursor:pointer; font-weight:650; margin-bottom:8px; }
.agroup > summary .n { font:650 11px ui-monospace, Menlo, monospace; color:var(--muted); margin-left:4px; }
.flag { display:grid; grid-template-columns:auto 1fr; gap:10px; align-items:start; background:var(--card);
  border:1px solid var(--line); border-left:3px solid var(--warn); border-radius:8px; padding:9px 12px; font-size:13px; }
.flag .k { font:700 10px/1.9 ui-monospace, Menlo, monospace; color:var(--warn); background:var(--warn-bg);
  padding:0 6px; border-radius:4px; text-transform:uppercase; letter-spacing:.06em; }
.flag > span:last-child { display:grid; gap:4px; min-width:0; }
.flag .fix { color:var(--fg); font-size:12.5px; }
.flag .fix b { font:700 10px ui-monospace, Menlo, monospace; color:var(--good); text-transform:uppercase;
  letter-spacing:.06em; margin-right:6px; }
.flag .go { font-size:12px; } .flag .per { display:block; margin-top:4px; color:var(--muted); }
.flag details summary { cursor:pointer; color:var(--skill); } .flag .go a { color:var(--skill); }
.gate:target { outline:2px solid var(--skill); outline-offset:2px; }
.ok { background:var(--good-bg); border-left:3px solid var(--good); border-radius:8px; padding:10px 14px; color:var(--good); }
/* tables */
details.more { margin-top:10px; }
details.more > summary { cursor:pointer; font-size:12.5px; font-weight:600; color:var(--skill); padding:6px 0; }
details.more[open] > summary { margin-bottom:8px; }
.scroll + .scroll { margin-top:12px; }
table.t { border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; }
.t th, .t td { padding:7px 11px; border-bottom:1px solid var(--line); text-align:right; white-space:nowrap; }
.t th { background:var(--head); font-weight:700; font-size:10.5px; color:var(--muted); text-transform:uppercase; letter-spacing:.06em; }
.t th.group { text-align:center; border-left:1px solid var(--line); color:var(--fg); }
.t td.l, .t th.l { text-align:left; } .t td.sep, .t th.sep { border-left:1px solid var(--line); }
.t td.l { font-weight:600; }
.t tbody tr:nth-child(even) td { background:var(--zebra); } .t tbody tr:hover td { background:var(--hover); }
.t tr:last-child td { border-bottom:none; }
.t td.sk { font-weight:650; }
.d { display:inline-block; min-width:52px; padding:1px 7px; border-radius:4px; font:600 11.5px ui-monospace, Menlo, monospace;
  text-align:center; }
.good { color:var(--good); } .bad { color:var(--bad); }
.d.good { background:var(--good-bg); } .d.bad { background:var(--bad-bg); }
.flat { color:var(--faint); } .d.flat { background:var(--head); }
.cell.good, .cell.bad, .cell.flat { color:var(--fg); }
a { color:var(--skill); font-weight:600; text-decoration:none; } a:hover { text-decoration:underline; }
.wbar { display:flex; height:28px; border-radius:6px; overflow:hidden; border:1px solid var(--line); }
.wbar span { display:flex; align-items:center; justify-content:center; font-size:10.5px; font-weight:600; color:#fff;
  white-space:nowrap; overflow:hidden; min-width:0; border-right:2px solid var(--card); }
.wkey { display:flex; flex-wrap:wrap; gap:6px 14px; font-size:12px; color:var(--muted); margin-top:8px; }
.wkey i { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:5px; vertical-align:-1px; }
.wkey b { color:var(--fg); font-family:ui-monospace, Menlo, monospace; }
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
        f'<div class="card scroll"><table class="t"><thead><tr>{head1}</tr><tr>{head2}</tr></thead>'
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


# Uplift matrix: (header, key, fmt kind, lower is better, scale of a "large" change, group)
MATRIX = (
    ("Pass", "pass_rate", "pct", False, 0.5, "Result"),
    ("Outcome", "outcome", "num", False, 0.4, "Result"),
    ("Skill quality", "skill_quality", "num", False, 0.3, "Process"),
    ("Time", "seconds", "sec", True, None, "Process"),
    ("Tokens", "tokens", "int", True, None, "Process"),
    ("Commands", "commands", "cnt", True, None, "Process"),
    ("Retries", "retries", "cnt", True, 2.0, "Process"),
    ("Cost", "cost", "usd", True, None, "Process"),
    ("Code", "code_quality", "num", False, 0.4, "Code"),
    ("Layout", "layout", "num", False, 0.5, "Code"),
    ("Overall", "overall", "num", False, 0.3, "Overall"),
)


def _short(value, kind: str) -> str:
    if value is None:
        return "n/a"
    if kind == "int":
        return _compact(value)
    if kind == "usd":
        return f"${value:.2f}"
    return _fmt(value, kind)


def _cell(base, skill, kind: str, lower: bool, scale) -> str:
    """One matrix cell: the skills value, the baseline under it, tinted by how much
    skills improved (green) or worsened (red) on the baseline."""
    if base is None or skill is None:
        shown = _short(skill, kind)
        return f'<td><div class="cell na"><span class="v">{_e(shown)}</span><span class="f">{_e(_short(base, kind))}</span></div></td>'
    diff = skill - base
    if scale is None:  # relative change for counts, time and cost: 50% is a large change
        # From zero the relative change is undefined: any measured change is large.
        size = abs(diff) / base / 0.5 if base else (1.0 if diff else 0.0)
    else:
        size = abs(diff) / scale
    better = diff < 0 if lower else diff > 0
    tone = "flat" if size < 0.04 else ("good" if better else "bad")
    alpha = f"{0.18 + 0.82 * min(1.0, size):.2f}"
    label = f"{_short(skill, kind)} with skills, {_short(base, kind)} baseline"
    return (
        f'<td><div class="cell {tone}" style="--a:{alpha}" title="{_e(label)}">'
        f'<span class="v">{_e(_short(skill, kind))}</span><span class="f">{_e(_short(base, kind))}</span></div></td>'
    )


def _matrix(tasks: list[dict]) -> str:
    groups = []
    for _, _, _, _, _, g in MATRIX:
        if groups and groups[-1][0] == g:
            groups[-1][1] += 1
        else:
            groups.append([g, 1])
    head1 = '<th class="l" rowspan="2">Task</th>' + "".join(f'<th class="grp" colspan="{n}">{_e(g)}</th>' for g, n in groups)
    head2 = "".join(f"<th>{_e(h)}</th>" for h, *_ in MATRIX)
    rows = []
    for t in tasks:
        b, k = t["arms"]["baseline"], t["arms"]["with_skills"]
        cells = "".join(_cell(b[key], k[key], kind, lower, scale) for _, key, kind, lower, scale, _ in MATRIX)
        rows.append(f'<tr><td class="l">{_e(t["task"])}</td>{cells}</tr>')
    ramp = "".join(
        f'<i style="background:color-mix(in srgb, var(--{tone}) {a}%, var(--card))"></i>'
        for tone, a in (("bad", 42), ("bad", 20), ("base", 8), ("good", 20), ("good", 42))
    )
    return (
        f'<div class="card scroll" style="padding:8px"><table class="matrix"><thead><tr>{head1}</tr><tr>{head2}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
        f'<div class="mkey"><span>Big number: with skills; small: baseline.</span>'
        f'<span>worse <span class="ramp">{ramp}</span> better</span>'
        '<span>Lower is better for time, tokens, commands, retries and cost.</span>'
        '<span><span class="ramp"><i style="background:repeating-linear-gradient(135deg, var(--na) 0 3px, transparent 3px 5px)">'
        "</i></span> n/a in one arm</span></div>"
    )


def _dumbbells(tasks: list[dict]) -> str:
    """Per score, one row per task: an orange dot (baseline) to a blue dot (skills) on 0-1."""
    panels = []
    for key, label in (("outcome", "Outcome"), ("skill_quality", "Skill quality"), ("overall", "Overall")):
        rows = []
        for t in tasks:
            b, k = t["arms"]["baseline"][key], t["arms"]["with_skills"][key]
            name = _e(t["task"])
            if b is None or k is None:
                known = b if k is None else k
                dot = "" if known is None else (
                    f'<span class="dot {"b" if k is None else "s"}" style="left:{known * 100:.1f}%"></span>')
                rows.append(f'<div class="brow"><span class="t" title="{name}">{name}</span><div class="rail">{dot}</div>'
                            f'<span class="v na">n/a</span></div>')
                continue
            lo, hi = sorted((b, k))
            tone = "flat" if abs(k - b) < 0.005 else ("good" if k > b else "bad")
            rows.append(
                f'<div class="brow" role="img" aria-label="{name} {_e(label)}: baseline {b:.2f}, skills {k:.2f}">'
                f'<span class="t" title="{name}">{name}</span><div class="rail">'
                f'<span class="seg {tone}" style="left:{lo * 100:.1f}%;width:{(hi - lo) * 100:.1f}%"></span>'
                f'<span class="dot b" style="left:{b * 100:.1f}%"></span><span class="dot s" style="left:{k * 100:.1f}%"></span>'
                f'</div><span class="v">{k:.2f}</span></div>'
            )
        axis = '<div class="axis"><span></span><span><span>0</span><span>0.5</span><span>1</span></span><span></span></div>'
        panels.append(f'<div class="card bell"><h3>{_e(label)}</h3>{"".join(rows)}{axis}</div>')
    return '<div class="bells">' + "".join(panels) + "</div>"


WEIGHT_COLORS = {
    "outcome": "#1f6feb", "time": "#0f8a7e", "tokens": "#2ea39a", "commands": "#7a5af5", "retries": "#9b7df7",
    "code_quality": "#b0569e", "source_unmodified": "#8c8f96", "layout": "#a8abb2",
}


def _weights(weights: dict) -> str:
    total = sum(weights.values()) or 1
    bar = "".join(
        f'<span style="flex:{w / total:.4f};background:{WEIGHT_COLORS.get(n, "#8c8f96")}" title="{_e(WEIGHT_LABELS.get(n, n))} {w:g}">'
        f'{_e(WEIGHT_LABELS.get(n, n)) if w / total >= 0.08 else ""}</span>'
        for n, w in weights.items()
    )
    key = "".join(
        f'<span><i style="background:{WEIGHT_COLORS.get(n, "#8c8f96")}"></i>{_e(WEIGHT_LABELS.get(n, n))} <b>{w:g}</b></span>'
        for n, w in weights.items()
    )
    return f'<div class="wbar">{bar}</div><div class="wkey">{key}</div>'


def _gate_chips(tasks: list[dict]) -> str:
    """Header chips: skills that passed the security and the quality gates."""
    from skill_uplift import skill_gates
    from skill_uplift.summary import gate_sets

    sets = gate_sets(tasks)
    if not sets:
        return '<span class="stat flat"><span>skill gates</span><b>not run</b></span>'
    if len(sets) > 1:
        return '<span class="stat bad"><span>skill gates</span><b>differ between runs</b></span>'
    from skill_uplift.summary import ungated

    missing = len(ungated(tasks))
    c = skill_gates.counts(sets[0])
    chips = "".join(
        f'<span class="stat {"good" if passed == c["skills"] and not missing else "bad"}"><span>{label} gates</span>'
        f'<b>{passed}/{c["skills"]} skills</b></span>'
        for label, passed in (("security", c["security_passed"]), ("quality", c["quality_passed"]))
    )
    if missing:
        chips += f'<span class="stat bad"><span>gates not run</span><b>{missing} of {len(tasks)} runs</b></span>'
    return chips


def _pass_counts(tasks: list[dict]) -> dict:
    """Passed and run trials per arm, over the tasks that ran both arms (as the pass rates)."""
    tasks = [t for t in tasks if t["arms"]["baseline"]["trials"] and t["arms"]["with_skills"]["trials"]]
    return {
        arm: (sum(round((t["arms"][arm]["pass_rate"] or 0) * t["arms"][arm]["trials"]) for t in tasks),
              sum(t["arms"][arm]["trials"] for t in tasks))
        for arm in ARMS
    }


def _board(pass_b, pass_s, counts: dict | None = None) -> str:
    """Pass rate, without and with skills, as two bars with the trial counts."""
    if pass_b is None or pass_s is None:
        return ""
    counts = counts or {}

    def n(arm):
        p, t = counts.get(arm, (None, None))
        return f'<small>{p} of {t}</small>' if t else ""

    rows = "".join(
        f'<div class="brd {c}"><span>{label}{n(arm)}</span><div class="bar"><i style="width:{v * 100:.1f}%"></i></div>'
        f"<b>{v * 100:.0f}%</b></div>"
        for c, arm, label, v in (("b", "baseline", "Without skills", pass_b), ("s", "with_skills", "With skills", pass_s))
    )
    return f'<div class="board" role="img" aria-label="Pass rate {pass_b * 100:.0f}% without skills, {pass_s * 100:.0f}% with"><div class="cap">Pass rate</div>{rows}</div>'


def _verdict(tasks: list[dict], pass_b, pass_s, overall, tokens, cost) -> tuple[str, str]:
    """The page title and the supporting figures. The title is fixed: the
    numbers are in the pass-rate board and the chips beside it."""
    head = "Skill uplift summary"
    def chip(label, value, better):
        tone = "flat" if better is None else ("good" if better else "bad")
        return f'<span class="stat {tone}"><span>{label}</span><b>{value}</b></span>'

    bits = []  # pass rate is in the board beside the verdict
    if None not in overall:
        d = overall[1] - overall[0]
        bits.append(chip("overall", f"{overall[0]:.2f} → {overall[1]:.2f}", None if abs(d) < 0.005 else d > 0))
    if None not in tokens and tokens[0]:
        d = (tokens[1] - tokens[0]) / tokens[0]
        bits.append(chip("tokens", f"{d * 100:+.0f}%", None if abs(d) < 0.005 else d < 0))
    if None not in cost:
        d = cost[1] - cost[0]
        bits.append(chip("cost per trial", f"{d:+.2f} USD", None if abs(d) < 0.005 else d < 0))
    return head, "".join(bits)



def _gates(tasks: list[dict]) -> str:
    """SkillEvaluator Tier-1 per skill: status, finding counts, the first high finding."""
    from skill_uplift import skill_gates
    from skill_uplift.summary import gate_sets

    from skill_uplift.summary import ungated

    sets = gate_sets(tasks)
    if not sets:
        return '<p class="note">Not run for these runs.</p>'
    parts = []
    missing = ungated(tasks)
    if missing:
        parts.append(f'<p class="note"><b>Not run for {len(missing)} of {len(tasks)} runs:</b> {_e(", ".join(missing))}. '
                     "The results below cover only the scanned runs.</p>")
    for gates in sets:
        cards = []
        for skill in gates["skills"]:
            status = skill.get("status", "error")
            kind = "pass" if status == "passed" else ("fail" if status == "failed" else "other")
            counts = skill.get("severity_counts") or {}
            sev = "".join(f"<span>{k[0].upper()} <b>{counts.get(k, 0)}</b></span>" for k in ("critical", "high", "medium"))
            top = next((f for f in skill.get("top_findings") or [] if f.get("severity") in ("critical", "high")), None)
            if top:
                where = f"{top['file']}:{top['line']}" if top.get("line") else top.get("file", "")
                why = f"{top['check']}: {top['message']} ({where})"
            else:
                why = ", ".join(skill.get("failed_checks") or []) or skill_gates.short_reason(skill)
            full = skill.get("reason") or why
            if top and top.get("suggestion"):
                full += " | Suggested fix (SkillEvaluator): " + skill_gates.short_suggestion(top["suggestion"], 400)
            rows = []
            for area_name, label in (("security", "Security"), ("quality", "Quality")):
                state = skill_gates.area_status(skill, area_name)
                tone = "pass" if state == "passed" else ("fail" if state == "failed" else "other")
                extra = ""
                q = skill.get("quality") or {}
                if area_name == "quality" and isinstance(q.get("score"), (int, float)):
                    extra = f'<span class="score">{q["score"]:.0f}<small>/100 {_e(q.get("grade") or "")}</small></span>'
                rows.append(f'<div class="arow"><span>{label}</span>{extra}<span class="pill {tone}">{_e(state)}</span></div>')
            cards.append(
                f'<div class="card gate {"" if kind == "pass" else kind}" id="{_slug(skill["name"])}"><div class="top"><span class="n" title="{_e(skill["name"])}">'
                f'{_e(skill["name"])}</span></div>{"".join(rows)}'
                f'<div class="sev">{sev}</div>' + (f'<div class="why" title="{_e(full)}">{_e(why[:160])}</div>' if why and kind != "pass" else "") + "</div>"
            )
        c = skill_gates.counts(gates)

        def meter(label, passed):
            tone = "good" if passed == c["skills"] else "bad"
            width = passed / c["skills"] * 100 if c["skills"] else 0
            return (f'<div class="gm"><span class="gl">{label}</span><div class="track"><div class="fill {tone}" '
                    f'style="width:{width:.1f}%"></div></div><b class="{tone}">{passed} of {c["skills"]} passed</b></div>')

        if len(sets) > 1:
            parts.append(f'<p class="note"><b>Results differ between runs.</b> Runs: {_e(", ".join(gates["tasks"]))}</p>')
        parts.append(
            f'<div class="card gmeters">{meter("Security", c["security_passed"])}{meter("Quality", c["quality_passed"])}</div>'
            f'<p class="note">SkillEvaluator {_e(gates.get("version"))} Tier-1, static checks with no LLM. Security: the '
            "security scan, secrets, code risk, PII, Unicode smuggling, dependency audit and code integrity. Quality: "
            "schema, the quality score, script lint, license and harness compatibility. Reported, never scored. "
            "C/H/M: critical, high and medium findings.</p>"
            f'<div class="gates">{"".join(cards)}</div>'
        )
    return "".join(parts)


def _item(text: str, fix: str = "", links: list[str] | None = None) -> str:
    """One attention item: what is wrong, the suggested fix, and where the evidence is."""
    out = f'<span class="what">{text}</span>'
    if fix:
        out += f'<span class="fix"><b>Fix</b> {fix}</span>'
    links = [x for x in links or [] if x]
    if links:
        out += '<span class="go">' + " · ".join(links) + "</span>"
    return out


def _slug(name: str) -> str:
    return "gate-" + "".join(c if c.isalnum() else "-" for c in name.lower())


GRADED_LABELS = {"outcome": "outcome", "skill_quality": "skill quality", "overall": "overall"}


SCORES, GATES = "Scores and cost", "Skill gates"
# Where a fix goes first, then what to watch: one group each, in this order.
GROUP_ORDER = ("Fix in Skill", "Fix in NVFLARE SDK", "Fix in Harness", GATES, SCORES)


def _fix_group(target: str) -> str:
    from skill_uplift.issues import FIX_IN

    return f"Fix in {FIX_IN.get(target, target.title())}"


def _attention_html(pairs: list[tuple[str, str]]) -> str:
    """Items grouped under one heading each, with its count, not one long list."""
    if not pairs:
        return '<div class="ok">Nothing flagged by the attention checks.</div>'
    groups: dict[str, list[str]] = {}
    for group, item in pairs:
        groups.setdefault(group, []).append(item)
    order = [g for g in GROUP_ORDER if g in groups] + [g for g in groups if g not in GROUP_ORDER]
    out = []
    for g in order:
        flags = "".join(f'<div class="flag"><span class="k">check</span><span>{i}</span></div>' for i in groups[g])
        # Skill gates: open when a gate failed (listed first), folded when every
        # item only repeats an incomplete gate card below; everything else open.
        state = " open" if g != GATES or any("gate failed" in i for i in groups[g]) else ""
        out.append(f'<details class="agroup"{state}><summary>{_e(g)} <span class="n">{len(groups[g])}</span></summary>'
                   f'<div class="attn">{flags}</div></details>')
    return '<div class="agroups">' + "".join(out) + "</div>"


def _attention(tasks: list[dict], out_dir: Path | None = None) -> list[tuple[str, str]]:
    """(group, item) pairs: score and cost flags, suggested fixes by where they go, skill gates."""
    from skill_uplift import skill_gates
    from skill_uplift.summary import is_note, scanner_limit_only, score_worse, tokens_worse

    items = []
    grouped: dict[tuple, list] = {}  # the same suggested fix in several tasks: one item
    for t in tasks:
        b, k, name = t["arms"]["baseline"], t["arms"]["with_skills"], _e(t["task"])
        run_dir = Path(t["run_dir"]) if t.get("run_dir") else None
        links = []
        if out_dir is not None and run_dir is not None:
            links = [_link(out_dir, run_dir / "report.md", "report.md (Why)"),
                     _link(out_dir, run_dir / "bench" / "metrics_report.html", "full report")]
        data = t.get("why") or {}
        fixes = data.get("suggestions") or []
        if data and data.get("measurable") is False:
            from skill_uplift import measurable

            share = max((data["arms"][a].get("unreadable") or 0) for a in data["arms"])
            items.append(("Fix in Harness", _item(
                f"<b>{name}</b>: {_e(measurable.note(share))}",
                "Teach the trace parser the agent's tool format; until then read only pass, outcome and tokens.",
                links)))
        why_line = _e(skill_uplift_why_line(data))
        if tokens_worse(b["tokens"], k["tokens"]):
            items.append((SCORES, _item(
                f"<b>{name}</b>: skills used more tokens than baseline "
                f"({_e(_fmt(k['tokens'], 'int'))} vs {_e(_fmt(b['tokens'], 'int'))})"
                + (f"; {why_line}" if why_line else ""), "", links)))
        if score_worse(b["overall"], k["overall"]):
            items.append((SCORES, _item(f"<b>{name}</b>: skills scored below baseline overall ({k['overall']:.2f} vs {b['overall']:.2f})",
                               "", links)))
        if score_worse(b["outcome"], k["outcome"]):
            items.append((SCORES, _item(f"<b>{name}</b>: skills outcome below baseline ({k['outcome']:.2f} vs {b['outcome']:.2f})",
                               "", links)))
        for arm, label in (("baseline", "baseline"), ("with_skills", "skills")):
            a = t["arms"][arm]
            if a["outcome"] is None and a["trials"]:
                items.append((SCORES, _item(f"<b>{name}</b>: {label} outcome is n/a (a required part was not measured)",
                                   "", links)))
            else:
                partial = [f"{GRADED_LABELS[key]} {a[f'{key}_measured']} of {a['trials']}"
                           for key in GRADED_LABELS
                           if a[key] is not None and a.get(f"{key}_measured", a["trials"]) < a["trials"]]
                if partial:
                    items.append((SCORES, _item(f"<b>{name}</b>: {label} averages cover only measured trials ("
                                       + ", ".join(partial) + "); a required part was not measured in the others",
                                       "", links)))
        # Failed checks and failures are Issues (listed first, across tasks).
        for fix in fixes:
            if is_note(fix):
                continue  # a tradeoff or cost note, not a fix: shown in the task's report
            if fix["target"] == "skill" and "SkillEvaluator" in " ".join(fix.get("evidence") or []):
                continue  # gate findings are listed once, under the skill below
            grouped.setdefault((fix["target"], fix["title"]), []).append((name, fix, links))
    for (target, title), hits in grouped.items():
        if len(hits) == 1:
            name, fix, links = hits[0]
            items.append((_fix_group(target), _item(f"<b>{name}</b> [{_e(target)}]: {_e(title)}", _e(fix["text"]), links)))
            continue
        names = ", ".join(n for n, _, _ in hits)
        detail = "".join(f'<span class="per"><b>{n}</b>: {_e(f["text"])} {" · ".join(x for x in ln if x)}</span>'
                         for n, f, ln in hits)
        items.append((_fix_group(target), _item(f"<b>{len(hits)} tasks</b> [{_e(target)}]: {_e(title)} ({names})",
                           _e(hits[0][1].get("action") or hits[0][1]["text"]),
                           [f"<details><summary>each task</summary>{detail}</details>"])))
    from skill_uplift.summary import gate_sets, ungated

    sets = gate_sets(tasks)
    if sets:  # with no result at all, the gates section says so; no item per run
        items += [(GATES, _item(f"<b>{_e(r)}</b>: skill gates not run (see its skill_gates.log)")) for r in ungated(tasks)]
    gate_items = []
    for gates in sets:
        for skill in gates["skills"]:
            top = next((f for f in skill.get("top_findings") or [] if f.get("severity") in ("critical", "high")), None)
            fix = _e(skill_gates.short_suggestion(top["suggestion"])) if top and top.get("suggestion") else ""
            for area_name in ("security", "quality"):
                state = skill_gates.area_status(skill, area_name)
                if state == "incomplete" and scanner_limit_only(skill, area_name):
                    continue  # a scanner limit, not a skill problem: shown on the gate card
                if state != "passed":
                    checks = (skill.get(area_name) or {}).get("failed_checks") or []
                    detail = f" ({_e(', '.join(checks))})" if checks else ""
                    where = f" in {_e(', '.join(gates['tasks']))}" if len(sets) > 1 else ""
                    area_fix = fix if top and top.get("area") == area_name else ""
                    if skill.get("scanner_notes"):  # a scanner limit explains the result better than its fix text
                        area_fix = _e("; ".join(skill["scanner_notes"]))
                    gate_items.append((state != "failed", GATES, _item(
                        f"<b>{_e(skill['name'])}</b>: {area_name} gate {_e(state)}{detail}{where} (SkillEvaluator Tier-1)",
                        area_fix, [f'<a href="#{_slug(skill["name"])}">gate card</a>'])))
    # One group for the gates, failed ones first.
    return items + [(group, item) for _, group, item in sorted(gate_items, key=lambda g: g[0])]


def _issue_items(tasks: list[dict], out_dir: Path | None, merge_file: Path | None) -> list[tuple[str, str]]:
    """The sweep's issues (skill_uplift/issues.py), as (group, item) pairs."""
    from skill_uplift import issues

    items = []
    for i in issues.collect(tasks, merge_file):
        trials = [x for x in i["trials"] if x["trial"]]
        count = f"{len(trials)} trial(s)" if trials else f"{len({x['run'] for x in i['trials']})} run(s)"
        runs = {t["run"]: Path(t["run_dir"]) for t in tasks if t.get("run_dir")}
        per = "".join(
            f'<span class="per"><b>{_e(x["trial"] or x["task"])}</b>: {_e(x["detail"])} '
            f'{_link(out_dir, runs[x["run"]] / "report.md", "report") if out_dir and x["run"] in runs else ""}</span>'
            for x in i["trials"])
        evidence = f'<span class="per">{_e(i["evidence"])}</span>' if i.get("evidence") else ""
        # Few trials: shown open, as they are the issue; the judge's merged runs fold away.
        fold = "<details open>" if trials and len(i["trials"]) <= 3 else "<details>"
        group = f'Fix in {i["fix_in"]}'
        # An unscored result (fix in harness or skill) is a scoring gap, not a fix target.
        items.append((group if group in GROUP_ORDER else SCORES, _item(
            f'<b>{_e(i["title"])}</b>: {_e(i["impact"])}; {count} in '
            f'{_e(", ".join(i["tasks"]))}{evidence}',
            "", [f"{fold}<summary>{'trials' if trials else 'runs'}</summary>{per}</details>"])))
    return items


def skill_uplift_why_line(data: dict) -> str:
    from skill_uplift import why

    return why.summary_line(data) if data else ""


def _link(out_dir: Path, target: Path, text: str) -> str:
    if not target.is_file():
        return ""
    return f'<a href="{_e(os.path.relpath(target, out_dir))}">{_e(text)}</a>'


def render_html(tasks: list[dict], out_dir: Path, merge_file: Path | None = None) -> str:
    from skill_uplift.summary import judge_note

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
    attention = _issue_items(tasks, out_dir, merge_file) + _attention(tasks, out_dir)
    attention_html = _attention_html(attention)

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

    head, sub = _verdict(tasks, *pass_rates(), paired("overall"), paired("tokens"), paired("cost"))
    sub += _gate_chips(tasks)
    n_trials = max((t["arms"]["with_skills"]["trials"] for t in tasks), default=0)

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Skill Uplift Summary</title>
<style>{CSS}</style></head><body>
<header class="hero"><div class="in"><div class="lead">
<div class="kicker">Skill uplift · baseline vs with skills</div>
<p class="verdict">{head}</p>
<div class="sub">{sub}</div>
<div class="meta"><span>agent <b>{_e(agents)}</b></span><span>SDK commit <b class="mono">{_e(commits)}</b></span>
<span>tasks <b>{len(tasks)}</b></span><span>trials per arm <b>{n_trials}</b></span>
<span>{_e(judge_note(tasks))}</span></div>
</div>{_board(*pass_rates(), _pass_counts(tasks))}</div></header>
<main>
<div class="tiles">{tiles}</div>
<p class="note">Large numbers: with skills; the badge is the change from baseline (green better, red worse; for
time, tokens, commands and retries lower is better). Each headline compares the tasks measured in both arms.</p>

<section><div class="sh"><span class="idx">01</span><h2>Needs attention</h2></div>
{attention_html}</section>

<section><div class="sh"><span class="idx">02</span><h2>Skill gates</h2></div>
{_gates(tasks)}</section>

<section><div class="sh"><span class="idx">03</span><h2>Uplift matrix</h2></div>
<p class="note">Every task against every measure at a glance. Result: did it work. Process: how directly the agent got
there (skill quality combines time, tokens, commands and retries). Code: the judge's review or code metrics, and file
layout. The tint grows with the size of the change.</p>
{_matrix(tasks)}</section>

<section><div class="sh"><span class="idx">04</span><h2>Scores by task</h2></div>
<div class="legend"><span><i style="background:var(--base)"></i>Baseline</span>
<span><i style="background:var(--skill)"></i>With skills</span>
<span><i style="background:var(--good);border-radius:2px"></i>gain</span>
<span><i style="background:var(--bad);border-radius:2px"></i>loss</span></div>
{_dumbbells(tasks)}</section>

<section><div class="sh"><span class="idx">05</span><h2>Exact numbers</h2></div>
<p class="note">The same measures as tables, baseline, skills and change side by side.</p>
<details class="more"><summary>Result accuracy</summary>
<p class="note">Pass: trials that passed every check. Outcome: the graded result (0-1): the task's gates, then its
graded parts such as model quality, best-model selection, correct statistics and privacy.</p>
{accuracy}
{gaps}</details>
<details class="more"><summary>Skill quality</summary>
<p class="note">Time, tokens and commands are scored against the best trial in the run that passed every gate; each
retry (a job run after the first, or a failed non-job command) costs 0.1.</p>
{skill_quality}</details>
<details class="more"><summary>Code quality and layout</summary>
<p class="note">Code quality: the judge's blind review of the code each trial created (or deterministic metrics
without a judge). Layout: standard file names and places.</p>
{code}</details>
<details class="more"><summary>Cost, source edits and failures</summary>
<p class="note">Source modified never changes the outcome; it costs the small "source unmodified" part of the overall
score.</p>
{notes}</details></section>

<section><div class="sh"><span class="idx">06</span><h2>How overall is weighted</h2></div>
<p class="note">docs/design.md, "Graded scores". Skill quality combines time, tokens, commands and retries in the same ratio.</p>
{_weights(weights)}</section>

<section><div class="sh"><span class="idx">07</span><h2>Runs</h2></div>
<div class="card scroll"><table class="t"><thead><tr><th class="l">Task</th><th class="l">Agent</th><th class="l">Run</th>
<th class="l">Reports</th></tr></thead><tbody>{run_rows}</tbody></table></div></section>
</main>
</body></html>
"""
