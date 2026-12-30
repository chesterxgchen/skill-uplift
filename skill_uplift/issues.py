"""Issues found across a sweep's runs, for the summary (docs/design.md, "Issues").

An issue is a problem to act on, not an observation: a failed check, an agent or
infrastructure failure, a trial that could not be scored, a routing detour, or a
fix the judge suggested. Issues come only from evidence the runs already record;
the same problem on several tasks is one issue. They are ordered by passes lost,
then unscored results, then cost, and each says where the fix belongs.
"""

from __future__ import annotations

import re
from pathlib import Path

ARM = "with_skills"  # issues are about the skills and the harness; baseline failures are expected
FIX_IN = {"skill": "Skill", "sdk": "NVFLARE SDK", "harness": "Harness"}


def _issue(key, title, fix_in, impact_rank, impact):
    return {"key": key, "title": title, "fix_in": fix_in, "rank": impact_rank, "impact": impact,
            "trials": [], "tasks": [], "details": []}


def _add(issue: dict, task: str, trial: str, run: str, detail: str = "") -> None:
    issue["trials"].append({"task": task, "trial": trial, "run": run, "detail": detail})
    if task not in issue["tasks"]:
        issue["tasks"].append(task)
    if detail and detail not in issue["details"]:
        issue["details"].append(detail)


def _edited_files(checks: dict) -> list[str]:
    delta = checks.get("workspace_delta") or {}
    return sorted({*delta.get("modified", []), *delta.get("deleted", [])})


def _na_reason(score) -> str | None:
    """Why a trial's overall score is n/a, numbers removed so like reasons group."""
    if score.overall is not None or not score.gates_passed:
        return None
    for reason in score.reasons:
        if "not measurable" in reason or "n/a" in reason:
            text = reason.split(": ", 1)[-1] if reason.startswith("overall n/a") else reason
            return re.sub(r"\d+", "N", text)
    return "overall score not computed"


def collect(tasks: list[dict], merge_file: Path | None = None) -> list[dict]:
    """The sweep's issues, most severe first. ``tasks`` as summary.collect returns them.

    The judge's suggestions come merged (MERGE_FILE, beside the summary, while current);
    without a current merge they are listed per run."""
    merged = merged_issues(tasks, merge_file)
    from skill_uplift import why, why_judge
    from skill_uplift.loaders.harbor import load_run
    from skill_uplift.plugins import load_plugin, source_unmodified_policy
    from skill_uplift.scoring import score_run

    issues: dict[tuple, dict] = {}

    def get(key, *args):
        if key not in issues:
            issues[key] = _issue(key, *args)
        return issues[key]

    for t in tasks:
        run_dir: Path = t["run_dir"]
        task, run = t["task"], t["run"]
        plugin = load_plugin(_sdk(run_dir))
        source_policy = source_unmodified_policy(run_dir)
        trials = [x for x in load_run(run_dir) if x.arm == ARM]
        scores = {s.trial: s for s in score_run(load_run(run_dir), run_dir)["trials"]}
        for x in trials:
            if x.exception:
                kind = x.exception.split(":", 1)[0].strip() or "exception"
                _add(get(("failure", kind), f"Agent or infrastructure failure: {kind}", "Harness", 0, "pass lost"),
                     task, x.trial, run, x.exception[:160])
                continue
            rewards = x.valid_rewards
            passed = rewards.get("reward", 0) >= 1
            source_required = source_policy if source_policy is not None else not passed
            # The table's pass rule: a score of 1 or more passes.
            named = [c for c, v in rewards.items() if c != "reward" and v < 1
                     and (c != "source_unmodified" or source_required)]
            if not rewards or (rewards.get("reward", 0) < 1 and not named):
                # Failed (or unscored) with no named check to explain it: the verdict itself is the issue.
                why_failed = "no valid verifier scores" if not rewards else "no named check failed"
                _add(get(("check", "reward"), "Trial failed without a named check", "Harness", 0, "pass lost"),
                     task, x.trial, run, why_failed)
            for check, value in rewards.items():
                if check == "reward" or value >= 1:
                    continue
                label = plugin.label(check)
                if check == "source_unmodified":
                    # A source edit fails the trial only when the task requires an untouched
                    # project; otherwise it costs its part of the overall score.
                    pass_lost = source_required and not passed
                    issue = get(("check", check, pass_lost), "Agent changed the user's existing files", "Skill",
                                0 if pass_lost else 2, "pass lost" if pass_lost else "overall score lowered")
                    detail = "edited " + ", ".join(f.removeprefix("source/") for f in _edited_files(x.checks))
                else:
                    issue = get(("check", check), f"{label} check failed", "Skill", 0, "pass lost")
                    detail = ""
                _add(issue, task, x.trial, run, detail)
            reason = _na_reason(scores.get(x.trial)) if x.trial in scores else None
            if reason:
                _add(get(("unscored", reason), "Result could not be scored", "Harness or skill", 1,
                         "overall score n/a"), task, x.trial, run, reason)
        # Skill-open order straight from the trial records (older why.json files lack it).
        for name, record in why._records(run_dir).get(ARM, []):
            tr = why.trial_breakdown(record) or {}
            tr["trial"] = name
            from skill_uplift import measurable

            if not measurable.readable(tr.get("unreadable")):
                continue  # skill reads come from the commands, which were not read
            opened = tr.get("skills_opened") or []
            for group in plugin.alternative_skills:
                used = [s for s in opened if s in group]
                if len(used) > 1:
                    _add(get(("detour", group), "Agent read more than one alternative skill", "Skill",
                             2, "extra skill text read"), task, tr["trial"], run, "read " + ", then ".join(used))
            # A cut the agent recovered from (it read the file again, whole) needs no fix.
            cuts = [c for c in tr.get("skill_text_cut") or [] if not c.get("recovered")]
            if cuts:
                # The agent saw only part of what it read: rules in the cut part never reached it.
                # One entry per trial, with every cut, so trial counts stay distinct.
                _add(get(("cut",), "Skill text was cut off when the agent read it", "Skill", 2,
                         "skill guidance not seen"), task, tr["trial"], run,
                     "; ".join(_cut_text(c) for c in cuts))
        judged = {} if merged is not None else (why_judge.load(run_dir) or {})
        for s in judged.get("suggestions") or []:
            fix = FIX_IN.get(str(s.get("target")), str(s.get("target") or "?").capitalize())
            issue = get(("judge", s.get("title")), s.get("title", ""), fix, 3, "suggested by the judge")
            _add(issue, task, "", run, (s.get("evidence") or [""])[0][:200])

    found = [i for i in issues.values() if i["trials"]] + (merged or [])
    return sorted(found, key=lambda i: (i["rank"], -len({(x["run"], x["trial"]) for x in i["trials"]}), i["title"]))


def _cut_text(cut: dict) -> str:
    """One cut skill read: what was cut and, when the agent re-read some of its
    files, which ones it never read again."""
    files = cut.get("files") or []
    text = f"{cut['cut']} cut from " + (", ".join(files) or "a skill read")
    missing = cut.get("not_reread")
    if missing is not None and files and len(missing) < len(files):
        text += "; not read again: " + ", ".join(missing)
    return text


def _sdk(run_dir: Path) -> str | None:
    import json

    lock = run_dir / "sdk.lock.json"
    try:
        return json.loads(lock.read_text()).get("sdk") if lock.is_file() else None
    except ValueError:
        return None


def markdown(issues: list[dict], out_dir: Path | None, run_dirs: dict[str, Path]) -> list[str]:
    """The summary's Issues section."""
    import os

    lines = ["## Issues", ""]
    if not issues:
        return lines + ["No issues found in the recorded evidence.", ""]
    base = (out_dir or Path.cwd()).resolve()
    for n, i in enumerate(issues, 1):
        trials = [x for x in i["trials"] if x["trial"]]
        count = f"{len(trials)} trial(s)" if trials else f"{len({x['run'] for x in i['trials']})} run(s)"
        where = ", ".join(i["tasks"])
        lines.append(f"{n}. **{i['title']}** — {i['impact']}; {count} in {where}. Fix in: {i['fix_in']}.")
        if i.get("evidence"):
            lines.append(f"   - {i['evidence']}")
        for x in i["trials"][:6]:
            report = run_dirs[x["run"]].resolve() / "report.md"
            link = f"[{x['trial'] or x['task']}](<{os.path.relpath(report, base)}>)"
            lines.append(f"   - {link}" + (f": {x['detail']}" if x["detail"] else ""))
        if len(i["trials"]) > 6:
            lines.append(f"   - and {len(i['trials']) - 6} more")
    return lines + [""]


# --- The judge's merge pass over the sweep (run by `uplift sweep`; `report` only reads it). ---

def merge_file(summary: Path) -> Path:
    """Where a summary's judge merge lives: beside it, named after it, so two
    summaries in one folder never share (or overwrite) a merge."""
    return summary.with_suffix(".issues.json")
SCHEMA = "issues-judge/1"
MERGE_PROMPT = """You merge suggested fixes from several benchmark runs of one SDK's agent skills into a
short list of distinct issues. Each suggestion below came from one run, with its target
(skill, sdk or harness), title and evidence. Group suggestions that describe the same problem,
even in different words. Keep a suggestion on its own only if nothing else matches it.
Do not invent issues or evidence; use only the suggestions given.

Reply with only a JSON object:
{"issues": [{"title": "<short imperative title>", "fix_in": "skill|sdk|harness",
             "suggestions": [<the numbers of the suggestions it merges>],
             "evidence": "<one sentence, citing the suggestions' evidence>"}]}

Suggestions:
"""


def judge_suggestions(tasks: list[dict]) -> list[dict]:
    """Every current per-run judge suggestion, numbered, with its run."""
    from skill_uplift import why_judge

    out = []
    for t in tasks:
        for s in (why_judge.load(t["run_dir"]) or {}).get("suggestions") or []:
            out.append({"n": len(out) + 1, "task": t["task"], "run": t["run"], "target": s.get("target"),
                        "title": s.get("title", ""), "evidence": (s.get("evidence") or [""])[0][:300]})
    return out


def _fingerprint(suggestions: list[dict]) -> str:
    import hashlib
    import json

    return hashlib.sha256(json.dumps(suggestions, sort_keys=True).encode()).hexdigest()[:16]


def merge(tasks: list[dict], out: Path, judge_name: str = "auto", model: str | None = None) -> Path | None:
    """Ask the judge to merge the runs' suggestions into issues; writes OUT (see merge_file)."""
    import json

    from skill_uplift import judge as judges
    from skill_uplift.code_review import parse_reply

    suggestions = judge_suggestions(tasks)
    if not suggestions:
        return None
    judge_name, model = judges.resolve(judge_name, tasks[0]["run_dir"], model)
    prompt = MERGE_PROMPT + "\n".join(
        f"{s['n']}. [{s['target']}] {s['title']} ({s['task']}): {s['evidence']}" for s in suggestions)
    try:
        reply = parse_reply(judges.ask(judge_name, prompt, model))
    except (judges.JudgeError, ValueError) as error:
        raise SystemExit(f"Issues judge {judge_name} failed: {error}") from error
    known = {s["n"] for s in suggestions}
    merged = []
    for item in reply.get("issues") or []:
        numbers = sorted({n for n in item.get("suggestions") or [] if isinstance(n, int) and n in known})
        if not numbers or not str(item.get("title") or "").strip():
            continue  # an issue citing no given suggestion is invented: dropped
        fix = str(item.get("fix_in") or "").lower()
        merged.append({"title": str(item["title"]).strip(), "fix_in": fix if fix in FIX_IN else "harness",
                       "suggestions": numbers, "evidence": str(item.get("evidence") or "")[:400]})
    from skill_uplift.runlock import write_report_file

    # Atomic and never through a link, as every report file.
    write_report_file(out, json.dumps({"schema": SCHEMA, "judge": judges.label(judge_name, model),
                                       "based_on": _fingerprint(suggestions), "issues": merged}, indent=2) + "\n")
    return out


def merged_issues(tasks: list[dict], path: Path | None) -> list[dict] | None:
    """The merge pass's issues while they match the runs' current suggestions; None otherwise."""
    import json

    if path is None:
        return None
    if path.is_symlink() or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    suggestions = judge_suggestions(tasks)
    if data.get("schema") != SCHEMA or data.get("based_on") != _fingerprint(suggestions):
        return None
    by_n = {s["n"]: s for s in suggestions}
    found = []
    for m in data.get("issues") or []:
        issue = _issue(("merged", m["title"]), m["title"], FIX_IN.get(m["fix_in"], "Harness"), 3,
                       "suggested by the judge")
        for n in m["suggestions"]:
            s = by_n[n]
            _add(issue, s["task"], "", s["run"], s["title"])
        issue["evidence"] = m.get("evidence", "")
        found.append(issue)
    # A suggestion the merge did not cite stays as its own issue: a partial merge loses nothing.
    cited = {n for m in data.get("issues") or [] for n in m["suggestions"]}
    for s in suggestions:
        if s["n"] not in cited:
            issue = _issue(("merged", s["n"]), s["title"], FIX_IN.get(str(s["target"]), "Harness"), 3,
                           "suggested by the judge")
            _add(issue, s["task"], "", s["run"], s["evidence"])
            found.append(issue)
    return found
