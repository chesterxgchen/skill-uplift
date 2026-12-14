import json

from skill_uplift import summary
from skill_uplift.loaders.harbor import TrialEvidence


def _run(jobs, name, commit):
    run = jobs / name
    run.mkdir(parents=True)
    (run / "sdk.lock.json").write_text(json.dumps({"sdk": "nvflare", "source": {"type": "repo", "commit": commit}}))
    return run


def _trial(arm, reward, seconds, tokens, checks=None):
    return TrialEvidence(
        arm=arm, task="fedstats-tabular", trial=f"{arm}-{reward}", agent="codex", agent_version=None, model=None,
        skills=(), rewards={"reward": reward, **(checks or {})}, reward_valid=True, agent_seconds=seconds,
        total_seconds=None, input_tokens=tokens, cache_tokens=None, output_tokens=None, cost_usd=None, exception=None,
    )


def test_runs_are_selected_by_commit_and_agent(tmp_path):
    keep = _run(tmp_path, "20261212_1-fedstats-tabular-codex-aaaa", "8587f97b7abc")
    _run(tmp_path, "20261212_2-fedstats-tabular-claude-bbbb", "8587f97b7abc")
    _run(tmp_path, "20261212_3-convert-pytorch-codex-cccc", "1111111")
    (tmp_path / "not-a-run").mkdir()
    assert summary.find_runs(tmp_path, commit="8587f97", agent="codex") == [keep]


def test_table_reports_pass_rates_time_and_with_skills_gaps(tmp_path, monkeypatch):
    run = _run(tmp_path, "20261212_1-fedstats-tabular-codex-aaaa", "8587f97b7abc")
    trials = [
        _trial("baseline", 0, 300, 1000, {"job_generated": 0}),
        _trial("with_skills", 1, 200, 1500, {"job_generated": 1}),
        _trial("with_skills", 0, 220, 1700, {"job_generated": 0}),
    ]
    monkeypatch.setattr(summary, "load_run", lambda _: trials)
    text = summary.render([run])
    row = next(line for line in text.splitlines() if line.startswith("| fedstats-tabular"))
    # The trials carry no graded evidence: pass rates stay, graded outcome is n/a.
    assert row.startswith("| fedstats-tabular | codex | 0/1 | 1/2 | +50 pts | n/a | n/a |")
    # No bench-engine records: commands and retries are n/a.
    assert "| 300s | 210s | -90s | n/a | n/a | n/a | n/a | 1,000 | 1,600 | +60% |" in row
    # More tokens with skills than without is flagged as a skill problem.
    assert "**fedstats-tabular**: 1,600 tokens with skills vs 1,000 baseline (+60%)" in text.split("more tokens than baseline")[1]
    assert "8587f97b7abc" in text
    assert "**fedstats-tabular**:" in text and "1/2" in text.split("did not always pass")[1]


def test_an_arm_with_no_scored_trials_shows_zero_and_keeps_other_rows(tmp_path, monkeypatch):
    failed = _run(tmp_path, "20261212_1-fedstats-image-codex-aaaa", "8587f97b7abc")
    good = _run(tmp_path, "20261212_2-fedstats-tabular-codex-bbbb", "8587f97b7abc")

    def network_failure(arm):
        t = _trial(arm, 0, 10, 100)
        return TrialEvidence(**{**t.__dict__, "rewards": {}, "reward_valid": False, "exception": "NetworkConnectionError"})

    runs = {
        failed: [network_failure("baseline"), network_failure("with_skills")],
        good: [_trial("baseline", 0, 300, 1000), _trial("with_skills", 1, 200, 1500)],
    }
    monkeypatch.setattr(summary, "load_run", lambda run: runs[run])
    text = summary.render([failed, good])
    rows = [line for line in text.splitlines() if line.startswith("| fedstats")]
    assert len(rows) == 2
    assert rows[0].startswith("| fedstats-tabular | codex | 0/1 | 0/1 | +0 pts |")  # the failed run, not a crash
    assert rows[0].endswith("| 2 | 20261212_1-fedstats-image-codex-aaaa |")  # both failures counted
    assert "| 0/1 | 1/1 | +100 pts |" in rows[1]


def test_html_summary_has_overview_and_category_sections(tmp_path, monkeypatch):
    from skill_uplift.summary_html import render_html

    run = _run(tmp_path, "20261212_1-fedstats-tabular-codex-aaaa", "8587f97b7abc")
    trials = [
        _trial("baseline", 0, 300, 1000, {"job_generated": 0}),
        _trial("with_skills", 1, 200, 1500, {"job_generated": 1}),
    ]
    monkeypatch.setattr(summary, "load_run", lambda _: trials)
    page = render_html(summary.collect([run]), tmp_path)
    for heading in ("Needs attention", "Uplift matrix", "Scores by task", "Exact numbers", "How overall is weighted", "Runs"):
        assert f"<h2>{heading}</h2>" in page
    for folded in ("Result accuracy", "Skill quality", "Code quality and layout", "Cost, source edits and failures"):
        assert f"<summary>{folded}</summary>" in page
    assert '<p class="verdict">Skill uplift summary</p>' in page  # a fixed title; the numbers are in the board
    assert "Without skills<small>0 of 1</small>" in page and "With skills<small>1 of 1</small>" in page
    # Matrix: more tokens with skills (1500 vs 1000) is worse, less time (200s vs 300s) better.
    assert 'class="cell bad" style="--a:1.00" title="1.5K with skills, 1K baseline"' in page
    import re

    time_cell = re.search(r'class="cell (\w+)"[^>]*title="200s with skills, 300s baseline"', page)
    assert time_cell and time_cell.group(1) == "good"
    assert "skills used more tokens than baseline" in page and "<script" not in page


def test_summary_json_lists_each_task_and_its_run(tmp_path, monkeypatch):
    import json

    run = _run(tmp_path, "20261212_1-fedstats-tabular-codex-aaaa", "8587f97b7abc")
    monkeypatch.setattr(summary, "load_run", lambda _: [_trial("with_skills", 1, 200, 1500, {"job_generated": 1})])
    data = json.loads(summary.to_json(summary.collect([run])))
    task = data["tasks"][0]
    assert task["task"] == "fedstats-tabular" and task["run_dir"].endswith("20261212_1-fedstats-tabular-codex-aaaa")
    assert task["arms"]["with_skills"]["pass"] == "1/1"


def test_html_token_headline_is_na_without_measurements(tmp_path, monkeypatch):
    from skill_uplift.summary_html import render_html

    run = _run(tmp_path, "20261212_1-fedstats-tabular-oracle-aaaa", "8587f97b7abc")
    trials = [_trial("baseline", 1, 30, None, {"job_generated": 1}), _trial("with_skills", 1, 30, None, {"job_generated": 1})]
    monkeypatch.setattr(summary, "load_run", lambda _: trials)
    page = render_html(summary.collect([run]), tmp_path)
    tile = page.split("Tokens per task")[1].split("</div></div>")[0]
    assert "n/a" in tile and ">0 " not in tile


def test_html_headline_compares_only_tasks_measured_in_both_arms(tmp_path):
    from skill_uplift.summary_html import render_html

    def task(name, base, skill):
        arm = lambda overall: {  # noqa: E731
            "trials": 1, "pass": "1/1", "pass_rate": 1.0, "seconds": 10, "tokens": 100, "cost": None,
            "code_quality": None, "layout": None, "failures": 0, "outcome": overall, "skill_quality": overall,
            "overall": overall, "commands": None, "retries": None, "source_modified": 0,
        }
        return {"task": name, "agent": "codex", "run": name, "run_dir": tmp_path / name, "commit": "c",
                "arms": {"baseline": arm(base), "with_skills": arm(skill)}, "weights": {}, "gaps": []}

    page = render_html([task("a", 0.5, 0.8), task("b", None, 0.2)], tmp_path)
    tile = page.split('<div class="label">Overall</div>')[1].split('class="tile"')[0]
    # Only task a counts: 0.80 vs 0.50, not a skills mean pulled down by task b.
    assert "0.80" in tile and "+0.30" in tile and "baseline 0.50" in tile


def test_html_verdict_matches_board_and_zero_baseline_change_is_tinted(tmp_path):
    from skill_uplift.summary_html import render_html

    def arm(trials, rate, cost):
        return {"trials": trials, "pass": "", "pass_rate": rate, "seconds": 10, "tokens": 100, "cost": cost,
                "code_quality": None, "layout": None, "failures": 0, "outcome": None, "skill_quality": None,
                "overall": None, "commands": None, "retries": None, "source_modified": 0}

    def task(name, base, skill):
        return {"task": name, "agent": "codex", "run": name, "run_dir": tmp_path / name, "commit": "c",
                "arms": {"baseline": base, "with_skills": skill}, "weights": {}, "gaps": []}

    paired = task("a", arm(2, 0.5, 0.0), arm(2, 1.0, 0.03))
    baseline_only = task("oracle", arm(1, 1.0, None), arm(0, None, None))
    page = render_html([paired, baseline_only], tmp_path)
    # The board counts the paired task only: 1 of 2 baseline passes, 50%.
    assert "Without skills<small>1 of 2</small>" in page and "Pass rate 50% without skills" in page
    # $0.00 -> $0.03 is a measured cost increase: tinted as worse, not neutral.
    assert 'class="cell bad" style="--a:1.00" title="$0.03 with skills, $0.00 baseline"' in page


def test_html_board_counts_each_arm_when_trial_counts_differ(tmp_path):
    from skill_uplift.summary_html import render_html

    def arm(trials, rate):
        return {"trials": trials, "pass": "", "pass_rate": rate, "seconds": 10, "tokens": 100, "cost": None,
                "code_quality": None, "layout": None, "failures": 0, "outcome": None, "skill_quality": None,
                "overall": None, "commands": None, "retries": None, "source_modified": 0}

    task = {"task": "a", "agent": "codex", "run": "a", "run_dir": tmp_path / "a", "commit": "c",
            "arms": {"baseline": arm(2, 1.0), "with_skills": arm(4, 0.75)}, "weights": {}, "gaps": []}
    page = render_html([task], tmp_path)
    assert "Without skills<small>2 of 2</small>" in page and "With skills<small>3 of 4</small>" in page
    assert "Pass rate 100% without skills, 75% with" in page


def test_markdown_row_links_the_run_reports_relative_to_the_summary(tmp_path, monkeypatch):
    run = _run(tmp_path / "jobs", "20261212_1-fedstats-tabular-codex-aaaa", "8587f97b7abc")
    (run / "report.md").write_text("# report")
    monkeypatch.setattr(summary, "load_run", lambda _: [_trial("baseline", 0, 300, 1000), _trial("with_skills", 1, 200, 900)])
    row = next(line for line in summary.render([run], out_dir=tmp_path).splitlines() if line.startswith("| fedstats"))
    # Only files that exist are linked: no bench/metrics_report.html here.
    assert row.endswith(f"| {run.name} [report](<jobs/{run.name}/report.md>) |")


def test_console_prints_one_short_line_per_task(tmp_path, monkeypatch):
    run = _run(tmp_path, "20261212_1-fedstats-tabular-codex-aaaa", "8587f97b7abc")
    monkeypatch.setattr(summary, "load_run", lambda _: [_trial("baseline", 0, 300, 1000), _trial("with_skills", 1, 200, 900)])
    lines = summary.console(summary.collect([run])).splitlines()
    assert len(lines) == 2 and lines[0].startswith("Code quality:")
    assert lines[1].split() == ["fedstats-tabular", "pass", "0/1", "->", "1/1", "overall", "n/a", "->", "n/a",
                                "time", "300s", "->", "200s", "tokens", "-10%"]


def test_console_shows_failures_and_tells_repeated_tasks_apart():
    def task(run, failures):
        arm = {"pass": "1/1", "overall": None, "seconds": 10, "tokens": 5, "failures": 0}
        return {"task": "fedstats-tabular", "run": run, "judges": {},
                "arms": {"baseline": arm, "with_skills": {**arm, "failures": failures}}}

    lines = summary.console([task("r-claude", 1), task("r-codex", 0)]).splitlines()[1:]
    assert lines[0].split()[:2] == ["fedstats-tabular", "(r-claude)"] and lines[0].endswith("failures 1")
    assert "(r-codex)" in lines[1] and "failures" not in lines[1]


def test_needs_attention_is_grouped_by_where_the_fix_goes():
    from skill_uplift.summary_html import _attention_html

    page = _attention_html([("Scores and cost", "s1"), ("Fix in Harness", "h1"), ("Fix in Skill", "k1"),
                            ("Fix in Skill", "k2")])
    order = [page.index(g) for g in ("Fix in Skill", "Fix in Harness", "Scores and cost")]
    assert order == sorted(order)
    assert 'Fix in Skill <span class="n">2</span>' in page
    assert "Nothing flagged" in _attention_html([])


def test_unscored_results_are_grouped_with_scores(monkeypatch):
    from skill_uplift import issues, summary_html

    monkeypatch.setattr(issues, "collect", lambda tasks, merge: [
        {"title": "Result could not be scored", "fix_in": "Harness or skill", "impact": "outcome n/a",
         "tasks": ["t"], "trials": [{"trial": "t__1", "task": "t", "run": "r", "detail": "d"}]}])
    assert [g for g, _ in summary_html._issue_items([], None, None)] == [summary_html.SCORES]


def test_skill_gates_are_one_group_open_when_a_gate_failed():
    from skill_uplift.summary_html import GATES, _attention_html

    failed = (GATES, "<b>s</b>: security gate failed")
    page = _attention_html([(GATES, "<b>t</b>: security gate incomplete"), failed, ("Fix in Harness", "h")])
    assert page.count('class="agroup"') == 2 and page.index("Fix in Harness") < page.index(GATES)
    assert f'<details class="agroup" open><summary>{GATES}' in page
    folded = _attention_html([(GATES, "<b>t</b>: security gate incomplete")])
    assert f'<details class="agroup"><summary>{GATES}' in folded
