"""Skill gates: SkillEvaluator Tier-1 results, summarized and reported (never scored)."""

import json
import subprocess
from pathlib import Path

import pytest

from skill_uplift import skill_gates

REPORT = {
    "overall_status": "failed",
    "severity_counts": {"critical": 0, "high": 1, "medium": 2, "low": 7},
    "incomplete_scans": [],
    "finding_groups": [
        {"severity": "low", "check_name": "SC1", "message": "unpinned", "occurrences": [{"file_path": "r.txt"}]},
        {"severity": "high", "check_name": "PE3", "message": "read private key",
         "occurrences": [{"file_path": "SKILL.md", "line_number": 82}], "validators": ["Security Scan"],
         "suggestion": "Do not read private keys. Ask the user for the credential instead."},
    ],
    "results": [{"validator": "Security Scan", "status": "failed", "summary": {"high_count": 1}},
                {"validator": "PII Scan", "status": "passed"}, {"validator": "QUALITY", "status": "passed"}],
    "quality_summary": [{"overall_score": 92.5, "grade": "A"}],
}


def test_summarize_keeps_failed_checks_and_high_findings_first():
    s = skill_gates.summarize("diag", REPORT)
    assert s["status"] == "failed" and s["failed_checks"] == ["Security Scan"]
    assert s["top_findings"][0] == {"area": "security", "severity": "high", "check": "PE3",
                                    "message": "read private key", "file": "SKILL.md", "line": 82,
                                    "suggestion": "Do not read private keys. Ask the user for the credential instead."}
    assert s["quality"]["score"] == 92.5 and s["quality"]["grade"] == "A"
    assert all(f["severity"] != "low" for f in s["top_findings"])
    assert s["security"]["status"] == "failed" and s["security"]["failed_checks"] == ["Security Scan"]
    assert s["quality"]["status"] == "passed"
    assert skill_gates.describe(s) == ("diag: security failed, quality passed (Security Scan); "
                                       "high security: PE3: read private key (SKILL.md:82); "
                                       "fix: Do not read private keys. Ask the user for the credential instead.")


def test_incomplete_scan_is_not_a_pass_and_says_why():
    report = {**REPORT, "overall_status": "passed", "incomplete_scans": ["skillspector"], "finding_groups": [],
              "results": [{"validator": "Security Scan", "status": "passed", "incomplete_scans": ["skillspector"],
                           "legacy": {"errors": ["analysis partial: reference_missing"]}}]}
    s = skill_gates.summarize("fs", report)
    assert s["status"] == "incomplete" and "reference_missing" in s["reason"]
    assert skill_gates.failed({"skills": [s]}) == [s]


def test_missing_report_is_an_error_not_a_pass():
    s = skill_gates.summarize("x", None, "no report (exit 125): docker")
    assert s["status"] == "error" and skill_gates.failed({"skills": [s]})


def test_scan_reuses_the_cache_for_the_same_skills(tmp_path, monkeypatch):
    skills = tmp_path / "skills"
    for name in ("a", "b"):
        (skills / name).mkdir(parents=True)
        (skills / name / "SKILL.md").write_text(f"# {name}\n")
    calls = []
    monkeypatch.setattr(skill_gates, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(skill_gates, "ensure_image", lambda: "img:1.4.0-abc")
    monkeypatch.setattr(skill_gates, "_scan", lambda image, sk, name, out: calls.append(name) or
                        skill_gates.summarize(name, {**REPORT, "overall_status": "passed", "results": []}))
    first = skill_gates.scan(skills)
    second = skill_gates.scan(skills)
    assert sorted(calls) == ["a", "b"] and first == second and first["passed"]
    (skills / "a" / "SKILL.md").write_text("# a changed\n")
    skill_gates.scan(skills)
    assert sorted(calls) == ["a", "a", "b"]  # only the changed skill is scanned again
    subset = tmp_path / "subset"
    (subset / "b").mkdir(parents=True)
    (subset / "b" / "SKILL.md").write_text((skills / "b" / "SKILL.md").read_text())
    assert skill_gates.scan(subset)["skills"][0]["name"] == "b" and len(calls) == 3  # a task excluding a: cached


def test_report_and_summary_show_gates_without_changing_scores(tmp_path):
    from skill_uplift.report import gates_section

    run = tmp_path / "run"
    run.mkdir()
    assert "Not run" in "\n".join(gates_section(run))
    data = {"version": "1.4.0", "skills_digest": "k", "skills": [skill_gates.summarize("diag", REPORT),
            skill_gates.summarize("ok", {**REPORT, "overall_status": "passed", "finding_groups": [],
                                         "results": [{"validator": "Security Scan", "status": "passed"},
                                                     {"validator": "QUALITY", "status": "passed"}]})]}
    (run / skill_gates.RESULT_FILE).write_text(json.dumps(data))
    text = "\n".join(gates_section(run))
    assert "- Security: **1 of 2** skills passed" in text and "- Quality: **2 of 2** skills passed" in text
    assert "| diag | failed | passed | 92 (A) | 0 | 1 | 2 | Security Scan |" in text
    assert "(high security) PE3: read private key (`SKILL.md:82`)" in text


def test_linked_gates_file_is_ignored(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    target = tmp_path / "planted.json"
    target.write_text(json.dumps({"skills": []}))
    (run / skill_gates.RESULT_FILE).symlink_to(target)
    assert skill_gates.load(run) is None


def test_html_summary_has_gates_section_and_attention(tmp_path):
    from skill_uplift.summary_html import render_html

    arm = {"trials": 1, "pass": "1/1", "pass_rate": 1.0, "seconds": 10, "tokens": 100, "cost": None,
           "code_quality": None, "layout": None, "failures": 0, "outcome": None, "skill_quality": None,
           "overall": None, "commands": None, "retries": None, "source_modified": 0}
    gates = {"version": "1.4.0", "skills_digest": "k", "skills": [skill_gates.summarize("diag", REPORT)]}
    task = {"task": "a", "agent": "codex", "run": "a", "run_dir": Path(tmp_path / "a"), "commit": "c",
            "arms": {"baseline": arm, "with_skills": arm}, "weights": {}, "gaps": [], "gates": gates}
    page = render_html([task], tmp_path)
    assert "<h2>Skill gates</h2>" in page and '<span class="pill fail">failed</span>' in page
    assert "<b>diag</b>: security gate failed (Security Scan) (SkillEvaluator Tier-1)" in page
    assert "<span>security gates</span><b>0/1 skills</b>" in page and "<span>quality gates</span><b>1/1 skills</b>" in page


def test_unresolved_references_get_a_short_reason():
    skill = {"name": "fs", "status": "incomplete", "reason": "skillspector JSON field ... [reference_resolution; reference_missing] ..."}
    assert skill_gates.describe(skill) == ("fs: security incomplete, quality incomplete; "
                                           "analysis partial: the scanner could not resolve references the skill names")


def _stub_skills(tmp_path, monkeypatch, outcome):
    skills = tmp_path / "skills"
    (skills / "a").mkdir(parents=True)
    (skills / "a" / "SKILL.md").write_text("# a\n")
    calls = []
    monkeypatch.setattr(skill_gates, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(skill_gates, "ensure_image", lambda: "img:1.4.0-abc")
    monkeypatch.setattr(skill_gates, "_scan", lambda image, sk, name, out: calls.append(name) or outcome(name))
    return skills, calls


def test_scanner_error_is_not_cached_so_a_retry_scans_again(tmp_path, monkeypatch):
    skills, calls = _stub_skills(tmp_path, monkeypatch, lambda n: skill_gates.summarize(n, None, "docker error"))
    assert skill_gates.scan(skills)["skills"][0]["status"] == "error"
    skill_gates.scan(skills)
    assert calls == ["a", "a"]


def test_manual_rerun_refreshes_while_runs_reuse(tmp_path, monkeypatch):
    ok = {**REPORT, "overall_status": "passed", "finding_groups": [], "results": [{"validator": "QUALITY", "status": "passed"}]}
    skills, calls = _stub_skills(tmp_path, monkeypatch, lambda n: skill_gates.summarize(n, ok))
    skill_gates.scan(skills, reuse=True)
    skill_gates.scan(skills, reuse=True)  # another task of the sweep
    assert calls == ["a"]
    skill_gates.scan(skills, reuse=False)  # `skill-gates RUN` by hand
    assert calls == ["a", "a"]


def test_no_scan_starts_after_a_stop_signal(tmp_path, monkeypatch):
    monkeypatch.setattr(skill_gates, "_STOPPING", True)
    result = skill_gates._scan("img", tmp_path, "a", tmp_path)
    assert result["status"] == "error" and "stopped" in result["reason"]


def test_differing_results_for_the_same_skills_are_all_shown(tmp_path):
    from skill_uplift.summary import gate_sets, render
    from skill_uplift.summary_html import render_html

    arm = {"trials": 1, "pass": "1/1", "pass_rate": 1.0, "seconds": 10, "tokens": 100, "cost": None,
           "code_quality": None, "layout": None, "failures": 0, "outcome": None, "skill_quality": None,
           "overall": None, "commands": None, "retries": None, "source_modified": 0}
    ok = {**REPORT, "overall_status": "passed", "finding_groups": [],
          "results": [{"validator": "Security Scan", "status": "passed"}, {"validator": "QUALITY", "status": "passed"}]}

    def task(name, skill):
        gates = {"version": "1.4.0", "skills_digest": "k", "skills": [skill]}
        return {"task": name, "agent": "codex", "run": name, "run_dir": Path(tmp_path / name), "commit": "c",
                "arms": {"baseline": arm, "with_skills": arm}, "weights": {}, "gaps": [], "gates": gates}

    errored, passed, same = (task("a", skill_gates.summarize("diag", None, "boom")),
                             task("b", skill_gates.summarize("diag", ok)), task("c", skill_gates.summarize("diag", ok)))
    for order in ([errored, passed, same], [passed, same, errored]):
        sets = gate_sets(order)
        assert len(sets) == 2 and sorted(t for s in sets for t in s["tasks"]) == ["a", "b", "c"]
        page = render_html(order, tmp_path)
        assert "<b>differ between runs</b>" in page and "gates</span><b>0/1" not in page
        assert "<b>diag</b>: security gate error in a (SkillEvaluator Tier-1)" in page
        assert "Gate results differ between runs" in render([], order)
    assert len(gate_sets([passed, same])) == 1


def test_image_check_has_a_deadline(monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen[cmd[1]] = kw.get("timeout")
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))

    monkeypatch.setattr(skill_gates.subprocess, "run", fake_run)
    with pytest.raises(subprocess.TimeoutExpired):
        skill_gates.ensure_image()
    assert seen == {"image": skill_gates.INSPECT_TIMEOUT_SECONDS}


def test_unscanned_runs_and_repeated_tasks_are_named(tmp_path):
    from skill_uplift.summary import gate_sets, render
    from skill_uplift.summary_html import render_html

    arm = {"trials": 1, "pass": "1/1", "pass_rate": 1.0, "seconds": 10, "tokens": 100, "cost": None,
           "code_quality": None, "layout": None, "failures": 0, "outcome": None, "skill_quality": None,
           "overall": None, "commands": None, "retries": None, "source_modified": 0}
    ok = {**REPORT, "overall_status": "passed", "finding_groups": [],
          "results": [{"validator": "Security Scan", "status": "passed"}, {"validator": "QUALITY", "status": "passed"}]}

    def run(run_id, skill):
        gates = {"version": "1.4.0", "skills_digest": "k", "skills": [skill]} if skill else None
        return {"task": "fedstats", "agent": "codex", "run": run_id, "run_dir": Path(tmp_path / run_id), "commit": "c",
                "arms": {"baseline": arm, "with_skills": arm}, "weights": {}, "gaps": [], "gates": gates}

    # A passing scan and a run with no scan: the headline must not look green.
    partial = [run("r1", skill_gates.summarize("diag", ok)), run("r2", None)]
    page = render_html(partial, tmp_path)
    assert '<span class="stat good"><span>security gates' not in page
    assert "<span>gates not run</span><b>1 of 2 runs</b>" in page
    assert "<b>fedstats (r2)</b>: skill gates not run" in page
    assert "Not run for 1 of 2 runs: fedstats (r2)" in render([], partial)
    # The same task twice, one error and one pass: each result names its run.
    twice = [run("r1", skill_gates.summarize("diag", None, "boom")), run("r2", skill_gates.summarize("diag", ok))]
    assert sorted(s["tasks"][0] for s in gate_sets(twice)) == ["fedstats (r1)", "fedstats (r2)"]
    assert "security gate error in fedstats (r1)" in render_html(twice, tmp_path)


def test_a_sweep_run_takes_the_preflight_result_without_scanning(tmp_path, monkeypatch):
    monkeypatch.setattr(skill_gates, "ensure_image", lambda: (_ for _ in ()).throw(AssertionError("no scan")))
    prepared, run = tmp_path / "prepared", tmp_path / "run"
    for root in (prepared, run):
        for name in ("a", "b"):
            (root / "skills" / name).mkdir(parents=True)
            (root / "skills" / name / "SKILL.md").write_text(f"# {name}\n")
    errored = {**skill_gates.summarize("a", None, "boom"), "digest": skill_gates.skill_digest(prepared / "skills", "a")}
    passed = {**skill_gates.summarize("b", {**REPORT, "overall_status": "passed", "finding_groups": [], "results": []}),
              "digest": skill_gates.skill_digest(prepared / "skills", "b")}
    preflight = tmp_path / "skill_gates.json"
    assert skill_gates.adopt(run, preflight) is None  # no preflight result: not run, and no scan
    preflight.write_text(json.dumps({"version": "1.4.0", "skills": [errored, passed]}))
    skill_gates.adopt(run, preflight)
    got = {s["name"]: s for s in skill_gates.load(run)["skills"]}
    assert got["a"]["reason"] == "boom" and got["b"]["status"] == "passed"  # errors are taken as they are
    (run / "skills" / "b" / "SKILL.md").write_text("# b changed\n")
    skill_gates.adopt(run, preflight)
    assert "not in the sweep's preflight" in {s["name"]: s for s in skill_gates.load(run)["skills"]}["b"]["reason"]


def test_a_stop_signal_exits_with_the_signal_code(monkeypatch):
    monkeypatch.setattr(skill_gates, "_RUNNING", set())
    monkeypatch.setattr(skill_gates, "_STOPPING", False)
    with pytest.raises(SystemExit) as stop:
        skill_gates._stop_containers(2)
    assert stop.value.code == 130  # bin/run.sh and bin/sweep.sh stop on >= 128 instead of starting trials


def test_gate_fix_suggestions_reach_the_reports(tmp_path):
    from skill_uplift.report import gates_section

    long = ("Referenced artifact x.py was not completely inspected (partial). obfuscated_instruction_text "
            "(static_patterns_a, static_patterns_b, static_patterns_c): Obfuscated instruction text could not be "
            "fully evaluated by the deterministic layer. Review the target's analysis-completeness ledger and "
            "resolve all limitations. Keep required references; incomplete analysis is not proof of evasion.")
    short = skill_gates.short_suggestion(long)
    assert "static_patterns" not in short and len(short) <= 221 and short.endswith(".")
    run = tmp_path / "run"
    run.mkdir()
    data = {"version": "1.4.0", "skills_digest": "k", "skills": [skill_gates.summarize("diag", REPORT)]}
    (run / skill_gates.RESULT_FILE).write_text(json.dumps(data))
    text = "\n".join(gates_section(run))
    assert "  - Suggested fix (SkillEvaluator): Do not read private keys. Ask the user for the credential instead." in text
    assert "fix: Do not read private keys." in skill_gates.describe(data["skills"][0])


def test_unresolved_references_name_the_line_and_its_names(tmp_path):
    skill = tmp_path / "s"
    skill.mkdir()
    (skill / "SKILL.md").write_text("a\nUse `transformers.Trainer` here.\nmin: \"2.9.0\"\n")
    report = {"x": [{"path": "SKILL.md", "reason_code": "reference_missing", "start_line": 2},
                    {"path": "SKILL.md", "reason_code": "reference_missing", "start_line": 3},
                    {"path": "../outside", "reason_code": "reference_missing", "start_line": 1}]}
    refs = skill_gates.unresolved_references(report, skill)
    assert refs == [{"at": "../outside:1", "names": []}, {"at": "SKILL.md:2", "names": ["transformers.Trainer"]},
                    {"at": "SKILL.md:3", "names": ["2.9.0"]}]  # a path outside the skill is never read
    reason = skill_gates.short_reason({"reason": "x [reference_resolution; reference_missing]",
                                       "unresolved_references": refs[1:]})
    assert reason == ("analysis partial: the scanner could not resolve references at "
                      "SKILL.md:2 (transformers.Trainer), SKILL.md:3 (2.9.0)")


def test_the_cache_key_changes_with_the_result_format():
    # Results gained unresolved_references in schema 5: older cached results are not reused.
    assert skill_gates.SCHEMA >= 5


def _ref_report(path="SKILL.md", line=2):
    return {"results": [{"skillspector_completeness": {"records": [{"ledger_exceptions": [
        {"path": path, "start_line": line, "reason_code": "reference_missing"}]}]}}]}


def test_only_false_reference_misses_do_not_make_a_skill_incomplete(tmp_path):
    (tmp_path / "SKILL.md").write_text("---\n Pin `2.9.0` and write `job.py` with `torch.distributed`.\n")
    report = _ref_report()
    result = {"status": "incomplete", "security": {"status": "incomplete", "incomplete_checks": ["Security Scan"]},
              "quality": {"status": "passed"}, "incomplete": ["skillspector"],
              "unresolved_references": skill_gates.unresolved_references(report, tmp_path)}
    out = skill_gates.apply_scanner_notes(result, report, tmp_path)
    assert out["status"] == "passed" and out["security"]["status"] == "passed"
    assert out["unresolved_references"][0]["false_positive"] is True
    assert "scanner false positives" in skill_gates.short_reason(out)


def test_a_missing_document_keeps_the_skill_incomplete(tmp_path):
    (tmp_path / "SKILL.md").write_text("---\nSee `conversion-common.md`.\n")
    report = _ref_report()
    result = {"status": "incomplete", "security": {"status": "incomplete", "incomplete_checks": ["Security Scan"]},
              "quality": {"status": "passed"}, "incomplete": ["skillspector"],
              "unresolved_references": skill_gates.unresolved_references(report, tmp_path)}
    out = skill_gates.apply_scanner_notes(result, report, tmp_path)
    assert out["status"] == "incomplete" and "scanner_notes" not in out


def test_a_file_over_the_scanner_size_limit_is_named(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "big.py").write_text("#\n" * 90_000)
    report = {"results": [{"skillspector_completeness": {"records": [{"ledger_exceptions": [
        {"path": "scripts/big.py", "reason_code": "obfuscated_instruction_text"}]}]}}]}
    result = {"status": "failed", "security": {"status": "failed"}, "quality": {"status": "passed"},
              "unresolved_references": []}
    out = skill_gates.apply_scanner_notes(result, report, tmp_path)
    assert out["status"] == "failed"  # a note explains the failure; it does not clear it
    assert out["scanner_notes"] == ["scanner size limit: scripts/big.py is 180 KB; the scanner reports files over "
                                    "about 175 KB as obfuscated text; split the file"]
    assert "scanner size limit" in skill_gates.describe({**out, "name": "s", "top_findings": []})


def test_a_scanner_output_limit_is_named_and_keeps_the_skill_incomplete(tmp_path):
    (tmp_path / "SKILL.md").write_text("---\nPin `2.9.0`.\n")
    report = _ref_report()
    report["results"][0]["skillspector_completeness"]["records"][0]["ledger_exceptions"].append(
        {"path": "assets/requirements.txt", "reason_code": "output_limit"})
    result = {"status": "incomplete", "security": {"status": "incomplete", "incomplete_checks": ["Security Scan"]},
              "quality": {"status": "passed"}, "incomplete": ["skillspector"],
              "unresolved_references": skill_gates.unresolved_references(report, tmp_path)}
    out = skill_gates.apply_scanner_notes(result, report, tmp_path)
    assert out["status"] == "incomplete"
    assert out["scanner_notes"][0].startswith("scanner output limit") and "assets/requirements.txt" in out["scanner_notes"][0]



def test_an_output_limit_from_too_many_dependency_files_says_how_many_were_not_checked(tmp_path):
    (tmp_path / "SKILL.md").write_text("---\nPin `2.9.0`.\n")
    for name in ("a", "b", "c", "d", "e"):
        (tmp_path / "assets" / name).mkdir(parents=True)
        (tmp_path / "assets" / name / "requirements.txt").write_text("numpy\n")
    report = _ref_report()
    report["results"][0]["skillspector_completeness"]["records"][0]["ledger_exceptions"].append(
        {"path": "assets/e/requirements.txt", "reason_code": "output_limit"})
    result = {"status": "incomplete", "security": {"status": "incomplete", "incomplete_checks": ["Security Scan"]},
              "quality": {"status": "passed"}, "incomplete": ["skillspector"],
              "unresolved_references": skill_gates.unresolved_references(report, tmp_path)}
    out = skill_gates.apply_scanner_notes(result, report, tmp_path)
    assert out["status"] == "incomplete"
    assert "at most 4 dependency files per scan and this skill has 5" in out["scanner_notes"][0]
    assert "1 not checked" in out["scanner_notes"][0]

def test_a_real_miss_beyond_the_display_limit_keeps_the_skill_incomplete(tmp_path):
    lines = ["---"] + ["Pin `2.9.0`."] * 20 + ["See `references/missing.md`."]
    (tmp_path / "SKILL.md").write_text("\n".join(lines) + "\n")
    report = {"results": [{"skillspector_completeness": {"records": [{"ledger_exceptions": [
        {"path": "SKILL.md", "start_line": n, "reason_code": "reference_missing"} for n in range(2, 23)]}]}}]}
    result = {"status": "incomplete", "security": {"status": "incomplete", "incomplete_checks": ["Security Scan"]},
              "quality": {"status": "passed"}, "incomplete": ["skillspector"],
              "unresolved_references": skill_gates.unresolved_references(report, tmp_path)}
    assert len(result["unresolved_references"]) == skill_gates.MAX_UNRESOLVED  # the missing doc is past the limit
    out = skill_gates.apply_scanner_notes(result, report, tmp_path)
    assert out["status"] == "incomplete" and out["security"]["status"] == "incomplete"


def test_another_incomplete_check_keeps_its_verdict(tmp_path):
    (tmp_path / "SKILL.md").write_text("---\nPin `2.9.0`.\n")
    report = _ref_report()
    result = {"status": "incomplete", "incomplete": ["skillspector", "osv"],
              "security": {"status": "incomplete", "incomplete_checks": ["Security Scan", "Dependency Vulnerability Audit"]},
              "quality": {"status": "passed"}, "unresolved_references": skill_gates.unresolved_references(report, tmp_path)}
    out = skill_gates.apply_scanner_notes(result, report, tmp_path)
    assert out["status"] == "incomplete" and out["security"]["status"] == "incomplete"


@pytest.mark.parametrize("line", [
    'For `2.9.0`, read "conversion-common.md".',
    "Read `" + "references/" + "a" * 90 + ".md`.",
])
def test_every_name_on_the_line_is_classified(tmp_path, line):
    (tmp_path / "SKILL.md").write_text("---\n" + line + "\n")
    report = _ref_report()
    result = {"status": "incomplete", "security": {"status": "incomplete", "incomplete_checks": ["Security Scan"]},
              "quality": {"status": "passed"}, "incomplete": ["skillspector"],
              "unresolved_references": skill_gates.unresolved_references(report, tmp_path)}
    out = skill_gates.apply_scanner_notes(result, report, tmp_path)
    assert out["status"] == "incomplete"
