"""Skill gates: SkillEvaluator Tier-1 results, summarized and reported (never scored)."""

import json
from pathlib import Path

from skill_uplift import skill_gates

REPORT = {
    "overall_status": "failed",
    "severity_counts": {"critical": 0, "high": 1, "medium": 2, "low": 7},
    "incomplete_scans": [],
    "finding_groups": [
        {"severity": "low", "check_name": "SC1", "message": "unpinned", "occurrences": [{"file_path": "r.txt"}]},
        {"severity": "high", "check_name": "PE3", "message": "read private key",
         "occurrences": [{"file_path": "SKILL.md", "line_number": 82}]},
    ],
    "results": [{"validator": "Security Scan", "status": "failed"}, {"validator": "PII Scan", "status": "passed"}],
}


def test_summarize_keeps_failed_checks_and_high_findings_first():
    s = skill_gates.summarize("diag", REPORT)
    assert s["status"] == "failed" and s["failed_checks"] == ["Security Scan"]
    assert s["top_findings"][0] == {"severity": "high", "check": "PE3", "message": "read private key",
                                    "file": "SKILL.md", "line": 82}
    assert all(f["severity"] != "low" for f in s["top_findings"])
    assert skill_gates.describe(s) == "diag: failed (Security Scan); high: PE3: read private key (SKILL.md:82)"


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
    assert len(calls) == 4  # changed skills: scanned again


def test_report_and_summary_show_gates_without_changing_scores(tmp_path):
    from skill_uplift.report import gates_section

    run = tmp_path / "run"
    run.mkdir()
    assert "Not run" in "\n".join(gates_section(run))
    data = {"version": "1.4.0", "skills_digest": "k", "skills": [skill_gates.summarize("diag", REPORT),
            skill_gates.summarize("ok", {**REPORT, "overall_status": "passed", "results": [], "finding_groups": []})]}
    (run / skill_gates.RESULT_FILE).write_text(json.dumps(data))
    text = "\n".join(gates_section(run))
    assert "**1 skill(s) did not pass.**" in text and "| diag | failed | 0 | 1 | 2 | Security Scan |" in text
    assert "PE3: read private key (`SKILL.md:82`)" in text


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
    assert "<b>diag</b>: skill gate failed (SkillEvaluator Tier-1)" in page


def test_unresolved_references_get_a_short_reason():
    skill = {"name": "fs", "status": "incomplete", "reason": "skillspector JSON field ... [reference_resolution; reference_missing] ..."}
    assert skill_gates.describe(skill) == "fs: incomplete; analysis partial: the skill names files the scanner could not resolve"
