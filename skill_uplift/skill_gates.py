"""Skill gates: SkillEvaluator Tier-1 static checks on the skills a run tests.

Tier-1 examines the skill files, not the trials, so it runs once per skills
content and is cached: every task of a sweep shares one skills build and one
scan. It runs keyless (no LLM checks) in a pinned image (docker/skill-gates/)
with the skills mounted read-only. It reads the skill files and never runs them;
it needs the network only for SkillSpector's vulnerability lookups (OSV.dev),
without which skills that declare dependencies come back incomplete. The cache
is kept per day, so new advisories appear in the next day's runs. A failed gate is reported, never
scored: the uplift results and exit codes do not change (docs/design.md, "Skill
gates").

Output: RUN_DIR/skill_gates.json, per skill the Tier-1 status, finding counts
by severity, the failed checks and the top findings with file and line.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE_DIR = ROOT / "docker" / "skill-gates"
CACHE_DIR = ROOT / ".cache" / "skill-gates"
RESULT_FILE = "skill_gates.json"
SKILLEVALUATOR_VERSION = "1.4.0"
PARALLEL = 4
TIMEOUT_SECONDS = 600
TOP_FINDINGS = 5
_SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}


def _digest_files(paths: list[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(root)).encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def image_tag() -> str:
    """The gate image, named by its Dockerfile: a changed pin builds a new image."""
    files = sorted(p for p in DOCKERFILE_DIR.rglob("*") if p.is_file())
    return f"skill-uplift-gates:{SKILLEVALUATOR_VERSION}-{_digest_files(files, DOCKERFILE_DIR)[:12]}"


def ensure_image() -> str:
    tag = image_tag()
    if subprocess.run(["docker", "image", "inspect", tag], capture_output=True, check=False).returncode != 0:
        print(f"Building {tag} (SkillEvaluator {SKILLEVALUATOR_VERSION}, a few minutes the first time) ...", flush=True)
        subprocess.run(["docker", "build", "--quiet", "-t", tag, str(DOCKERFILE_DIR)], check=True, stdout=subprocess.DEVNULL)
    return tag


def skill_dirs(skills: Path) -> list[Path]:
    return sorted(p.parent for p in skills.glob("*/SKILL.md") if not p.parent.is_symlink())


def skills_digest(skills: Path) -> str:
    files = sorted(p for d in skill_dirs(skills) for p in d.rglob("*") if p.is_file() and not p.is_symlink())
    return _digest_files(files, skills)


def summarize(name: str, report: dict | None, error: str = "") -> dict:
    """One skill's gate result from SkillEvaluator's tier1 JSON report."""
    if not isinstance(report, dict):
        return {"name": name, "status": "error", "reason": error or "no report", "severity_counts": {}, "failed_checks": [],
                "top_findings": []}
    findings = []
    for group in report.get("finding_groups") or []:
        if group.get("severity") not in ("critical", "high", "medium"):
            continue
        where = (group.get("occurrences") or [{}])[0]
        findings.append({
            "severity": group.get("severity"),
            "check": group.get("check_name") or group.get("category") or "",
            "message": str(group.get("message") or "")[:300],
            "file": where.get("file_path") or where.get("file") or "",
            "line": where.get("line_number") or where.get("line"),
        })
    findings.sort(key=lambda f: _SEVERITY_ORDER.get(f["severity"], 9))
    incomplete = report.get("incomplete_scans") or []
    # Why a scan was incomplete, from the validator that reported it.
    reasons = [
        str(e)[:300]
        for r in report.get("results") or []
        if r.get("incomplete_scans")
        for e in ((r.get("legacy") or {}).get("errors") or [])
    ]
    status = str(report.get("overall_status") or ("passed" if report.get("overall_passed") else "failed"))
    return {
        "name": name,
        "status": "incomplete" if incomplete and status == "passed" else status,
        "severity_counts": report.get("severity_counts") or {},
        "failed_checks": [r.get("validator") for r in report.get("results") or [] if r.get("status") == "failed"],
        "incomplete": [str(i)[:200] for i in incomplete],
        "reason": "; ".join(reasons)[:400] if incomplete else "",
        "top_findings": findings[:TOP_FINDINGS],
    }


def _scan(image: str, skills: Path, name: str, out: Path) -> dict:
    """Tier-1 on one skill: keyless, skills read-only (network for OSV.dev only)."""
    command = [
        "docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}",
        # SkillSpector's default OSV.dev timeout is too short for skills with many dependencies.
        "-e", "SKILLSPECTOR_OSV_TIMEOUT=60",
        "-v", f"{skills.resolve()}:/skills:ro", "-v", f"{out.resolve()}:/out",
        image, "tier1", f"/skills/{name}", "--no-llm", "-r", "json", "-o", f"/out/{name}",
    ]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=TIMEOUT_SECONDS, check=False)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return summarize(name, None, f"scan could not run: {type(exc).__name__}")
    report_path = out / name / "skillevaluator-tier1.json"
    try:
        report = json.loads(report_path.read_text())
    except (OSError, ValueError):
        why = (done.stderr.strip().splitlines() or ["no message"])[-1]
        return summarize(name, None, f"no report (exit {done.returncode}): {why}"[:300])
    return summarize(name, report)


def scan(skills: Path) -> dict:
    """Gate results for a skills folder, from the cache when the same skills
    were already scanned with the same image."""
    image = ensure_image()
    import datetime

    # Per day: vulnerability data changes even when the skills do not.
    today = datetime.date.today().isoformat()
    key = f"{skills_digest(skills)[:24]}-{image.rsplit('-', 1)[-1]}-{today}"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached = CACHE_DIR / f"{key}.json"
    # Tasks of a sweep start together: one scans, the others wait and reuse it.
    with open(CACHE_DIR / f"{key}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if cached.is_file():
            return json.loads(cached.read_text())
        names = [d.name for d in skill_dirs(skills)]
        with tempfile.TemporaryDirectory(prefix="gates-") as tmp:
            out = Path(tmp)
            with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
                results = list(pool.map(lambda n: _scan(image, skills, n, out), names))
        data = {
            "tool": "skillevaluator",
            "version": SKILLEVALUATOR_VERSION,
            "tier": "tier1 (static, no LLM)",
            "image": image,
            "skills_digest": key,
            "date": today,
            "skills": results,
            "passed": all(r["status"] == "passed" for r in results),
        }
        tmp_path = cached.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(data, indent=2) + "\n")
        tmp_path.replace(cached)
        return data


def gate_run(run_dir: Path) -> Path:
    """Scan the skills this run injects and write RUN_DIR/skill_gates.json."""
    skills = run_dir / "skills"
    if not skill_dirs(skills):
        raise SystemExit(f"{skills} has no skills to check")
    data = scan(skills)
    out = run_dir / RESULT_FILE
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(out)
    return out


def load(run_dir: Path) -> dict | None:
    """A run's gate results, or None when the gates did not run."""
    path = run_dir / RESULT_FILE
    if path.is_symlink() or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("skills"), list) else None


def failed(data: dict | None) -> list[dict]:
    """Skills whose gate did not pass (failed, incomplete or error)."""
    return [s for s in (data or {}).get("skills", []) if s.get("status") != "passed"]


def short_reason(skill: dict) -> str:
    """Why a skill did not pass, in a few words (the full reason stays in the file)."""
    reason = skill.get("reason") or ""
    if "reference_missing" in reason:
        return "analysis partial: the skill names files the scanner could not resolve"
    return reason[:160]


def describe(skill: dict) -> str:
    """One line: status, the failed checks and the first high finding."""
    text = f"{skill['name']}: {skill['status']}"
    if skill.get("failed_checks"):
        text += " (" + ", ".join(skill["failed_checks"]) + ")"
    top = (skill.get("top_findings") or [None])[0]
    if top and top.get("severity") in ("critical", "high"):
        where = f"{top['file']}:{top['line']}" if top.get("line") else top.get("file", "")
        text += f"; {top['severity']}: {top['check']}: {top['message']} ({where})"
    elif skill.get("reason"):
        text += f"; {short_reason(skill)}"
    return text

