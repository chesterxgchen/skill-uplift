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

import hashlib
import json
import os
import re
import signal
import subprocess
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE_DIR = ROOT / "docker" / "skill-gates"
CACHE_DIR = ROOT / ".cache" / "skill-gates"
RESULT_FILE = "skill_gates.json"
SKILLEVALUATOR_VERSION = "1.4.0"
PARALLEL = 4
TIMEOUT_SECONDS = 600  # one skill's scan
BUILD_TIMEOUT_SECONDS = 1200  # the image build
INSPECT_TIMEOUT_SECONDS = 60  # checking whether the image exists
TOP_FINDINGS = 5
# Result format of skill_gates.json; part of the cache key.
SCHEMA = 6  # 5: unresolved_references; 6: scanner_notes
# SkillEvaluator Tier-1 checks by area. Anything not listed counts as quality.
# These are SkillEvaluator 1.4.0's validator display names, matched exactly: on
# an upgrade, compare them with a real report's results[].validator, or a
# renamed security check silently counts as quality.
SECURITY_CHECKS = (
    "Security Scan", "Secrets Detection", "Code Risk Analysis", "PII Scan", "Unicode Smuggling Detection",
    "Dependency Vulnerability Audit", "Code Integrity & Hygiene",
)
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
    inspect = subprocess.run(
        ["docker", "image", "inspect", tag], capture_output=True, check=False, timeout=INSPECT_TIMEOUT_SECONDS
    )
    if inspect.returncode != 0:
        print(f"Building {tag} (SkillEvaluator {SKILLEVALUATOR_VERSION}, a few minutes the first time) ...", flush=True)
        subprocess.run(
            ["docker", "build", "--quiet", "-t", tag, str(DOCKERFILE_DIR)],
            check=True, stdout=subprocess.DEVNULL, timeout=BUILD_TIMEOUT_SECONDS,
        )
    return tag


def skill_dirs(skills: Path) -> list[Path]:
    return sorted(p.parent for p in skills.glob("*/SKILL.md") if not p.parent.is_symlink())


def skills_digest(skills: Path) -> str:
    files = sorted(p for d in skill_dirs(skills) for p in d.rglob("*") if p.is_file() and not p.is_symlink())
    return _digest_files(files, skills)


def summarize(name: str, report: dict | None, error: str = "") -> dict:
    """One skill's gate result from SkillEvaluator's tier1 JSON report."""
    if not isinstance(report, dict):
        none = {"status": "error", "failed_checks": [], "incomplete_checks": [], "checks": 0, "severity_counts": {}}
        return {"name": name, "status": "error", "reason": error or "no report", "severity_counts": {}, "failed_checks": [],
                "top_findings": [], "security": dict(none), "quality": {**none, "score": None, "grade": None}}
    results = [r for r in report.get("results") or [] if isinstance(r, dict)]
    findings = []
    for group in report.get("finding_groups") or []:
        if group.get("severity") not in ("critical", "high", "medium"):
            continue
        where = (group.get("occurrences") or [{}])[0]
        validators = group.get("validators") or []
        findings.append({
            "area": "security" if set(validators) & set(SECURITY_CHECKS) or group.get("category") == "SECURITY"
            else "quality",
            "severity": group.get("severity"),
            "check": group.get("check_name") or group.get("category") or "",
            "message": str(group.get("message") or "")[:300],
            "file": where.get("file_path") or where.get("file") or "",
            "line": where.get("line_number") or where.get("line"),
            # SkillEvaluator's own fix suggestion for the finding (no model); None when it gives none.
            "suggestion": str(group["suggestion"])[:2000] if group.get("suggestion") else None,
        })
    findings.sort(key=lambda f: (_SEVERITY_ORDER.get(f["severity"], 9), f["area"] != "security"))
    incomplete = report.get("incomplete_scans") or []
    # Why a scan was incomplete, from the validator that reported it.
    reasons = [
        str(e)[:300]
        for r in report.get("results") or []
        if r.get("incomplete_scans")
        for e in ((r.get("legacy") or {}).get("errors") or [])
    ]
    status = str(report.get("overall_status") or ("passed" if report.get("overall_passed") else "failed"))
    def area(in_area) -> dict:
        checks = [r for r in results if in_area(r.get("validator"))]
        failed_checks = [r.get("validator") for r in checks if r.get("status") == "failed"]
        partial = [r.get("validator") for r in checks if r.get("incomplete_scans")]
        counts = {k: sum(int((r.get("summary") or {}).get(f"{k}_count") or 0) for r in checks)
                  for k in ("critical", "high", "medium")}
        state = "failed" if failed_checks else ("incomplete" if partial else ("passed" if checks else "not run"))
        return {"status": state, "failed_checks": failed_checks, "incomplete_checks": partial,
                "checks": len(checks), "severity_counts": counts}

    security = area(lambda v: v in SECURITY_CHECKS)
    quality = area(lambda v: v not in SECURITY_CHECKS)
    summary = next((q for q in report.get("quality_summary") or [] if isinstance(q, dict)), {})
    quality["score"] = summary.get("overall_score")
    quality["grade"] = summary.get("grade")
    return {
        "name": name,
        "security": security,
        "quality": quality,
        "status": "incomplete" if incomplete and status == "passed" else status,
        "severity_counts": report.get("severity_counts") or {},
        "failed_checks": [r.get("validator") for r in report.get("results") or [] if r.get("status") == "failed"],
        "incomplete": [str(i)[:200] for i in incomplete],
        "reason": "; ".join(reasons)[:400] if incomplete else "",
        "top_findings": findings[:TOP_FINDINGS],
    }


_RUNNING: set[str] = set()
_STOPPING = False


def _stop_containers(signum=None, frame=None) -> None:
    """Stop this process's scan containers (when the run exits early), then exit.
    No new scan starts once stopping: queued skills are cancelled."""
    global _STOPPING
    _STOPPING = True
    for container in list(_RUNNING):
        subprocess.run(["docker", "kill", container], capture_output=True, check=False, timeout=30)
    if signum is not None:
        raise SystemExit(128 + signum)


def _scan(image: str, skills: Path, name: str, out: Path) -> dict:
    """Tier-1 on one skill: keyless, skills read-only (network for OSV.dev only)."""
    if _STOPPING:
        return summarize(name, None, "stopped: the run exited")
    container = f"skill-gates-{uuid.uuid4().hex[:12]}"
    command = [
        "docker", "run", "--rm", "--name", container, "--user", f"{os.getuid()}:{os.getgid()}",
        "-v", f"{skills.resolve()}:/skills:ro", "-v", f"{out.resolve()}:/out",
        image, "tier1", f"/skills/{name}", "--no-llm", "-r", "json", "-o", f"/out/{name}",
    ]
    _RUNNING.add(container)
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=TIMEOUT_SECONDS, check=False)
    except (subprocess.TimeoutExpired, OSError) as exc:
        subprocess.run(["docker", "kill", container], capture_output=True, check=False, timeout=30)
        return summarize(name, None, f"scan could not run: {type(exc).__name__}")
    finally:
        _RUNNING.discard(container)
    report_path = out / name / "skillevaluator-tier1.json"
    try:
        report = json.loads(report_path.read_text())
    except (OSError, ValueError):
        why = (done.stderr.strip().splitlines() or ["no message"])[-1]
        return summarize(name, None, f"no report (exit {done.returncode}): {why}"[:300])
    result = summarize(name, report)
    result["unresolved_references"] = unresolved_references(report, skills / name)
    return apply_scanner_notes(result, report, skills / name)


MAX_UNRESOLVED = 20


def unresolved_references(report: dict, skill_dir: Path, full: bool = False) -> list[dict]:
    """Where the scanner could not resolve a reference, and the names on that
    line: the report gives only the location, so the line is read back. Kept
    short for the report unless full (every location and name, for decisions)."""
    found: dict[tuple, dict] = {}

    def walk(node):
        if isinstance(node, dict):
            if node.get("reason_code") == "reference_missing" and node.get("path") and node.get("start_line"):
                found.setdefault((str(node["path"]), int(node["start_line"])), {})
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(report)
    out = []
    for path, line in sorted(found):
        target = (skill_dir / path).resolve()
        text = ""
        if target.is_relative_to(skill_dir.resolve()) and target.is_file():
            lines = target.read_text(errors="replace").splitlines()
            text = lines[line - 1] if 0 < line <= len(lines) else ""
        if full:  # for decisions: every backticked and quoted name, any length
            names = re.findall(r"`([^`]+)`", text) + re.findall(r'"([^"]+)"', text)
        else:  # for display: short names, backticked first
            names = re.findall(r"`([^`]{1,80})`", text) or re.findall(r'"([^"]{1,40})"', text)
        out.append({"at": f"{path}:{line}", "names": names if full else names[:4]})
    return out if full else out[:MAX_UNRESOLVED]


# The scanner reports a file it stopped analyzing at an internal limit as
# "obfuscated instruction text"; found by bisection: 175,022 bytes passes,
# 175,541 bytes (the same file padded with comments) is flagged.
SIZE_LIMIT_BYTES = 175_000
# An unresolved name that could be a file the skill ships: a path, or a
# document. Anything else (a version, a module, a command, a file the agent
# writes such as job.py) is the scanner reading backticked text as a file.
_FILE_REFERENCE = re.compile(r"/|\.(md|txt|ya?ml|json|toml)$")


def _ledger_reasons(report: dict) -> list[dict]:
    """The scanner's ledger exceptions: why it left part of the skill unanalyzed."""
    out = []

    def walk(node):
        if isinstance(node, dict):
            for exc in node.get("ledger_exceptions") or []:
                if isinstance(exc, dict):
                    out.append(exc)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(report)
    return out


# SkillSpector sends one OSV query batch per dependency file, at most this many a scan
# (MAX_OSV_QUERY_BATCHES in its osv_client.py); further files end the scan as output_limit.
OSV_BATCH_LIMIT = 4
_DEPENDENCY_FILES = re.compile(r"(requirements[\w.-]*\.txt|pyproject\.toml|package\.json|Pipfile|setup\.py)$")


def dependency_files(skill_dir: Path) -> list[str]:
    """The skill's dependency manifests, as the scanner's dependency audit finds them."""
    return sorted(str(p.relative_to(skill_dir)) for p in skill_dir.rglob("*")
                  if p.is_file() and _DEPENDENCY_FILES.search(p.name) and "__pycache__" not in p.parts)


def apply_scanner_notes(result: dict, report: dict, skill_dir: Path) -> dict:
    """Say what scanner limits are behind a result, and do not count a scan
    as incomplete when only false reference misses made it so."""
    notes = []
    reasons = _ledger_reasons(report)
    sized = set()
    for exc in reasons:
        path = str(exc.get("path") or "")
        target = (skill_dir / path).resolve() if path else None
        if (exc.get("reason_code") == "obfuscated_instruction_text" and path not in sized and target
                and target.is_relative_to(skill_dir.resolve()) and target.is_file()
                and target.stat().st_size > SIZE_LIMIT_BYTES):
            sized.add(path)
            notes.append(f"scanner size limit: {path} is {target.stat().st_size // 1000} KB; the scanner reports "
                         f"files over about {SIZE_LIMIT_BYTES // 1000} KB as obfuscated text; split the file")
    capped = sorted({str(exc.get("path")) for exc in reasons if exc.get("reason_code") == "output_limit"})
    if capped:
        deps = dependency_files(skill_dir)
        if len(deps) > OSV_BATCH_LIMIT:
            notes.append(f"scanner output limit: the scanner looks up at most {OSV_BATCH_LIMIT} dependency files "
                         f"per scan and this skill has {len(deps)} ({', '.join(deps[:6])}); "
                         f"{len(deps) - OSV_BATCH_LIMIT} not checked, so the scan is incomplete; merge or "
                         "remove dependency files")
        else:
            notes.append(f"scanner output limit reported at {', '.join(capped[:3])}: the scanner hit an internal "
                         "cap there, a scanner limit rather than a finding in that file")
    # Decided on every location and name, not the shortened list the report shows.
    refs = unresolved_references(report, skill_dir, full=True)
    codes = {str(exc.get("reason_code")) for exc in reasons}
    real = {r["at"] for r in refs if not r["names"] or any(_FILE_REFERENCE.search(n) for n in r["names"])}
    for r in result.get("unresolved_references") or []:
        r["false_positive"] = r["at"] not in real
    # From the full list: the stored one is capped for display.
    result["real_missing_references"] = len(real)
    if refs and not real:
        notes.append(f"scanner false positives: {len(refs)} unresolved names are not files "
                     "(versions, modules, commands, files the agent writes)")
    # Only SkillSpector's scan is explained by its ledger: any other incomplete
    # check (a dependency audit, say) keeps its verdict.
    only_ledger = (set(result.get("incomplete") or []) <= {"skillspector"}
                   and all(set((result.get(a) or {}).get("incomplete_checks") or []) <= {"Security Scan"}
                           for a in ("security", "quality")))
    if refs and not real and codes <= {"reference_missing"} and only_ledger:
        if result.get("status") == "incomplete":
            result["status"] = "passed"
        for area in ("security", "quality"):
            if result.get(area, {}).get("status") == "incomplete":
                result[area]["status"] = "passed"
    if notes:
        result["scanner_notes"] = notes
    return result


def skill_digest(skills: Path, name: str) -> str:
    """One skill's content (its folder under skills/)."""
    d = skills / name
    return _digest_files(sorted(p for p in d.rglob("*") if p.is_file() and not p.is_symlink()), skills)


def scan(skills: Path, reuse: bool = True) -> dict:
    """Gate results for a skills folder, cached per skill. With reuse, a
    same-day result for the same skill content and image comes from the cache,
    so a sweep that scanned its prepared skills once serves every task, even one
    that excludes some of them; without reuse every skill is scanned again. A
    result with a scanner error is never cached, so a retry scans again. No
    lock: two cold scans only repeat work, and each cache write is atomic."""
    import datetime

    image = ensure_image()
    # Per day: vulnerability data changes even when the skills do not.
    today = datetime.date.today().isoformat()
    suffix = f"{image.rsplit('-', 1)[-1]}-{today}-v{SCHEMA}"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    names = [d.name for d in skill_dirs(skills)]
    paths = {n: CACHE_DIR / f"{skill_digest(skills, n)[:24]}-{suffix}.json" for n in names}
    results: dict[str, dict] = {}
    if reuse:
        for n, path in paths.items():
            try:
                results[n] = json.loads(path.read_text())
            except (OSError, ValueError):
                pass
    todo = [n for n in names if n not in results]
    if todo:
        with tempfile.TemporaryDirectory(prefix="gates-") as tmp:
            out = Path(tmp)
            pool = ThreadPoolExecutor(max_workers=PARALLEL)
            try:
                scanned = list(pool.map(lambda n: _scan(image, skills, n, out), todo))
            finally:
                # On a stop signal, queued skills never start and running scans are not awaited.
                pool.shutdown(wait=not _STOPPING, cancel_futures=True)
        for n, result in zip(todo, scanned):
            results[n] = result
            if result["status"] == "error":
                paths[n].unlink(missing_ok=True)  # a scanner error: the next run scans again
                continue
            tmp_path = paths[n].with_suffix(f".{os.getpid()}.tmp")
            tmp_path.write_text(json.dumps(result, indent=2) + "\n")
            tmp_path.replace(paths[n])
    # Each result names the content it describes, so a run can take it from a
    # sweep's preflight only when its copy of the skill is the same.
    ordered = [{**results[n], "digest": skill_digest(skills, n)} for n in names]
    return {
        "tool": "skillevaluator",
        "schema": SCHEMA,
        "version": SKILLEVALUATOR_VERSION,
        "tier": "tier1 (static, no LLM)",
        "image": image,
        "skills_digest": skills_digest(skills),
        "date": today,
        "skills": ordered,
        "passed": all(r["status"] == "passed" for r in ordered),
    }


def scan_stoppable(skills: Path, reuse: bool) -> dict:
    """scan() for a CLI process: SIGTERM or Ctrl-C stops queued scans and kills
    running containers."""
    if not skill_dirs(skills):
        raise SystemExit(f"{skills} has no skills to check")
    signal.signal(signal.SIGTERM, _stop_containers)
    signal.signal(signal.SIGINT, _stop_containers)
    return scan(skills, reuse=reuse)


def gate_run(run_dir: Path, reuse: bool = False) -> Path:
    """Scan the skills this run injects and write RUN_DIR/skill_gates.json.
    bin/run.sh passes reuse, so a run copies the result its sweep scanned
    before the tasks started; a manual rerun scans again."""
    skills = run_dir / "skills"
    if not skill_dirs(skills):
        raise SystemExit(f"{skills} has no skills to check")
    data = scan_stoppable(skills, reuse=reuse)
    out = run_dir / RESULT_FILE
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(out)
    return out


def adopt(run_dir: Path, preflight: Path) -> Path | None:
    """Take this run's gate results from its sweep's preflight scan instead of
    scanning, so no scan runs while another task's trials do; scan errors are
    taken as they are (a manual `skill-gates RUN` rescans). A skill missing from
    the preflight, or changed since, is an error result. With no preflight
    result at all, the run has no gates (shown as not run)."""
    try:
        data = json.loads(preflight.read_text()) if not preflight.is_symlink() else None
    except (OSError, ValueError):
        data = None
    if not isinstance(data, dict):
        return None
    skills = run_dir / "skills"
    by_name = {s.get("name"): s for s in data.get("skills") or []}
    results = []
    for d in skill_dirs(skills):
        found = by_name.get(d.name)
        if found and found.get("digest") == skill_digest(skills, d.name):
            results.append(found)
        else:
            results.append(summarize(d.name, None, "not in the sweep's preflight scan (or changed since)"))
    out = run_dir / RESULT_FILE
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({**data, "skills_digest": skills_digest(skills), "skills": results,
                               "passed": all(r["status"] == "passed" for r in results)}, indent=2) + "\n")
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


def area_status(skill: dict, name: str) -> str:
    """A skill's security or quality verdict; older results without areas use the overall status."""
    return (skill.get(name) or {}).get("status") or skill.get("status", "error")


def counts(data: dict | None) -> dict:
    """Skills per security verdict and per quality verdict."""
    out = {"skills": 0, "security_passed": 0, "quality_passed": 0}
    for skill in (data or {}).get("skills", []):
        out["skills"] += 1
        out["security_passed"] += area_status(skill, "security") == "passed"
        out["quality_passed"] += area_status(skill, "quality") == "passed"
    return out


def short_reason(skill: dict) -> str:
    """Why a skill did not pass, in a few words (the full reason stays in the file)."""
    if skill.get("scanner_notes"):
        return "; ".join(skill["scanner_notes"])
    reason = skill.get("reason") or ""
    if "reference_missing" in reason:
        refs = skill.get("unresolved_references") or []
        where = ", ".join(f"{r['at']} ({', '.join(r['names'][:2])})" if r["names"] else r["at"] for r in refs[:3])
        more = f" and {len(refs) - 3} more" if len(refs) > 3 else ""
        return ("analysis partial: the scanner could not resolve references"
                + (f" at {where}{more}" if where else " the skill names"))
    return reason[:160]


_PATTERN_LIST = re.compile(r"\s*\((?:[a-z0-9_]+,\s*)+[a-z0-9_]+\)")


def short_suggestion(text: str | None, limit: int = 220) -> str:
    """A finding's fix suggestion for a report line: scanner pattern lists
    dropped, cut at a sentence end near the limit (the full text stays in
    skill_gates.json)."""
    text = _PATTERN_LIST.sub("", " ".join((text or "").split()))
    if len(text) <= limit:
        return text
    cut = text.rfind(". ", 0, limit)
    return text[: cut + 1] if cut > 40 else text[:limit].rstrip() + "..."


def describe(skill: dict) -> str:
    """One line: status, the failed checks and the first high finding."""
    text = f"{skill['name']}: security {area_status(skill, 'security')}, quality {area_status(skill, 'quality')}"
    if skill.get("failed_checks"):
        text += " (" + ", ".join(skill["failed_checks"]) + ")"
    top = (skill.get("top_findings") or [None])[0]
    if top and top.get("severity") in ("critical", "high"):
        where = f"{top['file']}:{top['line']}" if top.get("line") else top.get("file", "")
        area = f" {top['area']}" if top.get("area") else ""
        text += f"; {top['severity']}{area}: {top['check']}: {top['message']} ({where})"
        if top.get("suggestion"):
            text += f"; fix: {short_suggestion(top['suggestion'])}"
    elif skill.get("reason") and skill.get("status") != "passed" and not skill.get("scanner_notes"):
        text += f"; {short_reason(skill)}"
    for note in skill.get("scanner_notes") or []:
        text += f"; {note}"
    return text

