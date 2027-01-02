"""SDK profiles and preparation.

An SDK plugin is a folder ``sdks/<name>/`` with ``profile.toml``, Harbor task
templates under ``templates/<template>/``, and an optional ``plugin.py``. ``prepare`` turns a profile into
what every run of that SDK needs:

- wheels: built from a git revision (``source.type = "repo"``), downloaded as
  the latest release from PyPI (``source.release_package``, when no ref or
  checkout is given), or copied from prebuilt files (``source.type = "wheels"``);
- the skills folder the with-skills arm injects;
- ``lock.json``: SDK id, source, revision, wheel hashes, skill names.

Results are cached under ``.cache/sdk/<name>/<id>/`` with a ``current`` link.
Nothing outside the cache is written; ``skill_uplift.task`` copies what a run
needs into that run's folder.
"""

from __future__ import annotations

import fcntl
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
import tomllib
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from skill_uplift.claude_auth import TOKEN_FILE, credential_files

ROOT = Path(__file__).resolve().parent.parent
SDKS_DIR = ROOT / "sdks"
CACHE_DIR = ROOT / ".cache" / "sdk"


@dataclass(frozen=True)
class Profile:
    name: str
    display_name: str
    source: dict
    build: dict
    skills_path: str
    skills_exclude: tuple[str, ...]
    default_template: str
    analysis_plugin: str  # SDK id for the copied agent-skills-bench analysis (capture and report rules)
    evaluation_criteria: str | None  # path in the SDK source to evaluation criteria for the report
    folder: Path
    template_evaluation_tasks: dict[str, str] = field(default_factory=dict)

    def template_dir(self, name: str | None = None) -> Path:
        template = self.folder / "templates" / (name or self.default_template)
        if not (template / "task.toml").is_file():
            available = sorted(p.name for p in (self.folder / "templates").glob("*") if (p / "task.toml").is_file())
            raise SystemExit(f"SDK {self.name} has no template {name or self.default_template!r}. Available: {', '.join(available)}")
        return template


def load_profile(name: str) -> Profile:
    folder = SDKS_DIR / name
    path = folder / "profile.toml"
    if not path.is_file():
        available = sorted(p.name for p in SDKS_DIR.iterdir() if (p / "profile.toml").is_file())
        raise SystemExit(f"Unknown SDK {name!r}. Available: {', '.join(available) or 'none'}")
    data = tomllib.loads(path.read_text())
    return Profile(
        name=data["name"],
        display_name=data.get("display_name", data["name"]),
        source=data.get("source", {}),
        build=data.get("build", {}),
        skills_path=data.get("skills", {}).get("path", "skills"),
        skills_exclude=tuple(data.get("skills", {}).get("exclude", [])),
        default_template=data.get("default_template", "default"),
        analysis_plugin=data.get("analysis_plugin", data["name"]),
        evaluation_criteria=data.get("evaluation_criteria"),
        folder=folder,
        template_evaluation_tasks=data.get("template_evaluation_tasks", {}),
    )


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _nearest_release(repo: Path, sha: str) -> str | None:
    try:
        tag = _git(repo, "describe", "--tags", "--abbrev=0", "--match", "[0-9]*.[0-9]*", sha)
    except subprocess.CalledProcessError:
        return None
    match = re.match(r"(\d+\.\d+\.\d+)", tag)
    return match.group(1) if match else None


def _skill_names(skills_dir: Path) -> list[str]:
    return sorted(p.parent.name for p in skills_dir.glob("*/SKILL.md"))


def _prepare_from_repo(profile: Profile, ref: str | None, repo_override: str | None) -> Path:
    repo = Path(os.path.expanduser(repo_override or os.environ.get("SDK_REPO") or profile.source["repo"]))
    ref = ref or profile.source.get("default_ref", "HEAD")
    sha = _git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}")
    out = CACHE_DIR / profile.name / sha
    if (out / "lock.json").is_file():
        return out

    work = _staging_dir(out)
    src, dist = work / "src", work / "dist"
    src.mkdir(parents=True)
    dist.mkdir()
    # git archive reads the checkout without changing it and applies export-subst.
    with tempfile.TemporaryFile() as archive:
        subprocess.run(["git", "-C", str(repo), "archive", sha], check=True, stdout=archive)
        archive.seek(0)
        with tarfile.open(fileobj=archive) as tar:
            tar.extractall(src, filter="data")

    env = dict(os.environ)
    version_env = profile.build.get("version_env")
    if version_env and version_env not in env:
        release = _nearest_release(repo, sha)
        if release:
            env[version_env] = release
    command = [part.format(dist=dist, src=src) for part in profile.build["command"]]
    subprocess.run(command, cwd=src, env=env, check=True, stdout=subprocess.DEVNULL)

    shutil.copytree(src / profile.skills_path, work / "skills")
    wheels = sorted(dist.glob(profile.build.get("wheel_glob", "*.whl")))
    if not wheels:
        shutil.rmtree(work, ignore_errors=True)
        raise SystemExit(f"Build produced no wheel matching {profile.build.get('wheel_glob')}")
    _write_lock(work, profile, {"type": "repo", "repo": str(repo), "ref": ref, "commit": sha}, wheels)
    return _publish_dir(work, out)


def _latest_release(package: str) -> tuple[str, list[dict]]:
    """The latest release on PyPI and its wheel files (filename, url, digests)."""
    with urllib.request.urlopen(f"https://pypi.org/pypi/{package}/json", timeout=60) as response:
        data = json.load(response)
    return data["info"]["version"], [f for f in data["urls"] if f.get("packagetype") == "bdist_wheel"]


def _download(entry: dict, dest: Path) -> None:
    path = dest / Path(entry["filename"]).name
    with urllib.request.urlopen(entry["url"], timeout=300) as response, open(path, "wb") as out:
        shutil.copyfileobj(response, out)
    if _sha256(path) != entry["digests"]["sha256"]:
        raise SystemExit(f"{path.name}: SHA-256 does not match PyPI")


def _prepare_release(profile: Profile) -> Path:
    """The latest PyPI release of the SDK, with the source and skills from that
    release's git tag in the checkout, so the wheel and the skills are the same
    version."""
    package = profile.source["release_package"]
    repo = Path(os.path.expanduser(profile.source["repo"]))
    version, files = _latest_release(package)
    try:
        sha = _git(repo, "rev-parse", "--verify", f"refs/tags/{version}^{{commit}}")
    except subprocess.CalledProcessError:
        raise SystemExit(f"{package} {version} is the latest release, but {repo} has no tag {version}; run git fetch --tags")
    out = CACHE_DIR / profile.name / f"release-{version}"
    if (out / "lock.json").is_file():
        return out

    work = _staging_dir(out)
    dist, src = work / "dist", work / "src"
    dist.mkdir(parents=True)
    src.mkdir()
    for entry in files:
        _download(entry, dist)
    with tempfile.TemporaryFile() as archive:
        # The whole tagged source, as for a ref: tasks may use a project in it (sdk_path).
        subprocess.run(["git", "-C", str(repo), "archive", sha], check=True, stdout=archive)
        archive.seek(0)
        with tarfile.open(fileobj=archive) as tar:
            tar.extractall(src, filter="data")
    if not (src / profile.skills_path).is_dir():
        shutil.rmtree(work, ignore_errors=True)
        raise SystemExit(f"tag {version} in {repo} has no {profile.skills_path}/ folder")
    shutil.copytree(src / profile.skills_path, work / "skills")
    wheels = sorted(dist.glob(profile.build.get("wheel_glob", "*.whl")))
    if not wheels:
        shutil.rmtree(work, ignore_errors=True)
        raise SystemExit(f"PyPI has no wheel for {package} {version}")
    _write_lock(
        work, profile,
        {"type": "release", "package": package, "version": version, "repo": str(repo), "tag": version, "commit": sha},
        wheels,
    )
    return _publish_dir(work, out)


def _prebuilt_skill_files(directory: Path, parents: frozenset[Path] = frozenset()) -> Iterator[Path]:
    """Follow directory links just as copytree does, so the checks and cache key cover their files."""
    resolved = directory.resolve()
    if resolved in parents:
        raise SystemExit("Prebuilt SDK skills contain a directory link cycle")
    parents = parents | {resolved}
    for path in directory.iterdir():
        if path.is_dir():
            yield from _prebuilt_skill_files(path, parents)
        elif path.is_file():
            yield path


def _prepare_from_wheels(profile: Profile) -> Path:
    wheel_paths = sorted(
        Path(p) for pattern in profile.source["wheels"] for p in glob.glob(os.path.expanduser(pattern))
    )
    skills = Path(os.path.expanduser(profile.source["skills"]))
    if not wheel_paths or not skills.is_dir():
        raise SystemExit("source.type = 'wheels' needs existing source.wheels files and a source.skills folder")
    inputs = wheel_paths + sorted(_prebuilt_skill_files(skills))
    # Check the originals before hashing or using a cached copy that has lost their identity.
    if any(credential_files(inputs)):
        raise SystemExit(f"Prebuilt SDK inputs include {TOKEN_FILE}. Remove the file or its links from the SDK inputs.")
    # Older keys omitted linked directories and could still return their files after removal.
    digest = hashlib.sha256(b"wheels-v2\0")
    for path in inputs:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    out = CACHE_DIR / profile.name / digest.hexdigest()[:16]
    if (out / "lock.json").is_file():
        return out
    work = _staging_dir(out)
    (work / "dist").mkdir(parents=True)
    for path in wheel_paths:
        shutil.copy2(path, work / "dist" / path.name)
    shutil.copytree(skills, work / "skills")
    wheels = sorted((work / "dist").glob("*.whl"))
    _write_lock(work, profile, {"type": "wheels", "wheels": [str(p) for p in wheel_paths]}, wheels)
    return _publish_dir(work, out)


def _staging_dir(out: Path) -> Path:
    """A private folder next to `out` to build in; concurrent runs never share one."""
    work = out.with_name(f".{out.name}.{os.getpid()}.{threading.get_ident()}.building")
    shutil.rmtree(work, ignore_errors=True)
    return work


def _publish_dir(work: Path, out: Path) -> Path:
    """Move a finished build into the cache.

    Runs under an exclusive lock per SDK cache folder, so checking for an
    existing build, removing a leftover one without lock.json (an interrupted
    build from an older version), and renaming ours into place cannot
    interleave with another run doing the same. If another run published the
    same build first, keep theirs and discard ours.
    """
    with open(out.parent / ".publish.lock", "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            if (out / "lock.json").is_file():
                shutil.rmtree(work, ignore_errors=True)
                return out
            if out.exists():
                shutil.rmtree(out)
            os.rename(work, out)
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)
    return out


def _write_lock(out: Path, profile: Profile, source: dict, wheels: list[Path]) -> None:
    lock = {
        "sdk": profile.name,
        "display_name": profile.display_name,
        "analysis_plugin": profile.analysis_plugin,
        "source": source,
        "wheels": [{"name": w.name, "sha256": _sha256(w)} for w in wheels],
        "skills": _skill_names(out / "skills"),
    }
    (out / "lock.json").write_text(json.dumps(lock, indent=2) + "\n")


def prepare(name: str, ref: str | None = None, repo: str | None = None) -> Path:
    """Build or collect the SDK; return its cache folder (lock.json, dist/, skills/, src/)."""
    profile = load_profile(name)
    source_type = profile.source.get("type", "repo")
    sdk_given = ref or repo or os.environ.get("SDK_REPO")
    if source_type == "repo" and profile.source.get("release_package") and not sdk_given:
        prepared = _prepare_release(profile)
    elif source_type == "repo":
        prepared = _prepare_from_repo(profile, ref, repo)
    elif source_type == "wheels":
        prepared = _prepare_from_wheels(profile)
    else:
        raise SystemExit(f"Unknown source.type {source_type!r} in {profile.folder / 'profile.toml'}")

    publish_current(CACHE_DIR / profile.name / "current", prepared.name)
    return prepared


def publish_current(link: Path, target: str) -> None:
    """Point `link` at `target` atomically.

    Concurrent runs may prepare the same SDK at the same time; unlinking and
    re-creating the link races between them (FileExistsError). A uniquely named
    staging link renamed over `link` replaces it in one step.
    """
    staging = link.with_name(f".{link.name}.{os.getpid()}.{threading.get_ident()}")
    staging.unlink(missing_ok=True)
    staging.symlink_to(target)
    os.replace(staging, link)


def current_dir(name: str) -> Path:
    return CACHE_DIR / name / "current"
