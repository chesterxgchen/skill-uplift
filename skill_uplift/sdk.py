"""SDK profiles and preparation.

An SDK plugin is a folder ``sdks/<name>/`` with ``profile.toml``, ``tasks/``,
and an optional ``plugin.py``. ``prepare`` turns a profile into the inputs every
task of that SDK needs:

- wheels: built from a git revision (``source.type = "repo"``) or copied from
  prebuilt files (``source.type = "wheels"``);
- the skills folder the with-skills arm injects;
- ``lock.json``: SDK id, source, revision, wheel hashes, skill names.

Results are cached under ``.cache/sdk/<name>/<id>/`` with a ``current`` link,
then staged into each task's ``environment/sdk/`` (and ``environment/source/``
when the task names a starting project in the SDK source).
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SDKS_DIR = ROOT / "sdks"
CACHE_DIR = ROOT / ".cache" / "sdk"


@dataclass(frozen=True)
class Profile:
    name: str
    display_name: str
    default_task: str | None
    source: dict
    build: dict
    skills_path: str
    folder: Path

    @property
    def tasks_dir(self) -> Path:
        return self.folder / "tasks"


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
        default_task=data.get("default_task"),
        source=data.get("source", {}),
        build=data.get("build", {}),
        skills_path=data.get("skills", {}).get("path", "skills"),
        folder=folder,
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

    shutil.rmtree(out, ignore_errors=True)
    src, dist = out / "src", out / "dist"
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

    shutil.copytree(src / profile.skills_path, out / "skills")
    wheels = sorted(dist.glob(profile.build.get("wheel_glob", "*.whl")))
    if not wheels:
        raise SystemExit(f"Build produced no wheel matching {profile.build.get('wheel_glob')}")
    _write_lock(out, profile, {"type": "repo", "repo": str(repo), "ref": ref, "commit": sha}, wheels)
    return out


def _prepare_from_wheels(profile: Profile) -> Path:
    wheel_paths = sorted(
        Path(p) for pattern in profile.source["wheels"] for p in glob.glob(os.path.expanduser(pattern))
    )
    skills = Path(os.path.expanduser(profile.source["skills"]))
    if not wheel_paths or not skills.is_dir():
        raise SystemExit("source.type = 'wheels' needs existing source.wheels files and a source.skills folder")
    digest = hashlib.sha256()
    for path in wheel_paths + sorted(p for p in skills.rglob("*") if p.is_file()):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    out = CACHE_DIR / profile.name / digest.hexdigest()[:16]
    if (out / "lock.json").is_file():
        return out
    shutil.rmtree(out, ignore_errors=True)
    (out / "dist").mkdir(parents=True)
    for path in wheel_paths:
        shutil.copy2(path, out / "dist" / path.name)
    shutil.copytree(skills, out / "skills")
    wheels = sorted((out / "dist").glob("*.whl"))
    _write_lock(out, profile, {"type": "wheels", "wheels": [str(p) for p in wheel_paths]}, wheels)
    return out


def _write_lock(out: Path, profile: Profile, source: dict, wheels: list[Path]) -> None:
    lock = {
        "sdk": profile.name,
        "display_name": profile.display_name,
        "source": source,
        "wheels": [{"name": w.name, "sha256": _sha256(w)} for w in wheels],
        "skills": _skill_names(out / "skills"),
    }
    (out / "lock.json").write_text(json.dumps(lock, indent=2) + "\n")


def _stage_tasks(profile: Profile, prepared: Path) -> list[str]:
    staged = []
    for task in sorted(p for p in profile.tasks_dir.iterdir() if (p / "task.toml").is_file()):
        env_dir = task / "environment"
        sdk_dir = env_dir / "sdk"
        shutil.rmtree(sdk_dir, ignore_errors=True)
        sdk_dir.mkdir(parents=True)
        for wheel in (prepared / "dist").glob("*.whl"):
            shutil.copy2(wheel, sdk_dir / wheel.name)
        shutil.copy2(prepared / "lock.json", sdk_dir / "lock.json")
        source_ref = task / "source_path.txt"
        if source_ref.is_file():
            if not (prepared / "src").is_dir():
                raise SystemExit(f"{task.name} copies its project from the SDK source; use source.type = 'repo'")
            shutil.rmtree(env_dir / "source", ignore_errors=True)
            shutil.copytree(prepared / "src" / source_ref.read_text().strip(), env_dir / "source")
        staged.append(task.name)
    return staged


def prepare(name: str, ref: str | None = None, repo: str | None = None) -> dict:
    profile = load_profile(name)
    source_type = profile.source.get("type", "repo")
    if source_type == "repo":
        prepared = _prepare_from_repo(profile, ref, repo)
    elif source_type == "wheels":
        prepared = _prepare_from_wheels(profile)
    else:
        raise SystemExit(f"Unknown source.type {source_type!r} in {profile.folder / 'profile.toml'}")

    current = CACHE_DIR / profile.name / "current"
    if current.is_symlink() or current.exists():
        current.unlink()
    current.symlink_to(prepared.name)
    lock = json.loads((prepared / "lock.json").read_text())
    lock["tasks"] = _stage_tasks(profile, prepared)
    return lock


def current_dir(name: str) -> Path:
    return CACHE_DIR / name / "current"
