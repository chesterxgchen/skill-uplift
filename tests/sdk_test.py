import json
import subprocess
from pathlib import Path

import pytest

from skill_uplift import sdk


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _repo_with_release(tmp_path: Path) -> Path:
    """A checkout whose tag 1.0.0 has skill text 'released' and whose later
    commit has 'dev'."""
    repo = tmp_path / "sdk-repo"
    (repo / "skills" / "demo").mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    _git(repo, "config", "commit.gpgsign", "false")
    _git(repo, "config", "tag.gpgsign", "false")
    (repo / "skills" / "demo" / "SKILL.md").write_text("released\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "release")
    _git(repo, "tag", "1.0.0")
    (repo / "skills" / "demo" / "SKILL.md").write_text("dev\n")
    _git(repo, "commit", "-q", "-am", "dev")
    return repo


def _profile(repo: Path) -> sdk.Profile:
    return sdk.Profile(
        name="demo", display_name="Demo", source={"type": "repo", "repo": str(repo), "release_package": "demo"},
        build={"wheel_glob": "demo-*.whl"}, skills_path="skills", skills_exclude=(), default_template="t",
        analysis_plugin="demo", evaluation_criteria=None, folder=repo,
    )


def test_latest_release_uses_the_skills_from_its_tag(tmp_path: Path, monkeypatch):
    repo = _repo_with_release(tmp_path)
    monkeypatch.setattr(sdk, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(sdk, "_latest_release", lambda package: ("1.0.0", [{"filename": "demo-1.0.0-py3-none-any.whl"}]))
    monkeypatch.setattr(sdk, "_download", lambda entry, dest: (dest / entry["filename"]).write_bytes(b"wheel"))

    out = sdk._prepare_release(_profile(repo))

    assert (out / "skills" / "demo" / "SKILL.md").read_text() == "released\n"  # not the later dev text
    lock = json.loads((out / "lock.json").read_text())
    assert lock["source"]["type"] == "release" and lock["source"]["version"] == lock["source"]["tag"] == "1.0.0"
    assert [w["name"] for w in lock["wheels"]] == ["demo-1.0.0-py3-none-any.whl"]


def test_latest_release_without_its_tag_stops(tmp_path: Path, monkeypatch):
    repo = _repo_with_release(tmp_path)
    monkeypatch.setattr(sdk, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(sdk, "_latest_release", lambda package: ("2.0.0", []))

    with pytest.raises(SystemExit, match="no tag 2.0.0"):
        sdk._prepare_release(_profile(repo))


@pytest.mark.parametrize(
    ("ref", "repo", "env", "expected"),
    [(None, None, "", "release"), ("main", None, "", "repo"), (None, "/x", "", "repo"), (None, None, "/x", "repo")],
)
def test_release_is_the_default_only_when_no_sdk_is_given(tmp_path: Path, monkeypatch, ref, repo, env, expected):
    monkeypatch.setattr(sdk, "CACHE_DIR", tmp_path / "cache")
    (tmp_path / "cache" / "demo").mkdir(parents=True)
    monkeypatch.setattr(sdk, "load_profile", lambda name: _profile(tmp_path))
    monkeypatch.setenv("SDK_REPO", env)
    chosen = []
    monkeypatch.setattr(sdk, "_prepare_release", lambda profile: chosen.append("release") or tmp_path / "r")
    monkeypatch.setattr(sdk, "_prepare_from_repo", lambda profile, r, p: chosen.append("repo") or tmp_path / "b")

    sdk.prepare("demo", ref=ref, repo=repo)

    assert chosen == [expected]


def test_report_finds_a_release_s_evaluation_files_in_its_cache(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace

    from skill_uplift.adapters import bench

    (tmp_path / "demo" / "release-1.0.0" / "src" / "skills").mkdir(parents=True)
    monkeypatch.setattr(bench, "CACHE_DIR", tmp_path)
    seen = []

    def stage(**kwargs):
        seen.append(kwargs["explicit_path"])
        return SimpleNamespace(staged_entrypoint="e", sha256="s", source_format="f", source_path="p")

    monkeypatch.setattr(bench, "resolve_and_stage_evaluation_criteria", stage)
    profile = SimpleNamespace(name="demo", evaluation_criteria="skills")
    lock = {"source": {"type": "release", "version": "1.0.0", "commit": "abc"}}

    assert bench._stage_evaluation_criteria(profile, lock, "demo", tmp_path / "root") is not None
    assert seen == [str(tmp_path / "demo" / "release-1.0.0" / "src" / "skills")]
