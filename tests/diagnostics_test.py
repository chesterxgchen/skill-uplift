"""Agent-driven diagnostics: investigator image, credentials, and selection."""

import subprocess

import pytest

from skill_uplift import diagnostics
from skill_uplift.analysis.harness import rca


def test_investigator_image_and_install_follow_the_host_cli(monkeypatch):
    monkeypatch.setattr(diagnostics, "host_cli_version", lambda agent: "9.9.9")
    build = diagnostics.investigator_build("claude")
    assert build["image"] == "skill-uplift-investigator:claude"
    assert build["install"] == 'npm install -g "@anthropic-ai/claude-code@9.9.9"'
    assert build["home"] == "/workspace/.claude"


def test_existing_image_with_the_same_install_is_not_rebuilt(monkeypatch):
    monkeypatch.setattr(
        diagnostics,
        "investigator_build",
        lambda agent: {"image": "skill-uplift-investigator:claude", "install": "npm install -g x@1", "home": "/h"},
    )
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd[:2])
        return subprocess.CompletedProcess(cmd, 0, stdout="npm install -g x@1\n")

    monkeypatch.setattr(diagnostics.subprocess, "run", fake_run)
    assert diagnostics.ensure_investigator_image("claude") == "skill-uplift-investigator:claude"
    assert calls == [["docker", "image"]]  # inspected, not built


def test_changed_cli_version_rebuilds(monkeypatch):
    monkeypatch.setattr(
        diagnostics,
        "investigator_build",
        lambda agent: {"image": "skill-uplift-investigator:claude", "install": "npm install -g x@2", "home": "/h"},
    )
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="npm install -g x@1\n")

    monkeypatch.setattr(diagnostics.subprocess, "run", fake_run)
    diagnostics.ensure_investigator_image("claude")
    build = calls[-1]
    assert build[:2] == ["docker", "build"] and "AGENT_INSTALL_COMMAND=npm install -g x@2" in build
    assert str(diagnostics.INVESTIGATOR_DOCKERFILE_DIR) == build[-1]


def test_missing_credentials_stop_before_any_work(monkeypatch, tmp_path):
    for name in diagnostics.CREDENTIAL_ENV["claude"]:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit, match="bin/diagnose.sh"):
        diagnostics.diagnose(tmp_path, agent="claude")
    assert not (tmp_path / "bench").exists()


def test_investigator_is_chosen_by_the_caller(monkeypatch):
    monkeypatch.setenv("SKILL_UPLIFT_INVESTIGATOR", "codex")
    assert rca._select_agent(None, "docker") == "codex"
