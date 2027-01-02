"""Host-side OAuth file support, using only synthetic credentials and fake agents."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from skill_uplift import claude_auth, judge, sdk, task as tasks
from skill_uplift.analysis.harness import rca

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def token_file(tmp_path, monkeypatch):
    path = tmp_path / "private token"
    path.write_text("first-value\n")
    path.chmod(0o600)
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(claude_auth.TOKEN_FILE, str(path))
    monkeypatch.setenv(claude_auth.TOKEN, "obsolete")
    return path


def test_both_harbor_arms_select_the_file_adapter(tmp_path, token_file):
    # Exercise the production launcher, replacing only the two external programs.
    for name in (
        "bin/run.sh",
        "bin/lib/credentials.sh",
        "bin/lib/defaults.sh",
        "skill_uplift/claude_auth.py",
    ):
        dest = tmp_path / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, dest)
    uv = tmp_path / "uv"
    uv.write_text(
        """#!/bin/sh
case "$*" in
  *materialize*) echo '{"task_dir":"task","skills":"skills","sdk_source":"release"}' ;;
  *report*) echo 'Summary: done' ;;
esac
"""
    )
    uv.chmod(0o700)
    harbor = tmp_path / "harbor"
    harbor.write_text(
        """#!/bin/bash
set -eu
[[ -z ${CLAUDE_CODE_OAUTH_TOKEN:-} ]]
[[ -f "$CLAUDE_CODE_OAUTH_TOKEN_FILE" ]]
[[ "$*" != *"$CLAUDE_CODE_OAUTH_TOKEN_FILE"* ]]
[[ "$*" == *"-a skill_uplift.agents.claude:ClaudeCode"* ]]
[[ -e "${PYTHONPATH%%:*}/skill_uplift/claude_auth.py" ]]
case "$*" in
  *baseline*) echo without-skills ;;
  *with_skills*) echo with-skills ;;
  *) exit 1 ;;
esac
"""
    )
    harbor.chmod(0o700)
    env = {
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "HOME": str(tmp_path),
        "CLAUDE_CODE_OAUTH_TOKEN": "obsolete",
        "CLAUDE_CODE_OAUTH_TOKEN_FILE": str(token_file),
    }
    cmd = ["bash", "bin/run.sh", "task", "--judge", "none"]
    run = subprocess.run(cmd, env=env, cwd=tmp_path, text=True, capture_output=True, timeout=15)
    assert run.returncode == 0, run.stderr
    assert "without-skills" in run.stdout and "with-skills" in run.stdout
    assert all(value not in run.stdout + run.stderr for value in ("first-value", "obsolete"))
    token_file.unlink()
    failed = subprocess.run(cmd, env=env, cwd=tmp_path, text=True, capture_output=True, timeout=15)
    assert failed.returncode and "CLAUDE_CODE_OAUTH_TOKEN_FILE" in failed.stderr
    assert "without-skills" not in failed.stdout


@pytest.mark.parametrize(
    "problem", ["missing", "empty", "multiple", "link", "public", "relative", "fifo", "hardlink"]
)
def test_bad_file_stops_before_launch(token_file, monkeypatch, problem):
    if problem == "missing":
        token_file.unlink()
    elif problem == "empty":
        token_file.write_bytes(b"")
    elif problem == "multiple":
        token_file.write_text("one\ntwo")
    elif problem == "public":
        token_file.chmod(0o644)
    elif problem == "relative":
        monkeypatch.setenv(claude_auth.TOKEN_FILE, token_file.name)
    elif problem == "fifo":
        token_file.unlink()
        os.mkfifo(token_file)
    elif problem == "hardlink":
        os.link(token_file, token_file.with_suffix(".hardlink"))
    elif problem == "link":
        link = token_file.with_suffix(".link")
        link.symlink_to(token_file)
        monkeypatch.setenv(claude_auth.TOKEN_FILE, str(link))
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("started a judge"))
    with pytest.raises(judge.JudgeError, match="CLAUDE_CODE_OAUTH_TOKEN_FILE"):
        judge.ask("claude", "example")


def test_judge_reloads_and_redacts_with_no_global_mutation(token_file, monkeypatch):
    seen = []

    def launch(args, **kwargs):
        env = kwargs["env"]
        assert claude_auth.TOKEN_FILE not in env
        seen.append(env[claude_auth.TOKEN])
        return subprocess.CompletedProcess(args, 1, "", "rejected " + seen[-1])

    monkeypatch.setattr(subprocess, "run", launch)
    for value in ("first-value", "new-value"):
        token_file.write_text(value)
        with pytest.raises(judge.JudgeError, match="REDACTED") as err:
            judge.ask("claude", "example")
        assert value not in str(err.value)
    assert seen == ["first-value", "new-value"]
    assert os.environ[claude_auth.TOKEN] == "obsolete"


def test_investigator_rotates_and_redacts_each_launch(token_file, tmp_path):
    script = """import os, sys
assert 'CLAUDE_CODE_OAUTH_TOKEN_FILE' not in os.environ
token = os.environ['CLAUDE_CODE_OAUTH_TOKEN']
assert token == sys.stdin.read()
print(token)
"""
    for value in ("first-value", "new-value"):
        token_file.write_text(value)
        out = rca._checked_agent_run(
            [sys.executable, "-I", "-c", script],
            tmp_path,
            input_text=value,
            env_prefixes=rca._CLAUDE_ENV_PREFIXES,
            timeout_seconds=5,
        )
        assert out.strip() == "[REDACTED]"
    token_file.unlink()
    with pytest.raises(rca.AgentInvocationError, match="CLAUDE_CODE_OAUTH_TOKEN_FILE"):
        rca._checked_agent_run(["never-start"], tmp_path, env_prefixes=rca._CLAUDE_ENV_PREFIXES)
    assert claude_auth.TOKEN_FILE not in rca._investigator_env(rca._CODEX_ENV_PREFIXES)


def test_default_and_explicit_credential_precedence():
    env = {claude_auth.TOKEN: "normal"}
    assert claude_auth.apply_token_file(env) is None
    assert env == {claude_auth.TOKEN: "normal"}
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        env = {name: "preferred", claude_auth.TOKEN: "obsolete", claude_auth.TOKEN_FILE: "/missing"}
        assert claude_auth.apply_token_file(env) is None
        assert env == {name: "preferred"}


def test_harbor_reloads_for_each_trial_and_preserves_agent_identity(
    token_file, monkeypatch, tmp_path
):
    pytest.importorskip("harbor")
    from harbor.agents.factory import AgentFactory
    from harbor.models.trial.config import AgentConfig

    monkeypatch.setenv("CLAUDE_FORCE_OAUTH", "1")
    config = AgentConfig(
        name="skill_uplift.agents.claude:ClaudeCode", model_name="anthropic/claude-sonnet-4-6"
    )
    agent = AgentFactory.create_agent_from_config(config, logs_dir=tmp_path)
    assert agent.name() == "claude-code"
    job_env = {"CLAUDE_FORCE_OAUTH": "1"}
    agent.check_model_credentials(agent.model_connection, kwargs={}, env=job_env)
    assert claude_auth.TOKEN not in job_env
    for value in ("first-value", "second-value"):
        replacement = token_file.with_suffix(".new")
        replacement.write_text(value)
        replacement.chmod(0o600)
        replacement.replace(token_file)
        child = agent._resolve_auth_env()
        assert child[claude_auth.TOKEN] == value
        assert claude_auth.TOKEN_FILE not in child
    token_file.unlink()
    with pytest.raises(claude_auth.CredentialError):
        agent._resolve_auth_env()


@pytest.mark.parametrize("credential", ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"])
@pytest.mark.parametrize(
    "value, expected", [(" \t\n", None), ("sk-ant-\nsynthetic ", "sk-ant-synthetic")]
)
def test_token_file_keeps_explicit_credential_validation(token_file, credential, value, expected):
    env = {
        "PATH": os.environ["PATH"],
        "ROOT": str(ROOT),
        claude_auth.TOKEN_FILE: str(token_file),
        credential: value,
    }
    result = subprocess.run(
        [
            "bash",
            "-c",
            'source "$ROOT/bin/lib/credentials.sh"; '
            'resolve_claude_credentials || exit $?; printf "%s" "${' + credential + '}"',
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if expected is None:
        assert result.returncode == 2
        assert "contains only whitespace" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert result.stdout == expected


@pytest.fixture
def sdk_profile(tmp_path, monkeypatch):
    sdks = tmp_path / "sdks"
    template = sdks / "custom" / "templates" / "t"
    template.mkdir(parents=True)
    (sdks / "custom" / "profile.toml").write_text('name = "custom"\n')
    (template / "task.toml").write_text("")
    monkeypatch.setattr(sdk, "SDKS_DIR", sdks)
    monkeypatch.setattr(tasks, "SDKS_DIR", sdks)
    monkeypatch.setattr(sdk, "CACHE_DIR", tmp_path / "cache")
    return sdks / "custom" / "profile.toml"


@pytest.fixture
def prepared_sdk(tmp_path, sdk_profile):
    prepared = tmp_path / "prepared"
    (prepared / "skills").mkdir(parents=True)
    (prepared / "lock.json").write_text("{}")
    return prepared


@pytest.fixture
def prebuilt_sdk(tmp_path, sdk_profile):
    wheel = tmp_path / "demo.whl"
    wheel.write_bytes(b"wheel")
    skill = tmp_path / "skills" / "demo"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("# Public skill")
    sdk_profile.write_text(
        f'name = "custom"\n[source]\ntype = "wheels"\nwheels = ["{wheel}"]\nskills = "{skill.parent}"\n'
    )
    return wheel, skill


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("entry", ["token", "markdown", "linked_dir", "wheel"])
def test_prebuilt_sdk_rejects_credentials_before_hashing_or_reusing_cache(
    tmp_path, monkeypatch, token_file, prebuilt_sdk, entry, cached
):
    wheel, skill = prebuilt_sdk
    if entry == "token":
        token_file = token_file.replace(skill / "private")
        monkeypatch.setenv(claude_auth.TOKEN_FILE, str(token_file))
    elif entry == "markdown":
        (skill / "notes.md").symlink_to(token_file)
    elif entry == "linked_dir":
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "notes.md").symlink_to(token_file)
        (skill / "references").symlink_to(docs, target_is_directory=True)
    else:
        wheel.unlink()
        wheel.hardlink_to(token_file)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-api-key")

    if cached:
        # Simulate an existing entry created before the token file was configured.
        with monkeypatch.context() as before:
            before.delenv(claude_auth.TOKEN_FILE)
            sdk.prepare("custom")

    read_bytes = Path.read_bytes

    def checked_read(path):
        assert not path.samefile(token_file), "credential read for cache key"
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", checked_read)
    run = tmp_path / "run"
    task = tasks.TaskInput("t", "custom", "Example", template="t")
    with pytest.raises(SystemExit, match=claude_auth.TOKEN_FILE) as exc:
        tasks.materialize(task, None, run)
    assert "first-value" not in str(exc.value)
    assert not run.exists()
    if not cached:
        assert not sdk.CACHE_DIR.exists()


def test_prebuilt_sdk_reuses_clean_skills_with_token_configured(tmp_path, token_file, prebuilt_sdk):
    from skill_uplift import why_judge

    prepared = sdk.prepare("custom")
    run = tmp_path / "run"
    task = tasks.TaskInput("t", "custom", "Example", template="t")
    tasks.materialize(task, None, run)
    assert sdk.current_dir("custom").samefile(prepared)
    text = why_judge._skills_text(run, {})
    assert "# Public skill" in text and "first-value" not in text


def test_prebuilt_sdk_drops_cached_link_contents_after_link_removal(
    tmp_path, monkeypatch, token_file, prebuilt_sdk
):
    _, skill = prebuilt_sdk
    docs = tmp_path / "docs"
    docs.mkdir()
    token_file = token_file.replace(docs / "notes.md")
    link = skill / "references"
    link.symlink_to(docs, target_is_directory=True)
    monkeypatch.delenv(claude_auth.TOKEN_FILE)
    old = sdk.prepare("custom")
    assert (old / "skills" / "demo" / "references" / "notes.md").is_file()

    link.unlink()
    monkeypatch.setenv(claude_auth.TOKEN_FILE, str(token_file))
    clean = sdk.prepare("custom")
    assert not (clean / "skills" / "demo" / "references").exists()


@pytest.mark.parametrize("explicit_key", [False, True])
def test_materialize_excludes_private_token_from_external_project(
    token_file, tmp_path, monkeypatch, explicit_key, prepared_sdk
):
    project = tmp_path / "external-project"
    (project / "private").mkdir(parents=True)
    secret = project / "private" / "oauth"
    token_file.replace(secret)
    monkeypatch.setenv(claude_auth.TOKEN_FILE, str(secret))
    if explicit_key:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-api-key")
    (project / ".gitignore").write_text("private/oauth\n")
    (project / "app.py").write_text("print('hello')\n")
    task = tasks.TaskInput("t", "custom", "Example", template="t", source_path=project)
    for value in ("first-value", "rotated-value"):
        replacement = secret.with_suffix(".new")
        replacement.write_text(value)
        replacement.chmod(0o600)
        replacement.replace(secret)
        generated, _ = tasks.materialize(task, prepared_sdk, tmp_path / ("run-" + value))
        copied = generated / "environment" / "source"
        assert (copied / "app.py").is_file()
        assert not (copied / "private" / "oauth").exists()
        assert all(
            value.encode() not in p.read_bytes() for p in generated.rglob("*") if p.is_file()
        )


@pytest.mark.parametrize("alias", ["case", "hardlink"])
def test_materialize_excludes_token_aliases_from_project(
    token_file, tmp_path, monkeypatch, prepared_sdk, alias
):
    project = tmp_path / "project"
    project.mkdir()
    secret = project / "OAuth"
    if alias == "case":
        token_file.replace(secret)
        configured = project / "oauth"
        if not configured.exists():
            pytest.skip("requires a case-insensitive filesystem")
        monkeypatch.setenv(claude_auth.TOKEN_FILE, str(configured))
    else:
        secret.hardlink_to(token_file)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-api-key")
    (project / "example").mkdir()
    (project / "example" / "OAuth").write_text("public example")
    task = tasks.TaskInput("t", "custom", "Example", template="t", source_path=project)
    run = tmp_path / "run"
    generated, _ = tasks.materialize(task, prepared_sdk, run)
    copied = generated / "environment" / "source"
    assert not (copied / "OAuth").exists()
    assert (copied / "example" / "OAuth").read_text() == "public example"
    assert json.loads((run / "task_input.json").read_text())["source_files_not_copied"] == ["OAuth"]


@pytest.mark.parametrize("folder", ["tests", "solution"])
def test_materialize_excludes_token_from_task_files(
    token_file, tmp_path, monkeypatch, prepared_sdk, folder
):
    tests = tmp_path / "tests"
    solution = tmp_path / "solution"
    tests.mkdir()
    solution.mkdir()
    (tests / "check.py").write_text("assert True")
    (solution / "solve.sh").write_text("exit 0")
    secret = tmp_path / folder / "private" / "oauth"
    secret.parent.mkdir()
    token_file.replace(secret)
    monkeypatch.setenv(claude_auth.TOKEN_FILE, str(secret))
    other = solution if folder == "tests" else tests
    (other / "alias").symlink_to(secret)
    task = tasks.TaskInput(
        "t", "custom", "Example", template="t", tests_dir=tests, solution_dir=solution
    )
    generated, _ = tasks.materialize(task, prepared_sdk, tmp_path / "run")
    assert (generated / "tests" / "task" / "check.py").is_file()
    assert (generated / "solution" / "solve.sh").is_file()
    assert not list(generated.rglob("oauth"))
    assert not list(generated.rglob("alias"))
