import json
import runpy
import sys
from pathlib import Path

import pytest

from skill_uplift import __main__ as cli
from skill_uplift import sdk
from skill_uplift import task as tasks


@pytest.fixture
def materialize_args(tmp_path):
    job = tmp_path / "project"
    job.mkdir()
    prompt = tmp_path / "prompt.md"
    prompt.write_text("Compute federated statistics.")
    return [
        "skill_uplift", "materialize", "--run-dir", str(tmp_path / "run"),
        "--sdk", "nvflare", "--template", "fedstats", "--prompt", str(prompt), "--job", str(job),
    ]


@pytest.mark.parametrize(
    "overrides,error",
    [
        (["kind=tablur", "csv_format=no-header"], "kind must be"),
        (["csv_format=no_header", "columns=age,visits"], "ordered array of names"),
        (["csv_format=no-header"], "csv_format must be"),
        (['columns=["age","visits"]'], "columns is only supported"),
    ],
)
def test_invalid_fedstats_cli_checks_stop_before_sdk_preparation(tmp_path, monkeypatch, materialize_args, overrides, error):
    args = materialize_args + [arg for value in overrides for arg in ("--check", value)]
    monkeypatch.setattr(sys, "argv", args)

    def unexpected_prepare(*args, **kwargs):
        pytest.fail("invalid checks reached SDK preparation")

    monkeypatch.setattr(cli, "prepare", unexpected_prepare)
    monkeypatch.setattr(tasks, "prepare", unexpected_prepare)

    with pytest.raises(SystemExit, match=rf"invalid \[checks\]: .*{error}"):
        cli.main()
    assert not (tmp_path / "run").exists()


def test_valid_fedstats_cli_checks_reach_the_generated_task(tmp_path, monkeypatch, materialize_args):
    prepared = tmp_path / "prepared"
    (prepared / "skills").mkdir(parents=True)
    (prepared / "lock.json").write_text('{"sdk":"nvflare","source":{"type":"repo"},"skills":[]}')
    sdk_repo = str(tmp_path / "sdk-source")

    def prepare(sdk, *, ref, repo):
        assert (sdk, ref, repo) == ("nvflare", "sdk-revision", sdk_repo)
        return prepared

    monkeypatch.setattr(tasks, "prepare", prepare)
    monkeypatch.setattr(
        sys, "argv", materialize_args + [
            "--ref", "sdk-revision", "--sdk-repo", sdk_repo,
            "--check", "csv_format=no_header", "--check", 'columns=["age","visits"]',
        ],
    )

    cli.main()

    run = tmp_path / "run"
    tests_dir = run / "task" / "project" / "tests"
    effective = {"csv_format": "no_header", "columns": ["age", "visits"]}
    assert json.loads((tests_dir / "task_checks.json").read_text()) == effective
    assert json.loads((run / "task_input.json").read_text())["checks"] == effective
    assert (tests_dir / "check_settings.py").is_file()


def test_verifier_still_rejects_invalid_checks(monkeypatch):
    tests_dir = Path(__file__).resolve().parents[1] / "sdks/nvflare/templates/fedstats/tests"
    monkeypatch.syspath_prepend(str(tests_dir))
    tabular_truth = runpy.run_path(str(tests_dir / "check.py"))["tabular_truth"]
    tabular_truth.__globals__["CONFIG"] = {"csv_format": "no_header", "columns": "age,visits"}

    with pytest.raises(ValueError, match="ordered array of names"):
        tabular_truth()


def test_verifier_rejects_unknown_fedstats_kind_before_reading_workspace(tmp_path, monkeypatch):
    tests_dir = Path(__file__).resolve().parents[1] / "sdks/nvflare/templates/fedstats/tests"
    monkeypatch.syspath_prepend(str(tests_dir))
    main = runpy.run_path(str(tests_dir / "check.py"))["main"]
    main.__globals__.update(CONFIG={"kind": "tablur", "csv_format": "no-header"}, OUT=tmp_path / "verifier")

    def unexpected_workspace_read():
        pytest.fail("invalid kind reached verifier workspace inspection")

    monkeypatch.setitem(main.__globals__, "workspace_delta", unexpected_workspace_read)

    with pytest.raises(ValueError, match="kind must be"):
        main()


def test_materialize_loads_validator_helpers_from_each_template(tmp_path, monkeypatch):
    sdks = tmp_path / "sdks"
    profile = sdks / "custom"
    profile.mkdir(parents=True)
    (profile / "profile.toml").write_text('name = "custom"\n')
    monkeypatch.setattr(sdk, "SDKS_DIR", sdks)
    monkeypatch.setattr(tasks, "SDKS_DIR", sdks)

    prepared = tmp_path / "prepared"
    (prepared / "skills").mkdir(parents=True)
    (prepared / "lock.json").write_text("{}")
    validators = {
        "first": "from settings_helper import check\n\ndef validate_checks(checks):\n    check(checks)\n",
        "second": "def validate_checks(checks):\n    from settings_helper import check\n    check(checks)\n",
    }
    for name, validator in validators.items():
        template = profile / "templates" / name
        (template / "tests").mkdir(parents=True)
        (template / "task.toml").write_text("")
        (template / "tests" / "check_settings.py").write_text(validator)
        (template / "tests" / "settings_helper.py").write_text(
            f"def check(checks):\n    if checks.get('name') != {name!r}:\n        raise ValueError('wrong name')\n"
            "    checks['validated'] = True\n"
        )
        checks = {"name": name}
        task = tasks.TaskInput(name, "custom", "Example", template=name, checks=checks)
        generated, _ = tasks.materialize(task, prepared, tmp_path / name)
        assert json.loads((generated / "tests" / "task_checks.json").read_text()) == {**checks, "validated": True}
        # The harness never changes the input: the agent gets the prompt byte for byte.
        assert (generated / "instruction.md").read_text() == "Example"
        assert json.loads((generated / "tests" / "runtime.json").read_text()) == {"skills_dir": "/runtime/skills", "sdk_skills": []}


def test_materialize_records_a_task_configured_skills_dir_for_the_verifier(tmp_path, monkeypatch):
    sdks = tmp_path / "sdks"
    template = sdks / "custom" / "templates" / "t"
    (template / "tests").mkdir(parents=True)
    (sdks / "custom" / "profile.toml").write_text('name = "custom"\n')
    (template / "task.toml").write_text("")
    monkeypatch.setattr(sdk, "SDKS_DIR", sdks)
    monkeypatch.setattr(tasks, "SDKS_DIR", sdks)
    prepared = tmp_path / "prepared"
    (prepared / "skills" / "sdk-convert").mkdir(parents=True)
    (prepared / "skills" / "sdk-convert" / "SKILL.md").write_text("")
    (prepared / "lock.json").write_text("{}")
    harbor = {"environment": {"skills_dir": "/opt/agent-skills"}}
    task = tasks.TaskInput("t", "custom", "Example", template="t", harbor=harbor)

    generated, _ = tasks.materialize(task, prepared, tmp_path / "run")

    assert json.loads((generated / "tests" / "runtime.json").read_text()) == {
        "skills_dir": "/opt/agent-skills",
        "sdk_skills": ["sdk-convert"],
    }


def test_materialize_does_not_execute_check_validator_outside_sdk_templates(tmp_path):
    template = tmp_path / "external"
    (template / "tests").mkdir(parents=True)
    (template / "task.toml").write_text("")
    (template / "tests" / "check_settings.py").write_text("raise RuntimeError('unexpected validator')\n")
    task = tasks.TaskInput("external", "nvflare", "Example", template=str(template))

    with pytest.raises(SystemExit, match="validator must be inside a local SDK template"):
        tasks.materialize(task, None, tmp_path / "run")


def test_materialize_refuses_a_run_inside_another_runs_report(tmp_path, monkeypatch):
    outer = tmp_path / "outer"
    (outer / "bench").mkdir(parents=True)
    (outer / "task_input.json").write_text("{}")

    def no_prepare(*args, **kwargs):
        raise AssertionError("the SDK must not be prepared for a refused run folder")

    monkeypatch.setattr(tasks, "prepare", no_prepare)
    monkeypatch.setattr(tasks, "load_profile", no_prepare)
    task = tasks.TaskInput("demo", "nvflare", "Example", template="fedstats")
    with pytest.raises(SystemExit, match="must not be inside"):
        tasks.materialize(task, None, outer / "bench" / "nested")
    assert sorted(p.name for p in (outer / "bench").iterdir()) == []


def test_materialize_refuses_a_case_alias_of_a_report_that_does_not_exist_yet(tmp_path, monkeypatch):
    outer = tmp_path / "outer"
    outer.mkdir()
    (outer / "task_input.json").write_text("{}")

    def no_prepare(*args, **kwargs):
        raise AssertionError("the SDK must not be prepared for a refused run folder")

    monkeypatch.setattr(tasks, "prepare", no_prepare)
    monkeypatch.setattr(tasks, "load_profile", no_prepare)
    task = tasks.TaskInput("demo", "nvflare", "Example", template="fedstats")
    with pytest.raises(SystemExit, match="must not be inside"):
        tasks.materialize(task, None, outer / "BENCH" / "nested")
    assert sorted(p.name for p in outer.iterdir()) == ["task_input.json"]


def test_every_task_prompt_states_the_unattended_install_authorization():
    # Runs are unattended; the authorization lives in the prompt itself, visible
    # in prompt.md, rather than being appended by the harness.
    from skill_uplift.analysis.harness.scenario_prompt import UNATTENDED_DEPENDENCY_INSTALL_AUTHORIZATION

    prompts = sorted(Path(__file__).resolve().parents[1].glob("tasks/*/*/prompt.md"))
    assert prompts
    for prompt in prompts:
        assert prompt.read_text().endswith(UNATTENDED_DEPENDENCY_INSTALL_AUTHORIZATION), prompt


def test_prompt_line_endings_are_kept(tmp_path):
    prompt = tmp_path / "prompt.md"
    prompt.write_bytes(b"line one\r\nline two\r\n")
    assert tasks._read_verbatim(prompt) == "line one\r\nline two\r\n"
