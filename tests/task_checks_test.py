import json
import runpy
import sys
from pathlib import Path

import pytest

from skill_uplift import __main__ as cli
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
    (prepared / "lock.json").write_text('{"sdk":"nvflare","skills":[]}')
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


def test_materialize_does_not_execute_check_validator_outside_sdk_templates(tmp_path):
    template = tmp_path / "external"
    (template / "tests").mkdir(parents=True)
    (template / "task.toml").write_text("")
    (template / "tests" / "check_settings.py").write_text("raise RuntimeError('unexpected validator')\n")
    task = tasks.TaskInput("external", "nvflare", "Example", template=str(template))

    with pytest.raises(SystemExit, match="validator must be inside a local SDK template"):
        tasks.materialize(task, None, tmp_path / "run")
