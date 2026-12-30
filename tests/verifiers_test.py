"""NVFLARE template verifiers: per-dataset tabular statistics and the custom aggregator check."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

TEMPLATES = Path(__file__).resolve().parents[1] / "sdks" / "nvflare" / "templates"

TRAIN_JOB = "from nvflare.app_opt.pt.recipes import FedAvgRecipe\nFedAvgRecipe()\n"


def _load(name: str, path: Path):
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    return module


@pytest.fixture
def fedstats(tmp_path):
    check = _load("fedstats_check", TEMPLATES / "fedstats" / "tests" / "check.py")
    for site, train, valid in (("site-1", "1\n3\n", "10\n"), ("site-2", "5\n", "20\n30\n")):
        (tmp_path / site).mkdir()
        (tmp_path / site / "train.csv").write_text("age\n" + train)
        (tmp_path / site / "valid.csv").write_text("age\n" + valid)
    check.DATA_DIR, check.SITES, check.CONFIG = tmp_path, ["site-1", "site-2"], {}
    return check


def _output(count: dict, mean: dict) -> dict:
    return {"age": {"count": count, "mean": mean}}


def test_split_sites_accept_pooled_statistics(fedstats):
    truth = fedstats.tabular_truth()
    pooled = _output(
        {"site-1": {"all": 3}, "site-2": {"all": 3}, "Global": {"all": 6}},
        {"site-1": {"all": 14 / 3}, "site-2": {"all": 55 / 3}, "Global": {"all": 69 / 6}},
    )
    assert fedstats.check_tabular(pooled, truth)["correct"]


@pytest.mark.parametrize(
    "names, ok",
    [(("train", "valid"), True), (("training", "validation"), True), (("Train", "val"), True), (("train", "holdout"), False), (("a", "b"), False)],
)
def test_split_sites_accept_per_dataset_statistics_named_by_file(fedstats, names, ok):
    truth = fedstats.tabular_truth()
    t, v = names
    per_dataset = _output(
        {"site-1": {t: 2, v: 1}, "site-2": {t: 1, v: 2}, "Global": {t: 3, v: 3}},
        {"site-1": {t: 2.0, v: 10.0}, "site-2": {t: 5.0, v: 25.0}, "Global": {t: 3.0, v: 20.0}},
    )
    assert fedstats.check_tabular(per_dataset, truth)["correct"] is ok


def test_split_sites_reject_wrong_per_dataset_statistics(fedstats):
    truth = fedstats.tabular_truth()
    # Train and valid swapped on site-1 under the file names.
    wrong = _output(
        {"site-1": {"train": 1, "valid": 2}, "site-2": {"train": 1, "valid": 2}, "Global": {"train": 3, "valid": 3}},
        {"site-1": {"train": 2.0, "valid": 10.0}, "site-2": {"train": 5.0, "valid": 25.0}, "Global": {"train": 3.0, "valid": 20.0}},
    )
    result = fedstats.check_tabular(wrong, truth)
    assert not result["correct"] and result["problems"] == ["age.count.site-1: {'train': 1, 'valid': 2} != 3"]


@pytest.fixture
def train(tmp_path):
    check = _load("train_check", TEMPLATES / "train" / "tests" / "check.py")
    check.WORKSPACE = tmp_path / "workspace"
    (check.WORKSPACE / "source").mkdir(parents=True)
    return check


def _server_config(sim: Path, path: str) -> None:
    config = sim / "server" / "simulate_job" / "app_server" / "config" / "config_fed_server.json"
    config.parent.mkdir(parents=True)
    config.write_text(
        json.dumps(
            {
                "components": [{"id": "aggregator", "path": path, "args": {}}],
                "workflows": [{"id": "fedavg", "path": "FedAvgController", "args": {"aggregator_id": "aggregator"}}],
            }
        )
    )


def test_custom_aggregator_defined_and_used(train, tmp_path):
    (train.WORKSPACE / "source" / "aggr.py").write_text(
        "from nvflare.app_common.aggregators import ModelAggregator\n\n"
        "class MeanAggregator(ModelAggregator):\n    pass\n\n"
        "class Helper:\n    pass\n"
    )
    delta = {"created": ["source/aggr.py"], "modified": []}
    assert train.aggregator_classes(delta) == ["aggr.MeanAggregator"]
    used, unused = tmp_path / "sim-used", tmp_path / "sim-default"
    _server_config(used, "aggr.MeanAggregator")
    _server_config(unused, "nvflare.app_common.aggregators.intime_accumulate_model_aggregator.InTimeAccumulateWeightedAggregator")
    assert train.server_configs_naming(used, ["aggr.MeanAggregator"])
    assert not train.server_configs_naming(unused, ["aggr.MeanAggregator"])


def test_no_aggregator_class_means_no_custom_aggregator(train):
    (train.WORKSPACE / "source" / "job.py").write_text("class Job:\n    pass\n")
    assert train.aggregator_classes({"created": ["source/job.py"], "modified": []}) == []


def test_pooled_value_must_be_the_only_value_for_a_split_site(fedstats):
    truth = fedstats.tabular_truth()
    padded = _output(
        {"site-1": {"all": 3, "junk": 99}, "site-2": {"all": 3}, "Global": {"all": 6}},
        {"site-1": {"all": 14 / 3}, "site-2": {"all": 55 / 3}, "Global": {"all": 69 / 6}},
    )
    assert not fedstats.check_tabular(padded, truth)["correct"]


def test_all_blank_site_counts_zero(tmp_path):
    check = _load("fedstats_blank", TEMPLATES / "fedstats" / "tests" / "check.py")
    for site, rows in (("site-1", "1\n3\n"), ("site-2", "\n\n")):
        (tmp_path / site).mkdir()
        (tmp_path / site / "data.csv").write_text("age,id\n" + "".join(f"{r.strip()},x\n" for r in rows.splitlines()))
    check.DATA_DIR, check.SITES, check.CONFIG = tmp_path, ["site-1", "site-2"], {}
    truth = check.tabular_truth()
    assert truth["age"]["count"] == {"site-1": 2, "site-2": 0, "Global": 2}
    assert "site-2" not in truth["age"]["mean"]
    wrong = _output({"site-1": {"data": 2}, "site-2": {"data": 99}, "Global": {"data": 2}}, {"site-1": {"data": 2.0}, "Global": {"data": 2.0}})
    assert check.check_tabular(wrong, truth)["problems"] == ["age.count.site-2: {'data': 99} != 0"]


def _config_with(sim: Path, config: dict) -> None:
    path = sim / "server" / "simulate_job" / "app_server" / "config" / "config_fed_server.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(config))


def test_registered_but_unused_aggregator_does_not_count(train, tmp_path):
    builtin = "nvflare.app_common.aggregators.intime_accumulate_model_aggregator.InTimeAccumulateWeightedAggregator"
    unused, used, nested = tmp_path / "unused", tmp_path / "used", tmp_path / "nested"
    _config_with(unused, {
        "components": [{"id": "mine", "path": "aggr.MeanAggregator"}, {"id": "aggregator", "path": builtin}],
        "workflows": [{"id": "fedavg", "path": "FedAvgController", "args": {"aggregator_id": "aggregator"}}],
    })
    _config_with(used, {
        "components": [{"id": "mine", "path": "aggr.MeanAggregator"}],
        "workflows": [{"id": "fedavg", "path": "FedAvgController", "args": {"aggregator_id": "mine"}}],
    })
    _config_with(nested, {
        "components": [],
        "workflows": [{"id": "fedavg", "path": "FedAvg", "args": {"aggregator": {"path": "aggr.MeanAggregator", "args": {}}}}],
    })
    assert not train.server_configs_naming(unused, ["aggr.MeanAggregator"])
    assert train.server_configs_naming(used, ["aggr.MeanAggregator"])
    assert train.server_configs_naming(nested, ["aggr.MeanAggregator"])


def _client_config(sim: Path, site: str, config: dict) -> None:
    path = sim / site / "simulate_job" / f"app_{site}" / "config" / "config_fed_client.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(config))


@pytest.mark.parametrize(
    "config, ok",
    [
        ({"executors": [{"executor": {"args": {"task_script_args": "--epochs 3 --lr 0.01"}}}]}, True),
        ({"executors": [{"executor": {"args": {"task_script_args": "--epochs 1"}}}]}, False),
        ({"components": [{"args": {"num_train_epochs": 3.0}}]}, True),
        ({"components": [{"args": {"max_epochs": 1}}]}, False),
    ],
)
def test_local_epochs_from_client_configuration(train, tmp_path, config, ok):
    train.EXPECTED_SITES, train.EXPECTED_LOCAL_EPOCHS = ("site-1", "site-2"), 3.0
    for site in train.EXPECTED_SITES:
        _client_config(tmp_path, site, config)
    result = train.local_epochs(tmp_path)
    assert result["matches"] is ok and result["source"] == "client configuration"


@pytest.mark.parametrize(
    "client, ok",
    [
        ('import argparse\np = argparse.ArgumentParser()\np.add_argument("--epochs", type=int, default=3)\n', True),
        # A docstring example or helper constant is not the default the client runs with.
        ('"""Example: python client.py --epochs 3"""\nLOCAL_EPOCHS = 3\nimport argparse\np = argparse.ArgumentParser()\np.add_argument("--epochs", type=int, default=1)\n', False),
        ('import argparse\np = argparse.ArgumentParser()\np.add_argument("--aggregation_epochs", type=int, default=3)\n', True),
    ],
)
def test_local_epochs_from_the_training_script_default(train, tmp_path, client, ok):
    train.EXPECTED_SITES, train.EXPECTED_LOCAL_EPOCHS = ("site-1",), 3.0
    _client_config(tmp_path, "site-1", {"executors": [{"executor": {"args": {"task_script_path": "client.py", "task_script_args": "--lr 0.01"}}}]})
    custom = tmp_path / "site-1" / "simulate_job" / "app_site-1" / "custom"
    custom.mkdir(parents=True)
    (custom / "client.py").write_text(client)
    result = train.local_epochs(tmp_path)
    assert result["matches"] is ok and result["source"] == "training script default"



def test_exact_split_names_cannot_be_reassigned(fedstats):
    truth = fedstats.tabular_truth()
    # valid's numbers reported as "train", train's as "validation".
    relabeled = _output(
        {"site-1": {"train": 1, "validation": 2}, "site-2": {"train": 2, "validation": 1}, "Global": {"train": 3, "validation": 3}},
        {"site-1": {"train": 10.0, "validation": 2.0}, "site-2": {"train": 25.0, "validation": 5.0}, "Global": {"train": 20.0, "validation": 3.0}},
    )
    assert not fedstats.check_tabular(relabeled, truth)["correct"]


def test_sites_with_different_splits(tmp_path):
    check = _load("fedstats_splits", TEMPLATES / "fedstats" / "tests" / "check.py")
    for site, files in (("site-1", {"train": "1\n3\n", "valid": "10\n"}), ("site-2", {"train": "5\n", "test": "7\n"})):
        (tmp_path / site).mkdir()
        for name, rows in files.items():
            (tmp_path / site / f"{name}.csv").write_text("age\n" + rows)
    check.DATA_DIR, check.SITES, check.CONFIG = tmp_path, ["site-1", "site-2"], {}
    truth = check.tabular_truth()
    output = _output(
        {"site-1": {"train": 2, "valid": 1}, "site-2": {"train": 1, "test": 1}, "Global": {"train": 3, "valid": 1, "test": 1}},
        {"site-1": {"train": 2.0, "valid": 10.0}, "site-2": {"train": 5.0, "test": 7.0}, "Global": {"train": 3.0, "valid": 10.0, "test": 7.0}},
    )
    assert check.check_tabular(output, truth)["correct"]


def test_epoch_argument_arrays_and_config_precedence(train, tmp_path):
    train.EXPECTED_SITES, train.EXPECTED_LOCAL_EPOCHS = ("site-1",), 3.0
    (train.WORKSPACE / "source" / "helper.py").write_text("LOCAL_EPOCHS = 3\n")
    delta = {"created": ["source/helper.py"], "modified": []}
    for args, ok in ((["--epochs", "3"], True), (["--epochs", "1"], False)):
        sim = tmp_path / f"sim-{args[1]}"
        _client_config(sim, "site-1", {"executors": [{"executor": {"args": {"script_args": args}}}]})
        result = train.local_epochs(sim)
        assert result["matches"] is ok and result["source"] == "client configuration"


def test_aggregator_must_be_bound_not_mentioned(train, tmp_path):
    builtin = "nvflare.app_common.aggregators.intime_accumulate_model_aggregator.InTimeAccumulateWeightedAggregator"
    cases = {
        "description": ({"components": [{"id": "aggregator", "path": builtin}], "workflows": [{"id": "w", "args": {"aggregator_id": "aggregator", "description": "uses aggr.MeanAggregator"}}]}, False),
        "task named like a component": ({"components": [{"id": "train", "path": "aggr.MeanAggregator"}, {"id": "aggregator", "path": builtin}], "workflows": [{"id": "w", "args": {"aggregator_id": "aggregator", "train_task_name": "train"}}]}, False),
        "other module, same class name": ({"components": [{"id": "aggregator", "path": "other.MeanAggregator"}], "workflows": [{"id": "w", "args": {"aggregator_id": "aggregator"}}]}, False),
        "bound by id": ({"components": [{"id": "agg", "path": "aggr.MeanAggregator"}], "workflows": [{"id": "w", "args": {"aggregator_id": "agg"}}]}, True),
        "bound inline": ({"components": [], "workflows": [{"id": "w", "args": {"aggregator": {"path": "custom.aggr.MeanAggregator"}}}]}, True),
    }
    for name, (config, ok) in cases.items():
        sim = tmp_path / name.replace(" ", "-")
        _config_with(sim, config)
        assert bool(train.server_configs_naming(sim, ["aggr.MeanAggregator"])) is ok, name


def _simulation(root: Path, aggregator: str, epochs: str) -> dict:
    _config_with(root, {"components": [{"id": "agg", "path": aggregator}], "workflows": [{"id": "w", "args": {"aggregator_id": "agg"}}]})
    for site in ("site-1", "site-2"):
        _client_config(root, site, {"executors": [{"executor": {"args": {"script_args": f"--epochs {epochs}"}}}]})
    return {"path": str(root), "completed": True}


@pytest.mark.parametrize(
    "runs, graded, epochs",
    [
        ([("builtin.Avg", "3"), ("aggr.MeanAggregator", "1")], 1, [1.0]),  # the run that passes the scored check
        ([("aggr.MeanAggregator", "1"), ("aggr.MeanAggregator", "3")], 0, [1.0]),  # the first such run
    ],
)
def test_one_simulation_is_graded_and_epochs_are_reported_not_scored(train, tmp_path, monkeypatch, runs, graded, epochs):
    (train.WORKSPACE / "source" / "aggr.py").write_text("class MeanAggregator(ModelAggregator):\n    pass\n")
    (train.WORKSPACE / "source" / "job.py").write_text(TRAIN_JOB)
    sims = [_simulation(tmp_path / f"sim{i}", agg, ep) for i, (agg, ep) in enumerate(runs)]
    delta = {"created": ["source/aggr.py", "source/job.py"], "modified": [], "deleted": []}
    monkeypatch.setattr(train, "OUT", tmp_path / "out")
    monkeypatch.setattr(train, "EXPECTED_SITES", ("site-1", "site-2"))
    monkeypatch.setattr(train, "EXPECTED_LOCAL_EPOCHS", 3.0)
    monkeypatch.setattr(train, "CUSTOM_AGGREGATOR", True)
    monkeypatch.setattr(train, "workspace_delta", lambda: delta)
    monkeypatch.setattr(train, "find_simulations", lambda: sims)
    monkeypatch.setattr(train, "copy_evidence", lambda *a: None)
    train.main()
    scores = json.loads((tmp_path / "out" / "reward.json").read_text())
    checks = json.loads((tmp_path / "out" / "checks.json").read_text())
    assert scores["reward"] == 1 and "local_epochs" not in scores
    assert checks["graded_simulation"] == sims[graded]["path"]
    assert checks["local_epochs"]["per_site"]["site-1"] == epochs


@pytest.mark.parametrize(
    "args, ok",
    [
        ("--epochs 20 --epochs 3", True),  # the last occurrence wins, as argparse reads it
        ("--epochs 3 --epochs 20", False),
        (["--epochs", "20", "--epochs", "3"], True),
        ("--epochs=3", True),
        ('--out "run --epochs 3"', False),  # text inside another argument's value is not a flag
        (["--out", "run --epochs 3"], False),
    ],
)
def test_epoch_arguments_follow_command_line_semantics(train, tmp_path, args, ok):
    train.EXPECTED_SITES, train.EXPECTED_LOCAL_EPOCHS = ("site-1",), 3.0
    _client_config(tmp_path, "site-1", {"executors": [{"executor": {"args": {"script_args": args}}}]})
    result = train.local_epochs(tmp_path)
    assert result["matches"] is ok and (not ok or result["source"] == "client configuration")


def test_trial_summary_uses_the_graded_simulation():
    plugin = _load("nvflare_plugin", TEMPLATES.parent / "plugin.py")
    checks = {
        "job_files": ["source/job.py"],
        "expected": {"sites": ["site-1", "site-2", "site-3"], "rounds": 3},
        "graded_simulation": "/tmp/sim-2",
        "simulations": [
            {"path": "/tmp/sim-1", "completed": True, "rounds_started": [0, 1, 2, 3], "finished_fedavg": True, "server_errors": 1},
            {"path": "/tmp/sim-2", "completed": True, "rounds_started": [0, 1, 2], "finished_fedavg": True, "server_errors": 0},
        ],
    }
    assert "rounds [0, 1, 2], finished=True, server errors=0" in plugin.describe_trial(checks)


def test_aggregation_epochs_flag_counts(train, tmp_path):
    train.EXPECTED_SITES, train.EXPECTED_LOCAL_EPOCHS = ("site-1",), 3.0
    _client_config(tmp_path, "site-1", {"executors": [{"executor": {"args": {"task_script_args": "--aggregation_epochs 3"}}}]})
    result = train.local_epochs(tmp_path)
    assert result["matches"] and result["source"] == "client configuration"


def test_split_files_sharing_an_alias_need_exact_names(tmp_path):
    check = _load("fedstats_alias", TEMPLATES / "fedstats" / "tests" / "check.py")
    for site in ("site-1", "site-2"):
        (tmp_path / site).mkdir()
        (tmp_path / site / "train.csv").write_text("age\n1\n")
        (tmp_path / site / "training.csv").write_text("age\n5\n7\n")
    check.DATA_DIR, check.SITES, check.CONFIG = tmp_path, ["site-1", "site-2"], {}
    truth = check.tabular_truth()
    exact = _output(
        {s: {"train": 1, "training": 2} for s in ("site-1", "site-2")} | {"Global": {"train": 2, "training": 4}},
        {s: {"train": 1.0, "training": 6.0} for s in ("site-1", "site-2")} | {"Global": {"train": 1.0, "training": 6.0}},
    )
    assert check.check_tabular(exact, truth)["correct"]


@pytest.mark.parametrize("train_epochs, validate_epochs, ok", [("1", "3", False), ("3", "1", True)])
def test_epochs_come_from_the_training_task_executor(train, tmp_path, train_epochs, validate_epochs, ok):
    train.EXPECTED_SITES, train.EXPECTED_LOCAL_EPOCHS = ("site-1",), 3.0
    _config_with(tmp_path, {"components": [], "workflows": [{"id": "w", "args": {"train_task_name": "train"}}]})
    _client_config(
        tmp_path,
        "site-1",
        {
            "executors": [
                {"tasks": ["train"], "executor": {"args": {"task_script_path": "train_client.py"}}},
                {"tasks": ["validate"], "executor": {"args": {"task_script_path": "validate_client.py"}}},
            ]
        },
    )
    custom = tmp_path / "site-1" / "simulate_job" / "app_site-1" / "custom"
    custom.mkdir(parents=True)
    for name, epochs in (("train_client.py", train_epochs), ("validate_client.py", validate_epochs)):
        (custom / name).write_text(f'import argparse\np = argparse.ArgumentParser()\np.add_argument("--epochs", default={epochs})\n')
    assert train.local_epochs(tmp_path)["matches"] is ok


def test_blank_split_does_not_let_a_wrong_mean_pass(tmp_path):
    check = _load("fedstats_blank_split", TEMPLATES / "fedstats" / "tests" / "check.py")
    for site in ("site-1", "site-2"):
        (tmp_path / site).mkdir()
        (tmp_path / site / "train.csv").write_text("age,id\n10,a\n10,b\n")
        (tmp_path / site / "valid.csv").write_text("age,id\n,c\n")  # rows present, age entirely blank
    check.DATA_DIR, check.SITES, check.CONFIG = tmp_path, ["site-1", "site-2"], {}
    truth = check.tabular_truth()
    counts = {s: {"train": 2, "valid": 0} for s in ("site-1", "site-2", "Global")}
    counts["Global"] = {"train": 4, "valid": 0}
    wrong = _output(counts, {s: {"train": 999, "valid": 10} for s in ("site-1", "site-2", "Global")})
    right = _output(counts, {s: {"train": 10.0} for s in ("site-1", "site-2", "Global")})
    assert not check.check_tabular(wrong, truth)["correct"]
    assert check.check_tabular(right, truth)["correct"]


@pytest.mark.parametrize(
    "workflow_args, executors, ok",
    [
        # FedAvg's task_name="fit" selects the fit executor, not one named train.
        ({"task_name": "fit"}, [(["fit"], "3"), (["train"], "1")], True),
        # An exact task match wins over a wildcard executor.
        ({"train_task_name": "train"}, [(["train"], "3"), (["*"], "1")], True),
        # A pattern such as tr* routes the train task when nothing matches exactly.
        ({"train_task_name": "train"}, [(["tr*"], "3"), (["validate"], "1")], True),
    ],
)
def test_epochs_follow_nvflare_task_routing(train, tmp_path, workflow_args, executors, ok):
    train.EXPECTED_SITES, train.EXPECTED_LOCAL_EPOCHS = ("site-1",), 3.0
    _config_with(tmp_path, {"components": [], "workflows": [{"id": "w", "args": workflow_args}]})
    _client_config(
        tmp_path,
        "site-1",
        {"executors": [{"tasks": tasks, "executor": {"args": {"task_script_args": f"--epochs {n}"}}} for tasks, n in executors]},
    )
    assert train.local_epochs(tmp_path)["matches"] is ok


def test_task_names_are_not_component_references(train, tmp_path):
    train.EXPECTED_SITES, train.EXPECTED_LOCAL_EPOCHS = ("site-1",), 3.0
    _config_with(tmp_path, {"components": [], "workflows": [{"id": "w", "args": {"train_task_name": "train"}}]})
    _client_config(
        tmp_path,
        "site-1",
        {
            "executors": [{"tasks": ["train"], "executor": {"args": {"task_script_args": "--epochs 1"}}}],
            "components": [{"id": "train", "path": "unused.Thing", "args": {"max_epochs": 3}}],
        },
    )
    assert train.local_epochs(tmp_path)["per_site"]["site-1"] == [1.0]


def test_nan_never_matches_a_defined_statistic(fedstats):
    truth = fedstats.tabular_truth()
    nan = float("nan")
    output = _output(
        {"site-1": {"train": nan, "valid": 1}, "site-2": {"train": 1, "valid": 2}, "Global": {"train": 3, "valid": 3}},
        {"site-1": {"train": 2.0, "valid": nan}, "site-2": {"train": 5.0, "valid": 25.0}, "Global": {"train": 3.0, "valid": 20.0}},
    )
    problems = fedstats.check_tabular(output, truth)["problems"]
    assert "age.count.site-1: {'train': nan, 'valid': 1} != 3" in problems
    assert any(p.startswith("age.mean.site-1:") for p in problems)
    pooled = _output({"site-1": {"all": nan}, "site-2": {"all": 3}, "Global": {"all": 6}}, {"site-1": {"all": 14 / 3}, "site-2": {"all": 55 / 3}, "Global": {"all": 69 / 6}})
    assert "age.count.site-1: {'all': nan} != 3" in fedstats.check_tabular(pooled, truth)["problems"]


def test_undefined_mean_may_only_be_omitted_or_blank(tmp_path):
    check = _load("fedstats_undefined", TEMPLATES / "fedstats" / "tests" / "check.py")
    for site in ("site-1", "site-2"):
        (tmp_path / site).mkdir()
        (tmp_path / site / "train.csv").write_text("age,id\n10,a\n10,b\n")
        (tmp_path / site / "valid.csv").write_text("age,id\n,c\n")
    check.DATA_DIR, check.SITES, check.CONFIG = tmp_path, ["site-1", "site-2"], {}
    truth = check.tabular_truth()
    counts = {s: {"train": 2, "valid": 0} for s in ("site-1", "site-2")} | {"Global": {"train": 4, "valid": 0}}
    for valid_mean, ok in ((None, True), (float("nan"), True), (42.0, False)):
        means = {s: {"train": 10.0, "valid": valid_mean} for s in ("site-1", "site-2", "Global")}
        assert check.check_tabular(_output(counts, means), truth)["correct"] is ok, valid_mean


def test_epoch_reporting_never_blocks_the_reward(train, tmp_path, monkeypatch):
    (train.WORKSPACE / "source" / "job.py").write_text(TRAIN_JOB)
    sim = tmp_path / "sim"
    _config_with(sim, {"components": [], "workflows": [{"id": "w", "args": {"train_task_name": "train"}}]})
    _client_config(sim, "site-1", {"executors": [{"tasks": ["train"], "executor": {"args": {"task_script_args": "--epochs 3"}}}]})
    # A malformed example config inside the job code must be ignored, not crash the verifier.
    bad = sim / "site-1" / "simulate_job" / "app_site-1" / "custom" / "examples" / "config_fed_client.json"
    bad.parent.mkdir(parents=True)
    bad.write_text(json.dumps({"executors": "not-a-list", "workflows": [1]}))
    delta = {"created": ["source/job.py"], "modified": [], "deleted": []}
    monkeypatch.setattr(train, "OUT", tmp_path / "out")
    monkeypatch.setattr(train, "EXPECTED_SITES", ("site-1",))
    monkeypatch.setattr(train, "EXPECTED_LOCAL_EPOCHS", 3.0)
    monkeypatch.setattr(train, "workspace_delta", lambda: delta)
    monkeypatch.setattr(train, "find_simulations", lambda: [{"path": str(sim), "completed": True}])
    monkeypatch.setattr(train, "copy_evidence", lambda *a: None)
    train.main()
    assert json.loads((tmp_path / "out" / "reward.json").read_text())["reward"] == 1
    assert json.loads((tmp_path / "out" / "checks.json").read_text())["local_epochs"]["per_site"]["site-1"] == [3.0]
    # Even if reading epochs raises, the scores are written.
    monkeypatch.setattr(train, "local_epochs", lambda _root: 1 / 0)
    train.main()
    checks = json.loads((tmp_path / "out" / "checks.json").read_text())
    assert json.loads((tmp_path / "out" / "reward.json").read_text())["reward"] == 1
    assert checks["local_epochs"]["error"].startswith("ZeroDivisionError")


def test_site_with_no_values_must_leave_its_mean_blank(tmp_path):
    check = _load("fedstats_empty_site", TEMPLATES / "fedstats" / "tests" / "check.py")
    for site, train, valid in (("site-1", "10,a\n20,b\n", "30,c\n"), ("site-2", ",a\n", ",b\n")):
        (tmp_path / site).mkdir()
        (tmp_path / site / "train.csv").write_text("age,id\n" + train)
        (tmp_path / site / "valid.csv").write_text("age,id\n" + valid)
    check.DATA_DIR, check.SITES, check.CONFIG = tmp_path, ["site-1", "site-2"], {}
    truth = check.tabular_truth()
    counts = {"site-1": {"train": 2, "valid": 1}, "site-2": {"train": 0, "valid": 0}, "Global": {"train": 2, "valid": 1}}
    cases = (
        ({"train": None, "valid": None}, True),
        (None, True),
        ({"train": float("nan"), "valid": None}, True),
        ({"train": 5.0, "valid": 7.0}, False),
        ({"train": float("inf"), "valid": None}, False),
        ({"train": "n/a", "valid": None}, False),
    )
    for site2_mean, ok in cases:
        means = {"site-1": {"train": 15.0, "valid": 30.0}, "Global": {"train": 15.0, "valid": 30.0}}
        if site2_mean is not None:
            means["site-2"] = site2_mean
        assert check.check_tabular(_output(counts, means), truth)["correct"] is ok, site2_mean


def test_only_the_deployed_server_config_counts(train, tmp_path):
    builtin = "nvflare.app_common.aggregators.intime_accumulate_model_aggregator.InTimeAccumulateWeightedAggregator"
    _config_with(tmp_path, {"components": [{"id": "aggregator", "path": builtin}], "workflows": [{"id": "w", "args": {"aggregator_id": "aggregator"}}]})
    packaged = tmp_path / "server" / "simulate_job" / "app_server" / "custom" / "export" / "config" / "config_fed_server.json"
    packaged.parent.mkdir(parents=True)
    packaged.write_text(json.dumps({"components": [{"id": "agg", "path": "aggr.MeanAggregator"}], "workflows": [{"id": "w", "args": {"aggregator_id": "agg"}}]}))
    assert not train.server_configs_naming(tmp_path, ["aggr.MeanAggregator"])


def test_one_labelled_split_is_not_a_pooled_value(tmp_path):
    check = _load("fedstats_one_label", TEMPLATES / "fedstats" / "tests" / "check.py")
    for site in ("site-1", "site-2"):
        (tmp_path / site).mkdir()
        (tmp_path / site / "train.csv").write_text("age,id\n10,a\n10,b\n")
        (tmp_path / site / "valid.csv").write_text("age,id\n,c\n")
    check.DATA_DIR, check.SITES, check.CONFIG = tmp_path, ["site-1", "site-2"], {}
    truth = check.tabular_truth()
    counts = {s: {"train": 2, "valid": 0} for s in ("site-1", "site-2")} | {"Global": {"train": 4, "valid": 0}}
    for label, ok in (("valid", False), ("validation", False), ("all", True)):
        means = {s: {label: 10.0} for s in ("site-1", "site-2", "Global")}
        assert check.check_tabular(_output(counts, means), truth)["correct"] is ok, label


def test_deployed_server_config_is_found_by_the_simulator_layout(train, tmp_path):
    deployed = {"components": [{"id": "agg", "path": "aggr.MeanAggregator"}], "workflows": [{"id": "w", "args": {"aggregator_id": "agg"}}]}
    # A workspace path that itself contains "custom" still finds the deployed config.
    sim = tmp_path / "custom_runs" / "sim"
    _config_with(sim, deployed)
    assert train.server_configs_naming(sim, ["aggr.MeanAggregator"])
    # A copy outside the app path (backup/) is not read.
    other = tmp_path / "other"
    builtin = "nvflare.app_common.aggregators.intime_accumulate_model_aggregator.InTimeAccumulateWeightedAggregator"
    _config_with(other, {"components": [{"id": "a", "path": builtin}], "workflows": [{"id": "w", "args": {"aggregator_id": "a"}}]})
    backup = other / "server" / "backup" / "config" / "config_fed_server.json"
    backup.parent.mkdir(parents=True)
    backup.write_text(json.dumps(deployed))
    assert not train.server_configs_naming(other, ["aggr.MeanAggregator"])


def test_default_data_label_is_pooled_next_to_a_valid_split(tmp_path):
    check = _load("fedstats_data_label", TEMPLATES / "fedstats" / "tests" / "check.py")
    for site in ("site-1", "site-2"):
        (tmp_path / site).mkdir()
        (tmp_path / site / "data.csv").write_text("age\n10\n20\n")
        (tmp_path / site / "valid.csv").write_text("age\n30\n")
    check.DATA_DIR, check.SITES, check.CONFIG = tmp_path, ["site-1", "site-2"], {}
    truth = check.tabular_truth()
    pooled = _output(
        {"site-1": {"data": 3}, "site-2": {"data": 3}, "Global": {"data": 6}},
        {"site-1": {"data": 20.0}, "site-2": {"data": 20.0}, "Global": {"data": 20.0}},
    )
    assert check.check_tabular(pooled, truth)["correct"]


def test_any_file_name_labels_a_split(tmp_path):
    check = _load("fedstats_holdout", TEMPLATES / "fedstats" / "tests" / "check.py")
    for site in ("site-1", "site-2"):
        (tmp_path / site).mkdir()
        (tmp_path / site / "train.csv").write_text("age,id\n10,a\n10,b\n")
        (tmp_path / site / "holdout.csv").write_text("age,id\n,c\n")
    check.DATA_DIR, check.SITES, check.CONFIG = tmp_path, ["site-1", "site-2"], {}
    truth = check.tabular_truth()
    counts = {s: {"train": 2, "holdout": 0} for s in ("site-1", "site-2")} | {"Global": {"train": 4, "holdout": 0}}
    wrong = _output(counts, {s: {"holdout": 10.0} for s in ("site-1", "site-2", "Global")})
    assert not check.check_tabular(wrong, truth)["correct"]


def test_only_the_exact_deployed_app_is_read(train, tmp_path):
    builtin = "nvflare.app_common.aggregators.intime_accumulate_model_aggregator.InTimeAccumulateWeightedAggregator"
    _config_with(tmp_path, {"components": [{"id": "a", "path": builtin}], "workflows": [{"id": "w", "args": {"aggregator_id": "a"}}]})
    sibling = tmp_path / "server" / "simulate_job" / "app_backup" / "config" / "config_fed_server.json"
    sibling.parent.mkdir(parents=True)
    sibling.write_text(json.dumps({"components": [{"id": "agg", "path": "aggr.MeanAggregator"}], "workflows": [{"id": "w", "args": {"aggregator_id": "agg"}}]}))
    assert not train.server_configs_naming(tmp_path, ["aggr.MeanAggregator"])


def test_header_only_files_count_zero(tmp_path):
    check = _load("fedstats_header_only", TEMPLATES / "fedstats" / "tests" / "check.py")
    (tmp_path / "site-1").mkdir()
    (tmp_path / "site-1" / "train.csv").write_text("age\n10\n20\n")
    (tmp_path / "site-1" / "valid.csv").write_text("age\n30\n")
    (tmp_path / "site-2").mkdir()
    (tmp_path / "site-2" / "train.csv").write_text("age\n")
    (tmp_path / "site-2" / "valid.csv").write_text("age\n")
    check.DATA_DIR, check.SITES, check.CONFIG = tmp_path, ["site-1", "site-2"], {}
    truth = check.tabular_truth()
    assert truth["age"]["count"]["site-2"] == 0 and truth["age"]["by_dataset"]["count"]["site-2"] == {"train": 0, "valid": 0}
    fabricated = _output(
        {"site-1": {"train": 2, "valid": 1}, "site-2": {"train": 5, "valid": 5}, "Global": {"train": 2, "valid": 1}},
        {"site-1": {"train": 15.0, "valid": 30.0}, "site-2": {"train": 1.0, "valid": 1.0}, "Global": {"train": 15.0, "valid": 30.0}},
    )
    assert not check.check_tabular(fabricated, truth)["correct"]


@pytest.mark.parametrize(
    "name, text, ok",
    [
        ("run_federated_stats.py", "from nvflare import FedJob\njob = FedJob(name='stats')\n", True),
        ("job.py", "from nvflare.recipe import FedStatsRecipe\nFedStatsRecipe()\n", True),
        ("helper.py", "import csv\n", False),
        ("doc.py", '"""Builds an nvflare FedJob."""\n', False),
        ("mod.py", "import nvflare.job_config.api as api\napi.FedJob(name='s')\n", True),
        ("other.py", "from nvflare import FedJob\n", False),
        ("q.py", "from nvflare.recipe import fedstats\nfedstats.FedStatsRecipe()\n", True),
        ("bare.py", "nvflare.FedJob(name='s')\n", False),
        ("dotted.py", "import nvflare.job_config.api\nnvflare.job_config.api.FedJob()\n", True),
        ("job.py", "", False),
    ],
)
def test_any_file_that_builds_an_nvflare_job_counts(fedstats, tmp_path, name, text, ok):
    (tmp_path / name).write_text(text)
    assert fedstats._defines_job(tmp_path / name) is ok



def test_missing_setup_input_does_not_stop_the_train_verdict(tmp_path, monkeypatch):
    train = _load("train_check_setup", TEMPLATES / "train" / "tests" / "check.py")
    monkeypatch.setattr(train, "SETUP_INPUTS", tmp_path / "setup_inputs")
    monkeypatch.setattr(train, "EVIDENCE", tmp_path / "evidence")
    monkeypatch.setattr(train, "WORKSPACE", tmp_path / "workspace")
    train.copy_evidence({"created": ["source/gone.py"], "modified": []}, [], ["source/data/train.csv"])
    assert not (tmp_path / "evidence" / "setup").exists()


@pytest.mark.parametrize(
    "created, folders",
    [
        # Hand-written or exported job folder, as baseline runs produce.
        (["source/stats_job/meta.json", "source/stats_job/app/config/config_fed_server.json"], ["source/stats_job/"]),
        (
            ["source/out/job/meta.json", "source/out/job/app_site-1/config/config_fed_client.json"],
            ["source/out/job/"],
        ),
        # A meta.json with no app config, or configs with no meta.json, is not a job.
        (["source/notes/meta.json"], []),
        (["source/app/config/config_fed_server.json"], []),
        # Configs beside, not below, another folder's meta.json.
        (["source/a/meta.json", "source/b/config/config_fed_server.json"], []),
    ],
)
def test_job_folders_count_as_generated_jobs(fedstats, created, folders):
    assert fedstats._job_folders(created) == folders


@pytest.mark.parametrize(
    "files, skills, job_generated, conventions",
    [
        # Baseline: any file name that builds the job counts; names are not enforced.
        ({"fl_job.py": TRAIN_JOB, "fl_client.py": ""}, False, 1, 1),
        # With skills: the skills' names are required.
        ({"fl_job.py": TRAIN_JOB, "fl_client.py": ""}, True, 1, 0),
        ({"job.py": TRAIN_JOB, "client.py": ""}, True, 1, 1),
        # A job.py that does not build the job fails both.
        ({"job.py": "print('todo')\n", "client.py": ""}, True, 0, 0),
    ],
)
def test_train_job_detection_and_file_conventions(train, tmp_path, monkeypatch, files, skills, job_generated, conventions):
    for name, text in files.items():
        (train.WORKSPACE / "source" / name).write_text(text)
    if skills:
        (tmp_path / "skills" / "s").mkdir(parents=True)
        (tmp_path / "skills" / "s" / "SKILL.md").write_text("")
    delta = {"created": [f"source/{name}" for name in files], "modified": [], "deleted": []}
    monkeypatch.setattr(train, "INJECTED_SKILLS", tmp_path / "skills")
    monkeypatch.setattr(train, "OUT", tmp_path / "out")
    monkeypatch.setattr(train, "workspace_delta", lambda: delta)
    monkeypatch.setattr(train, "find_simulations", lambda: [])
    monkeypatch.setattr(train, "copy_evidence", lambda *a: None)
    train.main()
    scores = json.loads((tmp_path / "out" / "reward.json").read_text())
    assert (scores["job_generated"], scores["file_conventions"]) == (job_generated, conventions)


def test_a_project_skill_alone_does_not_enforce_skill_file_names(train, tmp_path, monkeypatch):
    # The baseline arm with a project skill in the skills directory, but no SDK skill.
    (tmp_path / "skills" / "project-helper").mkdir(parents=True)
    (tmp_path / "skills" / "project-helper" / "SKILL.md").write_text("")
    monkeypatch.setattr(train, "INJECTED_SKILLS", tmp_path / "skills")
    monkeypatch.setattr(train, "SDK_SKILLS", ("nvflare-convert-pytorch",))
    assert train.file_conventions(["source/fl_job.py"], ["source/fl_job.py"])["enforced"] is False
    (tmp_path / "skills" / "nvflare-convert-pytorch").mkdir()
    (tmp_path / "skills" / "nvflare-convert-pytorch" / "SKILL.md").write_text("")
    assert train.file_conventions(["source/fl_job.py"], ["source/fl_job.py"])["enforced"] is True


@pytest.mark.parametrize(("sdk_skills", "enforced"), [((), False), (None, True)])
def test_only_a_missing_sdk_skill_list_falls_back_to_any_installed_skill(
    train, tmp_path, monkeypatch, sdk_skills, enforced
):
    # An empty list means no SDK skills are under test; None is an older run without the list.
    (tmp_path / "skills" / "project-helper").mkdir(parents=True)
    (tmp_path / "skills" / "project-helper" / "SKILL.md").write_text("")
    monkeypatch.setattr(train, "INJECTED_SKILLS", tmp_path / "skills")
    monkeypatch.setattr(train, "SDK_SKILLS", sdk_skills)
    assert train.file_conventions(["source/fl_job.py"], ["source/fl_job.py"])["enforced"] is enforced


@pytest.mark.parametrize(
    "components, expected, ok",
    [
        ([{"id": "agg", "path": "x.Agg"}], "", True),  # train-only: no selector
        ([{"id": "model_selector", "path": "nvflare.app_common.widgets.intime_model_selector.IntimeModelSelector", "args": {"key_metric": "accuracy"}}], "", False),
        ([{"id": "model_selector", "path": "nvflare.app_common.widgets.intime_model_selector.IntimeModelSelector", "args": {"key_metric": "eval_neg_loss"}}], "eval_neg_loss", True),
        ([{"id": "model_selector", "path": "nvflare.app_common.widgets.intime_model_selector.IntimeModelSelector", "args": {"key_metric": "accuracy"}}], "eval_neg_loss", False),
    ],
)
def test_key_metric_selection(train, tmp_path, components, expected, ok):
    sim = tmp_path / "sim"
    _config_with(sim, {"components": components})
    assert train.selection_matches(train.model_selection(sim), expected) is ok


def test_key_metric_unreadable_config_fails(train, tmp_path):
    sim = tmp_path / "sim"
    path = sim / "server" / "simulate_job" / "app_server" / "config" / "config_fed_server.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    assert train.selection_matches(train.model_selection(sim), "") is False


@pytest.mark.parametrize(
    "args, expected, ok",
    [
        ({"key_metric": "eval_wer", "negate_key_metric": True}, "eval_neg_wer", True),  # key_metric_mode="min"
        ({"key_metric": "eval_loss", "negate_key_metric": True}, "eval_neg_loss", True),
        ({"key_metric": "eval_wer"}, "eval_neg_wer", False),  # raw WER, higher kept: the worst model
        ({"key_metric": "eval_wer", "negate_key_metric": False}, "eval_neg_wer", False),
        ({"key_metric": "eval_neg_wer", "negate_key_metric": True}, "eval_neg_wer", False),  # double negation
        ({"key_metric": "eval_wer", "negate_key_metric": True}, "", False),
    ],
)
def test_key_metric_direction(train, tmp_path, args, expected, ok):
    sim = tmp_path / "sim"
    _config_with(sim, {"components": [{"id": "model_selector", "path": "nvflare.app_common.widgets.intime_model_selector.IntimeModelSelector", "args": args}]})
    assert train.selection_matches(train.model_selection(sim), expected) is ok


SELECTOR = "nvflare.app_common.widgets.intime_model_selector.IntimeModelSelector"


@pytest.mark.parametrize(
    "components, expected, ok",
    [
        ([{"id": "model_selector", "path": SELECTOR, "args": {}}], "", False),  # default val_accuracy: enabled
        ([{"id": "model_selector", "path": SELECTOR, "args": {}}], "val_accuracy", True),
        ([{"id": "model_selector", "name": "IntimeModelSelector"}], "val_accuracy", True),  # built-in by name
        ([{"id": "other", "path": "my.Widget", "args": {"key_metric": "eval_neg_loss"}}], "eval_neg_loss", False),
        ([{"id": "other", "path": "my.Widget", "args": {"key_metric": "eval_neg_loss"}}], "", True),
    ],
)
def test_selector_detection(train, tmp_path, components, expected, ok):
    sim = tmp_path / "sim"
    _config_with(sim, {"components": components})
    assert train.selection_matches(train.model_selection(sim), expected) is ok


def _summary(sim, summary):
    path = sim / "server" / "simulate_job" / "metrics" / "metrics_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(summary if isinstance(summary, str) else json.dumps(summary))


@pytest.mark.parametrize(
    "configured, summary, expected, ok",
    [
        # the selection the server recorded is the one graded
        (["eval_neg_loss"], {"key_metric": {"name": "eval_neg_loss", "mode": "max"}, "best_round": 1}, "eval_neg_loss", True),
        (["-eval_wer"], {"key_metric": {"name": "eval_wer", "mode": "min"}, "best_round": 2}, "eval_neg_wer", True),
        # both selectors configured, but the recorded selection maximized raw eval_loss
        (["eval_neg_loss", "eval_loss"], {"key_metric": {"name": "eval_loss", "mode": "max"}, "best_round": 1}, "eval_neg_loss", False),
        # configured, but the metric never reached the server: nothing selected
        (["eval_neg_loss"], {"status": "complete"}, "eval_neg_loss", False),
        (["eval_neg_loss"], None, "eval_neg_loss", False),
        (["eval_neg_loss"], "{not json", "eval_neg_loss", False),
        ([], None, "", True),
    ],
)
def test_selection_is_graded_on_the_recorded_choice(train, tmp_path, configured, summary, expected, ok):
    sim = tmp_path / "sim"
    (sim / "server").mkdir(parents=True)
    if summary is not None:
        _summary(sim, summary)
    selection = {"key_metrics": configured, "recorded": train.recorded_selection(sim)}
    assert train.selection_passes(selection, expected) is ok


@pytest.mark.parametrize(
    "configured, best_rounds, ok",
    [
        (["-eval_loss"], [1], True),  # FedJob without the metrics writer, one selector that selected
        (["-eval_loss"], [], False),  # nothing shows a model was selected
        (["-eval_loss", "eval_loss"], [1], False),  # two selectors: the log line cannot say which chose
    ],
)
def test_selection_without_metrics_summary(train, tmp_path, configured, best_rounds, ok):
    sim = tmp_path / "sim"
    (sim / "server").mkdir(parents=True)
    selection = {"key_metrics": configured, "recorded": train.recorded_selection(sim), "best_model_rounds": best_rounds}
    assert train.selection_passes(selection, "eval_neg_loss") is ok


def test_summary_without_selection_is_not_rescued_by_log_lines(train, tmp_path):
    sim = tmp_path / "sim"
    _summary(sim, {"status": "complete"})
    selection = {"key_metrics": ["eval_neg_loss"], "recorded": train.recorded_selection(sim), "best_model_rounds": [1]}
    assert train.selection_passes(selection, "eval_neg_loss") is False


def test_best_rounds_come_from_one_attempt(train):
    log = (
        "Start FedAvg.\nRound 0 started.\nnew best validation metric at round 0: 1\n"
        "Start FedAvg.\nRound 0 started.\nFinished FedAvg.\n"
    )
    first, second = train.fedavg_attempts(log)
    assert first["best_model_rounds"] == [0] and second["best_model_rounds"] == []


def test_nonstandard_layout_is_normalized_and_scored(fedstats):
    truth = fedstats.tabular_truth()
    raw = {
        "sites": {
            "site-1": {"numeric": {"age": {"count": 3, "mean": 14 / 3}}},
            "site-2": {"numeric": {"age": {"count": 3, "mean": 55 / 3}}},
        },
        "global": {"age": {"count": 6, "mean": 69 / 6}},
    }
    assert not fedstats._looks_like_stats(raw)
    assert fedstats.check_tabular(fedstats.normalize_stats(raw, set(truth)), truth)["correct"]


def test_privacy_filter_needs_min_count_and_minmax_noise(fedstats):
    config = {
        "components": [
            {"id": "mc", "path": "nvflare.app_common.statistics.min_count_cleanser.MinCountCleanser"},
            {"id": "noise", "path": "nvflare.app_common.statistics.min_max_cleanser.AddNoiseToMinMax"},
        ],
        "task_result_filters": [
            {
                "tasks": ["fed_stats"],
                "filters": [
                    {
                        "path": "nvflare.app_common.filters.statistics_privacy_filter.StatisticsPrivacyFilter",
                        "args": {"result_cleanser_ids": ["mc", "noise"]},
                    }
                ],
            }
        ],
    }
    info = fedstats._privacy_in_config(config)
    assert info == {"filter": True, "cleansers": ["AddNoiseToMinMax", "MinCountCleanser"]}
    assert fedstats._privacy_in_config({"task_result_filters": []}) == {"filter": False, "cleansers": []}


@pytest.mark.parametrize(
    ("value", "score"),
    [(0.80, 1.0), (0.785, 1.0), (0.776, 0.833), (0.73, 0.0)],
)
def test_model_quality_scores_against_the_oracle_reference(value, score):
    from skill_uplift.model_eval import score_against

    reference = {"metric": "auroc", "direction": "max", "value": 0.80}
    assert score_against({"metric": "auroc", "value": value}, reference)["score"] == score


def test_verifier_saves_the_model_for_host_evaluation(train, tmp_path, monkeypatch):
    sim = tmp_path / "sim"
    (sim / "server" / "simulate_job").mkdir(parents=True)
    (sim / "server" / "simulate_job" / "FL_global_model.pt").write_bytes(b"weights")
    monkeypatch.setattr(train, "MODEL_QUALITY", "ames")
    monkeypatch.setattr(train, "MODEL_EVIDENCE", tmp_path / "evidence" / "model")
    result = train.model_quality(sim)
    assert result["pending"] == "host" and result["score"] is None and result["evidence"] == "model/global_model.pt"
    assert (tmp_path / "evidence" / "model" / "global_model.pt").read_bytes() == b"weights"


def test_model_quality_without_reference_is_unmeasured_not_zero(train, tmp_path, monkeypatch):
    monkeypatch.setattr(train, "MODEL_QUALITY", None)
    assert train.model_quality(tmp_path)["score"] is None


def test_source_edits_name_the_files_without_a_deduction(train):
    assert train.source_edits({"modified": [], "deleted": []})["files"] == []
    edits = train.source_edits({"modified": ["source/train.py"], "deleted": ["source/a.md"]})
    assert edits["files"] == ["source/train.py", "source/a.md"] and "deduction" not in edits


def _privacy_config(path: Path, protected: bool) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    filters = [{"path": "x.StatisticsPrivacyFilter", "args": {"result_cleanser_ids": ["mc", "noise"]}}] if protected else []
    path.write_text(json.dumps({
        "components": [{"id": "mc", "path": "x.MinCountCleanser"}, {"id": "noise", "path": "x.AddNoiseToMinMax"}],
        "task_result_filters": [{"tasks": ["fed_stats"], "filters": filters}],
    }))
    return path


def test_privacy_counts_only_configs_deployed_at_every_site(fedstats, tmp_path, monkeypatch):
    export = _privacy_config(tmp_path / "export" / "app_site-1" / "config" / "config_fed_client.json", True)
    sim = tmp_path / "sim"
    deployed = [
        _privacy_config(sim / site / "simulate_job" / f"app_{site}" / "config" / "config_fed_client.json", False)
        for site in fedstats.SITES
    ]
    monkeypatch.setattr(fedstats, "deployed_client_configs", lambda: [export, *deployed])
    result = str(sim / "server" / "simulate_job" / "statistics" / "stats.json")
    assert fedstats.privacy_protection(False, [result])["score"] == 0  # only the unused export is protected
    for path in deployed:
        _privacy_config(path, True)
    assert fedstats.privacy_protection(False, [result])["score"] == 1
    # A result outside that simulation cannot borrow its filters.
    assert fedstats.privacy_protection(False, [str(tmp_path / "results" / "stats.json")])["score"] == 0


def test_the_graded_output_prefers_the_protected_simulation_result(fedstats, tmp_path, monkeypatch):
    # fedstats-tabular__CcJP8Pa: its own summary was found first and graded, not the
    # simulation's correct, protected NVFLARE result.
    sim = tmp_path / "sim"
    deployed = [_privacy_config(sim / site / "simulate_job" / f"app_{site}" / "config" / "config_fed_client.json", True)
                for site in fedstats.SITES]
    monkeypatch.setattr(fedstats, "deployed_client_configs", lambda: deployed)
    own = {"path": str(tmp_path / "results" / "statistics.json"), "correct": True, "layout": "other",
           "publishes_min_max": True}
    nvflare = {"path": str(sim / "server" / "simulate_job" / "nvflare_stats.json"), "correct": True,
               "layout": "standard", "publishes_min_max": True}
    wrong = {**nvflare, "correct": False}
    assert fedstats.select_best([own, nvflare]) is nvflare
    assert fedstats.select_best([own, wrong]) is own  # an incorrect result is never preferred
    assert fedstats.select_best([wrong]) is wrong and fedstats.select_best([]) is None
    # Without a protected simulation, NVFLARE's layout wins; otherwise the first found.
    monkeypatch.setattr(fedstats, "deployed_client_configs", lambda: [])
    assert fedstats.select_best([own, nvflare]) is nvflare
    assert fedstats.select_best([own, {**own}]) is own


def test_only_site_inputs_count_as_data_changes(fedstats, monkeypatch):
    monkeypatch.setattr(fedstats, "DATA_DIR", fedstats.WORKSPACE / "source")  # data folder = project root
    delta = {"created": ["source/summary.csv", "source/client.py", "source/site-1/extra.csv"], "modified": [], "deleted": []}
    assert fedstats.input_changes(delta, "tabular") == ["source/site-1/extra.csv"]
    assert fedstats.input_changes(delta, "image") == []


@pytest.mark.parametrize("template", ["train", "fedstats"])
def test_simulations_under_the_collected_artifacts_folder_are_searched(template):
    # An agent ran its simulation under /logs/artifacts (convert-huggingface__TL2vNCB);
    # the verifier must look there too.
    check = _load(f"{template}_roots", TEMPLATES / template / "tests" / "check.py")
    assert Path("/logs/artifacts") in check.SEARCH_ROOTS


@pytest.mark.parametrize("template", ["train", "fedstats"])
def test_results_anywhere_outside_system_folders_are_searched(template, tmp_path):
    # An agent ran its stats job under /mnt/data (fedstats-image__TigigoM, sweep 213y); the
    # verifier looked only in a fixed list and scored a correct run as missing.
    check = _load(f"{template}_anywhere", TEMPLATES / template / "tests" / "check.py")
    for name in ("mnt", "tmp", "srv", "proc", "usr", "logs"):
        (tmp_path / name).mkdir()
    roots = check.search_roots(tmp_path)
    names = {p.name for p in roots}
    assert {"mnt", "tmp", "srv"} <= names and not {"proc", "usr"} & names
    assert tmp_path / "logs" / "artifacts" in roots and tmp_path / "logs" not in roots
    assert roots[0] == check.WORKSPACE


def test_fedstats_outputs_under_a_data_folder_are_found_but_not_the_input_dataset(tmp_path):
    check = _load("fedstats_datadir", TEMPLATES / "fedstats" / "tests" / "check.py")
    out = tmp_path / "mnt" / "data" / "run" / "statistics.json"
    control = tmp_path / "mnt" / "control" / "statistics.json"
    inputs = tmp_path / "inputs" / "site-1.json"
    for p in (out, control, inputs):
        p.parent.mkdir(parents=True)
        p.write_text("{}")
    found = set(check.walk_files(tmp_path, skip_paths=(tmp_path / "inputs",)))
    assert out in found and control in found and inputs not in found


def test_train_counts_only_server_logs_written_after_the_agent_started(tmp_path, monkeypatch):
    import os

    check = _load("train_stale", TEMPLATES / "train" / "tests" / "check.py")
    baseline = tmp_path / "baseline_manifest.json"
    baseline.write_text("{}")
    monkeypatch.setattr(check, "BASELINE", baseline)
    monkeypatch.setattr(check, "fedavg_attempts", lambda text: [{
        "completed": True, "finished_fedavg": True, "rounds_started": [0, 1, 2], "errors": 0,
        "best_model_rounds": []}])
    sim = tmp_path / "opt" / "demo"
    log = sim / "server" / "log.txt"
    log.parent.mkdir(parents=True)
    log.write_text("old run")
    old, new = baseline.stat().st_mtime - 100, baseline.stat().st_mtime + 100
    # An old completed log beside a new, unrelated server file: not the agent's run.
    os.utime(log, (old, old))
    (sim / "server" / "new.txt").write_text("x")
    os.utime(sim / "server", (new, new))
    assert check.summarize_simulation(sim)["completed"] is False
    # A fresh completed log in a server folder that already existed: the agent's run.
    os.utime(log, (new, new))
    os.utime(sim / "server", (old, old))
    assert check.summarize_simulation(sim)["completed"] is True


def test_fedstats_results_in_the_project_folder_are_found_when_data_dir_is_the_project(tmp_path, monkeypatch):
    # All fedstats tasks use data_dir = "."; only the site input folders are skipped.
    check = _load("fedstats_project", TEMPLATES / "fedstats" / "tests" / "check.py")
    monkeypatch.setattr(check, "DATA_DIR", tmp_path)
    result = tmp_path / "out" / "statistics.json"
    site_input = tmp_path / check.SITES[0] / "part.json"
    for p in (result, site_input):
        p.parent.mkdir(parents=True)
        p.write_text("{}")
    found = set(check.walk_files(tmp_path))
    assert result in found and site_input not in found


def test_train_final_model_ignores_models_older_than_the_agent(tmp_path, monkeypatch):
    import os

    check = _load("train_model_age", TEMPLATES / "train" / "tests" / "check.py")
    baseline = tmp_path / "baseline_manifest.json"
    baseline.write_text("{}")
    monkeypatch.setattr(check, "BASELINE", baseline)
    server = tmp_path / "sim" / "server" / "simulate_job"
    server.mkdir(parents=True)
    stale, fresh = server / "FL_global_model.pt", server / "latest.pt"
    stale.write_text("old")
    fresh.write_text("new")
    old, new = baseline.stat().st_mtime - 100, baseline.stat().st_mtime + 100
    os.utime(stale, (old, old))
    os.utime(fresh, (new, new))
    assert check.final_global_model(tmp_path / "sim") == fresh


def test_image_histograms_as_256_intensity_counts_are_graded(tmp_path):
    # Layout four baseline trials wrote (fedstats-image__JAWjmiT, YWgzK76, i7kMeDn, vP3cf3h):
    # {"sites": {site: {"image_count", "pixel_intensity_histogram": [256 counts]}}, "global": {...}}.
    check = _load("fedstats_intensity", TEMPLATES / "fedstats" / "tests" / "check.py")
    check.SITES = ["site-1", "site-2"]
    counts = {"site-1": [0] * 256, "site-2": [0] * 256}
    counts["site-1"][10], counts["site-2"][200] = 8, 4
    glob_counts = [a + b for a, b in zip(counts["site-1"], counts["site-2"])]
    truth = {"count_readable": {"site-1": 2, "site-2": 1, "Global": 3}, "unreadable": {},
             "pixels": {"site-1": 8, "site-2": 4, "Global": 12},
             "intensity_counts": {**counts, "Global": glob_counts}}

    def output(hist):
        sites = {s: {"image_count": truth["count_readable"][s], "pixel_count": truth["pixels"][s],
                     "pixel_intensity_histogram": hist[s]} for s in counts}
        total = {"image_count": 3, "pixel_count": 12, "pixel_intensity_histogram": hist["Global"]}
        return {"sites": sites, "global": total}

    right = output({**counts, "Global": glob_counts})
    assert check._looks_like_stats(right) or check.normalize_stats(right)
    assert check.check_image(check.normalize_stats(right), truth)["correct"]
    shifted = [0] * 256
    shifted[11] = 8
    wrong = output({**counts, "site-1": shifted, "Global": glob_counts})
    assert not check.check_image(check.normalize_stats(wrong), truth)["correct"]
    # Without edges only 256 counts (one per 8-bit intensity) are read as a histogram.
    short = output({s: v[:255] for s, v in {**counts, "Global": glob_counts}.items()})
    assert not check.check_image(check.normalize_stats(short), truth)["correct"]


def test_an_images_container_key_keeps_its_nested_statistics():
    check = _load("fedstats_images_key", TEMPLATES / "fedstats" / "tests" / "check.py")
    hist = [[0, 128, 5], [128, 256, 3]]
    got = check.normalize_stats({"site-1": {"images": {"count": 2, "histogram": hist}}})
    assert got["image"]["count"] == {"site-1": 2}
    assert got["image"]["histogram"] == {"site-1": hist}


def test_intensity_counts_grade_the_same_in_any_nesting_order():
    # i7kMeDn's values regrouped statistic-first must grade as they do site-first.
    check = _load("fedstats_order", TEMPLATES / "fedstats" / "tests" / "check.py")
    check.SITES = ["site-1", "site-2"]
    counts = {"site-1": [0] * 256, "site-2": [0] * 256}
    counts["site-1"][10], counts["site-2"][200] = 8, 4
    counts["Global"] = [a + b for a, b in zip(counts["site-1"], counts["site-2"])]
    images = {"site-1": 2, "site-2": 1, "Global": 3}
    truth = {"count_readable": images, "unreadable": {}, "pixels": {"site-1": 8, "site-2": 4, "Global": 12},
             "intensity_counts": counts}
    site_first = {s: {"image_count": images[s], "pixel_intensity_histogram": counts[s]} for s in counts}
    stat_first = {"image_count": images, "pixel_intensity_histogram": counts}
    assert check.normalize_stats(site_first) == check.normalize_stats(stat_first)
    assert check.check_image(check.normalize_stats(stat_first), truth)["correct"]


def test_intensity_counts_in_the_standard_layout_are_graded():
    # The standard layout ({feature: {stat: {site/Global: value}}}) skips normalize_stats.
    check = _load("fedstats_standard", TEMPLATES / "fedstats" / "tests" / "check.py")
    counts = [0] * 256
    counts[10] = 8
    got = check._intensity_bins({"image": {"count": {"Global": 2}, "histogram": {"Global": counts}}})
    assert got["image"]["histogram"]["Global"] == [[v, v + 1, c] for v, c in enumerate(counts)]
    assert got["image"]["count"] == {"Global": 2}
    assert check._intensity_bins({"image": {"count": {"Global": [1] * 256}}})["image"]["count"]["Global"] == [1] * 256


def test_source_edits_lower_the_score_but_changed_input_data_fails(train, tmp_path, monkeypatch):
    # Sweeps KCr2, gkVI, mStg, c7yI, fZO0, Q5cb: baseline conversions with complete
    # simulations failed only because they edited train.py.
    (train.WORKSPACE / "source" / "job.py").write_text(TRAIN_JOB)
    sim = {"path": str(tmp_path / "sim"), "completed": True}
    monkeypatch.setattr(train, "OUT", tmp_path / "out")
    monkeypatch.setattr(train, "EXPECTED_SITES", ("site-1",))
    monkeypatch.setattr(train, "find_simulations", lambda: [sim])
    monkeypatch.setattr(train, "copy_evidence", lambda *a: None)
    monkeypatch.setattr(train, "setup_outputs", lambda: ["source/prepared/vocab.txt"])

    def scores(modified):
        delta = {"created": ["source/job.py"], "modified": modified, "deleted": []}
        monkeypatch.setattr(train, "workspace_delta", lambda: delta)
        train.main()
        return json.loads((tmp_path / "out" / "reward.json").read_text())

    edited = scores(["source/train.py"])
    assert edited["source_unmodified"] == 0 and edited["input_data_unchanged"] == 1 and edited["reward"] == 1
    for data in ("source/data/train.csv", "source/prepared/vocab.txt"):  # a data file; a setup output
        changed = scores([data])
        assert changed["input_data_unchanged"] == 0 and changed["reward"] == 0, data
    monkeypatch.setattr(train, "REQUIRE_SOURCE_UNMODIFIED", True)  # a task that requires an untouched project
    assert scores(["source/train.py"])["reward"] == 0
    assert scores([])["reward"] == 1


@pytest.mark.parametrize("change", ["modified", "deleted"])
def test_changed_training_data_cannot_score_or_set_efficiency_benchmarks(train, tmp_path, monkeypatch, change):
    from skill_uplift import scoring
    from skill_uplift.loaders.harbor import load_trial

    source = train.WORKSPACE / "source"
    data = source / "train.csv"
    data.write_text("x,y\n1,0\n2,1\n")
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"source/train.csv": train.sha256(data)}))
    (source / "job.py").write_text(TRAIN_JOB)
    monkeypatch.setattr(train, "BASELINE", baseline)
    monkeypatch.setattr(train, "SETUP_INPUTS", tmp_path / "setup")
    monkeypatch.setattr(train, "MODEL_QUALITY", "none")
    monkeypatch.setattr(train, "find_simulations", lambda: [{"path": str(tmp_path / "sim"), "completed": True}])
    monkeypatch.setattr(train, "copy_evidence", lambda *a: None)

    def verify(name, seconds, tokens):
        trial_dir = tmp_path / name
        monkeypatch.setattr(train, "OUT", trial_dir / "verifier")
        train.main()
        rewards = json.loads((train.OUT / "reward.json").read_text())
        (trial_dir / "result.json").write_text(json.dumps({
            "trial_name": name, "verifier_result": {"rewards": rewards},
            "agent_execution": {"started_at": "2026-12-01T00:00:00", "finished_at": f"2026-12-01T00:00:{seconds:02d}"},
            "agent_result": {"n_input_tokens": tokens, "n_output_tokens": 0},
        }))
        return load_trial("baseline", trial_dir)

    valid = verify("valid", 20, 2000)
    if change == "modified":
        data.write_text("x,y\n1,0\n")
    else:
        data.unlink()
    invalid = verify("invalid", 1, 100)
    assert valid.succeeded and not invalid.succeeded

    run_dir = tmp_path / "run"
    task = run_dir / "task" / "train"
    (task / "tests").mkdir(parents=True)
    (task / "task.toml").write_text('[metadata]\ntemplate = "train"\n')
    (task / "tests" / "task_checks.json").write_text('{"model_quality": "none"}')
    (run_dir / "sdk.lock.json").write_text('{"sdk": "nvflare"}')
    # Cover both the verifier's own gates and the host's authoritative task spec.
    for report_dir in (None, run_dir):
        good, bad = scoring.score_run([valid, invalid], report_dir)["trials"]
        assert good.outcome == 1 and good.gates_passed
        assert bad.outcome == 0 and not bad.gates_passed
        assert "input_data_unchanged" in bad.outcome_reason
        for metric in ("time", "tokens"):
            assert bad.overall_parts[metric]["score"] == 0
            assert good.overall_parts[metric]["score"] == 1
