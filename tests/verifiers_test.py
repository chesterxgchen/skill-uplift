"""NVFLARE template verifiers: per-dataset tabular statistics and the custom aggregator check."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

TEMPLATES = Path(__file__).resolve().parents[1] / "sdks" / "nvflare" / "templates"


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


@pytest.mark.parametrize("names", [("train", "valid"), ("training", "validation")])
def test_split_sites_accept_per_dataset_statistics(fedstats, names):
    truth = fedstats.tabular_truth()
    t, v = names
    per_dataset = _output(
        {"site-1": {t: 2, v: 1}, "site-2": {t: 1, v: 2}, "Global": {t: 3, v: 3}},
        {"site-1": {t: 2.0, v: 10.0}, "site-2": {t: 5.0, v: 25.0}, "Global": {t: 3.0, v: 20.0}},
    )
    assert fedstats.check_tabular(per_dataset, truth)["correct"]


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
    config.write_text(json.dumps({"components": [{"id": "aggregator", "path": path, "args": {}}]}))


def test_custom_aggregator_defined_and_used(train, tmp_path):
    (train.WORKSPACE / "source" / "aggr.py").write_text(
        "from nvflare.app_common.aggregators import ModelAggregator\n\n"
        "class MeanAggregator(ModelAggregator):\n    pass\n\n"
        "class Helper:\n    pass\n"
    )
    delta = {"created": ["source/aggr.py"], "modified": []}
    assert train.aggregator_classes(delta) == ["MeanAggregator"]
    used, unused = tmp_path / "sim-used", tmp_path / "sim-default"
    _server_config(used, "aggr.MeanAggregator")
    _server_config(unused, "nvflare.app_common.aggregators.intime_accumulate_model_aggregator.InTimeAccumulateWeightedAggregator")
    assert train.server_configs_naming(used, ["MeanAggregator"])
    assert not train.server_configs_naming(unused, ["MeanAggregator"])


def test_no_aggregator_class_means_no_custom_aggregator(train):
    (train.WORKSPACE / "source" / "job.py").write_text("class Job:\n    pass\n")
    assert train.aggregator_classes({"created": ["source/job.py"], "modified": []}) == []
