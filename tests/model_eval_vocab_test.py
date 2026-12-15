import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

from skill_uplift import model_eval

EVALUATE = Path(__file__).resolve().parents[1] / "sdks/nvflare/templates/train/model_eval/ames/evaluate.py"


def _evaluate():
    spec = importlib.util.spec_from_file_location("ames_evaluate", EVALUATE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_two_different_vocabularies_that_fit_make_the_model_not_measurable(tmp_path):
    ev = _evaluate()
    (tmp_path / "vocab_code_0.json").write_text(json.dumps({"<pad>": 0, "<unk>": 1, "C": 2, "N": 3}))
    assert ev.saved_vocab(4, [tmp_path]) == {"<pad>": 0, "<unk>": 1, "C": 2, "N": 3}
    (tmp_path / "vocab_code_1.json").write_text(json.dumps({"<pad>": 0, "<unk>": 1, "N": 2, "C": 3}))
    with pytest.raises(ev.NotMeasurable, match="2 different vocabularies"):
        ev.saved_vocab(4, [tmp_path])


def test_source_staging_reaches_no_file_through_a_link(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.py").write_text("X = 1\n")
    root = tmp_path / "source"
    (root / "pkg").mkdir(parents=True)
    (root / "client.py").write_text("")
    (root / "pkg" / "util.py").write_text("")
    (root / "linked").symlink_to(outside, target_is_directory=True)
    (root / "link.py").symlink_to(outside / "secret.py")
    assert model_eval._python_files(root) == [Path("client.py"), Path("pkg/util.py")]


def test_the_extractor_container_is_removed_when_it_times_out(tmp_path, monkeypatch):
    trial = tmp_path / "trial"
    (trial / "verifier/evidence/workspace/source").mkdir(parents=True)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if command[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(command, 1)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(model_eval.subprocess, "run", run)
    model_eval._vocab_from_code(trial, tmp_path / "task", "image", tmp_path)
    name = calls[0][calls[0].index("--name") + 1]
    assert calls[-1] == ["docker", "rm", "-f", name]
    assert not list(tmp_path.glob("vocab*.json"))


def test_the_jobs_mapping_wins_over_the_projects_of_the_same_size(tmp_path):
    ev = _evaluate()
    project = json.loads((EVALUATE.parent / "vocab.json").read_text())
    swapped = dict(project)
    swapped["C"], swapped["N"] = project["N"], project["C"]
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    model = model_dir / "global_model.pt"
    assert ev.choose_vocab(len(project), model) == project  # the job left none
    (model_dir / "vocab_code_0.json").write_text(json.dumps(swapped))
    assert ev.choose_vocab(len(project), model) == swapped


def test_the_vocabulary_search_stays_beside_the_model(tmp_path):
    ev = _evaluate()
    other = {"<pad>": 0, "<unk>": 1, "N": 2, "C": 3}
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / "vocab.json").write_text(json.dumps(other))  # elsewhere in the container
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "vocab_code_0.json").write_text(json.dumps({"<pad>": 0, "<unk>": 1, "C": 2, "N": 3}))
    assert ev.choose_vocab(4, model_dir / "global_model.pt") == {"<pad>": 0, "<unk>": 1, "C": 2, "N": 3}


def test_a_failed_cleanup_is_reported_and_does_not_stop_scoring(tmp_path, monkeypatch, capsys):
    trial = tmp_path / "trial"
    (trial / "verifier/evidence/workspace/source").mkdir(parents=True)

    def run(command, **kwargs):
        if command[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(command, 1)
        raise OSError("docker missing")

    monkeypatch.setattr(model_eval.subprocess, "run", run)
    model_eval._vocab_from_code(trial, tmp_path / "task", "image", tmp_path)
    assert "could not remove extractor container" in capsys.readouterr().err


def test_a_mapping_whose_ids_do_not_fit_the_embedding_is_ignored(tmp_path):
    ev = _evaluate()
    project = json.loads((EVALUATE.parent / "vocab.json").read_text())
    bad = dict(project)
    bad["C"] = len(project) + 5  # no such embedding row
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "vocab_code_0.json").write_text(json.dumps(bad))
    assert ev.choose_vocab(len(project), model_dir / "global_model.pt") == project


def test_a_cleanup_that_docker_refuses_is_reported(tmp_path, monkeypatch, capsys):
    trial = tmp_path / "trial"
    (trial / "verifier/evidence/workspace/source").mkdir(parents=True)

    def run(command, **kwargs):
        if command[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(command, 1)
        return subprocess.CompletedProcess(command, 1, "", "Error response from daemon: connection refused")

    monkeypatch.setattr(model_eval.subprocess, "run", run)
    model_eval._vocab_from_code(trial, tmp_path / "task", "image", tmp_path)
    assert "connection refused" in capsys.readouterr().err


def test_a_container_already_removed_is_not_a_cleanup_failure(tmp_path, monkeypatch, capsys):
    trial = tmp_path / "trial"
    (trial / "verifier/evidence/workspace/source").mkdir(parents=True)

    def run(command, **kwargs):
        if command[:2] == ["docker", "run"]:
            return subprocess.CompletedProcess(command, 0, "[]\n", "")
        return subprocess.CompletedProcess(command, 1, "", "Error: No such container: skill-uplift-vocab-x")

    monkeypatch.setattr(model_eval.subprocess, "run", run)
    model_eval._vocab_from_code(trial, tmp_path / "task", "image", tmp_path)
    assert capsys.readouterr().err == ""
