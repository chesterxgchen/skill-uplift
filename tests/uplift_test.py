# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""bin/uplift: the one command's dispatch, help and argument errors (no run is started)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

UPLIFT = Path(__file__).resolve().parents[1] / "bin" / "uplift"


def _uplift(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run([str(UPLIFT), *args], cwd=cwd, capture_output=True, text=True, timeout=30)


@pytest.mark.parametrize("args", [(), ("help",), ("--help",)])
def test_help_lists_every_command(tmp_path, args):
    done = _uplift(*args, cwd=tmp_path)
    assert done.returncode == 0
    for command in ("uplift run", "uplift sweep", "uplift report", "uplift rescore", "uplift diagnose", "uplift sdk prepare"):
        assert command in done.stdout


def test_works_through_a_link_from_any_folder(tmp_path):
    link = tmp_path / "uplift"
    link.symlink_to(UPLIFT)
    done = subprocess.run([str(link), "rescore", "--help"], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert done.returncode == 0 and "--gates" in done.stdout


@pytest.mark.parametrize(
    "args,message",
    [
        (("bogus",), "unknown command 'bogus'"),
        (("run", "no-such-task"), "no task 'no-such-task'"),
        (("report",), "report needs a RUN folder"),
        (("report", "missing-folder"), "no folder missing-folder"),
        (("rescore", "."), "say what to redo"),
        (("rescore", ".", "--everything"), "unknown option --everything"),
        (("sdk", "build"), "the only subcommand is 'prepare'"),
    ],
)
def test_argument_errors_say_what_is_wrong_and_start_nothing(tmp_path, args, message):
    done = _uplift(*args, cwd=tmp_path)
    assert done.returncode == 2 and message in done.stderr


def test_report_of_several_runs_needs_an_output_file(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    done = _uplift("report", "a", "b", cwd=tmp_path)
    assert done.returncode == 2 and "need --out FILE" in done.stderr


def test_report_of_a_sweep_without_finished_runs_says_so(tmp_path):
    sweep = tmp_path / "sweep"
    sweep.mkdir()
    (sweep / "sweep.json").write_text("{}")
    done = _uplift("report", "sweep", cwd=tmp_path)
    assert done.returncode == 2 and "no runs.txt" in done.stderr


def _fake_uv(tmp_path: Path, report_rc: int = 0, report_out: str = "") -> dict:
    """A `uv` on PATH that records its arguments; `report` prints report_out and exits report_rc."""
    bin_dir = tmp_path / "fakebin"
    bin_dir.mkdir()
    log = tmp_path / "uv.log"
    uv = bin_dir / "uv"
    uv.write_text(f'#!/usr/bin/env bash\necho "$*" >> "{log}"\n'
                  f'for a in "$@"; do [[ "$a" == report ]] && {{ printf "{report_out}"; exit {report_rc}; }}; done\nexit 0\n')
    uv.chmod(0o755)
    import os

    return {"env": {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}, "log": log}


def test_rescore_fails_when_rebuilding_the_reports_fails(tmp_path):
    fake = _fake_uv(tmp_path, report_rc=9)
    (tmp_path / "run").mkdir()
    done = subprocess.run([str(UPLIFT), "rescore", "run", "--models"], cwd=tmp_path, env=fake["env"],
                          capture_output=True, text=True, timeout=30)
    assert done.returncode == 9 and "rebuilding the reports" in done.stderr
    assert "evaluate-models" in fake["log"].read_text()


def test_a_relative_sdk_repo_is_resolved_from_the_callers_folder(tmp_path):
    fake = _fake_uv(tmp_path)
    (tmp_path / "local-sdk").mkdir()
    done = subprocess.run([str(UPLIFT), "sdk", "prepare", "--sdk-repo", "local-sdk"], cwd=tmp_path, env=fake["env"],
                          capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    assert f"--sdk-repo {tmp_path.resolve() / 'local-sdk'}" in fake["log"].read_text()


def test_report_of_a_sweep_reads_run_names_under_the_repositorys_jobs(tmp_path):
    sweep = tmp_path / "sweep"
    sweep.mkdir()
    (sweep / "sweep.json").write_text("{}")
    (sweep / "runs.txt").write_text("20991231_000000-not-a-run\n")
    done = _uplift("report", "sweep", cwd=tmp_path)
    assert done.returncode == 2 and "no run folder of" in done.stderr


def test_rescore_reports_a_partial_rebuild_with_its_own_status(tmp_path):
    fake = _fake_uv(tmp_path, report_out="Full report: failed (locked)\\nSummary: report.md\\n")
    (tmp_path / "run").mkdir()
    done = subprocess.run([str(UPLIFT), "rescore", "run", "--gates"], cwd=tmp_path, env=fake["env"],
                          capture_output=True, text=True, timeout=30)
    assert done.returncode == 3 and "full report was not" in done.stderr


def test_report_never_calls_a_model_and_points_to_rescore(tmp_path):
    (tmp_path / "run").mkdir()
    done = _uplift("report", "run", "--judge", "claude", cwd=tmp_path)
    assert done.returncode == 2 and "uplift rescore RUN --fixes" in done.stderr


def test_rescore_runs_fixes_after_the_report_with_the_chosen_judge(tmp_path):
    fake = _fake_uv(tmp_path)
    (tmp_path / "run").mkdir()
    done = subprocess.run([str(UPLIFT), "rescore", "run", "--code-review", "--fixes", "--judge", "codex",
                           "--judge-model", "gpt-x"], cwd=tmp_path, env=fake["env"], capture_output=True, text=True,
                          timeout=30)
    assert done.returncode == 0, done.stderr
    calls = fake["log"].read_text().splitlines()
    steps = [next(w for w in ("review-code", "report", "suggest-fixes") if f" {w} " in f" {c} ") for c in calls]
    assert steps == ["review-code", "report", "suggest-fixes"]
    assert all("--judge codex --judge-model gpt-x" in c for c in (calls[0], calls[2]))


def test_report_of_a_sweep_reuses_the_merge_beside_the_summary_it_wrote(tmp_path):
    fake = _fake_uv(tmp_path)
    run = tmp_path / "run1"
    run.mkdir()
    sweep = tmp_path / "sweep"
    sweep.mkdir()
    (sweep / "sweep.json").write_text('{"summary": "/elsewhere/custom.md"}')
    (sweep / "runs.txt").write_text(f"{run}\n")
    done = subprocess.run([str(UPLIFT), "report", "sweep"], cwd=tmp_path, env=fake["env"],
                          capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    assert "--issues-from /elsewhere/custom.md" in fake["log"].read_text()
