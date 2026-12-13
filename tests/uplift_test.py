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
