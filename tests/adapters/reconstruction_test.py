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

"""Workspace reconstruction and the quality-gate checks, on hostile or unusual trial output."""

import json
import os
import subprocess
import sys
from pathlib import Path

from skill_uplift.adapters.bench import write_workspace_delta

CHECKS = Path(__file__).resolve().parents[2] / "skill_uplift" / "adapters" / "verifier_checks.py"


def _trial(tmp_path: Path, delta: dict, evidence_files: dict[str, str]) -> tuple[Path, Path]:
    task = tmp_path / "task"
    (task / "environment" / "source").mkdir(parents=True)
    (task / "environment" / "source" / "train.py").write_text("print('x')\n")
    trial = tmp_path / "trial"
    (trial / "verifier" / "evidence" / "workspace").mkdir(parents=True)
    (trial / "verifier" / "checks.json").write_text(json.dumps({"workspace_delta": delta}))
    for rel, text in evidence_files.items():
        path = trial / "verifier" / "evidence" / "workspace" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return task, trial


def _reconstruct(tmp_path: Path, task: Path, trial: Path) -> Path:
    record, scratch = tmp_path / "record", tmp_path / "report" / "scratch"
    record.mkdir()
    write_workspace_delta(None, task, trial, record, scratch)
    return scratch


def test_paths_outside_the_reconstruction_are_left_alone(tmp_path: Path):
    victim = tmp_path / "victim.txt"
    victim.write_text("keep\n")
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = tmp_path / "secret.txt"
    secret.write_text("host file\n")
    task, trial = _trial(
        tmp_path,
        {
            "created": ["source/../../../../escape.txt", "/abs.txt", "source/link/planted.txt", "source/leak.txt"],
            "deleted": ["source/../../../../victim.txt", "source/link"],
        },
        {"source/link/planted.txt": "x\n"},
    )
    # A folder link in the starting project that points outside, and an
    # evidence file that is a link to a host file.
    os.symlink(outside, task / "environment" / "source" / "link")
    os.symlink(secret, trial / "verifier" / "evidence" / "workspace" / "source" / "leak.txt")
    scratch = _reconstruct(tmp_path, task, trial)
    assert victim.read_text() == "keep\n"
    assert list(outside.iterdir()) == []
    assert not (tmp_path / "escape.txt").exists() and not Path("/abs.txt").exists()
    assert not (scratch / "after" / "leak.txt").exists()


def test_a_file_replaced_by_a_folder(tmp_path: Path):
    task, trial = _trial(
        tmp_path,
        {"created": ["source/train.py/main.py"], "deleted": ["source/train.py"]},
        {"source/train.py/main.py": "new\n"},
    )
    scratch = _reconstruct(tmp_path, task, trial)
    assert (scratch / "after" / "train.py" / "main.py").read_text() == "new\n"


def test_a_folder_replaced_by_a_file(tmp_path: Path):
    task, trial = _trial(tmp_path, {"created": ["source/pkg"], "deleted": ["source/pkg/a.py"]}, {"source/pkg": "file\n"})
    (task / "environment" / "source" / "pkg").mkdir()
    (task / "environment" / "source" / "pkg" / "a.py").write_text("a\n")
    scratch = _reconstruct(tmp_path, task, trial)
    assert (scratch / "after" / "pkg").read_text() == "file\n"


def _gate(tmp_path: Path, rewards: dict) -> list[dict]:
    (tmp_path / "harbor_source.json").write_text(json.dumps({"harbor_rewards": rewards, "harbor_reward_valid": True}))
    out = subprocess.check_output([sys.executable, str(CHECKS), str(tmp_path)])
    return json.loads(out)["checks"]


def _critical_failures(checks: list[dict]) -> list[str]:
    return [c["id"] for c in checks if c["severity"] == "critical" and not c["passed"]]


def test_overall_reward_decides_the_gate(tmp_path: Path):
    assert _critical_failures(_gate(tmp_path, {"reward": 0, "a": 1, "b": 1})) == ["skill_uplift.reward"]
    assert _critical_failures(_gate(tmp_path, {"reward": 1})) == []
    assert _critical_failures(_gate(tmp_path, {"reward": 1, "a": 0})) == []
    # Without an overall reward, each component must pass.
    assert _critical_failures(_gate(tmp_path, {"a": 1, "b": 0})) == ["skill_uplift.b"]
