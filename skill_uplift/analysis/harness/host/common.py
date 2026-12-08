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

"""Shared host-side Docker benchmark helpers."""

from __future__ import annotations

import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


SCRIPT_DIR = Path(__file__).resolve().parents[3]
OUTPUT_LOCK = threading.Lock()


@dataclass(frozen=True)
class HostCliOptions:
    job_input: Path
    prompt_path: Path
    results_root: Path | None = None
    result_root: Path | None = None
    agent: str | None = None
    model: str | None = None
    workflow: str | None = None
    job_scale: str | None = None
    agent_home: Path | None = None
    mount_agent_auth: bool | None = None
    repeats: int | None = None
    unattended_dependency_install: bool = False


def emit(message: str = "", *, logs: Iterable[Path] = (), prefix: str | None = None, stderr: bool = False) -> None:
    line = f"[{prefix}] {message}" if prefix else message
    stream = sys.stderr if stderr else sys.stdout
    with OUTPUT_LOCK:
        print(line, file=stream, flush=True)
        for log in logs:
            log.parent.mkdir(parents=True, exist_ok=True)
            from skill_uplift.runlock import report_append_path  # skill-uplift: lock-checked, never through a link

            with report_append_path(log).open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")


