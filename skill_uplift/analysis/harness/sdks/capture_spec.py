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

"""Declarative evidence-capture spec (architecture §4.1 / §6b).

What Stage-3 capture should persist for an SDK is **data**, not behavior: the
spec is serialized into image metadata at build time and applied by *generic*
in-container capture code (no plugin code runs in the container). This is what
moves the NVFLARE-specific capture rules out of the generic Stage-3 helpers.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Single owner of the EvidenceCaptureSpec payload format version. DISTINCT from
# the §4.3 profile block's ``capture_spec_version`` (profile_metadata.py): this
# version lives ON the spec payload itself. The in-container reader degrades on
# an unknown (future) major, mirroring ``profile_schema_supported``.
CAPTURE_SPEC_VERSION = 1


@dataclass(frozen=True)
class EvidenceCaptureSpec:
    # File basenames to flag as "structure files" in the workspace delta.
    structure_file_names: tuple[str, ...] = ()
    # Extra (label, absolute-path) runtime artifact sources to capture.
    runtime_sources: tuple[tuple[str, str], ...] = ()
    # Glob patterns (rglob, relative to the run workspace root) whose matches are
    # turned into runtime artifact sources at capture time. Robustly captures
    # artifacts whose exact path is not known ahead of time (e.g. simulator logs).
    artifact_globs: tuple[str, ...] = ()
    # ABSOLUTE glob patterns whose matched directories become runtime artifact
    # sources at capture time. Discovers runtime output roots OUTSIDE the run
    # workspace whose exact names are unpredictable by design. Prefer
    # ``runtime_output_markers`` for FL run output: an absolute glob still bakes a
    # path PREFIX (e.g. ``/tmp/nvflare-*``) into the spec, which breaks the moment
    # a prompt directs the run/export somewhere else.
    runtime_source_globs: tuple[str, ...] = ()
    # RELATIVE glob signatures (rglob) that identify a run/output ROOT by its
    # output STRUCTURE rather than its location. Capture searches a set of
    # harness-chosen candidate roots (the system temp bases and any designated
    # output dir) for these markers and captures the enclosing run root wherever
    # it landed. This is the location-independent way to find the job run folder:
    # it keys on what the run produces (e.g. ``**/simulate_job/metrics/
    # metrics_summary.json``), not on a hardcoded directory name/prefix.
    runtime_output_markers: tuple[str, ...] = ()
    # Payload format version (see CAPTURE_SPEC_VERSION). Legacy payloads without
    # a version are treated as v1.
    version: int = CAPTURE_SPEC_VERSION


def resolve_capture_spec(sdk_name: str | None) -> EvidenceCaptureSpec:
    """Resolve the capture spec for an SDK by its declared name.

    Mirrors report-plugin resolution (§4.2): an absent name (a legacy tree
    produced before identity was stamped) falls back to NVFLARE for capture
    stability; a present-but-unknown SDK gets an empty spec (no product-specific
    capture). The NVFLARE spec data lives in the NVFLARE plugin, not here.
    """

    from .nvflare.capture import NVFLARE_CAPTURE_SPEC

    if not sdk_name or sdk_name == "nvflare":
        return NVFLARE_CAPTURE_SPEC
    return EvidenceCaptureSpec()


