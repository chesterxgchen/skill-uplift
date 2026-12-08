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

"""In-container agent benchmark lifecycle runner."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import suppress
from pathlib import Path


def resolve_runtime_output_roots(
    runtime_output_markers: tuple[str, ...],
    search_roots: Iterable[Path],
    *,
    existing_sources: Iterable[tuple[str, Path]] = (),
) -> list[tuple[str, Path]]:
    """Find run/output roots by OUTPUT STRUCTURE, location-independently.

    For each search root, rglob every marker signature; the run root is the
    top-level child of the search root on the path to a match (e.g. a match at
    ``/tmp/nvflare-<rand>/workspace/.../metrics_summary.json`` yields run root
    ``/tmp/nvflare-<rand>``). Each distinct run root becomes one ``(label, dir)``
    source; ``capture_workspace_delta`` then copies its source-like files
    (json/jsonl/logs/configs) and skips model checkpoints. Results are
    deterministic (sorted), de-duplicated against ``existing_sources``, and
    symlinked run roots are skipped. Unlike an absolute glob, this bakes in no
    path prefix — it finds the run folder wherever the run/prompt put it, as long
    as it is under one of the searched roots.

    When search roots nest (e.g. BENCHMARK_JOB_RUN_DIR lives under /tmp), the same
    marker resolves to a specific run root via the inner root and to a broader
    ancestor via /tmp. Only the most specific run root is kept: any collected root
    that is a strict ANCESTOR of another collected root is dropped, so we never
    also capture the ancestor's unrelated sibling runs.
    """

    seen: set[Path] = set()
    for _label, existing in existing_sources:
        with suppress(OSError):
            seen.add(Path(existing).resolve())
    candidates: list[tuple[str, Path, Path]] = []
    for root in search_roots:
        for marker in runtime_output_markers:
            matches: list[Path] = []
            with suppress(OSError):
                matches = sorted(root.glob(marker))
            for match in matches:
                if not match.is_file():
                    continue
                try:
                    rel = match.relative_to(root)
                except ValueError:
                    continue
                if not rel.parts:
                    continue
                run_root = root / rel.parts[0]
                if not run_root.is_dir() or run_root.is_symlink():
                    continue
                try:
                    resolved = run_root.resolve()
                except OSError:
                    continue
                if resolved in seen:
                    continue
                seen.add(resolved)
                candidates.append((run_root.as_posix().lstrip("/"), run_root, resolved))
    resolved_all = [resolved for _label, _dir, resolved in candidates]
    sources: list[tuple[str, Path]] = []
    for label, run_root, resolved in candidates:
        # Drop this root if a more specific collected root sits under it (its
        # subtree would otherwise be captured twice, dragging in sibling runs).
        if any(other != resolved and resolved in other.parents for other in resolved_all):
            continue
        sources.append((label, run_root))
    return sources


