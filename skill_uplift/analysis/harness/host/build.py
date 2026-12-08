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

"""Host-side Docker image build orchestration."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..common import path_tree_sha256
from ..evaluation import validate_evaluation_rules_source
from ..sdks.base import SdkAdapter, SdkSource
from .common import SCRIPT_DIR, emit

# SDK source checkout used to build the SDK wheel + agent skills baked into the
# benchmark image. Set explicitly via --sdk-repo / SDK_REPO (see bin/build.sh);
# when unset, REPO_ROOT is None and build main() fails fast with a clear message.
# Kept SDK-agnostic on purpose: what an SDK checkout looks like (its markers)
# lives in the SDK profile, not here.
NATIVE_EVAL_SELECTOR = "native-eval"


@dataclass(frozen=True)
class PreparedEvaluationCriteria:
    source_path: Path
    source_type: str
    sha256: str
    staged_entrypoint: str
    source_format: str = "harness_yaml"


def clean_directory(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def copy_directory_contents(src: Path, dst: Path) -> None:
    def ignore(_dir: str, names: list[str]) -> set[str]:
        return {name for name in names if name == "__pycache__" or name.endswith(".pyc")}

    for child in src.iterdir():
        target = dst / child.name
        if child.is_dir():
            shutil.copytree(child, target, ignore=ignore, symlinks=False)
        else:
            shutil.copy2(child, target)


def nvflare_skill_eval_files(path: Path) -> list[Path]:
    """NVFLARE SDK-native eval criteria layout: skills/<skill>/evals/evals.json."""

    if not path.is_dir():
        return []
    return sorted(candidate for candidate in path.glob("*/evals/evals.json") if candidate.is_file())


def _native_skill_patterns_by_task(index: dict[str, Any]) -> dict[str, list[str]]:
    """Skill-name glob patterns each task declares in the manifest (``tasks.<task>.
    native_skills``). The manifest is the single registry: onboarding a new
    skill family = declaring its pattern on its task entry, not editing code."""

    tasks = index.get("tasks") if isinstance(index.get("tasks"), dict) else {}
    patterns: dict[str, list[str]] = {}
    for task, entry in tasks.items():
        values = entry.get("native_skills") if isinstance(entry, dict) else None
        if isinstance(values, list):
            declared = [str(value) for value in values if str(value or "").strip()]
            if declared:
                patterns[str(task)] = declared
    return patterns


def _evaluation_task_for_nvflare_skill(skill_name: str, patterns_by_task: dict[str, list[str]] | None = None) -> str:
    for task, patterns in (patterns_by_task or {}).items():
        # fnmatchcase: the manifest patterns are a routing contract — matching
        # must not vary with the platform's filename case-folding.
        if any(fnmatch.fnmatchcase(skill_name, pattern) for pattern in patterns):
            return task
    # Legacy name heuristics for manifests that predate `native_skills`.
    if "-convert-" in skill_name:
        return "conversion"
    if "-diagnose-" in skill_name:
        return "diagnosis"
    if "-orient" in skill_name:
        return "orientation"
    return "general"


def _native_behavior_rules(category: str) -> list[dict[str, Any]]:
    if category == "optional_behavior":
        return [
            {"contains": "status=pass", "verdict": "good"},
            {"contains": "status=fail", "verdict": "caution"},
            {"contains_any": ["status=missing", "status=not_applicable"], "verdict": "unknown"},
        ]
    return [
        {"contains": "status=pass", "verdict": "good"},
        {"contains_any": ["status=fail", "status=missing"], "verdict": "bad"},
        {"contains": "status=not_applicable", "verdict": "unknown"},
    ]


def _native_behavior_label(category: str, description: str, behavior_id: str) -> str:
    prefix = {
        "mandatory_behavior": "Mandatory behavior",
        "prohibited_behavior": "Prohibited behavior",
        "optional_behavior": "Optional behavior",
    }.get(category, category.replace("_", " ").title())
    detail = description.strip() or behavior_id
    return f"{prefix}: {detail}"


def _load_nvflare_skill_eval_documents(path: Path) -> list[dict[str, Any]]:
    documents: list[dict[str, Any]] = []
    for evals_path in nvflare_skill_eval_files(path):
        try:
            payload = json.loads(evals_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{evals_path}: invalid JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"{evals_path}: evals.json must contain a JSON object")
        skill_name = str(payload.get("skill_name") or evals_path.parent.parent.name)
        evals = payload.get("evals")
        if not isinstance(evals, list):
            raise ValueError(f"{evals_path}: evals must be a list")
        documents.append({"path": evals_path, "skill_name": skill_name, "evals": evals})
    if not documents:
        raise ValueError(f"no NVFLARE evals.json files found under {path}")
    return documents


def _fixture_paths_for_nvflare_skill_eval_document(document: dict[str, Any]) -> list[Path]:
    fixtures: list[Path] = []
    for eval_case in document.get("evals") or []:
        if not isinstance(eval_case, dict):
            continue
        files = eval_case.get("files", [])
        if files is None:
            files = []
        if not isinstance(files, list):
            raise ValueError(f"{document['path']}: eval {eval_case.get('id')!r} files must be a list")
        for value in files:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{document['path']}: eval {eval_case.get('id')!r} files entries must be strings")
            fixture = Path(value.strip())
            if fixture.is_absolute() or fixture == Path(".") or ".." in fixture.parts:
                raise ValueError(f"{document['path']}: eval fixture path escapes eval suite directory: {value}")
            fixtures.append(fixture)
    return sorted(set(fixtures), key=lambda path: path.as_posix())


def _path_contains_symlink(path: Path) -> bool:
    if path.is_symlink():
        return True
    if not path.is_dir():
        return False
    return any(child.is_symlink() for child in path.rglob("*"))


def _path_has_symlink_component(root: Path, path: Path) -> bool:
    current = root
    if current.is_symlink():
        return True
    for part in path.relative_to(root).parts:
        current /= part
        if current.is_symlink():
            return True
    return False


def _stage_nvflare_skill_eval_fixtures(document: dict[str, Any], source: Path, native_target: Path) -> None:
    evals_path = Path(document["path"])
    evals_dir = evals_path.parent
    resolved_evals_dir = evals_dir.resolve()
    for fixture_rel in _fixture_paths_for_nvflare_skill_eval_document(document):
        fixture = evals_dir / fixture_rel
        resolved_fixture = fixture.resolve(strict=False)
        if not resolved_fixture.is_relative_to(resolved_evals_dir):
            raise ValueError(f"{evals_path}: eval fixture path escapes eval suite directory: {fixture_rel}")
        if _path_has_symlink_component(evals_dir, fixture):
            raise ValueError(f"{evals_path}: eval fixture must not contain symbolic links: {fixture_rel}")
        if not fixture.exists():
            raise ValueError(f"{evals_path}: eval fixture does not exist: {fixture_rel}")
        if _path_contains_symlink(fixture):
            raise ValueError(f"{evals_path}: eval fixture must not contain symbolic links: {fixture_rel}")
        destination = native_target / evals_dir.relative_to(source) / fixture_rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        if fixture.is_dir():
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(fixture, destination, symlinks=False)
        else:
            shutil.copy2(fixture, destination)


def _native_nvflare_behavior_signals(
    documents: list[dict[str, Any]],
    task: str,
    patterns_by_task: dict[str, list[str]] | None = None,
    *,
    eval_id: str | None = None,
) -> dict[str, Any]:
    signals: dict[str, Any] = {}
    for document in documents:
        skill_name = str(document.get("skill_name") or "")
        if _evaluation_task_for_nvflare_skill(skill_name, patterns_by_task) != task:
            continue
        for eval_case in document.get("evals") or []:
            if not isinstance(eval_case, dict):
                continue
            case_id = str(eval_case.get("id") or "")
            if eval_id is not None and case_id != eval_id:
                continue
            nvflare = eval_case.get("nvflare") if isinstance(eval_case.get("nvflare"), dict) else {}
            for category in ("mandatory_behavior", "prohibited_behavior", "optional_behavior"):
                behaviors = nvflare.get(category) if isinstance(nvflare, dict) else None
                if not isinstance(behaviors, list):
                    continue
                for behavior in behaviors:
                    if not isinstance(behavior, dict) or not behavior.get("id"):
                        continue
                    behavior_id = str(behavior["id"]).strip()
                    if not behavior_id:
                        continue
                    key = f"{category}__{behavior_id}"
                    entry = signals.setdefault(
                        key,
                        {
                            "label": _native_behavior_label(
                                category,
                                str(behavior.get("description") or ""),
                                behavior_id,
                            ),
                            "native_behavior": {
                                "category": category,
                                "id": behavior_id,
                                "skills": [],
                                "cases": [],
                            },
                            "rules": _native_behavior_rules(category),
                        },
                    )
                    metadata = entry.setdefault("native_behavior", {})
                    if skill_name and skill_name not in metadata.setdefault("skills", []):
                        metadata["skills"].append(skill_name)
                    if case_id and case_id not in metadata.setdefault("cases", []):
                        metadata["cases"].append(case_id)
    return signals


def _native_eval_routes(
    documents: list[dict[str, Any]], task: str, patterns_by_task: dict[str, list[str]] | None = None
) -> dict[str, dict[str, Any]]:
    """Return exact native-eval-case -> signals routes for one task.

    An SDK ``evals.json`` is a suite of independent scenarios. Flattening every
    case into the task's common criteria makes an ordinary Lightning conversion
    judge Hugging Face, DDP, routing, and other unrelated scenarios. Native
    cases therefore join a run only through an explicit ``native-eval`` scenario
    selector; the task's generic harness criteria remain the default.
    """

    routes: dict[str, dict[str, Any]] = {}
    owners: dict[str, str] = {}
    for document in documents:
        skill_name = str(document.get("skill_name") or "")
        if _evaluation_task_for_nvflare_skill(skill_name, patterns_by_task) != task:
            continue
        for eval_case in document.get("evals") or []:
            if not isinstance(eval_case, dict):
                continue
            eval_id = str(eval_case.get("id") or "").strip()
            if not eval_id:
                raise ValueError(f"{document['path']}: every native eval case must have a non-empty id")
            if eval_id in routes:
                raise ValueError(
                    f"duplicate native eval id {eval_id!r} for task {task!r}: "
                    f"{owners[eval_id]!r} and {skill_name!r}"
                )
            routes[eval_id] = _native_nvflare_behavior_signals([document], task, patterns_by_task, eval_id=eval_id)
            owners[eval_id] = skill_name
    return routes


def _native_eval_rules_filename(eval_id: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", eval_id).strip("._-") or "eval"
    digest = hashlib.sha256(eval_id.encode("utf-8")).hexdigest()[:12]
    return f"{slug[:80]}-{digest}.yaml"


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def stage_nvflare_skill_evals_as_evaluation_rules(source: Path, target: Path) -> None:
    documents = _load_nvflare_skill_eval_documents(source)
    packaged_rules = SCRIPT_DIR / "analysis" / "config" / "evaluation"
    copy_directory_contents(packaged_rules, target)

    native_target = target / "native" / "nvflare_skill_evals"
    native_target.mkdir(parents=True, exist_ok=True)
    for document in documents:
        evals_path = document["path"]
        relative = evals_path.relative_to(source)
        destination = native_target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(evals_path, destination)
        _stage_nvflare_skill_eval_fixtures(document, source, native_target)

    index_path = target / "nvflare" / "index.yaml"
    index = yaml.safe_load(index_path.read_text(encoding="utf-8")) or {}
    tasks = index.get("tasks") if isinstance(index.get("tasks"), dict) else {}
    patterns_by_task = _native_skill_patterns_by_task(index)

    # Every skill whose evals map to a REGISTERED task feeds that task's report
    # signals; say which skills stay signal-less instead of silently dropping
    # them (their raw evals.json copies are still staged).
    skipped = sorted(
        {
            str(document["skill_name"])
            for document in documents
            if _evaluation_task_for_nvflare_skill(str(document["skill_name"]), patterns_by_task) not in tasks
        }
    )
    if skipped:
        emit(f"Evaluation criteria: no registered task derives signals for skills: {', '.join(skipped)}")

    signal_counts: dict[str, int] = {}
    eval_counts: dict[str, int] = {}
    for task in tasks:
        native_routes = _native_eval_routes(documents, str(task), patterns_by_task)
        if not native_routes:
            continue
        eval_counts[str(task)] = len(native_routes)
        signal_counts[str(task)] = sum(len(signals) for signals in native_routes.values())
        entry = tasks.get(task) or {}
        overlays = entry.get("overlays") if isinstance(entry.get("overlays"), dict) else {}
        if NATIVE_EVAL_SELECTOR in overlays:
            raise ValueError(f"task {task!r} already declares reserved overlay dimension {NATIVE_EVAL_SELECTOR!r}")
        eval_overlays: dict[str, str] = {}
        for eval_id, signals in native_routes.items():
            filename = _native_eval_rules_filename(eval_id)
            native_ref = f"tasks/{task}/native_skill_evals/{filename}"
            _write_yaml(
                target / "nvflare" / "tasks" / str(task) / "native_skill_evals" / filename,
                {
                    "schema_version": 1,
                    "source_format": "nvflare_skill_evals",
                    "source_path": "native/nvflare_skill_evals",
                    "native_eval": eval_id,
                    "signals": signals,
                },
            )
            eval_overlays[eval_id] = native_ref
        overlays[NATIVE_EVAL_SELECTOR] = eval_overlays
        entry["overlays"] = overlays
        tasks[str(task)] = entry
    if signal_counts:
        index["tasks"] = tasks
        index.setdefault("native_sources", {})["nvflare_skill_evals"] = {
            "path": "native/nvflare_skill_evals",
            "skill_count": len(documents),
            "eval_counts_by_task": eval_counts,
            "signal_counts_by_task": signal_counts,
            # Kept for readers of the previous single-task layout.
            "conversion_signal_count": signal_counts.get("conversion", 0),
        }
        _write_yaml(index_path, index)


def resolve_and_stage_evaluation_criteria(
    *,
    sdk: SdkAdapter,
    source: SdkSource,
    explicit_path: str | None,
    context: Path,
) -> PreparedEvaluationCriteria:
    if explicit_path:
        candidate = Path(explicit_path).expanduser().resolve()
        source_type = "explicit"
    else:
        relative = sdk.evaluation_criteria().repo_relative_path
        if source.repo_path is None or relative is None:
            raise SystemExit(
                "Evaluation criteria not found: pass --evaluation-criteria /path/to/rules.yaml (or rules directory), "
                "or configure evaluation.criteria_path in the SDK profile for use with --sdk-repo."
            )
        candidate = (source.repo_path / relative).resolve()
        try:
            candidate.relative_to(source.repo_path)
        except ValueError as exc:
            raise SystemExit(f"SDK evaluation criteria path escapes the SDK repo: {relative}") from exc
        source_type = "sdk_repo"
    if not candidate.exists() or not (candidate.is_file() or candidate.is_dir()):
        raise SystemExit(f"Evaluation criteria path does not exist: {candidate}")
    if candidate.is_symlink() or (candidate.is_dir() and any(path.is_symlink() for path in candidate.rglob("*"))):
        raise SystemExit(f"Evaluation criteria must not contain symbolic links: {candidate}")

    target = context / "evaluation_rules"
    clean_directory(target)
    source_format = "harness_yaml"
    if sdk.name == "nvflare" and nvflare_skill_eval_files(candidate):
        staged_entrypoint = "."
        source_format = "nvflare_skill_evals"
        try:
            stage_nvflare_skill_evals_as_evaluation_rules(candidate, target)
            validate_evaluation_rules_source(sdk.name, target)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            raise SystemExit(f"Invalid evaluation criteria at {candidate}: {exc}") from exc
    else:
        try:
            validate_evaluation_rules_source(sdk.name, candidate)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            raise SystemExit(f"Invalid evaluation criteria at {candidate}: {exc}") from exc
        if candidate.is_file():
            staged_entrypoint = "rules.yaml"
            shutil.copy2(candidate, target / staged_entrypoint)
        else:
            staged_entrypoint = "."
            copy_directory_contents(candidate, target)
    staged_source = target / staged_entrypoint if candidate.is_file() else target
    prepared = PreparedEvaluationCriteria(
        source_path=candidate,
        source_type=source_type,
        source_format=source_format,
        sha256=path_tree_sha256(staged_source),
        staged_entrypoint=staged_entrypoint,
    )
    emit(f"Using evaluation criteria: {candidate} ({source_type}, sha256={prepared.sha256[:12]})")
    return prepared


