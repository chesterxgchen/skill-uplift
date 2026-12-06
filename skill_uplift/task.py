"""Task inputs and per-run task generation.

A task input says *what* to run; the SDK template says *how*. Neither is
written during a run. ``materialize`` combines them with a prepared SDK into a
Harbor task inside the run folder:

    <run>/task/<name>/
    ├── task.toml            template task.toml + the input's [harbor.*] overrides
    ├── instruction.md       the prompt, verbatim
    ├── environment/         template environment/ + sdk/ (wheels, lock.json) + source/
    └── tests/               template tests/ + task_checks.json (+ the input's tests/ as tests/task/)

A task input is either a folder (tasks/<sdk>/<name>/ with task.toml and
prompt.md) or an ad hoc pair: an SDK, a prompt file, and a job folder.
"""

from __future__ import annotations

import json
import shutil
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from skill_uplift.sdk import load_profile

COPY_IGNORE = shutil.ignore_patterns(".git", "__pycache__", ".venv", "*.pyc", ".DS_Store", ".ipynb_checkpoints")

# A starting project is baked into the image and given to the agent, and with a
# cloud --env it leaves the machine. Never copy files that commonly hold secrets.
SECRET_PATTERNS = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa*",
    "id_dsa*",
    "id_ecdsa*",
    "id_ed25519*",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".aws",
    ".ssh",
    ".gnupg",
)
_source_ignore_secrets = shutil.ignore_patterns(*SECRET_PATTERNS)


def _copy_project(src: Path, dst: Path) -> list[str]:
    """Copy a starting project without secrets; keep symlinks as links. Return skipped paths."""
    skipped: list[str] = []

    def ignore(directory: str, names: list[str]) -> set[str]:
        secrets = _source_ignore_secrets(directory, names)
        for name in sorted(secrets):
            skipped.append(str((Path(directory) / name).relative_to(src)))
        return set(COPY_IGNORE(directory, names)) | set(secrets)

    # symlinks=True copies a link as a link, so a link pointing outside the
    # project does not pull that content into the image.
    shutil.copytree(src, dst, ignore=ignore, symlinks=True)
    return skipped


@dataclass(frozen=True)
class TaskInput:
    name: str
    sdk: str
    prompt: str
    source_path: Path | None = None  # a folder on disk
    source_sdk_path: str | None = None  # a path inside the prepared SDK source
    checks: dict = field(default_factory=dict)
    harbor: dict = field(default_factory=dict)  # overrides for the template's task.toml
    tests_dir: Path | None = None
    origin: str = ""


def load_task_input(task_dir: Path) -> TaskInput:
    task_dir = task_dir.resolve()
    config_path = task_dir / "task.toml"
    if not config_path.is_file():
        raise SystemExit(f"{task_dir} is not a task input (no task.toml)")
    config = tomllib.loads(config_path.read_text())
    prompt_path = task_dir / config.get("prompt", "prompt.md")
    if not prompt_path.is_file():
        raise SystemExit(f"{task_dir}: prompt file {prompt_path.name} not found")

    source = config.get("source")
    source_path = source_sdk_path = None
    if isinstance(source, str):
        source_path = (task_dir / source).resolve()
    elif isinstance(source, dict) and "sdk_path" in source:
        source_sdk_path = source["sdk_path"]
    elif isinstance(source, dict) and "path" in source:
        source_path = (task_dir / source["path"]).resolve()
    elif source is not None:
        raise SystemExit(f"{config_path}: source must be a path or {{ sdk_path = ... }}")

    tests_dir = task_dir / "tests"
    return TaskInput(
        name=task_dir.name,
        sdk=config.get("sdk") or task_dir.parent.name,
        prompt=prompt_path.read_text(),
        source_path=source_path,
        source_sdk_path=source_sdk_path,
        checks=config.get("checks", {}),
        harbor=config.get("harbor", {}),
        tests_dir=tests_dir if tests_dir.is_dir() else None,
        origin=str(task_dir),
    )


def adhoc_task_input(sdk: str, prompt_file: Path, job_dir: Path, checks: dict | None = None) -> TaskInput:
    if not prompt_file.is_file():
        raise SystemExit(f"Prompt file not found: {prompt_file}")
    if not job_dir.is_dir():
        raise SystemExit(f"Job folder not found: {job_dir}")
    return TaskInput(
        name=job_dir.resolve().name,
        sdk=sdk,
        prompt=prompt_file.read_text(),
        source_path=job_dir.resolve(),
        checks=checks or {},
        origin=f"pair: prompt={prompt_file.resolve()} job={job_dir.resolve()}",
    )


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        merged[key] = _deep_merge(merged[key], value) if isinstance(value, dict) and isinstance(merged.get(key), dict) else value
    return merged


def _toml_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{k} = {_toml_value(v)}" for k, v in value.items()) + " }"
    raise TypeError(f"Unsupported TOML value: {value!r}")


def _dump_toml(data: dict, prefix: str = "") -> str:
    """Minimal TOML writer for task.toml: scalars, lists, inline and nested tables."""
    lines = [f"{k} = {_toml_value(v)}" for k, v in data.items() if not isinstance(v, dict)]
    for key, table in data.items():
        if isinstance(table, dict):
            name = f"{prefix}{key}"
            lines += ["", f"[{name}]", _dump_toml(table, prefix=f"{name}.")]
    return "\n".join(lines).strip("\n")


def materialize(task: TaskInput, prepared_sdk: Path, run_dir: Path) -> Path:
    """Write the Harbor task for one run; return its folder."""
    run_dir = run_dir.resolve()
    profile = load_profile(task.sdk)
    template = profile.template_dir
    if not (template / "task.toml").is_file():
        raise SystemExit(f"SDK {task.sdk} has no task template at {template}")

    out = run_dir / "task" / task.name
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(template, out, ignore=COPY_IGNORE)

    config = tomllib.loads((template / "task.toml").read_text())
    config = _deep_merge(config, task.harbor)
    config.setdefault("metadata", {})["task"] = task.name
    (out / "task.toml").write_text(_dump_toml(config) + "\n")
    (out / "instruction.md").write_text(task.prompt)

    sdk_dir = out / "environment" / "sdk"
    sdk_dir.mkdir(parents=True, exist_ok=True)
    for wheel in (prepared_sdk / "dist").glob("*.whl"):
        shutil.copy2(wheel, sdk_dir / wheel.name)
    shutil.copy2(prepared_sdk / "lock.json", sdk_dir / "lock.json")

    source_dst = out / "environment" / "source"
    if task.source_sdk_path:
        source_src = prepared_sdk / "src" / task.source_sdk_path
        if not source_src.is_dir():
            raise SystemExit(f"{task.source_sdk_path} not found in the prepared SDK source ({prepared_sdk / 'src'})")
    elif task.source_path:
        source_src = task.source_path
    else:
        source_src = None
    skipped_secrets: list[str] = []
    if source_src is not None:
        skipped_secrets = _copy_project(source_src, source_dst)
    else:
        source_dst.mkdir(parents=True, exist_ok=True)

    (out / "tests").mkdir(exist_ok=True)
    (out / "tests" / "task_checks.json").write_text(json.dumps(task.checks, indent=2) + "\n")
    if task.tests_dir:
        shutil.copytree(task.tests_dir, out / "tests" / "task", ignore=COPY_IGNORE)

    record = {
        "name": task.name,
        "sdk": task.sdk,
        "origin": task.origin,
        "source": (
            {"sdk_path": task.source_sdk_path}
            if task.source_sdk_path
            else str(task.source_path) if task.source_path else None
        ),
        "checks": task.checks,
        "harbor_overrides": task.harbor,
        "source_files_not_copied": skipped_secrets,
    }
    (run_dir / "task_input.json").write_text(json.dumps(record, indent=2) + "\n")
    shutil.copy2(prepared_sdk / "lock.json", run_dir / "sdk.lock.json")
    return out
