"""Task inputs and per-run task generation.

A task input says *what* to run; the SDK template says *how*. Neither is
written during a run. ``materialize`` combines them with a prepared SDK into a
Harbor task inside the run folder:

    <run>/task/<name>/
    ├── task.toml            template task.toml + the input's [harbor.*] overrides
    ├── instruction.md       the prompt, verbatim (the harness never changes the input)
    ├── environment/         template environment/ + sdk/ (wheels, lock.json) + source/
    │                        + task_setup.sh (the input's setup command, run at image build)
    ├── tests/               template tests/ + task_checks.json + runtime.json (Harbor's skills_dir)
    │                        (+ the input's tests/ as tests/task/)
    └── solution/            the input's reference solution, if any (run by --agent oracle)
    <run>/skills/            the skills given to the with_skills arm (profile exclusions applied)

The template is ``sdks/<sdk>/templates/<template>/``: the input's ``template``,
or the profile's ``default_template``.

A task input is either a folder (tasks/<sdk>/<name>/ with task.toml and
prompt.md) or an ad hoc pair: an SDK, a prompt file, and a job folder.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from skill_uplift.claude_auth import TOKEN_FILE
from skill_uplift.sdk import CACHE_DIR, ROOT, SDKS_DIR, load_profile, prepare

# Harbor's environment.skills_dir default.
HARBOR_DEFAULT_SKILLS_DIR = "/runtime/skills"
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


def _credential_files(directory: str, names: list[str]) -> set[str]:
    """Keep the host token and its aliases out of copies even when an API key wins."""
    configured = os.environ.get(TOKEN_FILE)
    if not configured:
        return set()
    token = Path(configured).resolve()
    matches = set()
    for name in names:
        path = Path(directory) / name
        # Match the path across replacements and the file identity for case aliases and hard links.
        try:
            if path.resolve() == token or path.samefile(token):
                matches.add(name)
        except FileNotFoundError:
            # A dangling project link or an unused, missing token has no file identity.
            continue
    return matches


def _ignore_task_files(directory: str, names: list[str]) -> set[str]:
    return COPY_IGNORE(directory, names) | _credential_files(directory, names)


def _copy_project(
    src: Path, dst: Path, exclude: tuple[str, ...] = (), avoid: tuple[Path, ...] = ()
) -> tuple[list[str], list[str]]:
    """Copy a starting project; keep symlinks as links.

    Skips files that commonly hold secrets, the configured Claude token file,
    the task's own `exclude` patterns,
    and anything that is or contains one of the `avoid` paths (the run folder being written and the tool's own state, for
    a `pair` job folder that contains it, e.g. the repository root). Returns
    (skipped secret paths, excluded paths).
    """
    skipped: list[str] = []
    excluded: list[str] = []
    task_excludes = shutil.ignore_patterns(*exclude) if exclude else None
    avoid = tuple(path.resolve() for path in avoid)

    def holds_output(path: Path) -> bool:
        if not avoid:
            return False
        resolved = path.resolve()  # a link into the run folder or tool state counts too
        return any(resolved == target or resolved in target.parents for target in avoid)

    def ignore(directory: str, names: list[str]) -> set[str]:
        secrets = _source_ignore_secrets(directory, names) | _credential_files(directory, names)
        for name in sorted(secrets):
            skipped.append(str((Path(directory) / name).relative_to(src)))
        dropped = set(task_excludes(directory, names)) - set(secrets) if task_excludes else set()
        dropped |= {name for name in names if name not in secrets and holds_output(Path(directory) / name)}
        for name in sorted(dropped):
            excluded.append(str((Path(directory) / name).relative_to(src)))
        return set(COPY_IGNORE(directory, names)) | set(secrets) | dropped

    # symlinks=True copies a link as a link, so a link pointing outside the
    # project does not pull that content into the image.
    shutil.copytree(src, dst, ignore=ignore, symlinks=True)
    return skipped, excluded


def _skill_name(skill_md: Path) -> str | None:
    """The `name:` from a SKILL.md frontmatter block, if any."""
    try:
        lines = skill_md.read_text(errors="replace").splitlines()
    except OSError:  # e.g. a dangling link
        return None
    if not lines or lines[0].strip() != "---":
        return None
    for line in lines[1:]:
        if line.strip() == "---":
            break
        key, sep, value = line.partition(":")
        if sep and key.strip() == "name":
            return value.strip().strip("'\"")
    return None


def _remove_skills_under_test(project: Path, skills_dir: Path) -> list[str]:
    """Remove copies of the skills under test from a copied project.

    The baseline arm must not have them: a job folder that is an SDK checkout,
    or that contains one, carries the same skills. A folder holding a SKILL.md
    whose folder name or frontmatter name matches a skill under test is removed;
    at the project root, or when the SKILL.md is a link, only the file is
    removed. All matches are found before anything is deleted, so a link to a
    removed skill is still recognized. Returns the removed paths, relative to
    the project, for task_input.json.
    """
    names = {p.name for p in skills_dir.iterdir() if (p / "SKILL.md").is_file()} if skills_dir.is_dir() else set()
    matches = []
    for skill_md in sorted(project.rglob("SKILL.md")):
        folder = skill_md.parent
        if (folder != project and folder.name in names) or _skill_name(skill_md) in names:
            whole_folder = folder != project and not skill_md.is_symlink()
            matches.append((folder, True) if whole_folder else (skill_md, False))
    folders = [path for path, whole in matches if whole]
    removed = []
    for path, whole in matches:
        if any(path != folder and path.is_relative_to(folder) for folder in folders):
            continue  # inside a folder removed as a whole
        if whole:
            shutil.rmtree(path)
        else:
            path.unlink()
        removed.append(f"{path.relative_to(project)} (a skill under test)")
    return removed


@dataclass(frozen=True)
class TaskInput:
    name: str
    sdk: str
    prompt: str
    source_path: Path | None = None  # a folder on disk
    source_sdk_path: str | None = None  # a path inside the prepared SDK source
    source_exclude: tuple[str, ...] = ()  # file patterns left out of the copied project
    checks: dict = field(default_factory=dict)
    harbor: dict = field(default_factory=dict)  # overrides for the template's task.toml
    tests_dir: Path | None = None
    solution_dir: Path | None = None  # reference solution (solve.sh) for --agent oracle
    template: str | None = None  # template under sdks/<sdk>/templates/ (default: profile's)
    setup: str | None = None  # shell command run in the project folder at image build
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
    source_exclude: tuple[str, ...] = ()
    if isinstance(source, dict):
        source_exclude = tuple(source.get("exclude", ()))
    if isinstance(source, str):
        source_path = (task_dir / source).resolve()
    elif isinstance(source, dict) and "sdk_path" in source:
        source_sdk_path = source["sdk_path"]
    elif isinstance(source, dict) and "path" in source:
        source_path = (task_dir / source["path"]).resolve()
    elif source is not None:
        raise SystemExit(f"{config_path}: source must be a path or {{ sdk_path = ... }}")

    tests_dir = task_dir / "tests"
    solution_dir = task_dir / "solution"
    return TaskInput(
        name=task_dir.name,
        sdk=config.get("sdk") or task_dir.parent.name,
        prompt=_read_verbatim(prompt_path),
        source_path=source_path,
        source_sdk_path=source_sdk_path,
        source_exclude=source_exclude,
        checks=config.get("checks", {}),
        harbor=config.get("harbor", {}),
        tests_dir=tests_dir if tests_dir.is_dir() else None,
        solution_dir=solution_dir if (solution_dir / "solve.sh").is_file() else None,
        template=config.get("template"),
        setup=config.get("setup"),
        origin=str(task_dir),
    )


def _read_verbatim(path: Path) -> str:
    """The prompt as written, line endings included (read_text turns CRLF into LF)."""
    return path.read_bytes().decode("utf-8")


def adhoc_task_input(
    sdk: str, prompt_file: Path, job_dir: Path, checks: dict | None = None, template: str | None = None
) -> TaskInput:
    if not prompt_file.is_file():
        raise SystemExit(f"Prompt file not found: {prompt_file}")
    if not job_dir.is_dir():
        raise SystemExit(f"Job folder not found: {job_dir}")
    return TaskInput(
        name=job_dir.resolve().name,
        sdk=sdk,
        prompt=_read_verbatim(prompt_file),
        source_path=job_dir.resolve(),
        checks=checks or {},
        template=template,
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


def _select_skills(prepared_sdk: Path, exclude: tuple[str, ...], dst: Path) -> list[str]:
    """Copy the skills given to the with_skills arm; return their names."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    selected = []
    for skill in sorted(p for p in (prepared_sdk / "skills").iterdir() if (p / "SKILL.md").is_file()):
        if skill.name in exclude:
            continue
        shutil.copytree(skill, dst / skill.name, ignore=_ignore_task_files)
        selected.append(skill.name)
    return selected


# A fresh interpreter keeps sibling modules local to the template being validated.
_CHECK_SETTINGS_RUNNER = """
import json
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

checks = json.load(sys.stdin)
validator = Path(sys.argv[1])
sys.path.insert(0, str(validator.parent))
with redirect_stdout(sys.stderr):
    validate = runpy.run_path(str(validator))["validate_checks"]
    try:
        validate(checks)
    except ValueError as exc:
        raise SystemExit(f"invalid [checks]: {exc}") from None
json.dump(checks, sys.stdout)
"""


def _validated_checks(task: TaskInput, template: Path) -> dict:
    checks_path = template / "tests" / "task_checks.json"
    defaults = json.loads(checks_path.read_text()) if checks_path.is_file() else {}
    checks = {**defaults, **task.checks}
    validator = template / "tests" / "check_settings.py"
    if validator.is_file():
        resolved_template = template.resolve()
        validator = validator.resolve()
        if not resolved_template.is_relative_to(SDKS_DIR.resolve()) or not validator.is_relative_to(resolved_template):
            raise SystemExit(f"{task.name}: check settings validator must be inside a local SDK template")
        result = subprocess.run(
            [sys.executable, "-B", "-P", "-c", _CHECK_SETTINGS_RUNNER, str(validator)],
            input=json.dumps(checks),
            text=True,
            capture_output=True,
        )
        if result.returncode:
            detail = result.stderr.strip() or f"check settings validator exited with status {result.returncode}"
            raise SystemExit(f"{task.name}: {detail}")
        if result.stderr:
            sys.stderr.write(result.stderr)
        checks = json.loads(result.stdout)
    return checks


def materialize(
    task: TaskInput, prepared_sdk: Path | None, run_dir: Path, *, ref: str | None = None, sdk_repo: str | None = None
) -> tuple[Path, Path]:
    """Validate and write a Harbor task, preparing the SDK on demand."""
    from skill_uplift.runlock import refuse_managed_destination

    # Before any preparation or write: a run inside another run's bench/ would be
    # deleted by that run's rebuild (and its own lock is refused there).
    refuse_managed_destination(run_dir, "The run folder")
    run_dir = run_dir.resolve()
    profile = load_profile(task.sdk)
    template_name = task.template or profile.default_template
    template = profile.template_dir(template_name)
    checks = _validated_checks(task, template)
    if prepared_sdk is None:
        prepared_sdk = prepare(task.sdk, ref=ref, repo=sdk_repo)

    out = run_dir / "task" / task.name
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(template, out, ignore=_ignore_task_files)

    config = tomllib.loads((template / "task.toml").read_text())
    config = _deep_merge(config, task.harbor)
    config.setdefault("metadata", {}).update({"task": task.name, "template": template_name})
    (out / "task.toml").write_text(_dump_toml(config) + "\n")
    # The prompt exactly as written: the harness never changes the input. Anything
    # the agent should be told (such as the unattended-install authorization) is
    # in the task's prompt.md, where it can be read.
    (out / "instruction.md").write_bytes(task.prompt.encode("utf-8"))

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
    excluded: list[str] = []
    if source_src is not None:
        # A pair job folder such as the repository root contains this run's
        # folder and the tool's own state (.cache/sdk holds the skills under test).
        avoid = (run_dir, CACHE_DIR, ROOT / "jobs")
        skipped_secrets, excluded = _copy_project(source_src, source_dst, task.source_exclude, avoid=avoid)
        excluded += _remove_skills_under_test(source_dst, prepared_sdk / "skills")
    else:
        source_dst.mkdir(parents=True, exist_ok=True)

    # Run by the template Dockerfile in the project folder before the baseline
    # manifest is recorded, so generated inputs count as the starting state.
    setup = "#!/bin/bash\nset -euo pipefail\n" + (task.setup.strip() + "\n" if task.setup else "")
    (out / "environment" / "task_setup.sh").write_text(setup)

    (out / "tests").mkdir(exist_ok=True)
    checks_path = out / "tests" / "task_checks.json"
    checks_path.write_text(json.dumps(checks, indent=2) + "\n")
    if task.tests_dir:
        shutil.copytree(task.tests_dir, out / "tests" / "task", ignore=_ignore_task_files)
    if task.solution_dir:
        shutil.copytree(task.solution_dir, out / "solution", ignore=_ignore_task_files)

    skills_dir = run_dir / "skills"
    selected = _select_skills(prepared_sdk, profile.skills_exclude, skills_dir)
    # Harbor uploads exactly these skills, and only in the with_skills arm, so
    # the verifier tells the arms apart by finding them; a project's own skill
    # in the same directory does not count.
    runtime = {
        "skills_dir": config.get("environment", {}).get("skills_dir") or HARBOR_DEFAULT_SKILLS_DIR,
        "sdk_skills": selected,
    }
    (out / "tests" / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")

    record = {
        "name": task.name,
        "sdk": task.sdk,
        "template": template_name,
        "origin": task.origin,
        "source": (
            {"sdk_path": task.source_sdk_path}
            if task.source_sdk_path
            else str(task.source_path) if task.source_path else None
        ),
        "setup": task.setup,
        "checks": checks,
        "harbor_overrides": task.harbor,
        "source_files_not_copied": skipped_secrets,
        "source_files_excluded": excluded,
    }
    if evaluation_task := profile.template_evaluation_tasks.get(template_name):
        record["evaluation_task"] = evaluation_task
    (run_dir / "task_input.json").write_text(json.dumps(record, indent=2) + "\n")
    lock = json.loads((prepared_sdk / "lock.json").read_text())
    lock["analysis_plugin"] = profile.analysis_plugin
    lock["skills_injected"] = selected
    lock["skills_excluded"] = [name for name in lock.get("skills", []) if name not in selected]
    (run_dir / "sdk.lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    return out, skills_dir
