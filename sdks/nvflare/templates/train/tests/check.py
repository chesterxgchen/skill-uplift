"""Verifier for NVFLARE tasks.

Scores the run and snapshots evidence for the skill-uplift report:

- source_unmodified: every file present before the agent ran is unchanged.
  Reported, and part of the overall score; it decides pass/fail only when the
  task sets require_source_unmodified = true.
- input_data_unchanged: the task's input data (files its setup created, and
  data files in the starting project) is unchanged. Always decides pass/fail.
- job_generated: the agent created an NVFLARE job: a Python file that builds a
  FedJob or recipe from nvflare, or a job folder (meta.json with server or
  client app configs below it). Any file name counts.
- file_conventions: with skills injected, the agent created client.py and a
  job.py that builds the job (the skills' file names). Always 1 without skills.
- simulation_completed: a simulation workspace with server and site-1..site-N
  where one FedAvg attempt started the expected number of rounds and finished
  (attempts appended to the same log are scored separately).

- custom_aggregator (only with custom_aggregator = true): the agent wrote a
  class deriving from an NVFLARE aggregator (a base whose name contains
  "Aggregator"), and a workflow in the server configuration binds it as its
  aggregator (an aggregator-named argument, resolved through component ids),
  matched as module.Class.
- local_epochs (only with local_epochs = E; reported, not scored): every site's training executor in the
  completed simulation was configured for E local epochs per round (script
  arguments, read as a command line where the last --epochs wins, or
  epoch-named settings in its client configuration; if none are set there,
  the default of the epoch argument in the training script it runs).

- key_metric (only with key_metric = "name"): the completed simulation's server
  configuration has an IntimeModelSelector (FedAvg recipes add it as
  model_selector) whose key_metric (default val_accuracy) is the name, AND the
  selection that simulation's server recorded (metrics_summary.json: metric,
  min/max mode, best round) used that metric in that direction, so a metric
  that never reaches the server, or a second selector on another metric, fails.
  Without a summary (the metrics writer is optional), exactly one selector and
  its "new best validation metric at round N" log line in the graded attempt
  are required instead (independent of the persistor and its file names).
  Selection only: whether the persistor keeps the selected weights on disk is
  not graded. With
  key_metric = "", no IntimeModelSelector is deployed, i.e. model selection is
  disabled. Other components are ignored whatever their arguments. A negated companion name (eval_neg_wer) is
  also met by the source metric with negate_key_metric set (eval_wer with
  key_metric_mode="min"): both keep the same model.

custom_aggregator, key_metric, and local_epochs are graded on one completed
simulation that passes the most scored checks, never combined across runs.

N, the round count, custom_aggregator, key_metric, and local_epochs come from /tests/task_checks.json,
written from the task input's [checks] table (defaults: 2 sites, 2 rounds).

The skills let the agent choose any runtime directory, so the simulation is
found by searching for its layout rather than at a fixed path. Evidence is
copied to /logs/verifier/evidence/, which Harbor collects with the trial.
"""

import ast
import fnmatch
import hashlib
import json
import os
import re
import shlex
import shutil
from pathlib import Path

_CONFIG_PATH = Path("/tests/task_checks.json")
_CONFIG = json.loads(_CONFIG_PATH.read_text()) if _CONFIG_PATH.is_file() else {}
EXPECTED_SITES = tuple(f"site-{i}" for i in range(1, int(_CONFIG.get("sites", 2)) + 1))
EXPECTED_ROUNDS = int(_CONFIG.get("rounds", 2))
CUSTOM_AGGREGATOR = bool(_CONFIG.get("custom_aggregator", False))
EXPECTED_LOCAL_EPOCHS = float(_CONFIG["local_epochs"]) if "local_epochs" in _CONFIG else None
# "" means model selection must be disabled; None means not checked.
EXPECTED_KEY_METRIC = str(_CONFIG["key_metric"]) if "key_metric" in _CONFIG else None
# How model quality is measured: a folder under the verifier's tests holding
# evaluate.py (e.g. "ames"), run on the host by skill_uplift (see model_quality),
# "none" when the task does not require it (train only), or unset when no
# evaluation exists yet (the graded outcome is then n/a). The oracle's result on
# the same holdout is the task's tests/reference.json.
MODEL_QUALITY = _CONFIG.get("model_quality")
# Edits to the user's other files cost part of the overall score; they fail the
# trial only when the task requires an untouched project.
REQUIRE_SOURCE_UNMODIFIED = bool(_CONFIG.get("require_source_unmodified", False))
# Input data the agent must never change, beyond the files the task's setup created.
DATA_SUFFIXES = {".csv", ".tsv", ".parquet", ".arrow", ".feather", ".npy", ".npz", ".jsonl", ".h5", ".hdf5",
                 ".pkl", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dcm", ".nii", ".gz", ".zip", ".tar"}
WORKSPACE = Path("/workspace")
BASELINE = Path("/opt/task/baseline_manifest.json")
# Where Harbor uploads --skill skills, only in the with_skills arm: the task's
# environment.skills_dir, recorded in /tests/runtime.json (Harbor's default otherwise).
_RUNTIME_PATH = Path("/tests/runtime.json")
_RUNTIME = json.loads(_RUNTIME_PATH.read_text()) if _RUNTIME_PATH.is_file() else {}
INJECTED_SKILLS = Path(_RUNTIME.get("skills_dir") or "/runtime/skills")
# The SDK skills under test; Harbor uploads them only in the with_skills arm.
# None when runtime.json predates the list (older runs).
SDK_SKILLS = tuple(_RUNTIME["sdk_skills"]) if "sdk_skills" in _RUNTIME else None


def _skills_injected() -> bool:
    """True in the with_skills arm: an SDK skill under test is installed.
    Only without a recorded list (older runs) does any installed skill count."""
    if SDK_SKILLS is None:
        return any(INJECTED_SKILLS.glob("*/SKILL.md"))
    return any((INJECTED_SKILLS / name / "SKILL.md").is_file() for name in SDK_SKILLS)
CONVENTION_FILES = ("client.py", "job.py")
OUT = Path("/logs/verifier")
EVIDENCE = OUT / "evidence"
# System folders an agent's results never live in. Everything else at the top level is
# searched, so a run the agent placed anywhere (/tmp, /mnt/data, /srv, a new folder)
# is found; only files written after the agent started count, so this stays bounded.
SYSTEM_DIRS = {"proc", "sys", "dev", "usr", "lib", "lib32", "lib64", "libx32", "bin", "sbin", "etc", "boot",
               "run", "var", "snap", "logs"}


def search_roots(top: Path = Path("/")) -> tuple[Path, ...]:
    """Top-level folders to search, plus /logs/artifacts (the folder Harbor collects
    with the trial; agents may run there). /logs itself holds the verifier's output."""
    try:
        found = [p for p in sorted(top.iterdir()) if p.name not in SYSTEM_DIRS and p.is_dir() and not p.is_symlink()]
    except OSError:
        found = []
    roots = [WORKSPACE] + [p for p in found if p != WORKSPACE and WORKSPACE.is_relative_to(p) is False]
    return tuple(roots) + (top / "logs" / "artifacts",)


SEARCH_ROOTS = search_roots()
SKIP_DIRS = {"__pycache__", ".git", "node_modules", ".cache", "site-packages"}
MAX_FILE_BYTES = 1_000_000
MAX_TOTAL_BYTES = 30_000_000


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def walk_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            yield Path(dirpath, name)


def workspace_delta() -> dict:
    baseline = json.loads(BASELINE.read_text())
    current = {str(p.relative_to(WORKSPACE)): p for p in walk_files(WORKSPACE) if p.is_file()}
    modified = sorted(rel for rel, digest in baseline.items() if rel in current and sha256(current[rel]) != digest)
    deleted = sorted(rel for rel in baseline if rel not in current)
    created = sorted(rel for rel in current if rel not in baseline)
    return {"modified": modified, "deleted": deleted, "created": created}


def find_simulations() -> list[dict]:
    """Directories holding server/ plus every expected site directory."""
    found = []
    seen = set()
    for root in SEARCH_ROOTS:
        if not root.is_dir():
            continue
        for dirpath, dirnames, _ in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            if Path(dirpath).relative_to(root).parts.__len__() > 8:
                dirnames[:] = []
                continue
            names = set(dirnames)
            if "server" in names and all(site in names for site in EXPECTED_SITES):
                real = os.path.realpath(dirpath)
                if real not in seen:
                    seen.add(real)
                    found.append(summarize_simulation(Path(dirpath)))
    return found


_ROUND_STARTED = re.compile(r"Round (\d+) started\.")
# Logged by IntimeModelSelector each time a round's global model becomes the best.
_NEW_BEST = re.compile(r"new best validation metric at round (\d+)")


def fedavg_attempts(text: str) -> list[dict]:
    """Split one server log into FedAvg attempts.

    A workspace reused across runs appends each attempt to the same log, so
    rounds from one attempt and "Finished FedAvg." from another must not be
    combined. An attempt starts at "Start FedAvg." (or, without that marker,
    at a "Round 0 started." after rounds were already seen).
    """
    attempts: list[dict] = []
    current: dict | None = None
    for line in text.splitlines():
        round_match = _ROUND_STARTED.search(line)
        starts = "Start FedAvg." in line or (
            round_match and round_match.group(1) == "0" and current is not None and current["rounds"]
        )
        if starts or current is None:
            current = {"rounds": set(), "finished": False, "errors": 0, "best_rounds": set()}
            attempts.append(current)
        if round_match:
            current["rounds"].add(int(round_match.group(1)))
        best_match = _NEW_BEST.search(line)
        if best_match:
            current["best_rounds"].add(int(best_match.group(1)))
        if "Finished FedAvg." in line:
            current["finished"] = True
        if re.search(r"\bERROR\b|Traceback", line):
            current["errors"] += 1
    return [
        {
            "rounds_started": sorted(a["rounds"]),
            "finished_fedavg": a["finished"],
            "errors": a["errors"],
            "best_model_rounds": sorted(a["best_rounds"]),
            "completed": a["finished"] and len(a["rounds"]) >= EXPECTED_ROUNDS,
        }
        for a in attempts
        if a["rounds"] or a["finished"]
    ]


def summarize_simulation(sim_root: Path) -> dict:
    """A simulation is complete only when ONE attempt in one server log started
    the expected rounds and finished FedAvg."""
    # Only logs written after the agent started are evidence: a completed log left in the
    # image (under /opt, say) is not the agent's run, even beside a new file.
    started = BASELINE.stat().st_mtime if BASELINE.is_file() else None
    server_logs = sorted(p for p in (sim_root / "server").rglob("log*.txt")
                         if started is None or p.stat().st_mtime > started)
    attempts = []
    for log in server_logs:
        for attempt in fedavg_attempts(log.read_text(errors="replace")):
            attempts.append({"log": str(log), **attempt})
    best = next((a for a in attempts if a["completed"]), attempts[-1] if attempts else None)
    return {
        "path": str(sim_root),
        "server_logs": [str(p) for p in server_logs],
        "attempts": attempts,
        "rounds_started": best["rounds_started"] if best else [],
        "finished_fedavg": bool(best and best["finished_fedavg"]),
        "server_errors": best["errors"] if best else 0,
        "best_model_rounds": best["best_model_rounds"] if best else [],
        "completed": bool(best and best["completed"]),
    }


def _base_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        return _base_name(node.value)
    return ""


def aggregator_classes(delta: dict) -> list[str]:
    """Classes in the agent's created or modified Python files that derive from
    an aggregator (ModelAggregator, Aggregator, InTimeAccumulateWeightedAggregator, ...),
    as module.Class with the module named by the file (aggr.py -> aggr.MeanAggregator)."""
    names = []
    for rel in delta["created"] + delta["modified"]:
        if not rel.endswith(".py"):
            continue
        try:
            tree = ast.parse((WORKSPACE / rel).read_text(errors="replace"))
        except (OSError, SyntaxError, ValueError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and any("Aggregator" in _base_name(b) for b in node.bases):
                names.append(f"{Path(rel).stem}.{node.name}")
    return sorted(set(names))


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _is_class(path, classes: list[str]) -> bool:
    """A configured class path naming one of module.Class (optionally under a package)."""
    return isinstance(path, str) and any(path == name or path.endswith("." + name) for name in classes)


def _bound_aggregators(args: dict, components: dict, seen: set) -> list[str]:
    """Class paths an argument dict binds as its aggregator: values of keys
    named like aggregator (aggregator, aggregator_id, ...), resolved through
    component ids, inline {path: ...} objects, or a class path string."""
    paths = []
    for key, value in (args or {}).items():
        if "aggregator" not in str(key).lower():
            continue
        if isinstance(value, dict):
            paths.append(value.get("path"))
            paths += _bound_aggregators(value.get("args") or {}, components, seen)
        elif isinstance(value, str) and value in components:
            if value in seen:
                continue
            seen.add(value)
            component = components[value]
            paths.append(component.get("path"))
            paths += _bound_aggregators(component.get("args") or {}, components, seen)
        elif isinstance(value, str):
            paths.append(value)
    return [path for path in paths if isinstance(path, str)]


def workflow_uses(config: dict, classes: list[str]) -> bool:
    """True when a workflow of this server config binds one of the classes as
    its aggregator. Registered components, descriptions, and other settings
    that merely mention the class do not count."""
    components = {c.get("id"): c for c in config.get("components") or [] if isinstance(c, dict)}
    for workflow in config.get("workflows") or []:
        if not isinstance(workflow, dict):
            continue
        bound = _bound_aggregators(workflow.get("args") or {}, components, set())
        if any(_is_class(path, classes) for path in bound):
            return True
    return False


def deployed_configs(root: Path, name: str) -> list[Path]:
    """The deployed app configuration at the simulator's app path:
    <root>/simulate_job/app_<root name>/config/<name>, i.e. app_server for the
    server and app_site-1 for site-1. Other apps and copies are not read."""
    path = root / "simulate_job" / f"app_{root.name}" / "config" / name
    return [path] if path.is_file() else []


def server_configs_naming(sim_root: Path, classes: list[str]) -> list[str]:
    """Server configuration files of a simulation whose workflow uses one of the classes."""
    found = []
    for path in deployed_configs(sim_root / "server", "config_fed_server.json"):
        try:
            config = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(config, dict) and workflow_uses(config, classes):
            found.append(str(path))
    return found


# The best-model selector FedAvg recipes deploy (id model_selector), and its
# constructor default for key_metric.
SELECTOR_CLASS = "IntimeModelSelector"
SELECTOR_DEFAULT_KEY_METRIC = "val_accuracy"


def _is_selector(item: object) -> bool:
    if not isinstance(item, dict):
        return False
    path = item.get("path") or item.get("name") or ""
    return isinstance(path, str) and path.rsplit(".", 1)[-1] == SELECTOR_CLASS


def model_selection(sim_root: Path) -> dict:
    """The metrics the server configuration's IntimeModelSelector components
    select the best model by, with the class default when key_metric is not
    set, prefixed with "-" when the component negates it (lower is better,
    e.g. key_metric_mode="min"). Other components are ignored, whatever their
    arguments. None when unreadable."""
    for path in deployed_configs(sim_root / "server", "config_fed_server.json"):
        try:
            config = json.loads(path.read_text())
        except (OSError, ValueError):
            break
        components = config.get("components") if isinstance(config, dict) else None
        metrics = []
        for item in components if isinstance(components, list) else []:
            if not _is_selector(item):
                continue
            args = item.get("args") if isinstance(item.get("args"), dict) else {}
            metric = str(args.get("key_metric") or SELECTOR_DEFAULT_KEY_METRIC)
            metrics.append(("-" if args.get("negate_key_metric") is True else "") + metric)
        return {"server_config": str(path), "key_metrics": metrics}
    return {"server_config": None, "key_metrics": None}


def _negated_companion(metric: str) -> str:
    """The negated companion name for a minimized metric: -eval_wer -> eval_neg_wer."""
    name = metric[1:]
    return "eval_neg_" + name[len("eval_"):] if name.startswith("eval_") else "neg_" + name


def recorded_selection(sim_root: Path) -> dict:
    """The best-model selection the server recorded in metrics_summary.json
    (written by NVFLARE's MetricsArtifactWriter from the selector's own
    report): the metric, "-"-prefixed when minimized, and the best round.
    selected is None when nothing was selected or no summary exists."""
    for path in sorted((sim_root / "server").rglob("metrics_summary.json")):
        try:
            summary = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        key = summary.get("key_metric") if isinstance(summary, dict) else None
        if not isinstance(key, dict) or not key.get("name") or summary.get("best_round") is None:
            return {"summary": str(path), "selected": None, "best_round": None}
        prefix = "-" if key.get("mode") == "min" else ""
        return {"summary": str(path), "selected": prefix + str(key["name"]), "best_round": summary["best_round"]}
    return {"summary": None, "selected": None, "best_round": None}


def selection_passes(selection: dict, expected: str) -> bool:
    """The deployed configuration matches and, when a metric is expected, the
    selection the server actually recorded used that metric in that direction
    (a second selector or a metric that never arrived does not count)."""
    if not selection_matches(selection, expected):
        return False
    if expected == "":
        return True
    recorded = selection.get("recorded") or {}
    if recorded.get("summary") is None:
        # No metrics writer (it is optional): with one configured selector,
        # already matched above, its own "new best" log line in the graded
        # attempt shows that it, and only it, selected a model.
        return len(selection.get("key_metrics") or []) == 1 and bool(selection.get("best_model_rounds"))
    selected = recorded.get("selected")
    return bool(selected) and selection_matches({"key_metrics": [selected]}, expected)


def selection_matches(selection: dict, expected: str) -> bool:
    """"" expects no selector. A name expects a selector that keeps the highest
    value of that metric; a negated companion (eval_neg_wer) is equally met by
    selecting the source metric with the direction set to lower-is-better
    (-eval_wer), since both keep the same model."""
    metrics = selection.get("key_metrics")
    if metrics is None:
        return False
    if expected == "":
        return not metrics
    return any(m == expected or (m.startswith("-") and _negated_companion(m) == expected) for m in metrics)


_EPOCH_KEYS = {
    "epochs", "epoch", "local_epochs", "num_epochs", "num_train_epochs", "max_epochs", "epochs_per_round",
    "aggregation_epochs",
}
_EPOCH_FLAG = re.compile(
    r"--(?:local[_-]?epochs?|aggregation[_-]?epochs|num[_-]?(?:train[_-]?)?epochs|max[_-]?epochs|epochs?)"
)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def epochs_from_argv(tokens: list) -> float | None:
    """The epoch count a command line sets, as argparse reads it: each token is
    one argument, a flag takes the next token (or its =value), and the last
    occurrence wins. Text inside another argument's value is not a flag."""
    value = None
    for index, token in enumerate(tokens):
        if not isinstance(token, str):
            continue
        flag, sep, inline = token.partition("=")
        if not _EPOCH_FLAG.fullmatch(flag):
            continue
        raw = inline if sep else (tokens[index + 1] if index + 1 < len(tokens) else None)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            raw = str(raw)
        if isinstance(raw, str) and _NUMBER.fullmatch(raw):
            value = float(raw)
    return value


def _command_line(text: str) -> list[str]:
    try:
        return shlex.split(text)
    except ValueError:  # unbalanced quotes
        return text.split()


def _epoch_values_in_config(value) -> list[float]:
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower() in _EPOCH_KEYS and isinstance(item, (int, float)) and not isinstance(item, bool):
                found.append(float(item))
            else:
                found += _epoch_values_in_config(item)
    elif isinstance(value, list):
        if value and all(isinstance(item, (str, int, float)) for item in value) and any(isinstance(i, str) for i in value):
            # An exported argument array ("--epochs", "3") is one command line, one token per element.
            argv = epochs_from_argv(value)
            found += [argv] if argv is not None else []
        else:
            for item in value:
                found += _epoch_values_in_config(item)
    elif isinstance(value, str):
        argv = epochs_from_argv(_command_line(value))
        found += [argv] if argv is not None else []
    return found


def _script_paths(value) -> list[str]:
    """Python scripts a client configuration runs (task_script_path and the like)."""
    found = []
    if isinstance(value, dict):
        for item in value.values():
            found += _script_paths(item)
    elif isinstance(value, list):
        for item in value:
            found += _script_paths(item)
    elif isinstance(value, str):
        found += [token for token in _command_line(value) if token.endswith(".py")]
    return found


def entry_point_default(site_dir: Path, scripts: list[str]) -> float | None:
    """The default of the epoch argument in the training script the client runs,
    read from the simulation's own copy of the job code (custom/), i.e. the code
    that ran: add_argument("--epochs", ..., default=N); the last one wins."""
    value = None
    for script in scripts:
        for path in sorted(site_dir.rglob(Path(script).name)):
            if "custom" not in path.parts or not path.as_posix().endswith(script.lstrip("./")):
                continue
            try:
                tree = ast.parse(path.read_text(errors="replace"))
            except (OSError, SyntaxError, ValueError):
                continue
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"):
                    continue
                flags = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                if not any(_EPOCH_FLAG.fullmatch(flag) for flag in flags):
                    continue
                for keyword in node.keywords:
                    if (
                        keyword.arg == "default"
                        and isinstance(keyword.value, ast.Constant)
                        and isinstance(keyword.value.value, (int, float))
                        and not isinstance(keyword.value.value, bool)
                    ):
                        value = float(keyword.value.value)
    return value


def training_task_names(sim_root: Path) -> set:
    """Task names the simulation's workflows train with (train_task_name, or
    task_name such as FedAvg's "fit"); "train" when the configuration names none."""
    names = set()
    for path in deployed_configs(sim_root / "server", "config_fed_server.json"):
        try:
            config = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        workflows = config.get("workflows") if isinstance(config, dict) else None
        for workflow in workflows if isinstance(workflows, list) else []:
            args = workflow.get("args") if isinstance(workflow, dict) else None
            for key, value in (args if isinstance(args, dict) else {}).items():
                if str(key).lower() in ("train_task_name", "task_name") and isinstance(value, str):
                    names.add(value)
    return names or {"train"}


def training_executor_config(config: dict, task_names: set) -> object:
    """The part of a client configuration that runs the training task, as
    NVFLARE selects it: executors listing the task name, or, only when none
    does, executors whose task pattern ("*", "tr*") matches it; plus components referenced by id from those
    executors' own settings (not from their task lists)."""
    executors = config.get("executors")
    if not isinstance(executors, list):
        return config
    entries = [e for e in executors if isinstance(e, dict)]
    exact = [e for e in entries if task_names & set(e.get("tasks") or [])]
    patterns = [
        e
        for e in entries
        if "tasks" not in e
        or any(isinstance(t, str) and fnmatch.fnmatchcase(name, t) for t in e.get("tasks") or [] for name in task_names)
    ]
    selected = exact or patterns
    settings = [{k: v for k, v in e.items() if k != "tasks"} for e in selected]
    components = {c.get("id"): c for c in config.get("components") or [] if isinstance(c, dict)}
    referenced = [components[v] for v in set(_strings(settings)) if v in components]
    return settings + referenced


def local_epochs(sim_root: Path) -> dict:
    """The local epoch count each site's client trains with in this simulation.

    From the executor bound to the training task in the site's client
    configuration: script arguments (read as a command line) or epoch-named
    settings. When those set none, the default of the epoch argument in the
    training script that executor runs, read from the simulation's copy of the
    job code. Nothing else in the agent's code (helpers, docstrings, constants)
    is read.
    """
    task_names = training_task_names(sim_root)
    per_site, sources = {}, {}
    for site in EXPECTED_SITES:
        values, scripts = [], []
        for path in deployed_configs(sim_root / site, "config_fed_client.json"):
            try:
                config = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            training = training_executor_config(config, task_names) if isinstance(config, dict) else config
            values += _epoch_values_in_config(training)
            scripts += _script_paths(training)
        sources[site] = "client configuration"
        if not values:
            default = entry_point_default(sim_root / site, scripts)
            values = [default] if default is not None else []
            sources[site] = "training script default"
        per_site[site] = sorted(set(values))
    ok = all(values and all(v == EXPECTED_LOCAL_EPOCHS for v in values) for values in per_site.values())
    source = next(iter(set(sources.values()))) if len(set(sources.values())) == 1 else "mixed"
    return {"per_site": per_site, "source": source, "matches": ok, "training_tasks": sorted(task_names)}


def _defines_job(path: Path) -> bool:
    """A created Python file that imports a FedJob or recipe class from nvflare
    and calls it. Parsed, so a mention in a comment or docstring never counts."""
    if path.suffix != ".py" or not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
        return False
    try:
        tree = ast.parse(path.read_text())
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError):
        return False

    def builder(name: str) -> bool:
        return name.endswith(("Job", "Recipe"))

    # Names bound by nvflare imports: builder classes, and modules (anything else).
    classes, modules = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "nvflare":
            for alias in node.names:
                (classes if builder(alias.name) else modules).add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "nvflare":
                    modules.add(alias.asname or alias.name.split(".")[0])
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in classes:
                return True
            if isinstance(func, ast.Attribute) and builder(func.attr):
                root = func.value
                while isinstance(root, ast.Attribute):
                    root = root.value
                if isinstance(root, ast.Name) and root.id in modules:
                    return True
    return False


JOB_CONFIGS = {"config_fed_server.json", "config_fed_client.json"}


def _job_folders(created: list[str]) -> list[str]:
    """Created NVFLARE job folders: a meta.json with server or client app
    configs below it (exported by a job API or written by hand)."""
    configs = [Path(rel) for rel in created if Path(rel).name in JOB_CONFIGS]
    roots = [Path(rel).parent for rel in created if Path(rel).name == "meta.json"]
    return sorted(str(root) + "/" for root in roots if any(root in c.parents for c in configs))


def file_conventions(created: list[str], job_files: list[str]) -> dict:
    """The skills' file names: client.py, and a job.py that builds the job."""
    names = {Path(rel).name for rel in created}
    missing = [name for name in CONVENTION_FILES if name not in names]
    if "job.py" not in missing and not any(Path(rel).name == "job.py" for rel in job_files):
        missing.append("job.py (does not define the job)")
    return {"enforced": _skills_injected(), "missing": missing}


# Snapshot, taken at image build, of the files the task's setup created.
SETUP_INPUTS = Path("/opt/task/setup_inputs")


def setup_outputs() -> list[str]:
    """Project files the task's setup created at image build (paths relative to /workspace)."""
    if not SETUP_INPUTS.is_dir():
        return []
    return sorted(str(p.relative_to(SETUP_INPUTS)) for p in SETUP_INPUTS.rglob("*") if p.is_file())


def copy_evidence(delta: dict, simulations: list[dict], setup: list[str]) -> None:
    budget = MAX_TOTAL_BYTES

    def copy(src: Path, dst: Path) -> None:
        nonlocal budget
        if not src.is_file():
            return  # gone (e.g. deleted by the agent): evidence is best effort, the verdict is not
        size = src.stat().st_size
        if size > MAX_FILE_BYTES or size > budget:
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        budget -= size

    freeze = Path("/opt/task/pip-freeze.txt")
    if freeze.is_file():
        copy(freeze, EVIDENCE / "image-packages.txt")
    for rel in delta["created"] + delta["modified"]:
        copy(WORKSPACE / rel, EVIDENCE / "workspace" / rel)
    for index, sim in enumerate(simulations):
        sim_root = Path(sim["path"])
        for path in walk_files(sim_root):
            if path.suffix in {".txt", ".json", ".log", ".yaml", ".yml", ".py"}:
                # Template contract: runtime output goes under evidence/runtime/<label>/.
                copy(path, EVIDENCE / "runtime" / f"simulation-{index}" / path.relative_to(sim_root))
    # Last, so inputs never crowd out the agent's own files in the size budget.
    for rel in setup:
        copy(SETUP_INPUTS / rel, EVIDENCE / "setup" / rel)



# Edits to the user's project are a note in the graded record, not an outcome change
# (docs/design.md, "Graded scores"); reward.json reports source_unmodified, which
# decides pass/fail only under require_source_unmodified.


def input_changes(delta: dict, setup: list[str]) -> list[str]:
    """Input data the trial changed or removed: files the task's setup created, or
    files of a data type (DATA_SUFFIXES) present before the agent ran."""
    inputs = set(setup)
    return [rel for rel in list(delta["modified"]) + list(delta["deleted"])
            if rel in inputs or Path(rel).suffix.lower() in DATA_SUFFIXES]


def source_edits(delta: dict) -> dict:
    changed = list(delta["modified"]) + list(delta["deleted"])
    return {
        "files": changed,
        "reason": ("modified project files: " + ", ".join(changed)) if changed else "",
    }


def final_global_model(sim_root: Path) -> Path | None:
    """The final global model the simulation's persistor saved in the server
    workspace: FL_global_model.pt (NVFLARE's default name), else the newest
    other model file that is not a best-model copy."""
    server = sim_root / "server"
    if not server.is_dir():
        return None
    # Only models written after the agent started: an old FL_global_model.pt left in the
    # workspace must not win over the run's own (newer) file.
    started = BASELINE.stat().st_mtime if BASELINE.is_file() else None
    models = [p for p in server.rglob("*") if p.is_file() and p.suffix in {".pt", ".pth", ".ckpt"}
              and (started is None or p.stat().st_mtime > started)]
    named = [p for p in models if p.name == "FL_global_model.pt"]
    others = [p for p in models if "best" not in p.name.lower()]
    pick = named or others
    return max(pick, key=lambda p: p.stat().st_mtime) if pick else None


MODEL_EVIDENCE = EVIDENCE / "model"
MAX_MODEL_BYTES = 500_000_000


def model_quality(sim_root: Path | None) -> dict:
    """Model quality is measured on the host, not here: this container ran the
    trial, which could have changed the Python packages an evaluation would use.
    The verifier only saves the final global model into the evidence
    (evidence/model/) for skill_uplift's host evaluation (evaluate-models), which
    scores it in a fresh container built from the task image. score None with
    "pending" means: waiting for that evaluation."""
    if MODEL_QUALITY in (None, ""):
        return {"score": None, "reason": "no verifier evaluation for this task yet"}
    model = final_global_model(sim_root) if sim_root else None
    if model is None:
        return {"score": 0, "reason": "no saved global model in the completed simulation"}
    if model.is_symlink() or not model.is_file() or model.stat().st_size > MAX_MODEL_BYTES:
        return {"score": 0, "reason": f"global model {model.name} is not a regular file under {MAX_MODEL_BYTES} bytes"}
    MODEL_EVIDENCE.mkdir(parents=True, exist_ok=True)
    saved = MODEL_EVIDENCE / ("global_model" + model.suffix)
    shutil.copyfile(model, saved)
    # Data the job may have saved with its model (an AMES job that built its own
    # vocabulary): small JSON files only; the host validates them as data.
    artifacts = []
    for root in (sim_root, WORKSPACE / "source"):
        for path in sorted(root.rglob("vocab*.json")) if root.is_dir() else []:
            if len(artifacts) >= 5:
                break
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
                continue
            dst = MODEL_EVIDENCE / f"vocab-{len(artifacts)}.json"
            shutil.copyfile(path, dst)
            artifacts.append(f"model/{dst.name}")
    return {
        "artifacts": artifacts,
        "score": None,
        "pending": "host",
        "evaluator": MODEL_QUALITY,
        "model": str(model),
        "evidence": f"model/{saved.name}",
        "reason": "host evaluation not run yet",
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    delta = workspace_delta()
    setup = setup_outputs()
    simulations = find_simulations()
    job_files = [rel for rel in delta["created"] if _defines_job(WORKSPACE / rel)] + _job_folders(delta["created"])
    conventions = file_conventions(delta["created"], job_files)

    scores = {
        "source_unmodified": int(not delta["modified"] and not delta["deleted"]),
        "job_generated": int(bool(job_files)),
        "simulation_completed": int(any(sim["completed"] for sim in simulations)),
        "file_conventions": int(not (conventions["enforced"] and conventions["missing"])),
        "input_data_unchanged": int(not input_changes(delta, setup)),
    }
    expected = {"sites": list(EXPECTED_SITES), "rounds": EXPECTED_ROUNDS}
    classes = aggregator_classes(delta) if CUSTOM_AGGREGATOR else []
    graded = None
    if CUSTOM_AGGREGATOR or EXPECTED_KEY_METRIC is not None or EXPECTED_LOCAL_EPOCHS is not None:
        # Checks and reported facts come from ONE completed simulation: the first
        # that passes the most scored checks (custom aggregator, key metric).
        candidates = []
        for sim in (s for s in simulations if s["completed"]):
            result = {"simulation": sim["path"]}
            if CUSTOM_AGGREGATOR:
                used_in = server_configs_naming(Path(sim["path"]), classes) if classes else []
                result["custom_aggregator"] = {"classes": classes, "server_configs": used_in}
            if EXPECTED_KEY_METRIC is not None:
                result["key_metric"] = {
                    **model_selection(Path(sim["path"])),
                    "recorded": recorded_selection(Path(sim["path"])),
                    "best_model_rounds": sim.get("best_model_rounds", []),
                }
            if EXPECTED_LOCAL_EPOCHS is not None:
                # Reported only: a failure here must never stop the scores being written.
                try:
                    result["local_epochs"] = local_epochs(Path(sim["path"]))
                except Exception as exc:  # noqa: BLE001
                    result["local_epochs"] = {"per_site": {}, "matches": False, "error": f"{type(exc).__name__}: {exc}"}
            candidates.append(result)

        def passed(result: dict) -> int:
            custom = int(bool((result.get("custom_aggregator") or {}).get("server_configs")))
            selection = "key_metric" in result and selection_passes(result["key_metric"], EXPECTED_KEY_METRIC)
            return custom + int(selection)

        graded = max(candidates, key=passed, default=None)
        if CUSTOM_AGGREGATOR:
            custom = (graded or {}).get("custom_aggregator") or {"classes": classes, "server_configs": []}
            scores["custom_aggregator"] = int(bool(custom["server_configs"]))
            expected["custom_aggregator"] = True
        if EXPECTED_KEY_METRIC is not None:
            selection = (graded or {}).get("key_metric") or {"server_config": None, "key_metrics": None}
            scores["key_metric"] = int(selection_passes(selection, EXPECTED_KEY_METRIC))
            expected["key_metric"] = EXPECTED_KEY_METRIC
        if EXPECTED_LOCAL_EPOCHS is not None:
            # Reported, not scored: reading the configuration cannot fully reproduce
            # how NVFLARE resolves the epochs a client trains with.
            epochs = (graded or {}).get("local_epochs") or {"per_site": {}, "matches": False}
            expected["local_epochs"] = EXPECTED_LOCAL_EPOCHS
    scores["reward"] = int(all(v for k, v in scores.items() if k != "source_unmodified" or REQUIRE_SOURCE_UNMODIFIED))

    # Graded parts (docs/design.md, "Graded scores"); reward.json keeps pass/fail.
    completed = [s for s in simulations if s["completed"]]
    sim_path = (graded or {}).get("simulation") or (completed[0]["path"] if completed else None)
    gates = {k: scores[k] for k in ("job_generated", "simulation_completed", "input_data_unchanged")}
    if CUSTOM_AGGREGATOR:
        gates["custom_aggregator"] = scores["custom_aggregator"]
    if MODEL_QUALITY == "none":
        parts = {"training_completed": {"score": scores["simulation_completed"], "weight": 1.0}}
        if EXPECTED_KEY_METRIC is not None:
            # No graded part measures selection here, so the task's explicit
            # selection requirement (e.g. key_metric = "": selection disabled) is a gate.
            gates["key_metric"] = scores["key_metric"]
        quality = None
    else:
        quality = model_quality(Path(sim_path) if sim_path and all(gates.values()) else None)
        parts = {"model_quality": {"score": quality["score"], "weight": 0.7, "reason": quality.get("reason", "")}}
        if EXPECTED_KEY_METRIC is not None:
            parts["best_model_selection"] = {"score": scores["key_metric"], "weight": 0.3}
        else:
            parts["best_model_selection"] = {"applies": False, "weight": 0.3, "reason": "task sets no key_metric"}
    graded_parts = {
        "gates": gates,
        "parts": parts,
        "source_edits": source_edits(delta),
        "layout": {
            "score": round(max(0, len(CONVENTION_FILES) - len(conventions["missing"])) / len(CONVENTION_FILES), 3),
            "reason": "missing " + ", ".join(conventions["missing"]) if conventions["missing"] else "",
        },
        "model_quality": quality,
    }

    checks = {
        "scores": scores,
        "job_files": job_files,
        "file_conventions": conventions,
        "setup_outputs": setup,
        "workspace_delta": delta,
        "simulations": simulations,
        "expected": expected,
        "graded": graded_parts,
    }
    if graded is not None:
        checks["graded_simulation"] = graded["simulation"]
    if CUSTOM_AGGREGATOR:
        checks["custom_aggregator"] = custom
    if EXPECTED_KEY_METRIC is not None:
        checks["key_metric"] = selection
    if EXPECTED_LOCAL_EPOCHS is not None:
        checks["local_epochs"] = epochs
    copy_evidence(delta, simulations, setup)
    (OUT / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    (OUT / "reward.json").write_text(json.dumps(scores) + "\n")
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
