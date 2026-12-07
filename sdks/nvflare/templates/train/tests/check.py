"""Verifier for NVFLARE tasks.

Scores the run and snapshots evidence for the skill-uplift report:

- source_unmodified: every file present before the agent ran is unchanged.
- job_generated: the agent created an NVFLARE job definition (job.py).
- simulation_completed: a simulation workspace with server and site-1..site-N
  where one FedAvg attempt started the expected number of rounds and finished
  (attempts appended to the same log are scored separately).

- custom_aggregator (only with custom_aggregator = true): the agent wrote a
  class deriving from an NVFLARE aggregator (a base whose name contains
  "Aggregator"), and a workflow in the server configuration binds it as its
  aggregator (an aggregator-named argument, resolved through component ids),
  matched as module.Class.
- local_epochs (only with local_epochs = E): every site's client in the
  completed simulation was configured for E local epochs per round (script
  arguments, read as a command line where the last --epochs wins, or
  epoch-named settings in its client configuration; if none are set there,
  the epoch counts in the agent's own code).

custom_aggregator and local_epochs are graded on one completed simulation
that passes both (else the one passing more), never combined across runs.

N, the round count, custom_aggregator, and local_epochs come from /tests/task_checks.json,
written from the task input's [checks] table (defaults: 2 sites, 2 rounds).

The skills let the agent choose any runtime directory, so the simulation is
found by searching for its layout rather than at a fixed path. Evidence is
copied to /logs/verifier/evidence/, which Harbor collects with the trial.
"""

import ast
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
WORKSPACE = Path("/workspace")
BASELINE = Path("/opt/task/baseline_manifest.json")
OUT = Path("/logs/verifier")
EVIDENCE = OUT / "evidence"
SEARCH_ROOTS = (Path("/tmp"), WORKSPACE, Path("/root"), Path("/home"))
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
            current = {"rounds": set(), "finished": False, "errors": 0}
            attempts.append(current)
        if round_match:
            current["rounds"].add(int(round_match.group(1)))
        if "Finished FedAvg." in line:
            current["finished"] = True
        if re.search(r"\bERROR\b|Traceback", line):
            current["errors"] += 1
    return [
        {
            "rounds_started": sorted(a["rounds"]),
            "finished_fedavg": a["finished"],
            "errors": a["errors"],
            "completed": a["finished"] and len(a["rounds"]) >= EXPECTED_ROUNDS,
        }
        for a in attempts
        if a["rounds"] or a["finished"]
    ]


def summarize_simulation(sim_root: Path) -> dict:
    """A simulation is complete only when ONE attempt in one server log started
    the expected rounds and finished FedAvg."""
    server_logs = sorted((sim_root / "server").rglob("log*.txt"))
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


def server_configs_naming(sim_root: Path, classes: list[str]) -> list[str]:
    """Server configuration files of a simulation whose workflow uses one of the classes."""
    found = []
    for path in sorted((sim_root / "server").rglob("config_fed_server.json")):
        try:
            config = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(config, dict) and workflow_uses(config, classes):
            found.append(str(path))
    return found


_EPOCH_KEYS = {"epochs", "epoch", "local_epochs", "num_epochs", "num_train_epochs", "max_epochs", "epochs_per_round"}
_EPOCH_FLAG = re.compile(r"--(?:local[_-]?epochs?|num[_-]?(?:train[_-]?)?epochs|max[_-]?epochs|epochs?)")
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


def _epoch_values_in_code(delta: dict) -> list[float]:
    """Epoch counts the agent wrote in its own Python: assignments and keyword
    arguments named like epochs, and --epochs flags in command-line strings or
    argument lists (read as command lines)."""
    found = []
    for rel in delta["created"] + delta["modified"]:
        if not rel.endswith(".py"):
            continue
        try:
            tree = ast.parse((WORKSPACE / rel).read_text(errors="replace"))
        except (OSError, SyntaxError, ValueError):
            continue
        in_lists = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.List, ast.Tuple)):
                items = [e.value for e in node.elts if isinstance(e, ast.Constant)]
                in_lists.update(id(e) for e in node.elts)
                argv = epochs_from_argv(items)
                found += [argv] if argv is not None else []
        for node in ast.walk(tree):
            pairs = []
            if isinstance(node, ast.Assign):
                pairs = [(t.id, node.value) for t in node.targets if isinstance(t, ast.Name)]
            elif isinstance(node, ast.keyword) and node.arg:
                pairs = [(node.arg, node.value)]
            for name, value in pairs:
                if name.lower() in _EPOCH_KEYS and isinstance(value, ast.Constant) and isinstance(value.value, (int, float)):
                    found.append(float(value.value))
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in in_lists:
                argv = epochs_from_argv(_command_line(node.value))
                found += [argv] if argv is not None else []
    return found


def local_epochs(sim_root: Path, delta: dict) -> dict:
    """The local epoch count each site's client was configured with.

    Read from each expected site's client configuration in the simulation
    (script arguments or epoch-named settings). When a site's configuration
    sets none, the counts written in the agent's own code are used instead.
    """
    per_site = {}
    for site in EXPECTED_SITES:
        values = []
        for path in sorted((sim_root / site).rglob("config_fed_client.json")):
            try:
                values += _epoch_values_in_config(json.loads(path.read_text()))
            except (OSError, ValueError):
                continue
        per_site[site] = sorted(set(values))
    source = "client configuration"
    if not any(per_site.values()):
        code = sorted(set(_epoch_values_in_code(delta)))
        per_site = {site: code for site in EXPECTED_SITES}
        source = "agent code"
    ok = all(values and all(v == EXPECTED_LOCAL_EPOCHS for v in values) for values in per_site.values())
    return {"per_site": per_site, "source": source, "matches": ok}


def copy_evidence(delta: dict, simulations: list[dict]) -> None:
    budget = MAX_TOTAL_BYTES

    def copy(src: Path, dst: Path) -> None:
        nonlocal budget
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


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    delta = workspace_delta()
    simulations = find_simulations()
    job_files = [rel for rel in delta["created"] if Path(rel).name == "job.py"]

    scores = {
        "source_unmodified": int(not delta["modified"] and not delta["deleted"]),
        "job_generated": int(bool(job_files)),
        "simulation_completed": int(any(sim["completed"] for sim in simulations)),
    }
    expected = {"sites": list(EXPECTED_SITES), "rounds": EXPECTED_ROUNDS}
    classes = aggregator_classes(delta) if CUSTOM_AGGREGATOR else []
    graded = None
    if CUSTOM_AGGREGATOR or EXPECTED_LOCAL_EPOCHS is not None:
        # Every enabled check is graded on ONE completed simulation: the first
        # that passes them all, else the one that passes the most.
        candidates = []
        for sim in (s for s in simulations if s["completed"]):
            result = {"simulation": sim["path"]}
            if CUSTOM_AGGREGATOR:
                used_in = server_configs_naming(Path(sim["path"]), classes) if classes else []
                result["custom_aggregator"] = {"classes": classes, "server_configs": used_in}
            if EXPECTED_LOCAL_EPOCHS is not None:
                result["local_epochs"] = local_epochs(Path(sim["path"]), delta)
            candidates.append(result)

        def passed(result: dict) -> int:
            return int(bool((result.get("custom_aggregator") or {}).get("server_configs"))) + int(
                bool((result.get("local_epochs") or {}).get("matches"))
            )

        graded = max(candidates, key=passed, default=None)
        if CUSTOM_AGGREGATOR:
            custom = (graded or {}).get("custom_aggregator") or {"classes": classes, "server_configs": []}
            scores["custom_aggregator"] = int(bool(custom["server_configs"]))
            expected["custom_aggregator"] = True
        if EXPECTED_LOCAL_EPOCHS is not None:
            epochs = (graded or {}).get("local_epochs") or {"per_site": {}, "matches": False}
            scores["local_epochs"] = int(epochs["matches"])
            expected["local_epochs"] = EXPECTED_LOCAL_EPOCHS
    scores["reward"] = int(all(scores.values()))

    checks = {
        "scores": scores,
        "job_files": job_files,
        "workspace_delta": delta,
        "simulations": simulations,
        "expected": expected,
    }
    if graded is not None:
        checks["graded_simulation"] = graded["simulation"]
    if CUSTOM_AGGREGATOR:
        checks["custom_aggregator"] = custom
    if EXPECTED_LOCAL_EPOCHS is not None:
        checks["local_epochs"] = epochs
    copy_evidence(delta, simulations)
    (OUT / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    (OUT / "reward.json").write_text(json.dumps(scores) + "\n")
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
