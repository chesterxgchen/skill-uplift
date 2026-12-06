"""Verifier for NVFLARE tasks.

Scores the run and snapshots evidence for the skill-uplift report:

- source_unmodified: every file present before the agent ran is unchanged.
- job_generated: the agent created an NVFLARE job definition (job.py).
- simulation_completed: a simulation workspace with server and site-1..site-N
  finished FedAvg with at least the expected number of rounds started.

N and the round count come from /tests/task_checks.json, written from the task
input's [checks] table (defaults: 2 sites, 2 rounds).

The skills let the agent choose any runtime directory, so the simulation is
found by searching for its layout rather than at a fixed path. Evidence is
copied to /logs/verifier/evidence/, which Harbor collects with the trial.
"""

import hashlib
import json
import os
import re
import shutil
from pathlib import Path

_CONFIG_PATH = Path("/tests/task_checks.json")
_CONFIG = json.loads(_CONFIG_PATH.read_text()) if _CONFIG_PATH.is_file() else {}
EXPECTED_SITES = tuple(f"site-{i}" for i in range(1, int(_CONFIG.get("sites", 2)) + 1))
EXPECTED_ROUNDS = int(_CONFIG.get("rounds", 2))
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


def summarize_simulation(sim_root: Path) -> dict:
    server_logs = sorted((sim_root / "server").rglob("log*.txt"))
    text = "\n".join(p.read_text(errors="replace") for p in server_logs)
    rounds = sorted({int(n) for n in re.findall(r"Round (\d+) started\.", text)})
    return {
        "path": str(sim_root),
        "server_logs": [str(p) for p in server_logs],
        "rounds_started": rounds,
        "finished_fedavg": "Finished FedAvg." in text,
        "server_errors": len(re.findall(r"\bERROR\b|Traceback", text)),
        "completed": "Finished FedAvg." in text and len(rounds) >= EXPECTED_ROUNDS,
    }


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
                copy(path, EVIDENCE / f"simulation-{index}" / path.relative_to(sim_root))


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
    scores["reward"] = int(all(scores.values()))

    checks = {
        "scores": scores,
        "job_files": job_files,
        "workspace_delta": delta,
        "simulations": simulations,
        "expected": {"sites": list(EXPECTED_SITES), "rounds": EXPECTED_ROUNDS},
    }
    copy_evidence(delta, simulations)
    (OUT / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    (OUT / "reward.json").write_text(json.dumps(scores) + "\n")
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
