"""Progress of a sweep's runs, per trial, from the files Harbor writes as it goes.

Usage: python3 -m skill_uplift.progress JOBS_DIR RUN [RUN ...] --attempts N

Standard library only, so the sweep can call it every interval without uv.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

ARMS = (("baseline", "baseline"), ("with_skills", "with skills"))


def _clock(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


# Harbor logs each command it runs; these are the agents' task commands.
_AGENT_STARTED = re.compile(r"^Running command: .*(\bclaude\b.*--print|\bcodex exec\b)", re.M)


def _read(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def trial_phase(trial: Path) -> str:
    """Where a trial is, judged by the files Harbor has written so far."""
    result = trial / "result.json"
    if result.is_file():
        try:
            data = json.loads(result.read_text())
        except (OSError, ValueError):
            return "finishing"
        exception = (data.get("exception_info") or {}).get("exception_type")
        if exception:
            return f"failed: {exception}"
        reward = ((data.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        return f"finished, reward {reward:g}" if isinstance(reward, (int, float)) else "finished"
    verifier = trial / "verifier"
    if verifier.is_dir() and any(verifier.iterdir()):
        return "verifying"
    agent = trial / "agent"
    if agent.is_dir() and any(p.name != "setup" for p in agent.iterdir()):
        return "running agent"
    # Some agents (Claude Code) write their log only at the end: the agent's own
    # command in Harbor's trial log marks that setup is over.
    if _AGENT_STARTED.search(_read(trial / "trial.log")):
        return "running agent"
    if (agent / "setup").is_dir():
        return "installing agent"
    return "starting environment"


def describe(run_dir: Path, attempts: int, now: float | None = None) -> list[str]:
    now = now or time.time()
    name = run_dir.name
    task = name.split("-", 1)[1].rsplit("-", 2)[0] if "-" in name else name
    if (run_dir / "report.md").is_file():
        return [f"{task}: done (report.md written)"]
    arms = [(key, label) for key, label in ARMS if (run_dir / key).is_dir()]
    if not arms:
        return [f"{task}: generating the task and building the image"]
    key, label = arms[-1]
    step = "2/2" if key == "with_skills" else "1/2"
    trials = sorted((p for p in (run_dir / key).iterdir() if p.is_dir() and "__" in p.name), key=lambda p: p.name)
    finished = sum(1 for t in trials if (t / "result.json").is_file())
    lines = [f"{task}: arm {step} ({label}), {finished}/{attempts} trials finished"]
    for t in trials:
        started = t.stat().st_birthtime if hasattr(t.stat(), "st_birthtime") else t.stat().st_ctime
        end = (t / "result.json").stat().st_mtime if (t / "result.json").is_file() else now
        lines.append(f"    {t.name.split('__')[-1]:<10} {_clock(end - started):>6}  {trial_phase(t)}")
    if len(trials) < attempts:
        lines.append(f"    ({attempts - len(trials)} waiting to start)")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("jobs_dir", type=Path)
    parser.add_argument("runs", nargs="*")
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--elapsed", default="", help="time since the sweep started, shown in the header")
    args = parser.parse_args()
    out = []
    for run in args.runs:
        run_dir = args.jobs_dir / run
        if (run_dir / "sdk.lock.json").is_file():
            out += describe(run_dir, args.attempts)
    if out:
        print(f"[{time.strftime('%H:%M')}] progress" + (f", elapsed {args.elapsed}" if args.elapsed else ""))
        print("\n".join(f"  {line}" for line in out))


if __name__ == "__main__":
    main()
