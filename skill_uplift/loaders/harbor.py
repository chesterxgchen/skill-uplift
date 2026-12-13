"""Load Harbor job output into per-trial evidence records.

A run folder written by bin/run.sh holds two Harbor jobs, ``baseline`` and
``with_skills``. Each trial folder has ``result.json`` (timing, tokens, rewards,
exceptions), ``agent/`` logs, and the verifier's ``checks.json`` and
``evidence/``. This module is the only place that knows Harbor's layout; the
report reads the records it returns.
"""

from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ARMS = ("baseline", "with_skills")


def rewards_valid(result: dict) -> bool:
    """Harbor's reward_valid for a trial result; older results without the
    field are valid when the verifier wrote scores."""
    if result.get("reward_valid") is None:
        return bool((result.get("verifier_result") or {}).get("rewards"))
    return bool(result["reward_valid"])


MAX_JSON_BYTES = 20_000_000


def read_bytes_no_follow(path: Path, limit: int) -> bytes | None:
    """Read a regular file of at most `limit` bytes without following a link at
    the leaf, and without blocking on a FIFO or device (opened nonblocking, then
    required to be a regular file). None otherwise. Callers check ancestors."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            return None
        with os.fdopen(fd, "rb") as handle:
            fd = None
            return handle.read(limit + 1)[:limit]
    finally:
        if fd is not None:
            os.close(fd)


def read_json_in(root: Path, rel: str, limit: int = MAX_JSON_BYTES):
    """JSON from root/rel, where the trial can write below root (Harbor mounts
    the verifier folder into its container): no component may be a link, and
    the read is bounded. None when missing, unsafe, or not JSON."""
    path = root
    for part in Path(rel).parts:
        if part in ("..", "") or Path(part).is_absolute():
            return None
        path = path / part
        if path.is_symlink():
            return None
    content = read_bytes_no_follow(path, limit)
    if content is None:
        return None
    try:
        return json.loads(content)
    except (ValueError, UnicodeDecodeError):
        return None


@dataclass(frozen=True)
class TrialEvidence:
    arm: str
    task: str
    trial: str
    agent: str
    agent_version: str | None
    model: str | None
    skills: tuple[str, ...]
    rewards: dict[str, float]
    # Harbor's reward_valid: False when the verifier wrote no scores or an
    # exception's policy invalidates them (e.g. a rate-limited agent). Invalid
    # rewards are kept for inspection but never count as a pass.
    reward_valid: bool
    agent_seconds: float | None
    total_seconds: float | None
    input_tokens: int | None
    cache_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None
    exception: str | None
    checks: dict = field(default_factory=dict)
    trial_dir: Path | None = None

    @property
    def valid_rewards(self) -> dict[str, float]:
        return self.rewards if self.reward_valid else {}

    @property
    def succeeded(self) -> bool:
        return self.exception is None and self.valid_rewards.get("reward", 0) >= 1


def _seconds(span: dict | None) -> float | None:
    if not span or not span.get("started_at") or not span.get("finished_at"):
        return None
    start = datetime.fromisoformat(span["started_at"].replace("Z", "+00:00"))
    end = datetime.fromisoformat(span["finished_at"].replace("Z", "+00:00"))
    return (end - start).total_seconds()


def load_trial(arm: str, trial_dir: Path) -> TrialEvidence:
    result = read_json_in(trial_dir, "result.json")
    if not isinstance(result, dict):
        raise ValueError(f"{trial_dir}/result.json is missing, unsafe, or not a JSON object")
    config = result.get("config") or {}
    agent_cfg = config.get("agent") or {}
    agent_info = result.get("agent_info") or {}
    model_info = agent_info.get("model_info") or {}
    usage = result.get("agent_result") or {}
    verifier = result.get("verifier_result") or {}
    exception = result.get("exception_info")
    checks = read_json_in(trial_dir, "verifier/checks.json")
    return TrialEvidence(
        arm=arm,
        task=result.get("task_name", ""),
        trial=result.get("trial_name", trial_dir.name),
        agent=agent_info.get("name") or agent_cfg.get("name") or "",
        agent_version=agent_info.get("version"),
        model=model_info.get("name") or agent_cfg.get("model_name"),
        skills=tuple(agent_cfg.get("skills") or ()),
        rewards={k: float(v) for k, v in (verifier.get("rewards") or {}).items()},
        reward_valid=rewards_valid(result),
        agent_seconds=_seconds(result.get("agent_execution")),
        total_seconds=_seconds({"started_at": result.get("started_at"), "finished_at": result.get("finished_at")}),
        input_tokens=usage.get("n_input_tokens"),
        cache_tokens=usage.get("n_cache_tokens"),
        output_tokens=usage.get("n_output_tokens"),
        cost_usd=usage.get("cost_usd"),
        exception=(exception or {}).get("exception_type") if isinstance(exception, dict) else exception,
        checks=checks if isinstance(checks, dict) else {},
        trial_dir=trial_dir,
    )


def load_run(run_dir: Path) -> list[TrialEvidence]:
    """All trials from both arms of a run folder."""
    trials = []
    for arm in ARMS:
        job_dir = run_dir / arm
        if job_dir.is_symlink() or not job_dir.is_dir():
            continue
        for trial_dir in sorted(p for p in job_dir.iterdir() if not p.is_symlink() and p.is_dir()):
            if (trial_dir / "result.json").is_file() and not (trial_dir / "result.json").is_symlink():
                trials.append(load_trial(arm, trial_dir))
    return trials
