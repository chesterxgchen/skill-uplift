"""One writer per run folder: a report rebuild and agent-driven diagnostics
both write RUN/bench/, so they never run at the same time.

A rebuild replaces bench/ (and clears diagnostics); diagnostics read a snapshot
of it and write results back. Interleaved, a rebuild could delete results while
an investigator is reading the old evidence, and the worker could then attach a
verdict about the old evidence to the new report. The lock is an advisory
flock on .skill-uplift.lock in the folder that holds bench/ (the run folder);
a second writer stops at once with a message naming the first, rather than
waiting for minutes of agent calls. It is not re-entrant: a holder that needs
to rebuild the report calls the unlocked builder itself.
"""

from __future__ import annotations

import fcntl
import os
from contextlib import contextmanager
from pathlib import Path

LOCK_FILE = ".skill-uplift.lock"
RUN_MARKER = "task_input.json"  # a skill-uplift run folder: written when its task is generated


@contextmanager
def run_lock(run_dir: Path, purpose: str):
    key = str(Path(run_dir).resolve())
    path = Path(key) / LOCK_FILE
    # O_NOFOLLOW: a link planted at the lock path is refused, never followed.
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder = os.pread(fd, 512, 0).decode(errors="replace").strip() or "another skill-uplift process"
            raise SystemExit(f"{key} is busy ({holder}); wait for it to finish, then retry.") from None
        os.ftruncate(fd, 0)
        os.pwrite(fd, f"{purpose}, pid {os.getpid()}".encode(), 0)
        try:
            yield
        finally:
            os.ftruncate(fd, 0)
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def managed_run_dir(path: Path) -> Path | None:
    """The run folder when the path is, or is inside, a run's full report
    folder RUN/bench/ (recognized by the run layout: a folder named bench whose
    parent holds the run's task_input.json, written when the task is generated,
    before any report exists)."""
    resolved = Path(path).resolve()
    for folder in (resolved, *resolved.parents):
        if folder.name == "bench" and (folder.parent / RUN_MARKER).is_file():
            return folder.parent
    return None


@contextmanager
def report_lock(path: Path, purpose: str):
    """The run lock when the path is in a run's RUN/bench/; nothing otherwise
    (a plain agent-skills-bench result root has no run folder to lock)."""
    run = managed_run_dir(path)
    if run is None:
        yield
        return
    with run_lock(run, purpose):
        yield


def refuse_managed_destination(path: Path, what: str) -> None:
    """Stop before writing a new result tree into a run's RUN/bench/ (managed by skill-uplift)."""
    run = managed_run_dir(path)
    if run is not None:
        raise SystemExit(f"{what} must not be inside {run / 'bench'}: that full report is managed by skill-uplift")
