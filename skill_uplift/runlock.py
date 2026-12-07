"""One writer per run folder: a report rebuild and agent-driven diagnostics
both write RUN/bench/, so they never run at the same time.

A rebuild replaces bench/ (and clears diagnostics); diagnostics read a snapshot
of it and write results back. Interleaved, a rebuild could delete results while
an investigator is reading the old evidence, and the worker could then attach a
verdict about the old evidence to the new report. The lock is an advisory
flock on RUN/.skill-uplift.lock; a second writer stops at once with a message
naming the first, rather than waiting for minutes of agent calls.
"""

from __future__ import annotations

import fcntl
import os
from contextlib import contextmanager
from pathlib import Path

LOCK_FILE = ".skill-uplift.lock"
_held: set[str] = set()  # re-entrant within one process (diagnose may build the report first)


@contextmanager
def run_lock(run_dir: Path, purpose: str):
    key = str(Path(run_dir).resolve())
    if key in _held:
        yield
        return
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
        _held.add(key)
        try:
            yield
        finally:
            _held.discard(key)
            os.ftruncate(fd, 0)
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
