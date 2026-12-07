"""One writer per run folder: everything that writes a run's RUN/bench/ holds
the run's lock, so a rebuild, diagnostics, and the copied report tools never
interleave.

Write discipline (enforced, not only documented):

- run_lock(): the lock; the holding thread is recorded so writers can check it.
- assert_may_write(path): a write inside a run's RUN/bench/ by a thread that
  does not hold that run's lock fails (UnlockedWrite) instead of racing. The
  shared writers call it (the JSON writer, report rendering and replay, RCA
  output), so a copied command that forgets the lock fails loudly.
- refuse_managed_destination(path): a NEW result tree (a scenario or pair
  result root) is never created inside a run's RUN/bench/, lock or not.
- write_report_file / report_append_path: generated report files are always
  regular files; a link planted at their name is never written through, so a
  fixed filename cannot reach another run.

Names are matched ignoring case and, for existing entries, by filesystem
identity, so an alias on a case-insensitive filesystem (BENCH, an uppercase lock
file name) is recognized, including before the entry exists.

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
import threading
from contextlib import contextmanager
from pathlib import Path

LOCK_FILE = ".skill-uplift.lock"
_holding = threading.local()  # identities (device, inode) of the run folders whose lock this thread holds
RUN_MARKER = "task_input.json"  # a skill-uplift run folder: written when its task is generated


def _run_identity(run_dir: Path) -> tuple[int, int]:
    """A run folder's filesystem identity: every spelling of it (run/ and RUN/ on a
    case-insensitive filesystem, a link to it) is the same run for the lock."""
    info = os.stat(run_dir)
    return info.st_dev, info.st_ino


@contextmanager
def run_lock(run_dir: Path, purpose: str):
    key = str(Path(run_dir).resolve())
    # A run inside another run's bench/ would be deleted by that run's rebuild,
    # which holds only the outer lock: refuse it before any work starts.
    enclosing = managed_run_dirs(Path(key))
    if enclosing:
        raise SystemExit(
            f"{key} is inside the full report {enclosing[0] / 'bench'}, which a rebuild replaces; "
            "move the run out first."
        )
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
        held = _held_runs()
        identity = _run_identity(key)
        held.add(identity)
        try:
            yield
        finally:
            held.discard(identity)
            os.ftruncate(fd, 0)
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _same_entry(a: Path, b: Path) -> bool:
    """Whether two names are the same filesystem entry (not following a final link):
    on a case-insensitive filesystem, BENCH and bench are one folder."""
    try:
        first, second = os.lstat(a), os.lstat(b)
    except OSError:
        return False
    return (first.st_dev, first.st_ino) == (second.st_dev, second.st_ino)


def _is_named(path: Path, name: str) -> bool:
    """Whether path is name or an alias of it. Spellings that differ only in case
    always match, even before the entry exists (on a case-insensitive filesystem,
    creating BENCH/ creates the run's bench/); an existing entry also matches by
    identity. On a case-sensitive filesystem this only over-protects a folder
    named BENCH next to a run's task_input.json."""
    return path.name.casefold() == name.casefold() or _same_entry(path, path.parent / name)


def managed_run_dirs(path: Path) -> list[Path]:
    """Every run whose full report folder RUN/bench/ the path can write into
    (recognized by the run layout: a folder named bench, or an alias of it,
    whose parent holds the run's task_input.json, written when the task is generated).

    When the leaf is a link, a write can land in two places: os.replace (the
    atomic writer) replaces the link entry in its own folder, while a plain
    write follows it to the target. Both runs are returned, so writers lock
    and check all of them instead of guessing which one the operation reaches."""
    path = Path(path)
    runs: list[Path] = []
    for candidate in (path.parent.resolve() / path.name, path.resolve()):
        for folder in (candidate, *candidate.parents):
            if (folder.parent / RUN_MARKER).is_file() and _is_named(folder, "bench"):
                if not any(_same_entry(folder.parent, run) for run in runs):
                    runs.append(folder.parent)
                break
    return runs


def managed_run_dir(path: Path) -> Path | None:
    """The first run a path can write into (see managed_run_dirs), or None."""
    runs = managed_run_dirs(path)
    return runs[0] if runs else None


@contextmanager
def report_lock(path: Path, purpose: str):
    """The run lock when the path is in a run's RUN/bench/; nothing otherwise
    (a plain agent-skills-bench result root has no run folder to lock)."""
    with command_lock([Path(path)], purpose):
        yield


def refuse_managed_destination(path: Path, what: str) -> None:
    """Stop before writing a new result tree into a run's RUN/bench/ (managed by skill-uplift)."""
    run = managed_run_dir(path)
    if run is not None:
        raise SystemExit(f"{what} must not be inside {run / 'bench'}: that full report is managed by skill-uplift")


def _held_runs() -> set:
    # Per thread and per process: a child forked while a lock is held inherits the
    # parent's thread-local state, so ownership recorded under another pid is
    # discarded and the child must take the lock itself.
    if getattr(_holding, "pid", None) != os.getpid():
        _holding.runs, _holding.pid = set(), os.getpid()
    return _holding.runs


class UnlockedWrite(RuntimeError):
    """A write into a run's RUN/bench/ without holding that run's lock."""


def refuse_lock_file(path: Path) -> None:
    """No writer may replace a lock file: a replacement inode would let the next
    writer lock a different file while the holder still holds the original."""
    path = Path(path)
    for candidate in (path, path.parent.resolve() / path.name, path.resolve()):
        if _is_named(candidate, LOCK_FILE):
            raise UnlockedWrite(f"Refusing to write {path}: {LOCK_FILE} is reserved for the run lock")


def replacement_temp(path: Path, new_mode: int = 0o666) -> tuple[int, Path]:
    """An exclusively created temp file next to path, for an atomic replace.

    For a new path the OS applies the process umask to new_mode (the umask is
    never read or changed, which would affect other threads). When path is an
    existing regular file, the temp file is created owner-only (0600), given
    the file's group (or setup fails, leaving the report as it was), and only then given the file's mode, so
    it is never more open than the report it replaces, even briefly: a
    descriptor opened in a wider window would keep its access. O_EXCL|O_NOFOLLOW:
    a planted file or link at the temp name is never opened. If setup fails,
    the descriptor is closed and the temp file removed."""
    import secrets

    path = Path(path)
    tmp = path.parent / f".{path.name}.{secrets.token_hex(8)}.tmp"
    existing = path.stat() if path.is_file() and not path.is_symlink() else None
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600 if existing else new_mode)
    try:
        if existing is not None:
            if os.fstat(fd).st_gid != existing.st_gid:
                try:
                    os.fchown(fd, -1, existing.st_gid)
                except OSError as error:
                    # Publishing under another group would hand the report's group access to
                    # that group: keep the old report instead.
                    raise PermissionError(
                        f"Cannot refresh {path}: its group (gid {existing.st_gid}) cannot be kept ({error})"
                    ) from error
            os.fchmod(fd, existing.st_mode & 0o7777)  # after fchown, which may clear set-id bits
    except BaseException:
        os.close(fd)
        tmp.unlink(missing_ok=True)
        raise
    return fd, tmp


def assert_may_write(path: Path) -> None:
    """Fail unless the current thread holds the lock of the run whose RUN/bench/
    contains the path (paths outside any run's report are not restricted), and
    never for a lock file."""
    refuse_lock_file(path)
    for run in managed_run_dirs(path):
        if _run_identity(run) not in _held_runs():
            raise UnlockedWrite(
                f"Refusing to write {path} without the run lock of {run}: hold skill_uplift.runlock.run_lock "
                "(bin/run.sh, skill_uplift report, and bin/diagnose.sh do)"
            )


@contextmanager
def command_lock(values, purpose: str):
    """For a copied standalone command: hold the lock of every run whose
    RUN/bench/ any of its path arguments points into (each run once, however it
    is spelled). Only
    Path values count (argparse type=Path), never subcommands or other strings."""
    from contextlib import ExitStack

    runs = {}
    for value in values:
        if isinstance(value, Path):
            for run in managed_run_dirs(value):
                runs.setdefault(_run_identity(run), run)
    with ExitStack() as stack:
        for identity in sorted(runs):
            stack.enter_context(run_lock(runs[identity], purpose))
        yield


def _unlink_link(path: Path) -> None:
    if path.is_symlink():
        path.unlink()


def write_report_file(path: Path, text: str) -> None:
    """Write a generated report file: lock-checked for every run the path can
    reach, never written through a link, and replaced atomically (os.replace
    swaps a link at the name for the new file only once it is complete) from a
    temp file created exclusively in the same folder (an existing file keeps its
    mode and group; a new one follows the umask)."""
    path = Path(path)
    assert_may_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = replacement_temp(path)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def report_append_path(path: Path) -> Path:
    """A log file to append to: lock-checked, and a link at the name removed."""
    path = Path(path)
    assert_may_write(path)
    _unlink_link(path)
    return path
