"""Load an optional host-managed OAuth token immediately before launching Claude."""

from __future__ import annotations

import os
import re
import stat
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

TOKEN_FILE = "CLAUDE_CODE_OAUTH_TOKEN_FILE"
TOKEN = "CLAUDE_CODE_OAUTH_TOKEN"


class CredentialError(ValueError):
    """Fixed diagnostic that may be shown in a failed run."""


def credential_files(paths: Iterable[Path]) -> Iterator[Path]:
    """Find the configured token and its aliases even when an API key takes priority."""
    configured = os.environ.get(TOKEN_FILE)
    if not configured:
        return
    token = Path(configured).resolve()
    for path in paths:
        # Match the path across replacements and the file identity for case aliases and hard links.
        try:
            if path.resolve() == token or path.samefile(token):
                yield path
        except FileNotFoundError:
            # A dangling project link or an unused, missing token has no file identity.
            continue


def read_token(path: str) -> str:
    if not os.path.isabs(path):
        raise CredentialError(f"{TOKEN_FILE} must be an absolute path")

    def opener(name, flags):
        return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

    try:
        with open(path, "rb", opener=opener) as stream:
            info = os.fstat(stream.fileno())
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.getuid()
                or info.st_mode & 0o077
                or info.st_nlink != 1
            ):
                raise CredentialError(
                    f"{TOKEN_FILE} must be a private regular file with one link owned by the current user"
                )
            token = stream.read(32770).removesuffix(b"\n")
    except OSError:
        raise CredentialError(
            f"Cannot open {TOKEN_FILE}. Check the file and its permissions."
        ) from None
    if len(token) > 32768 or not re.fullmatch(rb"[A-Za-z0-9._~+/-]+=*", token):
        raise CredentialError(f"{TOKEN_FILE} must contain one OAuth token")
    return token.decode("ascii")


def apply_token_file(env: dict[str, str]) -> str | None:
    """Prepare a child environment and return the selected token for output redaction."""
    path = env.pop(TOKEN_FILE, None)
    if not path:
        return None
    env.pop(TOKEN, None)
    if env.get("ANTHROPIC_API_KEY"):
        env.pop("ANTHROPIC_AUTH_TOKEN", None)
        return None
    if env.get("ANTHROPIC_AUTH_TOKEN"):
        return None
    env[TOKEN] = read_token(path)
    return env[TOKEN]


if __name__ == "__main__":
    # Validate before preparing a job. Never print a token to the shell.
    child = os.environ.copy()
    try:
        apply_token_file(child)
    except CredentialError as exc:
        sys.exit(str(exc))
