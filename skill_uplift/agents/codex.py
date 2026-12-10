"""Harbor's Codex agent with the host Codex setup agent-skills-bench uses.

agent-skills-bench mounts these files from the host Codex home
(config/agents/codex.yaml): auth.json, config.toml, and, when present, the
signed ChatGPT workspace policy caches that workspace-managed accounts need
before the first turn. Harbor already uploads auth.json (CODEX_AUTH_JSON_PATH)
and accepts config.toml as its base config (the ``config`` kwarg, set by
bin/run.sh). This subclass adds the two cache files.

Use with: harbor run -a skill_uplift.agents.codex:Codex (PYTHONPATH=<repo root>).
"""

from __future__ import annotations

import os
import shlex
from pathlib import Path

from harbor.agents.installed.codex import Codex as HarborCodex

POLICY_CACHE_FILES = ("cloud-config-bundle-cache.json", "cloud-requirements-cache.json")


class Codex(HarborCodex):
    # Setup installs nodejs, npm and the Codex CLI in every trial container.
    # Harbor's 360s default is too tight when several trials install at once.
    DEFAULT_SETUP_TIMEOUT_SEC = 900.0

    async def run(self, instruction, environment, context):
        host_home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
        caches = [host_home / name for name in POLICY_CACHE_FILES if (host_home / name).is_file()]
        if caches:
            remote_home = self._REMOTE_CODEX_HOME.as_posix()
            await self.exec_as_root(environment, command=f"mkdir -p {shlex.quote(remote_home)}")
            for path in caches:
                await environment.upload_file(path, f"{remote_home}/{path.name}")
        return await super().run(instruction, environment, context)
