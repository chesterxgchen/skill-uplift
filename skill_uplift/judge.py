# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""One judge for the blind code review and the suggested fixes (docs/design.md, "One judge").

By default (`auto`) the run's own agent judges it, with the run's model, so
the judge needs no provider beyond the one the run already used (Claude is not
available in every region). A named judge (`claude`, `codex`) grades every run
the same, whatever agent is under test, for comparisons across agents. The judge reads untrusted
code and transcripts, so it runs without tools: Claude with no tools, MCP
servers, host settings or saved session, from an empty folder; Codex in the
diagnostics investigator container with every tool turned off (NO_TOOLS), so
it cannot read the copy of the sign-in it gets, and with the same credentials
and endpoint as a `--agent codex` run: a copy of the sign-in
(CODEX_AUTH_JSON_PATH, else ~/.codex/auth.json) when there is one, else
OPENAI_API_KEY; OPENAI_BASE_URL and only the provider settings of config.toml.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
from pathlib import Path

from skill_uplift.claude_auth import CredentialError, apply_token_file

JUDGES = ("claude", "codex")
CHOICES = ("auto", *JUDGES)
DEFAULT_JUDGE = "auto"
# The model is part of the scoring version; None: the judge CLI's own default.
DEFAULT_MODELS = {"claude": "claude-opus-5-5", "codex": None}
TIMEOUT = 1800
# Codex settings that remove every tool: commands, code mode, images, web.
NO_TOOLS = (
    "features.shell_tool=false", "features.unified_exec=false", "features.code_mode_host=false",
    "features.multi_agent=false", "features.multi_agent_v2=false", "features.sleep_tool=false",
    "features.apps=false", "features.plugins=false", "features.remote_plugin=false", "features.hooks=false",
    "features.skill_mcp_dependency_install=false", "tools.view_image=false", "web_search=disabled",
    "mcp_servers={}",
)


class JudgeError(RuntimeError):
    """The judge could not answer (missing credentials, CLI or container failure)."""


def run_agent(run_dir: Path) -> tuple[str | None, str | None]:
    """The agent under test and its model, from the run's Harbor job config
    (e.g. skill_uplift.agents.codex:Codex, openai/gpt-6.2-sol -> codex, gpt-6.2-sol)."""
    import json

    for arm in ("with_skills", "baseline"):
        path = Path(run_dir) / arm / "config.json"
        if path.is_symlink() or not path.is_file():
            continue
        try:
            agents = json.loads(path.read_text()).get("agents") or []
        except (OSError, ValueError, AttributeError):
            continue
        for a in agents:
            name = str(a.get("name") or "").lower()
            agent = next((j for j in JUDGES if j in name), None)
            if agent:
                model = str(a.get("model_name") or "").split("/", 1)[-1] or None
                return agent, model
    return None, None


def resolve(judge: str, run_dir: Path, model: str | None = None) -> tuple[str, str | None]:
    """The judge and model to use: `auto` is the run's own agent and model."""
    if judge != "auto":
        return judge, model
    agent, run_model = run_agent(run_dir)
    if agent is None:
        raise JudgeError("no auto judge for this run's agent (not claude or codex); pass --judge claude, codex or none")
    return agent, model or run_model


def model_of(judge: str, model: str | None = None) -> str | None:
    return model or DEFAULT_MODELS[judge]


def describe(judge: str, model: str | None = None) -> dict:
    """What results record about their judge."""
    out = {"agent": judge, "model": model_of(judge, model) or "the CLI's default"}
    return out


def label(judge: str, model: str | None = None) -> str:
    d = describe(judge, model)
    return f"{d['agent']} ({d['model']})"


def claude_command(model: str | None = None) -> list[str]:
    return [
        "claude", "-p", "--model", model_of("claude", model), "--tools", "", "--strict-mcp-config",
        "--setting-sources", "", "--disable-slash-commands", "--no-session-persistence",
    ]


def codex_command(model: str | None = None) -> list[str]:
    """codex exec as diagnostics runs it in the container, with the chosen model."""
    from skill_uplift.analysis.harness.rca import _CONTAINER_EVIDENCE_DIR, _codex_cli_args

    args = _codex_cli_args(_CONTAINER_EVIDENCE_DIR, sandboxed=True)
    # The judge gets everything in its prompt and needs no tools. Without them
    # it cannot run a command or read a file, such as the sign-in in its home.
    args[-1:-1] = [flag for tool in NO_TOOLS for flag in ("-c", tool)]
    chosen = model_of("codex", model)
    if chosen:
        args[-1:-1] = ["-m", chosen]  # before the trailing "-" (prompt on stdin)
    return args


def ask(judge: str, prompt: str, model: str | None = None, timeout: int = TIMEOUT) -> str:
    """The judge's reply to one prompt."""
    if judge not in JUDGES:
        raise JudgeError(f"unknown judge {judge!r}; choose from {', '.join(JUDGES)}")
    with _cleanup_on_sigterm(), tempfile.TemporaryDirectory(prefix="skill-uplift-judge-") as empty:
        if judge == "claude":
            return _ask_claude(prompt, model, timeout, Path(empty))
        return _ask_codex(prompt, model, timeout, Path(empty))


@contextlib.contextmanager
def _cleanup_on_sigterm():
    """SIGTERM exits through the cleanup (the staged sign-in copy), not around it."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def _ask_claude(prompt: str, model: str | None, timeout: int, empty: Path) -> str:
    try:
        env = os.environ.copy()
        token = apply_token_file(env)
        done = subprocess.run(claude_command(model), input=prompt, capture_output=True, text=True,
                              timeout=timeout, cwd=empty, env=env)
    except (CredentialError, OSError, subprocess.TimeoutExpired) as error:
        raise JudgeError(f"claude: {error}") from error
    if token:
        done.stdout = done.stdout.replace(token, "[REDACTED]")
        done.stderr = done.stderr.replace(token, "[REDACTED]")
    if done.returncode != 0:
        raise JudgeError(f"claude exited {done.returncode}: {(done.stderr.strip() or done.stdout.strip())[-2000:]}")
    return done.stdout


def codex_auth_json() -> Path | None:
    """The sign-in a `--agent codex` run copies into its container, if any."""
    path = os.environ.get("CODEX_AUTH_JSON_PATH") or str(_codex_home() / "auth.json")
    return Path(path) if Path(path).is_file() else None


def _codex_home() -> Path:
    return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")


# The only config.toml settings the judge takes: the default model, which model
# provider, and how to reach it (with model_providers). Nothing else (MCP servers, hooks, plugins) reaches the judge.
PROVIDER_KEYS = ("model", "model_provider", "openai_base_url")


def codex_provider_config() -> str:
    """The run's provider settings from config.toml, as TOML; "" when none."""
    import tomllib

    path = _codex_home() / "config.toml"
    if not path.is_file():
        return ""
    data = tomllib.loads(path.read_text())
    lines = [f"{key} = {_toml(data[key])}" for key in PROVIDER_KEYS if isinstance(data.get(key), str)]
    for name, table in (data.get("model_providers") or {}).items():
        if isinstance(table, dict):
            lines.append(f"\n[model_providers.{_toml(name)}]")
            lines += [f"{_toml(k)} = {_toml(v)}" for k, v in table.items()]
    return "\n".join(lines) + "\n" if lines else ""


def _toml(value) -> str:
    """A TOML value (or quoted key) for the plain types provider settings use."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_toml(k)} = {_toml(v)}" for k, v in value.items()) + "}"
    raise JudgeError(f"config.toml: unsupported provider setting {value!r}")


def _ask_codex(prompt: str, model: str | None, timeout: int, empty: Path) -> str:
    from skill_uplift.analysis.harness import rca
    from skill_uplift.analysis.harness.agents.registry import load_agent_adapter
    from skill_uplift.diagnostics import ensure_investigator_image

    try:
        image = ensure_investigator_image("codex")
        adapter = load_agent_adapter("codex")
    except (Exception, SystemExit) as error:  # noqa: BLE001 - a missing Docker reports as SystemExit
        raise JudgeError(f"codex judge container: {error}") from error
    name = rca._next_container_name()
    args = [
        "docker", "run", "--rm", "-i", "--name", name,
        # Only an empty folder, read-only: the judge gets everything in its prompt.
        "-v", f"{empty}:{rca._CONTAINER_EVIDENCE_DIR}:ro", "-w", rca._CONTAINER_EVIDENCE_DIR,
        "--env", f"{adapter.agent_home_env}={adapter.container_home}",
    ]
    auth = codex_auth_json()
    if auth is None and not os.environ.get("OPENAI_API_KEY"):
        raise JudgeError("no Codex credentials: sign in once with `codex login`, or set OPENAI_API_KEY")
    home = Path(tempfile.mkdtemp(prefix="skill-uplift-judge-home-", dir=empty.parent))
    try:
        # A copy of the sign-in, as the agent run uploads one (Codex may refresh it
        # in place), and only the provider settings of config.toml; staged inside
        # the cleanup, so a failed step leaves nothing behind.
        if auth:
            shutil.copy2(auth, home / "auth.json")
        provider = codex_provider_config()
        if provider:
            (home / "config.toml").write_text(provider)
        # As the invoking user, so the private (0700) staged folder stays readable
        # inside on native Linux; HOME there too, as the image's home is not theirs.
        if hasattr(os, "getuid"):
            args += ["--user", f"{os.getuid()}:{os.getgid()}"]
        args += ["-v", f"{home}:{adapter.container_home}", "--env", f"HOME={adapter.container_home}"]
        # The run's endpoint as well as its key, as Harbor passes them to the agent.
        for key in (*adapter.passthrough_env_names(), "OPENAI_BASE_URL"):
            args += ["--env", key]
        args.append(image)
        args += codex_command(model)
        return rca._checked_agent_run(args, empty, input_text=prompt, env_prefixes=rca._CODEX_ENV_PREFIXES,
                                      timeout_seconds=timeout)
    except Exception as error:  # noqa: BLE001 - one error type for callers
        raise JudgeError(f"codex: {error}") from error
    finally:
        rca._best_effort_docker_rm(name)
        shutil.rmtree(home, ignore_errors=True)
