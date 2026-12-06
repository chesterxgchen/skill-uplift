# skill-uplift

Measures whether an SDK's agent skills help a coding agent complete real tasks,
and explains why. Each task runs twice under [Harbor](https://github.com/harbor-framework/harbor):
once with the SDK's skills in the agent's skills folder and once without. The
image, SDK build, prompt, agent, and model are otherwise identical, so the
difference between the arms is the skills' uplift.

The engine is SDK-neutral. Each SDK is a plugin folder under `sdks/` that
declares how to build the SDK, where its skills live, its tasks, and how to
label its results. NVIDIA FLARE (`sdks/nvflare/`) is the first plugin.

This is the Harbor-based successor to
[agent-skills-bench](https://github.com/chesterxgchen/agent-skills-bench):
Harbor runs containers, installs agents, and runs verifiers; this project owns
the SDK plugins, tasks, evidence, report, and ship/keep rule.

> **Status:** early. The NVFLARE `convert-pytorch` task, SDK preparation, both
> agents' credential handling, and a first outcome report work end to end with
> Harbor's no-op agent. Paired Claude Code and Codex trials and the port of the
> "why" report from agent-skills-bench are next. See [docs/design.md](docs/design.md#roadmap).

## Quick start

```bash
uv tool install "harbor==0.27.0" --python 3.12   # once

bin/prepare-sdk.sh --sdk nvflare                  # build wheel + skills from upstream/main
bin/run.sh --sdk nvflare --agent claude --attempts 3
bin/run.sh --sdk nvflare --agent codex  --attempts 3
python3 -m skill_uplift report jobs/<run-folder>  # writes <run-folder>/report.md
harbor view jobs/                                 # browse trials, logs, trajectories
```

## Requirements

- Docker, Python 3.11+, `uv`
- Harbor 0.27.0
- The SDK source or wheels named by its profile. For NVFLARE: a checkout at
  `~/projects/NVFlare`, or pass `--sdk-repo PATH` / set `SDK_REPO`.
- A signed-in Claude Code and/or Codex on the host. Credentials are discovered
  the same way as in agent-skills-bench (`bin/lib/credentials.sh`), so no extra
  setup is needed:
  - Claude Code: `ANTHROPIC_API_KEY` / `CLAUDE_CODE_OAUTH_TOKEN` if set, else
    the macOS Keychain (API-key or subscription login), `~/.claude.json`, or
    `~/.claude/.credentials.json`
  - Codex: `~/.codex/auth.json` (ChatGPT sign-in) or `OPENAI_API_KEY`, plus
    `~/.codex/config.toml` and the ChatGPT workspace policy caches
- Model: the agent CLI default unless `--model` is given (Codex: `model` in
  `~/.codex/config.toml`).

## Commands

| Command | What it does |
|---|---|
| `bin/prepare-sdk.sh --sdk NAME [--ref REF] [--sdk-repo PATH]` | Build or collect the SDK's wheels and skills, write `lock.json`, stage the SDK's tasks |
| `bin/run.sh --sdk NAME [--task T] [--agent claude\|codex] [--model M] [--attempts N] [--env docker\|daytona\|…]` | Run the task as two Harbor jobs, `baseline` and `with_skills`, into `jobs/<stamp>-<sdk>-<task>-<agent>/` |
| `python3 -m skill_uplift report RUN_DIR` | Compare the two arms; resolves the SDK's report plugin from the run's `sdk.lock.json` |

## Layout

```text
bin/
  prepare-sdk.sh        SDK preparation (wraps `python3 -m skill_uplift prepare`)
  run.sh                paired Harbor runs
  lib/credentials.sh    agent credential discovery (same as agent-skills-bench)
skill_uplift/           SDK-neutral engine
  sdk.py                profile loading, SDK build/collect, task staging, lock files
  plugins.py            report-plugin resolution by recorded SDK id
  loaders/harbor.py     Harbor job output -> TrialEvidence (the only Harbor-layout code)
  report.py             baseline vs with-skills comparison
  agents/codex.py       Harbor's Codex agent + ChatGPT workspace policy caches
sdks/<name>/            one plugin per SDK
  profile.toml          source, build, skills location, default task
  plugin.py             optional report labels and per-trial summaries
  tasks/<task>/         Harbor tasks (task.toml, instruction.md, environment/, tests/)
docs/                   design, architecture, adding an SDK
jobs/                   run output (git-ignored)
```

## Documentation

- [Design](docs/design.md): goals, decisions, relation to agent-skills-bench and Harbor, roadmap
- [Architecture](docs/architecture.md): components, contracts, data flow, run folder layout
- [Adding an SDK](docs/adding-an-sdk.md): writing a profile, a task, a verifier, and a report plugin

## License

Apache License 2.0. See [LICENSE](LICENSE).
