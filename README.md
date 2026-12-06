# skill-uplift

Measures whether an SDK's agent skills help a coding agent complete real tasks,
and explains why. Each task runs twice under [Harbor](https://github.com/harbor-framework/harbor):
once with the skills injected into the agent's skills folder and once without.
Everything else is identical: the same image, SDK wheel, prompt, agent, and model.

This is the Harbor-based successor to `agent-skills-bench`. Harbor runs the
containers, installs the agent, and runs the verifier; this project owns the
tasks, the evidence, the report, and the ship/keep rule.

## Layout

```text
bin/prepare-sdk.sh   build the NVFLARE wheel and skills from one revision; stage task inputs
bin/run.sh           run one task as two Harbor jobs: baseline and with_skills
tasks/<name>/        Harbor tasks (task.toml, instruction.md, environment/, tests/)
skill_uplift/        analysis package (evidence loader, report, ship rule) — in progress
jobs/                run output (git-ignored)
```

## Requirements

- Docker
- Harbor 0.27.0: `uv tool install "harbor==0.27.0" --python 3.12`
- An NVFLARE checkout (default `~/projects/NVFlare`, override with `NVFLARE_REPO`)
- A signed-in Claude Code and/or Codex on the host. Credentials are found the
  same way as in `agent-skills-bench` (`bin/lib/credentials.sh`), so no extra
  setup is needed:
  - Claude Code: `ANTHROPIC_API_KEY` / `CLAUDE_CODE_OAUTH_TOKEN` if set, else the
    macOS Keychain (API-key or subscription login), `~/.claude.json`, or
    `~/.claude/.credentials.json`
  - Codex: `~/.codex/auth.json` (ChatGPT sign-in) or `OPENAI_API_KEY`, plus
    `~/.codex/config.toml` and the workspace policy caches
    (`skill_uplift/agents/codex.py`)
- Model: the agent CLI default unless `--model` is given (Codex: `model` in
  `~/.codex/config.toml`)

## Run

```bash
bin/prepare-sdk.sh upstream/main          # or any NVFLARE ref, e.g. 2.9.1
bin/run.sh --task nvflare-convert-pytorch --agent claude --attempts 3
bin/run.sh --task nvflare-convert-pytorch --agent codex --attempts 3
harbor view jobs/                          # browse trials
```

`prepare-sdk.sh` builds from `git archive` of the revision, so the NVFLARE
checkout is never modified. The revision, wheel hash, and skill list are
recorded in `.cache/sdk/<commit>/lock.json` and copied into each run folder.

## Verifier

Each task's `tests/check.py` runs in the agent's container after the agent
finishes and writes `/logs/verifier/reward.json`:

| Score | Meaning |
|---|---|
| `source_unmodified` | Files present before the run are unchanged |
| `job_generated` | The agent created a `job.py` |
| `simulation_completed` | A simulation workspace with `server`, `site-1`, `site-2` finished FedAvg with ≥ 2 rounds |
| `reward` | All of the above |

It also writes `checks.json` (workspace delta, simulations found) and copies
new files and simulation logs to `evidence/` for the report.
