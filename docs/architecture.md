# skill-uplift architecture

## Overview

```text
            sdks/<name>/profile.toml                 sdks/<name>/plugin.py
                     │                                        │
                     ▼                                        │
 ┌──────────────┐  ┌──────────────────┐  ┌────────────────┐  │  ┌──────────────┐
 │ 1. Prepare   │→ │ 2. Run (Harbor)  │→ │ 3. Verify      │→ │→ │ 4. Report    │
 │ skill_uplift │  │ bin/run.sh       │  │ task tests/    │  │  │ skill_uplift │
 │ .sdk         │  │ baseline +       │  │ in the agent's │  └─►│ .report      │
 │              │  │ with_skills jobs │  │ container      │     │              │
 └──────┬───────┘  └────────┬─────────┘  └───────┬────────┘     └──────▲───────┘
        │ lock.json, wheels,│ trial result.json, │ reward.json,        │
        │ skills, staged    │ agent logs         │ checks.json,        │
        │ task inputs       ▼                    ▼ evidence/           │
        └──────────────► jobs/<run>/ ── loaders/harbor.py ── TrialEvidence
```

Four stages, two contracts:

- **Contract A, the SDK plugin** (`sdks/<name>/`): the only place SDK knowledge
  lives.
- **Contract B, the run folder** (`jobs/<run>/`): everything the report needs,
  read offline.

## Stage 1: Prepare (`skill_uplift/sdk.py`, `bin/prepare-sdk.sh`)

Input: `sdks/<name>/profile.toml`.

| `source.type` | Steps |
|---|---|
| `repo` | Resolve the ref to a commit; extract `git archive <commit>` (the checkout is only read); export the nearest `x.y.z` tag as `build.version_env` if set; run `build.command` in the extracted tree; copy `skills.path`; collect wheels matching `build.wheel_glob` |
| `wheels` | Copy `source.wheels` (globs) and the `source.skills` folder; key the cache by a content hash |

Output, cached under `.cache/sdk/<name>/<id>/` with a `current` link:

```text
.cache/sdk/<name>/<id>/
├── lock.json     sdk, display_name, source (repo, ref, commit | wheel paths), wheels + sha256, skills
├── dist/*.whl
├── skills/       one child folder per skill, each with SKILL.md (Harbor's skill-root format)
└── src/          extracted source (repo mode)
```

Then each task under `sdks/<name>/tasks/` is staged:

- `environment/sdk/`: the wheels and `lock.json`
- `environment/source/`: the starting project, copied from the SDK source at the
  path in the task's `source_path.txt` (optional; repo mode only)

Staged folders are git-ignored; they are build context for the task image.

## Stage 2: Run (`bin/run.sh`, Harbor)

`run.sh` resolves credentials (`bin/lib/credentials.sh`), then runs Harbor
twice with the same task, agent, model, attempts, and environment:

```bash
harbor run -p sdks/<sdk>/tasks/<task> -a <agent> [-m <model>] -k <attempts> \
  -n <concurrent> --env <docker|daytona|…> -o jobs/<run> --job-name baseline
harbor run … --job-name with_skills --skill .cache/sdk/<sdk>/current/skills
```

Harbor builds the task image, installs the agent at trial time, copies the
skills into the agent's skills folder (with-skills arm only), runs the agent on
`instruction.md`, runs the verifier, and writes each trial's result.

Agent specifics:

| Agent | Harbor agent | Credentials (host environment) | Model |
|---|---|---|---|
| Claude Code | `claude-code` | `ANTHROPIC_API_KEY`, `CLAUDE_CODE_OAUTH_TOKEN`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_BASE_URL` | CLI default unless `--model` |
| Codex | `skill_uplift.agents.codex:Codex` (Harbor's Codex + workspace policy caches) | `CODEX_AUTH_JSON_PATH` (→ `~/.codex/auth.json`) or `OPENAI_API_KEY`; `--ak config=~/.codex/config.toml` | `model` from `config.toml` unless `--model` |

## Stage 3: Verify (task `tests/`)

Harbor runs `tests/test.sh` in the agent's container (shared mode) after the
agent finishes. The task's verifier writes:

| File | Content |
|---|---|
| `/logs/verifier/reward.json` | 0/1 scores; `reward` is the overall pass |
| `/logs/verifier/checks.json` | Structured facts the plugin summarizes |
| `/logs/verifier/evidence/` | Copies of created files, SDK logs, outputs (size-capped) |

The task image records a baseline manifest of the workspace at build time, so
the verifier can compute which files the agent created, modified, or deleted.

## Stage 4: Report (`skill_uplift/report.py`)

1. `loaders/harbor.py` reads each trial's `result.json` and verifier files into
   `TrialEvidence`: arm, task, agent and version, model, skills, rewards,
   agent and total seconds, tokens, cost, exception, checks. This is the only
   module that knows Harbor's layout.
2. `plugins.py` loads `sdks/<sdk>/plugin.py` by the `sdk` id in the run's
   `sdk.lock.json`. An absent or unknown id uses the generic plugin.
3. `report.py` writes `report.md`: one row per score key found in the trials
   (labelled by the plugin), cost rows, exceptions, and a per-trial table with
   the plugin's one-line summary.

## Contract A: SDK plugin

```text
sdks/<name>/
├── profile.toml
├── plugin.py              optional
└── tasks/<task>/
    ├── task.toml          Harbor task config: timeouts, resources, workdir
    ├── instruction.md     the prompt, verbatim
    ├── source_path.txt    optional: starting project's path in the SDK source
    ├── environment/
    │   └── Dockerfile     installs /opt/sdk/*.whl; copies source/ if used
    └── tests/
        ├── test.sh        verifier entry point
        └── …              verifier code
```

`profile.toml` keys:

| Key | Required | Meaning |
|---|---|---|
| `name`, `display_name` | name | Plugin id (matches the folder) and report title |
| `default_task` | no | Task used when `run.sh` gets no `--task` |
| `source.type` | yes | `repo` or `wheels` |
| `source.repo`, `source.default_ref` | repo | Checkout path (overridable with `--sdk-repo` / `SDK_REPO`) and default ref |
| `source.wheels`, `source.skills` | wheels | Wheel globs and skills folder |
| `build.command` | repo | Argument list; `{dist}` and `{src}` are substituted |
| `build.wheel_glob` | no | Wheels to collect from `{dist}` (default `*.whl`) |
| `build.version_env` | no | Variable that receives the nearest `x.y.z` release tag for untagged builds |
| `skills.path` | no | Skills folder relative to the source root (default `skills`) |

`plugin.py` attributes (all optional): `SCORE_LABELS` (score key → label) and
`describe_trial(checks) -> str`.

## Contract B: run folder

```text
jobs/<stamp>-<sdk>-<task>-<agent>/
├── sdk.lock.json                       copied from .cache/sdk/<sdk>/current/lock.json
├── report.md                           written by the report
├── baseline/                           Harbor job
│   ├── config.json, result.json, job.log
│   └── <task>__<id>/                   one folder per trial
│       ├── config.json                 agent, model, skills, environment
│       ├── result.json                 timing, tokens, cost, rewards, exception
│       ├── agent/                      agent logs and trajectory
│       ├── artifacts/
│       └── verifier/                   reward.json, checks.json, evidence/, test-stdout.txt
└── with_skills/                        same layout; config.json lists the skills
```

The report reads only this folder and `sdks/<sdk>/plugin.py`, so a run can be
re-reported at any time without Docker, Harbor, or the SDK.
