# skill-uplift architecture

## At a glance

```mermaid
flowchart LR
  subgraph INS["Inputs (read only)"]
    TI["Task folder<br/>tasks/{sdk}/{task}/<br/>task.toml · prompt.md"]
    AH["or ad hoc pair<br/>prompt file + job folder"]
  end

  subgraph SU["skill-uplift"]
    PR["1 · Prepare SDK<br/>wheel + skills<br/>from one revision"]
    GE["2 · Generate task<br/>SDK template<br/>+ input + SDK build"]
    RE["5 · Report<br/>pair the arms"]
  end

  subgraph HB["Harbor"]
    RB["3a · baseline<br/>agent, no skills"]
    RS["3b · with_skills<br/>agent + SDK skills"]
    VF["4 · Verifier<br/>in the same container"]
  end

  TI --> GE
  AH --> GE
  PR --> GE
  GE --> RB
  GE --> RS
  RB --> VF
  RS --> VF
  VF --> RE
  RE --> OUT["jobs/{run}/report.md"]
```

| Stage | Code | Output |
|---|---|---|
| 1. Prepare SDK | `skill_uplift/sdk.py` | `.cache/sdk/{sdk}/{commit}/`: wheels, skills, `lock.json`, source |
| 2. Generate task | `skill_uplift/task.py` | `jobs/{run}/task/{name}/`: a complete Harbor task |
| 3. Run both arms | `bin/run.sh` → `harbor run` (twice) | `jobs/{run}/baseline/`, `jobs/{run}/with_skills/` |
| 4. Verify | `sdks/{sdk}/templates/{template}/tests/` (runs in the container) | `reward.json`, `checks.json`, `evidence/` per trial |
| 5. Report | `skill_uplift/report.py` | `jobs/{run}/report.md` |

## Three layers

Running never writes to the tool or to the inputs. Everything a run produces
goes into the cache or the run's own folder.

```mermaid
flowchart LR
  subgraph INPUTS["Inputs · read only"]
    direction TB
    CAT["tasks/nvflare/convert-pytorch/<br/>task.toml · prompt.md"]
    ADH["or: your prompt + job folder"]
  end
  subgraph TOOL["Tool · versioned · unchanged by runs"]
    direction TB
    EN["skill_uplift/ engine · bin/"]
    PL["sdks/nvflare/<br/>profile.toml · templates/ · plugin.py"]
  end
  subgraph PRODUCED["Produced · git-ignored"]
    direction TB
    CA[".cache/sdk/nvflare/{commit}/<br/>SDK build"]
    JB["jobs/{run}/<br/>generated task · results · report"]
  end
  INPUTS -- "read" --> TOOL
  TOOL -- "write only here" --> PRODUCED
```

## One run, step by step

```mermaid
sequenceDiagram
  actor U as User
  participant R as bin/run.sh
  participant C as credentials.sh
  participant M as skill_uplift (materialize)
  participant H as Harbor
  participant D as Trial container

  U->>R: run.sh TASK_DIR  or  run.sh pair --sdk S --prompt F JOB_DIR
  R->>C: find agent credentials (Keychain, files, env)
  R->>M: generate task into jobs/{run}/task/
  M->>M: build or reuse SDK for the revision
  M-->>R: task folder + skills folder
  loop baseline, then with_skills
    R->>H: harbor run (adds --skill only for with_skills)
    H->>D: build image, install agent, copy skills (with_skills)
    D->>D: agent works on instruction.md in /workspace
    D->>D: verifier writes reward.json, checks.json, evidence/
    H-->>R: trial results in jobs/{run}/{arm}/
  end
  R->>R: write jobs/{run}/report.md
```

## Stage 1: Prepare the SDK

```mermaid
flowchart LR
  PF["sdks/{sdk}/profile.toml"] --> TY{"source.type"}
  TY -- repo --> GA["git archive {commit}<br/>(checkout only read)"]
  GA --> BD["build.command<br/>e.g. uv build --wheel<br/>(+ version_env)"]
  BD --> WH["dist/*.whl"]
  GA --> SK["skills/ from skills.path"]
  TY -- wheels --> CP["copy source.wheels<br/>and source.skills"]
  CP --> WH
  CP --> SK
  WH --> LK["lock.json<br/>sdk · source · commit<br/>wheel sha256 · skill names"]
  SK --> LK
```

Cached as:

```text
.cache/sdk/{sdk}/{commit or content hash}/
├── lock.json     sdk, display_name, source (repo, ref, commit | wheel paths), wheels + sha256, skills
├── dist/*.whl
├── skills/       one child folder per skill, each with SKILL.md (Harbor's skill-root format)
└── src/          extracted source (repo mode), used by tasks with source.sdk_path
```

A second run at the same commit reuses the cache. `bin/prepare-sdk.sh` runs
this stage alone; `bin/run.sh` runs it on demand.

## Stage 2: Generate the run's task

The SDK template supplies everything shared by all tasks of the SDK; the task
input supplies what is specific to this task; the SDK build supplies the
wheels and, optionally, the starting project.

```mermaid
flowchart LR
  TPL["<b>SDK template</b><br/>sdks/nvflare/templates/{template}/<br/>Dockerfile · verifier · defaults"]
  INP["<b>Task input</b><br/>task folder or pair<br/>prompt · project · checks"]
  SDK["<b>SDK build</b><br/>.cache/sdk/nvflare/{commit}/<br/>wheels · lock.json · src/"]
  GEN["<b>Generated Harbor task</b><br/>jobs/{run}/task/{name}/"]
  TPL --> GEN
  INP --> GEN
  SDK --> GEN
```

| Generated file | From |
|---|---|
| `task.toml` | Template `task.toml`, with the input's `[harbor.*]` overrides merged in |
| `instruction.md` | The input's prompt, unchanged |
| `environment/Dockerfile` | Template |
| `environment/sdk/` | SDK build: wheels and `lock.json` |
| `environment/source/` | The input's project: a folder (task folder or `pair` job folder), or `source.sdk_path` inside the SDK build's `src/`; secret files skipped |
| `environment/task_setup.sh` | The input's `setup` command (e.g. `python generate_data.py`), run in the project folder at image build |
| `tests/` | Template verifier |
| `tests/task_checks.json` | The input's `[checks]`, with `--check` overrides |
| `tests/task/` | The input's own `tests/`, if any |
| `solution/` | The input's reference solution, if any; run by `--agent oracle` |
| `../../skills/` (in the run folder) | The SDK's skills (minus any `skills.exclude`); given to the with_skills arm |

The run folder also keeps `task_input.json` (which input produced the task)
and `sdk.lock.json` (which SDK build it used).

## Stage 3: Run both arms

`run.sh` calls Harbor twice with identical arguments, except `--skill`:

```bash
harbor run -p jobs/{run}/task/{name} -a {agent} [-m {model}] -k {attempts} \
  -n {concurrent} --env {docker|daytona|…} -o jobs/{run} --job-name baseline
harbor run … --job-name with_skills --skill .cache/sdk/{sdk}/{commit}/skills
```

```mermaid
flowchart TB
  subgraph BASE["baseline"]
    B1["image: Python + SDK wheel + project"] --> B2["agent installed"] --> B3["agent runs"]
  end
  subgraph WITH["with_skills"]
    W1["same image"] --> W2["agent installed<br/>+ skills copied into its skills folder"] --> W3["agent runs"]
  end
```

| Agent | Harbor agent | Credentials (from the host environment) | Model |
|---|---|---|---|
| Claude Code | `claude-code` | `ANTHROPIC_API_KEY`, `CLAUDE_CODE_OAUTH_TOKEN`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_BASE_URL` | CLI default unless `--model` |
| Codex | `skill_uplift.agents.codex:Codex` (Harbor's Codex + workspace policy caches) | `CODEX_AUTH_JSON_PATH` (→ `~/.codex/auth.json`) or `OPENAI_API_KEY`; `config.toml` as base config | `model` from `config.toml` unless `--model` |

`bin/lib/credentials.sh` fills these from the agents' normal sign-in:

```mermaid
flowchart TB
  C0{"Claude credential<br/>already in env?"} -- yes --> CK["use it"]
  C0 -- no --> C1["Keychain 'Claude Code'<br/>(API key)"] -- "not found" --> C2["~/.claude.json<br/>primaryApiKey"] -- "not found" --> C3["Keychain 'Claude Code-credentials'<br/>(subscription token)"] -- "not found" --> C4["~/.claude/.credentials.json"]
  X0["Codex uses all of"] --> X1["~/.codex/auth.json<br/>or OPENAI_API_KEY"]
  X0 --> X2["~/.codex/config.toml<br/>base config + default model"]
  X0 --> X3["workspace policy caches<br/>(uploaded by the Codex subclass)"]
```

The first source found wins. An API key, when present, drops any OAuth token
so a stale token cannot override it.

## Stage 4: Verify inside the container

Harbor runs `tests/test.sh` in the agent's container after the agent
finishes.

```mermaid
flowchart TB
  IMG["Image build<br/>record baseline manifest of /workspace"] --> AG["Agent works in /workspace"]
  AG --> CH["tests/check.py<br/>reads task_checks.json"]
  CH --> DL["Workspace delta<br/>created · modified · deleted"]
  CH --> SM["SDK result<br/>NVFLARE: find server + site-1..N,<br/>FedAvg finished, rounds started"]
  DL --> OUT["/logs/verifier/<br/>reward.json · checks.json · evidence/"]
  SM --> OUT
  OUT --> EX["tests/task/test.sh (optional)<br/>may add scores"]
```

| File | Content |
|---|---|
| `reward.json` | 0/1 scores; `reward` is the overall pass |
| `checks.json` | The facts behind each score (files, simulations found, expected settings) |
| `evidence/` | Copies of created files and SDK logs, size-capped |

## Stage 5: Report

```mermaid
flowchart LR
  RB["jobs/{run}/baseline/{trial}/<br/>result.json · verifier/"] --> LD["loaders/harbor.py<br/>(only Harbor-layout code)"]
  RW["jobs/{run}/with_skills/{trial}/"] --> LD
  LD --> EV["TrialEvidence<br/>arm · rewards · time · tokens<br/>cost · exception · checks"]
  LK["sdk.lock.json<br/>sdk id"] --> PI["plugins.py<br/>→ sdks/{sdk}/plugin.py<br/>(generic if missing)"]
  EV --> RP["report.py"]
  PI --> RP
  RP --> MD["report.md"]
```

The report needs only the run folder and the SDK's `plugin.py`: no Docker,
Harbor, or SDK installation. A run can be re-reported any time with
`python3 -m skill_uplift report jobs/{run}`.

## Contracts

### SDK plugin: `sdks/{name}/`

```text
sdks/{name}/
├── profile.toml           how to build the SDK; where its skills are
├── plugin.py              optional: report labels and trial summaries
└── template/              Harbor task template shared by all of this SDK's tasks
    ├── task.toml          default timeouts, resources, workdir
    ├── environment/
    │   └── Dockerfile     installs /opt/sdk/*.whl; copies source/ to /workspace/source
    └── tests/
        ├── test.sh        verifier entry point; runs tests/task/test.sh if present
        └── check.py       SDK verifier; reads task_checks.json
```

| `profile.toml` key | Required | Meaning |
|---|---|---|
| `name`, `display_name` | name | Plugin id (matches the folder) and report title |
| `source.type` | yes | `repo` or `wheels` |
| `source.repo`, `source.default_ref` | repo | Checkout path (overridable with `--sdk-repo` / `SDK_REPO`) and default ref |
| `source.wheels`, `source.skills` | wheels | Wheel globs and skills folder |
| `build.command` | repo | Argument list; `{dist}` and `{src}` are substituted |
| `build.wheel_glob` | no | Wheels to collect (default `*.whl`) |
| `build.version_env` | no | Variable that receives the nearest `x.y.z` release tag for untagged builds |
| `skills.path` | no | Skills folder relative to the source root (default `skills`) |
| `skills.exclude` | no | Skills not given to the agent (default: none; NVFLARE gives all) |
| `default_template` | no | Template under `templates/` used when a task names none |

`plugin.py` attributes, all optional: `SCORE_LABELS` (score key → label) and
`describe_trial(checks) -> str`.

### Task input: `tasks/{sdk}/{task}/`

```text
tasks/{sdk}/{task}/
├── task.toml
├── prompt.md
├── source/      optional: starting project kept next to the task
├── tests/       optional: extra checks, copied to tests/task/
└── solution/    optional: reference solution (solve.sh) for --agent oracle
```

| `task.toml` key | Meaning |
|---|---|
| `sdk` | SDK plugin name (default: the parent folder name) |
| `prompt` | Prompt file name (default `prompt.md`) |
| `source` | `"./source"` (a folder here), `{ path = "…" }`, or `{ sdk_path = "…" }` (a path in the SDK source); the table forms take `exclude = ["pattern", …]` for files left out of the copy |
| `template` | Template under `sdks/{sdk}/templates/` (default: the profile's `default_template`) |
| `setup` | Shell command run in the project folder at image build, e.g. `python generate_data.py` |
| `[checks]` | Settings for the template's verifier (train: `sites`, `rounds`; fedstats: `kind`, `data_dir`, `sites`); overridable with `--check` |
| `[harbor.*]` | Overrides merged into the template's `task.toml`, e.g. `[harbor.agent] timeout_sec` |

An ad hoc `pair` is the same input without a folder: the SDK from `--sdk`, the
prompt from `--prompt`, the job folder as `source`, the template from
`--template`, and checks from `--check`.

### Run folder: `jobs/{run}/`

```text
jobs/{stamp}-{task}-{agent}-{id}/
├── report.md                     the comparison
├── task_input.json               which task input or pair produced this run
├── sdk.lock.json                 which SDK build it used, and which skills were injected or excluded
├── skills/                       the skills given to the with_skills arm
├── task/{name}/                  the generated Harbor task, exactly as run
├── baseline/                     Harbor job
│   ├── config.json · result.json · job.log
│   └── {name}__{id}/             one folder per trial
│       ├── config.json           agent, model, skills, environment
│       ├── result.json           timing, tokens, cost, rewards, exception
│       ├── agent/                agent logs and trajectory
│       └── verifier/             reward.json · checks.json · evidence/ · test-stdout.txt
└── with_skills/                  same layout; config.json lists the skills
```
