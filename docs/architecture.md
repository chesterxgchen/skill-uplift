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
| 3. Run both arms | `uplift run` (`bin/run.sh`) → `harbor run` (twice) | `jobs/{run}/baseline/`, `jobs/{run}/with_skills/` |
| 4. Verify | `sdks/{sdk}/templates/{template}/tests/` (runs in the container) | `reward.json`, `checks.json`, `evidence/` per trial |
| 5. Report | `skill_uplift/report.py` | `jobs/{run}/report.md` |

## System components

skill-uplift is a thin layer around Harbor. Harbor runs containers, installs
agents, and runs the verifier; skill-uplift prepares what goes in, decides
what counts as success, and explains the difference between the arms.

```mermaid
flowchart TB
  subgraph CLI["Entry points · bin/"]
    RUN["run.sh<br/>one task, both arms"]
    PREP["prepare-sdk.sh"]
    DIAG["diagnose.sh<br/>opt-in agent RCA"]
    CRED["lib/credentials.sh"]
  end
  subgraph ENGINE["Engine · skill_uplift/ (SDK-neutral)"]
    SDKM["sdk.py<br/>build + cache SDK"]
    TASKM["task.py<br/>generate Harbor task"]
    REP["report.py<br/>summary report"]
    LOAD["loaders/harbor.py<br/>read Harbor output"]
    PLUG["plugins.py<br/>resolve SDK plugin"]
    AG["agents/codex.py<br/>Codex subclass"]
  end
  subgraph SDKP["SDK plugin · sdks/nvflare/"]
    PROF["profile.toml"]
    TPL["templates/train · fedstats<br/>Dockerfile · verifier"]
    PY["plugin.py<br/>labels · trial line"]
  end
  subgraph FULL["Full report · skill_uplift/"]
    ADP["adapters/<br/>Harbor run → result root"]
    ANA["analysis/<br/>agent-skills-bench engine<br/>+ NVFLARE report plugin"]
    DIA["diagnostics.py · runlock.py"]
  end
  RUN --> SDKM --> TASKM
  RUN --> CRED
  PREP --> SDKM
  PROF --> SDKM
  TPL --> TASKM
  TASKM --> H["Harbor<br/>baseline + with_skills"]
  AG --> H
  H --> LOAD --> REP
  PY --> PLUG --> REP
  H --> ADP --> ANA
  DIAG --> DIA --> ANA
```

| Component | Code | Responsibility | Knows about |
|---|---|---|---|
| Command | `bin/uplift` | The one entry point: `run`, `sweep`, `report`, `rescore`, `diagnose`, `sdk prepare`; resolves task names and paths, then calls the scripts below and the Python CLI | The scripts and `skill_uplift/__main__.py` |
| Runner | `bin/run.sh` (`uplift run`) | Parse options, find credentials, generate the task, call `harbor run` once per arm, write both reports | Harbor CLI, agents |
| Credentials | `bin/lib/credentials.sh` | Find Claude/Codex sign-in (Keychain, files, env) and export it for Harbor | Agent login locations |
| SDK preparation | `skill_uplift/sdk.py` | Build the wheel and extract the skills from one revision (or the latest release); cache by commit; write `lock.json` | `profile.toml` only, never SDK code |
| Task generation | `skill_uplift/task.py` | Merge template + task input + SDK build into `jobs/{run}/task/{name}/`; select injected skills; write `task_checks.json` and `runtime.json` | Template layout, task input format |
| Codex agent | `skill_uplift/agents/codex.py` | Harbor's Codex plus workspace policy caches; 900 s agent setup limit | Harbor agent API |
| Verifier (per template) | `sdks/{sdk}/templates/{t}/tests/` | Runs in the trial container; decides each score from the workspace and the SDK's runtime output; copies evidence | The SDK's job and runtime layout |
| Report plugin | `sdks/{sdk}/plugin.py`, `skill_uplift/plugins.py` | Score labels and the one-line trial summary, chosen by the SDK id in `sdk.lock.json` | Its own `checks.json` keys |
| Summary report | `skill_uplift/report.py`, `loaders/harbor.py` | Pair the arms; check rates, time, tokens, cost; classify trial exceptions as agent, infrastructure, or other | Harbor `result.json`, verifier scores |
| Graded scores | `skill_uplift/scoring.py`, `code_review.py` | Outcome score from the verifier's gates and parts; overall score with code quality, time, tokens, layout (scoring version recorded); optional blind agent code review | `checks.json` `graded`, verifier evidence, `code_review.json` |
| Harbor adapter | `skill_uplift/adapters/` | Write a Harbor run as an agent-skills-bench result root: events from the trajectory, deltas, records, acceptance checks | Harbor layout, agent event formats |
| Full report engine | `skill_uplift/analysis/` | agent-skills-bench's analysis: insights, metrics, scenario report, "Why", NVFLARE report plugin | The result-root format |
| Skill gates | `skill_uplift/skill_gates.py`, `docker/skill-gates/` | SkillEvaluator Tier-1 (static, no LLM) on the run's skills, in a pinned container, before the trials: a sweep scans once after prepare and each run copies that result without scanning; a standalone run scans, cached per skill content and day; Ctrl-C stops before any trial; reported, never scored | Run's `skills/`, the sweep's `skill_gates.json`; run's `skill_gates.json` |
| Why the arms differ | `skill_uplift/why.py` | Put each agent action in a phase from the engine's agent events (commands and retries use the summary's own counting); the phases behind each difference; recovery loops; rule-based suggested fixes plus the gates' suggestions; reported, never scored | Engine records in `bench/records/`, `skill_gates.json`; run's `why.json` |
| Judge | `skill_uplift/judge.py` | One judge for the code review and the suggested fixes: by default the run's own agent and model (`auto`), or a named judge for every agent (Claude or Codex, a chosen model): Claude without tools on the host, Codex in the diagnostics container; records its agent and model | Claude CLI, the investigator image |
| Why: model suggestions | `skill_uplift/why_judge.py` | The judge's suggested fixes (after the report, by `uplift run`/`sweep` or `uplift rescore --fixes`): at most four cited fixes from why.json, the task prompt and the skills; tied to the why.json it read | Run's `why.json`, `skills/`, task prompt; run's `why_judge.json` |
| Diagnostics | `skill_uplift/diagnostics.py`, `bin/diagnose.sh`, `docker/investigator/` | Opt-in investigator agent for root-cause analysis and code quality, in a sandbox container | Result root, investigator image |
| Run lock | `skill_uplift/runlock.py` | One writer per `RUN/bench/` | Run folder layout |

### Code layout

```text
bin/
  uplift                 the one command: run, sweep, report, rescore, diagnose, sdk prepare
  run.sh                 one task (or pair), both arms, reports
  sweep.sh               several tasks against one SDK build, then the summary
  prepare-sdk.sh         SDK build only
  diagnose.sh            opt-in diagnostics for a finished run
  lib/credentials.sh     agent sign-in discovery
skill_uplift/            engine (Python, SDK-neutral)
  __main__.py            Python CLI behind `uplift` (prepare, materialize, report, summary, skill-gates, evaluate-models, review-code, suggest-fixes, diagnose)
  sdk.py                 stage 1: SDK build and cache
  task.py                stage 2: task generation, skill selection, runtime.json
  report.py              stage 5: run report, failure classification, graded averages
  trial_report.py        the full report's All Trials section
  summary.py             sweep summary: task table, terminal lines, summary.md
  summary_html.py        sweep summary page: verdict tiles, grouped Needs attention, matrix
  issues.py              Issues: counted from evidence, plus the judge's merge across runs
  model_eval.py          host-side model quality evaluation
  scoring.py             graded outcome and overall scores
  code_review.py         blind agent review of the code each trial created
  plugins.py             report plugin lookup by SDK id
  loaders/harbor.py      the only reader of Harbor trial output for the summary
  agents/codex.py        Harbor Codex subclass
  adapters/              Harbor run → result root (full report input)
    bench.py               records, deltas, acceptance checks per trial
    trajectory.py          trajectory.json → agent events (Codex code-mode batches, one command each)
    trajectory_ext.py      timing/cost details the trajectory lacks
    verifier_checks.py     verifier scores as quality-gate checks
  analysis/              agent-skills-bench report engine (copied; see its README)
    harness/reports/       insights, metrics, scenario report renderers
    harness/sdks/nvflare/  NVFLARE capture spec and report plugin
  diagnostics.py         investigator orchestration
  skill_gates.py         SkillEvaluator Tier-1 on the run's skills; unresolved references named
  why.py                 phase breakdown per trial and suggested fixes
  judge.py               one judge for code review and suggested fixes
  why_judge.py           the judge's suggested fixes: trial results in, baseline-only skill fixes out
  runlock.py             write lock for RUN/bench/
sdks/nvflare/            the NVFLARE plugin
  profile.toml           build recipe, skills path, release package
  plugin.py              SCORE_LABELS, describe_trial
  templates/train/       conversions: Dockerfile, tests/check.py (train verifier)
  templates/fedstats/    federated statistics: Dockerfile, tests/check.py (ground truth)
docker/investigator/     diagnostics sandbox image
docker/skill-gates/      SkillEvaluator Tier-1 image
tasks/nvflare/           task catalog (inputs; see tasks/README.md)
tests/                   unit tests for the engine, verifiers, adapters, analysis
```

Dependency direction: `bin/` calls the engine and Harbor; the engine reads the
SDK plugin as data (profile, templates) and imports only `plugin.py`; the
verifier runs inside the container and imports nothing from the engine; the
report reads only the run folder. The engine modules (`sdk.py`, `task.py`,
`report.py`, `loaders/`, `adapters/`, `agents/`) contain no SDK logic; the CLI
only defaults `--sdk` to `nvflare`. The copied `analysis/` code still has
NVFLARE-specific logic outside `analysis/harness/sdks/`; moving it is roadmap
item 3 in the design.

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

A second run at the same commit reuses the cache. `uplift sdk prepare` runs
this stage alone; `uplift run` runs it on demand.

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
| `tests/task_checks.json` | Template defaults, then the input's `[checks]` and `--check` overrides. The effective checks are also recorded in `task_input.json` |
| `tests/runtime.json` | Where Harbor puts injected skills in the container (`skills_dir`) and which SDK skills were selected (`sdk_skills`), so the verifier can tell the arms apart (e.g. `file_conventions`) |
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
| Codex | `skill_uplift.agents.codex:Codex` (Harbor's Codex + workspace policy caches; agent setup limit 900 s instead of Harbor's 360 s, since setup installs nodejs, npm, and the CLI in every container) | `CODEX_AUTH_JSON_PATH` (→ `~/.codex/auth.json`) or `OPENAI_API_KEY`; `config.toml` as base config | `model` from `config.toml` unless `--model` |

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

The NVFLARE `train` verifier's scores (`reward` is 1 only when every scored
check passes):

| Score | Passes when |
|---|---|
| `source_unmodified` | Every file present before the agent ran is unchanged |
| `job_generated` | The agent created an NVFLARE job: a file that builds a FedJob or recipe, or an exported job folder |
| `file_conventions` | With skills: `client.py` and a `job.py` that builds the job exist (the skills' file names). Always 1 without skills |
| `simulation_completed` | A simulation with server and site-1..N started the expected rounds and finished |
| `custom_aggregator` | Only with `custom_aggregator = true`: an aggregator subclass written by the agent is bound by the workflow |
| `key_metric` | Only with `key_metric` set: the deployed server config has an `IntimeModelSelector` (other components are ignored) whose `key_metric` (default `val_accuracy`) is the expected one, and the selection that simulation's server recorded (`metrics_summary.json`: metric, `min`/`max` mode, best round) used that metric in that direction, so a metric that never reaches the server, or a second selector on another metric, fails. Without a summary (the metrics writer is optional, e.g. a hand-built `FedJob`), exactly one selector plus its `new best validation metric at round N` log line in the graded attempt suffices, independent of the persistor and its file names. `""` means no selector. A negated companion (`eval_neg_wer`) is also met by the source metric with `negate_key_metric` (`key_metric_mode="min"`), since both select the same round. The check grades selection only: whether the persistor keeps the selected weights on disk (e.g. a best-model file name that collides with the rolling checkpoint's) is not graded |

`local_epochs` is reported, not scored. Settings checks are graded on one
completed simulation, never combined across runs. The checks read deployed
configuration and runtime output, not the agent's code text, so any correct
way to reach the result passes.

| File | Content |
|---|---|
| `reward.json` | 0/1 scores; `reward` is the overall pass |
| `checks.json` | The facts behind each score (files, simulations found, expected settings) |
| `evidence/workspace/` | Copies of created and modified files, size-capped |
| `evidence/runtime/<label>/` | Runtime output: SDK run folders, logs, result files (template contract read by the report adapter) |

## Stage 5: Report

A run gets two reports, both written offline from the run folder (no Docker,
Harbor, or SDK installation), re-creatable with
`uplift report jobs/{run}`:

| Report | Where | What |
|---|---|---|
| Summary | `jobs/{run}/report.md` | Verifier scores per arm, time, tokens, cost, one line per trial, and a Skill gates section (security and quality per skill, from `jobs/{run}/skill_gates.json`) |
| Full report | `jobs/{run}/bench/` | agent-skills-bench's report: `benchmark_insights.md` (identity, run status, skill evidence, metrics, quality signals, failure analysis, output changes, structure, generated-code signals, activity, cost, Why), `metrics_report.md/.html` (an All Trials section, then charts), `reports/scenario_report.md` (aggregates, winner policy) |

The engine's own analysis compares one trial per arm (repeat 01). The
metrics report therefore opens with an All Trials section
(`skill_uplift/trial_report.py`) covering every trial. For each trial it shows
the verifier verdict, failed checks (with edited files), graded scores, time,
tokens, cost, commands and retries, and a bar of its commands by phase (from
`why.py`'s breakdown, scaled to the run's longest trial). It also gives the reasons a trial failed or
lost points: agent errors, the outcome reason, the parts that cost points, and
unrecovered failed commands. Pass totals and arm averages for graded scores,
commands and retries use the short report's rules, so the two reports agree.
Time, tokens and cost average only the trials that recorded them. If the
section cannot be built, it is left out and the rest of the report is still
written.

A sweep adds a third report, `sweeps/{sweep}/summary.md`, `.html` and
`.json` (`summary.py`, `summary_html.py`), built from the runs' folders:

| Part | Built from |
|---|---|
| Task table, verdict tiles, matrix | each run's graded scores (`scoring.py`), averaged over measured trials with the count |
| Issues | `issues.py`: failed with-skills checks, failures, unscored results and alternative-skill reads from the runs' records and `why.json`; then one judge call merging the runs' `why_judge.json` suggestions (`summary.md.issues.json`, reused while they are unchanged) |
| Needs attention | the Issues and per-task flags as (group, item) pairs, grouped by where the fix goes, then security gate failures, scores and cost, and other gate states |
| Skill gates | the sweep's single scan (`skill_gates.json`) |

The judge's per-run suggestions (`why_judge.py`) get each trial's result from
`loaders/harbor.py` (pass, failed checks, exception) and `why.json` (skills
opened). Suggestions are validated in code: a known target, evidence, no
repeats, and a skill or SDK fix that cites only baseline trials is dropped.

The full report is produced for every run whose trials have a Harbor
trajectory, for any agent: Claude Code and Codex use their own profiles, and
any other Harbor agent is reported under its own name with the generic
profile (`harbor.yaml`). No-op and reference-solution runs have no trajectory
and get the summary only.

A trial that ends in a Harbor exception has no verifier score and counts as
not passing every check. The summary splits those trials by cause
(`failure_kind` in `report.py`):

| Kind | Harbor exceptions | Meaning |
|---|---|---|
| Agent failures | `AgentTimeoutError`, `NonZeroAgentExitCodeError`, other `Agent*` | The agent ran and failed |
| Infrastructure failures | `AgentSetup*` (installing the agent CLI), Docker, build, network, rate limit, provider, verifier errors | The agent never got a fair attempt; read as a missing sample |
| Other | anything else | Inspect `result.json` |

The full report reads the same exception from the record's
`agent_exit_summary.json` and points setup failures at `agent/setup/` rather
than at the agent's output.

### Common evidence structure and adapters

The full report comes from agent-skills-bench's analysis code
(`skill_uplift/analysis/`, with integration changes for Harbor). It reads one
SDK-neutral structure, a **result root**: `run_plan.json` plus a record folder
per run (agent events, usage, activity, last message, workspace and input
deltas, runtime artifacts, records, timing). Producers write that structure;
the report engine and an SDK's report plugin read it.

```mermaid
flowchart LR
  subgraph PRODUCERS["Producers · write the common structure"]
    direction TB
    HA["Harbor adapter<br/>skill_uplift/adapters/bench.py"]
    CS["SDK capture spec (data)<br/>runtime markers · globs · structure files"]
  end
  CORE["Result root<br/>run_plan.json · records/{run}/<br/>events · deltas · runtime artifacts · records"]
  subgraph CONSUMERS["Consumers · read it"]
    direction TB
    ENG["Report engine<br/>SDK-neutral"]
    RPL["SDK report plugin (code)<br/>NVFLARE: job status, FL algorithm,<br/>metrics, structure, code quality"]
  end
  HA --> CORE
  CS -.-> HA
  CORE --> ENG
  CORE --> RPL
  RPL --> ENG
  ENG --> OUT["bench/benchmark_insights.md<br/>metrics_report · scenario_report"]
```

What the Harbor adapter maps:

| Result-root record | From the Harbor run |
|---|---|
| `run_plan.json` | agent-skills-bench's `pair` compilation, including the evaluation task recorded for the SDK template |
| `agent_events.jsonl` | Harbor's `agent/trajectory.json` (the same format for every agent) and `result.json`, mapped by `adapters/trajectory.py` to one event shape that every agent's profile parses: one event per text or tool call, and a closing result event. Details the trajectory lacks come from `trajectory_ext.json` next to the trial's `result.json` (below); without it, a tool result is stamped with the next step's time and the result event carries Harbor's totals and cost estimate |
| `agent_stderr.txt`, `agent_last_message.txt` | empty (the trajectory has no agent stderr); the agent's last message |
| `workspace_delta/`, manifest | the task's starting project plus the verifier's `evidence/workspace/`, rooted at the project folder; `evidence/runtime/*` and run folders found inside the project (by the capture spec's markers) as runtime artifacts |
| `input_delta/`, manifest | edits to or deletions of the project's original files. The verifier decides whether source changes fail the trial |
| records, `timing.json` | agent-skills-bench's record synthesis and timing from `result.json` phases |
| acceptance checks | `adapters/verifier_checks.py`: the overall verifier reward decides the acceptance check. Component scores explain the result |
| `benchmark_profile_metadata.json`, `evaluation_rules/` | the SDK's `analysis_plugin` id and its staged `evaluation_criteria` |

**Trajectory extension.** `trajectory_ext.json`, next to each trial's
`result.json`, holds what Harbor's trajectory does not record, in one format
for every agent (`adapters/trajectory_ext.py`): each tool call's start and
finish times, provider request IDs per step, progress during long commands,
background tasks, reasoning events, and the agent's own session summaries
(cost, provider API time). It is written once, when the report is first built,
by an extractor for the agent that reads the agent's own output (Claude Code
today). An agent without an extractor has no file, and its report uses the
trajectory alone: approximate command times, Harbor's cost estimate, and no
provider API time or request counts.

A verifier can name its chosen result in `checks.json` as
`selected_result_artifact`, a path relative to `evidence/runtime/`. The
adapter keeps that label in the workspace manifest so the report can cite the
same file the verifier scored.

Tabular FedStats tasks share the effective CSV format through the recorded
`[checks]` settings, including the default headered format. A headerless task
supplies ordered column names for scoring, and the report selects the
corresponding criteria. The report shows the verifier's verdict separately
from trial completion and captured result evidence.

SDK-specific behavior is selected by the `analysis_plugin` id recorded in the
run; an unknown or absent id gets the generic (empty) rules. NVFLARE's capture
spec and report plugin currently live in
`skill_uplift/analysis/harness/sdks/nvflare/`.

### Agent-driven diagnostics

`uplift diagnose RUN` runs agent-skills-bench's two agent steps on the result
root; with `SKILL_UPLIFT_DIAGNOSTICS=1` (or `uplift sweep --diagnose` for every task in a sweep), `uplift run` starts it in the background
after a Claude or Codex run. It is opt-in because an investigator agent reads
evidence written by the agent under test, with the investigator's API key.
Each trial is investigated with its own peer (attempt k of each arm) and has its
code quality evaluated; the full report's sections show each arm's first
attempt, and a "Diagnostics for other attempts" list links the rest. And
`bench/diagnostics_status.json` is `done` only when every step succeeded and
the final reports are written (otherwise `failed`, listing each failure).
Rebuilding the report (`skill_uplift report`) clears diagnostics, since they
describe the evidence the rebuild replaces; rerun `uplift diagnose RUN` after it.
**Write discipline for `RUN/bench/`.** A run's full report is written only by a
thread that holds the run's lock (`RUN/.skill-uplift.lock`,
`skill_uplift/runlock.py`); a second writer stops at once with a message
naming the first. The rule is enforced where the writes happen, not per command:

| Layer | Enforcement |
|---|---|
| Entry points | the report builder, `bin/diagnose.sh`, and the copied RCA, insights, and metrics commands take the lock; the copied `events`, `artifacts`, and `records` commands take the lock of every run their path arguments point into |
| Shared writers | the JSON writer, report rendering and replay, the RCA output folder, and the metrics writer check that the current thread of the current process holds the lock (`UnlockedWrite` otherwise; a forked child holds nothing), so a command that forgets it fails instead of racing |
| New result trees | `ScenarioCompilation.write` refuses a run's `RUN/bench/` (the copied `scenarios` compiler) |

A run's report is recognized by the run layout: a folder named `bench` next to
the run's `task_input.json`. `report --out` may not point inside one, and
`bin/diagnose.sh` runs only on a run folder. The insights renderer itself lists
later attempts' diagnostics, so every render keeps them.

| Step | When | Output in `bench/` |
|---|---|---|
| Root-cause analysis | for each observation the report flags: a failure the run did not recover from, failed checks, slowdown, more tokens, worse structure, and (skill-uplift) more failed-and-retried commands than the baseline, or both arms reaching the same verifier outcome | `rca/rca_report_<topic>.md` per arm, embedded in the Root Cause Analysis section |
| Code-quality evaluation | for each arm whose run was fully captured, against the SDK plugin's criteria | the arm's code-quality assessment, shown in the quality sections |

Each root-cause analysis is a question loop: the investigator answers from the
evidence and proposes the next question until it reaches a conclusion. To
answer what a reader would otherwise ask by hand, skill-uplift adds:

- **Guidance in the evidence.** `bench/context/` holds the skills given to the
  with_skills run and the task prompt; each record folder holds its run's
  verifier `checks.json` and `reward.json`.
- **Gap follow-ups.** An answer that admits a gap ("did not open the skill
  files", "unproven", "could not determine") gets a follow-up to close it
  (at most two per investigation).
- **Fixed follow-ups** for with_skills observations, after the loop concludes:
  what the skill says (file, section, quote; clear or not; followed or not),
  where the time and tokens went by phase in both runs (cost topics), and the
  exact edit to the skill, prompt, or harness that gets it right in one step.
- **Report sections**: Skill guidance, Where the time and tokens went, and Fix
  (exact edits by owner).

The evidence was written by the agent under test, so the investigator runs only
in a container, `skill-uplift-investigator:<agent>` (`docker/investigator/`):
the agent CLI at the host's version, a non-root user, a world-readable copy of
the evidence (in a private host folder) mounted read-only, and the vendor key
passed as an environment variable; no host files are mounted. The Claude
investigator has read-only tools only (no shell, write, web, or agent tools;
`/proc` denied), so nothing model-controlled can send the key out, and
credential values are redacted from every diagnostics output. Codex reads files
through its shell, so a Codex investigator (`--agent codex`) does not have
that isolation. The image is built on first use and rebuilt when the host CLI
version changes. Only missing diagnostics run (an assessment counts only with a verdict for
every criterion), so `uplift diagnose RUN` can be repeated; progress is in `bench/diagnostics_status.json` and `RUN/diagnostics.log`.
The investigator defaults to Claude (`--agent codex` needs `OPENAI_API_KEY`,
since a ChatGPT sign-in file is not mounted).

## Contracts

### SDK plugin: `sdks/{name}/`

```text
sdks/{name}/
├── profile.toml           how to build the SDK; where its skills are
├── plugin.py              optional: report labels and trial summaries
└── templates/{template}/  Harbor task templates; a task picks one (NVFLARE: train, fedstats)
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
| `source.release_package` | no | PyPI package: without `--ref`, `--sdk-repo`, or `SDK_REPO`, the run uses its latest release, with the source and skills from the git tag of that version in `source.repo` |
| `source.wheels`, `source.skills` | wheels | Wheel globs and skills folder |
| `build.command` | repo | Argument list; `{dist}` and `{src}` are substituted |
| `build.wheel_glob` | no | Wheels to collect (default `*.whl`) |
| `build.version_env` | no | Variable that receives the nearest `x.y.z` release tag for untagged builds |
| `skills.path` | no | Skills folder relative to the source root (default `skills`) |
| `skills.exclude` | no | Skills not given to the agent (default: none; NVFLARE gives all) |
| `analysis_plugin` | no | SDK id for the full report's capture spec and report plugin (default: `name`) |
| `evaluation_criteria` | no | Path in the SDK source to evaluation criteria for the full report (NVFLARE: `skills`, the skills' own evals) |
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
| `[checks]` | Settings for the template's verifier (train: `sites`, `rounds`, `custom_aggregator`, `key_metric`, `local_epochs` (reported only); fedstats: `kind`, `data_dir`, `sites`, `csv_format`, `columns`); overridable with `--check` |
| `[harbor.*]` | Overrides merged into the template's `task.toml`, e.g. `[harbor.agent] timeout_sec` |

An ad hoc `pair` is the same input without a folder: the SDK from `--sdk`, the
prompt from `--prompt`, the job folder as `source`, the template from
`--template`, and checks from `--check`.

### Run folder: `jobs/{run}/`

```text
jobs/{stamp}-{task}-{agent}-{id}/
├── report.md                     the comparison
├── task_input.json               which task input or pair produced this run
├── sdk.lock.json                 which SDK build it used, the analysis plugin, and which skills were injected or excluded
├── bench/                        full report (agent-skills-bench result root and reports)
├── diagnostics.log               background diagnostics output, when enabled (bench/diagnostics_status.json: running, finalizing, done, failed)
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
