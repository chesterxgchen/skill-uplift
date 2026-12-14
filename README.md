# skill-uplift

**Find out whether your SDK's agent skills actually help coding agents, and why.**

skill-uplift runs the same task twice with a coding agent such as Claude Code or
Codex: once with your SDK's skills installed and once without. Everything else
is identical. It checks what the agent really produced, then reports the
difference: success rate, time, tokens, cost, and the evidence behind each
result.

## Why you need it

Agent skills are instructions that tell a coding agent how to use your SDK.
Whether they help is hard to know:

- **Reading a skill doesn't tell you if it works.** A skill can be correct and
  still not be picked up, be picked up for the wrong task, or send the agent
  down a slower path.
- **A single successful demo proves little.** The agent may have succeeded
  after several failed attempts, or may have succeeded just as well without the
  skill. Without a baseline, you can't tell the skill's contribution from the
  agent's own ability.
- **Agents report success they didn't achieve.** "Converted and validated" in
  the agent's summary is not the same as a job that actually ran.
- **Skills can hurt.** They add instructions the agent must read, which costs
  tokens and time. A skill that doesn't improve outcomes is a net cost.
- **Results drift.** Agents, models, and your SDK change every few weeks. A
  skill that helped last release can stop helping or start misleading.

skill-uplift turns "the skills seem to help" into a measured comparison you can
repeat on every SDK revision, agent, and model.

## What you get

- **A fair comparison.** Both runs use the same container image, SDK build,
  prompt, agent, and model. The only difference is whether the skills are in
  the agent's skills folder, so the difference in results is the skills'
  effect: their *uplift*.
- **Checked outcomes, not claims.** After the agent finishes, a verifier
  inside the same container checks the actual result. For NVFLARE: the
  original code is untouched, an NVFLARE job was created (with skills, under
  the skills' file names `client.py` and `job.py`), a federated
  simulation finished with the expected sites and rounds, and, where a task
  asks, the deployed server picks the best model by the right metric. Checks
  read what was deployed, so any correct solution passes, not only the one a
  skill prescribes.
- **Cost and speed, not only pass/fail.** Agent time, tokens, and cost for each
  arm, so you can see when a skill buys quality with extra cost, or saves both.
- **Evidence for each trial.** Generated files, SDK logs, and full agent logs
  are kept, so you can see *why* a run failed or took longer and fix the skill.
- **Reproducible results.** Every run records the SDK revision, wheel hashes,
  skill list, agent version, and model, plus the exact task it ran.
- **Any SDK.** The engine knows nothing about a specific SDK. Each SDK is a
  plugin folder; NVIDIA FLARE is the first.
- **Scale when you need it.** Runs use [Harbor](https://github.com/harbor-framework/harbor),
  so repeated attempts can run locally in Docker or in parallel on cloud
  sandboxes.
- **No setup beyond signing in.** It uses the Claude Code or Codex login you
  already have.
- **Nothing you own is modified.** Your SDK checkout is only read, and your
  task definitions are never written. Each run gets its own folder.

## When to use it

- Before merging a new skill or a skill change: does it help on the tasks it
  targets?
- Before a release: do the skills still help with the new SDK revision?
- When agents or models change: is the uplift still there for Claude Code and
  Codex?
- When a user reports the agent struggled: reproduce their prompt and project
  with and without skills.

## How it works

**One task** (`uplift run`):

```mermaid
flowchart LR
  IN["<b>Your input</b><br/>prompt + starting project<br/>(task folder or pair)"] --> GEN
  SDK["<b>SDK plugin</b><br/>build recipe · task template<br/>report labels"] --> GEN
  GEN["Generate this run's task<br/>jobs/{run}/task/ + skills/"] --> G
  G["Skill gates<br/>SkillEvaluator Tier-1<br/>(before the trials; reported, not scored)"] --> B
  G --> W
  B["baseline<br/>agent alone"] --> VB["verifier checks<br/>the real result"]
  W["with_skills<br/>agent + SDK skills"] --> VW["verifier checks<br/>the real result"]
  VB --> R["jobs/{run}/report.md<br/>side-by-side comparison"]
  VW --> R
  G --> R
```

**Several tasks against one SDK build** (`uplift sweep`):

```mermaid
flowchart LR
  P["Prepare the SDK once<br/>wheel + skills, cached"] --> SG["Skill gates once<br/>sweeps/{sweep}/skill_gates.json"]
  SG --> T1["uplift run task 1<br/>(one-task flow above)"]
  SG --> T2["uplift run task 2"]
  SG --> TN["uplift run task N"]
  T1 --> J["jobs/{run}/report.md<br/>one per task"]
  T2 --> J
  TN --> J
  J --> S["sweeps/{sweep}/summary<br/>.md · .html · .json"]
```

Tasks run `--parallel` at a time (default 2), each exactly as in the one-task
flow, except that a task takes its skill gates from the sweep's single scan
instead of scanning. The summary combines every run into one table and HTML page.

Both arms use the same image, SDK build, prompt, project, agent, and model.
Web search follows the SDK source the run prepared (`source.type` in
`sdk.lock.json`). It stays on only for the latest release, which a profile with
`source.release_package` (NVFLARE) uses when no `--ref`, `--sdk-repo`, or
`SDK_REPO` is given. For any other source (a ref, a checkout, or prebuilt
wheels) the agents' web search and fetch tools are off in both arms, so an agent
cannot look up released copies of the skills under test. The shell keeps network
access (for package installs).
See [docs/design.md](docs/design.md) for the reasoning and
[docs/architecture.md](docs/architecture.md) for each stage.

## Quick start

```bash
uv tool install "harbor==0.27.0" --python 3.12      # once
ln -s "$PWD/bin/uplift" ~/.local/bin/uplift          # once: `uplift` on your PATH

# A task from the catalog (the run's own agent judges: reviews the code and suggests fixes)
uplift run convert-pytorch --agent claude --attempts 3

# Codex, judged by Claude (one judge to compare agents); or --judge none (no model calls)
uplift run convert-pytorch --agent codex --judge claude

# Your own prompt and job folder, no task folder needed
uplift run pair --sdk nvflare --prompt my-prompt.txt /path/to/my-job --agent codex
```

`uplift` is the one command; it works from any folder and writes under this
repository (`jobs/`, `sweeps/`). A **run** is one task, both arms (a folder
under `jobs/`); a **sweep** is several tasks (a folder under `sweeps/`).

| Command | What it does |
|---|---|
| `uplift run TASK` | One task, with and without the SDK's skills |
| `uplift sweep [TASK ...]` | Several tasks against one SDK build, then one summary |
| `uplift report RUN\|SWEEP` | Rebuild a run's reports or a sweep's summary; `uplift report RUN RUN ... --out FILE` combines runs |
| `uplift rescore RUN --gates\|--models\|--code-review` | Redo one measurement of a run (skill gates, model quality, code review), then rebuild its reports |
| `uplift diagnose RUN` | Opt-in root-cause agent for a run |
| `uplift sdk prepare` | Build an SDK revision's wheels and skills ahead of time (runs do it on demand) |

`uplift COMMAND --help` shows each command's options.

Without `--ref`, `--sdk-repo`, or `SDK_REPO`, a run tests the SDK's latest
release: the wheel from PyPI (NVFLARE: `nvflare`) and the skills from the git tag
of the same version in the SDK checkout (`~/projects/NVFlare`). With any of them,
the first run builds the wheel from that ref and takes the skills from the same
commit. Either way the wheel and the skills are one version, and both are cached. Each run then writes `jobs/<stamp>-<task>-<agent>-<id>/report.md`.

To test one SDK commit across several tasks, run them all and get one table
(pass rate per arm, agent time, token and cost changes, and the with-skills
checks that did not always pass):

```bash
uplift sweep --agent codex --ref 8587f97            # default task set; or name tasks
uplift sweep --agent codex --ref 8587f97 --parallel 3 fedstats-tabular convert-pytorch
uplift sweep --agent codex --ref 8587f97 --diagnose  # also run root-cause diagnostics (optional)
uplift sweep --agent codex --ref 8587f97 --judge none   # no judge: metrics and rule-based fixes only
```

The summary is written to `sweeps/<YYYY-MM-DD__HH-MM-SS>-<agent>-<id>/` as `summary.md`, `summary.html` and `summary.json`, with `sweep.json` (settings and run folders), `sweep.log` (the console), `skill_gates.json` and `skill_gates.log` (the skill gates scan, once before the tasks) and each task's log under `logs/`. The task runs themselves stay in `jobs/` as before; sweeps are kept out of it because Harbor's tools read every folder there as a Harbor job. To rebuild it: `uplift report sweeps/<sweep>`; to combine
runs from several sweeps: `uplift report jobs/<run> jobs/<run> ... --out FILE`.

The summary starts with **Issues**: problems to act on, found across all runs,
each with its impact, the trials that show it and where the fix belongs (skill,
NVFLARE SDK or harness). From the runs' recorded evidence: with-skills checks
that failed (for a source edit, which files), agent or infrastructure failures,
results that could not be scored, and a converter opened before the one the
agent used. Then the runs' suggested fixes, merged by the judge after the sweep
(one call, the same judge as the runs; saved beside the summary as
`summary.issues.json`)
so the same problem seen in several runs is one issue. `uplift report` reuses
that merge while the runs' suggestions are unchanged, and otherwise lists them
per run; it never calls a model.

## Inputs: where the prompt and the job folder go

There are two ways to say what to run.

**1. A task in the catalog**, for tasks you run repeatedly. The catalog has
tasks for each NVFLARE workflow skill (Auto-FL tasks are not included yet):

| Task | Skill under test |
|---|---|
| `tasks/nvflare/convert-pytorch` | `nvflare-convert-pytorch` |
| `tasks/nvflare/convert-pytorch-custom-aggregator` | `nvflare-convert-pytorch` (with a custom aggregator) |
| `tasks/nvflare/convert-lightning` | `nvflare-convert-lightning` |
| `tasks/nvflare/convert-huggingface` | `nvflare-convert-huggingface` |
| `tasks/nvflare/convert-huggingface-factory` | `nvflare-convert-huggingface` (Trainer built by a factory, chained `.train()`) |
| `tasks/nvflare/convert-huggingface-train-only`, `-loss-only`, `-wer` | `nvflare-convert-huggingface` (best-model selection: none, lowest loss, lowest WER; offline) |
| `tasks/nvflare/fedstats-tabular`, `-no-header`, `-v2`, `-no-header-v2` | `nvflare-fed-stats` (tabular data: with or without a header, one file or train/valid per site) |
| `tasks/nvflare/fedstats-image` | `nvflare-fed-stats` (image data) |

A task is a small folder under `tasks/<sdk>/` (see [tasks/README.md](tasks/README.md)):

```text
tasks/nvflare/convert-pytorch/
├── task.toml      which SDK, where the starting project is, check settings
├── prompt.md      the prompt, given to the agent as written
├── source/        the starting project (code and data)
└── tests/         optional extra checks for this task
```

```toml
# tasks/nvflare/convert-pytorch/task.toml
sdk = "nvflare"
source = "./source"            # or: source = { sdk_path = "examples/…" } for a project in the SDK
setup = "pip install --no-cache-dir -r requirements-train.txt --extra-index-url https://download.pytorch.org/whl/cpu"

[checks]
sites = 3
rounds = 3
```

**2. Ad hoc with `pair`**, for trying a prompt on a project without creating a
task:

```bash
uplift run pair --sdk nvflare --prompt prompt.txt /path/to/job-folder --check sites=3
```

In both cases the agent works in `/workspace`, with your project at
`./source`. Write the prompt as a user would, without mentioning the skills.
The harness never changes the prompt: the task's `instruction.md` is your
prompt file byte for byte, line endings included (Harbor may still normalize
line endings when it hands the text to the agent).
Runs are unattended, so each prompt in `tasks/` ends with an authorization to
install needed dependencies after an audited install plan (agent-skills-bench's
`--unattended-dependency-install` text). Add the same paragraph to your own
prompt if the agent may need to install packages; without it, an agent that
asks before installing waits for an answer that never comes.

The project is copied into the container image as it is, except for files that
commonly hold secrets (`.env`, key files, `.ssh/`, …); see
[What gets copied](tasks/README.md#what-gets-copied).

## Options

For `uplift run`; `uplift sweep` passes them to every task.

| Option | Default | Meaning |
|---|---|---|
| `--agent claude\|codex` | `claude` | Agent CLI to run (`nop` runs nothing and `oracle` runs the task's reference solution; both run only the baseline arm, to check the setup) |
| `--model MODEL` | agent default | Model; Codex's default comes from `~/.codex/config.toml` |
| `--judge auto\|claude\|codex\|none` | `auto` | The judge. `auto`: the run's own agent and model, so no other provider is needed (Claude is not available everywhere). `claude` or `codex`: that judge for every agent, to compare agents on one scale (the summary flags runs judged differently). After the trials it does the blind code review (code quality, weight 0.06 of the overall score; never pass/fail, the outcome or the cost measures) and the suggested fixes for the Why. Claude runs without tools on the host; Codex in a container with no tools, and with the same credentials and endpoint as `--agent codex` (`codex login`, else `OPENAI_API_KEY`; `OPENAI_BASE_URL` and the provider settings of `config.toml`, not its MCP servers). `none`: deterministic metrics and rule-based fixes only. Skipped for `nop` and `oracle`; a failed judge never fails the run |
| `--judge-model MODEL` | the run's model (`auto`); `claude-opus-5-5` (Claude); the CLI's default (Codex) | The judge's model |
| `--attempts N` | 3 (1 for `nop`, `oracle`) | Attempts per arm. One attempt is too noisy to compare arms |
| `--env TYPE` | `docker` | Where trials run: `docker`, or a Harbor cloud provider such as `daytona` or `modal` |
| `--concurrent N` | 2 | Trials run at the same time per arm |
| `--check KEY=VALUE` | from the task | Override a check setting, e.g. `--check rounds=3` |
| `--ref REF` | latest release | SDK revision to build and test, with its own skills |
| `--sdk-repo PATH` | latest release | SDK checkout to build from (or set `SDK_REPO`); its ref defaults to the profile's `default_ref` |

## Output

```text
jobs/20261206_153000-convert-pytorch-claude/
├── report.md          short summary (re-create with: uplift report <folder>)
├── bench/             full report: benchmark_insights.md, metrics_report.md/.html, reports/scenario_report.md
├── task/              the exact Harbor task that ran: prompt, project, Dockerfile, checks
├── task_input.json    which task input or pair produced it
├── why.json           phase breakdown per trial and suggested fixes (from report)
├── why_judge.json     the judge's suggested fixes for the Why
├── sdk.lock.json      SDK revision, wheel hashes, skill list
├── baseline/          one folder per trial: result, agent logs, verifier checks and evidence
└── with_skills/
```

`report.md` shows, for each arm: the success rate of each check, the mean
graded outcome and overall scores (0-1), agent time, tokens, cost, and errors,
followed by a one-line summary of every trial and each trial's graded parts
with the reason for every deduction (for example "privacy: no
StatisticsPrivacyFilter on statistics results"). See
[Graded scores](docs/design.md#graded-scores-outcome-first-then-cost-and-code).

Code quality in the overall score comes from deterministic metrics (lines,
branching complexity, custom framework subclasses) unless a blind agent review
is recorded. The judge decides only this part (weight 0.06): checks, the outcome,
time, tokens, commands and retries are measured, not judged. The review runs
by default with the judge (`--judge`, default `auto`: the run's own agent and
model; `--judge claude` or `codex` grades every agent on one scale); it gets the task prompt and every
trial's code. The judge never runs with tools on the host: Claude runs with no
tools, MCP servers or host settings, from an empty folder; Codex runs in the
diagnostics container. Each result records its judge and model, and the sweep
summary says when runs were judged differently. To redo it on a finished run:

```bash
uplift rescore jobs/<run> --code-review   # writes jobs/<run>/code_review.json, then refreshes the reports
```

`bench/benchmark_insights.md` is the full report, produced by the analysis
carried over from agent-skills-bench: run identity and status, which skills
the agent inspected and used, validation metrics found in the run's output
(for NVFLARE: AUROC and other aggregated metrics), FL workflow and job run
status, quality gate (including this tool's checks), output changes and
structure, generated-code quality signals, activity (file reads, searches,
compile checks, skill calls), cost and token comparison, and a "why" analysis
of time and token differences. `bench/metrics_report.html` opens with All
Trials: every trial of both arms, with arm averages and, per trial, its checks,
graded scores, cost and why it failed or lost points (the engine's own analysis
covers one trial per arm). Charts follow.

Root-cause diagnostics are optional: `uplift diagnose jobs/<run>` for one run,
or `uplift sweep --diagnose` for every task in a sweep. Each run uses an
investigator agent for several minutes, plus its API tokens.

A trained model the evaluator cannot measure shows model quality as
n/a, with the reason, not 0. An example is a vocabulary built in code but never
saved as `vocab.json`. That trial's outcome and overall are n/a; the run's
averages cover the measured trials and say how many, e.g. `(2 of 3 measured)`.
Runs keep the evaluator they were created with; to
re-score an older run, copy the new `model_eval/` into its `task/` folder and
run `uplift rescore jobs/<run> --models`.
Use `harbor view jobs/` to browse trials and agent conversations.

**Skill gates.** Every run also checks the skills it injects with
[SkillEvaluator](https://github.com/NVIDIA/SkillEvaluator) Tier-1 (static
checks: security, secrets, PII, license, quality and more; no LLM, no API key),
pinned at 1.4.0 in a container, before the trials (never alongside them). Results go to
`jobs/<run>/skill_gates.json`, a Skill gates section in `report.md`, and the
sweep summary's Skill gates and Needs attention sections. An incomplete gate
names the references the scanner could not resolve (file:line and the names on
that line). A failed gate warns;
it never changes scores, pass rates or exit codes. Each skill gets a **security** verdict (security scan,
secrets, code risk, PII, Unicode smuggling, dependency audit, code integrity) and
a **quality** verdict (schema, quality score 0-100, script lint, license, harness
compatibility). The first run builds the gate image (a few minutes). A sweep
scans its prepared skills once before its tasks (`sweeps/<sweep>/skill_gates.json`),
and each run copies its results from that scan, errors included, without
scanning. A standalone run scans before its trials (cached per skill content and
day). Ctrl-C during a scan stops the run or sweep before any trial. To scan
again (for example after a Docker error): `uplift rescore jobs/<run> --gates`. See
[Skill gates](docs/design.md#skill-gates-skillevaluator-tier-1-on-every-run).
Each gate finding carries SkillEvaluator's suggested fix.

**Why the arms differ.** `report` also puts every agent action of every trial
in one phase (read skills, explore, install, write, run and validate, recover,
other) and writes `jobs/<run>/why.json`. Commands and retries per phase add up
to the summary's own counts. `report.md` gets a "Why the arms differ" section:
which phases account for each measure that got worse with skills (time,
tokens, commands, retries; time and tokens start from the measured difference
and say how much the phases leave unattributed),
the recovery loops with their error class, and **suggested fixes**. Each fix
names a target (skill, SDK, task or harness) and cites its evidence; gate
findings join them. The rule-based fixes need no model; the judge (the same
`--judge` as the code review, after the report) adds up to four more, each
citing evidence and marked "Hypothesis:" when the cause is not established
(`jobs/<run>/why_judge.json`; redo with `uplift rescore jobs/<run> --fixes`). The full report's trial table shows a
bar per trial of its commands by phase. Suggestions are text only:
skill-uplift never edits skills. In the sweep summary, the title is fixed
("Skill uplift summary"), each arm's board shows its pass count, and every
Needs attention item says what to do and links to the task's report and to the
gate card. A fix seen in several tasks shows once, with the tasks under it. Items are grouped by where the fix goes
(Skill, NVFLARE SDK, Harness), then failed security gates, then scores and cost,
then other skill gate states.
Reported, never scored. See
[Why an arm differs](docs/design.md#why-an-arm-differs-a-phase-breakdown-of-every-trial).

## Repository layout

The repository keeps three things apart: the tool, what you ask it to run, and
what each run produces. [docs/architecture.md](docs/architecture.md#system-components)
describes each component and module.

```text
skill_uplift/         tool: engine (SDK builds, task generation, reports)
  adapters/             Harbor run -> full-report input
  analysis/             full report engine (from agent-skills-bench)
  agents/               Harbor agent subclasses (Codex)
sdks/<name>/          tool: one plugin per SDK
  profile.toml          how to build the SDK and where its skills are
  templates/<name>/     Harbor task templates (NVFLARE: train, fedstats): Dockerfile, verifier, defaults
  plugin.py             report labels and per-trial summaries
bin/                  uplift (the command), and the scripts it runs: run.sh, sweep.sh, prepare-sdk.sh, diagnose.sh, credential discovery
docker/investigator/  sandbox image for diagnostics
docker/skill-gates/   SkillEvaluator Tier-1 image for skill gates

tasks/<sdk>/<task>/   inputs: the task catalog (read only during runs)
tests/                unit tests

.cache/sdk/           produced: SDK builds, one per revision (git-ignored)
jobs/                 produced: one folder per run (git-ignored)
```

## Requirements

- Docker, Python 3.11+, and `uv` (the scripts run the tool with `uv run`, which
  installs its one dependency, PyYAML, from `pyproject.toml`; tests:
  `uv run --group dev python -m pytest tests`)
- Harbor 0.27.0
- For each SDK, its source checkout or wheels, as named in `sdks/<name>/profile.toml`
- Claude Code and/or Codex signed in on this machine:
  - Claude Code: an API-key or subscription login (macOS Keychain, `~/.claude.json`,
    or `~/.claude/.credentials.json`), or `ANTHROPIC_API_KEY` / `CLAUDE_CODE_OAUTH_TOKEN`
  - Codex: `codex login` (`~/.codex/auth.json`) or `OPENAI_API_KEY`; your
    `~/.codex/config.toml` settings apply

## Status

Working: NVFLARE SDK builds, task generation, credential discovery,
verifiers (conversion and federated statistics), paired runs with Claude Code
and Codex, and agent-skills-bench's full report from those runs, including
pass@k and paired deltas over `--attempts`, and agent-driven diagnostics
(root-cause analysis of with-skills regressions and code-quality evaluation,
run by `uplift diagnose` in a sandbox container; opt-in). Not yet done:

- scenarios: one file for agents × models × tasks (repeated attempts of one
  pair already give pass@k and paired deltas)
- capture inside the container with the SDK's capture spec
- a second SDK

## Documentation

- [Design](docs/design.md): goals, decisions, how this differs from SkillEvaluator, roadmap
- [Architecture](docs/architecture.md): components and code layout, task generation, verifier scores, run folder format
- [Adding an SDK](docs/adding-an-sdk.md): profile, task template, verifier, report plugin

skill-uplift is the Harbor-based successor to
[agent-skills-bench](https://github.com/chesterxgchen/agent-skills-bench).

## License

Apache License 2.0. See [LICENSE](LICENSE).
