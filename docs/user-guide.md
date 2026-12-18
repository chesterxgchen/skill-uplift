# skill-uplift user guide

How to run skill-uplift, what goes in, and how to read what comes out. For the
reasoning behind each choice see [design.md](design.md); for the stages and
modules see [architecture.md](architecture.md).

- [Install](#install)
- [Commands](#commands)
- [Inputs: the prompt and the starting project](#inputs-the-prompt-and-the-starting-project)
- [Options](#options)
- [SDK source](#sdk-source)
- [Output folders](#output-folders)
- [Reports](#reports)
- [Redo one measurement](#redo-one-measurement)

## Install

```bash
uv tool install "harbor==0.27.0" --python 3.12      # once
ln -s "$PWD/bin/uplift" ~/.local/bin/uplift          # once: `uplift` on your PATH
```

Without the link, use `bin/uplift` or the scripts it runs; see
[Commands](#commands).
Requirements are listed in the [README](../README.md#requirements).

## Commands

`uplift` is the one command; it works from any folder and writes under this
repository (`jobs/`, `sweeps/`). A **run** is one task, both arms (a folder
under `jobs/`); a **sweep** is several tasks (a folder under `sweeps/`).

| Command | What it does |
|---|---|
| `uplift run TASK` | One task, with and without the SDK's skills |
| `uplift sweep [TASK ...]` | Several tasks against one SDK build, then one summary |
| `uplift report RUN\|SWEEP` | Rebuild a run's reports or a sweep's summary; `uplift report RUN RUN ... --out FILE` combines runs |
| `uplift rescore RUN --gates\|--models\|--code-review\|--fixes` | Redo one measurement of a run, then rebuild its reports |
| `uplift diagnose RUN` | Opt-in root-cause agent for a run |
| `uplift sdk prepare` | Build an SDK revision's wheels and skills ahead of time (runs do it on demand) |

`uplift COMMAND --help` shows each command's options.

**Without `uplift` on your PATH.** Use `bin/uplift` from this repository, or
the script each command runs. The scripts take the same options; `uplift` only
adds two conveniences: it resolves a catalog task name such as
`convert-pytorch` to its folder, from any folder, and it makes `--sdk-repo` and
`--out` paths absolute. The scripts do neither: give `run.sh` the task's
folder, and run the scripts from this repository.

| `uplift` command | Script |
|---|---|
| `uplift run convert-pytorch [options]` | `bin/run.sh tasks/nvflare/convert-pytorch [options]` (a task folder, not a name) |
| `uplift run pair ...` | `bin/run.sh pair ...` |
| `uplift sweep [TASK ...] [options]` | `bin/sweep.sh [TASK ...] [options]` (task names, as with `uplift`) |
| `uplift sdk prepare [options]` | `bin/prepare-sdk.sh [options]` |
| `uplift diagnose RUN` | `bin/diagnose.sh RUN` |
| `uplift report`, `uplift rescore` | no script: `bin/uplift report ...`, `bin/uplift rescore ...` |

For example, the sweep used to test an SDK pull request:

```bash
bin/sweep.sh --agent codex --ref <sha> --parallel 5
```

```bash
# A task from the catalog (the run's own agent judges: reviews the code and suggests fixes)
uplift run convert-pytorch --agent claude --attempts 3

# Codex, judged by Claude (one judge to compare agents); or --judge none (no model calls)
uplift run convert-pytorch --agent codex --judge claude

# Your own prompt and job folder, no task folder needed
uplift run pair --sdk nvflare --prompt my-prompt.txt /path/to/my-job --agent codex

# One SDK commit across the default task set, or named tasks
uplift sweep --agent codex --ref 8587f97
uplift sweep --agent codex --ref 8587f97 --parallel 3 fedstats-tabular convert-pytorch
uplift sweep --agent codex --ref 8587f97 --diagnose     # also run root-cause diagnostics (optional)
uplift sweep --agent codex --ref 8587f97 --judge none   # no judge: metrics and rule-based fixes only
```

Tasks in a sweep run `--parallel` at a time (default 2), each exactly as a
single run, except that a task takes its skill gates from the sweep's single
scan instead of scanning.

## Inputs: the prompt and the starting project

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

The default sweep runs `fedstats-tabular`, `fedstats-image`, `convert-pytorch`,
`convert-lightning` and `convert-huggingface`.

A task is a small folder under `tasks/<sdk>/` (see [tasks/README.md](../tasks/README.md)):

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

**The harness never changes the input.** The task's `instruction.md` is your
prompt file byte for byte, line endings included (Harbor may still normalize
line endings when it hands the text to the agent). Nothing is added at startup
either: the agent sees the prompt, the project and the image the task defines.

Runs are unattended, so each prompt in `tasks/` ends with an authorization to
install needed dependencies after an audited install plan (agent-skills-bench's
`--unattended-dependency-install` text). Add the same paragraph to your own
prompt if the agent may need to install packages; without it, an agent that
asks before installing waits for an answer that never comes.

The project is copied into the container image as it is, except for files that
commonly hold secrets (`.env`, key files, `.ssh/`, …); see
[What gets copied](../tasks/README.md#what-gets-copied).

## Options

For `uplift run`; `uplift sweep` passes them to every task.

| Option | Default | Meaning |
|---|---|---|
| `--agent claude\|codex` | `claude` | Agent CLI to run (`nop` runs nothing and `oracle` runs the task's reference solution; both run only the baseline arm, to check the setup) |
| `--model MODEL` | harness default | Model. The harness default is in `bin/lib/defaults.sh` (Codex: `gpt-6.2-sol`), so a model change in the agent's own settings never changes a sweep; an empty default falls back to the agent CLI's (Codex: `~/.codex/config.toml`) |
| `--judge auto\|claude\|codex\|none` | `auto` | The judge. `auto`: the run's own agent and model, so no other provider is needed (Claude is not available everywhere). `claude` or `codex`: that judge for every agent, to compare agents on one scale (the summary flags runs judged differently). After the trials it does the blind code review (code quality, weight 0.06 of the overall score; never pass/fail, the outcome or the cost measures) and the suggested fixes for the Why. Claude runs without tools on the host; Codex in a container with no tools, and with the same credentials and endpoint as `--agent codex` (`codex login`, else `OPENAI_API_KEY`; `OPENAI_BASE_URL` and the provider settings of `config.toml`, not its MCP servers). `none`: deterministic metrics and rule-based fixes only. Skipped for `nop` and `oracle`; a failed judge never fails the run |
| `--judge-model MODEL` | the run's model (`auto`); `claude-opus-5-5` (Claude); the harness Codex default, else the CLI's (Codex) | The judge's model |
| `--attempts N` | 3 (1 for `nop`, `oracle`) | Attempts per arm. One attempt is too noisy to compare arms |
| `--env TYPE` | `docker` | Where trials run: `docker`, or a Harbor cloud provider such as `daytona` or `modal` |
| `--concurrent N` | 2 | Trials run at the same time per arm |
| `--check KEY=VALUE` | from the task | Override a check setting, e.g. `--check rounds=3` |
| `--ref REF` | latest release | SDK revision to build and test, with its own skills |
| `--sdk-repo PATH` | latest release | SDK checkout to build from (or set `SDK_REPO`); its ref defaults to the profile's `default_ref` |
| `--parallel N` (sweep) | 2 | Tasks run at the same time |
| `--diagnose` (sweep) | off | Root-cause diagnostics for every task |

## SDK source

Without `--ref`, `--sdk-repo`, or `SDK_REPO`, a run tests the SDK's latest
release: the wheel from PyPI (NVFLARE: `nvflare`) and the skills from the git tag
of the same version in the SDK checkout (`~/projects/NVFlare`). With any of them,
the first run builds the wheel from that ref and takes the skills from the same
commit. Either way the wheel and the skills are one version, and both are cached.

`--ref` takes any git revision that the SDK checkout can resolve: a SHA, a
branch or a tag. To test a pull request, fetch its head into the checkout first
and pass the SHA, so the run records exactly what it tested:

```bash
git -C ~/projects/NVFlare fetch https://github.com/NVIDIA/NVFlare.git pull/<N>/head
uplift sweep --agent codex --ref <sha>
```

Web search follows the SDK source the run prepared (`source.type` in
`sdk.lock.json`). It stays on only for the latest release. For any other source
(a ref, a checkout, or prebuilt wheels) the agents' web search and fetch tools
are off in both arms, so an agent cannot look up released copies of the skills
under test. The shell keeps network access (for package installs).

## Output folders

Runs go under `jobs/`, sweeps under `sweeps/`. A sweep's own folder holds its
summary and logs; the runs it started stay in `jobs/`, listed in its
`runs.txt` and `sweep.json`. Sweeps are kept out of `jobs/` because Harbor's
tools read every folder there as a Harbor job.

**A run** (`jobs/<YYYYMMDD_HHMMSS>-<task>-<agent>-<id>/`):

```text
jobs/20261214_070812-convert-pytorch-codex-hcVw/
├── report.md            the run report (rebuild: uplift report <folder>)
├── bench/               the full report: benchmark_insights.md, metrics_report.md/.html, reports/scenario_report.md
├── why.json             phase breakdown per trial and rule-based suggested fixes (from report)
├── why_judge.json       the judge's suggested fixes for the Why
├── code_review.json     the judge's blind code review
├── model_quality.json   host-side model evaluation (tasks that declare it)
├── skill_gates.json     SkillEvaluator Tier-1 results for the run's skills
├── skill_gates.log      the gate scan's log
├── sdk.lock.json        SDK revision, wheel hashes, skill list
├── task_input.json      which task input or pair produced it
├── task/                the exact Harbor task that ran: prompt, project, Dockerfile, checks
├── skills/              the skills injected in the with-skills arm
├── baseline/            Harbor job for the baseline arm
│   ├── config.json        the Harbor job settings
│   └── convert-pytorch__<trial>/   one folder per trial
│       ├── agent/           agent logs and trajectory
│       ├── verifier/        verifier checks and evidence
│       ├── artifacts/       files collected from the container
│       ├── result.json      Harbor's result: reward, exception, timing
│       └── trial.log
└── with_skills/         the same, for the with-skills arm
```

**A sweep** (`sweeps/<YYYY-MM-DD__HH-MM-SS>-<agent>-<id>/`):

```text
sweeps/2026-12-14__07-07-25-codex-DG1i/
├── summary.html         the sweep summary page (open this)
├── summary.md           the same summary as Markdown
├── summary.json         the summary's data
├── summary.issues.json  the judge's merge of the runs' suggested fixes into Issues
├── sweep.json           settings: agent, SDK ref, tasks, run folders
├── runs.txt             the run folders under jobs/, one per line
├── sweep.log            the console
├── prepare.log          the SDK build (wheel and skills) used by every task
├── skill_gates.json     the skill gates scan, once before the tasks
├── skill_gates.log
└── logs/                each task's log: <task>.log
```

The terminal prints the summary's per-task lines and its paths when a sweep
ends. Use `harbor view jobs/` to browse trials and agent conversations.

## Reports

Every report is built offline from the saved folders (no Docker, Harbor or SDK
installation) and can be rebuilt with `uplift report`. Rebuilding never calls a
model: judge results are reused from the files above.

### The run report: `jobs/<run>/report.md`

For each arm: the pass rate of each check, the mean graded outcome, skill
quality and overall scores (0-1), agent time, tokens, cost, commands, retries
and failures; then one line per trial and each trial's graded parts with the
reason for every deduction (for example "privacy: no StatisticsPrivacyFilter on
statistics results"). See
[Graded scores](design.md#graded-scores-outcome-first-then-cost-and-code).

- **Pass** means the verifier's reward is 1: every required check passed.
  "Source unmodified" is reported and costs its part of the overall score, but
  it decides pass/fail only when the task sets `require_source_unmodified = true`.
  Changed input data always fails the trial.
- **Averages of graded scores** cover the trials that were measured and say how
  many when some were not, e.g. `0.98 (2 of 3 measured)`; they are n/a only
  when no trial was measured. A trial without a valid verifier score (an agent
  timeout, for example) scores 0 and stays in the average. A trial whose model
  the evaluator cannot measure (for example a vocabulary whose mapping is neither
  saved as `vocab.json` nor a module-level `*VOCAB` dict in the job's code) is
  n/a itself, with the reason, never 0.
- **Code quality** in the overall score comes from deterministic metrics (lines,
  branching complexity, custom framework subclasses) unless a blind judge review
  is recorded. The judge decides only this part (weight 0.06): checks, the
  outcome, time, tokens, commands and retries are measured, not judged. It gets
  the task prompt and every trial's code, never runs with tools on the host
  (Claude with no tools, MCP servers or host settings, from an empty folder;
  Codex in the diagnostics container), and is recorded with its model.
- **Skill gates**: the security and quality verdict per skill (below).
- **Why the arms differ** (below).

### The full report: `jobs/<run>/bench/`

`bench/benchmark_insights.md` is the full report, produced by the analysis
carried over from agent-skills-bench: run identity and status, which skills
the agent inspected and used, validation metrics found in the run's output
(for NVFLARE: AUROC and other aggregated metrics), FL workflow and job run
status, quality gate (including this tool's checks), output changes and
structure, generated-code quality signals, activity (file reads, searches,
compile checks, skill calls), cost and token comparison, and a "why" analysis
of time and token differences.

`bench/metrics_report.html` opens with **All Trials**: every trial of both
arms, with arm averages (the same rules as `report.md`) and, per trial, its
checks, graded scores, cost, a bar of its commands by phase, and why it failed
or lost points (the engine's own analysis covers one trial per arm). Charts
follow.

### Why the arms differ

`report` puts every agent action of every trial in one phase (read skills,
explore, install, write, run and validate, recover, other) and writes
`jobs/<run>/why.json`. Commands and retries per phase add up to the report's
own counts. Codex commands run in a batch script (code mode) count one by one,
including a list of commands mapped to `exec_command`.

The "Why the arms differ" section shows which phases account for each measure
that got worse with skills (time, tokens, commands, retries; time and tokens
start from the measured difference and say how much the phases leave
unattributed), the recovery loops with their error class and error line (the
most detailed line for that exception from the failing command or the
recovery's later commands, e.g. a config path and value), and the
skills each trial opened, in order.

Then **suggested fixes**, each with a target (skill, SDK, task or harness) and
its evidence:

- **Rule-based**, no model: for example validation that adds commands, or a
  command that failed after following a skill. Skill gate findings join them.
- **The judge's**, up to four (`why_judge.json`). The judge gets each trial's
  result (pass, failed checks, exception, skills opened), the breakdown, the
  task prompt and the skills with line numbers. Its rules: cite evidence; mark a
  cause that is not established "Hypothesis:"; call something a regression only
  when the results show it; a skill or SDK fix must cite a with-skills trial
  (the baseline never reads the skills, so a suggestion citing only baseline
  trials is dropped); never suggest comparing images (both arms share one) or
  telling the agent more (the harness never changes the input); never loosen a
  check.

Suggestions are text only: skill-uplift never edits skills. Reported, never
scored.

### Skill gates

Every run checks the skills it injects with
[SkillEvaluator](https://github.com/NVIDIA/SkillEvaluator) Tier-1 (static
checks, no LLM, no API key), pinned at 1.4.0 in a container, before the trials.
Each skill gets two verdicts:

- **security**: security scan, secrets, code risk, PII, Unicode smuggling,
  dependency audit, code integrity;
- **quality**: schema, quality score 0-100, script lint, license, harness
  compatibility.

| Verdict | Meaning |
|---|---|
| passed | every check in the area passed |
| failed | a check failed, e.g. a high finding; the finding and SkillEvaluator's suggested fix are shown |
| incomplete | no check failed, but the scanner could not analyze everything. Most often it could not resolve a reference: the report lists where (file:line) and the names on that line, so you can tell a missing file from a name the scanner mistook for one (a module, a version, a file the agent generates). When every unresolved name is such a mistake and nothing else is missing, the skill counts as passed, with a scanner note |
| scanner notes | known scanner limits behind a result: false reference misses, a file over about 175 KB reported as obfuscated text (split the file), the scanner's cap on findings |
| error | the scan did not run (see `skill_gates.log`) |

Gates warn; they never change scores, pass rates or exit codes. A sweep scans
once before its tasks and each run copies its results; a standalone run scans
before its trials (cached per skill content and day). The first scan builds the
gate image (a few minutes). Ctrl-C during a scan stops the run or sweep before any
trial.

### The sweep summary: `sweeps/<sweep>/summary.html` and `.md`

The terminal prints one line per task (pass, overall, time, tokens, failures)
and the file paths.

**Issues** are the problems to act on, found across all runs, each with its
impact, the trials that show it and where the fix belongs:

- From the recorded evidence, no model: with-skills checks that failed (for a
  source edit, which files), agent or infrastructure failures, failures with no
  named check, results that could not be scored, and a trial that read more
  than one skill from an SDK-declared group of alternatives (NVFLARE: the
  converters).
- Then the runs' suggested fixes, merged by the judge after the sweep (one
  call, saved as `summary.issues.json`) so a problem seen in several runs is
  one issue.
- Baseline failures are not issues: the baseline is expected to struggle.

`summary.html` (titled "Skill uplift summary"; each arm's board shows its pass
count) has, in order:

1. **Verdict tiles**: pass rate, outcome, skill quality, overall, tokens and
   retries, baseline against with skills, over the tasks measured in both arms.
2. **Needs attention**: the Issues and the per-task flags, grouped, each group
   with its count, in this order: *Fix in Skill*, *Fix in NVFLARE SDK*, *Fix in
   Harness*, *Skill gates* (every gate that did not pass, failed ones first;
   open when one failed, folded otherwise, since the gate cards repeat them),
   and *Scores and cost* (skills below baseline, more tokens, averages over only
   some trials, unscored results).
   *Skill text was cut off* (a skill read the agent's tool shortened) is a Fix in
   Skill item.
   A fix seen in several tasks shows once, with the tasks under it; every item
   links to the task's report and gate card.
3. **Skill gates**: a card per skill.
4. **Uplift matrix**: every task against every measure.
5. **Scores by task** and **Exact numbers**, with the measured count where an
   average covers only some trials.
6. **How overall is weighted** and **Runs**, with links to each report.

`summary.md` has the task table, Issues (numbered, most severe first), tasks
where skills used more tokens, Why the arms differ per task, and Skill gates.

`uplift report sweeps/<sweep>` rebuilds it and reuses the judge's merge while
the runs' suggestions are unchanged (otherwise it lists them per run).

### Reading results

- Three trials per arm is a small sample: differences of about ±0.05 in overall
  or ±20 points in token change are within run-to-run variation. Compare sweeps
  built with the same harness version; rebuild older runs with `uplift report`
  first.
- A judge suggestion is a lead, not a finding: check its cited trial before
  acting on it.

## Redo one measurement

```bash
uplift report jobs/<run>                  # rebuild reports (no model calls)
uplift rescore jobs/<run> --gates         # scan the skills again (e.g. after a Docker error)
uplift rescore jobs/<run> --models        # re-run model evaluation
uplift rescore jobs/<run> --code-review   # the judge's code review again
uplift rescore jobs/<run> --fixes         # the judge's suggested fixes again
uplift report sweeps/<sweep>              # rebuild a sweep summary
```

Runs keep the evaluator they were created with; to re-score an older run with
a new one, copy the new `model_eval/` into its `task/` folder and run
`uplift rescore jobs/<run> --models`.

Root-cause diagnostics are optional: `uplift diagnose jobs/<run>` for one run,
or `uplift sweep --diagnose` for every task in a sweep. Each run uses an
investigator agent for several minutes, plus its API tokens.
