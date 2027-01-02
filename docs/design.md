# skill-uplift design

## Problem

An SDK that ships agent skills needs to know three things about them:

1. **Do they help?** Does a coding agent complete real tasks for this SDK more
   often, faster, or more cheaply with the skills than without?
2. **Why or why not?** Which step got easier or harder: discovering the right
   API, installing dependencies, validating the result, recovering from errors?
3. **Should a skill ship, stay, or be reworked?** A decision needs a rule over
   repeated attempts, not a single run.

A pass/fail score answers the first question only. The explanations are what
make skills better between releases.

The core of the answer is a controlled comparison: the same task, run twice,
where only the skills differ.

```mermaid
flowchart LR
  T["<b>Identical in both arms</b><br/>prompt · starting project<br/>container image · SDK wheel<br/>agent · model"] --> B
  T --> W
  B["baseline<br/>agent alone"] --> VB["verifier<br/>checks the real result"]
  W["with_skills<br/>agent + SDK skills"] --> VW["verifier<br/>checks the real result"]
  VB --> D["Difference = uplift<br/>success · time · tokens · cost<br/>+ evidence for why"]
  VW --> D
```

## Goals

- **Controlled comparison.** Each task runs in two arms that differ only in
  whether the SDK's skills are in the agent's skills folder. Same image, same
  SDK build, same prompt, same agent and model.
- **SDK-neutral engine.** Nothing in the engine names an SDK. An SDK is a plugin
  folder: how to build it, a task template, and how to label its results.
  NVIDIA FLARE is the first plugin.
- **Outcome checked inside the sandbox.** A verifier decides success from what
  the agent actually produced, not from what it reported.
- **Evidence first.** Each trial leaves a self-contained record (rewards,
  checks, workspace changes, SDK logs, agent logs) that the report reads
  offline, without containers or the SDK installed.
- **Reproducible.** Every run records the SDK revision, wheel hashes, skill
  list, agent version, model, and the exact task that ran.
- **Tool, inputs, and runs stay apart.** Running never changes the tool's files
  or the task definitions.
- **No extra setup.** Credentials come from the agents' normal sign-in.

## Non-goals

- Running containers, installing agents, or scaling out. Harbor does this.
- A general agent leaderboard. Tasks exist to measure SDK skills.
- Publication gating. Release evaluation (for NVFLARE, NVIDIA SkillEvaluator
  Tier 3) stays separate; skill-uplift is the diagnostic loop between releases.
  See [How this differs from SkillEvaluator](#how-this-differs-from-skillevaluator).

## Why not just use Harbor?

[Harbor](https://github.com/harbor-framework/harbor) is a general framework for
evaluating agents: it runs a task (a container image, a prompt, and a verifier)
with an agent, any number of times, locally or on cloud sandboxes, and records
each trial. It can also copy skills into the agent's skills folder
(`--skill`). So two Harbor commands already give a with/without pair:

```bash
harbor run -p my-task -a claude-code --job-name baseline
harbor run -p my-task -a claude-code --job-name with_skills --skill ./skills
```

That is exactly how skill-uplift runs. What Harbor leaves to you is everything
around those two commands that makes the comparison trustworthy and cheap to
repeat for an SDK:

```mermaid
flowchart LR
  subgraph BEFORE["skill-uplift · before"]
    direction TB
    P1["Build SDK wheel + skills<br/>from one revision"] ~~~ P2["Generate the task<br/>template + prompt + project"] ~~~ P3["Find credentials<br/>from the agents' sign-in"]
  end
  subgraph HARBOR["Harbor · used as is, twice"]
    direction TB
    H1["Build image"] --> H2["Install agent<br/>+ skills (with_skills only)"] --> H3["Run agent"] --> H4["Run verifier<br/>(skill-uplift's SDK checks)"]
  end
  subgraph AFTER["skill-uplift · after"]
    direction TB
    A1["Pair baseline<br/>vs with_skills"] ~~~ A2["SDK-aware labels<br/>+ evidence"] ~~~ A3["Why analysis · ship rule<br/>(in progress)"]
  end
  BEFORE --> HARBOR --> AFTER
```

| Need | With Harbor alone | What skill-uplift adds |
|---|---|---|
| **Same SDK build and skills in both arms, matching the revision under test** | Build the SDK wheel yourself, copy it into each task's Docker context, copy the skills from the same revision, and keep all three in sync by hand | `prepare` builds the wheel and extracts the skills from one revision (`git archive`; the checkout is only read), caches them by commit, and records both in `lock.json` |
| **Many prompts and projects for one SDK** | Each Harbor task is a full folder: Dockerfile, verifier, settings. Ten tasks means ten copies to maintain | One task template per SDK; a task is just a prompt, a starting project, and check settings. The Harbor task is generated per run |
| **Try a prompt on a project right now** | Create a task folder first | `run.sh pair --prompt FILE JOB_DIR` |
| **Know whether the SDK result is real** | Write a verifier per task | A reusable SDK verifier (for NVFLARE: source untouched, an NVFLARE job created, simulation finished with N sites and R rounds, found wherever the agent put it), configured per task, plus evidence capture for the report |
| **Compare the arms** | Two separate job summaries. Pairing trials, computing deltas, and comparing time, tokens, and cost is up to you | `report` pairs the arms and shows success per check, time, tokens, cost, and errors side by side, labelled for the SDK |
| **Explain why an arm did better** | Raw agent logs per trial | Evidence captured for SDK-aware analysis; a phase breakdown of every trial, with suggested fixes ([Why an arm differs](#why-an-arm-differs-a-phase-breakdown-of-every-trial)) |
| **Decide whether a skill ships** | Not covered | Ship/keep rule over repeated attempts (roadmap) |
| **Run with the login you already have** | Export credentials yourself. A Claude subscription login lives in the macOS Keychain as JSON; Codex needs an explicit model and, for ChatGPT workspace accounts, policy cache files Harbor does not upload | Credential discovery from the agents' normal sign-in; Codex default model from the harness defaults (`bin/lib/defaults.sh`), else `config.toml`; a small Codex agent subclass that adds the cache files |
| **Reproduce or audit a run later** | Harbor records the agent and trial results, not which SDK build or skill set went in | Each run folder keeps the generated task, the task input, and the SDK lock file |

In short: Harbor answers *"how did this agent do on this task?"*.
skill-uplift answers *"did this SDK's skills help, on this SDK revision, and
why?"*, and uses Harbor for every step that is not specific to that question.

### Why not something else instead of Harbor?

Building our own runner (as agent-skills-bench did) means maintaining container
builds, agent installation, agent CLI changes, and credential mounts: the part
of agent-skills-bench that needed the most upkeep, about a third of its code.
Harbor maintains about 60 agent adapters, local and cloud sandboxes, repeated
attempts, a sandboxed verifier, and a standard task format. Building on it lets
this project stay small and focus on SDK skills.

The dependency is contained: Harbor is pinned (`harbor==0.27.0`), and only
`skill_uplift/loaders/harbor.py` reads Harbor's output, so an upgrade or a
different runner changes one module.

## How this differs from SkillEvaluator

> **SkillEvaluator** asks: *is the skill well written, and does the agent follow it?*
>
> **skill-uplift** asks: *does the user end up with a working result because of the skill?*

Both can compare runs with and without a skill (SkillEvaluator's Tier-3
reports lift and resource deltas). They differ in the evidence and the
grader: SkillEvaluator's Tier-1 checks on the skill files are mostly static
and deterministic, and its live evaluation (Tier-3) grades the agent's
transcript and outputs with a model, across many cases; skill-uplift executes
what the agent built in the container and decides with deterministic checks,
on a few real projects.

```mermaid
flowchart LR
  SK["Skill change<br/>(SKILL.md, references, assets)"]

  subgraph SE["SkillEvaluator: is the skill right, is it followed?"]
    direction TB
    T1["Tier-1 static checks<br/>security · quality"]
    EV["evals.json cases<br/>agent behavior, model-graded"]
  end

  subgraph SU["skill-uplift: does the skill produce a working result?"]
    direction TB
    G["Skill gates<br/>(runs SkillEvaluator Tier-1)"]
    A["Two arms on the same image<br/>baseline · with skills"]
    V["Verifier<br/>checks the container's final state"]
    R["Reports<br/>scores · Why · Issues"]
    G --> A --> V --> R
  end

  SK -->|every change| T1
  SK -->|every change| EV
  SK -->|"changes to what the agent builds,<br/>releases, new agents or models"| G
  G -.->|runs the same checks, pinned| T1
  R -->|"outcome failure becomes<br/>an assertion"| EV
  R -->|"scanner false positive,<br/>reported upstream"| T1
  R -->|"suggested fix (text)"| SK
```

### Responsibilities

✅ owns it · ➖ partly · ❌ not covered

| Area | SkillEvaluator | skill-uplift |
|---|:---:|:---:|
| Static checks on skill files: security, secrets, PII, license, schema, quality | ✅ Tier-1 | ➖ runs Tier-1 as a gate |
| Agent behavior vs. the skill's intent: loading, workflow, safety | ✅ | ❌ |
| Advice-only tasks (no artifact to run) | ✅ | ❌ |
| Many cases per skill | ✅ | ❌ |
| The result runs and is correct on a real project | ➖ from the transcript | ✅ |
| The skill's effect: with vs. without skills | ✅ Tier-3 lift, model-graded from transcripts | ✅ from the executed result, deterministic checks |
| The skill's cost: time, tokens, commands, retries | ✅ Tier-3 resource deltas | ✅ per trial and per arm, with the phases behind it |
| The SDK under the skill: routing, recipe defaults, runtime errors | ➖ from the transcript | ✅ |
| Why an arm did worse, and where to fix it | ❌ | ✅ |
| A lasting regression check for a found failure | ✅ `evals.json` | ❌ reports it as text |

### How they differ

| | SkillEvaluator | skill-uplift |
|---|---|---|
| **Question** | Did the agent behave as the skill intends? | Did the agent end with a working, correct result? |
| **Evidence** | Transcript and outputs vs. a reference answer and assertions | The container's final state: diff, generated job, simulation, deployed config |
| **Grader** | Mostly a model | Deterministic checks; no model decides a score |
| **SDK** | Judged through the transcript | Built from the revision under test and executed |
| **Breadth** | Many cases, one attempt each | A few tasks, several attempts per arm |
| **Strong at** | Discoverability, safety, workflow, advice-only tasks | Whether it runs; side effects no assertion names; SDK behavior |
| **Blind spots** | Plausible code that does not run; unasserted side effects | Anything without an artifact; correct but unusual solutions a check misses |

Examples from the Hugging Face tasks:

- Without skills, every trial edited the user's `train.py`; with skills, none
  did. No eval assertion asked about it; the workspace diff showed it.
- A trial kept `eval_wer` with `key_metric_mode="min"`. The deployed server
  config proved it selects the lowest-WER model, which exposed a stale rule in
  the skill that an assertion-based eval had encoded as the expected answer.

### How they work together

| When | Use |
|---|---|
| Every skill change | SkillEvaluator: the broad gate |
| A skill change that affects what the agent builds | skill-uplift too |
| Before a release, or when agents or models change | skill-uplift |

1. **skill-uplift runs SkillEvaluator Tier-1 itself**, before the trials, and
   shows its verdicts beside the results (see
   [Skill gates](#skill-gates-skillevaluator-tier-1-on-every-run)). The broad
   gate does not run publicly today, so this keeps it in view. Gates warn;
   they never change skill-uplift's scores, and SkillEvaluator's scores are
   never mapped onto skill-uplift's or averaged in.
2. **Findings flow one way, as text.** An outcome failure found here becomes
   an assertion in the skill's `evals.json`, so the broad gate keeps guarding
   it. A SkillEvaluator false positive found here (for example, a reference it
   cannot resolve) is reported upstream, never suppressed in the harness.
3. **No overlap in tasks.** New skill-uplift tasks are chosen for what only
   execution reveals, not copied from `evals.json`.

### The model judge stays subordinate to execution

The model judge (`--judge`) runs in its own context, even when it is the
same agent as `--agent`: a fresh session with no tools, MCP servers, host
settings or saved session, from an empty folder, seeing only the task prompt
and the trials' code, never their conversations. It stays subordinate to execution: it grades
artifacts (generated code, deployed config, logs), not the transcript; it
answers only what a deterministic check cannot (for example, whether custom
server code really keeps the lowest-loss model); and it is reported
separately and never turns a failed hard check into a pass.

### Skill gates: SkillEvaluator Tier-1 on every run

*Why.* The division of work above assumes SkillEvaluator's gates run on every
skill change. In open-source NVFLARE they currently do not: the Tier-1 premerge
job added in NVFlare PR #5114 is no longer on `main`, and NVIDIA's internal
pipeline (and the `BENCHMARK.md` snapshots it produced) is not something an
outside contributor can run or reproduce. So skill-uplift runs SkillEvaluator's
public, pinned Tier-1 on the skills it tests, every run.

*What runs.* Tier-1 static checks only, with no LLM (`skillevaluator tier1
SKILL --no-llm`): schema, security (SkillSpector), PII, license, code risk,
secrets (Gitleaks), code integrity (Bandit, Semgrep), dependency audit, Unicode
smuggling, quality, script lint and harness compatibility. Not run: the LLM
checks (`--llm`) and Tier-3 (live agent evaluation; deferred: it generates its
own tasks, grades with an LLM judge, takes hours per run, and overlaps with what
skill-uplift measures by execution).

*How* (`skill_uplift/skill_gates.py`, `docker/skill-gates/`):

```text
uplift sweep prepare -> skill-gates --skills (once per skills build) -> tasks
uplift run   materialize -> skill-gates (in a sweep: from the preflight) -> trials -> report
skill-gates  RUN/skills/ (the skills the with-skills arm injects), read-only
             pinned image: base by digest, SkillEvaluator 1.4.0 and SkillSpector
             2.13.7 by commit, Semgrep by version, every Python dependency by a
             constraints file; Gitleaks provisioned at build time
             one container per skill, 4 at a time, as the host user
             cache: .cache/skill-gates/<skill digest>-<image>-<date>.json, per skill
output       RUN/skill_gates.json (a sweep's preflight: SWEEP/skill_gates.json)
```

- **Once per skills build, before the trials.** A sweep scans the prepared
  skills once, right after `prepare` and before any task, into the sweep's
  `skill_gates.json`. Each task takes its results from that file, scan errors
  included, and never scans (`skill-gates RUN --from FILE`); a skill missing
  from it or changed since is an error result, and with no preflight result the
  runs show the gates as not run. A standalone run scans with `--reuse` before
  its trials. No scan ever overlaps a trial, so none can slow one arm. A task
  that excludes some skills takes only its own from the preflight. The cache
  is per skill content, so only a changed skill is scanned again. A manual
  `skill-gates RUN` scans again, and a result with a scanner error is never
  cached, so a retry recovers at once. There is no lock: two standalone runs
  on a cold cache only repeat work, and each cache write is atomic. A cold scan of nine skills takes
  about a minute. The key includes the date, because vulnerability data
  changes even when the skills do not.
- **Docker, not a host install.** Sweeps already need Docker. The base image
  is pinned by digest, the tools by commit, and their Python dependencies by
  constraints files frozen from a working image, so two builds get the same
  scanners. The image tag hashes these files: changing a pin builds a new image
  and starts a new cache. To upgrade, change the pins, build, and refreeze the
  constraints from the new image.
- **Network.** SkillEvaluator reads the skill files and never runs them. Every
  scanner is installed at build time, so the network is used only for
  SkillSpector's vulnerability lookups (OSV.dev), never for packages; without
  it, skills that declare dependencies come back incomplete.
- **Bounded and stoppable.** The image check (1 minute), the image build (20
  minutes) and each skill's scan (10 minutes) have deadlines. On Ctrl-C or
  SIGTERM the scan kills its containers, starts no queued scan and exits with
  the signal's code; `uplift run` and `uplift sweep` then stop before any trial.
- **Security and quality.** Each skill gets two verdicts. Security: the
  security scan, secrets, code risk, PII, Unicode smuggling, dependency audit
  and code integrity. Quality: schema, the quality score (0-100 and grade),
  script lint, license and harness compatibility.
- **Reported, never scored.** A failed gate warns: the summary's Needs
  attention and Skill gates sections, and a Skill gates section in each run's
  `report.md`. Scores, pass rates and exit codes do not change. The summary
  merges identical results; when runs disagree (a scan error, then a pass on
  retry), it shows each result with its runs (task and run ID) and drops the
  headline counts. Runs with no result are listed as not run, and the headline
  says how many.
- **Status per skill:** `passed`, `failed` (with the failed checks and the
  critical and high findings, file and line), `incomplete` (a scanner could not
  finish; the reason is kept, for example references the scanner could not
  resolve), or `error` (no report).
- **Contract.** Only `skill_gates.json` crosses the boundary: skill-uplift
  reads SkillEvaluator's verdicts and never maps them into its own scores.
- **Gate tokens.** None: no LLM runs. Judge tokens never count either: the
  token comparison uses only each trial's own agent usage, as Harbor records it.

## Key decisions

### One command: `uplift`

Users type one command, `uplift`, with six subcommands named for what they
do: `run`, `sweep`, `report`, `rescore`, `diagnose` and `sdk prepare`. It
replaces four shell scripts and eight Python subcommands that had grown one at a
time, each named differently.

- **Two nouns.** A *run* is one task, both arms (a folder under `jobs/`); a
  *sweep* is several tasks (a folder under `sweeps/`). Every command takes one
  of them, a task, or nothing.
- **Grouped by intent.** Run experiments (`run`, `sweep`); rebuild reports
  (`report`, for a run, a sweep, or several runs); redo one measurement of a
  run (`rescore --gates|--models|--code-review`, which then rebuilds the
  reports); investigate (`diagnose`); build an SDK revision ahead of time
  (`sdk prepare`).
- **Same option, same meaning.** `--agent`, `--ref`, `--attempts` and `--judge`
  mean the same wherever they appear.
- **From any folder.** Paths are resolved where the user types them; outputs go
  under the repository. A task can be named (`convert-pytorch`) or given as a
  path.
- **Internal steps stay internal.** `bin/uplift` is a dispatcher. The scripts
  (`bin/run.sh`, `bin/sweep.sh`, `bin/diagnose.sh`, `bin/prepare-sdk.sh`) and
  the Python CLI (`python -m skill_uplift`, including `materialize` and the
  sweep's preflight scan) are its implementation; they still work, but the
  documentation and messages name only `uplift`.

The name is short and says what the tool measures. `skill_uplift` was
awkward to type, and `skills` would collide with the agent-skills installer of
the same name.

### Three layers: tool, inputs, runs

```mermaid
flowchart LR
  subgraph TOOL["Tool · versioned"]
    EN["skill_uplift/ engine"]
    PL["sdks/{sdk}/<br/>profile · template · plugin"]
  end
  subgraph INPUTS["Inputs · read only"]
    CAT["tasks/{sdk}/{task}/"]
    ADH["pair: prompt + job folder"]
  end
  subgraph PRODUCED["Produced · git-ignored"]
    CA[".cache/sdk/"]
    JB["jobs/{run}/"]
  end
  TOOL -- "reads" --> INPUTS
  TOOL -- "writes only here" --> PRODUCED
```

| Layer | Contents | Written by | Changes during a run |
|---|---|---|---|
| Tool | `skill_uplift/`, `bin/`, `sdks/<name>/` (profile, task template, report plugin) | Developers | No |
| Inputs | `tasks/<sdk>/<task>/` (prompt, starting project, check settings), or an ad hoc prompt and job folder | Users | No (read only) |
| Runs | `.cache/sdk/` (SDK builds), `jobs/<run>/` (generated task, results, report) | The tool | Yes (git-ignored) |

Generating the Harbor task into each run folder, instead of preparing task
folders in place, keeps the catalog and the tool clean, lets many runs with
different SDK revisions happen side by side, and leaves an exact record of
what each run executed.

### A task is a prompt, a project, and check settings

Tasks should be cheap to add and easy to review. Everything that is the same
for all tasks of an SDK (base image, SDK installation, verifier, timeouts)
lives once in the SDK's template. A task can still override Harbor settings
(`[harbor.*]`) or add its own checks (`tests/`) when the template's checks are
not enough, for example to compare results with ground truth.

A task's starting project can point into the SDK source (`source = { sdk_path = … }`),
so the project always matches the SDK revision under test, or to a folder next
to the task.

### Two Harbor jobs per run

A run is two Harbor jobs, `baseline` and `with_skills`, rather than one job
with two agent entries. The arm is then explicit in the folder layout, and
each job's own summary is a valid single-arm result.

### Same SDK build in both arms

Both arms install the same SDK wheel. Only the skills differ.

### SDK plugins are data plus optional code

A plugin folder holds:

- `profile.toml`: declarative build data (source, build command, wheel glob,
  skills path)
- `templates/<name>/`: Harbor task templates, each with its own verifier (NVFLARE: `train` for
  conversions, `fedstats` for federated statistics); a task picks one
- `plugin.py` (optional): report labels and per-trial summaries

The engine runs the profile's build command and copies files; it never imports
SDK code. The report resolves `plugin.py` by the SDK id recorded in the run's
`sdk.lock.json`, so an old run folder can be re-reported later. An absent or
unknown id falls back to the generic plugin.

### Verifiers own success, and capture evidence

The verifier runs in the agent's container after the agent finishes and
writes `reward.json` with 0/1 scores (`reward` is the overall pass),
`checks.json` with the facts behind them, and copies of created files and SDK
logs into `evidence/`, which Harbor keeps with the trial.

Capturing evidence in the verifier rather than through fixed artifact paths
matters when skills let the agent choose where to write. The NVFLARE skills
put the simulation workspace in any temporary directory, so the verifier finds
it by its folder layout.

### Checks score the outcome, and accept every correct form

A check reads what was deployed or produced, never the agent's code text, and
passes every form that reaches the correct result. The best-model check reads
the server configuration that the simulation deployed: a negated companion
metric and the source metric with `key_metric_mode="min"` both keep the same
model, so both pass. A check that accepts only the form a skill prescribes
measures conformance to the skill, which is the wrong thing to reward when the
skill itself can be stale. A check's report label names what it really
verifies (for example "Standard best-model selector", since custom
best-round tracking is not recognized). A check's scope stays at the decision
the task tests: the best-model check grades which round the standard selector
chose, by which metric and direction, not how a persistor stores the weights
afterwards. Persistence depends on persistor classes and their file settings;
it gets its own check only if real trials show agents breaking it.

Trials that never gave the agent a fair attempt (agent setup, Docker,
network, provider failures) are reported as infrastructure failures, apart
from agent failures.

### Graded scores: outcome first, then cost and code

A pass/fail reward hides partial results: a baseline that computes correct
federated statistics in its own layout, without privacy protection, scores
the same 0 as one that produces nothing. Each trial therefore gets two graded
scores, from 0 to 1, and the report keeps them apart so a cheap trial never
hides a wrong one.

**Outcome score.** Task-specific. Gates come first: if one fails, the outcome
score is 0. The graded parts follow, weighted toward correctness. Each task
inherits its type's gates and parts from the SDK template and declares any
difference in its `[checks]` settings, so a task never meets a gate or part
that contradicts its own contract:

| Task | Gates | Graded parts (weight) |
|---|---|---|
| Federated statistics, tabular | Job generated; statistics found in any layout; count and mean correct per site | Correct statistics (0.6); privacy protection: the job uses NVFLARE's statistics workflow with its privacy filters, so exact per-site min and max are not published (0.4) |
| Federated statistics, image | Job generated; statistics found in any layout; count and pixel-intensity histogram correct per site (failure count stays informational, as the task prompt does not require it) | Correct statistics (0.6); privacy protection (0.4) |
| ML conversion (`convert-pytorch`, `convert-lightning`, `convert-huggingface`, ...) | Job generated; simulation completed; input data unchanged | Model quality (0.7); best-model selection as the task's `key_metric` expects (0.3) |
| ML conversion with a custom aggregator | As ML conversion, plus the custom aggregator the task requires is deployed | As ML conversion |
| ML conversion without evaluation (`convert-huggingface-train-only`) | As ML conversion | Training completed every round (1.0); model quality and best-model selection do not apply |

*Edits to the user's project* are not a gate and never change the outcome,
the same in both arms so the comparison stays fair; they only cost the small
"source unmodified" part of the overall score (below). The check "source
unmodified" stays in `reward.json` but no longer decides pass/fail, unless the
task sets `require_source_unmodified = true` in `[checks]`. Changed input data
always fails: `input_data_unchanged` (training tasks) and `stats_correct`
(statistics tasks). A trial that modified or deleted
project files is graded as usual, with the edited files named in the report
and counted per arm in the summary. Model quality is measured with the
project as the trial left it. (Since scoring version `graded-4`; trials
verified before `graded-3` that failed the former gate show "re-run needed".)

Since `graded-5`, training input integrity is also an outcome gate, enforced
by both the verifier and the host's task specification. A failed integrity
check gives outcome 0 and excludes the trial from efficiency benchmarks.
When rebuilding an older training run with the host specification, a missing
`input_data_unchanged` verdict fails this gate too; rerun its trials with the
current verifier to establish input integrity.

*When a part does not apply* because the task does not require it (declared
in the task, as for train-only's model quality), it is dropped and the
remaining parts' weights are rescaled to sum to 1, keeping their ratio; the
report names the dropped part. A part the task requires is never dropped: if
it cannot be measured for a reason outside the trial (for example the task's
oracle reference has not been recorded yet), the graded outcome score is
*unavailable* for that run, shown as "n/a" with the reason, rather than
rescaled to a score the trial never earned. Gates and their pass/fail results
are still reported. The overall score follows the same rules.

*Model quality* is measured by the verifier, not read from what the agent's
code reports: the agent's code may log a metric under the same name at a
different stage (for example the incoming global model before local training,
or a client's model after it). The task supplies an evaluation script
(`model_eval/<name>/evaluate.py`) that loads a global model and evaluates it on
a held-out split that only the grader has. The script is grader-owned: it carries its
own copy of the project's model, tokenizer and metric code, imports nothing
from the trial's project, and loads the checkpoint as data (`weights_only`).
Model quality is measured on the host, not in the trial's container (the
trial could have changed the Python packages there): the verifier saves the
final global model, and the model evaluation (`uplift rescore RUN --models` to redo it) evaluates it in a fresh
container built from the task image. A score counts only if the host produced
it. The held-out split and the evaluators live in the template's `model_eval/`,
never uploaded to the trial container
and never in the project the agent sees, so they cannot have influenced
training or tuning. (Data the project already carries, such as a labelled
validation set, may be used by the agent and is not a fair test.) The
evaluation uses the final global model
saved by the same completed simulation the other checks used (the persistor's
output in that simulation's server workspace). The reference is the same
evaluation, on the same verifier-only split, of the oracle run's final global
model (`solution/solve.sh`), stored in the task folder with its metric name
and direction. Within a
tolerance of the reference (2% of its value, at least 0.01) the part scores 1;
it falls linearly to 0 at four tolerances short. A trial whose simulation
saved no loadable global model scores 0 on the part, with the reason.

An evaluator separates a rejected model from one it cannot measure, by exit
code: 1 means it assessed the checkpoint and rejected it (the part scores 0);
4 means the checkpoint is fine but cannot be scored here (for example, the
AMES evaluator cannot encode the holdout when the job's vocabulary is not the
project's and is found neither as a saved `vocab.json` nor in the job's code).
A vocabulary fixed in code, such as the shared alphabet a federated job uses at
every site, is read by `vocab_from_code.py`: the job's modules run in their own
container with no network and nothing of the evaluation mounted, and only the
module-level `*VOCAB` dicts they define come back, as data files the evaluator
checks like a saved `vocab.json`. No trial code runs while the model is scored. A model that cannot
be measured is not a bad model, so it never scores 0. Model quality is still
required, so the outcome and overall scores are n/a, with the cause as the
reason; the passed gates alone never make a perfect score. Any other exit
code (Docker, a Hub outage, a crash) is also n/a. Run and task averages
of outcome, skill quality and overall cover the measured trials only and
say so, e.g. `0.91 (2 of 3 measured)`; they are n/a only when no trial was
measured. Each run keeps the
evaluators it was created with in its `task/` folder.

**Overall score.** The same parts for every task:

| Part | Weight | Measured by |
|---|---|---|
| Outcome | 0.55 | The outcome score (result accuracy) |
| Time | 0.10 | Agent time |
| Tokens | 0.10 | Input plus output tokens |
| Commands | 0.08 | Shell commands the agent ran (the bench engine's `command_count`) |
| Retries | 0.08 | Job runs after the first, plus failed commands that are not job runs (the engine's command-failure analysis; a failed job run counts once, through its rerun); a deduction only |
| Code quality | 0.06 | An agent review of the code the agent created, with deterministic metrics as its evidence (below) |
| Source unmodified | 0.02 | 1 if the trial left the user's project unchanged, 0 if it modified or deleted project files; never part of the outcome |
| Layout | 0.01 | Standard file names and places: the task's convention files (`client.py`, `job.py`), and output where NVFLARE writes it |

**Skill quality** is reported next to the outcome, from time, tokens,
commands and retries in the same ratio as their overall weights. The outcome measures whether the
result is right; skill quality measures how directly the agent got there.
Poor skills show either way: a poor result, or a good result reached through
many commands and random retries, which means the skills were not clear.

*Retries* only take away: a trial with no retries scores 1, and each retry
costs 0.1 (down to 0). Time, tokens and commands have no fixed budget, since
they depend on the dataset and the number of rounds. Each is scored against a
benchmark from the same run: the best (lowest, positive) value among trials,
in either arm, that passed every outcome gate. A qualifying trial scores
benchmark ÷ its own value; a trial that failed a gate scores 0 on all four, so a fast
failure earns nothing and never sets the benchmark. A measurement that is
missing or not positive also scores 0, with the reason. A run with no
qualifying trial, or no bench-engine records, drops these parts (rescaled as
above). Scores are therefore comparable within a run, and across runs only
through their outcome parts.

*Code quality* is judged by an agent, because no person reviews every trial's
code and line counts alone cannot tell necessary code from clutter. It
follows the model-judge rules above:

- **Input:** only the files the agent created or changed, plus the task
  prompt and the deterministic metrics: non-blank, non-comment lines; the
  highest branching complexity of any function; custom framework subclasses
  (`Controller`, `Executor`, ...) where a built-in component exists. Never the
  transcript, the arm, or the skills.
- **Blind and paired:** all trials of a run are reviewed in one session with
  arm names hidden and order shuffled, so the reviewer compares solutions to
  the same task rather than judging each alone.
- **Rubric, 0–1 each, averaged:** fit to the framework (built-in components
  used where they exist), simplicity (no code the task does not need),
  readability, and correctness risks visible in the code (for example a
  swallowed exception or a hardcoded path). Each score cites a file and line.
- **Bounded:** the review moves only the code-quality part (0.06 of the
  overall score); it never changes a gate or the outcome score. Its scores and
  reasons are saved with the run. The review is done by the run's judge
  (`--judge`, default the run's own agent and model: see
  [One judge](#one-judge-selectable-for-code-review-and-suggested-fixes));
  with `--judge none`, or if the judge fails or omits a rubric item for a
  trial, code quality comes from the deterministic metrics alone, scored with
  the same benchmark rule as time and tokens, and the report says so. File
  contents come only from evidence paths checked for links in every component.
- **Consistent:** one judge agent and model for every agent under test, a fixed
  prompt and rubric; the judge and model are recorded with the review.

The weights are fixed for all tasks and recorded with each report (as a
scoring version), so every run is graded the same way. "Success" in the
report still means every check passed (outcome 1). The report adds the mean
outcome, skill quality and overall scores per arm, mean commands and retries,
trials that modified the source, and, per trial, each part's score and the
reason for any deduction (for example "privacy: exact per-site min/max
published").

### Credentials from the agents' own sign-in

By default, `bin/lib/credentials.sh` uses the agent-skills-bench login
sources. For a rotating Claude OAuth token, the host can set
`CLAUDE_CODE_OAUTH_TOKEN_FILE`. The host adapter reads the current token
for each Harbor trial and passes it through the child environment. Claude judges
and investigators also read the file before each launch. The token file
stays on the host.

### Reports reuse agent-skills-bench's analysis through a common structure

Each SDK writes different output, so reporting cannot read SDK output
directly. agent-skills-bench solved this with a common evidence structure (a
result root: run plan plus one record folder per run), producers that write
it, and consumers that read it: an SDK-neutral report engine plus an SDK
report plugin selected by the id recorded in the run. skill-uplift keeps that
design and its code (`skill_uplift/analysis/`, adapted for Harbor records),
and adds one producer: an adapter that writes a Harbor run as a result root.
The adapter knows Harbor's layout and each agent's event format, not any
SDK; SDK-specific capture and interpretation come from the plugin named by the
profile's `analysis_plugin`.

Alternatives considered: depending on agent-skills-bench as a library (the
two repos would have to change together); reimplementing the analysis on
skill-uplift's own evidence first (most work, and parity is hard to prove
without a reference).

**The report engine stays; its inputs come from Harbor.** The copied report
is kept, and everything it reads is taken from what Harbor already writes
rather than from each agent's own output:

- Agent events come from Harbor's trajectory (`agent/trajectory.json`, the
  same format for every Harbor agent, with steps, timestamps, tool calls,
  and token metrics), so every agent is parsed the same way and no agent
  needs its own log parser or timestamp recovery.
- Run status, timing, rewards, and cost come from each trial's `result.json`.
- Details the trajectory lacks (when each tool result came back, progress
  during long commands, provider API time and request IDs, the agent's own
  cost) go in a standard extension file next to `result.json`, filled by a
  small per-agent extractor where an agent provides them.
- The copied runner and image-build code, which duplicate Harbor, are
  removed.

### Why an arm differs: a phase breakdown of every trial

*Status: built (`skill_uplift/why.py`, `why_judge.py`, `trial_report.py`).*

The first question (do skills help) has a number; the second (why or why
not) needs one too. Before this, the full report gave totals and their deltas
for one trial per arm (time, tokens, commands, cost), a tool-use table, and
each failed command with its error. It could say that the with-skills arm took
longer, used more tokens, ran more commands or retried more, but not where that
went.

The engine's agent events record, per step, a timestamp, token usage (new
input, cached input, output) and the tool calls with their results. That is
enough to attribute time, tokens and commands to what the agent was doing, in
every trial, without a model.

*Phases.* Every agent action is assigned to one phase by deterministic rules
on its tool call (paths, programs, and for inline scripts their content):

| Phase | Examples (NVFLARE) |
|---|---|
| Read skills | reads under a skills folder (`SKILL.md`, references, assets), the Skill tool |
| Explore | reads and searches of the project and the installed SDK, `--help`, environment checks |
| Install | `pip`, `uv`, `apt` |
| Write | file edits, heredocs and inline scripts that write files |
| Run and validate | job runs, the simulator, compile checks, tests, inline checks of results and logs |
| Recover | the summary's retries: a failed command that is not a job run, and every job run after the first |
| Other | everything else |

Agents check results with inline scripts (`python - <<'PY'`), so an inline
script is classified by its content: writing files is write; compile checks,
asserts and reading run outputs or logs are run and validate; inspecting the
SDK or the environment is explore. A poll of a running command takes the phase
of the command it polls. Commands and retries use the summary's own counting
(the same engine helpers), so the phases add up to the summary's commands and
retries.

Per phase and trial: time (until the next action), tokens (of the turn that
issued the action: new input, cached input, output), commands and retries.
Time and tokens per phase cover only the tool actions; the time before the
first action and after the last, and the tokens of the final answer, belong to
no phase.

*Why, per measure.* Only what got worse with skills is explained: more time,
tokens, commands or retries. Improvements need no explanation. For each such
measure, the "Why" gives the difference in means per trial and the phases that
account for it. For time and tokens it leads with the summary's measured
difference, then how much the phases account for and how much is outside the
tool actions. Retries are broken down by error class. For example, from the
Lightning run of a five-task Codex sweep: "Commands +5.0 per trial with skills:
-15.7 explore, +10.3 read skills, +9.7 run and validate, +1.0 recover."

- **Skill text carried.** Skill text read early is sent again with every later
  turn. The "Why" estimates it (characters/4 of what was read, re-sent by each
  later turn up to that turn's input) and reports it on its own, because it is
  often why skills cost more tokens without more work.
- **Recovery loops.** A failed job run, write or install opens a loop that
  ends at the next success of the same kind (a job run for a job run,
  otherwise the same program) within 12 commands. Each loop has its error class,
  last error line, command, and its time, tokens and commands. A loop is marked
  when the skills were read before the error, which points at the skill's
  guidance rather than the agent. A failed probe while exploring is a counted
  retry, not a loop.
- **Failed skill-file lookups.** Reads under a skills folder that end in "No
  such file or directory" are listed, with the trials.
- **Failures.** The failed checks and unrecovered errors of each trial are in
  the full report's All Trials section; the "Why" does not repeat them.

*Suggested fixes.* The "Why" ends with fixes for the issues it found, in the
manner of SkillEvaluator's Tier-3 suggestions, from evidence skill-uplift
already has. Each fix names a target (`skill`, `sdk`, `task` for the task or
its environment, or `harness`), a short action, and its evidence.

- **Rules, every run (no model).**
  - The same error after following the skills in at least half the trials
    points at the skill step; an error the baseline also hit in at least half
    its trials points at the task or environment, not the skill. One trial's
    loop is not a pattern.
  - A missing skill file is a skill fix only when that skill cites the exact
    path (from the skill folder, or relative to the citing file such as
    `../assets/job.py`) and its packaged copy lacks the file. Otherwise it is a failed lookup:
    a guessed path, or a shipped file read from the wrong place.
  - Tied to a measure that got worse: validation that adds five or more
    commands (a tradeoff, not a defect); skill text at 25% or more of
    with-skills tokens, from the skill-text and carry-over estimates, both over
    commands that read only skill files (never the whole context of the turn that read it); exploration
    not reduced; installs added.
- **Skill gates.** Tier-1 gives a `suggestion` with almost every finding
  (security and quality, no model). `skill_gates.json` keeps it, the reports
  show a short form, and critical and high findings join the suggested fixes
  with target `skill`.
- **Model suggestions** from the run's judge (see
  [One judge](#one-judge-selectable-for-code-review-and-suggested-fixes)),
  after the report. The judge gets each trial's result (pass, failed checks,
  exception, skills opened), why.json, the task prompt and the run's skill
  files with line numbers. It calls something a failure or regression only
  when the trial results or averages show it; a skill or SDK fix must cite a
  with-skills trial (one citing only baseline trials is dropped); both arms
  share one task image,
  so it never suggests comparing images; and since the harness never changes
  the agent's input, it never suggests telling the agent more. It also
  follows SkillEvaluator's rules: each
  suggestion cites evidence; one whose cause is not established starts with
  "Hypothesis:" and says how to test it; environment problems are not skill
  defects; a guessed skill path is not a missing skill file; a check is never
  loosened so an agent passes; at most four. Suggestions without evidence or a
  known target, or that repeat a rule, are dropped. The result,
  `why_judge.json`, records the why.json it read and its judge, and is shown
  only while that breakdown is current, apart from the rule-based fixes. Judge
  tokens never count.

Suggestions are text in the reports. skill-uplift never edits the skills and
never opens pull requests to them: the suggestions are input for skill changes
made separately, in the SDK's own repository.

*Where it shows.*
- Each run's `report.md`: a "Why the arms differ" section with the phase
  table, recovery loops, failed lookups and suggested fixes (and model
  suggestions with `--judge`); `why.json` holds the data.
- The full report's All Trials table: a bar per trial of its commands by
  phase, scaled to the run's longest trial, with commands and time per phase.
- The sweep summary: one line per task, and Needs attention items that say
  what to do and link to the task's report and gate card; a fix seen in
  several tasks shows once, with the tasks under it. Items are grouped by
  where the fix goes (Skill, NVFLARE SDK, Harness), then failed security gates, then scores
  and cost, then other skill gate states (folded: the gate cards repeat them).

Reported beside the scores, never in them. Everything except the optional
model suggestions is deterministic. Built from the engine's agent events in
skill-uplift's own modules, so the copied report engine stays unchanged.

### One judge: selectable, for code review and suggested fixes

*Status: built (`skill_uplift/judge.py`).*

*Problem.* Two model calls did the same kind of work through two paths, both
opt-in and fixed to Claude: `--judge` on `run` and `sweep` did the blind code
review, and `report RUN --judge` asked for suggested fixes. Agents under test
vary (Claude Code, Codex, and later others such as Pi or OpenCode), and Claude
is not available everywhere.

*Design.*

- **One option, both uses, on by default.** `uplift run` and `uplift sweep`
  take `--judge auto|claude|codex|none`, default `auto`. After the trials the
  judge does both the blind code review (code quality) and the suggested fixes
  for "Why". `uplift rescore RUN --code-review` and `uplift rescore RUN
  --fixes` redo either one later. `report` does not call a model. On by
  default because the fixes are asked for anyway after a run; a call made
  later costs the same.
- **`auto` by default; a named judge to compare agents.** `auto` uses the
  run's own agent and model (from the run's Harbor config), so judging needs no
  provider beyond the one the run already used: Claude is not available in
  every region, so a Claude default would fail there. Within a run both arms
  get the same judge, so the comparison is fair. To compare agents on one
  scale, name one judge (`--judge claude` or `codex`) for every run;
  `--judge-model` chooses its model. An agent with no judge (neither Claude
  nor Codex) needs a named judge or `none`.
- **One mechanism.** One judge module runs both prompts the same way, with the
  same rules: it judges artifacts and evidence, never decides a pass, cites
  evidence, and marks unestablished causes "Hypothesis:". Code review stays
  blind (shuffled, arm hidden); suggested fixes keep their rules (at most four,
  environment problems are not skill defects, checks are never loosened).
- **Sandboxed.** The judge reads untrusted code and transcripts, so it runs
  with no tools: Claude as today (no tools, MCP servers or host settings, from
  an empty folder); Codex, which has no such mode, in the diagnostics
  investigator container (`docker/investigator/`) with only its inputs mounted
  read-only, with the same credentials and endpoint as a `--agent codex` run:
  a copy of the sign-in (`CODEX_AUTH_JSON_PATH`, else `~/.codex/auth.json`),
  else `OPENAI_API_KEY`, plus `OPENAI_BASE_URL` and only the provider settings of `config.toml`
  (`model`, `model_provider`, `openai_base_url`, `model_providers`; no MCP servers, hooks or plugins). It
  runs as the invoking user, so the private staged folder is readable inside. Its tools
  are turned off (commands, code mode, images, web search, MCP servers), so it
  cannot read that sign-in. Codex 0.174 still lists some tools in the request
  for some models (JavaScript `exec`, sub-agents, `request_user_input`, `wait`)
  and no setting removes them; tested live, they cannot read a file or run a
  command ("code-mode host is disabled", also in a sub-agent). Accepted; the copy is removed afterwards, also on SIGTERM. The
  suggested fixes rebuild `why.json` first and are never asked about an older
  breakdown.
- **Recorded.** `code_review.json` and `why_judge.json` record the judge's agent
  and model; the scoring version includes them. A summary warns when code quality was scored differently across runs
  (a judge vs deterministic metrics, or different judges). A summary over runs with
  different judges says so.
- **Never blocks a run.** Without the judge's credentials, or if the judge
  fails, the run still completes: code quality comes from the deterministic
  metrics and the "Why" from its rules, and the report says the judge did not
  run.

*What is sent.* The code review sends the task prompt and each trial's code;
the suggested fixes also send `why.json`, the skills' text and
transcript-derived evidence, to the judge's provider (Anthropic for Claude,
OpenAI for Codex). The agents under test already send the same material to
their providers, so this is not a constraint; comparability is.

*Tradeoffs.*
- **Cost and time.** Two judge calls per run by default; `--judge none` skips
  them. This reverses the earlier choice to keep model suggestions opt-in
  (rejected then for cost and data sent): with `auto` the data goes only to
  the provider the run already used, and one command gives the full report.
- **Self-judging with `auto`.** An agent judges its own runs. Both arms get
  the same judge, so a run's comparison is fair; across agents the judges
  differ, so scores are not on one scale, and the summary says so. A named
  judge keeps one judge's view across agents, at the price of needing that
  provider.

*Migration.* `report` no longer takes `--judge` (it points to
`uplift rescore RUN --fixes`). Earlier `code_review.json` files record Claude
as their judge.

### Issues: what to fix, across a sweep

*Status: built.* The per-run Why and suggested fixes stay inside one run, so a
problem seen on several tasks showed up as several unrelated entries, or not at
all. The sweep summary now opens with Issues: problems, not observations,
merged across runs and ordered by impact.

- **Counted, no model:** a failed with-skills check (for a source edit, the files),
  an agent or infrastructure failure, a result that could not be scored (with
  the reason), and a routing detour: a skill from an SDK-declared group of
  alternatives (`ALTERNATIVE_SKILLS` in the plugin; NVFLARE: the converters)
  opened before the one the agent used. The order skills were opened is
  recorded per trial (`skills_opened` in why.json).
- **Merged by the judge:** the runs' suggested fixes, grouped by one judge call
  after the sweep. An issue must cite the suggestions it merges; one that cites
  none is dropped. The result is tied to the suggestions it read, so a later
  `uplift report` reuses it or, once stale, lists the suggestions per run.
- **Order:** passes lost, then unscored results, then cost, then the judge's
  issues; each names where the fix belongs (skill, SDK, harness).
- Baseline failures are not issues: the baseline is expected to struggle.

### Reports: one question each, rebuilt offline

*Status: built.* Each report answers one question; all are rebuilt from the
saved folders with `uplift report`, without a model call. How to read them is
in the [user guide](user-guide.md#reports).

| Report | Question |
|---|---|
| `jobs/<run>/report.md` | Did the skills help on this task, and why did the arms differ? |
| `jobs/<run>/bench/` | What did each trial do, in full (agent-skills-bench's report, opening with All Trials)? |
| `sweeps/<sweep>/summary.html`, `.md` | Across tasks, what should be fixed, and where? |

Decisions:

- **Averages over measured trials, labelled.** A trial whose model cannot be
  measured stays n/a (model quality is required, so passed gates alone never
  make a perfect score), but it no longer blanks its arm: graded averages cover
  the measured trials and say so, e.g. `0.98 (2 of 3 measured)`, in every
  report and the terminal line. A trial without a valid verifier score scores
  0, so failures stay in the average.
- **Needs attention is grouped, not a list.** Items go under where the fix
  belongs (Skill, NVFLARE SDK, Harness), then failed security gates, then
  scores and cost, then other gate states (folded: the gate cards repeat them).
  Each group shows its count.
- **The judge reasons from results, not averages.** It gets each trial's pass,
  failed checks, exception and skills opened, and may call something a
  regression only when those show it. A skill or SDK fix must cite a
  with-skills trial: the baseline never reads the skills, so a suggestion that
  cites only baseline trials is dropped in code, not only by instruction. It is
  told that both arms share one image and that the harness never changes the
  agent's input, so it does not propose either.
- **Errors keep their detail.** A recovery loop records its error line, or a
  fuller report of the same error: a line that repeats the message and adds
  detail (a config path and value), clipped around it. Source lines
  (`raise ...`, `File "..."`) and generic wrappers that do not repeat the
  message never replace it. The detail is taken from the
  failing command's output or from what the loop's later commands printed,
  such as a log the agent read after the failure.
- **Every command counts.** Codex can run commands from a script (code mode),
  including a list mapped to `exec_command`; each becomes one command. Results
  are matched to commands only when their counts agree, so a truncated batch
  never gives one command another's exit code.
- **Gates explain "incomplete".** SkillEvaluator reports only where a reference
  could not be resolved; the harness reads that line back from the scanned
  skill and records the names on it, so a reader can tell a real missing path
  from a name the scanner mistook for a file. The harness never suppresses the
  scanner's result.
- **Variation is stated, not hidden.** Three trials per arm is a small sample;
  the guide says which differences are within run-to-run variation, and older
  runs are rebuilt before comparing.

## Roadmap

Open:

1. **Scenarios.** A scenario file for agents × models × tasks × attempts, in
   the result-root format, so agent and model comparisons come from
   agent-skills-bench's aggregation. (Repeated attempts of one pair already
   map to repeats: pass@k and paired deltas; a sweep already runs many tasks
   for one agent.)
2. **Generic capture inside the container.** Run agent-skills-bench's capture
   with the SDK's capture spec in the verifier, instead of each template
   choosing its evidence files.
3. **SDK analysis plugins in the SDK folder.** Move NVFLARE's capture spec and
   report plugin from `skill_uplift/analysis/` to `sdks/nvflare/`, registered by
   id, so one folder holds everything for an SDK.
4. **A second SDK** to prove the plugin boundary.
5. **Infrastructure-stall detection** from Harbor trial timing and errors, so
   provider stalls don't count as skill failures. (Started: Harbor exceptions
   are split into agent and infrastructure failures, and agent setup gets a
   longer limit.)
6. **Why an arm differs**, as designed in
   [Why an arm differs](#why-an-arm-differs-a-phase-breakdown-of-every-trial):
   a phase breakdown of every trial, and the phases behind each difference in
   time, tokens, commands, retries and cost, with suggested fixes. Built (see
   Done).
7. **Ship/keep rule** over repeated attempts (Problem, question 3).
8. **Findings to evals.** A routine to turn an outcome failure found here into
   an assertion in the skill's own `evals.json`.
9. **Trials per arm.** Three trials per arm puts run-to-run variation near
   ±0.05 overall; a ship/keep decision on small differences needs more trials
   or repeated sweeps.
10. **SkillEvaluator scanner limits.** The scanner takes module names, versions
   and generated files for missing files, reports files over about 175 KB as
   obfuscated text, and stops at a cap on findings. The gates name each case
   (scanner notes); when false reference misses are the only gap, the skill
   counts as passed. SkillEvaluator itself is not changed.
11. **SkillEvaluator beyond Tier-1** (deferred, see
   [Skill gates](#skill-gates-skillevaluator-tier-1-on-every-run)): Tier-1's
   LLM checks and Tier-3 need a model and credentials, and Tier-3 takes hours
   and overlaps with what skill-uplift measures by execution. Revisit when the
   gates should cover what static checks cannot.

Done:

- **Reports**, as designed in
  [Reports](#reports-one-question-each-rebuilt-offline): Issues across a
  sweep; grouped Needs attention; averages over measured trials; the judge
  grounded in each trial's result, with baseline-only skill fixes dropped;
  detailed error lines; code-mode batches counted; unresolved gate references
  named; a user guide for reading every report.
- **Prompts verbatim:** the task's prompt reaches the agent byte for byte; the
  harness adds nothing at startup.
- **One judge** for the code review and the suggested fixes: on by default
  (`auto`, the run's own agent and model), or Claude or Codex for every agent
  (Codex in the diagnostics container), a chosen model; recorded, and mixed
  judges flagged.
- **Why an arm differs:** every agent action of every trial in one phase
  (commands and retries match the summary); for each measure that got worse
  with skills, the phases behind it, with the measured difference and what the
  phases leave unattributed; recovery loops; rule-based suggested fixes, Tier-1
  gate suggestions and optional `--judge` model suggestions; a phase bar per
  trial in the full report; actionable Needs attention items in the summary.
- **Paired runs** with Claude Code and Codex, from task folders or an ad hoc
  pair; repeats (pass@k, paired deltas) from `--attempts`.
- **Tasks:** PyTorch, Lightning and Hugging Face conversions (including
  factory-built Trainers and best-model selection: train-only, loss-only, WER);
  federated statistics with ground-truth checks.
- **Harbor as the report's only input:** agent events from each agent's
  trajectory (Claude Code and Codex in one event shape), timing and cost from
  the extension file, results from `result.json`; the copied runner and
  image-build code is removed.
- **Graded scores**, as designed in
  [Graded scores](#graded-scores-outcome-first-then-cost-and-code): gates and
  parts from the fed-stats and train verifiers (`checks.json`, `graded`), the
  scoring module (`skill_uplift/scoring.py`, scoring version `graded-1`), and
  model quality for the AMES tasks (`model_eval/ames/evaluate.py`, a
  verifier-only half of the scaffold test split, oracle references in each
  task's `tests/reference.json`) and the Hugging Face tasks (`model_eval/sst2/`:
  300 SST-2 validation sentences outside the project's data;
  `model_eval/hf-loss/`, `model_eval/hf-wer/`: the project's generator with a
  verifier-only seed). A model that cannot be measured is n/a, not 0.
- **Model judge** (on by default since `--judge auto`; earlier opt-in with
  `--judge claude`), under the rules in
  [How this differs from SkillEvaluator](#how-this-differs-from-skillevaluator):
  a blind review of every trial's code, in its own context, for code quality
  only; outcomes stay deterministic, and judge tokens never count.
- **Sweeps:** `uplift sweep` runs several tasks against one SDK build and
  writes one summary (`summary.md`, `summary.html`, `summary.json`): verdict,
  uplift matrix, score dumbbells, needs-attention list.
- **Full report:** agent-skills-bench's report from Harbor runs, with an All
  Trials section and the summary's look.
- **Skill gates:** SkillEvaluator Tier-1 (static, no LLM) on every run's
  skills, in a fully pinned image, once per skills build and before the trials;
  security and quality verdicts per skill, reported, never scored.
- **Diagnostics:** agent-driven root-cause analysis and code-quality evaluation
  in a sandbox container, opt-in (`--diagnose`, `SKILL_UPLIFT_DIAGNOSTICS=1`).
