# skill-uplift design

## Problem

An SDK that ships agent skills needs to know three things about them:

1. **Do they help?** Does a coding agent complete real tasks for this SDK more
   often, faster, or more cheaply with the skills than without?
2. **Why or why not?** Which step got easier or harder: discovering the right
   API, installing dependencies, validating the result, recovering from errors?
3. **Should a skill ship, stay, or be reworked?** A decision needs a rule, not
   a single run.

A pass/fail score answers the first question only. The explanations are what
make skills better between releases.

## Goals

- **Controlled comparison.** Each task runs in two arms that differ only in
  whether the SDK's skills are in the agent's skills folder. Same image, same
  SDK build, same prompt, same agent and model.
- **SDK-neutral engine.** Nothing in the engine names an SDK. An SDK is a plugin
  folder: how to build it, where its skills live, its tasks, and how to label
  its results. NVIDIA FLARE is the first plugin.
- **Outcome checked inside the sandbox.** Each task's verifier decides success
  from what the agent actually produced, not from what it reported.
- **Evidence first.** Each trial leaves a self-contained record (rewards,
  checks, workspace changes, SDK logs, agent logs) that the report reads
  offline, without containers or the SDK installed.
- **Reproducible inputs.** Every run records the SDK revision, wheel hashes,
  skill list, agent version, and model.
- **No extra setup.** Credentials are discovered from the agents' normal
  sign-in, exactly as in agent-skills-bench.

## Non-goals

- Running containers, installing agents, or scaling out. Harbor does this.
- A general agent leaderboard. Tasks exist to measure SDK skills.
- Publication gating. Release evaluation (for NVFLARE, NVIDIA SkillEvaluator
  Tier 3) stays separate; skill-uplift is the diagnostic loop between releases.

## Key decisions

### Build on Harbor instead of a custom runner

agent-skills-bench has its own Docker build, container runner, agent adapters,
and credential mounts: about 12k of its 35k lines, and the part that needs the
most upkeep as agent CLIs change. Harbor provides all of it with about 60
maintained agent adapters, local or cloud sandboxes, repeated attempts, a
sandboxed verifier, and a standard task format. Harbor also injects skills
directly (`--skill`, `[environment].skills_dir`), which is exactly the
with/without comparison.

What Harbor does not provide is the reason this project exists: SDK-aware
interpretation, the "why" analysis, and the ship/keep rule. Those stay here.

Harbor is pinned (`harbor==0.27.0`) and isolated behind one loader
(`skill_uplift/loaders/harbor.py`), so a Harbor upgrade or a different runner
changes one module.

### Two Harbor jobs per run

A run is two Harbor jobs, `baseline` and `with_skills`, rather than one job
with two agent entries. The arm is then explicit in the folder layout, and
each job's own summary is a valid single-arm result.

### Same SDK build in both arms

Both arms install the same SDK wheel. Only the skills differ. (agent-skills-bench
reached the same design after the SDK stopped bundling skills in its wheel.)

### SDK plugins are data plus optional code

A plugin folder holds:

- `profile.toml`: declarative data (source, build command, wheel glob, skills
  path, default task)
- `tasks/`: Harbor tasks, including each task's verifier
- `plugin.py` (optional): report labels and per-trial summaries

The engine runs the profile's build command and stages files; it never imports
SDK code at run time. The report resolves `plugin.py` by the SDK id recorded in
the run's `sdk.lock.json`, so an old run folder can be re-reported later. An
absent or unknown id falls back to the generic plugin.

### Verifiers own success, and capture evidence

A task's verifier (`tests/test.sh`) runs in the agent's container after the
agent finishes and writes `reward.json` with one or more 0/1 scores; `reward`
is the overall pass. It also writes `checks.json` and copies evidence such as
created files and SDK logs into `/logs/verifier/evidence/`, which Harbor keeps.

Capturing evidence in the verifier rather than through fixed artifact paths
matters when skills let the agent choose where to write. The NVFLARE skills,
for example, put the simulation workspace in any temporary directory, so the
verifier finds it by its folder layout.

### Credentials match agent-skills-bench

`bin/lib/credentials.sh` uses the same sources and precedence as
agent-skills-bench. Harbor reads credentials from the host environment, so
secrets never appear on a command line. For Codex, Harbor uploads `auth.json`
and takes `config.toml` as its base config; a small subclass
(`skill_uplift/agents/codex.py`) adds the ChatGPT workspace policy caches that
agent-skills-bench also mounts. Harbor requires an explicit Codex model, so
`run.sh` passes the default model from `config.toml`.

## Relation to agent-skills-bench

| Concern | agent-skills-bench | skill-uplift |
|---|---|---|
| Runner, containers, agent install | Own code | Harbor |
| Input unit | Job folder + prompt + scenario YAML | Harbor task in an SDK plugin |
| With vs without skills | Two images | One image; Harbor `--skill` |
| Success | Host-side quality gates and acceptance scripts | Verifier inside the sandbox |
| SDK pluggability | SDK profile + report plugin | SDK plugin folder (profile, tasks, report plugin) |
| "Why" analysis | Mature | To be ported onto `TrialEvidence` |
| Ship/keep rule | Document | To be ported as code |

agent-skills-bench stays as is while skill-uplift catches up.

## Roadmap

1. **Validate the paired run.** Claude Code and Codex on `nvflare/convert-pytorch`,
   at least 3 attempts per arm.
2. **Port the report.** Move agent-skills-bench's "why" analysis and the NVFLARE
   interpretation (structure, recipe, FL semantics) onto `TrialEvidence`,
   reading Harbor agent logs and verifier evidence. Use agent-skills-bench's
   report on the same task as the reference.
3. **Ship/keep rule as code.** Pass@k, paired deltas with bootstrap confidence
   intervals, a no-harm slice, cost bounds (agent-skills-bench
   `docs/design/ship-decision-rule.md`).
4. **More tasks.** NVFLARE Lightning and Hugging Face conversion, federated
   statistics (tabular and image), with ground-truth checks.
5. **A second SDK** to prove the plugin boundary.
6. **Infrastructure-stall detection** from Harbor trial timing and errors, so
   provider stalls don't count as skill failures.
