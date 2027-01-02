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

**skill-uplift and SkillEvaluator.** [SkillEvaluator](https://github.com/NVIDIA/SkillEvaluator)
checks the skill itself with mostly static, deterministic checks (security,
quality, duplication) and checks whether an agent follows it with live
evaluations that a model runs and grades. skill-uplift executes what the agent
built and measures the difference the skill makes. They complement each other: skill-uplift runs
SkillEvaluator's static checks before every run, and its findings become
SkillEvaluator assertions. See
[responsibilities](docs/design.md#responsibilities).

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

Both arms use the same image, SDK build, prompt, project, agent, and model;
the harness never changes the prompt. See [docs/design.md](docs/design.md) for
the reasoning and [docs/architecture.md](docs/architecture.md) for each stage.

## Quick start

```bash
uv tool install "harbor==0.27.0" --python 3.12      # once
ln -s "$PWD/bin/uplift" ~/.local/bin/uplift          # once: `uplift` on your PATH

uplift run convert-pytorch --agent claude            # one task, both arms
uplift sweep --agent codex --ref <sdk-sha>           # the default tasks against one SDK commit
uplift run pair --sdk nvflare --prompt my-prompt.txt /path/to/my-job   # your own prompt and project
```

Without the link, run the same commands as `bin/uplift ...` from this
repository, or call the scripts behind them with the same options:
`bin/run.sh` (one task), `bin/sweep.sh` (a sweep), `bin/prepare-sdk.sh` and
`bin/diagnose.sh`. See [Commands](docs/user-guide.md#commands).

A run writes `jobs/<run>/report.md`; a sweep writes
`sweeps/<sweep>/summary.html` and `summary.md`. The sweep summary opens with
**Issues** and a grouped **Needs attention** list: what to fix, and whether
the fix belongs in the skill, the SDK or the harness.

The [user guide](docs/user-guide.md) covers commands, the task catalog and
your own prompts, options, the SDK source, output folders, and how to read
every report.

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
sweeps/               produced: one folder per sweep: summary, settings, logs (git-ignored)
```

## Requirements

**On the host, install these yourself:**

| Dependency | Version | Used for |
|---|---|---|
| Docker | running daemon | trials, skill gates, the Codex judge, diagnostics |
| Python | 3.11+ | the tool (`requires-python` in `pyproject.toml`) |
| [uv](https://docs.astral.sh/uv/) | any recent | runs the tool (`uv run`), installs Harbor, builds SDK wheels (NVFLARE: `uv build --wheel`) |
| [Harbor](https://github.com/harbor-framework/harbor) | 0.27.0 | runs the two arms (`uv tool install "harbor==0.27.0" --python 3.12`) |
| git | any | reads the SDK checkout at a ref (`git archive`, tags) |
| SDK source | per `sdks/<name>/profile.toml` | NVFLARE: a checkout at `~/projects/NVFlare` (or `--sdk-repo`, `SDK_REPO`); the latest release also needs PyPI access |
| Claude Code CLI (`claude`) | signed in | to sign in for `--agent claude` (trials install their own CLI), and for `--judge claude`, which runs `claude -p` on the host with no tools |
| Codex CLI (`codex`) | signed in | to sign in for `--agent codex` or `--judge codex` (both run their CLI in a container): `codex login` (`~/.codex/auth.json`), or `OPENAI_API_KEY` without the CLI; your `~/.codex/config.toml` settings apply |

Agent sign-in: Claude Code uses an API-key or subscription login (macOS
Keychain, `~/.claude.json`, or `~/.claude/.credentials.json`), or
`ANTHROPIC_API_KEY` / `CLAUDE_CODE_OAUTH_TOKEN`. On macOS the Keychain is read
with the system `security` tool.

For a rotating Claude OAuth token, set `CLAUDE_CODE_OAUTH_TOKEN_FILE` to
the absolute path of a private file outside this checkout. The file must
belong to you and contain one token on a single line. Use mode `0600`.
Replace the file at the same path when you rotate the token.

Skill-uplift reads the file before each Harbor trial, Claude judge request
and Claude diagnostic invocation. A replacement takes effect on the next
launch, including later trials in the same run. Your credential manager
handles renewal. An explicitly set `ANTHROPIC_API_KEY`
or `ANTHROPIC_AUTH_TOKEN` takes priority. Otherwise, a missing or invalid
file stops the affected launch, even if the shell still has an older
`CLAUDE_CODE_OAUTH_TOKEN`.

**Installed for you** (pinned; nothing to do):

| Dependency | Version | Where |
|---|---|---|
| PyYAML | >= 6.0 | the tool's one Python dependency, installed by `uv run` (`pyproject.toml`); tests add pytest (`uv run --group dev python -m pytest tests`) |
| [SkillEvaluator](https://github.com/NVIDIA/SkillEvaluator) | 1.5.0 (commit-pinned) | skill gates image `docker/skill-gates/`, built on first use (a few minutes), with SkillSpector 2.13.7, Semgrep 1.172.0 and Gitleaks, every Python package pinned by a constraints file |
| Agent CLIs in the trials | per Harbor agent | installed inside each trial container by Harbor |
| Investigator image | Node 22.16.0 + the agent CLI | `docker/investigator/`, for the Codex judge and diagnostics, built on first use |
| The SDK under test | the run's ref or release | built or downloaded once per revision into `.cache/sdk/` |

**Network:** Docker images and PyPI packages on first use; the agents'
providers during trials; OSV.dev for the skill gates' dependency audit. Web
search inside trials is on only when testing the latest release (see the
[user guide](docs/user-guide.md#sdk-source)).

## Status

**Working**

| Area | What works |
|---|---|
| SDKs | NVFLARE: builds from a ref or the latest release, cached per revision |
| Tasks | Catalog tasks and ad hoc `pair` runs; prompts reach the agent verbatim |
| Agents | Claude Code and Codex, with sign-in discovery |
| Verifiers | Conversions and federated statistics; graded scores; host-side model evaluation |
| Runs and sweeps | Paired arms with repeats (pass@k, paired deltas); sweeps over one SDK build |
| Reports | Run report, full report (All Trials), sweep summary with Issues and grouped Needs attention |
| Why the arms differ | Phase breakdown of every trial; rule-based and judge-suggested fixes |
| Judge | One judge for code review and fixes, grounded in each trial's result |
| Skill gates | SkillEvaluator Tier-1 security and quality verdicts, never scored |
| Diagnostics | Opt-in root-cause agent in a sandbox container |

**Not yet done**

- Scenarios: agents × models × tasks in one file
- Generic capture inside the container, from the SDK's capture spec
- A second SDK, to prove the plugin boundary

See the [roadmap](docs/design.md#roadmap) for the full list.

## Documentation

- [User guide](docs/user-guide.md): commands, inputs, options, output, and reading the reports
- [Design](docs/design.md): goals, decisions, reports, how this differs from SkillEvaluator, roadmap
- [Architecture](docs/architecture.md): components and code layout, task generation, verifier scores, run folder format
- [Adding an SDK](docs/adding-an-sdk.md): profile, task template, verifier, report plugin

skill-uplift is the Harbor-based successor to
[agent-skills-bench](https://github.com/chesterxgchen/agent-skills-bench).

## License

Apache License 2.0. See [LICENSE](LICENSE).
