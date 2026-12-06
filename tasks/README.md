# Task catalog

Each folder here is a **task input**: what to ask the agent and what to start
from. skill-uplift reads these folders and never writes to them. When a task
runs, the engine combines it with its SDK's template (`sdks/<sdk>/template/`)
and a prepared SDK build into a Harbor task inside the run folder.

```text
tasks/<sdk>/<task>/
├── task.toml      SDK, starting project, check settings, optional Harbor overrides
├── prompt.md      the prompt, given to both arms as written
├── source/        optional: starting project kept next to the task
└── tests/         optional: extra checks, run after the SDK template's checks
```

## Tasks

| Task | Skill under test | Starting project | Checks |
|---|---|---|---|
| `nvflare/convert-pytorch` | `nvflare-convert-pytorch` | NVFLARE `examples/hello-world/agent-skills/pytorch-conversion/source` | source unmodified, `job.py` created, FedAvg simulation with 2 sites and ≥ 2 rounds |
| `nvflare/convert-lightning` | `nvflare-convert-lightning` | NVFLARE `examples/hello-world/agent-skills/lightning-conversion/source` | same |
| `nvflare/convert-huggingface` | `nvflare-convert-huggingface` | NVFLARE `examples/hello-world/agent-skills/huggingface-conversion/source` (downloads a small public model; needs internet) | same |

The prompts match the `PROMPT.md` files of the NVFLARE examples.

## `task.toml`

```toml
sdk = "nvflare"                       # SDK plugin under sdks/ (default: the parent folder name)
description = "One line for people."
prompt = "prompt.md"                  # optional; the default

# Starting project, one of:
source = { sdk_path = "examples/…/source" }   # a path in the prepared SDK source (matches the SDK revision)
# source = "./source"                          # a folder next to this file

[checks]                              # settings for the SDK template's verifier
sites = 2
rounds = 2

[harbor.agent]                        # optional: overrides merged into the template's task.toml
timeout_sec = 3600.0
```

`--check KEY=VALUE` on `bin/run.sh` overrides a `[checks]` value for one run.

## Adding a task

1. Create `tasks/<sdk>/<task>/` with `task.toml` and `prompt.md`.
2. Write the prompt as a user would, without naming the skills.
3. Point `source` at the starting project.
4. Run it once with no agent to check the setup:
   `bin/run.sh tasks/<sdk>/<task> --agent nop`
5. Run it for real: `bin/run.sh tasks/<sdk>/<task> --agent claude --attempts 3`.

To try a prompt without creating a task, use
`bin/run.sh pair --sdk <sdk> --prompt FILE JOB_DIR`.
