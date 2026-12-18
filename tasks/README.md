# Task catalog

Each folder here is a **task input**: what to ask the agent and what to start
from. skill-uplift reads these folders and never writes to them. When a task
runs, the engine combines it with one of its SDK's templates (`sdks/<sdk>/templates/<template>/`)
and a prepared SDK build into a Harbor task inside the run folder.

```text
tasks/<sdk>/<task>/
├── task.toml      SDK, starting project, check settings, optional Harbor overrides
├── prompt.md      the prompt, given to both arms as written
├── source/        optional: starting project kept next to the task
├── tests/         optional: extra checks, run after the SDK template's checks
└── solution/      optional: reference solution (solve.sh) that uplift run --agent oracle runs
```

## Tasks

| Task | Skill under test | Template | Starting project (in `source/`) | Checks |
|---|---|---|---|---|
| `nvflare/convert-pytorch` | `nvflare-convert-pytorch` | `train` | AMES mutagenicity classifier in PyTorch, with its data | an NVFLARE job created (any file name; with skills, `client.py` and `job.py`), FedAvg simulation with 3 sites and ≥ 3 rounds; local epochs per round reported (not scored) |
| `nvflare/convert-pytorch-custom-aggregator` | `nvflare-convert-pytorch` | `train` | the same AMES project (`../convert-pytorch/source`) | same, plus a class the agent wrote deriving from an NVFLARE aggregator that the completed simulation's workflow uses |
| `nvflare/convert-lightning` | `nvflare-convert-lightning` | `train` | AMES classifier in PyTorch Lightning, with its data | same as `convert-pytorch` |
| `nvflare/convert-huggingface` | `nvflare-convert-huggingface` | `train` | SST-2 sentiment classifier with the Hugging Face Trainer, with prepared data (downloads a small public model; needs internet) | same as `convert-pytorch` |
| `nvflare/convert-huggingface-factory` | `nvflare-convert-huggingface` | `train` | the same SST-2 project, with the Trainer built in `build_trainer()` and trained by a chained `build_trainer(...).train()` call; routes to the converter only with NVFlare PR #5982 source inspection (needs internet) | same as `convert-pytorch` |
| `nvflare/convert-huggingface-train-only` | `nvflare-convert-huggingface` | `train` | a tiny offline BERT classifier trained by a Trainer with no evaluation data or metric; scores `key_metric = ""` (no best-model selector in the deployed server config) | same as `convert-pytorch` |
| `nvflare/convert-huggingface-loss-only` | `nvflare-convert-huggingface` | `train` | a tiny offline BERT classifier whose evaluation reports only `eval_loss`; scores lowest-loss selection: `eval_loss` with `key_metric_mode="min"`, or the negated companion `eval_neg_loss` | same as `convert-pytorch` |
| `nvflare/convert-huggingface-wer` | `nvflare-convert-huggingface` | `train` | a tiny offline BERT tagger whose `compute_metrics` returns `wer`; scores lowest-WER selection: `eval_wer` with `key_metric_mode="min"`, or `eval_neg_wer` | same as `convert-pytorch` |
| `nvflare/fedstats-tabular` | `nvflare-fed-stats` | `fedstats` | patient CSV data, `site-1..3/data.csv` with a header row | source and data unmodified, an NVFLARE job created (any file name; with skills, `client.py` and `job.py`), statistics JSON written, count and mean per numeric feature, per site and Global, match the data |
| `nvflare/fedstats-tabular-no-header` | `nvflare-fed-stats` | `fedstats` | the same data without a header row; `README.md` lists the columns | same, with the README's column names |
| `nvflare/fedstats-tabular-v2` | `nvflare-fed-stats` | `fedstats` | patient CSV data, `site-1..3/{train,valid}.csv` with a header row | same; each file is a dataset, and statistics may be pooled per site or per dataset, named by file (`train`, `valid`) or a fixed alias (`training`; `validation`, `val`) |
| `nvflare/fedstats-tabular-no-header-v2` | `nvflare-fed-stats` | `fedstats` | the v2 data without a header row; `README.md` lists the columns | same as `fedstats-tabular-v2`, with the README's column names |
| `nvflare/fedstats-image` | `nvflare-fed-stats` | `fedstats` | 8-bit grayscale PNGs, `site-1..3/` (450, 350, 200 images), generated at image build by the seeded generator in `source/` | same, with the count of readable images per site and Global, and a histogram per site and Global |

Conversion tasks share one prompt, apart from the custom aggregator task's
added request, and statistics tasks share another; both are given as written.
Conversion tasks start the agent in the project folder, as the prompt's
"current directory" expects, and install the project's training requirements
at image build. Every task includes a reference solution (`solution/solve.sh`),
so `--agent oracle` checks that its verifier passes a correct result: the
conversion solutions add a Client API `client.py` and a FedAvg `job.py` (plus
`aggregators.py` for the custom aggregator task, and `server_model.py` for the
Hugging Face task) without modifying the project's files, and run the job in
the simulator; the Hugging Face solution downloads the project's small public
model.

Every task runs with the full NVFLARE skill set in the with_skills arm, as a
user who installs the skills would have it, including `nvflare-orient` and
`nvflare-diagnose-job`, which support every conversion. The Auto-FL skills are
installed too; they have no tasks yet. The run's `sdk.lock.json` lists the
skills given to the agent.

## `task.toml`

```toml
sdk = "nvflare"                       # SDK plugin under sdks/ (default: the parent folder name)
template = "train"                    # optional: template under sdks/<sdk>/templates/ (default: profile's)
description = "One line for people."
prompt = "prompt.md"                  # optional; the default
setup = "python generate_data.py"     # optional: run in the project folder at image build

# Starting project, one of:
source = { sdk_path = "examples/…/source" }   # a path in the prepared SDK source (matches the SDK revision)
# source = "./source"                          # a folder next to this file
# Either form can leave files out of the copy, e.g. a README that tells the
# reader to install the skills (the baseline arm must not get them):
# source = { sdk_path = "examples/…", exclude = ["README.md"] }

[checks]                              # settings for the template's verifier
sites = 2                             # train: sites, rounds; fedstats: kind, data_dir, sites
rounds = 2

[harbor.agent]                        # optional: overrides merged into the template's task.toml
timeout_sec = 3600.0
```

`--check KEY=VALUE` on `uplift run` overrides a `[checks]` value for one run.

Editing the user's existing files costs the "source unmodified" part of the
overall score but does not fail the trial. For a task whose prompt requires
the project to stay untouched, set `require_source_unmodified = true` under
`[checks]`. Changing the task's input data always fails the trial.

For tabular FedStats tasks, CSV files have a header by default. For headerless
files, set `csv_format = "no_header"` and `columns = ["age", "visits"]` under
`[checks]`, with the names in CSV order. Give the agent the same names in the
prompt or project docs. The verifier uses those names for the ground truth
and includes the first row as data. The report uses the same format setting
to select the headerless criteria. For an ad hoc pair, pass
`--check csv_format=no_header --check 'columns=["age","visits"]'`.

## Adding a task

1. Create `tasks/<sdk>/<task>/` with `task.toml` and `prompt.md`.
2. Write the prompt as a user would, without naming the skills. The run appends
   the unattended dependency-install authorization; do not add your own.
3. Point `source` at the starting project.
4. Run it once with no agent to check the setup:
   `uplift run tasks/<sdk>/<task> --agent nop`
5. Run it for real: `uplift run tasks/<sdk>/<task> --agent claude` (3 attempts per arm by default).

To try a prompt without creating a task, use
`uplift run pair --sdk <sdk> --prompt FILE JOB_DIR`.

## What gets copied

The starting project (a task's `source` or a `pair` job folder) is copied into
the task image as it is, and the agent can read all of it. With a cloud
`--env`, it also leaves your machine. Before copying:

- Files that commonly hold secrets are skipped: `.env`, `.env.*`, `*.pem`,
  `*.key`, `*.p12`, `*.pfx`, `id_rsa*`, `id_dsa*`, `id_ecdsa*`, `id_ed25519*`,
  `.netrc`, `.npmrc`, `.pypirc`, `.aws/`, `.ssh/`, `.gnupg/`. Skipped paths are
  listed in the run's `task_input.json` under `source_files_not_copied`.
- Symlinks are copied as links, so a link pointing outside the folder does not
  pull that content in.
- `.git`, `.venv`, `__pycache__`, and similar build output are skipped.
- The tool's own folders (`jobs/`, including the run being written, and
  `.cache/`, which holds the SDK skills) are skipped, for example when the
  job folder is the repository root.
- Any folder holding a `SKILL.md` for one of the skills under test is removed,
  so the baseline arm never has them (for example when the job folder is an
  SDK checkout). A matching `SKILL.md` at the job folder's top level, or one
  that is a link, is removed alone. Removed paths are listed under
  `source_files_excluded`.

Anything else in the folder ships. Remove other private data before running.

A task can also leave files out with `source.exclude` (patterns, recorded in
`task_input.json` under `source_files_excluded`). Use it for anything that
would give the baseline arm the skills under test, such as setup instructions
that install them: the statistics tasks exclude their example README for this
reason.

The project's `requirements.txt` is installed in the image. If it names the SDK
(for example `nvflare`), the SDK build under test is reinstalled afterwards, and
the image build fails if the installed SDK is not that build.
