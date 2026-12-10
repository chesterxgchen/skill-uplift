# skill-uplift to-do list

Open work, grouped by goal. The main goal is **explaining why a skill did not
behave as expected**; most other items feed it. Design background:
[docs/design.md](docs/design.md) (roadmap) and
[docs/architecture.md](docs/architecture.md).

## 1. Explain why a skill did not behave as expected (priority)

The full report already has a "Why" engine (`skill_uplift/analysis/harness/reports/insights/_why.py`),
root-cause analysis, and the opt-in investigator (`bin/diagnose.sh`). They are
wired to the wrong questions. On the WER rerun
(`jobs/20261210_064351-convert-huggingface-wer-codex-NO4u`) the report judged
both arms by agent-skills-bench's generic metric gate, listed no skill reads for
Codex, explained only time and tokens, and covered only the first attempt.

### 1a. Skill and behavior trace per trial (foundation)

- [ ] **Codex extraction in the report** (roadmap #7). "Skills inspected" and
  "Shared refs read" show `none` for Codex trials; extract skill and reference
  reads from Codex trajectories.
- [ ] **Codex `apply_patch` edits as file edits** (roadmap #4). Today they appear
  only as shell commands, so the report cannot say what the agent changed and when.
- [ ] **Routing, orient use, source edits, and phase timing per trial**
  (roadmap #2): what `nvflare agent inspect source` recommended, whether
  `nvflare-orient` was used, which source files were edited, and when the
  dependency install and validation steps happened.
- [ ] **Codex polling commands** (roadmap #5). Needs a Codex convert-pytorch run.

### 1b. Connect failures to causes

- [ ] **Verifier checks as the report's primary observations.** Start the report
  from the task verifier's failed checks (`source_unmodified`, `key_metric`, ...)
  instead of, or ranked above, the generic `fl_metric_scalar` gate.
- [ ] **Failed check to cause, per attempt.** For each failed check in each
  attempt: the step, the file changed, and the skill text read before it
  (e.g. "`source_unmodified` failed: `train.py` edited at step 14 after reading
  `huggingface-conversion.md`").
- [ ] **Skill guidance vs. outcome conflicts.** Flag when the agent followed a rule
  and still failed, and when two skill references contradict each other (the
  WER case: shared reference says `key_metric_mode="min"`, the Hugging Face
  reference said the recipe has no such option).
- [ ] **Point root-cause analysis at failed checks.** Trigger the investigator's
  "what the skill says / exact fix" follow-ups from the verifier's failed checks.
- [ ] **Cheaper default "why".** A short root-cause summary for every with-skills
  failure in every run, without the opt-in investigator.

First step: a short design (where verifier checks enter the report, what the
Codex extractor must produce), reviewed before code.

## 2. Measurement quality

- [ ] **Optional model judge** (design roadmap #7). Grades artifacts, not
  transcripts; only for what a deterministic check cannot settle; reported
  separately; never overrides a hard check.
- [ ] **Infrastructure-stall detection** (design roadmap #6, started): setup
  timeouts are already reported as infrastructure; extend to provider stalls
  from trial timing.
- [ ] **Persistence of the selected model** (only if real trials show it): the
  `key_metric` check grades selection, not whether the best weights survive on disk.

## 3. Coverage: tasks, runs, SDKs

- [ ] **Codex runs on the latest NVFlare PR #5982 head** for loss-only and WER,
  to see whether the updated skill uses `key_metric_mode="min"`; also test data
  for section 1.
  ```
  H=$(git -C ~/projects/NVFlare/.worktrees/skills-security-description-fixes rev-parse --short HEAD)
  for t in loss-only wer; do bin/run.sh tasks/nvflare/convert-huggingface-$t --agent codex --ref $H & done; wait
  ```
- [ ] **Codex sweep of the other tasks** (unblocks the polling-command item in 1a).
- [ ] **Scenarios**: agents x models x tasks in one file (design roadmap #1).
- [ ] **Generic capture inside the container** with the SDK's capture spec
  (design roadmap #2).
- [ ] **A second SDK** to prove the plugin boundary (design roadmap #5).

## 4. Skill feedback loop with SkillEvaluator

Revisit later. Current position is in
[docs/design.md](docs/design.md#how-this-differs-from-skillevaluator).

- [ ] **Findings to evals** (design roadmap #8): turn an outcome failure found
  here into an assertion in the skill's own `evals.json`.
- [ ] First candidate: a "source project is not modified" assertion for the
  Hugging Face skill (NVFlare change; 0/7 baseline vs 7/7 skills trials kept the
  source intact).

## 5. NVFlare items (handled in NVFlare, not here)

- [ ] SkillCritic finding: unbounded `while flare.is_running()` loop in
  `nvflare-convert-pytorch/assets/client_with_eval.py`. Early read: mostly a
  false positive, since `is_running()` turns false when the server ends the job.
- [ ] Skill owners: have the agent combine read-only install checks into one
  call, and batch validation checks.
- [ ] PR #5982: hosted checks and human review.

## 6. Code health and housekeeping

- [ ] **Move NVFLARE analysis into the SDK plugin folder** (design roadmap #3):
  the copied `analysis/` code still has NVFLARE-specific logic outside
  `analysis/harness/sdks/`.
- [ ] **Second cleanup pass on the report engine**, including `_logic.py`
  (roadmap #8; deferred).
- [ ] **Share one Dockerfile block** between the `train` and `fedstats` templates
  (roadmap #6).
- [ ] Local cleanup as needed (old job folders, SDK builds, Docker images); list
  before deleting.
