#!/usr/bin/env bash
# Run a task with and without the SDK's skills, as two Harbor jobs.
#
# Catalog task (a name under tasks/<sdk>/, or a folder with task.toml + prompt.md):
#   uplift run TASK [options]
#
# Ad hoc pair (no task folder; like agent-skills-bench `run.sh pair`):
#   uplift run pair --sdk NAME --prompt FILE JOB_DIR [options]
#
# Options:
#   --agent claude|codex   agent CLI (default: claude). Checks without an agent (baseline arm only):
#                          nop = run nothing; oracle = run the task's solution/solve.sh
#   --model MODEL          default: the harness default in bin/lib/defaults.sh (Codex: gpt-6.2-sol);
#                          when that is empty, the agent CLI default (Codex: model in ~/.codex/config.toml)
#   --judge auto|claude|codex|none
#                          the judge (default: auto = the run's own agent and model, so it needs
#                          no other provider; claude or codex = that judge for every agent, to
#                          compare agents on one scale). After the trials it does the blind code
#                          review (task prompt and the trials' code) and the suggested fixes for
#                          report.md's Why (why.json, the task prompt and the skills). It runs
#                          without tools: Claude on the host, Codex in the diagnostics container
#                          with its tools off and the same credentials as --agent codex. none = deterministic code metrics and
#                          rule-based fixes only. Skipped for nop and oracle (no agent-written code).
#                          A failed judge never fails the run.
#   --judge-model MODEL    the judge's model (default: the run's for auto; claude-opus-5-5 for claude;
#                          the harness Codex default for codex, else the CLI's)
#   --attempts N           attempts per arm (default: 3; 1 for nop and oracle, which have no
#                          agent variance). One attempt is too noisy to compare arms.
#   --env TYPE             Harbor environment: docker (default), daytona, modal, ...
#   --concurrent N         concurrent trials per arm (default: 2)
#   --check KEY=VALUE      override a task check setting, e.g. --check sites=3 (repeatable)
#   --template NAME        pair only: SDK template under sdks/<sdk>/templates/ (default: the profile's)
#   --ref REF              SDK git ref to build (default: the latest release from PyPI,
#                          with the skills from that version's git tag)
#   --sdk-repo PATH        SDK checkout (default: SDK_REPO, then the profile's source.repo)
#
# Web search follows the SDK source the run prepared (source.type in
# sdk.lock.json). It stays on only for the latest release, which a profile with
# source.release_package uses when no --ref, --sdk-repo, or SDK_REPO is given.
# For any other source (a ref, a checkout, or prebuilt wheels) the agents' web
# search and fetch tools are off in both arms, so an agent cannot look up
# released copies of the skills under test.
#
# Nothing under sdks/ or the task folder is written. Each run gets its own folder
# jobs/<stamp>-<task>-<agent>-<id>/ holding the generated Harbor task and both arms.
# See bin/lib/credentials.sh for credential discovery.
# Agent-driven diagnostics (root-cause analysis, code-quality evaluation) are
# opt-in: SKILL_UPLIFT_DIAGNOSTICS=1 starts bin/diagnose.sh in the background
# after a Claude or Codex run; or run bin/diagnose.sh RUN_DIR yourself.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=lib/credentials.sh
source "$ROOT/bin/lib/credentials.sh"
# shellcheck source=lib/defaults.sh
source "$ROOT/bin/lib/defaults.sh"

# Print the header comment block (line 2 up to the first non-comment line).
usage() { awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"; }

MODE="task"
TASK_DIR=""
SDK=""
PROMPT=""
JOB_DIR=""
AGENT="claude"
MODEL=""
JUDGE="auto"
JUDGE_MODEL=""
ATTEMPTS=
ENV_TYPE="docker"
CONCURRENT=2
mat_args=()

if [[ "${1:-}" == "pair" ]]; then MODE="pair"; shift; fi
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --sdk) SDK="$2"; shift 2 ;;
    --prompt) PROMPT="$2"; shift 2 ;;
    --agent) AGENT="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --judge) JUDGE="$2"; shift 2 ;;
    --judge-model) JUDGE_MODEL="$2"; shift 2 ;;
    --attempts) ATTEMPTS="$2"; shift 2 ;;
    --env) ENV_TYPE="$2"; shift 2 ;;
    --concurrent) CONCURRENT="$2"; shift 2 ;;
    --check) mat_args+=(--check "$2"); shift 2 ;;
    --template) mat_args+=(--template "$2"); shift 2 ;;
    --ref) mat_args+=(--ref "$2"); shift 2 ;;
    --sdk-repo) mat_args+=(--sdk-repo "$2"); shift 2 ;;
    -*) echo "unknown option: $1" >&2; exit 2 ;;
    *)
      if [[ "$MODE" == "pair" ]]; then JOB_DIR="$1"; else TASK_DIR="$1"; fi
      shift ;;
  esac
done

if [[ -z "$ATTEMPTS" ]]; then
  if [[ "$AGENT" == "nop" || "$AGENT" == "oracle" ]]; then ATTEMPTS=1; else ATTEMPTS=3; fi
fi

abspath() { (cd "$(dirname "$1")" && printf '%s/%s\n' "$(pwd)" "$(basename "$1")"); }

if [[ "$MODE" == "pair" ]]; then
  [[ -n "$SDK" && -n "$PROMPT" && -n "$JOB_DIR" ]] || { usage; echo "error: pair needs --sdk, --prompt, and JOB_DIR" >&2; exit 2; }
  PROMPT="$(abspath "$PROMPT")"
  JOB_DIR="$(abspath "$JOB_DIR")"
  mat_args+=(--sdk "$SDK" --prompt "$PROMPT" --job "$JOB_DIR")
  NAME="$(basename "$JOB_DIR")"
else
  [[ -n "$TASK_DIR" ]] || { usage; echo "error: give a task folder, or use: pair --sdk ... --prompt ... JOB_DIR" >&2; exit 2; }
  TASK_DIR="$(abspath "$TASK_DIR")"
  mat_args+=(--task "$TASK_DIR")
  NAME="$(basename "$TASK_DIR")"
fi

agent_args=()
case "$AGENT" in
  claude|claude-code)
    AGENT="claude"
    resolve_claude_credentials
    if [[ -n "${CLAUDE_CODE_OAUTH_TOKEN_FILE:-}" && -z "${ANTHROPIC_API_KEY:-}${ANTHROPIC_AUTH_TOKEN:-}" ]]; then
      export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
      agent_args+=(-a skill_uplift.agents.claude:ClaudeCode)
    else
      agent_args+=(-a claude-code)
    fi
    MODEL="${MODEL:-$DEFAULT_CLAUDE_MODEL}"
    [[ -n "$MODEL" ]] && agent_args+=(-m "$MODEL") ;;
  codex)
    resolve_codex_credentials
    codex_home="${CODEX_HOME:-$HOME/.codex}"
    export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
    agent_args+=(-a skill_uplift.agents.codex:Codex)
    MODEL="${MODEL:-$DEFAULT_CODEX_MODEL}"
    if [[ -f "$codex_home/config.toml" ]]; then
      agent_args+=(--ak "config=$codex_home/config.toml")
      # Harbor requires a model name; with no harness default, use the CLI default from config.toml.
      if [[ -z "$MODEL" ]]; then
        MODEL="$(python3 -c 'import sys,tomllib;print(tomllib.load(open(sys.argv[1],"rb")).get("model",""))' "$codex_home/config.toml" 2>/dev/null || true)"
      fi
    fi
    [[ -n "$MODEL" ]] || { echo "error: no Codex model; pass --model or set model in config.toml" >&2; exit 1; }
    [[ "$MODEL" == */* ]] || MODEL="openai/$MODEL"
    agent_args+=(-m "$MODEL") ;;
  nop)
    # Harbor's no-op agent: checks the image build and verifier without an agent.
    agent_args+=(-a nop) ;;
  oracle)
    # Harbor's oracle agent runs the task's solution/solve.sh: checks that the
    # verifier passes a correct result.
    agent_args+=(-a oracle) ;;
  *) echo "unknown agent: $AGENT (claude|codex|nop|oracle)" >&2; exit 2 ;;
esac
case "$JUDGE" in
  codex) JUDGE_MODEL="${JUDGE_MODEL:-$DEFAULT_CODEX_MODEL}" ;;
  auto|none|claude) ;;
  *) echo "unknown judge: $JUDGE (auto|claude|codex|none)" >&2; exit 2 ;;
esac

# mktemp -d creates the folder atomically with a unique suffix, so runs started
# in the same second (same task or job-folder name and agent) never share one.
mkdir -p "$ROOT/jobs"
RUN_DIR="$(mktemp -d "$ROOT/jobs/$(date +%Y%m%d_%H%M%S)-$NAME-$AGENT-XXXX")"
# A caller that needs to know exactly which run this is (bin/sweep.sh) names a
# file in SKILL_UPLIFT_RUN_REGISTRY; the folder is recorded there once created.
if [[ -n "${SKILL_UPLIFT_RUN_REGISTRY:-}" ]]; then
  echo "$(basename "$RUN_DIR")" >>"$SKILL_UPLIFT_RUN_REGISTRY"
fi

# Generate this run's Harbor task (builds the SDK first if it is not cached).
info="$(cd "$ROOT" && uv run --quiet python -m skill_uplift materialize --run-dir "$RUN_DIR" "${mat_args[@]}" | tail -1)"
json_get() { python3 -c 'import json,sys;print(json.loads(sys.argv[1])[sys.argv[2]])' "$info" "$1"; }
HARBOR_TASK="$(json_get task_dir)"
SKILLS="$(json_get skills)"
# The SDK preparation decided where the SDK and skills come from. Anything but
# the latest release (a given ref or checkout) is the only source of the skills
# under test: web search and fetch are off in both arms (nop and oracle run no agent).
if [[ "$(json_get sdk_source)" != "release" && ( "$AGENT" == "claude" || "$AGENT" == "codex" ) ]]; then
  agent_args+=(--ak disable_web_search=true)
fi

# Skill gates (SkillEvaluator Tier-1, keyless, cached per skill content) run
# before the trials, so a scan never competes with either arm for CPU. In a
# sweep, the run takes its results from the sweep's preflight scan and never
# scans. A failed gate is reported, never scored (docs/design.md, "Skill
# gates"); a gate run that fails is logged and the report shows "not run", but
# Ctrl-C stops the run before any trial.
gates=(skill-gates "$RUN_DIR")
if [[ -n "${SKILL_UPLIFT_GATES_PREFLIGHT:-}" ]]; then
  echo "== skill gates (from the sweep's preflight scan)"
  gates+=(--from "$SKILL_UPLIFT_GATES_PREFLIGHT")
else
  echo "== skill gates (SkillEvaluator Tier-1; a minute the first time, cached after)"
  gates+=(--reuse)
fi
gates_rc=0
(cd "$ROOT" && uv run --quiet python -m skill_uplift "${gates[@]}") >"$RUN_DIR/skill_gates.log" 2>&1 || gates_rc=$?
if (( gates_rc >= 128 )); then echo "Skill gates interrupted; run stopped before the trials" >&2; exit "$gates_rc"; fi
if (( gates_rc == 0 )); then grep -E '^Skill gates:' "$RUN_DIR/skill_gates.log" || true
else echo "Skill gates failed to run (see $RUN_DIR/skill_gates.log); the report shows them as not run" >&2; fi

common=(run -p "$HARBOR_TASK" -k "$ATTEMPTS" -n "$CONCURRENT" --env "$ENV_TYPE" -o "$RUN_DIR" "${agent_args[@]}")

if [[ "$AGENT" == "claude" ]]; then refresh_claude_oauth_if_needed; fi
echo "== baseline (no skills)"
harbor "${common[@]}" --job-name baseline
if [[ "$AGENT" == "nop" || "$AGENT" == "oracle" ]]; then
  # Harbor's nop and oracle agents cannot take skills; the baseline arm already
  # checks the image build and the verifier.
  echo "== with skills: skipped for --agent $AGENT"
else
  if [[ "$AGENT" == "claude" ]]; then refresh_claude_oauth_if_needed; fi
  echo "== with skills"
  harbor "${common[@]}" --job-name with_skills --skill "$SKILLS"
fi

echo "Run folder: $RUN_DIR"
# Short summary (report.md) and, for Claude and Codex runs, the full
# agent-skills-bench report under bench/ (insights, metrics, scenario report).
# Model quality is measured here, on the host, in a fresh container from the
# task image: the trial's own container is not trusted for evaluation.
if [[ "$AGENT" != "nop" ]]; then
  (cd "$ROOT" && uv run --quiet python -m skill_uplift evaluate-models "$RUN_DIR") \
    || echo "Model evaluation failed; model quality shows n/a" >&2
fi

# The judge (docs/design.md, "One judge"): blind code review, then the reports,
# then suggested fixes (they need the report's why.json). Never fails the run.
JUDGED=0
if [[ "$JUDGE" != "none" && "$AGENT" != "nop" && "$AGENT" != "oracle" ]]; then
  JUDGED=1
  judge_args=(--judge "$JUDGE")
  [[ -z "$JUDGE_MODEL" ]] || judge_args+=(--judge-model "$JUDGE_MODEL")
  echo "Judging generated code with ${JUDGE/auto/$AGENT (auto)} (blind, all trials together)..."
  (cd "$ROOT" && uv run --quiet python -m skill_uplift review-code "$RUN_DIR" "${judge_args[@]}") \
    || echo "Code review failed; code quality uses deterministic metrics" >&2
fi
(cd "$ROOT" && uv run --quiet python -m skill_uplift report "$RUN_DIR" | grep -E '^(Summary|Full report):')
if [[ $JUDGED -eq 1 ]]; then
  echo "Suggesting fixes with ${JUDGE/auto/$AGENT (auto)}..."
  (cd "$ROOT" && uv run --quiet python -m skill_uplift suggest-fixes "$RUN_DIR" "${judge_args[@]}") \
    || echo "Suggested fixes failed; report.md keeps the rule-based fixes" >&2
fi

# Agent-driven diagnostics (root-cause analysis, code-quality evaluation) are
# opt-in (SKILL_UPLIFT_DIAGNOSTICS=1): an investigator agent reads the trial
# evidence, which the agent under test wrote, with the investigator's API key.
# They take minutes, so they run in the background and refresh bench/ when done.
# SKILL_UPLIFT_INVESTIGATOR picks the investigator (default claude).
if [[ -f "$RUN_DIR/bench/run_plan.json" && "${SKILL_UPLIFT_DIAGNOSTICS:-0}" == 1 ]]; then
  nohup "$ROOT/bin/diagnose.sh" "$RUN_DIR" --agent "${SKILL_UPLIFT_INVESTIGATOR:-claude}" \
    > "$RUN_DIR/diagnostics.log" 2>&1 < /dev/null &
  echo "Diagnostics: running in the background (pid $!); log: $RUN_DIR/diagnostics.log; status: $RUN_DIR/bench/diagnostics_status.json"
fi
