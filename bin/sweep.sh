#!/usr/bin/env bash
# Run several catalog tasks against one SDK build, then write one summary table.
#
#   uplift sweep [options] [TASK ...]
#
# TASK is a folder under tasks/<sdk>/ (e.g. fedstats-tabular) or a path.
# Default tasks: fedstats-tabular fedstats-image convert-pytorch convert-lightning
# convert-huggingface.
#
# Options:
#   --parallel N   tasks run at the same time (default: 2). Each task also runs
#                  up to --concurrent trials per arm, so containers = N x that.
#   --sdk NAME     task folder group under tasks/ (default: nvflare)
#   --out FILE     summary file (default: <sweep folder>/summary.md); the HTML
#                  and JSON versions are written next to it
#   --diagnose     also run the agent root-cause diagnostics for every task
#                  (SKILL_UPLIFT_DIAGNOSTICS=1; off by default: an investigator
#                  agent reads each trial, which takes minutes and API tokens)
#   Any other option (--agent, --model, --judge, --ref, --attempts,
#   --concurrent, ...) is passed to bin/run.sh for every task; e.g.
#   --judge claude grades every agent with one judge (default auto: the
#   run's own agent; none: deterministic metrics, rule-based fixes).
#
# Each task still runs as before: bin/run.sh creates its run folder under jobs/
# (two Harbor jobs, baseline/ and with_skills/, plus the report). The sweep's
# own files go to a separate folder, outside Harbor's jobs/:
#
#   sweeps/<YYYY-MM-DD__HH-MM-SS>-<agent>-<id>/
#     sweep.json     settings, and each task's run folder once known
#     sweep.log      this console output
#     summary.md, summary.html, summary.json
#     prepare.log    the SDK build
#     skill_gates.log, skill_gates.json  the skill gates preflight scan
#     runs.txt       run folders this sweep created
#     logs/<task>.log  console output of bin/run.sh for that task
#
# A failed task does not stop the others; the summary covers every run that produced trials,
# and the sweep exits nonzero if any task failed or no run produced trials.
#
# Ctrl-C stops every task and removes the run folders this sweep created that
# did not finish (no report.md), plus the sweep folder; finished runs are
# kept and listed. Each removed folder is printed.
#
# Example:
#   bin/sweep.sh --agent codex --ref 8587f97

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
usage() { awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"; }

PARALLEL=2
SDK="nvflare"
OUT=""
run_args=()
tasks=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --parallel) PARALLEL="$2"; shift 2 ;;
    --sdk) SDK="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --diagnose) export SKILL_UPLIFT_DIAGNOSTICS=1; shift ;;
    --*) run_args+=("$1" "$2"); shift 2 ;;
    *) tasks+=("$1"); shift ;;
  esac
done
if [[ ${#tasks[@]} -eq 0 ]]; then
  tasks=(fedstats-tabular fedstats-image convert-pytorch convert-lightning convert-huggingface)
fi

task_dirs=()
for t in "${tasks[@]}"; do
  d="$t"
  [[ -d "$d" ]] || d="$ROOT/tasks/$SDK/$t"
  [[ -f "$d/task.toml" ]] || { echo "No task folder for '$t' ($d)" >&2; exit 2; }
  task_dirs+=("$d")
done

AGENT="claude"  # run.sh's default
for ((i = 0; i < ${#run_args[@]}; i += 2)); do
  [[ "${run_args[i]}" == "--agent" ]] && AGENT="${run_args[i+1]}"
done

# One folder per sweep, named like a Harbor job (its timestamp format) but kept
# out of jobs/, where Harbor's tools read every folder as a Harbor job. mktemp
# creates it atomically, so two sweeps started in the same second never share it.
JOBS="$ROOT/jobs"
SWEEPS="$ROOT/sweeps"
mkdir -p "$JOBS" "$SWEEPS"
SWEEP="$(mktemp -d "$SWEEPS/$(date +%Y-%m-%d__%H-%M-%S)-$AGENT-XXXX")"
LOGS="$SWEEP/logs"
mkdir "$LOGS"
OUT="${OUT:-$SWEEP/summary.md}"
# Everything printed from here on also goes to sweep.log. tee ignores Ctrl-C so
# the shutdown messages are still recorded.
exec > >(trap '' INT TERM; exec tee -a "$SWEEP/sweep.log") 2>&1

# sweep.json: what was run; the run folders are added when the tasks finish.
write_sweep_json() {
  python3 - "$SWEEP/sweep.json" "$AGENT" "$SDK" "$PARALLEL" "$OUT" "$REGISTRY_FILE" "${#tasks[@]}" "${tasks[@]}" "${run_args[@]+"${run_args[@]}"}" <<'PY'
import json, sys
from pathlib import Path
path, agent, sdk, parallel, out, registry, count, *rest = sys.argv[1:]
tasks, run_args = rest[: int(count)], rest[int(count):]
runs = Path(registry)
data = {
    "agent": agent, "sdk": sdk, "parallel": int(parallel), "tasks": tasks,
    "run_args": run_args, "summary": out,
    "runs": sorted(set(runs.read_text().split())) if runs.is_file() else [],
}
Path(path).write_text(json.dumps(data, indent=2) + "\n")
PY
}
REGISTRY_FILE="$SWEEP/runs.txt"
write_sweep_json


# Build the SDK once up front so parallel tasks share the cached build.
ref=""; repo=""
for ((i = 0; i < ${#run_args[@]}; i += 2)); do
  case "${run_args[i]}" in
    --ref) ref="${run_args[i+1]}" ;;
    --sdk-repo) repo="${run_args[i+1]}" ;;
  esac
done
# Trials per arm, as run.sh decides it: --attempts, else 1 for nop/oracle, else 3.
ATTEMPTS=3
for ((i = 0; i < ${#run_args[@]}; i += 2)); do
  case "${run_args[i]}" in
    --agent) case "${run_args[i+1]}" in nop|oracle) ATTEMPTS=1 ;; esac ;;
  esac
done
for ((i = 0; i < ${#run_args[@]}; i += 2)); do
  [[ "${run_args[i]}" == "--attempts" ]] && ATTEMPTS="${run_args[i+1]}"
done
SWEEP_START=$(date +%s)
elapsed() { local t=$(($(date +%s) - SWEEP_START)); printf '%d:%02d:%02d' $((t / 3600)) $((t % 3600 / 60)) $((t % 60)); }
prep=(uv run --quiet python -m skill_uplift prepare --sdk "$SDK")
[[ -n "$ref" ]] && prep+=(--ref "$ref")
[[ -n "$repo" ]] && prep+=(--sdk-repo "$repo")
echo "Preparing the SDK (a new commit builds the wheel, a few minutes; log: $SWEEP/prepare.log)"
# A ticker in the background; the build stays in the foreground so Ctrl-C reaches it.
( start=$SECONDS; while sleep 15; do echo "  ... still preparing the SDK ($((SECONDS - start))s)"; done ) &
ticker=$!
prep_ok=1
(cd "$ROOT" && "${prep[@]}" >"$SWEEP/prepare.log" 2>&1) || prep_ok=0
kill "$ticker" 2>/dev/null || true
wait "$ticker" 2>/dev/null || true
[[ $prep_ok -eq 1 ]] || { echo "SDK build failed; see $SWEEP/prepare.log" >&2; exit 1; }
echo "SDK ready: $(grep -o '"commit": "[0-9a-f]*"' "$SWEEP/prepare.log" | head -1 | cut -d'"' -f4 | cut -c1-12)"

# Skill gates once per skills build, before any task (docs/design.md, "Skill
# gates"). Every task takes its results from this preflight, errors included,
# so no scan runs while trials do; a manual `skill-gates RUN` rescans. Reported,
# never scored: a failure here only warns, but Ctrl-C stops the sweep.
export SKILL_UPLIFT_GATES_PREFLIGHT="$SWEEP/skill_gates.json"
SKILLS_DIR="$(sed -n 's/^Skills: //p' "$SWEEP/prepare.log" | tail -1)"
if [[ -n "$SKILLS_DIR" ]]; then
  echo "Skill gates on the prepared skills (log: $SWEEP/skill_gates.log)"
  gates_rc=0
  (cd "$ROOT" && uv run --quiet python -m skill_uplift skill-gates --skills "$SKILLS_DIR" --reuse \
    --out "$SKILL_UPLIFT_GATES_PREFLIGHT") >"$SWEEP/skill_gates.log" 2>&1 || gates_rc=$?
  if (( gates_rc >= 128 )); then echo "Skill gates interrupted; sweep stopped" >&2; exit "$gates_rc"; fi
  if (( gates_rc != 0 )); then
    echo "Skill gates failed before the tasks (see $SWEEP/skill_gates.log); the summary shows them as not run" >&2
  fi
fi

# Each run.sh records the exact run folder it creates here, so the sweep never
# mistakes another run (started elsewhere, for the same task) for its own.
REGISTRY="$REGISTRY_FILE"
: >"$REGISTRY"

echo "Running ${#task_dirs[@]} task(s), $PARALLEL at a time; logs in $LOGS"

# Run folders this sweep created, as its run.sh invocations recorded them.
sweep_runs() { [[ -f "$REGISTRY" ]] && sort -u "$REGISTRY" || true; }

# Progress at the start and every PROGRESS_SECONDS (default 60): per task, its arm
# and trials finished; per trial, elapsed time and phase (skill_uplift/progress.py).
progress() {
  sleep 5  # let the first run folders appear, then report at once and every interval
  while true; do
    # shellcheck disable=SC2046
    (cd "$ROOT" && python3 -m skill_uplift.progress "$JOBS" $(sweep_runs) --attempts "$ATTEMPTS" --elapsed "$(elapsed)") || true
    sleep "${PROGRESS_SECONDS:-60}"
  done
}
progress &
progress_pid=$!
trap 'kill "$progress_pid" 2>/dev/null || true' EXIT

on_interrupt() {
  # Ignore further Ctrl-C: a second one used to kill the cleanup halfway and
  # leave unfinished run folders behind. The wait below is bounded (3 minutes).
  trap '' INT TERM
  echo
  echo "Stopping: waiting for the tasks to shut down their containers (up to 3 minutes; further Ctrl-C is ignored)..."
  kill "$progress_pid" 2>/dev/null || true
  # Ctrl-C already reached every task (same process group). Wait, up to 3 minutes,
  # until no Harbor process still writes into this sweep's runs (it stops containers).
  runs="$(sweep_runs)"
  for _ in $(seq 1 90); do
    busy=0
    for run in $runs; do pgrep -f "harbor run .*$JOBS/$run" >/dev/null 2>&1 && busy=1; done
    [[ $busy -eq 0 ]] && break
    sleep 2
  done
  [[ $busy -eq 1 ]] && echo "Note: some Harbor processes are still running; check with: ps aux | grep 'harbor run'"
  while IFS= read -r run; do
    if [[ -f "$JOBS/$run/report.md" ]]; then
      echo "  kept (finished)  jobs/$run"
    else
      rm -r "${JOBS:?}/$run"
      echo "  removed          jobs/$run"
    fi
  done < <(sweep_runs)
  rm -r "${SWEEP:?}"
  echo "  removed          ${SWEEP#"$ROOT"/}"
  left=$(docker ps -q --filter "label=com.docker.compose.project" --filter "status=running" 2>/dev/null | wc -l | tr -d ' ')
  [[ "$left" != "0" ]] && echo "Note: $left compose container(s) still running; check with: docker ps"
  exit 130
}
trap on_interrupt INT TERM

export ROOT LOGS SWEEP_START
export SKILL_UPLIFT_RUN_REGISTRY="$REGISTRY"
# In the foreground: Ctrl-C reaches xargs, run.sh and Harbor together (a
# background job would ignore it), then the trap runs once xargs exits.
printf '%s\n' "${task_dirs[@]}" | xargs -P "$PARALLEL" -I{} bash -c '
  dir="$1"; shift
  name="$(basename "$dir")"
  el() { local t=$(($(date +%s) - SWEEP_START)); printf "%d:%02d:%02d" $((t / 3600)) $((t % 3600 / 60)) $((t % 60)); }
  echo "  start  $name (at $(el))"
  if "$ROOT/bin/run.sh" "$dir" "$@" >"$LOGS/$name.log" 2>&1; then echo "  done   $name (at $(el))"
  else echo "  FAILED $name at $(el) (see $LOGS/$name.log)"; exit 1; fi
' _ {} ${run_args[@]+"${run_args[@]}"} && tasks_ok=1 || tasks_ok=0

new_runs=()
while IFS= read -r name; do
  [[ -f "$JOBS/$name/sdk.lock.json" ]] && new_runs+=("$JOBS/$name")
done < <(sweep_runs)

if [[ ${#new_runs[@]} -eq 0 ]]; then
  echo "No run folders were created; see the logs in $LOGS" >&2
  exit 1
fi
write_sweep_json
summary_ok=1
(cd "$ROOT" && uv run --quiet python -m skill_uplift summary "${new_runs[@]}" --out "$OUT") || summary_ok=0
# The judge merges the runs' suggested fixes into the summary's Issues (the same
# judge as the runs); a failure keeps the per-run suggestions listed.
JUDGE=auto JUDGE_MODEL=()
for ((i = 0; i < ${#run_args[@]}; i += 2)); do
  [[ "${run_args[i]}" == "--judge" ]] && JUDGE="${run_args[i+1]}"
  [[ "${run_args[i]}" == "--judge-model" ]] && JUDGE_MODEL=(--judge-model "${run_args[i+1]}")
done
if [[ $summary_ok -eq 1 && "$JUDGE" != "none" && "$AGENT" != "nop" && "$AGENT" != "oracle" ]]; then
  (cd "$ROOT" && uv run --quiet python -m skill_uplift merge-issues "${new_runs[@]}" --out "$OUT" \
     --judge "$JUDGE" "${JUDGE_MODEL[@]+"${JUDGE_MODEL[@]}"}") \
    || echo "warning: the judge could not merge the issues; the summary lists each run's suggested fixes" >&2
fi
echo "Summary: $OUT and ${OUT%.*}.html (total elapsed $(elapsed)); sweep folder: ${SWEEP#"$ROOT"/}"
# Results that exist are always written; the exit status still says whether
# every task finished (xargs ran the rest after any failure).
if [[ $tasks_ok -eq 0 || $summary_ok -eq 0 ]]; then
  echo "Some tasks failed; see the logs in $LOGS" >&2
  exit 1
fi
