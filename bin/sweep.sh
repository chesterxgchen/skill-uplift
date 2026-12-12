#!/usr/bin/env bash
# Run several catalog tasks against one SDK build, then write one summary table.
#
#   bin/sweep.sh [options] [TASK ...]
#
# TASK is a folder under tasks/<sdk>/ (e.g. fedstats-tabular) or a path.
# Default tasks: fedstats-tabular fedstats-image convert-pytorch convert-lightning
# convert-huggingface.
#
# Options:
#   --parallel N   tasks run at the same time (default: 2). Each task also runs
#                  up to --concurrent trials per arm, so containers = N x that.
#   --sdk NAME     task folder group under tasks/ (default: nvflare)
#   --out FILE     summary file (default: jobs/sweep-<stamp>.md)
#   Any other option (--agent, --model, --ref, --attempts, --concurrent, ...)
#   is passed to bin/run.sh for every task.
#
# Each task's log goes to jobs/sweep-<stamp>-logs/<task>.log. A failed task
# does not stop the others; the summary covers every run that produced trials.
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
    --*) run_args+=("$1" "$2"); shift 2 ;;
    *) tasks+=("$1"); shift ;;
  esac
done
if [[ ${#tasks[@]} -eq 0 ]]; then
  tasks=(fedstats-tabular fedstats-image convert-pytorch convert-lightning convert-huggingface)
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
JOBS="$ROOT/jobs"
LOGS="$JOBS/sweep-$STAMP-logs"
OUT="${OUT:-$JOBS/sweep-$STAMP.md}"
mkdir -p "$LOGS"

task_dirs=()
for t in "${tasks[@]}"; do
  d="$t"
  [[ -d "$d" ]] || d="$ROOT/tasks/$SDK/$t"
  [[ -f "$d/task.toml" ]] || { echo "No task folder for '$t' ($d)" >&2; exit 2; }
  task_dirs+=("$d")
done

# Build the SDK once up front so parallel tasks share the cached build.
ref=""; repo=""
for ((i = 0; i < ${#run_args[@]}; i += 2)); do
  case "${run_args[i]}" in
    --ref) ref="${run_args[i+1]}" ;;
    --sdk-repo) repo="${run_args[i+1]}" ;;
  esac
done
prep=(uv run --quiet python -m skill_uplift prepare --sdk "$SDK")
[[ -n "$ref" ]] && prep+=(--ref "$ref")
[[ -n "$repo" ]] && prep+=(--sdk-repo "$repo")
echo "Preparing the SDK (a new commit builds the wheel, a few minutes; log: $LOGS/prepare.log)"
(cd "$ROOT" && "${prep[@]}" >"$LOGS/prepare.log" 2>&1) || { echo "SDK build failed; see $LOGS/prepare.log" >&2; exit 1; }

before="$LOGS/runs-before.txt"
ls -1 "$JOBS" | sort >"$before"

echo "Running ${#task_dirs[@]} task(s), $PARALLEL at a time; logs in $LOGS"

# Progress every PROGRESS_SECONDS (default 60): each started task's current arm
# and how many of its trials have finished (Harbor writes a result.json per trial).
progress() {
  while sleep "${PROGRESS_SECONDS:-60}"; do
    line=""
    while IFS= read -r run; do
      [[ -f "$JOBS/$run/sdk.lock.json" ]] || continue
      task="${run#*-}"; task="${task%-*-*}"
      arm="baseline"; [[ -d "$JOBS/$run/with_skills" ]] && arm="with_skills"
      done_n=$(find "$JOBS/$run/$arm" -mindepth 2 -maxdepth 2 -name result.json 2>/dev/null | wc -l | tr -d ' ')
      line+="  $task: $arm $done_n done;"
    done < <(ls -1 "$JOBS" | sort | comm -13 "$before" -)
    [[ -n "$line" ]] && echo "[$(date +%H:%M)]${line%;}"
  done
}
progress &
progress_pid=$!
trap 'kill "$progress_pid" 2>/dev/null || true' EXIT

export ROOT LOGS
printf '%s\n' "${task_dirs[@]}" | xargs -P "$PARALLEL" -I{} bash -c '
  dir="$1"; shift
  name="$(basename "$dir")"
  echo "  start  $name"
  if "$ROOT/bin/run.sh" "$dir" "$@" >"$LOGS/$name.log" 2>&1; then echo "  done   $name"
  else echo "  FAILED $name (see $LOGS/$name.log)"; fi
' _ {} ${run_args[@]+"${run_args[@]}"}

# The runs this sweep created: run folders that did not exist before it started.
new_runs=()
while IFS= read -r name; do
  [[ -f "$JOBS/$name/sdk.lock.json" ]] && new_runs+=("$JOBS/$name")
done < <(ls -1 "$JOBS" | sort | comm -13 "$before" -)

if [[ ${#new_runs[@]} -eq 0 ]]; then
  echo "No run folders were created; see the logs in $LOGS" >&2
  exit 1
fi
(cd "$ROOT" && uv run --quiet python -m skill_uplift summary "${new_runs[@]}" --out "$OUT")
echo "Summary: $OUT"
