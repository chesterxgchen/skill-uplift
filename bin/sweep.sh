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
# Ctrl-C stops every task and removes the run folders this sweep created that
# did not finish (no report.md), plus the sweep's log folder; finished runs are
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
prep=(uv run --quiet python -m skill_uplift prepare --sdk "$SDK")
[[ -n "$ref" ]] && prep+=(--ref "$ref")
[[ -n "$repo" ]] && prep+=(--sdk-repo "$repo")
echo "Preparing the SDK (a new commit builds the wheel, a few minutes; log: $LOGS/prepare.log)"
# A ticker in the background; the build stays in the foreground so Ctrl-C reaches it.
( start=$SECONDS; while sleep 15; do echo "  ... still preparing the SDK ($((SECONDS - start))s)"; done ) &
ticker=$!
prep_ok=1
(cd "$ROOT" && "${prep[@]}" >"$LOGS/prepare.log" 2>&1) || prep_ok=0
kill "$ticker" 2>/dev/null || true
wait "$ticker" 2>/dev/null || true
[[ $prep_ok -eq 1 ]] || { echo "SDK build failed; see $LOGS/prepare.log" >&2; exit 1; }
echo "SDK ready: $(grep -o '"commit": "[0-9a-f]*"' "$LOGS/prepare.log" | head -1 | cut -d'"' -f4 | cut -c1-12)"

before="$LOGS/runs-before.txt"
ls -1 "$JOBS" | sort >"$before"

echo "Running ${#task_dirs[@]} task(s), $PARALLEL at a time; logs in $LOGS"

# Progress at the start and every PROGRESS_SECONDS (default 60): each started task's current arm
# and how many of its trials have finished (Harbor writes a result.json per trial).
progress() {
  sleep 5  # let the first run folders appear, then report at once and every interval
  while true; do
    line=""
    while IFS= read -r run; do
      [[ -f "$JOBS/$run/sdk.lock.json" ]] || continue
      task="${run#*-}"; task="${task%-*-*}"
      if [[ -f "$JOBS/$run/report.md" ]]; then
        line+=$'\n'"  $task: done"
      elif [[ -d "$JOBS/$run/with_skills" || -d "$JOBS/$run/baseline" ]]; then
        arm="baseline"; step="1/2"
        [[ -d "$JOBS/$run/with_skills" ]] && { arm="with skills"; step="2/2"; }
        dir="$JOBS/$run/${arm/ /_}"
        finished=$(find "$dir" -mindepth 2 -maxdepth 2 -name result.json 2>/dev/null | wc -l | tr -d ' ')
        started=$(find "$dir" -mindepth 1 -maxdepth 1 -type d -name '*__*' 2>/dev/null | wc -l | tr -d ' ')
        mins=$(( ($(date +%s) - $(stat -f %m "$JOBS/$run/sdk.lock.json" 2>/dev/null || stat -c %Y "$JOBS/$run/sdk.lock.json")) / 60 ))
        line+=$'\n'"  $task: arm $step ($arm), $finished of $ATTEMPTS trials finished, $((started - finished)) running, ${mins} min elapsed"
      else
        line+=$'\n'"  $task: generating the task"
      fi
    done < <(ls -1 "$JOBS" | sort | comm -13 "$before" -)
    [[ -n "$line" ]] && echo "[$(date +%H:%M)] progress:$line"
    sleep "${PROGRESS_SECONDS:-60}"
  done
}
progress &
progress_pid=$!
trap 'kill "$progress_pid" 2>/dev/null || true' EXIT

# Run folders this sweep created: new since it started, named for one of its tasks.
sweep_runs() {
  ls -1 "$JOBS" | sort | comm -13 "$before" - | while IFS= read -r run; do
    for d in "${task_dirs[@]}"; do
      case "$run" in *-"$(basename "$d")"-*-????) echo "$run"; break ;; esac
    done
  done
}

on_interrupt() {
  trap - INT TERM
  echo
  echo "Stopping: waiting for the tasks to shut down their containers..."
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
  rm -r "${LOGS:?}"
  echo "  removed          ${LOGS#"$ROOT"/}"
  left=$(docker ps -q --filter "label=com.docker.compose.project" --filter "status=running" 2>/dev/null | wc -l | tr -d ' ')
  [[ "$left" != "0" ]] && echo "Note: $left compose container(s) still running; check with: docker ps"
  exit 130
}
trap on_interrupt INT TERM

export ROOT LOGS
# In the foreground: Ctrl-C reaches xargs, run.sh and Harbor together (a
# background job would ignore it), then the trap runs once xargs exits.
printf '%s\n' "${task_dirs[@]}" | xargs -P "$PARALLEL" -I{} bash -c '
  dir="$1"; shift
  name="$(basename "$dir")"
  echo "  start  $name"
  if "$ROOT/bin/run.sh" "$dir" "$@" >"$LOGS/$name.log" 2>&1; then echo "  done   $name"
  else echo "  FAILED $name (see $LOGS/$name.log)"; fi
' _ {} ${run_args[@]+"${run_args[@]}"} || true

new_runs=()
while IFS= read -r name; do
  [[ -f "$JOBS/$name/sdk.lock.json" ]] && new_runs+=("$JOBS/$name")
done < <(sweep_runs)

if [[ ${#new_runs[@]} -eq 0 ]]; then
  echo "No run folders were created; see the logs in $LOGS" >&2
  exit 1
fi
(cd "$ROOT" && uv run --quiet python -m skill_uplift summary "${new_runs[@]}" --out "$OUT")
echo "Summary: $OUT"
