#!/usr/bin/env bash
# Run one task with and without an SDK's skills, as two Harbor jobs.
#
# Usage: bin/run.sh [--sdk NAME] [--task NAME] [--agent claude|codex] [--model MODEL]
#                   [--attempts N] [--env docker|daytona|...] [--concurrent N]
#   --sdk    SDK plugin under sdks/ (default: nvflare); run bin/prepare-sdk.sh --sdk NAME first
#   --task   task under sdks/<sdk>/tasks/ (default: the profile's default_task)
#
# Credentials: discovered exactly as agent-skills-bench does (bin/lib/credentials.sh).
# Model: the agent CLI default unless --model is given (Codex: model in ~/.codex/config.toml).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=lib/credentials.sh
source "$ROOT/bin/lib/credentials.sh"

SDK="nvflare"
TASK=""
AGENT="claude"
MODEL=""
ATTEMPTS=1
ENV_TYPE="docker"
CONCURRENT=2

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sdk) SDK="$2"; shift 2 ;;
    --task) TASK="$2"; shift 2 ;;
    --agent) AGENT="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --attempts) ATTEMPTS="$2"; shift 2 ;;
    --env) ENV_TYPE="$2"; shift 2 ;;
    --concurrent) CONCURRENT="$2"; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

info="$(cd "$ROOT" && python3 -m skill_uplift info --sdk "$SDK")"
json_get() { python3 -c 'import json,sys;print(json.loads(sys.argv[1]).get(sys.argv[2]) or "")' "$info" "$1"; }
TASKS_DIR="$(json_get tasks_dir)"
PREPARED="$(json_get prepared)"
[[ -n "$TASK" ]] || TASK="$(json_get default_task)"
[[ -n "$TASK" ]] || { echo "error: pass --task (no default_task in sdks/$SDK/profile.toml)" >&2; exit 2; }
[[ -f "$TASKS_DIR/$TASK/task.toml" ]] || { echo "error: no task $TASK under $TASKS_DIR" >&2; exit 2; }
[[ -f "$PREPARED/lock.json" ]] || { echo "error: run bin/prepare-sdk.sh --sdk $SDK first" >&2; exit 1; }
SKILLS="$PREPARED/skills"

agent_args=()
case "$AGENT" in
  claude|claude-code)
    AGENT="claude"
    resolve_claude_credentials
    agent_args+=(-a claude-code)
    [[ -n "$MODEL" ]] && agent_args+=(-m "$MODEL") ;;
  codex)
    resolve_codex_credentials
    codex_home="${CODEX_HOME:-$HOME/.codex}"
    export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
    agent_args+=(-a skill_uplift.agents.codex:Codex)
    if [[ -f "$codex_home/config.toml" ]]; then
      agent_args+=(--ak "config=$codex_home/config.toml")
      # Harbor requires a model name; use the CLI default from config.toml.
      if [[ -z "$MODEL" ]]; then
        MODEL="$(python3 -c 'import sys,tomllib;print(tomllib.load(open(sys.argv[1],"rb")).get("model",""))' "$codex_home/config.toml" 2>/dev/null || true)"
      fi
    fi
    [[ -n "$MODEL" ]] || { echo "error: no Codex model; pass --model or set model in config.toml" >&2; exit 1; }
    [[ "$MODEL" == */* ]] || MODEL="openai/$MODEL"
    agent_args+=(-m "$MODEL") ;;
  *) echo "unknown agent: $AGENT (claude|codex)" >&2; exit 2 ;;
esac

STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="$ROOT/jobs/$STAMP-$SDK-$TASK-$AGENT"
mkdir -p "$RUN_DIR"
cp "$PREPARED/lock.json" "$RUN_DIR/sdk.lock.json"

common=(run -p "$TASKS_DIR/$TASK" -k "$ATTEMPTS" -n "$CONCURRENT" --env "$ENV_TYPE" -o "$RUN_DIR" "${agent_args[@]}")

echo "== baseline (no skills)"
harbor "${common[@]}" --job-name baseline
echo "== with skills"
harbor "${common[@]}" --job-name with_skills --skill "$SKILLS"

echo "Results: $RUN_DIR"
echo "Report:  (cd $ROOT && python3 -m skill_uplift report $RUN_DIR)"
