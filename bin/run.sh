#!/usr/bin/env bash
# Run one task with and without the NVFLARE skills, as two Harbor jobs.
#
# Usage: bin/run.sh [--task NAME] [--agent claude|codex] [--model MODEL] [--attempts N]
#                   [--env docker|daytona|...] [--concurrent N]
#
# Credentials: discovered exactly as agent-skills-bench does (see
# bin/lib/credentials.sh). If that bench runs on this host, this does too.
# Model: as in agent-skills-bench, the agent CLI default unless --model is given
# (Codex reads its default from ~/.codex/config.toml).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=lib/credentials.sh
source "$ROOT/bin/lib/credentials.sh"

TASK="nvflare-convert-pytorch"
AGENT="claude"
MODEL=""
ATTEMPTS=1
ENV_TYPE="docker"
CONCURRENT=2

while [[ $# -gt 0 ]]; do
  case "$1" in
    --task) TASK="$2"; shift 2 ;;
    --agent) AGENT="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --attempts) ATTEMPTS="$2"; shift 2 ;;
    --env) ENV_TYPE="$2"; shift 2 ;;
    --concurrent) CONCURRENT="$2"; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

SKILLS="$ROOT/.cache/sdk/current/skills"
[[ -d "$SKILLS" ]] || { echo "Run bin/prepare-sdk.sh first." >&2; exit 1; }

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
RUN_DIR="$ROOT/jobs/$STAMP-$TASK-$AGENT"
mkdir -p "$RUN_DIR"
cp "$ROOT/.cache/sdk/current/lock.json" "$RUN_DIR/sdk.lock.json"

common=(run -p "$ROOT/tasks/$TASK" -k "$ATTEMPTS" -n "$CONCURRENT" --env "$ENV_TYPE" -o "$RUN_DIR" "${agent_args[@]}")

echo "== baseline (no skills)"
harbor "${common[@]}" --job-name baseline
echo "== with skills"
harbor "${common[@]}" --job-name with_skills --skill "$SKILLS"

echo "Results: $RUN_DIR"
