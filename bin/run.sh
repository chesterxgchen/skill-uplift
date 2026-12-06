#!/usr/bin/env bash
# Run one task with and without the NVFLARE skills, as two Harbor jobs.
#
# Usage: bin/run.sh [--task NAME] [--agent claude-code|codex] [--model MODEL] [--attempts N] [--env docker|daytona|...]
# Credentials: Claude Code needs CLAUDE_CODE_OAUTH_TOKEN (from `claude setup-token`)
#              or ANTHROPIC_API_KEY; Codex needs OPENAI_API_KEY.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Optional, git-ignored: export CLAUDE_CODE_OAUTH_TOKEN=... / OPENAI_API_KEY=...
[[ -f "$ROOT/.env" ]] && set -a && source "$ROOT/.env" && set +a
TASK="nvflare-convert-pytorch"
AGENT="claude-code"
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

case "$AGENT" in
  claude-code)
    [[ -n "${CLAUDE_CODE_OAUTH_TOKEN:-}${ANTHROPIC_API_KEY:-}" ]] || {
      echo "Set CLAUDE_CODE_OAUTH_TOKEN (run: claude setup-token) or ANTHROPIC_API_KEY." >&2; exit 1; }
    AUTH_ENV=(CLAUDE_CODE_OAUTH_TOKEN ANTHROPIC_API_KEY) ;;
  codex)
    [[ -n "${OPENAI_API_KEY:-}" ]] || { echo "Set OPENAI_API_KEY." >&2; exit 1; }
    AUTH_ENV=(OPENAI_API_KEY) ;;
  *) AUTH_ENV=() ;;
esac

STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="$ROOT/jobs/$STAMP-$TASK-$AGENT"
mkdir -p "$RUN_DIR"
cp "$ROOT/.cache/sdk/current/lock.json" "$RUN_DIR/sdk.lock.json"

common=(run -p "$ROOT/tasks/$TASK" -a "$AGENT" -k "$ATTEMPTS" -n "$CONCURRENT" --env "$ENV_TYPE" -o "$RUN_DIR")
[[ -n "$MODEL" ]] && common+=(-m "$MODEL")
for var in "${AUTH_ENV[@]}"; do
  [[ -n "${!var:-}" ]] && common+=(--ae "$var=${!var}")
done

echo "== baseline (no skills)"
harbor "${common[@]}" --job-name baseline
echo "== with skills"
harbor "${common[@]}" --job-name with_skills --skill "$SKILLS"

echo "Results: $RUN_DIR"
