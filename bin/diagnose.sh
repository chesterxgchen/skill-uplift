#!/usr/bin/env bash
# Agent-driven diagnostics for a run's full report: root-cause analysis of
# with-skills regressions and code-quality evaluation, as in agent-skills-bench.
# The investigator runs in a container (skill-uplift-investigator:<agent>, built
# on first use) with the evidence mounted read-only; reports under RUN_DIR/bench/
# are refreshed when it finishes. bin/run.sh starts this in the background after
# each Claude or Codex run (SKILL_UPLIFT_DIAGNOSTICS=0 turns that off).
#
# Usage: bin/diagnose.sh RUN_DIR [--agent claude|codex]   (default: claude)
#   Codex needs OPENAI_API_KEY: the container gets no host files, so a ChatGPT
#   sign-in (~/.codex/auth.json) cannot be used by the investigator.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 1 || "$1" == -h || "$1" == --help ]]; then
  sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi
RUN_DIR="$(cd "$1" && pwd)"; shift
AGENT=claude
if [[ "${1:-}" == --agent ]]; then AGENT="${2:?--agent needs a value}"; shift 2; fi
# shellcheck source=lib/credentials.sh
source "$ROOT/bin/lib/credentials.sh"
if [[ "$AGENT" == claude ]]; then
  resolve_claude_credentials
  refresh_claude_oauth_if_needed
fi
cd "$ROOT"
exec uv run --quiet python -m skill_uplift diagnose "$RUN_DIR" --agent "$AGENT"
