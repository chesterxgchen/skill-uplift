# Agent credential discovery, sourced by bin/run.sh.
#
# Same sources and precedence as agent-skills-bench (bin/run.sh and
# config/agents/{claude,codex}.yaml), so a host that runs that bench needs no
# extra setup here. Harbor reads these variables from the host environment, so
# nothing is passed on the command line.
#
# Claude Code, first match wins:
#   1. ANTHROPIC_API_KEY / CLAUDE_CODE_OAUTH_TOKEN / ANTHROPIC_AUTH_TOKEN already set
#   2. macOS Keychain "Claude Code" (API-key login)
#   3. ~/.claude.json primaryApiKey (Linux API-key login)
#   4. macOS Keychain "Claude Code-credentials" (subscription /login), OAuth access token
#   5. ~/.claude/.credentials.json OAuth access token (Linux subscription login;
#      agent-skills-bench mounts this file, Harbor takes the token instead)
#   ANTHROPIC_BASE_URL is forwarded when set.
# Codex:
#   ~/.codex/auth.json (ChatGPT sign-in) when present, else OPENAI_API_KEY.
#   ~/.codex/config.toml and the workspace policy caches are applied by
#   skill_uplift.agents.codex (see run.sh).

_json_field() {  # _json_field <json-text> <python expression on `data`>
  python3 -c 'import json,sys
try:
    data = json.loads(sys.argv[1])
    value = eval(sys.argv[2], {}, {"data": data}) or ""
except Exception:
    value = ""
print(value)' "$1" "$2" 2>/dev/null || true
}

resolve_claude_credentials() {
  local claude_home="${CLAUDE_CONFIG_DIR:-$HOME/.claude}"

  if [[ -z "${ANTHROPIC_API_KEY:-}" ]] && command -v security &>/dev/null; then
    local keychain_key
    keychain_key="$(security find-generic-password -s "Claude Code" -w 2>/dev/null || true)"
    [[ -n "$keychain_key" ]] && export ANTHROPIC_API_KEY="$keychain_key"
  fi

  if [[ -z "${ANTHROPIC_API_KEY:-}" && -f "$HOME/.claude.json" ]]; then
    local api_key
    api_key="$(_json_field "$(cat "$HOME/.claude.json")" 'data.get("primaryApiKey")')"
    [[ "$api_key" == sk-ant-* ]] && export ANTHROPIC_API_KEY="$api_key"
  fi

  if [[ -z "${ANTHROPIC_API_KEY:-}" && -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" ]] && command -v security &>/dev/null; then
    local blob token
    blob="$(security find-generic-password -s "Claude Code-credentials" -w 2>/dev/null || true)"
    if [[ -n "$blob" ]]; then
      token="$(_json_field "$blob" '(data.get("claudeAiOauth") or {}).get("accessToken")')"
      [[ -n "$token" ]] && export CLAUDE_CODE_OAUTH_TOKEN="$token"
    fi
  fi

  if [[ -z "${ANTHROPIC_API_KEY:-}" && -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" && -f "$claude_home/.credentials.json" ]]; then
    local token
    token="$(_json_field "$(cat "$claude_home/.credentials.json")" '(data.get("claudeAiOauth") or {}).get("accessToken")')"
    [[ -n "$token" ]] && export CLAUDE_CODE_OAUTH_TOKEN="$token"
  fi

  # A single API key is a complete credential; drop OAuth/auth-token values so a
  # stale one cannot override it ("401 Invalid bearer token").
  if [[ -n "${ANTHROPIC_API_KEY:-}" ]]; then
    unset CLAUDE_CODE_OAUTH_TOKEN ANTHROPIC_AUTH_TOKEN
  fi

  # A credential pasted across a line wrap keeps an embedded newline, which is
  # an illegal HTTP header value. Strip whitespace; fail on an all-blank value.
  local var value clean
  for var in ANTHROPIC_API_KEY CLAUDE_CODE_OAUTH_TOKEN ANTHROPIC_AUTH_TOKEN; do
    value="${!var:-}"
    [[ -z "$value" ]] && continue
    clean="$(printf '%s' "$value" | tr -d '[:space:]')"
    if [[ -z "$clean" ]]; then
      echo "error: $var contains only whitespace." >&2
      return 2
    fi
    if [[ "$clean" != "$value" ]]; then
      echo "warning: $var contained whitespace (likely a wrapped copy/paste); using the stripped value." >&2
      export "$var=$clean"
    fi
  done

  if [[ -z "${ANTHROPIC_API_KEY:-}${CLAUDE_CODE_OAUTH_TOKEN:-}${ANTHROPIC_AUTH_TOKEN:-}" ]]; then
    echo "error: no Claude credentials found. Sign in once with: claude login" >&2
    return 1
  fi
}

resolve_codex_credentials() {
  local codex_home="${CODEX_HOME:-$HOME/.codex}"
  if [[ -f "$codex_home/auth.json" ]]; then
    # Same as agent-skills-bench, which mounts auth.json by default.
    export CODEX_AUTH_JSON_PATH="$codex_home/auth.json"
  elif [[ -z "${OPENAI_API_KEY:-}" ]]; then
    echo "error: no Codex credentials found. Sign in once with: codex login" >&2
    return 1
  fi
}
