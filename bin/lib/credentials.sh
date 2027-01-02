# Agent credential discovery, sourced by bin/run.sh.
#
# By default, use the same sources as agent-skills-bench (bin/run.sh and
# config/agents/{claude,codex}.yaml), so a host that runs that bench needs no
# extra setup here. Harbor reads these variables from the host environment, so
# nothing is passed on the command line.
#
# CLAUDE_CODE_OAUTH_TOKEN_FILE opts into a rotating, host-managed token.
# Explicit ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN still takes precedence.
# Default Claude Code discovery:
#   1. ANTHROPIC_API_KEY / CLAUDE_CODE_OAUTH_TOKEN / ANTHROPIC_AUTH_TOKEN already set
#   2. macOS Keychain "Claude Code" (API-key login)
#   3. ~/.claude.json primaryApiKey (Linux API-key login)
#   4. macOS Keychain "Claude Code-credentials" (subscription /login), OAuth access token
#   5. ~/.claude/.credentials.json OAuth access token (Linux subscription login;
#      agent-skills-bench mounts this file, Harbor takes the token instead)
#   ANTHROPIC_BASE_URL is forwarded when set.
#   A subscription access token from 4 or 5 lasts about 8 hours and only the
#   host CLI can renew it (the container gets the access token, never the
#   refresh token). refresh_claude_oauth_if_needed renews it through the host
#   CLI before each arm when it expires within CLAUDE_TOKEN_MIN_MINUTES (90).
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
  if [[ -n "${CLAUDE_CODE_OAUTH_TOKEN_FILE:-}" ]]; then
    unset CLAUDE_CODE_OAUTH_TOKEN CLAUDE_OAUTH_SOURCE
  else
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
        [[ -n "$token" ]] && export CLAUDE_CODE_OAUTH_TOKEN="$token" && CLAUDE_OAUTH_SOURCE="keychain"
      fi
    fi

    if [[ -z "${ANTHROPIC_API_KEY:-}" && -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" && -f "$claude_home/.credentials.json" ]]; then
      local token
      token="$(_json_field "$(cat "$claude_home/.credentials.json")" '(data.get("claudeAiOauth") or {}).get("accessToken")')"
      [[ -n "$token" ]] && export CLAUDE_CODE_OAUTH_TOKEN="$token" && CLAUDE_OAUTH_SOURCE="file"
    fi
  fi  # automatic discovery is disabled when a token file is configured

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

  if [[ -n "${CLAUDE_CODE_OAUTH_TOKEN_FILE:-}" ]]; then
    python3 -I "$ROOT/skill_uplift/claude_auth.py" || return 1
    return 0
  fi

  if [[ -z "${ANTHROPIC_API_KEY:-}${CLAUDE_CODE_OAUTH_TOKEN:-}${ANTHROPIC_AUTH_TOKEN:-}" ]]; then
    echo "error: no Claude credentials found. Sign in once with: claude login" >&2
    return 1
  fi
}

_claude_oauth_blob() {
  case "${CLAUDE_OAUTH_SOURCE:-}" in
    keychain) security find-generic-password -s "Claude Code-credentials" -w 2>/dev/null || true ;;
    file) cat "${CLAUDE_CONFIG_DIR:-$HOME/.claude}/.credentials.json" 2>/dev/null || true ;;
  esac
}

_claude_oauth_minutes_left() {  # prints whole minutes until expiry, or nothing if unknown
  _json_field "$(_claude_oauth_blob)" 'int(((data.get("claudeAiOauth") or {}).get("expiresAt", 0) / 1000 - __import__("time").time()) // 60) if (data.get("claudeAiOauth") or {}).get("expiresAt") else ""'
}

# Renew a subscription access token found by resolve_claude_credentials when it
# expires within CLAUDE_TOKEN_MIN_MINUTES. Renewal is one minimal request
# through the host CLI, which updates the Keychain or credentials file itself.
# Does nothing for API keys or a token the user exported.
refresh_claude_oauth_if_needed() {
  [[ -n "${CLAUDE_OAUTH_SOURCE:-}" ]] || return 0
  local need="${CLAUDE_TOKEN_MIN_MINUTES:-90}" left
  left="$(_claude_oauth_minutes_left)"
  if [[ -n "$left" && "$left" -ge "$need" ]]; then
    return 0
  fi
  if ! command -v claude &>/dev/null; then
    echo "error: the Claude subscription token expires in ${left:-?} min and the claude CLI is not on PATH to renew it." >&2
    return 1
  fi
  echo "Renewing the Claude subscription token through the host CLI (expires in ${left:-?} min)..." >&2
  local scratch
  scratch="$(mktemp -d)"
  # Run without the exported credentials: Claude treats CLAUDE_CODE_OAUTH_TOKEN
  # (and an API key or auth token) as explicit credentials and would use the
  # expired token instead of renewing the stored login.
  (cd "$scratch" && env -u CLAUDE_CODE_OAUTH_TOKEN -u ANTHROPIC_API_KEY -u ANTHROPIC_AUTH_TOKEN \
    claude -p "Reply with the single word OK." --model haiku --max-turns 1 >/dev/null 2>&1) || true
  rmdir "$scratch" 2>/dev/null || true
  left="$(_claude_oauth_minutes_left)"
  if [[ -z "$left" || "$left" -lt "$need" ]]; then
    echo "error: could not renew the Claude subscription token (expires in ${left:-?} min). Run: claude auth login" >&2
    return 1
  fi
  local token
  token="$(_json_field "$(_claude_oauth_blob)" '(data.get("claudeAiOauth") or {}).get("accessToken")')"
  export CLAUDE_CODE_OAUTH_TOKEN="$token"
  echo "Claude subscription token renewed; valid for ${left} min." >&2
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
