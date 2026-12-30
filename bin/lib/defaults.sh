# Harness defaults, so a sweep does not change when an agent's own settings do
# (for example the Codex app rewriting the model in ~/.codex/config.toml).
# --model (and --judge-model) override these. An empty value falls back to the
# agent CLI's own default (Codex: model in ~/.codex/config.toml).
# shellcheck disable=SC2034  # read by the scripts that source this file
DEFAULT_CODEX_MODEL="gpt-6.2-sol"
DEFAULT_CLAUDE_MODEL=""
