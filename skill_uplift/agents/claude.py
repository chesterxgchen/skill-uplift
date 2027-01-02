"""Harbor Claude Code with a host-managed OAuth token file."""

import os

from harbor.agents.installed.claude_code import ClaudeCode as HarborClaudeCode

from skill_uplift.claude_auth import TOKEN, TOKEN_FILE, read_token


class ClaudeCode(HarborClaudeCode):
    @classmethod
    def check_model_credentials(cls, connection, *, kwargs, env, explicit_env=None):
        # Harbor checks CLAUDE_FORCE_OAUTH before creating a trial. Supply the
        # current token for just that check, without changing the job environment.
        checked = dict(env)
        checked[TOKEN] = read_token(os.environ.get(TOKEN_FILE, ""))
        super().check_model_credentials(connection, kwargs=kwargs, env=checked, explicit_env=explicit_env)

    def _get_env(self, key: str, *alternatives: str) -> str | None:
        # Harbor 0.27.0 resolves this value when building each CLI environment.
        # Only the host may select the source file, never trial-supplied options.
        if key == TOKEN:
            return read_token(os.environ.get(TOKEN_FILE, ""))
        return super()._get_env(key, *alternatives)
