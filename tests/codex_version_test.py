import pytest

pytest.importorskip("harbor")  # the agent adapters run inside Harbor's environment

from skill_uplift.agents.codex import Codex  # noqa: E402


def test_version_skips_a_warning_line():
    out = "WARNING: failed to clean up stale arg0 temp dirs: Cross-device link (os error 18)\ncodex-cli 0.177.4\n"
    assert Codex.parse_version(None, out) == "0.177.4"


def test_plain_version_output():
    assert Codex.parse_version(None, "codex-cli 0.174.0\n") == "0.174.0"
