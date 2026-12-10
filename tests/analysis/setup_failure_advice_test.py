import json
from types import SimpleNamespace

import pytest

from skill_uplift.analysis.harness.reports.insights._sections import _agent_setup_failure


@pytest.mark.parametrize(
    "summary, expected",
    [
        ({"classifier": "harbor", "failure_category": "AgentSetupTimeoutError"}, "AgentSetupTimeoutError"),
        ({"classifier": "harbor", "failure_category": "AgentTimeoutError"}, ""),  # the agent ran
        (None, ""),  # no exception recorded
        ("{not json", ""),
    ],
)
def test_agent_setup_failure(tmp_path, summary, expected):
    if isinstance(summary, dict):
        (tmp_path / "agent_exit_summary.json").write_text(json.dumps(summary))
    elif isinstance(summary, str):
        (tmp_path / "agent_exit_summary.json").write_text(summary)
    assert _agent_setup_failure(SimpleNamespace(mode_dir=tmp_path)) == expected


def test_agent_setup_failure_without_run_folder():
    assert _agent_setup_failure(SimpleNamespace(mode_dir=None)) == ""
