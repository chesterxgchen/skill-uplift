import json

from skill_uplift import summary
from skill_uplift.loaders.harbor import TrialEvidence


def _run(jobs, name, commit):
    run = jobs / name
    run.mkdir(parents=True)
    (run / "sdk.lock.json").write_text(json.dumps({"sdk": "nvflare", "source": {"type": "repo", "commit": commit}}))
    return run


def _trial(arm, reward, seconds, tokens, checks=None):
    return TrialEvidence(
        arm=arm, task="fedstats-tabular", trial=f"{arm}-{reward}", agent="codex", agent_version=None, model=None,
        skills=(), rewards={"reward": reward, **(checks or {})}, reward_valid=True, agent_seconds=seconds,
        total_seconds=None, input_tokens=tokens, cache_tokens=None, output_tokens=None, cost_usd=None, exception=None,
    )


def test_runs_are_selected_by_commit_and_agent(tmp_path):
    keep = _run(tmp_path, "20261212_1-fedstats-tabular-codex-aaaa", "8587f97b7abc")
    _run(tmp_path, "20261212_2-fedstats-tabular-claude-bbbb", "8587f97b7abc")
    _run(tmp_path, "20261212_3-convert-pytorch-codex-cccc", "1111111")
    (tmp_path / "not-a-run").mkdir()
    assert summary.find_runs(tmp_path, commit="8587f97", agent="codex") == [keep]


def test_table_reports_pass_rates_time_and_with_skills_gaps(tmp_path, monkeypatch):
    run = _run(tmp_path, "20261212_1-fedstats-tabular-codex-aaaa", "8587f97b7abc")
    trials = [
        _trial("baseline", 0, 300, 1000, {"job_generated": 0}),
        _trial("with_skills", 1, 200, 1500, {"job_generated": 1}),
        _trial("with_skills", 0, 220, 1700, {"job_generated": 0}),
    ]
    monkeypatch.setattr(summary, "load_run", lambda _: trials)
    text = summary.render([run])
    assert "| fedstats-tabular | codex | 0/1 | 1/2 | +50 pts | 300s | 210s | -90s | +600 |" in text
    assert "8587f97b7abc" in text
    assert "**fedstats-tabular**:" in text and "1/2" in text.split("did not always pass")[1]
