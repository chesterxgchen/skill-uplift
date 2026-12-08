# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pathlib import Path


BENCHMARK_ROOT = Path(__file__).resolve().parents[1]



































def test_write_benchmark_reports_clears_agent_parser_cache(tmp_path, monkeypatch):
    from skill_uplift.analysis.harness.host import runner

    cleared = {"count": 0}

    class CachedParser:
        @staticmethod
        def cache_clear():
            cleared["count"] += 1

    monkeypatch.setattr(runner, "parse_cached_usage_and_activity", CachedParser)
    monkeypatch.setattr(runner.metrics_report, "write_reports", lambda _root, _title: None)
    monkeypatch.setattr(runner.benchmark_insights, "collect_benchmark_runs", lambda _root: {})
    monkeypatch.setattr(runner.benchmark_insights, "benchmark_report", lambda _root, _runs: "report\n")

    statuses = runner.write_benchmark_reports(tmp_path)

    assert statuses == {"metrics_report": 0, "benchmark_insights": 0}
    assert cleared["count"] == 1


def test_write_benchmark_reports_removes_stale_error_files_on_success(tmp_path, monkeypatch):
    from skill_uplift.analysis.harness.host import runner

    (tmp_path / "metrics_report_error.json").write_text('{"old": true}\n', encoding="utf-8")
    (tmp_path / "benchmark_insights_error.json").write_text('{"old": true}\n', encoding="utf-8")

    monkeypatch.setattr(runner.metrics_report, "write_reports", lambda _root, _title: None)
    monkeypatch.setattr(runner.benchmark_insights, "collect_benchmark_runs", lambda _root: {})
    monkeypatch.setattr(runner.benchmark_insights, "benchmark_report", lambda _root, _runs: "report\n")

    statuses = runner.write_benchmark_reports(tmp_path)

    assert statuses == {"metrics_report": 0, "benchmark_insights": 0}
    assert not (tmp_path / "metrics_report_error.json").exists()
    assert not (tmp_path / "benchmark_insights_error.json").exists()








































































