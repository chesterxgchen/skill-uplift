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

import json
import os
import sys
from pathlib import Path


def test_common_write_json_preserves_existing_file_on_replace_failure(tmp_path, monkeypatch):
    from skill_uplift.analysis.harness import common

    target = tmp_path / "record.json"
    target.write_text('{"status": "old"}', encoding="utf-8")

    def fail_replace(_src, _dst):
        raise OSError("replace failed")

    monkeypatch.setattr(common.os, "replace", fail_replace)

    try:
        common.write_json(target, {"status": "new"})
    except OSError as exc:
        assert "replace failed" in str(exc)
    else:
        raise AssertionError("replace failure should propagate")

    assert target.read_text(encoding="utf-8") == '{"status": "old"}'
    assert list(tmp_path.glob(".record.json.*.tmp")) == []


def test_record_identity_prefers_direct_skill_and_case():
    from skill_uplift.analysis.harness.record_identity import record_case, record_skill

    record = {
        "skill": "direct-skill",
        "case_id": "direct-case",
        "skill_discovery": {"selected_skill": "fallback-skill", "selected_case_id": "fallback-case"},
    }

    assert record_skill(record) == "direct-skill"
    assert record_case(record) == "direct-case"


def test_record_identity_falls_back_to_skill_discovery():
    from skill_uplift.analysis.harness.record_identity import record_case, record_skill

    record = {"skill_discovery": {"selected_skill": "fallback-skill", "selected_case_id": "fallback-case"}}

    assert record_skill(record) == "fallback-skill"
    assert record_case(record) == "fallback-case"


def test_collect_report_artifacts_skips_symlinks(tmp_path):
    from skill_uplift.analysis.harness.artifacts import collect_report_artifacts

    root = tmp_path / "results"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret\n", encoding="utf-8")
    root.joinpath("leak.txt").symlink_to(outside)
    root.joinpath("kept.txt").write_text("normal\n", encoding="utf-8")

    artifacts = collect_report_artifacts(root)

    assert {item["relative_path"] for item in artifacts} == {"kept.txt"}


def test_collect_report_artifacts_does_not_traverse_symlinked_directories(tmp_path):
    if not hasattr(os, "symlink"):
        return
    from skill_uplift.analysis.harness.artifacts import collect_report_artifacts

    root = tmp_path / "results"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    outside.joinpath("leak.txt").write_text("secret\n", encoding="utf-8")
    root.joinpath("linked").symlink_to(outside, target_is_directory=True)
    root.joinpath("kept.txt").write_text("normal\n", encoding="utf-8")

    artifacts = collect_report_artifacts(root)

    assert {item["relative_path"] for item in artifacts} == {"kept.txt"}


def test_workspace_artifact_capture_does_not_traverse_symlinked_directories(tmp_path):
    if not hasattr(os, "symlink"):
        return
    from skill_uplift.analysis.harness.artifacts import capture_workspace_delta, write_workspace_baseline

    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    workspace.joinpath("kept.py").write_text("print('kept')\n", encoding="utf-8")
    outside.joinpath("leak.py").write_text("print('secret')\n", encoding="utf-8")
    workspace.joinpath("linked").symlink_to(outside, target_is_directory=True)
    baseline_path = tmp_path / "baseline.json"

    write_workspace_baseline(workspace, baseline_path)
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    capture_workspace_delta(
        workspace,
        tmp_path / "empty_baseline.json",
        tmp_path / "delta",
        tmp_path / "delta_manifest.json",
        tmp_path / "nvflare",
        include_runtime_artifacts=False,
    )
    manifest = json.loads((tmp_path / "delta_manifest.json").read_text(encoding="utf-8"))

    assert set(baseline["files"]) == {"kept.py"}
    assert {item["path"] for item in manifest["final_files"]} == {"kept.py"}
    assert {item["path"] for item in manifest["changed_files"]} == {"kept.py"}


def test_workspace_artifact_json_writes_use_atomic_helper(tmp_path, monkeypatch):
    from skill_uplift.analysis.harness import artifacts

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    workspace.joinpath("kept.py").write_text("print('kept')\n", encoding="utf-8")
    baseline_path = tmp_path / "baseline.json"
    manifest_path = tmp_path / "delta_manifest.json"
    calls = []

    def fake_write_json_atomic(path, value):
        calls.append((Path(path).name, value))

    monkeypatch.setattr(artifacts, "write_json_atomic", fake_write_json_atomic)

    artifacts.write_workspace_baseline(workspace, baseline_path)
    artifacts.capture_workspace_delta(
        workspace,
        tmp_path / "empty_baseline.json",
        tmp_path / "delta",
        manifest_path,
        tmp_path / "nvflare",
        include_runtime_artifacts=False,
    )

    assert [name for name, _value in calls] == ["baseline.json", "delta_manifest.json"]
    assert calls[0][1]["files"]["kept.py"]["size_bytes"] > 0
    assert calls[1][1]["final_file_manifest_count"] == 1


def test_runtime_artifact_capture_preserves_generic_workspace_json(tmp_path):
    from skill_uplift.analysis.harness.artifacts import capture_workspace_delta, write_workspace_baseline

    workspace = tmp_path / "workspace"
    runtime_root = tmp_path / "nvflare_workspaces"
    workspace.mkdir()
    workspace.joinpath("client.py").write_text("print('client')\n", encoding="utf-8")
    runtime_metric = runtime_root / "job_a" / "server" / "simulate_job" / "metrics" / "custom_results.json"
    runtime_metric.parent.mkdir(parents=True)
    runtime_metric.write_text(
        json.dumps({"server": {"metric": "auroc", "score": 0.8123}}) + "\n",
        encoding="utf-8",
    )
    baseline_path = tmp_path / "baseline.json"
    write_workspace_baseline(workspace, baseline_path)

    capture_workspace_delta(
        workspace,
        baseline_path,
        tmp_path / "delta",
        tmp_path / "delta_manifest.json",
        tmp_path / "agent_runtime",
        extra_runtime_artifact_sources=[("runtime_workspaces", runtime_root)],
    )
    manifest = json.loads((tmp_path / "delta_manifest.json").read_text(encoding="utf-8"))

    assert [item["path"] for item in manifest["runtime_artifacts"]] == [
        "runtime_workspaces/job_a/server/simulate_job/metrics/custom_results.json"
    ]
    assert manifest["runtime_artifacts"][0]["source_mtime_ns"] == runtime_metric.stat().st_mtime_ns


def test_metric_artifact_parser_reads_generic_json_shape(tmp_path):
    from skill_uplift.analysis.harness.metric_artifacts import validation_metric_from_workspace_delta_manifest

    delta = tmp_path / "delta"
    artifact = (
        delta / "runtime_artifacts" / "runtime_workspaces" / "job_a" / "server" / "metrics" / "custom_results.json"
    )
    artifact.parent.mkdir(parents=True)
    artifact.write_text(
        json.dumps({"server": {"metric": "auroc", "score": 0.8123}}) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "delta_dir": str(delta),
        "runtime_artifacts": [
            {
                "path": "runtime_workspaces/job_a/server/metrics/custom_results.json",
                "artifact_path": "runtime_artifacts/runtime_workspaces/job_a/server/metrics/custom_results.json",
            }
        ],
    }

    metric = validation_metric_from_workspace_delta_manifest(manifest, tmp_path / "delta_manifest.json", "AUROC")

    assert metric["name"] == "AUROC"
    assert metric["value"] == 0.8123
    assert metric["source"] == "metrics_artifact"


def test_metric_artifact_parser_recognizes_val_prefixed_metric_names(tmp_path):
    from skill_uplift.analysis.harness.metric_artifacts import validation_metric_from_workspace_delta_manifest

    delta = tmp_path / "delta"
    artifact = delta / "runtime_artifacts" / "metrics_summary.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text(
        json.dumps({"final_aggregated_metrics": [{"name": "val_auroc", "value": 0.7757}]}),
        encoding="utf-8",
    )
    manifest = {
        "delta_dir": str(delta),
        "runtime_artifacts": [{"artifact_path": "runtime_artifacts/metrics_summary.json"}],
    }

    metric = validation_metric_from_workspace_delta_manifest(manifest, tmp_path / "delta_manifest.json", "AUROC")

    assert metric["name"] == "AUROC"
    assert metric["value"] == 0.7757


def test_metric_artifact_parser_infers_structured_key_metric_when_expected_missing(tmp_path):
    from skill_uplift.analysis.harness.metric_artifacts import validation_metric_from_workspace_delta_manifest

    delta = tmp_path / "delta"
    artifact = delta / "runtime_artifacts" / "metrics_summary.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text(
        json.dumps(
            {
                "final_aggregated_metrics": [
                    {"name": "val_loss", "value": 0.5504},
                    {"name": "val_acc", "value": 0.6947},
                    {"name": "val_auroc", "value": 0.7446},
                ],
                "key_metric": {"name": "val_auroc", "mode": "max"},
                "best_metrics": [{"name": "val_auroc", "value": 0.7451}],
            }
        ),
        encoding="utf-8",
    )
    manifest = {
        "delta_dir": str(delta),
        "runtime_artifacts": [{"artifact_path": "runtime_artifacts/metrics_summary.json"}],
    }

    metric = validation_metric_from_workspace_delta_manifest(manifest, tmp_path / "delta_manifest.json")

    assert metric["name"] == "AUROC"
    assert metric["value"] == 0.7451
    assert metric["source"] == "metrics_artifact"


def test_metric_artifact_parser_does_not_guess_ambiguous_metric_without_key(tmp_path):
    from skill_uplift.analysis.harness.metric_artifacts import validation_metric_from_workspace_delta_manifest

    delta = tmp_path / "delta"
    artifact = delta / "runtime_artifacts" / "metrics_summary.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text(
        json.dumps(
            {
                "final_aggregated_metrics": [
                    {"name": "val_loss", "value": 0.5504},
                    {"name": "val_acc", "value": 0.6947},
                    {"name": "val_auroc", "value": 0.7446},
                ]
            }
        ),
        encoding="utf-8",
    )
    manifest = {
        "delta_dir": str(delta),
        "runtime_artifacts": [{"artifact_path": "runtime_artifacts/metrics_summary.json"}],
    }

    assert validation_metric_from_workspace_delta_manifest(manifest, tmp_path / "delta_manifest.json") == {}


def test_metric_artifact_parser_falls_back_to_local_replay_delta_dir(tmp_path):
    from skill_uplift.analysis.harness.metric_artifacts import validation_metric_from_workspace_delta_manifest

    mode_dir = tmp_path / "mode=with_skills"
    artifact = mode_dir / "workspace_delta" / "runtime_artifacts" / "metrics_summary.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text(
        json.dumps({"final_aggregated_metrics": [{"name": "val_auroc", "value": 0.7757}]}),
        encoding="utf-8",
    )
    manifest = {
        "delta_dir": "/workspace/results/workspace_delta",
        "runtime_artifacts": [{"artifact_path": "runtime_artifacts/metrics_summary.json"}],
    }

    metric = validation_metric_from_workspace_delta_manifest(
        manifest, mode_dir / "workspace_delta_manifest.json", "AUROC"
    )

    assert metric["value"] == 0.7757


def test_metric_artifact_parser_prefers_runtime_artifacts_over_changed_files(tmp_path):
    from skill_uplift.analysis.harness.metric_artifacts import validation_metric_from_workspace_delta_manifest

    delta = tmp_path / "delta"
    changed_artifact = (
        delta / "changed_files" / "fl_workspace" / "job_a" / "server" / "simulate_job" / "metrics" / "summary.json"
    )
    runtime_artifact = delta / "runtime_artifacts" / "server" / "simulate_job" / "metrics" / "summary.json"
    changed_artifact.parent.mkdir(parents=True)
    runtime_artifact.parent.mkdir(parents=True)
    changed_artifact.write_text(json.dumps({"server": {"metric": "auroc", "score": 0.1111}}), encoding="utf-8")
    runtime_artifact.write_text(json.dumps({"server": {"metric": "auroc", "score": 0.8123}}), encoding="utf-8")
    manifest = {
        "delta_dir": str(delta),
        "changed_files": [
            {
                "path": "fl_workspace/job_a/server/simulate_job/metrics/summary.json",
                "artifact_path": "changed_files/fl_workspace/job_a/server/simulate_job/metrics/summary.json",
            }
        ],
        "runtime_artifacts": [
            {
                "path": "server/simulate_job/metrics/summary.json",
                "artifact_path": "runtime_artifacts/server/simulate_job/metrics/summary.json",
            }
        ],
    }

    metric = validation_metric_from_workspace_delta_manifest(manifest, tmp_path / "delta_manifest.json", "AUROC")

    assert metric["value"] == 0.8123
    assert "/runtime_artifacts/" in metric["source_path"]


def test_metric_artifact_parser_prefers_final_runtime_metrics_over_probe_metrics(tmp_path):
    from skill_uplift.analysis.harness.metric_artifacts import validation_metric_from_workspace_delta_manifest

    delta = tmp_path / "delta"
    final_artifact = (
        delta
        / "runtime_artifacts"
        / "runtime_workspaces"
        / "ames-smiles-fedavg"
        / "server"
        / "simulate_job"
        / "metrics"
        / "metrics_summary.json"
    )
    probe_artifact = (
        delta
        / "runtime_artifacts"
        / "runtime_workspaces"
        / "ames-smiles-fedavg-inproc-probe"
        / "server"
        / "simulate_job"
        / "metrics"
        / "metrics_summary.json"
    )
    final_artifact.parent.mkdir(parents=True)
    probe_artifact.parent.mkdir(parents=True)
    final_artifact.write_text(
        json.dumps({"final_aggregated_metrics": [{"name": "val_auroc", "value": 0.4860}]}),
        encoding="utf-8",
    )
    probe_artifact.write_text(
        json.dumps({"final_aggregated_metrics": [{"name": "val_auroc", "value": 0.3984}]}),
        encoding="utf-8",
    )
    manifest = {
        "delta_dir": str(delta),
        "runtime_artifacts": [
            {
                "path": "runtime_workspaces/ames-smiles-fedavg/server/simulate_job/metrics/metrics_summary.json",
                "artifact_path": (
                    "runtime_artifacts/runtime_workspaces/ames-smiles-fedavg/server/simulate_job/metrics/"
                    "metrics_summary.json"
                ),
            },
            {
                "path": (
                    "runtime_workspaces/ames-smiles-fedavg-inproc-probe/server/simulate_job/metrics/"
                    "metrics_summary.json"
                ),
                "artifact_path": (
                    "runtime_artifacts/runtime_workspaces/ames-smiles-fedavg-inproc-probe/server/simulate_job/"
                    "metrics/metrics_summary.json"
                ),
            },
        ],
    }

    metric = validation_metric_from_workspace_delta_manifest(manifest, tmp_path / "delta_manifest.json", "AUROC")

    assert metric["value"] == 0.4860
    assert "inproc-probe" not in metric["source_path"]


def test_metric_artifact_parser_recovers_final_site_metric_from_runtime_logs(tmp_path):
    from skill_uplift.analysis.harness.metric_artifacts import validation_metric_from_workspace_delta_manifest

    delta = tmp_path / "delta"

    def write_log(rel_path: str, text: str) -> dict[str, str]:
        artifact = delta / "runtime_artifacts" / rel_path
        artifact.parent.mkdir(parents=True)
        artifact.write_text(text, encoding="utf-8")
        return {
            "path": rel_path,
            "artifact_path": f"runtime_artifacts/{rel_path}",
        }

    manifest = {
        "delta_dir": str(delta),
        "runtime_artifacts": [
            write_log(
                "runtime_workspaces/ames-fedavg-smoke/site-1/log.txt",
                "round=0 val_auroc=0.9100\nround=1 val_auroc=0.9200\n",
            ),
            write_log(
                "runtime_workspaces/ames-fedavg-smoke/site-2/log.txt",
                "round=0 val_auroc=0.9300\nround=1 val_auroc=0.9400\n",
            ),
            write_log(
                "runtime_workspaces/ames-fedavg-smoke/site-3/log.txt",
                "round=0 val_auroc=0.9500\nround=1 val_auroc=0.9600\n",
            ),
            write_log(
                "runtime_workspaces/ames-fedavg/site-1/log.txt",
                "round=0 val_auroc=0.7100\nround=2 val_auroc=0.7300\n",
            ),
            write_log(
                "runtime_workspaces/ames-fedavg/site-2/log.txt",
                "round=0 val_auroc=0.7900\nround=2 val_auroc=0.8100\n",
            ),
        ],
    }

    metric = validation_metric_from_workspace_delta_manifest(manifest, tmp_path / "delta_manifest.json", "AUROC")

    assert metric["name"] == "AUROC"
    assert metric["source"] == "runtime_log_artifact"
    assert metric["value"] == 0.77
    assert metric["value_scope"] == "fl_summary_metric"
    assert metric["site_values"] == [0.73, 0.81]
    assert "runtime_workspaces/ames-fedavg/site-1/log.txt" in metric["source_path"]
    assert "smoke" not in metric["source_path"]


def test_metric_artifact_parser_prefers_structured_metrics_over_runtime_logs(tmp_path):
    from skill_uplift.analysis.harness.metric_artifacts import validation_metric_from_workspace_delta_manifest

    delta = tmp_path / "delta"
    metrics = delta / "runtime_artifacts" / "runtime_workspaces" / "ames-fedavg" / "server" / "metrics_summary.json"
    log = delta / "runtime_artifacts" / "runtime_workspaces" / "ames-fedavg" / "site-1" / "log.txt"
    metrics.parent.mkdir(parents=True)
    log.parent.mkdir(parents=True)
    metrics.write_text(
        json.dumps({"final_aggregated_metrics": [{"name": "val_auroc", "value": 0.7545}]}),
        encoding="utf-8",
    )
    log.write_text("round=0 val_auroc=0.9900\n", encoding="utf-8")
    manifest = {
        "delta_dir": str(delta),
        "runtime_artifacts": [
            {
                "path": "runtime_workspaces/ames-fedavg/site-1/log.txt",
                "artifact_path": "runtime_artifacts/runtime_workspaces/ames-fedavg/site-1/log.txt",
            },
            {
                "path": "runtime_workspaces/ames-fedavg/server/metrics_summary.json",
                "artifact_path": "runtime_artifacts/runtime_workspaces/ames-fedavg/server/metrics_summary.json",
            },
        ],
    }

    metric = validation_metric_from_workspace_delta_manifest(manifest, tmp_path / "delta_manifest.json", "AUROC")

    assert metric["source"] == "metrics_artifact"
    assert metric["value"] == 0.7545
    assert metric["source_path"].endswith("metrics_summary.json")


def test_runtime_log_metric_requires_captured_runtime_artifact_path():
    from skill_uplift.analysis.harness.reports._events import artifact_validation_metric_is_runtime_evidence

    base_metric = {
        "name": "AUROC",
        "value": 0.8123,
        "reported_values": [0.8123],
        "reported_value_entries": [
            {"label": "artifact aggregated validation metric final log mean AUROC", "value": 0.8123}
        ],
        "source": "runtime_log_artifact",
    }

    assert not artifact_validation_metric_is_runtime_evidence({"validation_metric": base_metric})
    assert not artifact_validation_metric_is_runtime_evidence(
        {
            "validation_metric": {
                **base_metric,
                "source_path": "workspace_delta/changed_files/runtime_workspaces/ames/site-1/log.txt",
            }
        }
    )
    assert artifact_validation_metric_is_runtime_evidence(
        {
            "validation_metric": {
                **base_metric,
                "source_path": "workspace_delta/runtime_artifacts/runtime_workspaces/ames/site-1/log.txt",
            }
        }
    )


def test_runtime_artifact_gate_rejects_copied_workspace_for_renamed_delta_dir():
    from skill_uplift.analysis.harness.metric_artifacts import metric_source_path_is_runtime_artifact

    # A copied workspace-change file under a non-``workspace_delta`` delta root must
    # be rejected even though the path nests a ``runtime_artifacts`` segment.
    assert not metric_source_path_is_runtime_artifact("delta/changed_files/job/runtime_artifacts/metrics_summary.json")
    assert not metric_source_path_is_runtime_artifact(
        "delta/workspace_added_files/job/runtime_artifacts/metrics_summary.json"
    )
    assert not metric_source_path_is_runtime_artifact(
        "delta/workspace_modified_files/job/runtime_artifacts/metrics_summary.json"
    )
    # Genuine runtime output under a renamed delta root is still accepted.
    assert metric_source_path_is_runtime_artifact("delta/runtime_artifacts/job/server/metrics_summary.json")


def test_runtime_artifact_gate_accepts_copied_key_outside_delta_category():
    from skill_uplift.analysis.harness.metric_artifacts import metric_source_path_is_runtime_artifact

    # A copied workspace-change category name that only appears as an ancestor of
    # the delta root must not reject genuine runtime output nested directly under
    # ``workspace_delta/runtime_artifacts``.
    assert metric_source_path_is_runtime_artifact(
        "/tmp/changed_files/run/workspace_delta/runtime_artifacts/metrics_summary.json"
    )
    # A copied category name nested *inside* the runtime artifacts tree (after the
    # ``runtime_artifacts`` segment) is a genuine runtime path and is accepted.
    assert metric_source_path_is_runtime_artifact(
        "delta/runtime_artifacts/runtime_workspaces/changed_files/site-1/log.txt"
    )


def test_runtime_artifact_gate_rejects_embedded_canonical_boundary():
    from skill_uplift.analysis.harness.metric_artifacts import metric_source_path_is_runtime_artifact

    # A copied workspace-change file can embed a second
    # ``workspace_delta/runtime_artifacts`` pair under a copied category. The
    # canonical boundary must be anchored on the *actual* (first) delta root, so
    # such a path is rejected even though it ends in ``workspace_delta/runtime_artifacts``.
    assert not metric_source_path_is_runtime_artifact(
        "workspace_delta/changed_files/workspace_delta/runtime_artifacts/metrics_summary.json"
    )
    assert not metric_source_path_is_runtime_artifact(
        "workspace_delta/workspace_added_files/job/workspace_delta/runtime_artifacts/metrics_summary.json"
    )


def test_metric_artifact_parser_ignores_config_thresholds(tmp_path):
    from skill_uplift.analysis.harness.metric_artifacts import validation_metric_from_workspace_delta_manifest

    delta = tmp_path / "delta"
    config_artifact = (
        delta
        / "runtime_artifacts"
        / "job"
        / "server"
        / "simulate_job"
        / "app_server"
        / "config"
        / "config_fed_server.json"
    )
    metric_artifact = (
        delta / "changed_files" / "nvflare_workspace" / "server" / "simulate_job" / "metrics" / "metrics_summary.json"
    )
    config_artifact.parent.mkdir(parents=True)
    metric_artifact.parent.mkdir(parents=True)
    config_artifact.write_text(
        json.dumps({"workflows": [{"args": {"stop_cond": "auroc >= 1.0"}}]}),
        encoding="utf-8",
    )
    metric_artifact.write_text(
        json.dumps(
            {
                "final_aggregated_metrics": [{"name": "auroc", "value": 0.7545324620005226}],
                "best_metrics": [{"name": "auroc", "value": 0.7545305804440982}],
            }
        ),
        encoding="utf-8",
    )
    manifest = {
        "delta_dir": str(delta),
        "runtime_artifacts": [
            {
                "path": "job/server/simulate_job/app_server/config/config_fed_server.json",
                "artifact_path": "runtime_artifacts/job/server/simulate_job/app_server/config/config_fed_server.json",
            }
        ],
        "changed_files": [
            {
                "path": "nvflare_workspace/server/simulate_job/metrics/metrics_summary.json",
                "artifact_path": "changed_files/nvflare_workspace/server/simulate_job/metrics/metrics_summary.json",
            }
        ],
    }

    metric = validation_metric_from_workspace_delta_manifest(manifest, tmp_path / "delta_manifest.json", "AUROC")

    assert metric["value"] == 0.7545305804440982
    assert "metrics_summary.json" in metric["source_path"]


def test_parse_usage_activity_scans_hints_from_raw_line_without_json_reserialize(tmp_path, monkeypatch):
    from skill_uplift.analysis.harness import events

    events_path = tmp_path / "events.jsonl"
    events_path.write_text(json.dumps({"type": "turn", "message": "read SKILL.md"}) + "\n", encoding="utf-8")

    monkeypatch.setattr(events.json, "dumps", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unused")))

    _usage, activity = events.parse_usage_and_activity_data(events_path)

    assert activity["hint_counts"]["skill_md"] == 1


def test_parse_usage_activity_caps_command_list(tmp_path):
    from skill_uplift.analysis.harness import events

    events_path = tmp_path / "events.jsonl"
    with events_path.open("w", encoding="utf-8") as stream:
        for index in range(events.MAX_ACTIVITY_COMMANDS + 3):
            stream.write(json.dumps({"type": "turn", "cmd": f"python job.py --round {index}"}) + "\n")

    _usage, activity = events.parse_usage_and_activity_data(events_path)

    assert activity["command_count"] == events.MAX_ACTIVITY_COMMANDS + 3
    assert len(activity["commands"]) == events.MAX_ACTIVITY_COMMANDS
    assert activity["unique_command_count"] == events.MAX_ACTIVITY_COMMANDS + 3
    assert activity["commands_truncated"] is True


def test_parse_usage_activity_counts_usage_objects_without_retaining_them(tmp_path):
    from skill_uplift.analysis.harness import events

    events_path = tmp_path / "events.jsonl"
    with events_path.open("w", encoding="utf-8") as stream:
        for index in range(1205):
            stream.write(json.dumps({"type": "turn", "usage": {"total_tokens": index}}) + "\n")

    usage, _activity = events.parse_usage_and_activity_data(events_path)

    assert usage["usage_objects_seen"] == 1205


def test_parse_usage_activity_bounds_distinct_tracking_structures(tmp_path, monkeypatch):
    from skill_uplift.analysis.harness import events

    monkeypatch.setattr(events, "MAX_TRACKED_EVENT_TYPES", 2)
    monkeypatch.setattr(events, "MAX_TRACKED_COMMAND_PREFIXES", 2)
    monkeypatch.setattr(events, "MAX_TRACKED_UNIQUE_COMMANDS", 2)
    events_path = tmp_path / "events.jsonl"
    with events_path.open("w", encoding="utf-8") as stream:
        for index in range(5):
            stream.write(
                json.dumps(
                    {
                        "type": f"event-{index}",
                        "cmd": f"tool-{index} --arg",
                        "input_tokens": index,
                        "output_tokens": index + 10,
                    }
                )
                + "\n"
            )

    usage, activity = events.parse_usage_and_activity_data(events_path)

    assert usage["max_input_tokens"] == 4
    assert usage["max_output_tokens"] == 14
    assert len(activity["event_types"]) == 2
    assert activity["event_types_truncated"] is True
    assert len(activity["command_prefix_counts"]) == 2
    assert activity["command_prefix_counts_truncated"] is True
    assert activity["unique_command_count"] == 2
    assert activity["unique_commands_truncated"] is True
































def test_available_skill_names_skips_symlinked_skill_directories(tmp_path, monkeypatch):
    from skill_uplift.analysis.harness import records

    agent_home = tmp_path / "agent-home"
    skills_root = agent_home / "skills"
    outside = tmp_path / "outside-skills"
    skills_root.mkdir(parents=True)
    outside.mkdir()
    (skills_root / "nvflare-real").mkdir()
    try:
        (skills_root / "nvflare-linked").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        return
    monkeypatch.setenv("BENCHMARK_AGENT_HOME", str(agent_home))

    assert records.available_skill_names() == {"nvflare-real"}


def test_infer_from_events_scores_installed_skill_names_in_single_pass(monkeypatch):
    from skill_uplift.analysis.harness import records

    monkeypatch.setattr(records, "available_skill_names", lambda: {"nvflare-a", "nvflare-b"})

    inferred = records.infer_from_events("nvflare-a did work. nvflare-b helped. nvflare-b finished.")

    assert inferred["skill"] == "nvflare-b"
    assert inferred["skill_source"] == "installed_skill_name_seen_in_events"


def test_infer_from_events_caps_installed_skill_name_candidates(monkeypatch):
    from skill_uplift.analysis.harness import records

    skill_names = {f"nvflare-skill-{index:03d}" for index in range(75)}
    monkeypatch.setattr(records, "available_skill_names", lambda: skill_names)

    inferred = records.infer_from_events("nvflare-skill-001 did work.")

    assert inferred["parser_warnings"]
    assert "capped at 50 candidates" in inferred["parser_warnings"][0]


def test_infer_from_events_uses_case_id_boundaries(monkeypatch):
    from skill_uplift.analysis.harness import records

    monkeypatch.setattr(records, "available_skill_names", lambda: {"nvflare-a"})
    monkeypatch.setattr(records, "eval_case_ids_for_skill", lambda _skill: ["basic", "basic-v2"])

    inferred = records.infer_from_events("nvflare-a ran case basic-v2 successfully.")

    assert inferred["case_id"] == "basic-v2"


def test_eval_case_ids_for_skill_skips_oversized_evals_json(tmp_path, monkeypatch):
    from skill_uplift.analysis.harness import records

    agent_home = tmp_path / "agent-home"
    evals_dir = agent_home / "skills" / "nvflare-a" / "evals"
    evals_dir.mkdir(parents=True)
    with evals_dir.joinpath("evals.json").open("wb") as stream:
        stream.truncate(records.MAX_EVALS_FILE_BYTES + 1)
    monkeypatch.setenv("BENCHMARK_AGENT_HOME", str(agent_home))
    monkeypatch.setattr(
        records,
        "load_json",
        lambda _path, default=None: (_ for _ in ()).throw(AssertionError("oversized evals should not load")),
    )

    assert records.eval_case_ids_for_skill("nvflare-a") == []


def test_load_text_caps_bytes(tmp_path):
    from skill_uplift.analysis.harness.records import load_text

    path = tmp_path / "events.jsonl"
    path.write_bytes(b"abcdef")

    assert load_text(path, max_bytes=3) == "abc"


def test_synthesize_agent_record_caps_event_text_for_identity(tmp_path, monkeypatch):
    from skill_uplift.analysis.harness import records

    monkeypatch.setattr(records, "MAX_EVENTS_TEXT_BYTES", 8)
    monkeypatch.setattr(records, "available_skill_names", lambda: {"nvflare-large"})
    monkeypatch.setattr(records, "eval_case_ids_for_skill", lambda _skill: [])
    records_dir = tmp_path / "records"
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    usage_path = tmp_path / "usage.json"
    activity_path = tmp_path / "activity.json"
    events_path = tmp_path / "agent_events.jsonl"
    last_message_path = tmp_path / "agent_last_message.txt"
    workspace_delta_path = tmp_path / "workspace_delta_manifest.json"
    usage_path.write_text("{}\n", encoding="utf-8")
    activity_path.write_text("{}\n", encoding="utf-8")
    events_path.write_text("prefixxx nvflare-large should not be read\n", encoding="utf-8")
    last_message_path.write_text("done\n", encoding="utf-8")
    workspace_delta_path.write_text("{}\n", encoding="utf-8")
    agent_record_path = records_dir / "with_skills_agent_record.json"

    records.synthesize_agent_record(
        records.AgentRecordSynthesisInputs(
            agent_record_path=agent_record_path,
            records_dir=records_dir,
            events_path=events_path,
            usage_path=usage_path,
            activity_path=activity_path,
            last_message_path=last_message_path,
            input_dir=input_dir,
            mode="with_skills",
            elapsed_seconds=1,
            agent_exit=0,
            skills_enabled=True,
            skill_run_mode="with_skills",
            agent="codex",
            agent_model="test-model",
            run_start_time_ns=0,
            workspace_delta_manifest_path=workspace_delta_path,
        )
    )

    record = json.loads(agent_record_path.read_text(encoding="utf-8"))
    assert "skill" not in record
    assert record["event_identity_inference"]["skill"] == ""


def test_records_synthesize_cli_accepts_prompt_path(tmp_path, monkeypatch):
    from skill_uplift.analysis.harness import records

    captured = {}
    prompt = tmp_path / "prompt.txt"

    def capture_synthesis(inputs):
        captured["inputs"] = inputs

    monkeypatch.setattr(records, "synthesize_agent_record", capture_synthesis)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "records.py",
            "synthesize",
            str(tmp_path / "agent_record.json"),
            str(tmp_path / "records"),
            str(tmp_path / "events.jsonl"),
            str(tmp_path / "usage.json"),
            str(tmp_path / "activity.json"),
            str(tmp_path / "last_message.txt"),
            str(tmp_path / "input"),
            "with_skills",
            "12",
            "0",
            "true",
            "with_skills",
            "test-model",
            "123456",
            str(tmp_path / "workspace_delta_manifest.json"),
            "--agent",
            "codex",
            "--prompt",
            str(prompt),
        ],
    )

    records.main()

    assert captured["inputs"].prompt_path == prompt


def test_iter_json_records_enforces_file_count_limit(tmp_path, monkeypatch):
    from skill_uplift.analysis.harness import records

    for index in range(3):
        (tmp_path / f"record-{index}.json").write_text(
            json.dumps({"skill": "nvflare-test", "case_id": f"case-{index}"}),
            encoding="utf-8",
        )
    monkeypatch.setattr(records, "MAX_JSON_RECORD_FILES", 1)

    loaded = list(records.iter_json_records(tmp_path))

    assert len(loaded) == 1


def test_iter_json_records_skips_oversized_json_files(tmp_path, monkeypatch):
    from skill_uplift.analysis.harness import records

    small = tmp_path / "small.json"
    small.write_text(json.dumps({"skill": "nvflare-test"}), encoding="utf-8")
    (tmp_path / "large.json").write_text(
        json.dumps({"skill": "nvflare-large-value-that-exceeds-the-limit"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(records, "MAX_JSON_RECORD_FILE_BYTES", small.stat().st_size)

    loaded = list(records.iter_json_records(tmp_path))

    assert [record["skill"] for _path, record in loaded] == ["nvflare-test"]


def test_iter_json_records_file_count_limit_ignores_oversized_skips(tmp_path, monkeypatch):
    from skill_uplift.analysis.harness import records

    small = tmp_path / "small.json"
    small.write_text(json.dumps({"skill": "nvflare-test"}), encoding="utf-8")
    oversized = tmp_path / "oversized.json"
    oversized.write_text(json.dumps({"skill": "nvflare-oversized", "payload": "too-large"}), encoding="utf-8")
    monkeypatch.setattr(records, "MAX_JSON_RECORD_FILES", 1)
    monkeypatch.setattr(records, "MAX_JSON_RECORD_FILE_BYTES", small.stat().st_size)

    loaded = list(records.iter_json_records(tmp_path))

    assert [record["skill"] for _path, record in loaded] == ["nvflare-test"]


def test_iter_json_records_does_not_traverse_symlinked_directories(tmp_path):
    if not hasattr(os, "symlink"):
        return
    from skill_uplift.analysis.harness import records

    outside = tmp_path / "outside"
    outside.mkdir()
    outside.joinpath("external.json").write_text(json.dumps({"skill": "external"}), encoding="utf-8")
    records_root = tmp_path / "records"
    records_root.mkdir()
    records_root.joinpath("local.json").write_text(json.dumps({"skill": "local"}), encoding="utf-8")
    records_root.joinpath("linked").symlink_to(outside, target_is_directory=True)

    loaded = list(records.iter_json_records(records_root))

    assert [record["skill"] for _path, record in loaded] == ["local"]










def test_finalize_timing_uses_named_lifecycle_epochs(tmp_path):
    from skill_uplift.analysis.harness.common import write_json
    from skill_uplift.analysis.harness.timing import LifecycleEpochs, finalize_timing

    summary_path = tmp_path / "run_summary.json"
    record_path = tmp_path / "record.json"
    activity_path = tmp_path / "agent_activity.json"
    timing_path = tmp_path / "timing.json"
    write_json(summary_path, {"process_metrics": {}})
    write_json(record_path, {"process_metrics": {}})
    write_json(activity_path, {"event_count": 3, "command_count": 2})

    finalize_timing(
        summary_path,
        record_path,
        timing_path,
        activity_path,
        LifecycleEpochs(
            script_start=10,
            skill_availability_start=11,
            skill_availability_end=13,
            input_copy_start=13,
            input_copy_end=17,
            prompt_prep_start=18,
            prompt_prep_end=20,
            agent_start=21,
            agent_end=31,
            post_process_start=31,
            post_process_end=35,
            report_outcome_start=36,
            report_outcome_end=37,
            script_end=40,
        ),
    )

    timing = json.loads(timing_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert timing["phase_seconds"] == {
        "container_elapsed_seconds": 30,
        "setup_elapsed_seconds": 11,
        "skill_exposure_elapsed_seconds": 2,
        "input_copy_elapsed_seconds": 4,
        "prompt_prepare_elapsed_seconds": 2,
        "agent_elapsed_seconds": 10,
        "post_process_elapsed_seconds": 4,
        "report_elapsed_seconds": 1,
    }
    assert summary["activity"]["event_count"] == 3
    assert summary["activity"]["command_count"] == 2
    assert record["process_metrics"]["phase_seconds"]["agent_elapsed_seconds"] == 10


def test_finalize_timing_creates_missing_output_parents(tmp_path):
    from skill_uplift.analysis.harness.common import write_json
    from skill_uplift.analysis.harness.timing import LifecycleEpochs, finalize_timing

    summary_path = tmp_path / "run_summary.json"
    timing_path = tmp_path / "timing.json"
    activity_path = tmp_path / "agent_activity.json"
    record_path = tmp_path / "missing_parent" / "record.json"
    write_json(summary_path, {"process_metrics": {}})
    write_json(activity_path, {})

    finalize_timing(
        summary_path,
        record_path,
        timing_path,
        activity_path,
        LifecycleEpochs(
            script_start=10,
            skill_availability_start=11,
            skill_availability_end=13,
            input_copy_start=13,
            input_copy_end=17,
            prompt_prep_start=18,
            prompt_prep_end=20,
            agent_start=21,
            agent_end=31,
            post_process_start=31,
            post_process_end=35,
            report_outcome_start=36,
            report_outcome_end=37,
            script_end=40,
        ),
    )

    assert record_path.is_file()
    assert json.loads(record_path.read_text(encoding="utf-8"))["process_metrics"]["agent_elapsed_seconds"] == 10
    assert json.loads(timing_path.read_text(encoding="utf-8"))["phase_seconds"]["agent_elapsed_seconds"] == 10


def test_atomic_json_writer_cleans_staged_temp_file_when_dump_fails(tmp_path, monkeypatch):
    from skill_uplift.analysis.harness import timing

    def fail_json_dump(*_args, **_kwargs):
        raise TypeError("cannot serialize")

    monkeypatch.setattr(timing.json, "dump", fail_json_dump)

    try:
        timing._write_json_files_atomic({tmp_path / "out.json": {"bad": object()}})
    except TypeError:
        pass
    else:
        raise AssertionError("json dump failure should propagate")

    assert list(tmp_path.iterdir()) == []










def test_infer_from_events_takes_only_the_skill_name_from_a_skill_path(monkeypatch):
    from skill_uplift.analysis.harness import records

    monkeypatch.setattr(records, "available_skill_names", lambda: set())
    # A web search result's URL with a query and citation markup, and Codex's
    # built-in .system skills folder.
    text = (
        "(https://agskills.dev/NVIDIA/skills/nvflare-fed-stats?file=references%2Fx.md)\\nciteturn0 "
        "/root/.codex/skills/.system/openai-docs/SKILL.md"
    )

    assert records.infer_from_events(text)["skill"] == "nvflare-fed-stats"
