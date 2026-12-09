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

"""Migration step 3: prove the plugin seam and resolution without changing output.

Covers (a) registry resolution, (b) the NVFLARE shell delegating to the existing
``benchmark_insights`` functions, and (c) ``build_comparison_evidence`` mapping.
"""

from __future__ import annotations

from _report_fixtures import build_result_root

from skill_uplift.analysis.harness.sdks.nvflare.plugin import NvflareReportPlugin
from skill_uplift.analysis.harness.sdks.report_plugin import NullReportPlugin, ReportPlugin
from skill_uplift.analysis.harness.sdks.report_registry import resolve_from_result_root, resolve_report_plugin

# --- (a) registry resolution -----------------------------------------------


def test_resolve_nvflare_id_returns_nvflare_plugin():
    plugin = resolve_report_plugin("nvflare")
    assert isinstance(plugin, NvflareReportPlugin)


def test_resolve_none_id_returns_null_plugin():
    # Inversion 3: an absent id resolves to the null plugin; NVFLARE is selected
    # only by explicit captured identity, never assumed for an unidentified tree.
    plugin = resolve_report_plugin(None)
    assert isinstance(plugin, NullReportPlugin)
    assert not isinstance(plugin, NvflareReportPlugin)


def test_resolve_unknown_id_returns_null_plugin():
    plugin = resolve_report_plugin("bogus")
    assert isinstance(plugin, NullReportPlugin)
    assert not isinstance(plugin, NvflareReportPlugin)


def test_resolve_from_result_root_uses_captured_id(tmp_path):
    build_result_root(tmp_path)
    # The fixture stamps report_plugin_id="nvflare" -> resolves NVFLARE by
    # explicit captured identity (Inversion 3: not by an absence fallback).
    assert isinstance(resolve_from_result_root(tmp_path), NvflareReportPlugin)


def test_resolve_from_result_root_absent_identity_returns_null(tmp_path):
    # A finalized tree with no §4.3 identity block resolves to the null plugin.
    from skill_uplift.analysis.harness import profile_metadata

    build_result_root(tmp_path)
    (tmp_path / profile_metadata.ROOT_DESCRIPTOR_FILENAME).unlink()
    assert isinstance(resolve_from_result_root(tmp_path), NullReportPlugin)


def test_all_resolved_plugins_are_report_plugins():
    for plugin_id in ("nvflare", None, "bogus"):
        assert isinstance(resolve_report_plugin(plugin_id), ReportPlugin)


# --- (b) the NVFLARE shell delegates to existing benchmark_insights ---------


def test_shell_participant_model_is_fl_vocabulary():
    model = NvflareReportPlugin().participant_model()
    assert model.participant == "site"
    assert model.aggregate == "server"


# --- (c) build_comparison_evidence maps collect_benchmark_runs --------------


