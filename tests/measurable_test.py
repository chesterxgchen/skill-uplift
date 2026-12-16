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

from skill_uplift import measurable, why


def _event(name, tool_input):
    return json.dumps({"event_type": "assistant",
                       "message": {"content": [{"type": "tool_use", "name": name, "input": tool_input}]}})


def test_code_mode_scripts_without_a_command_count_as_unread(tmp_path):
    lines = [_event("exec", {"input": 'await eval(load("cmd"))(`ls`)'}) for _ in range(9)]
    lines += [_event("Bash", {"command": "cat a"}), _event("apply_patch", {}), _event("Read", {"path": "x"})]
    assert measurable.unreadable_calls("\n".join(lines)) == (9, 10)  # patches and reads are not commands
    (tmp_path / "agent_events.jsonl").write_text("\n".join(lines))
    assert measurable.share(tmp_path) == 0.9 and not measurable.readable(0.9)
    assert measurable.readable(0.1) and measurable.readable(None)
    assert measurable.share(tmp_path / "missing") is None


def test_unreadable_runs_give_no_process_explanations_or_fixes():
    phases = {p: {"seconds": 1.0, "tokens": 10.0, "commands": 1.0, "retries": 0.0} for p in why.PHASES}
    worse = {p: {**v, "commands": 5.0, "retries": 2.0} for p, v in phases.items()}

    def arm(ph, unread):
        return {"trials": 3, "phases": ph, "carry_tokens": 1000, "skill_text_tokens": 0, "retry_classes": {},
                "simulator_seconds": 0, "wait_stopped": {"seconds": 0, "tokens": 0}, "unreadable": unread,
                "totals": {k: sum(ph[p][k] for p in why.PHASES) for k in ("seconds", "tokens", "commands", "retries")},
                "measured": {"seconds": 100, "tokens": 1000}}

    data = {"arms": {"without_skills": arm(phases, 0.9), "with_skills": {**arm(worse, 0.9),
                                                                         "measured": {"seconds": 200, "tokens": 3000}}},
            "loops": {"without_skills": [], "with_skills": []}, "missing_skill_files": {}, "measurable": False}
    explained = why.explain(data)
    assert {x["measure"] for x in explained} == {"time", "tokens"}
    assert all(x["drivers"] == [] for x in explained)
    assert why.suggest(data, None) == []
