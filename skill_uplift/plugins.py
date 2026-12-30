"""Report plugins, resolved by the SDK id recorded in a run's lock file.

A plugin is ``sdks/<id>/plugin.py``. It is optional, and so is every attribute:

- ``SCORE_LABELS``: verifier score key -> row label in the report
- ``describe_trial(checks: dict) -> str``: one-line summary from checks.json
- ``graded_spec(template: str, checks: dict) -> dict | None``: the graded gates
  and parts (weights, applicability) for a task, from the run's own task
  settings (template name and tests/task_checks.json), never from trial output

Resolution never needs the SDK installed or a live adapter: the report reads
only captured files. An absent or unknown id resolves to the generic plugin.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from skill_uplift.sdk import SDKS_DIR


@dataclass(frozen=True)
class ReportPlugin:
    sdk: str | None
    score_labels: dict[str, str] = field(default_factory=dict)
    describe_trial: Callable[[dict], str] = lambda checks: ""
    graded_spec: Callable[[str, dict], dict | None] = lambda template, checks: None
    # Groups of skills that are alternatives for one task (e.g. one converter per
    # framework): opening one before the one the agent used is a routing detour.
    alternative_skills: tuple[frozenset[str], ...] = ()

    def label(self, score: str) -> str:
        return self.score_labels.get(score) or score.replace("_", " ").capitalize()


GENERIC = ReportPlugin(sdk=None, score_labels={"reward": "Success (all required checks)"})


def source_unmodified_policy(run_dir: Path) -> bool | None:
    """Whether source edits fail this run, from its captured task settings.

    None means settings are unavailable; reports retain their legacy behaviour.
    """
    from skill_uplift.loaders.harbor import read_json_in
    from skill_uplift.model_eval import _task_dir

    try:
        task = _task_dir(run_dir)
    except (OSError, SystemExit):
        return None
    checks = read_json_in(task, "tests/task_checks.json")
    return bool(checks.get("require_source_unmodified", False)) if isinstance(checks, dict) else None


def load_plugin(sdk: str | None) -> ReportPlugin:
    if not sdk:
        return GENERIC
    path = SDKS_DIR / sdk / "plugin.py"
    if not path.is_file():
        return ReportPlugin(sdk=sdk, score_labels=GENERIC.score_labels)
    spec = importlib.util.spec_from_file_location(f"skill_uplift_sdk_plugin_{sdk}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return ReportPlugin(
        sdk=sdk,
        score_labels={**GENERIC.score_labels, **getattr(module, "SCORE_LABELS", {})},
        describe_trial=getattr(module, "describe_trial", GENERIC.describe_trial),
        graded_spec=getattr(module, "graded_spec", GENERIC.graded_spec),
        alternative_skills=tuple(frozenset(g) for g in getattr(module, "ALTERNATIVE_SKILLS", ())),
    )
