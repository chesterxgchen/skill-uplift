"""Acceptance-check script: the task verifier's scores as quality-gate checks.

agent-skills-bench runs a scenario's acceptance script host-side with the
record directory as its argument and folds the printed checks into the quality
gate (a failed critical check fails the run). skill-uplift's checks already ran
inside the trial container; this script reports their scores from
``harbor_source.json`` (written by the adapter) in that contract:

    {"checks": [{"id", "passed", "severity", "evidence"}]}
"""

import json
import sys
from pathlib import Path


def main() -> None:
    record_dir = Path(sys.argv[1])
    source = json.loads((record_dir / "harbor_source.json").read_text())
    rewards = source.get("harbor_rewards") or {}
    checks = []
    if source.get("harbor_exception"):
        checks.append(
            {
                "id": "skill_uplift.trial_completed",
                "passed": False,
                "severity": "critical",
                "evidence": f"Harbor trial exception: {source['harbor_exception']}",
            }
        )
    if rewards and source.get("harbor_reward_valid") is False:
        checks.append(
            {
                "id": "skill_uplift.reward_valid",
                "passed": False,
                "severity": "critical",
                "evidence": "Harbor marked the verifier scores invalid (e.g. after a rate limit)",
            }
        )
    if not rewards:
        checks.append(
            {
                "id": "skill_uplift.verifier_ran",
                "passed": False,
                "severity": "critical",
                "evidence": "the task verifier wrote no scores",
            }
        )
    for key, value in sorted(rewards.items()):
        if key == "reward":
            continue  # the overall pass is the conjunction of the others
        checks.append(
            {
                "id": f"skill_uplift.{key}",
                "passed": bool(value and float(value) >= 1),
                "severity": "critical",
                "evidence": f"task verifier score {key}={value}",
            }
        )
    print(json.dumps({"checks": checks}))


if __name__ == "__main__":
    main()
