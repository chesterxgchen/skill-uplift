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


def _passes(value) -> bool:
    try:
        return float(value) >= 1
    except (TypeError, ValueError):
        return False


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
    # The overall reward is the verdict; component scores are reported for
    # context. Without an overall reward, every component must pass.
    overall = "reward" in rewards
    for key, value in sorted(rewards.items(), key=lambda item: item[0] != "reward"):
        checks.append(
            {
                "id": f"skill_uplift.{key}",
                "passed": _passes(value),
                "severity": "critical" if key == "reward" or not overall else "info",
                "evidence": f"task verifier score {key}={value}",
            }
        )
    print(json.dumps({"checks": checks}))


if __name__ == "__main__":
    main()
