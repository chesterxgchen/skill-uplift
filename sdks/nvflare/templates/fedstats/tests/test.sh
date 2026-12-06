#!/bin/bash
# Runs in the agent's container after the agent finishes (shared verifier mode).
# check.py reads task_checks.json (written when the run's task is generated) and
# writes /logs/verifier/reward.json, checks.json, and evidence/.
set -e
python3 /tests/check.py
# Optional task-specific checks from the task input's tests/ folder. They may
# add scores to reward.json and must keep "reward" as the overall pass.
if [ -f /tests/task/test.sh ]; then
  bash /tests/task/test.sh
fi
