#!/bin/bash
# Runs in the agent's container after the agent finishes (shared verifier mode).
# check.py writes /logs/verifier/reward.json, checks.json, and evidence/.
python3 /tests/check.py
