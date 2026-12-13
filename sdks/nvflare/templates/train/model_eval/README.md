# Model-quality evaluation (host only)

Each folder holds a task's `evaluate.py` and its verifier-only holdout. This
folder is never uploaded to the trial container (Harbor uploads only `tests/`
and, for the oracle, `solution/`): `skill_uplift evaluate-models` mounts it
read-only into a fresh container built from the task image, with the model the
verifier saved. See docs/design.md, "Graded scores".
