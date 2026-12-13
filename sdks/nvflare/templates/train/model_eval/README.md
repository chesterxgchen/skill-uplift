# Model-quality evaluation (host only)

Each folder holds a task's `evaluate.py` and its verifier-only holdout. This
folder is never uploaded to the trial container (Harbor uploads only `tests/`
and, for the oracle, `solution/`): `skill_uplift evaluate-models` mounts it
read-only into a fresh container built from the task image, with the model the
verifier saved. See docs/design.md, "Graded scores".

`evaluate.py MODEL` prints one JSON line (`metric`, `direction`, `value`,
`examples`) and exits 0. Otherwise its exit code tells the host what happened.
The last line on stderr is the reason:

| Exit | Meaning | Model quality |
|---|---|---|
| 1 | checkpoint assessed and rejected | 0 |
| 4 | checkpoint fine but not measurable here (e.g. a vocabulary built in code, never saved) | n/a (outcome n/a) |
| other | evaluation unavailable (Docker, Hub outage, crash) | n/a (outcome n/a) |
