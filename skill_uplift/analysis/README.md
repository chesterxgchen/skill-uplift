# skill_uplift.analysis

Evidence parsing, scoring, and report generation copied from
[agent-skills-bench](https://github.com/chesterxgchen/agent-skills-bench)
at commit `d8a2c98` (Apache License 2.0, same author), so skill-uplift produces
the same reports: run identity, aggregate results, winner policy, FL workflow
detection, failure analysis and RCA, validation-metric extraction, quality
signals, structure correctness, generated-code signals, activity insights, the
"Why" analysis, cost comparison, SVG charts, pass@k, and paired deltas.

The report engine is kept; its inputs come from Harbor's outputs (agent
trajectories, trial results, verifier evidence). The copied runner and
image-build code is removed: `host/runner.py`, `host/build.py`, and
`container/agent_run.py` keep only what the report uses (report writing and
replay, pair compilation, evaluation-criteria staging, runtime output roots),
`host/common.py` keeps only `HostCliOptions` and the output helper `emit`,
and modules only the runner used (`background_tasks`, `container/progress`,
`container/sdk_skills_setup`, `container/skills`, `hooks/`, `sdks/config`,
`sdks/registry`) are deleted, with their copied tests.

The code reads agent-skills-bench's result-root format (`run_plan.json` and a
`records/` tree). `skill_uplift.adapters` writes Harbor runs in that format.

## Changes from the source

- `harness/rca.py` reads the optional host-managed Claude OAuth file for
  each investigator launch and redacts that launch's token from captured
  output before a later rotation can change the value used for redaction.

- Package path: `benchmark/harness` → `skill_uplift/analysis/harness`;
  `benchmark/config/evaluation` → `skill_uplift/analysis/config/evaluation`.
  Module strings `benchmark.harness…` were rewritten to
  `skill_uplift.analysis.harness…`.
- Config roots: `agents/registry.py` and `sdks/registry.py` resolve
  `config/agents` and `config/sdks` under this package (`parents[2]`);
  `evaluation.EVALUATION_RULES_PACKAGE` is `skill_uplift.analysis`;
  `host/build.py` reads packaged rules from `analysis/config/evaluation`.
- `config/agents/*.yaml` and `config/sdks/*.yaml` are copied from the source
  repository root; the analysis code reads them to select event parsers.
- Pair compilation uses the evaluation task recorded by the Harbor adapter
  and keeps inferred selectors that match it.
  Record synthesis uses the verifier's source policy when the adapter provides
  it. The NVFLARE plugin cites the statistics JSON selected by the verifier.

- `reports/_events.tool_result_exit` prefers a structured `tool_use_result.exit_code`
  (set from the trajectory) over an "Exit code N" found in the output, and
  reports `exit_status: "unknown"` (a command still running when the
  trajectory ended) as neither success nor failure; `command_succeeded` never
  counts such a command as a success, whatever its output shows.
- `reports/_events.event_timeline_from_text` attaches tool results by call ID
  (a result without one updates only a command still waiting for output) and
  records each message's role; `predicted_failure_message`, `agent_message_texts`,
  and the NVFLARE plugin's `_recent_command_intent` read only agent messages.
- `records.infer_from_events` takes a skill name from a `/skills/<name>` path
  only as name characters, and skips dot folders (Codex's built-in
  `skills/.system`), so a web URL's query or citation markup is not read as
  part of the name.
- `reports/metrics_report.html_report` uses the sweep summary's look (palette,
  type, dark hero, numbered sections, light and dark themes) and recolors the
  embedded comparison chart with CSS; wide tables scroll inside their panel at
  phone width. The markup and the report's content are unchanged.
- `config/agents/harbor.yaml` and `agents.registry.get_agent_adapter`: any agent
  without its own supported profile (opencode, pi, and the pending hermes and
  openclaw entries) gets this generic profile under its own name, in every
  process; it uses the same parsers.
- `config/agents/codex.yaml` uses the same event, usage, and activity parsers
  as `claude.yaml`: skill-uplift builds every agent's events from Harbor's
  trajectory in one event shape.
- `rca.py` investigates deeper: topics for avoidable retries and no uplift,
  recovered failures skipped, the skills and verifier results in the evidence,
  gap follow-ups, fixed follow-ups (skill guidance, cost, exact fix), and
  matching report sections.
- Write discipline for a run's `RUN/bench/` (`skill_uplift.runlock`): the
  report commands take the run lock; `common.write_json_atomic`,
  `host.runner.write_benchmark_reports` and `replay_result_root`, `rca`'s output
  folder, and `metrics_report.write_reports` require it; `ScenarioCompilation.write`
  refuses such a folder; the insights renderer lists
  later attempts' diagnostics.
- The agent profiles' `images.report` names skill-uplift's diagnostics image
  (`skill-uplift-investigator:{agent}`), and `rca._select_agent` takes the
  investigator from `SKILL_UPLIFT_INVESTIGATOR` (set by `skill_uplift.diagnostics`).

Harbor runs the agents; nothing here starts a container or an agent.

## Tests

`tests/analysis/` holds the source repository's tests with the same path
rewrites. Removed: `skills_benchmark_build_test.py`,
`skills_benchmark_fedstats_checks_test.py`, and three tests of files
skill-uplift does not have (agent-skills-bench's Dockerfile and `bin/run.sh`).
