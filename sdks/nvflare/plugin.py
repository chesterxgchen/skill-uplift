"""NVFLARE report plugin: names the verifier scores and summarizes each trial.

The engine resolves this module by the SDK id recorded in the run's lock file.
Everything here is optional; a missing attribute falls back to the generic
default in skill_uplift.plugins.
"""

SCORE_LABELS = {
    "reward": "Success (all checks)",
    "source_unmodified": "Source unmodified",
    "job_generated": "Job generated",
    # templates/train
    "simulation_completed": "Simulation completed",
    "custom_aggregator": "Custom aggregator used",
    "key_metric": "Standard best-model selector as expected",
    # templates/fedstats
    "stats_output_found": "Statistics output written",
    "stats_correct": "Statistics match the data",
    "file_conventions": "Skill file names (client.py, job.py; with skills only)",
}


def describe_trial(checks: dict) -> str:
    """One-line summary from the verifier's checks.json."""
    if not checks:
        return ""
    jobs = ", ".join(checks.get("job_files") or []) or "no job"
    if "kind" in checks:
        return _describe_stats(checks, jobs)
    expected = checks.get("expected") or {}
    want = f"want {len(expected.get('sites', []))} sites x {expected.get('rounds')} rounds"
    simulations = checks.get("simulations") or []
    # The simulation the verifier graded, so every detail below comes from one run.
    graded = checks.get("graded_simulation")
    sim = next((s for s in simulations if graded and s.get("path") == graded), None) or next(
        (s for s in simulations if s.get("completed")), simulations[0] if simulations else None
    )
    if sim is None:
        return f"{jobs}; no simulation found ({want})"
    custom = checks.get("custom_aggregator")
    aggregator = ""
    if custom is not None:
        classes = ", ".join(custom.get("classes") or []) or "none defined"
        aggregator = f"; aggregator classes: {classes}, used={bool(custom.get('server_configs'))}"
    selection = checks.get("key_metric")
    if selection is not None:
        metrics = selection.get("key_metrics")
        shown = "unreadable" if metrics is None else (", ".join(metrics) or "none")
        aggregator += f"; model selection by: {shown} (want {(checks.get('expected') or {}).get('key_metric') or 'none'})"
    epochs = checks.get("local_epochs")
    if epochs is not None:
        found = sorted({v for values in (epochs.get("per_site") or {}).values() for v in values})
        aggregator += f"; local epochs (reported): {found or 'not found'} from {epochs.get('source', 'n/a')}"
    return (
        f"{jobs}; rounds {sim.get('rounds_started')}, finished={sim.get('finished_fedavg')}, "
        f"server errors={sim.get('server_errors')}{aggregator} ({want})"
    )


def _describe_stats(checks: dict, jobs: str) -> str:
    best = checks.get("best_output")
    if not best:
        return f"{jobs}; no {checks['kind']} statistics output found"
    problems = best.get("problems") or []
    if not problems:
        return f"{jobs}; {checks['kind']} statistics match the data"
    more = f" (+{len(problems) - 2} more)" if len(problems) > 2 else ""
    return f"{jobs}; mismatches: {'; '.join(problems[:2])}{more}"
