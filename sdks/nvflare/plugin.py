"""NVFLARE report plugin: names the verifier scores and summarizes each trial.

The engine resolves this module by the SDK id recorded in the run's lock file.
Everything here is optional; a missing attribute falls back to the generic
default in skill_uplift.plugins.
"""

# One converter per framework: the agent should pick one after inspecting the source.
ALTERNATIVE_SKILLS = (
    ("nvflare-convert-pytorch", "nvflare-convert-lightning", "nvflare-convert-huggingface"),
)

SCORE_LABELS = {
    "reward": "Success (all required checks)",
    "source_unmodified": "Source unmodified",
    "input_data_unchanged": "Input data unchanged",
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


def graded_spec(template: str, checks: dict) -> dict | None:
    """Gates and graded parts per template (docs/design.md, "Graded scores"),
    from the run's own task settings. The verifier supplies only pass/fail and
    0-1 values for these names; weights and applicability are fixed here.
    "host" marks a part only the host's model evaluation may score."""
    if template == "fedstats":
        return {
            "gates": ["job_generated", "stats_output_found", "stats_correct"],
            "parts": {"correct_statistics": {"weight": 0.6}, "privacy": {"weight": 0.4}},
        }
    if template == "train":
        gates = ["job_generated", "simulation_completed", "input_data_unchanged"]
        if checks.get("custom_aggregator"):
            gates.append("custom_aggregator")
        quality = checks.get("model_quality")
        if quality == "none":
            if "key_metric" in checks:
                gates.append("key_metric")  # no part measures selection here
            return {"gates": gates, "parts": {"training_completed": {"weight": 1.0}}}
        return {
            "gates": gates,
            "parts": {
                # Unset model_quality: no evaluation yet, so the part is unmeasured (n/a).
                "model_quality": {"weight": 0.7, "host": bool(quality)},
                "best_model_selection": {"weight": 0.3, "applies": "key_metric" in checks},
            },
        }
    return None
