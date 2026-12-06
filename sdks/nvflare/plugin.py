"""NVFLARE report plugin: names the verifier scores and summarizes each trial.

The engine resolves this module by the SDK id recorded in the run's lock file.
Everything here is optional; a missing attribute falls back to the generic
default in skill_uplift.plugins.
"""

SCORE_LABELS = {
    "reward": "Success (all checks)",
    "source_unmodified": "Source unmodified",
    "job_generated": "Job generated (job.py)",
    "simulation_completed": "Simulation completed (2 sites, ≥2 rounds)",
}


def describe_trial(checks: dict) -> str:
    """One-line summary from the verifier's checks.json."""
    if not checks:
        return ""
    jobs = ", ".join(checks.get("job_files") or []) or "no job.py"
    simulations = checks.get("simulations") or []
    sim = next((s for s in simulations if s.get("completed")), simulations[0] if simulations else None)
    if sim is None:
        return f"{jobs}; no simulation found"
    return (
        f"{jobs}; rounds {sim.get('rounds_started')}, "
        f"finished={sim.get('finished_fedavg')}, server errors={sim.get('server_errors')}"
    )
