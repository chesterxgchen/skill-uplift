"""Model quality, measured on the host in a clean container (docs/design.md, "Graded scores").

The trial's container is not trusted for evaluation: the agent could have
changed the Python packages there. The verifier therefore only saves the final
global model into the trial's evidence (verifier/evidence/model/). This module
builds the task's environment image from the run's own task folder (unchanged
by any trial; Docker's layer cache makes it quick after the run), starts a
fresh container from it with the saved model and the task's evaluation code and
holdout (model_eval/, never uploaded to a trial container) mounted read-only,
and scores the result against the task's oracle reference. Which evaluation a
task uses comes from the run's own task folder, never from a trial's output.
Results go to RUN_DIR/model_quality.json, which scoring.py reads.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from skill_uplift.adapters.bench import _unlinked_path
from skill_uplift.loaders.harbor import load_run
from skill_uplift.runlock import run_lock, write_report_file

RESULTS_FILE = "model_quality.json"
MAX_MODEL_BYTES = 500_000_000
# Evaluators that need the network (SST-2 loads the base model's config and
# tokenizer from the Hugging Face Hub); all others run with no network.
NEEDS_NETWORK = {"sst2"}
TIMEOUT_SECONDS = 900
# evaluate.py exit codes: 1 = model assessed and rejected (score 0); 4 = model
# not measurable (e.g. an unsaved custom vocabulary): unmeasured, not 0, and
# still required, so the outcome is n/a with the reason; anything else (3 = evaluation unavailable,
# Docker's 125-127, a crash) = n/a with the cause.
REJECTED = 1
NOT_MEASURABLE = 4
# Evaluators whose models need the job's vocabulary: when the job fixed it in
# code and saved none, it is read from that code (vocab_from_code.py).
VOCAB_FROM_CODE = {"ames"}
VOCAB_TIMEOUT_SECONDS = 120
CLEANUP_TIMEOUT_SECONDS = 30
MAX_SOURCE_BYTES = 1_000_000


def score_against(measured: dict, reference: dict | None) -> dict:
    """1 within tolerance (2% of the reference, at least 0.01), falling linearly
    to 0 at four tolerances short. score None when no comparable reference."""
    if not reference or reference.get("metric") != measured.get("metric"):
        return {"score": None, "reason": "oracle reference not recorded for this task"}
    ref, value = float(reference["value"]), float(measured["value"])
    tolerance = max(0.02 * abs(ref), 0.01)
    shortfall = (ref - value) if reference.get("direction", "max") == "max" else (value - ref)
    score = 1.0 if shortfall <= tolerance else max(0.0, 1 - (shortfall - tolerance) / (3 * tolerance))
    return {"score": round(score, 3), "reason": "" if score == 1 else f"{measured['metric']} {value:.3f} vs oracle {ref:.3f}"}


def _task_dir(run_dir: Path) -> Path:
    tasks = [p for p in (run_dir / "task").iterdir() if p.is_dir() and not p.is_symlink()]
    if len(tasks) != 1:
        raise SystemExit(f"{run_dir}/task must hold exactly one task folder")
    return tasks[0]


def _image(environment: Path) -> str:
    """Build (or reuse) the task's environment image; tag it by content."""
    digest = hashlib.sha256()
    for path in sorted(p for p in environment.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(environment)).encode())
        digest.update(path.read_bytes())
    tag = f"skill-uplift-eval:{digest.hexdigest()[:16]}"
    if subprocess.run(["docker", "image", "inspect", tag], capture_output=True).returncode != 0:
        print(f"Building evaluation image {tag} from {environment} ...")
        subprocess.run(["docker", "build", "-q", "-t", tag, str(environment)], check=True, stdout=subprocess.DEVNULL)
    return tag


def _copy_artifact(trial_dir: Path, rel, dst_dir: Path, limit: int) -> Path | None:
    """Copy one saved file out of the evidence without following links."""
    if not isinstance(rel, str) or not rel.startswith("model/") or len(Path(rel).parts) != 2:
        return None
    src = _unlinked_path(trial_dir, f"verifier/evidence/{rel}")
    if src is None or not src.is_file() or src.stat().st_size > limit:
        return None
    dst = dst_dir / Path(rel).name
    shutil.copyfile(src, dst, follow_symlinks=False)
    return dst


def _copy_vocab(trial_dir: Path, rel, dst_dir: Path) -> None:
    """A saved vocabulary passes only as a JSON object of string -> int."""
    src = _copy_artifact(trial_dir, rel, dst_dir, 1_000_000)
    if src is None or not src.name.startswith("vocab"):
        return
    try:
        data = json.loads(src.read_text())
        ok = isinstance(data, dict) and all(isinstance(k, str) and type(v) is int for k, v in data.items())
    except (OSError, ValueError, UnicodeDecodeError):
        ok = False
    if not ok:
        src.unlink()


def _python_files(root: Path) -> list[Path]:
    """The .py files in root and its direct subfolders, as relative paths,
    reaching none through a link (a linked file or folder is skipped)."""
    if root.is_symlink() or not root.is_dir():
        return []
    out = []
    for entry in sorted(root.iterdir()):
        if entry.is_symlink():
            continue
        if entry.is_dir():
            out += [Path(entry.name) / f.name for f in sorted(entry.iterdir())
                    if f.suffix == ".py" and not f.is_symlink() and f.is_file()
                    and f.stat().st_size <= MAX_SOURCE_BYTES]
        elif entry.suffix == ".py" and entry.is_file() and entry.stat().st_size <= MAX_SOURCE_BYTES:
            out.append(Path(entry.name))
    return out


def _vocab_from_code(trial_dir: Path, task_dir: Path, image: str, dst_dir: Path) -> None:
    """Write the vocabularies the job's code defines into dst_dir as vocab_code_N.json.

    The job's source runs in its own container (no network, nothing of the
    evaluation mounted) that prints only data; the evaluator later reads the
    files as it reads a saved vocab.json, so no trial code runs while it scores."""
    source = _unlinked_path(trial_dir, "verifier/evidence/workspace/source")
    if source is None or not source.is_dir():
        return
    with tempfile.TemporaryDirectory(prefix="skill-uplift-source-") as src:
        # The evidence keeps only the files the trial wrote; the job imports the
        # rest (train.py's tokens) from the project, so the project goes first.
        project = _unlinked_path(task_dir, "environment/source")
        for root in (project, source):
            for rel in _python_files(root) if root is not None else []:
                (Path(src) / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(root / rel, Path(src) / rel, follow_symlinks=False)
        extractor = Path(__file__).with_name("vocab_from_code.py")
        name = f"skill-uplift-vocab-{uuid.uuid4().hex[:12]}"
        command = ["docker", "run", "--rm", "--name", name, "--network", "none",
                   "-v", f"{extractor.resolve()}:/extract/vocab_from_code.py:ro",
                   "-v", f"{Path(src).resolve()}:/src:ro",
                   image, "python", "/extract/vocab_from_code.py", "/src"]
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=VOCAB_TIMEOUT_SECONDS)
            found = json.loads((done.stdout.strip().splitlines() or ["[]"])[-1])
        except (subprocess.TimeoutExpired, OSError, ValueError):
            return
        finally:
            # A timeout kills only the docker client: stop the container running the trial's code.
            try:
                gone = subprocess.run(["docker", "rm", "-f", name], capture_output=True, text=True,
                                      timeout=CLEANUP_TIMEOUT_SECONDS)
                # --rm may already have removed it; anything else is a failed cleanup.
                if gone.returncode != 0 and "No such container" not in (gone.stderr or ""):
                    print(f"warning: could not remove extractor container {name}: "
                          f"{(gone.stderr or '').strip()[:200] or f'exit {gone.returncode}'}", file=sys.stderr)
            except (subprocess.TimeoutExpired, OSError) as exc:
                print(f"warning: could not remove extractor container {name}: {type(exc).__name__}",
                      file=sys.stderr)
    for n, vocab in enumerate(found if isinstance(found, list) else []):
        if isinstance(vocab, dict) and all(isinstance(k, str) and type(v) is int for k, v in vocab.items()):
            (dst_dir / f"vocab_code_{n}.json").write_text(json.dumps(vocab))


def declared_evaluator(task_dir: Path) -> str | None:
    """The task's model-quality evaluation, from the run's own task folder."""
    try:
        value = json.loads((task_dir / "tests" / "task_checks.json").read_text()).get("model_quality")
    except (OSError, ValueError):
        return None
    return value if isinstance(value, str) and value not in ("", "none") else None


def evaluate_run(run_dir: Path) -> Path:
    task_dir = _task_dir(run_dir)
    evaluator = declared_evaluator(task_dir)
    model_eval = task_dir / "model_eval"
    try:
        reference = json.loads((task_dir / "tests" / "task" / "reference.json").read_text())
    except (OSError, ValueError):
        reference = None
    results = {}
    image = None
    for t in load_run(run_dir) if evaluator else []:
        if not t.trial_dir:
            continue
        if not (model_eval / evaluator / "evaluate.py").is_file():
            results[t.trial] = {"score": None, "reason": f"evaluator model_eval/{evaluator} missing from the task"}
            continue
        quality = ((t.checks or {}).get("graded") or {}).get("model_quality") or {}
        with tempfile.TemporaryDirectory(prefix="skill-uplift-model-") as tmp:
            model = _copy_artifact(t.trial_dir, quality.get("evidence"), Path(tmp), MAX_MODEL_BYTES)
            if model is None or not model.name.startswith("global_model"):
                results[t.trial] = {"score": 0, "reason": "no saved global model from a completed simulation"}
                continue
            for rel in (quality.get("artifacts") or [])[:5]:
                _copy_vocab(t.trial_dir, rel, Path(tmp))
            if image is None:
                try:
                    image = _image(task_dir / "environment")
                except (subprocess.CalledProcessError, OSError) as exc:
                    # Infrastructure, not the model: every trial is n/a with the cause.
                    reason = f"evaluation image could not be built: {exc}"
                    results = {x.trial: {"score": None, "reason": reason} for x in load_run(run_dir)}
                    break
            if evaluator in VOCAB_FROM_CODE and not any(Path(tmp).glob("vocab*.json")):
                _vocab_from_code(t.trial_dir, task_dir, image, Path(tmp))
            command = [
                "docker", "run", "--rm",
                *([] if evaluator in NEEDS_NETWORK else ["--network", "none"]),
                "-v", f"{model_eval.resolve()}:/model-eval:ro",
                "-v", f"{Path(tmp).resolve()}:/model:ro",
                image, "python", f"/model-eval/{evaluator}/evaluate.py", f"/model/{model.name}",
            ]
            try:
                done = subprocess.run(command, capture_output=True, text=True, timeout=TIMEOUT_SECONDS)
            except (subprocess.TimeoutExpired, OSError) as exc:
                results[t.trial] = {"score": None, "reason": f"evaluation could not run: {type(exc).__name__}"}
                continue
        why = (done.stderr.strip().splitlines() or ["no message"])[-1]
        if done.returncode == REJECTED:
            # The evaluator assessed the checkpoint and rejected it.
            results[t.trial] = {"score": 0, "reason": f"global model rejected: {why}"}
            continue
        if done.returncode == NOT_MEASURABLE:
            results[t.trial] = {"score": None, "reason": f"model not measurable: {why}"}
            continue
        if done.returncode != 0:
            # Docker (125-127), a Hub outage (3), a crash: says nothing about the model.
            results[t.trial] = {"score": None, "reason": f"evaluation unavailable (exit {done.returncode}): {why}"}
            continue
        try:
            measured = json.loads(done.stdout.strip().splitlines()[-1])
        except (IndexError, ValueError):
            results[t.trial] = {"score": 0, "reason": "evaluator printed no result"}
            continue
        results[t.trial] = {"measured": measured, "reference": reference, **score_against(measured, reference)}
    out = run_dir / RESULTS_FILE
    # Under the run lock, never through a link, replaced atomically.
    with run_lock(run_dir, "writing model quality"):
        write_report_file(
            out, json.dumps({"evaluator": evaluator, "image": image, "trials": results}, indent=2) + "\n"
        )
    return out
