"""Verifier for NVFLARE federated statistics tasks.

Scores the run against ground truth computed from the task's own data:

- source_unmodified: every file present before the agent ran (including the
  generated data) is unchanged, so the ground truth below is the right one.
- job_generated: the agent created an NVFLARE job definition (job.py).
- stats_output_found: a statistics result JSON was written during the run (not
  present before the agent started), with the hierarchy
  {feature: {statistic: {site: {dataset: value}}}} and a Global entry.
- stats_correct: the result matches the data.
    tabular: count (exact) and mean (to the output precision) per numeric
             feature, per site and Global. A column with any blank or
             non-numeric value is treated as non-numeric and not checked.
    image:   count of readable images per site and Global (exact; corrupt or
             unreadable files are not counted), and a histogram per site and
             Global whose bins hold every pixel of the readable images, with
             Global equal to the bin-wise sum of the sites. A reported
             failure_count is recorded, not scored.

Settings come from /tests/task_checks.json (the task input's [checks]):
  kind = "tabular" | "image"   (default "tabular")
  data_dir = "data"            relative to /workspace/source
  sites = 2                    expected site-1..site-N
  mean_tolerance = 0.002
"""

import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

_CONFIG_PATH = Path("/tests/task_checks.json")
CONFIG = json.loads(_CONFIG_PATH.read_text()) if _CONFIG_PATH.is_file() else {}
KIND = CONFIG.get("kind", "tabular")
SOURCE = Path("/workspace/source")
DATA_DIR = SOURCE / CONFIG.get("data_dir", "data")
SITES = [f"site-{i}" for i in range(1, int(CONFIG.get("sites", 2)) + 1)]
MEAN_TOLERANCE = float(CONFIG.get("mean_tolerance", 0.002))

WORKSPACE = Path("/workspace")
BASELINE = Path("/opt/task/baseline_manifest.json")
OUT = Path("/logs/verifier")
EVIDENCE = OUT / "evidence"
SEARCH_ROOTS = (Path("/tmp"), WORKSPACE, Path("/root"), Path("/home"))
SKIP_DIRS = {"__pycache__", ".git", "node_modules", ".cache", "site-packages", "data"}
MAX_JSON_BYTES = 5_000_000
MAX_FILE_BYTES = 1_000_000


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def walk_files(root: Path, skip=SKIP_DIRS):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip]
        for name in filenames:
            yield Path(dirpath, name)


def workspace_delta() -> dict:
    baseline = json.loads(BASELINE.read_text())
    current = {
        str(p.relative_to(WORKSPACE)): p for p in walk_files(WORKSPACE, skip={"__pycache__", ".git"}) if p.is_file()
    }
    modified = sorted(rel for rel, digest in baseline.items() if rel in current and sha256(current[rel]) != digest)
    deleted = sorted(rel for rel in baseline if rel not in current)
    created = sorted(rel for rel in current if rel not in baseline)
    return {"modified": modified, "deleted": deleted, "created": created}


# ---------- ground truth ----------


def tabular_truth() -> dict:
    """{feature: {"count": {site|Global: n}, "mean": {site|Global: m}}} for numeric columns."""
    columns: dict[str, dict[str, list[str]]] = {}
    for site in SITES:
        for path in sorted((DATA_DIR / site).rglob("*.csv")):
            with path.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    for name, raw in row.items():
                        columns.setdefault(name, {}).setdefault(site, []).append(raw)
    truth = {}
    for name, per_site in columns.items():
        # Blank cells are missing values: like pandas count()/mean(), statistics
        # use the non-blank values. A column is numeric when every non-blank
        # value parses as a number.
        try:
            values = {
                site: [float(v) for v in raw if v is not None and str(v).strip() != ""]
                for site, raw in per_site.items()
            }
        except (TypeError, ValueError):
            continue  # non-numeric feature: excluded by the skill's defaults
        all_values = [v for site_values in values.values() for v in site_values]
        if not all_values:
            continue
        truth[name] = {
            "count": {**{s: len(v) for s, v in values.items()}, "Global": len(all_values)},
            "mean": {
                **{s: sum(v) / len(v) for s, v in values.items() if v},
                "Global": sum(all_values) / len(all_values),
            },
        }
    return truth


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def image_truth() -> dict:
    from PIL import Image

    files, readable, pixels = {}, {}, {}
    for site in SITES:
        paths = sorted(p for p in (DATA_DIR / site).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        ok = npix = 0
        for path in paths:
            try:
                with Image.open(path) as image:
                    image.load()
                    width, height = image.size
                ok += 1
                npix += width * height  # one grayscale value per pixel
            except Exception:
                pass
        files[site], readable[site], pixels[site] = len(paths), ok, npix
    for table in (files, readable, pixels):
        table["Global"] = sum(table[s] for s in SITES)
    unreadable = {s: files[s] - readable[s] for s in [*SITES, "Global"]}
    return {"count_files": files, "count_readable": readable, "unreadable": unreadable, "pixels": pixels}


# ---------- statistics output ----------


def _looks_like_stats(data) -> bool:
    if not isinstance(data, dict) or not data:
        return False
    for stats in data.values():
        if isinstance(stats, dict):
            for per_site in stats.values():
                if isinstance(per_site, dict) and "Global" in per_site:
                    return True
    return False


def find_stats_outputs() -> list[Path]:
    """Statistics-shaped JSON files written during the run.

    Ignores files in the baseline manifest and files not modified after it was
    recorded (at image build, after setup), so a result staged before the
    agent started never counts. Skips anything that is not a readable regular
    file, such as a dangling symlink.
    """
    baseline = {str(WORKSPACE / rel) for rel in json.loads(BASELINE.read_text())}
    started = BASELINE.stat().st_mtime
    found, seen = [], set()
    for root in SEARCH_ROOTS:
        if not root.is_dir():
            continue
        for path in walk_files(root):
            if path.suffix != ".json":
                continue
            try:
                if not path.is_file():
                    continue
                info = path.stat()
            except OSError:
                continue
            if info.st_size > MAX_JSON_BYTES or info.st_mtime <= started:
                continue
            real = os.path.realpath(path)
            if real in seen or str(path) in baseline or real in baseline:
                continue
            seen.add(real)
            try:
                data = json.loads(path.read_text())
            except (OSError, ValueError, UnicodeDecodeError):
                continue
            if _looks_like_stats(data):
                found.append(path)
    return found


def leaf_values(entry) -> list:
    """A site entry is {dataset: value}; tolerate a bare value."""
    if isinstance(entry, dict):
        return list(entry.values())
    return [entry]


def _matches(entry, expected, tolerance=0.0) -> bool:
    for value in leaf_values(entry):
        if isinstance(value, (int, float)) and abs(float(value) - expected) <= tolerance:
            return True
    return False


def check_tabular(output: dict, truth: dict) -> dict:
    problems = []
    for feature, stats in truth.items():
        out = output.get(feature)
        if not isinstance(out, dict):
            problems.append(f"{feature}: missing from output")
            continue
        for stat, tolerance in (("count", 0.0), ("mean", MEAN_TOLERANCE)):
            per_site = out.get(stat)
            if not isinstance(per_site, dict):
                problems.append(f"{feature}.{stat}: missing")
                continue
            for site, expected in stats[stat].items():
                if site not in per_site:
                    problems.append(f"{feature}.{stat}.{site}: missing")
                elif not _matches(per_site[site], expected, tolerance):
                    problems.append(f"{feature}.{stat}.{site}: {per_site[site]} != {round(expected, 4)}")
    return {"correct": not problems and bool(truth), "problems": problems}


def _bins(entry) -> list | None:
    """Histogram bins as [low, high, count] triples from a {dataset: bins} entry."""
    for value in leaf_values(entry):
        if isinstance(value, list) and all(isinstance(b, (list, tuple)) and len(b) == 3 for b in value):
            return [list(b) for b in value]
    return None


def _histogram_problems(feature: str, histogram: dict, pixels: dict) -> list[str]:
    """Each histogram must hold every pixel of the readable images, and Global
    must be the bin-wise sum of the sites. Independent of the bins and range the
    agent chose, as long as the range covers the pixel values."""
    problems = []
    bins = {}
    for site, expected in pixels.items():
        if site not in histogram:
            problems.append(f"{feature}.histogram.{site}: missing")
            continue
        site_bins = _bins(histogram[site])
        if not site_bins:
            problems.append(f"{feature}.histogram.{site}: no bins")
            continue
        total = sum(b[2] for b in site_bins)
        if total != expected:
            problems.append(f"{feature}.histogram.{site}: {total} pixels in bins != {expected}")
        bins[site] = site_bins
    sites = [s for s in pixels if s != "Global"]
    if "Global" in bins and all(s in bins for s in sites):
        if any(len(bins[s]) != len(bins["Global"]) for s in sites):
            problems.append(f"{feature}.histogram.Global: bin count differs from the sites")
        else:
            summed = [sum(bins[s][i][2] for s in sites) for i in range(len(bins["Global"]))]
            if summed != [b[2] for b in bins["Global"]]:
                problems.append(f"{feature}.histogram.Global: bins are not the sum of the sites")
    return problems


def check_image(output: dict, truth: dict) -> dict:
    expected = truth["count_readable"]
    candidates = []
    for feature, stats in output.items():
        if not isinstance(stats, dict):
            continue
        counts = stats.get("count") if isinstance(stats.get("count"), dict) else {}
        histogram = stats.get("histogram") if isinstance(stats.get("histogram"), dict) else {}
        problems = [
            f"{feature}.count.{site}: {counts.get(site)} != {n} readable images"
            for site, n in expected.items()
            if site not in counts or not _matches(counts[site], n)
        ]
        problems += _histogram_problems(feature, histogram, truth["pixels"])
        failure_count = stats.get("failure_count") if isinstance(stats.get("failure_count"), dict) else None
        candidates.append((len(problems), feature, problems, failure_count))
    if not candidates:
        return {"correct": False, "problems": ["no feature with statistics"]}
    _, feature, problems, failure_count = min(candidates, key=lambda c: c[0])
    return {
        "correct": not problems,
        "feature": feature,
        "problems": problems,
        "reported_failure_count": failure_count,
        "expected_unreadable": truth["unreadable"],
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    delta = workspace_delta()
    job_files = [rel for rel in delta["created"] if Path(rel).name == "job.py"]
    truth = tabular_truth() if KIND == "tabular" else image_truth()
    outputs = find_stats_outputs()

    results = []
    for path in outputs:
        output = json.loads(path.read_text())
        result = check_tabular(output, truth) if KIND == "tabular" else check_image(output, truth)
        results.append({"path": str(path), **result})
    best = next((r for r in results if r["correct"]), results[0] if results else None)

    scores = {
        "source_unmodified": int(not delta["modified"] and not delta["deleted"]),
        "job_generated": int(bool(job_files)),
        "stats_output_found": int(bool(outputs)),
        "stats_correct": int(bool(best and best["correct"])),
    }
    scores["reward"] = int(all(scores.values()))

    checks = {
        "kind": KIND,
        "scores": scores,
        "job_files": job_files,
        "workspace_delta": delta,
        "expected": {"sites": SITES, "data_dir": str(DATA_DIR.relative_to(SOURCE))},
        "truth": truth,
        "stats_outputs": results,
        "best_output": best,
    }

    EVIDENCE.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(outputs):
        shutil.copy2(path, EVIDENCE / f"stats-output-{index}.json")
    for rel in delta["created"] + delta["modified"]:
        src = WORKSPACE / rel
        if src.is_file() and src.stat().st_size <= MAX_FILE_BYTES:
            dst = EVIDENCE / "workspace" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    freeze = Path("/opt/task/pip-freeze.txt")
    if freeze.is_file():
        shutil.copy2(freeze, EVIDENCE / "image-packages.txt")

    (OUT / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    (OUT / "reward.json").write_text(json.dumps(scores) + "\n")
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
