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
             feature, per site and Global. Blank cells are skipped, and
             columns with non-numeric values are not checked.
    image:   count of readable images per site and Global (exact; corrupt or
             unreadable files are not counted), and a histogram per site and
             Global whose bin counts match the pixels of the readable images,
             recomputed with the bin edges the run reported. A reported
             failure_count is recorded, not scored.

Settings come from /tests/task_checks.json (the task input's [checks]):
  kind = "tabular" | "image"   (default "tabular")
  data_dir = "data"            relative to /workspace/source
  sites = 2                    expected site-1..site-N
  mean_tolerance = 0.002
  csv_format = "header" | "no_header"  (default "header", tabular only)
  columns = ["age", "visits"]          required for "no_header", in CSV order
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


def _tabular_fieldnames() -> list[str] | None:
    csv_format = CONFIG.get("csv_format", "header")
    if csv_format == "header":
        if "columns" in CONFIG:
            raise ValueError('columns is only supported with csv_format = "no_header"')
        return None
    if csv_format != "no_header":
        raise ValueError(f'csv_format must be "header" or "no_header", got {csv_format!r}')
    names = CONFIG.get("columns")
    if (
        not isinstance(names, list)
        or not names
        or any(not isinstance(name, str) or not name.strip() for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError('csv_format = "no_header" requires an ordered list of unique, non-empty column names')
    return names


def tabular_truth() -> dict:
    """{feature: {"count": {site|Global: n}, "mean": {site|Global: m}}} for numeric columns."""
    columns: dict[str, dict[str, list[str]]] = {}
    fieldnames = _tabular_fieldnames()
    for site in SITES:
        for path in sorted((DATA_DIR / site).rglob("*.csv")):
            with path.open(newline="") as stream:
                rows = csv.DictReader(stream, fieldnames=fieldnames)
                for row in rows:
                    if fieldnames is not None and None in row:
                        raise ValueError(f"{path}:{rows.line_num}: CSV row has more fields than declared column names")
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

    files, readable, pixels, intensity = {}, {}, {}, {}
    for site in SITES:
        paths = sorted(p for p in (DATA_DIR / site).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        ok = npix = 0
        counts = [0] * 256
        for path in paths:
            try:
                with Image.open(path) as image:
                    gray = image.convert("L")  # 8-bit grayscale, as the skill's client histograms
                    for value, n in enumerate(gray.histogram()):
                        counts[value] += n
                    width, height = image.size
                ok += 1
                npix += width * height
            except Exception:
                pass
        files[site], readable[site], pixels[site], intensity[site] = len(paths), ok, npix, counts
    for table in (files, readable, pixels):
        table["Global"] = sum(table[s] for s in SITES)
    intensity["Global"] = [sum(intensity[s][v] for s in SITES) for v in range(256)]
    unreadable = {s: files[s] - readable[s] for s in [*SITES, "Global"]}
    return {
        "count_files": files,
        "count_readable": readable,
        "unreadable": unreadable,
        "pixels": pixels,
        # Number of pixels at each 8-bit intensity, per site and Global: the
        # ground truth a reported histogram's bins are recomputed from.
        "intensity_counts": intensity,
    }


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


def _expected_bin_counts(bins: list, intensity_counts: list[int]) -> list[int]:
    """Pixels per reported bin, recomputed from the images' intensity counts.

    Same rule as numpy.histogram: [low, high) for each bin, and the last bin
    also includes its upper edge.
    """
    expected = []
    for index, (low, high, _count) in enumerate(bins):
        last = index == len(bins) - 1
        expected.append(
            sum(n for value, n in enumerate(intensity_counts) if low <= value < high or (last and value == high))
        )
    return expected


def _bin_layout_problem(bins: list) -> str | None:
    """Bins must be ordered, non-empty intervals with no gaps or overlaps, and
    each count a non-negative whole number. NVFLARE declares Bin.sample_count
    as a float, so 104.0 is accepted; 104.5, "104", and booleans are not."""
    for index, (_low, _high, count) in enumerate(bins):
        whole = isinstance(count, (int, float)) and not isinstance(count, bool) and float(count).is_integer()
        if not whole or count < 0:
            return f"bin {index} count {count!r} is not a non-negative whole number"
    edges = [(float(low), float(high)) for low, high, _count in bins]
    for index, (low, high) in enumerate(edges):
        if not high > low:
            return f"bin {index} [{low}, {high}] is empty or inverted"
        if index and abs(low - edges[index - 1][1]) > 1e-9 * max(1.0, abs(low)):
            gap_or_overlap = "a gap" if low > edges[index - 1][1] else "an overlap"
            return f"{gap_or_overlap} between bin {index - 1} and bin {index}"
    return None


def _histogram_problems(feature: str, histogram: dict, truth: dict) -> list[str]:
    """Each site's and Global's histogram must match the images.

    The bins must be ordered and contiguous (no gaps or overlaps), together
    hold every pixel of the readable images, and each bin's count must equal
    the count recomputed from the pixels with the bin edges the run reported.
    Any number of bins and any range covering the pixel values are accepted.
    """
    problems = []
    for site, intensity in truth["intensity_counts"].items():
        if site not in histogram:
            problems.append(f"{feature}.histogram.{site}: missing")
            continue
        site_bins = _bins(histogram[site])
        if not site_bins:
            problems.append(f"{feature}.histogram.{site}: no bins")
            continue
        try:
            layout = _bin_layout_problem(site_bins)
            expected = _expected_bin_counts(site_bins, intensity)
        except (TypeError, ValueError):
            problems.append(f"{feature}.histogram.{site}: bins are not numeric [low, high, count] triples")
            continue
        if layout:
            problems.append(f"{feature}.histogram.{site}: {layout}")
            continue
        total, pixels = sum(b[2] for b in site_bins), sum(intensity)
        if total != pixels:
            problems.append(f"{feature}.histogram.{site}: bins hold {total} pixels, the images have {pixels}")
            continue
        reported = [b[2] for b in site_bins]
        wrong = [i for i, (r, e) in enumerate(zip(reported, expected)) if r != e]
        if wrong:
            i = wrong[0]
            problems.append(
                f"{feature}.histogram.{site}: {len(wrong)} of {len(site_bins)} bins differ from the images "
                f"(bin {i} [{site_bins[i][0]}, {site_bins[i][1]}]: {reported[i]} != {expected[i]})"
            )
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
        problems += _histogram_problems(feature, histogram, truth)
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
        try:
            result = check_tabular(output, truth) if KIND == "tabular" else check_image(output, truth)
        except Exception as exc:  # malformed output must fail the check, not the verifier
            result = {"correct": False, "problems": [f"could not score this output: {type(exc).__name__}: {exc}"]}
        results.append({"path": str(path), **result})
    best_index = next((index for index, result in enumerate(results) if result["correct"]), 0)
    best = results[best_index] if results else None
    artifacts = [f"stats-output/stats-output-{index}.json" for index in range(len(outputs))]

    scores = {
        "source_unmodified": int(not delta["modified"] and not delta["deleted"]),
        "job_generated": int(bool(job_files)),
        "stats_output_found": int(bool(outputs)),
        "stats_correct": int(bool(best and best["correct"])),
    }
    scores["reward"] = int(all(scores.values()))

    expected = {"sites": SITES, "data_dir": str(DATA_DIR.relative_to(SOURCE))}
    if KIND == "tabular":
        expected["csv_format"] = CONFIG.get("csv_format", "header")
        if "columns" in CONFIG:
            expected["columns"] = CONFIG["columns"]
    checks = {
        "kind": KIND,
        "scores": scores,
        "job_files": job_files,
        "workspace_delta": delta,
        "expected": expected,
        "truth": truth,
        "stats_outputs": results,
        "best_output": best,
        "selected_result_artifact": artifacts[best_index] if best is not None else None,
    }

    EVIDENCE.mkdir(parents=True, exist_ok=True)
    # Template contract: runtime output goes under evidence/runtime/<label>/.
    for path, artifact in zip(outputs, artifacts):
        dst = EVIDENCE / "runtime" / artifact
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)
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
