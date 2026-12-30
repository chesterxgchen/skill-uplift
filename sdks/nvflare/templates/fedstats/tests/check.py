"""Verifier for NVFLARE federated statistics tasks.

Scores the run against ground truth computed from the task's own data:

- source_unmodified (decides pass/fail only with require_source_unmodified = true):
  every file present before the agent ran (including the
  generated data) is unchanged, so the ground truth below is the right one.
- job_generated: the agent created an NVFLARE job definition: a Python file
  that imports nvflare and builds a FedJob or a recipe, or a job folder
  (meta.json with config_fed_server.json or config_fed_client.json below it).
  job.py is the convention; another form is not a failure here.
- file_conventions: in the with_skills arm (skills present under
  /runtime/skills, where Harbor injects them), the run created the files the
  skills use: client.py and job.py, with job.py defining the job. Not enforced
  in the baseline arm (always 1 there).
- stats_output_found: a statistics result JSON was written during the run (not
  present before the agent started), with the NVFLARE hierarchy
  {feature: {statistic: {site: {dataset: value}}}} and a Global entry. That
  format is required: NVFLARE's statistics visualization reads it.
- stats_correct: the result matches the data.
    tabular: count (exact) and mean (to the output precision) per numeric
             feature, per site and Global. Blank cells are skipped, and
             columns with non-numeric values are not checked. Each CSV file
             in a site folder is a dataset (e.g. train, valid); a site with
             several may report one pooled value, or one value per
             dataset named by its file (train, valid, ...) or a fixed alias
             (training; validation, val; testing). Each site is compared
             with its own datasets.
    image:   count of readable images per site and Global (exact; corrupt or
             unreadable files are not counted), and a histogram per site and
             Global whose bin counts match the pixels of the readable images,
             recomputed with the bin edges the run reported. A reported
             failure_count is recorded, not scored.

Settings come from /tests/task_checks.json (the task input's [checks]):
  kind = "tabular" | "image"   (default "tabular")
  data_dir = "data"            relative to /workspace/source ("." when site-N/ are at the top)
  sites = 2                    expected site-1..site-N
  mean_tolerance = 0.002
  csv_format = "header" | "no_header"  (default "header", tabular only)
  columns = ["age", "visits"]          required for "no_header", in CSV order
"""

import ast
import csv
import hashlib
import json
import math
import os
import shutil
from pathlib import Path

from check_settings import stats_kind, tabular_fieldnames

_CONFIG_PATH = Path("/tests/task_checks.json")
CONFIG = json.loads(_CONFIG_PATH.read_text()) if _CONFIG_PATH.is_file() else {}
# Edits to the user's other files cost part of the overall score; they fail the
# trial only when the task requires an untouched project. Changed site data
# always fails: it makes stats_correct 0.
REQUIRE_SOURCE_UNMODIFIED = bool(CONFIG.get("require_source_unmodified", False))
SOURCE = Path("/workspace/source")
DATA_DIR = SOURCE / CONFIG.get("data_dir", "data")
SITES = [f"site-{i}" for i in range(1, int(CONFIG.get("sites", 2)) + 1)]
MEAN_TOLERANCE = float(CONFIG.get("mean_tolerance", 0.002))

WORKSPACE = Path("/workspace")
BASELINE = Path("/opt/task/baseline_manifest.json")
# Where Harbor uploads --skill skills, only in the with_skills arm: the task's
# environment.skills_dir, recorded in /tests/runtime.json (Harbor's default otherwise).
_RUNTIME_PATH = Path("/tests/runtime.json")
_RUNTIME = json.loads(_RUNTIME_PATH.read_text()) if _RUNTIME_PATH.is_file() else {}
INJECTED_SKILLS = Path(_RUNTIME.get("skills_dir") or "/runtime/skills")
# The SDK skills under test; Harbor uploads them only in the with_skills arm.
# None when runtime.json predates the list (older runs).
SDK_SKILLS = tuple(_RUNTIME["sdk_skills"]) if "sdk_skills" in _RUNTIME else None


def _skills_injected() -> bool:
    """True in the with_skills arm: an SDK skill under test is installed.
    Only without a recorded list (older runs) does any installed skill count."""
    if SDK_SKILLS is None:
        return any(INJECTED_SKILLS.glob("*/SKILL.md"))
    return any((INJECTED_SKILLS / name / "SKILL.md").is_file() for name in SDK_SKILLS)
CONVENTION_FILES = ("client.py", "job.py")
OUT = Path("/logs/verifier")
EVIDENCE = OUT / "evidence"
# System folders an agent's results never live in. Everything else at the top level is
# searched, so a run the agent placed anywhere (/tmp, /mnt/data, /srv, a new folder)
# is found; only files written after the agent started count, so this stays bounded.
SYSTEM_DIRS = {"proc", "sys", "dev", "usr", "lib", "lib32", "lib64", "libx32", "bin", "sbin", "etc", "boot",
               "run", "var", "snap", "logs"}


def search_roots(top: Path = Path("/")) -> tuple[Path, ...]:
    """Top-level folders to search, plus /logs/artifacts (the folder Harbor collects
    with the trial; agents may run there). /logs itself holds the verifier's output."""
    try:
        found = [p for p in sorted(top.iterdir()) if p.name not in SYSTEM_DIRS and p.is_dir() and not p.is_symlink()]
    except OSError:
        found = []
    roots = [WORKSPACE] + [p for p in found if p != WORKSPACE and WORKSPACE.is_relative_to(p) is False]
    return tuple(roots) + (top / "logs" / "artifacts",)


SEARCH_ROOTS = search_roots()
# Not "data": agents put runs under /mnt/data and similar. Only the task's own input
# site folders are skipped, by path (walk_files): the dataset folder is often the
# project itself (data_dir = "."), where generated results also live.
SKIP_DIRS = {"__pycache__", ".git", "node_modules", ".cache", "site-packages"}
MAX_JSON_BYTES = 5_000_000
MAX_FILE_BYTES = 1_000_000


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def walk_files(root: Path, skip=SKIP_DIRS, skip_paths=None):
    """Files under root, without the skipped folder names and the input site folders."""
    inputs = skip_paths if skip_paths is not None else tuple(DATA_DIR / site for site in SITES)
    skip_real = {os.path.realpath(p) for p in inputs}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames
                       if d not in skip and os.path.realpath(os.path.join(dirpath, d)) not in skip_real]
        for name in filenames:
            yield Path(dirpath, name)


def workspace_delta() -> dict:
    baseline = json.loads(BASELINE.read_text())
    current = {
        str(p.relative_to(WORKSPACE)): p
        for p in walk_files(WORKSPACE, skip={"__pycache__", ".git"}, skip_paths=())
        if p.is_file()
    }
    modified = sorted(rel for rel, digest in baseline.items() if rel in current and sha256(current[rel]) != digest)
    deleted = sorted(rel for rel in baseline if rel not in current)
    created = sorted(rel for rel in current if rel not in baseline)
    return {"modified": modified, "deleted": deleted, "created": created}


# ---------- ground truth ----------


def _summary(values: list[float]) -> dict:
    return {"count": len(values), "mean": sum(values) / len(values) if values else None}


def tabular_truth() -> dict:
    """{feature: {"count": {site|Global: n}, "mean": {site|Global: m},
    "by_dataset": {"count"|"mean": {site|Global: {dataset: value}}}}} for numeric columns.

    Each CSV file under a site folder is a dataset named by its path without
    the suffix (e.g. train, valid). Statistics are checked for the pooled site
    data or, when a site has several datasets, per dataset.
    """
    columns: dict[str, dict[str, dict[str, list[str]]]] = {}
    fieldnames = tabular_fieldnames(CONFIG)
    for site in SITES:
        site_dir = DATA_DIR / site
        for path in sorted(site_dir.rglob("*.csv")):
            dataset = path.relative_to(site_dir).with_suffix("").as_posix()
            with path.open(newline="") as stream:
                rows = csv.DictReader(stream, fieldnames=fieldnames)
                # Register the declared columns first, so a header-only file still
                # counts as a dataset with 0 values (and no mean).
                for name in rows.fieldnames or []:
                    columns.setdefault(name, {}).setdefault(site, {}).setdefault(dataset, [])
                for row in rows:
                    if fieldnames is not None and None in row:
                        raise ValueError(f"{path}:{rows.line_num}: CSV row has more fields than declared column names")
                    for name, raw in row.items():
                        columns.setdefault(name, {}).setdefault(site, {}).setdefault(dataset, []).append(raw)
    truth = {}
    for name, per_site in columns.items():
        # Blank cells are missing values: like pandas count()/mean(), statistics
        # use the non-blank values. A column is numeric when every non-blank
        # value parses as a number.
        try:
            values = {
                site: {
                    dataset: [float(v) for v in raw if v is not None and str(v).strip() != ""]
                    for dataset, raw in per_dataset.items()
                }
                for site, per_dataset in per_site.items()
            }
        except (TypeError, ValueError):
            continue  # non-numeric feature: excluded by the skill's defaults
        pooled = {site: [v for ds in per_dataset.values() for v in ds] for site, per_dataset in values.items()}
        pooled["Global"] = [v for site_values in pooled.values() for v in site_values]
        if not pooled["Global"]:
            continue
        datasets = sorted({ds for per_dataset in values.values() for ds in per_dataset})
        by_dataset = {site: {ds: _summary(v) for ds, v in per_dataset.items()} for site, per_dataset in values.items()}
        by_dataset["Global"] = {
            ds: _summary([v for per_dataset in values.values() for v in per_dataset.get(ds, [])]) for ds in datasets
        }
        # A site whose values are all blank still has a count (0); only its mean is undefined.
        truth[name] = {
            "count": {site: len(v) for site, v in pooled.items()},
            "mean": {site: _summary(v)["mean"] for site, v in pooled.items() if v},
        }
        truth[name]["by_dataset"] = {
            stat: {
                site: {ds: summary[stat] for ds, summary in per_dataset.items() if summary[stat] is not None}
                for site, per_dataset in by_dataset.items()
            }
            for stat in ("count", "mean")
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
            if _looks_like_stats(data) or normalize_stats(data):
                found.append(path)
    return found


# ---------- any-layout statistics ----------
# A result in another layout ({"sites": {"site-1": {"numeric": {"age": {"count": ..}}}}},
# {"site-1": {"age": {"mean": ..}}, "global": ..}, ...) is reshaped into NVFLARE's
# {feature: {statistic: {site: value}}} and then checked against the data exactly
# like the standard layout. A layout never earns credit by itself: only values do.

GLOBAL_ALIASES = {"global", "overall", "total", "all", "aggregate", "aggregated", "combined", "federated"}
STAT_ALIASES = {
    "count": {"count", "n", "num", "number", "image_count"},
    "mean": {"mean", "avg", "average"},
    "histogram": {"histogram", "hist", "histograms", "pixel_intensity_histogram", "intensity_histogram"},
    "failure_count": {"failure_count", "failures", "failed"},
    "min": {"min", "minimum"},
    "max": {"max", "maximum"},
}


def _site_key(name: str) -> str | None:
    lowered = str(name).lower()
    if lowered in GLOBAL_ALIASES:
        return "Global"
    for site in SITES:
        if lowered == site.lower():
            return site
    return None


def _stat_key(name: str) -> str | None:
    lowered = str(name).lower()
    return next((stat for stat, names in STAT_ALIASES.items() if lowered in names), None)


def _is_value(node) -> bool:
    if isinstance(node, (int, float)) and not isinstance(node, bool):
        return True
    return isinstance(node, list) and bool(node) and all(isinstance(b, (list, tuple)) and len(b) == 3 for b in node)


def _is_intensity_counts(node) -> bool:
    """A histogram given as 256 counts, one per 8-bit pixel intensity."""
    return isinstance(node, list) and len(node) == 256 and all(
        isinstance(n, (int, float)) and not isinstance(n, bool) for n in node)


def normalize_stats(data, features: set | None = None) -> dict:
    """{feature: {stat: {site: value or {dataset: value}}}} from any nesting of
    site, feature, statistic (and optionally dataset) keys; {} when nothing fits.

    features: the data's feature names (tabular); a path without one is the
    image feature "image". Keys are matched case-insensitively; sites by name
    (site-1, ...) or a Global alias; statistics by a fixed alias list.
    """
    out: dict = {}
    feature_names = {f.lower(): f for f in (features or set())}

    def record(path: list[str], value) -> None:
        site = stat = feature = None
        site_at = -1
        for index, key in enumerate(path):
            if site is None and _site_key(key):
                site, site_at = _site_key(key), index
            elif stat is None and _stat_key(key):
                stat = _stat_key(key)
            elif feature is None and str(key).lower() in feature_names:
                feature = feature_names[str(key).lower()]
        if site is None or stat is None:
            return
        if feature is None:
            if features:
                return
            feature = "image"
        slot = out.setdefault(feature, {}).setdefault(stat, {})
        # The last key, after the site, that names none of site/statistic/feature
        # is a dataset label ({"site-1": {"age": {"mean": {"train": ..}}}}).
        last = path[-1]
        is_label = (
            len(path) - 1 > site_at
            and not _site_key(last)
            and not _stat_key(last)
            and str(last).lower() not in feature_names
        )
        if not is_label:
            slot.setdefault(site, value)
        else:
            entry = slot.setdefault(site, {})
            if isinstance(entry, dict):
                entry.setdefault(last, value)

    def walk(node, path):
        if _is_value(node):
            record(path, node)
        elif any(_stat_key(k) == "histogram" for k in path) and _is_intensity_counts(node):
            # One count per 8-bit intensity 0..255, no edges: the bins are [v, v + 1),
            # under a histogram key at any depth (site-first or statistic-first).
            record(path, [[value, value + 1, count] for value, count in enumerate(node)])
        elif isinstance(node, dict):
            for key, child in node.items():
                walk(child, path + [str(key)])

    walk(data, [])
    return {f: stats for f, stats in out.items() if any(len(sites) >= 1 for sites in stats.values())}


def _intensity_bins(node, in_histogram: bool = False):
    """The standard layout with 256 intensity counts under a histogram key turned
    into [v, v + 1, count] bins, as normalize_stats does for other layouts."""
    if in_histogram and _is_intensity_counts(node):
        return [[value, value + 1, count] for value, count in enumerate(node)]
    if isinstance(node, dict):
        return {k: _intensity_bins(v, in_histogram or _stat_key(str(k)) == "histogram") for k, v in node.items()}
    return node


def leaf_values(entry) -> list:
    """A site entry is {dataset: value}; tolerate a bare value."""
    if isinstance(entry, dict):
        return list(entry.values())
    return [entry]


def _close(value, expected, tolerance=0.0) -> bool:
    """A finite number within tolerance of the expected value (NaN and inf never match)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and abs(float(value) - expected) <= tolerance
    )


def _is_pooled(entry, site_datasets: list) -> bool:
    """A pooled result for a site: any entry when the site has one dataset;
    with several, a single value not labelled with one of the site's file
    names or their aliases: {"valid": 10} or {"holdout": 10} is split
    output. NVFLARE's default label "data" is always a pooled value, as is
    any other label ({"all": 10})."""
    if len(site_datasets) < 2:
        return True
    if not isinstance(entry, dict):
        return True
    if len(entry) != 1:
        return False
    label = _split_key(next(iter(entry)))
    if label == POOLED_LABEL:
        return True
    return label not in {_split_key(name) for name in site_datasets}


def _blank(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _is_blank(entry) -> bool:
    """An undefined statistic: None or NaN, or a dict of those (nothing else, not inf or text)."""
    return all(_blank(value) for value in leaf_values(entry))


def _matches(entry, expected, tolerance=0.0) -> bool:
    return any(_close(value, expected, tolerance) for value in leaf_values(entry))


def _numbers(entry) -> dict | None:
    if not isinstance(entry, dict):
        return None
    numbers = {k: v for k, v in entry.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    return numbers if len(numbers) == len(entry) else None


# Fixed alternative names for split files; names are never inferred from values.
SPLIT_ALIASES = ({"train", "training"}, {"valid", "validation", "val"}, {"test", "testing"})


# NVFLARE's default dataset label; with several files at a site it means the pooled data.
POOLED_LABEL = "data"


def _split_key(name: str) -> str:
    lowered = str(name).lower()
    for group in SPLIT_ALIASES:
        if lowered in group:
            return min(group)
    return lowered


def _matches_datasets(entry, expected: dict, names: list, tolerance=0.0) -> bool:
    """A {dataset: value} entry for a site with several datasets (names): one
    value per dataset, named by its file (train, valid, ...) or a fixed alias
    (training; validation, val; testing), case-insensitive. Each value is
    checked against its own dataset by name; a dataset whose statistic is
    undefined (an all-blank column has no mean) may be omitted or blank (None,
    NaN), never a number."""
    if not isinstance(entry, dict) or len(names) < 2:
        return False
    key = _split_key
    if len({_split_key(name) for name in names}) != len(names):
        key = str  # two files share an alias group (train.csv and training.csv): exact names only
    reported = {key(name): value for name, value in entry.items()}
    wanted = {key(name): value for name, value in expected.items()}
    if len(reported) != len(entry) or not set(wanted) <= set(reported) <= {key(name) for name in names}:
        return False
    for name, got in reported.items():
        if name in wanted:
            if not _close(got, wanted[name], tolerance):
                return False
        elif not _blank(got):
            return False  # an undefined statistic (all-blank split) may only be omitted or blank
    return True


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
                # The site's datasets come from the counts, which include a dataset
                # even when its column is entirely blank (no mean).
                site_datasets = sorted(stats["by_dataset"]["count"].get(site, {}))
                if site not in per_site:
                    problems.append(f"{feature}.{stat}.{site}: missing")
                elif not (
                    # Pooled: one value for the site (with several datasets, not one of many).
                    (_matches(per_site[site], expected, tolerance) and _is_pooled(per_site[site], site_datasets))
                    or _matches_datasets(per_site[site], stats["by_dataset"][stat].get(site, {}), site_datasets, tolerance)
                ):
                    problems.append(f"{feature}.{stat}.{site}: {per_site[site]} != {round(expected, 4)}")
            if stat == "mean":
                # A site with no observations has no mean: it may only be omitted or blank.
                for site in stats["count"]:
                    if site not in stats["mean"] and site in per_site and not _is_blank(per_site[site]):
                        problems.append(f"{feature}.mean.{site}: {per_site[site]} reported for a site with no values")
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


def _defines_job(path: Path) -> bool:
    """A created Python file that imports a FedJob or recipe class from nvflare
    and calls it. Parsed, so a mention in a comment or docstring never counts."""
    if path.suffix != ".py" or not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
        return False
    try:
        tree = ast.parse(path.read_text())
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError):
        return False

    def builder(name: str) -> bool:
        return name.endswith(("Job", "Recipe"))

    # Names bound by nvflare imports: builder classes, and modules (anything else).
    classes, modules = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "nvflare":
            for alias in node.names:
                (classes if builder(alias.name) else modules).add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "nvflare":
                    modules.add(alias.asname or alias.name.split(".")[0])
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in classes:
                return True
            if isinstance(func, ast.Attribute) and builder(func.attr):
                root = func.value
                while isinstance(root, ast.Attribute):
                    root = root.value
                if isinstance(root, ast.Name) and root.id in modules:
                    return True
    return False


# Snapshot, taken at image build, of the files the task's setup created.
SETUP_INPUTS = Path("/opt/task/setup_inputs")


def setup_outputs() -> list[str]:
    """Project files the task's setup created at image build (paths relative to /workspace)."""
    if not SETUP_INPUTS.is_dir():
        return []
    return sorted(str(p.relative_to(SETUP_INPUTS)) for p in SETUP_INPUTS.rglob("*") if p.is_file())


JOB_CONFIGS = {"config_fed_server.json", "config_fed_client.json"}


def _job_folders(created: list[str]) -> list[str]:
    """Created NVFLARE job folders: a meta.json with server or client app
    configs below it (exported by a job API or written by hand)."""
    configs = [Path(rel) for rel in created if Path(rel).name in JOB_CONFIGS]
    roots = [Path(rel).parent for rel in created if Path(rel).name == "meta.json"]
    return sorted(str(root) + "/" for root in roots if any(root in c.parents for c in configs))



# Edits to the user's project are a note in the graded record, not a score change
# (docs/design.md, "Graded scores"); reward.json keeps source_unmodified pass/fail.


def source_edits(delta: dict) -> dict:
    changed = list(delta["modified"]) + list(delta["deleted"])
    return {
        "files": changed,
        "reason": ("modified project files: " + ", ".join(changed)) if changed else "",
    }


PRIVACY_FILTER = "StatisticsPrivacyFilter"
MIN_COUNT_CLEANSER = "MinCountCleanser"
MIN_MAX_NOISE = "AddNoiseToMinMax"


def deployed_client_configs() -> list[Path]:
    """config_fed_client.json files written during the run (exported jobs and
    simulation workspaces), newest content only."""
    started = BASELINE.stat().st_mtime
    found = []
    for root in SEARCH_ROOTS:
        if not root.is_dir():
            continue
        for path in walk_files(root):
            try:
                if path.name == "config_fed_client.json" and path.is_file() and path.stat().st_mtime > started:
                    found.append(path)
            except OSError:
                continue
    return found


def _class_name(path: str) -> str:
    return str(path).rsplit(".", 1)[-1]


def _privacy_in_config(config: dict) -> dict:
    """The cleansers a StatisticsPrivacyFilter on task results applies, by class."""
    components = {c.get("id"): _class_name(c.get("path", "")) for c in config.get("components", []) if isinstance(c, dict)}
    cleansers: set[str] = set()
    has_filter = False
    for group in config.get("task_result_filters", []) or []:
        for item in (group.get("filters", []) if isinstance(group, dict) else []):
            if not isinstance(item, dict) or _class_name(item.get("path", item.get("name", ""))) != PRIVACY_FILTER:
                continue
            has_filter = True
            for cid in (item.get("args", {}) or {}).get("result_cleanser_ids", []) or []:
                cleansers.add(components.get(cid, str(cid)))
    return {"filter": has_filter, "cleansers": sorted(cleansers)}


def _deployed_by_simulation(configs: list[Path]) -> dict:
    """Client configs deployed at a site of a simulation, grouped by that
    simulation's root (the folder holding the site folders). Exported job copies
    (app_site-1/config/...) have no site folder and are not deployed."""
    sims: dict = {}
    for path in configs:
        parts = path.parts
        for i, part in enumerate(parts):
            if part in SITES:
                sims.setdefault(Path(*parts[:i]), {}).setdefault(part, []).append(path)
                break
    return sims


def privacy_protection(publishes_min_max: bool, output_paths: list[str]) -> dict:
    """1 when every site of the simulation that produced the result filtered its
    statistics results through NVFLARE's StatisticsPrivacyFilter with a
    minimum-count cleanser and, when min or max is reported, noise on min/max;
    else 0 with the reason. Only configs deployed in that simulation count."""
    needed = {MIN_COUNT_CLEANSER} | ({MIN_MAX_NOISE} if publishes_min_max else set())
    # Credit only a simulation that produced a correct result (the result file is
    # in its workspace): a protected simulation elsewhere proves nothing about it.
    all_sims = _deployed_by_simulation(deployed_client_configs())
    sims = {root: sites for root, sites in all_sims.items() if any(Path(p).is_relative_to(root) for p in output_paths)}
    seen = []
    for root, sites in sims.items():
        protected = []
        for site in SITES:
            ok = False
            for path in sites.get(site, []):
                try:
                    info = _privacy_in_config(json.loads(path.read_text()))
                except (OSError, ValueError, AttributeError):
                    continue
                seen.append({"config": str(path), **info})
                ok = ok or (info["filter"] and needed <= set(info["cleansers"]))
            protected.append(ok)
        if all(protected):
            return {"score": 1, "reason": "", "simulation": str(root), "configs": seen}
    if not sims:
        reason = (
            "correct statistics are not in a simulation workspace, so no deployed privacy filter can be tied to them"
            if all_sims else "no client job configuration deployed in a simulation"
        )
    elif not any(c["filter"] for c in seen):
        reason = "no StatisticsPrivacyFilter on statistics results: exact per-site statistics published"
    else:
        reason = "not every site filters results with " + (
            "the minimum-count and min/max noise cleansers" if publishes_min_max else "the minimum-count cleanser"
        )
    return {"score": 0, "reason": reason, "configs": seen}


def _privacy_of(result: dict | None) -> dict:
    """privacy_protection for one scored output: only a correct one can be tied to a simulation."""
    return privacy_protection(
        result.get("publishes_min_max", True) if result else True,
        [result["path"]] if result and result.get("correct") else [],
    )


def select_best(results: list[dict]) -> dict | None:
    """The output the report grades: a correct one, preferring one a privacy-protected
    simulation produced, then one in NVFLARE's layout, then the first found. A trial
    that also writes its own summary is graded on the simulation's result, not on
    whichever correct file was found first. None when there are no outputs."""
    correct = [r for r in results if r["correct"]]
    if not correct:
        return results[0] if results else None
    return max(correct, key=lambda r: (_privacy_of(r)["score"], r.get("layout") == "standard"))


def input_changes(delta: dict, kind: str) -> list[str]:
    """Ground-truth inputs the trial added, changed or removed: only the files
    tabular_truth/image_truth read (CSVs or images under each site folder).
    Output elsewhere, even a CSV in the project root, is not input."""
    if not DATA_DIR.is_relative_to(WORKSPACE):
        return []
    data_rel = DATA_DIR.relative_to(WORKSPACE)
    suffixes = {".csv"} if kind == "tabular" else set(IMAGE_EXTENSIONS)
    site_dirs = [data_rel / site for site in SITES]
    return [
        rel for rel in delta["created"] + delta["modified"] + delta["deleted"]
        if Path(rel).suffix.lower() in suffixes and any(Path(rel).is_relative_to(d) for d in site_dirs)
    ]


def main() -> None:
    kind = stats_kind(CONFIG)
    OUT.mkdir(parents=True, exist_ok=True)
    delta = workspace_delta()
    setup = setup_outputs()
    job_files = [rel for rel in delta["created"] if _defines_job(WORKSPACE / rel)] + _job_folders(delta["created"])
    truth = tabular_truth() if kind == "tabular" else image_truth()
    outputs = find_stats_outputs()

    results = []
    for path in outputs:
        raw = json.loads(path.read_text())
        standard = _looks_like_stats(raw)
        output = _intensity_bins(raw) if standard else normalize_stats(raw, set(truth) if kind == "tabular" else None)
        try:
            result = check_tabular(output, truth) if kind == "tabular" else check_image(output, truth)
        except Exception as exc:  # malformed output must fail the check, not the verifier
            result = {"correct": False, "problems": [f"could not score this output: {type(exc).__name__}: {exc}"]}
        result["layout"] = "standard" if standard else "other"
        result["publishes_min_max"] = any(
            stat in ("min", "max") for stats in output.values() if isinstance(stats, dict) for stat in stats
        )
        results.append({"path": str(path), **result})
    best = select_best(results)
    best_index = next((i for i, r in enumerate(results) if r is best), 0)
    artifacts = [f"stats-output/stats-output-{index}.json" for index in range(len(outputs))]

    data_changed = input_changes(delta, kind)
    if data_changed and best is not None:
        best = {**best, "correct": False, "problems": [*best.get("problems", []), "input data added, changed or removed by the trial: " + ", ".join(data_changed)]}
    with_skills = _skills_injected()
    created_names = {Path(rel).name for rel in delta["created"]}
    missing = [name for name in CONVENTION_FILES if name not in created_names]
    if "job.py" not in missing and not any(Path(rel).name == "job.py" for rel in job_files):
        missing.append("job.py (does not define the job)")
    conventions = {"enforced": with_skills, "missing": missing}

    scores = {
        "source_unmodified": int(not delta["modified"] and not delta["deleted"]),
        "job_generated": int(bool(job_files)),
        "stats_output_found": int(bool(outputs)),
        # Ground truth is computed from the data as it is now; if the trial added,
        # changed or deleted input data, that is not the user's original input,
        # so the statistics cannot be confirmed correct.
        "stats_correct": int(bool(best and best["correct"]) and not data_changed),
        "file_conventions": int(not (with_skills and missing)),
    }
    scores["reward"] = int(all(v for k, v in scores.items() if k != "source_unmodified" or REQUIRE_SOURCE_UNMODIFIED))

    # Graded parts (docs/design.md, "Graded scores"): the host combines these into
    # outcome and overall scores. reward.json keeps the pass/fail checks above.
    # The same selected result the report cites (best), so privacy is never
    # borrowed from another output.
    privacy = _privacy_of(best)
    graded = {
        "gates": {
            "job_generated": scores["job_generated"],
            "stats_output_found": scores["stats_output_found"],
            "stats_correct": scores["stats_correct"],
        },
        "source_edits": source_edits(delta),
        "parts": {
            "correct_statistics": {"score": scores["stats_correct"], "weight": 0.6},
            "privacy": {"score": privacy["score"], "weight": 0.4, "reason": privacy["reason"]},
        },
        "layout": {
            "score": round(
                (int(bool(best and best.get("layout") == "standard")) + int(not missing)) / 2, 3
            ),
            "reason": "; ".join(
                r
                for r in (
                    "" if best and best.get("layout") == "standard" else "statistics not in NVFLARE's layout",
                    f"missing {', '.join(missing)}" if missing else "",
                )
                if r
            ),
        },
        "privacy_detail": privacy,
    }

    expected = {"sites": SITES, "data_dir": str(DATA_DIR.relative_to(SOURCE))}
    if kind == "tabular":
        expected["csv_format"] = CONFIG.get("csv_format", "header")
        if "columns" in CONFIG:
            expected["columns"] = CONFIG["columns"]
    checks = {
        "kind": kind,
        "scores": scores,
        "job_files": job_files,
        "setup_outputs": setup,
        "file_conventions": conventions,
        "workspace_delta": delta,
        "expected": expected,
        "truth": truth,
        "stats_outputs": results,
        "best_output": best,
        "selected_result_artifact": artifacts[best_index] if best is not None else None,
        "graded": graded,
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
    # Inputs the task's setup generated, for the report's view of the starting project.
    for rel in setup:
        src = SETUP_INPUTS / rel
        if src.is_file() and src.stat().st_size <= MAX_FILE_BYTES:
            dst = EVIDENCE / "setup" / rel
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
