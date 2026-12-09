"""Seeded synthetic patient tables for the fed-stats tabular tasks.

Run by a task's setup command at image build, in the project folder, so the
data is generated rather than stored and counts as the starting state:

    python /opt/task/generate_tabular_data.py --rows 403,359,238
    python /opt/task/generate_tabular_data.py --rows 9000,7000,4000 --split train=0.8,valid=0.2 --no-header

writes site-1..N/data.csv (or one CSV per split) with 27 clinical columns. The
same arguments always produce the same files. Sites differ in age mix, so
per-site statistics differ from the global ones. Standard library only.
"""

import argparse
import csv
import random
from pathlib import Path

# name: (mean, sd, min, max, decimals); values are clipped normal draws.
NUMERIC = {
    "bmi": (27.1, 5.5, 15.0, 45.0, 1),
    "systolic_bp": (132.0, 14.3, 90.0, 180.0, 1),
    "diastolic_bp": (81.7, 11.3, 50.0, 125.0, 1),
    "heart_rate": (76.8, 12.2, 40.0, 120.0, 1),
    "respiratory_rate": (16.0, 2.6, 8.0, 25.0, 1),
    "temperature_c": (36.8, 0.39, 35.5, 38.5, 1),
    "spo2": (97.0, 1.7, 90.0, 100.0, 1),
    "glucose_mg_dl": (107.5, 29.0, 55.0, 260.0, 1),
    "hba1c_pct": (4.5, 0.5, 4.0, 6.5, 1),
    "total_cholesterol": (194.8, 38.4, 90.0, 360.0, 1),
    "hdl": (51.5, 13.8, 15.0, 95.0, 1),
    "ldl": (113.4, 42.2, 30.0, 270.0, 1),
    "triglycerides": (145.0, 68.7, 30.0, 490.0, 1),
    "creatinine": (1.02, 0.31, 0.4, 2.4, 2),
    "egfr": (74.0, 29.1, 15.0, 135.0, 1),
    "hemoglobin": (14.06, 1.66, 8.5, 19.5, 1),
    "wbc_count": (7.7, 2.3, 3.0, 19.0, 1),
    "platelet_count": (257.0, 58.8, 80.0, 450.0, 1),
    "sodium": (139.25, 2.93, 128.0, 149.0, 1),
    "potassium": (4.12, 0.45, 2.8, 5.8, 1),
}
CATEGORICAL = {
    "sex": {"F": 50, "M": 50},
    "smoker": {"never": 56, "former": 30, "current": 14},
    "diagnosis_group": {"cardiovascular": 29, "metabolic": 20, "other": 17, "respiratory": 15, "renal": 10, "oncology": 9},
    "readmitted_30d": {"no": 85, "yes": 15},
}
# CSV column order (the no-header tasks declare the same list in [checks].columns).
COLUMNS = [
    "age", "sex", "bmi", "smoker", "systolic_bp", "diastolic_bp", "heart_rate", "respiratory_rate",
    "temperature_c", "spo2", "glucose_mg_dl", "hba1c_pct", "total_cholesterol", "hdl", "ldl",
    "triglycerides", "creatinine", "egfr", "hemoglobin", "wbc_count", "platelet_count", "sodium",
    "potassium", "num_prior_admissions", "length_of_stay_days", "diagnosis_group", "readmitted_30d",
]
# Per-site age ranges (cycled): an older, a younger and a mixed population.
AGE_RANGES = ((30, 94), (18, 80), (18, 94))


def _row(rng: random.Random, site_index: int) -> list:
    low, high = AGE_RANGES[site_index % len(AGE_RANGES)]
    values = {"age": rng.randint(low, high)}
    for name, (mean, sd, lo, hi, decimals) in NUMERIC.items():
        values[name] = f"{min(hi, max(lo, rng.gauss(mean, sd))):.{decimals}f}"
    for name, weights in CATEGORICAL.items():
        values[name] = rng.choices(list(weights), weights=list(weights.values()))[0]
    values["num_prior_admissions"] = min(6, sum(rng.random() < 0.18 for _ in range(6)))
    values["length_of_stay_days"] = f"{min(24.0, max(0.5, rng.lognormvariate(1.2, 0.6))):.1f}"
    return [values[name] for name in COLUMNS]


def generate(out: Path, rows: list[int], split: dict[str, float] | None, header: bool, seed: int) -> None:
    for index, count in enumerate(rows):
        rng = random.Random(f"{seed}-site-{index + 1}")
        records = [_row(rng, index) for _ in range(count)]
        parts, start = {}, 0
        for name, fraction in (split or {"data": 1.0}).items():
            size = round(count * fraction)
            parts[name] = records[start : start + size]
            start += size
        parts[list(parts)[-1]] += records[start:]  # rounding remainder goes to the last part
        site = out / f"site-{index + 1}"
        site.mkdir(parents=True, exist_ok=True)
        for name, part in parts.items():
            with open(site / f"{name}.csv", "w", newline="") as stream:
                writer = csv.writer(stream)
                if header:
                    writer.writerow(COLUMNS)
                writer.writerows(part)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", required=True, help="rows per site, comma separated (site-1 first)")
    parser.add_argument("--split", help="name=fraction pairs, e.g. train=0.8,valid=0.2 (default: one data.csv)")
    parser.add_argument("--no-header", action="store_true", help="write CSVs without a header row")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()
    split = {k: float(v) for k, v in (p.split("=") for p in args.split.split(","))} if args.split else None
    generate(args.out, [int(n) for n in args.rows.split(",")], split, not args.no_header, args.seed)


if __name__ == "__main__":
    main()
