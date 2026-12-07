#!/usr/bin/env python3
"""Download the public TDC AMES mutagenicity dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the TDC AMES toxicity dataset and save CSV splits."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_DIR / "data",
        help="Directory where train.csv, valid.csv, and test.csv will be written.",
    )
    parser.add_argument(
        "--split",
        choices=["random", "scaffold"],
        default="scaffold",
        help="Dataset split strategy. Scaffold is stricter for molecules.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting.")
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--valid-frac", type=float, default=0.1)
    parser.add_argument("--test-frac", type=float, default=0.1)
    parser.add_argument(
        "--no-random-fallback",
        action="store_true",
        help="Do not fall back to a random split if scaffold splitting fails.",
    )
    return parser.parse_args()


def import_tdc_tox():
    try:
        from tdc.single_pred import Tox
    except ImportError as exc:
        raise SystemExit(
            "PyTDC is required to download AMES. Install dependencies with:\n"
            "  python3 -m pip install -r requirements-download.txt"
        ) from exc
    return Tox


def normalize_split(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"Drug", "Y"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"TDC AMES split is missing expected columns: {sorted(missing)}")

    normalized = frame.rename(columns={"Drug": "smiles", "Y": "label"})
    columns = ["smiles", "label"]
    if "Drug_ID" in normalized.columns:
        columns.insert(0, "Drug_ID")

    normalized = normalized[columns].copy()
    normalized["smiles"] = normalized["smiles"].astype(str)
    normalized["label"] = normalized["label"].astype(int)
    return normalized


def validate_fracs(fracs: Iterable[float]) -> list[float]:
    values = list(fracs)
    total = sum(values)
    if any(value <= 0 for value in values):
        raise SystemExit("All split fractions must be positive.")
    if abs(total - 1.0) > 1e-6:
        raise SystemExit(f"Split fractions must sum to 1.0; got {total:.6f}.")
    return values


def build_metadata(split: dict[str, pd.DataFrame], method: str, seed: int) -> dict[str, object]:
    counts = {name: int(len(frame)) for name, frame in split.items()}
    positives = {name: int(frame["label"].sum()) for name, frame in split.items()}
    positive_rates = {
        name: (positives[name] / counts[name] if counts[name] else 0.0)
        for name in split
    }
    return {
        "dataset": "TDC AMES",
        "task": "Binary mutagenicity prediction from molecular SMILES",
        "source": "Therapeutics Data Commons, tdc.single_pred.Tox(name='AMES')",
        "split_method": method,
        "seed": seed,
        "counts": counts,
        "positive_counts": positives,
        "positive_rates": positive_rates,
    }


def main() -> None:
    args = parse_args()
    fracs = validate_fracs([args.train_frac, args.valid_frac, args.test_frac])
    Tox = import_tdc_tox()

    data = Tox(name="AMES")
    split_method = args.split

    try:
        split = data.get_split(method=split_method, seed=args.seed, frac=fracs)
    except Exception:
        if split_method == "random" or args.no_random_fallback:
            raise
        print("Scaffold split failed, falling back to a random split.")
        split_method = "random"
        split = data.get_split(method=split_method, seed=args.seed, frac=fracs)

    normalized = {name: normalize_split(frame) for name, frame in split.items()}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in normalized.items():
        frame.to_csv(args.out_dir / f"{name}.csv", index=False)

    metadata = build_metadata(normalized, split_method, args.seed)
    with (args.out_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved AMES data to {args.out_dir}")
    for name, count in metadata["counts"].items():
        rate = metadata["positive_rates"][name]
        print(f"  {name}: {count} rows, positive rate {rate:.3f}")


if __name__ == "__main__":
    main()
