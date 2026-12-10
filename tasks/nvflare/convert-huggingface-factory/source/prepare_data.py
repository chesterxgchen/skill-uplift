#!/usr/bin/env python
# Copyright 2020 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Download a deterministic, balanced SST-2 subset for local training."""

import argparse
from pathlib import Path

from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset, load_from_disk


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "data" / "sst2"
DEFAULT_TRAIN_SAMPLES = 1200
DEFAULT_VALIDATION_SAMPLES = 300
DEFAULT_SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Destination directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--train-samples",
        type=int,
        default=DEFAULT_TRAIN_SAMPLES,
        help=f"Number of balanced training examples (default: {DEFAULT_TRAIN_SAMPLES})",
    )
    parser.add_argument(
        "--validation-samples",
        type=int,
        default=DEFAULT_VALIDATION_SAMPLES,
        help=f"Number of balanced validation examples (default: {DEFAULT_VALIDATION_SAMPLES})",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"Sampling seed (default: {DEFAULT_SEED})")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional Hugging Face cache directory")
    return parser.parse_args()


def _validate_sample_count(name: str, value: int) -> None:
    if value < 2:
        raise ValueError(f"{name} must be at least 2, got {value}")


def _balanced_subset(dataset: Dataset, sample_count: int, seed: int) -> Dataset:
    """Select a deterministic label-balanced subset."""
    labels = sorted(dataset.unique("label"))
    per_label, remainder = divmod(sample_count, len(labels))
    selected = []

    for index, label in enumerate(labels):
        label_count = per_label + (1 if index < remainder else 0)
        candidates = dataset.filter(lambda value: value == label, input_columns="label")
        if label_count > len(candidates):
            raise ValueError(
                f"Requested {label_count} examples for label {label}, but the dataset contains only {len(candidates)}"
            )
        selected.append(candidates.shuffle(seed=seed + index).select(range(label_count)))

    return concatenate_datasets(selected).shuffle(seed=seed)


def is_prepared(output_dir: Path, train_samples: int, validation_samples: int) -> bool:
    if not (output_dir / "dataset_dict.json").is_file():
        return False

    try:
        dataset = load_from_disk(output_dir)
    except (FileNotFoundError, OSError, ValueError):
        return False

    return (
        isinstance(dataset, DatasetDict)
        and set(dataset) == {"train", "validation"}
        and len(dataset["train"]) == train_samples
        and len(dataset["validation"]) == validation_samples
    )


def prepare_sst2(
    output_dir: Path,
    train_samples: int = DEFAULT_TRAIN_SAMPLES,
    validation_samples: int = DEFAULT_VALIDATION_SAMPLES,
    seed: int = DEFAULT_SEED,
    cache_dir: Path | None = None,
) -> DatasetDict:
    """Prepare a balanced SST-2 subset at ``output_dir``."""
    _validate_sample_count("train_samples", train_samples)
    _validate_sample_count("validation_samples", validation_samples)
    output_dir = output_dir.resolve()

    if is_prepared(output_dir, train_samples, validation_samples):
        print(f"SST-2 is already prepared at {output_dir}")
        return load_from_disk(output_dir)

    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(
            f"{output_dir} contains a different or incomplete dataset. "
            "Remove that directory or choose another --output-dir."
        )

    source = load_dataset(
        "nyu-mll/glue",
        "sst2",
        cache_dir=str(cache_dir.resolve()) if cache_dir else None,
    )
    prepared = DatasetDict(
        {
            "train": _balanced_subset(source["train"], train_samples, seed),
            "validation": _balanced_subset(source["validation"], validation_samples, seed + 1000),
        }
    )
    prepared.save_to_disk(output_dir)

    print(f"Prepared SST-2 at {output_dir}")
    for split, split_dataset in prepared.items():
        counts = {label: split_dataset["label"].count(label) for label in sorted(split_dataset.unique("label"))}
        print(f"  {split}: {len(split_dataset)} examples, labels={counts}")
    return prepared


def main() -> None:
    args = parse_args()
    prepare_sst2(
        output_dir=args.output_dir,
        train_samples=args.train_samples,
        validation_samples=args.validation_samples,
        seed=args.seed,
        cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()
