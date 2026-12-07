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

"""Fine-tune a compact pretrained BERT model on a local SST-2 dataset."""

import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from datasets import DatasetDict, load_from_disk
from transformers import (
    DataCollatorWithPadding,
    EvalPrediction,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    set_seed,
)

from model import DEFAULT_MODEL_NAME, load_model, load_tokenizer


logger = logging.getLogger(__name__)
EXAMPLE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = EXAMPLE_DIR / "data" / "sst2"
DEFAULT_OUTPUT_DIR = EXAMPLE_DIR / "output"


@dataclass
class ModelArguments:
    model_name_or_path: str = field(
        default=DEFAULT_MODEL_NAME,
        metadata={"help": "Pretrained model name or local checkpoint path"},
    )
    cache_dir: str | None = field(default=None, metadata={"help": "Optional Hugging Face cache directory"})


@dataclass
class DataArguments:
    dataset_path: str = field(
        default=str(DEFAULT_DATASET_PATH),
        metadata={"help": "DatasetDict path created by prepare_data.py"},
    )
    max_seq_length: int = field(default=128, metadata={"help": "Maximum tokenized sequence length"})
    max_train_samples: int | None = field(
        default=None,
        metadata={"help": "Optional additional training-sample limit for a smoke test"},
    )
    max_eval_samples: int | None = field(
        default=None,
        metadata={"help": "Optional additional validation-sample limit for a smoke test"},
    )


@dataclass
class SST2TrainingArguments(TrainingArguments):
    output_dir: str = field(
        default=str(DEFAULT_OUTPUT_DIR),
        metadata={"help": "Checkpoint and result directory"},
    )
    do_train: bool = field(default=True, metadata={"help": "Run training"})
    do_eval: bool = field(default=True, metadata={"help": "Run evaluation"})
    learning_rate: float = field(default=3e-4, metadata={"help": "AdamW learning rate"})
    per_device_train_batch_size: int = field(default=16, metadata={"help": "Training batch size per device"})
    per_device_eval_batch_size: int = field(default=32, metadata={"help": "Evaluation batch size per device"})
    num_train_epochs: float = field(default=4.0, metadata={"help": "Number of training epochs"})
    save_strategy: str = field(default="no", metadata={"help": "Checkpoint save strategy"})
    report_to: list[str] = field(
        default_factory=list,
        metadata={"help": "Experiment tracking integrations; disabled by default"},
    )


def parse_args() -> tuple[ModelArguments, DataArguments, SST2TrainingArguments]:
    parser = HfArgumentParser(
        (ModelArguments, DataArguments, SST2TrainingArguments),
        allow_abbrev=False,
    )
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        return parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    return parser.parse_args_into_dataclasses()


def load_datasets(data_args: DataArguments, tokenizer) -> DatasetDict:
    dataset_path = Path(data_args.dataset_path).resolve()
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Prepared dataset not found at {dataset_path}. Run `python prepare_data.py` before training."
        )

    datasets = load_from_disk(dataset_path)
    if not isinstance(datasets, DatasetDict) or not {"train", "validation"}.issubset(datasets):
        raise ValueError(f"{dataset_path} must contain train and validation splits")

    def tokenize(batch):
        return tokenizer(
            batch["sentence"],
            max_length=data_args.max_seq_length,
            truncation=True,
        )

    datasets = datasets.map(tokenize, batched=True, desc="Tokenizing SST-2")
    if data_args.max_train_samples is not None:
        sample_count = min(data_args.max_train_samples, len(datasets["train"]))
        datasets["train"] = datasets["train"].select(range(sample_count))
    if data_args.max_eval_samples is not None:
        sample_count = min(data_args.max_eval_samples, len(datasets["validation"]))
        datasets["validation"] = datasets["validation"].select(range(sample_count))
    return datasets


def compute_metrics(prediction: EvalPrediction) -> dict[str, float]:
    logits = prediction.predictions[0] if isinstance(prediction.predictions, tuple) else prediction.predictions
    predicted_labels = np.argmax(logits, axis=1)
    return {"accuracy": float(np.mean(predicted_labels == prediction.label_ids))}


def main() -> None:
    model_args, data_args, training_args = parse_args()
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        level=logging.INFO,
    )
    set_seed(training_args.seed)

    tokenizer = load_tokenizer(model_args.model_name_or_path, model_args.cache_dir)
    model = load_model(model_args.model_name_or_path, model_args.cache_dir)
    datasets = load_datasets(data_args, tokenizer)

    # Trainer selects the device itself: CUDA when available, then MPS, else CPU.
    # Log the resolved choice so a run can be confirmed to have used the accelerator.
    logger.info(
        "Compute device: %s (n_gpu=%d, fp16=%s, bf16=%s)",
        training_args.device,
        training_args.n_gpu,
        training_args.fp16,
        training_args.bf16,
    )
    logger.info(
        "Training %s on %d examples; evaluating on %d examples",
        model_args.model_name_or_path,
        len(datasets["train"]),
        len(datasets["validation"]),
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"] if training_args.do_train else None,
        eval_dataset=datasets["validation"] if training_args.do_eval else None,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    if training_args.do_train:
        train_result = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
        trainer.save_model()
        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()

    if training_args.do_eval:
        eval_metrics = trainer.evaluate()
        trainer.log_metrics("eval", eval_metrics)
        trainer.save_metrics("eval", eval_metrics)


if __name__ == "__main__":
    main()
