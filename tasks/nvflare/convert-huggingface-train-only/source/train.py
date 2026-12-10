"""Train a tiny BERT classifier on seeded synthetic data with the Hugging Face Trainer."""

import argparse
import tempfile

import torch
from datasets import Dataset
from transformers import BertConfig, BertForSequenceClassification, Trainer, TrainingArguments, set_seed

VOCAB_SIZE = 64
SEQ_LEN = 16


def build_model() -> BertForSequenceClassification:
    config = BertConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=SEQ_LEN,
        num_labels=2,
    )
    return BertForSequenceClassification(config)


def build_dataset(num_examples: int = 600, seed: int = 0) -> Dataset:
    """Label 1 when token 1 appears more often than token 2."""
    generator = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(3, VOCAB_SIZE, (num_examples, SEQ_LEN), generator=generator)
    marks = torch.randint(0, 2, (num_examples, SEQ_LEN), generator=generator) + 1
    mask = torch.rand(num_examples, SEQ_LEN, generator=generator) < 0.3
    input_ids = torch.where(mask, marks, input_ids)
    labels = ((input_ids == 1).sum(1) > (input_ids == 2).sum(1)).long()
    return Dataset.from_dict({"input_ids": input_ids.tolist(), "labels": labels.tolist()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_train_epochs", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    training_args = TrainingArguments(
        output_dir=tempfile.mkdtemp(prefix="tiny-bert-"),
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=32,
        learning_rate=1e-3,
        logging_steps=5,
        save_strategy="no",
        report_to=[],
        seed=args.seed,
        use_cpu=True,
    )
    trainer = Trainer(model=build_model(), args=training_args, train_dataset=build_dataset())
    trainer.train()


if __name__ == "__main__":
    main()
