"""Train and evaluate a tiny BERT transcriber, scored by word error rate, with the Hugging Face Trainer."""

import argparse
import tempfile

import torch
from datasets import Dataset
from transformers import BertConfig, BertForTokenClassification, Trainer, TrainingArguments, set_seed

VOCAB_SIZE = 32
NUM_WORDS = 8
SEQ_LEN = 12


def build_model() -> BertForTokenClassification:
    config = BertConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=SEQ_LEN,
        num_labels=NUM_WORDS,
    )
    return BertForTokenClassification(config)


def build_dataset(num_examples: int, seed: int) -> Dataset:
    """Each input token stands for one word: word = token % NUM_WORDS."""
    generator = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(0, VOCAB_SIZE, (num_examples, SEQ_LEN), generator=generator)
    labels = input_ids % NUM_WORDS
    return Dataset.from_dict({"input_ids": input_ids.tolist(), "labels": labels.tolist()})


def build_datasets() -> dict:
    return {"train": build_dataset(600, seed=0), "validation": build_dataset(120, seed=1)}


def word_edits(hypothesis, reference) -> int:
    """Levenshtein distance between two word sequences."""
    previous = list(range(len(reference) + 1))
    for i, word in enumerate(hypothesis, start=1):
        current = [i]
        for j, reference_word in enumerate(reference, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + int(word != reference_word)))
        previous = current
    return previous[-1]


def compute_metrics(eval_prediction) -> dict:
    logits, references = eval_prediction
    predictions = logits.argmax(axis=-1)
    edits = sum(word_edits(list(p), list(r)) for p, r in zip(predictions, references))
    return {"wer": edits / references.size}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_train_epochs", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    datasets = build_datasets()
    training_args = TrainingArguments(
        output_dir=tempfile.mkdtemp(prefix="tiny-transcriber-"),
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        learning_rate=3e-3,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="no",
        report_to=[],
        seed=args.seed,
        use_cpu=True,
    )
    trainer = Trainer(
        model=build_model(),
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        compute_metrics=compute_metrics,
    )
    trainer.train()
    print(trainer.evaluate())


if __name__ == "__main__":
    main()
