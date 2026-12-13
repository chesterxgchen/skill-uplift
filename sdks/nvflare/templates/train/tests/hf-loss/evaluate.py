"""Cross-entropy loss of a saved tiny-BERT classifier on a holdout the project
never sees: its own data generator with a verifier-only seed.
Usage: python evaluate.py MODEL_PATH [SOURCE_DIR]"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hf"))
from common import load_weights, report, run  # noqa: E402

HOLDOUT_SEED, HOLDOUT_SIZE = 90210, 500


# Copies of the project's train.py (convert-huggingface-loss-only), so no trial code runs.
VOCAB_SIZE, SEQ_LEN = 64, 16


def build_model():
    from transformers import BertConfig, BertForSequenceClassification

    return BertForSequenceClassification(BertConfig(
        vocab_size=VOCAB_SIZE, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=64, max_position_embeddings=SEQ_LEN, num_labels=2,
    ))


def build_dataset(num_examples: int, seed: int) -> dict:
    """Label 1 when token 1 appears more often than token 2."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(3, VOCAB_SIZE, (num_examples, SEQ_LEN), generator=generator)
    marks = torch.randint(0, 2, (num_examples, SEQ_LEN), generator=generator) + 1
    mask = torch.rand(num_examples, SEQ_LEN, generator=generator) < 0.3
    input_ids = torch.where(mask, marks, input_ids)
    labels = ((input_ids == 1).sum(1) > (input_ids == 2).sum(1)).long()
    return {"input_ids": input_ids.tolist(), "labels": labels.tolist()}


def main() -> None:
    model_path = Path(sys.argv[1])
    import torch

    model = load_weights(build_model(), model_path)
    data = build_dataset(HOLDOUT_SIZE, seed=HOLDOUT_SEED)
    with torch.no_grad():
        out = model(input_ids=torch.tensor(data["input_ids"]), labels=torch.tensor(data["labels"]))
    report("loss", "min", out.loss.item(), HOLDOUT_SIZE)


if __name__ == "__main__":
    run(main)
