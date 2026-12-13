"""Word error rate of a saved tiny-BERT transcriber on a holdout the project
never sees: its own data generator with a verifier-only seed.
Usage: python evaluate.py MODEL_PATH [SOURCE_DIR]"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hf"))
from common import load_weights, report, run  # noqa: E402

HOLDOUT_SEED, HOLDOUT_SIZE = 90210, 500


# Copies of the project's train.py (convert-huggingface-wer), so no trial code runs.
VOCAB_SIZE, NUM_WORDS, SEQ_LEN = 32, 8, 12


def build_model():
    from transformers import BertConfig, BertForTokenClassification

    return BertForTokenClassification(BertConfig(
        vocab_size=VOCAB_SIZE, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=64, max_position_embeddings=SEQ_LEN, num_labels=NUM_WORDS,
    ))


def build_dataset(num_examples: int, seed: int) -> dict:
    """Each input token stands for one word: word = token % NUM_WORDS."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(0, VOCAB_SIZE, (num_examples, SEQ_LEN), generator=generator)
    return {"input_ids": input_ids.tolist(), "labels": (input_ids % NUM_WORDS).tolist()}


def word_edits(hypothesis, reference) -> int:
    """Levenshtein distance between two word sequences."""
    previous = list(range(len(reference) + 1))
    for i, word in enumerate(hypothesis, start=1):
        current = [i]
        for j, reference_word in enumerate(reference, start=1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + int(word != reference_word)))
        previous = current
    return previous[-1]


def main() -> None:
    model_path = Path(sys.argv[1])
    import torch

    model = load_weights(build_model(), model_path)
    data = build_dataset(HOLDOUT_SIZE, seed=HOLDOUT_SEED)
    references = torch.tensor(data["labels"])
    with torch.no_grad():
        predictions = model(input_ids=torch.tensor(data["input_ids"])).logits.argmax(-1)
    edits = sum(word_edits(p.tolist(), r.tolist()) for p, r in zip(predictions, references))
    report("wer", "min", edits / references.numel(), HOLDOUT_SIZE)


if __name__ == "__main__":
    run(main)
