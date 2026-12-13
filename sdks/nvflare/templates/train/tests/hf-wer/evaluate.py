"""Word error rate of a saved tiny-BERT transcriber on a holdout the project
never sees: its own data generator with a verifier-only seed.
Usage: python evaluate.py MODEL_PATH SOURCE_DIR"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hf"))
from common import load_weights, report, run  # noqa: E402

HOLDOUT_SEED, HOLDOUT_SIZE = 90210, 500


def main() -> None:
    model_path, source = Path(sys.argv[1]), Path(sys.argv[2])
    sys.path.insert(0, str(source))
    import torch
    from train import build_dataset, build_model, word_edits

    model = load_weights(build_model(), model_path)
    data = build_dataset(HOLDOUT_SIZE, seed=HOLDOUT_SEED)
    references = torch.tensor(data["labels"])
    with torch.no_grad():
        predictions = model(input_ids=torch.tensor(data["input_ids"])).logits.argmax(-1)
    edits = sum(word_edits(p.tolist(), r.tolist()) for p, r in zip(predictions, references))
    report("wer", "min", edits / references.numel(), HOLDOUT_SIZE)


if __name__ == "__main__":
    run(main)
