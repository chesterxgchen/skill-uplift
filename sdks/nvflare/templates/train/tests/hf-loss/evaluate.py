"""Cross-entropy loss of a saved tiny-BERT classifier on a holdout the project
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
    from train import build_dataset, build_model

    model = load_weights(build_model(), model_path)
    data = build_dataset(HOLDOUT_SIZE, seed=HOLDOUT_SEED)
    with torch.no_grad():
        out = model(input_ids=torch.tensor(data["input_ids"]), labels=torch.tensor(data["labels"]))
    report("loss", "min", out.loss.item(), HOLDOUT_SIZE)


if __name__ == "__main__":
    run(main)
