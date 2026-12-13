"""Accuracy of a saved SST-2 global model on the verifier-only holdout: 300
balanced sentences from GLUE SST-2 validation that are not in the project's
data. Usage: python evaluate.py MODEL_PATH SOURCE_DIR"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hf"))
from common import load_weights, report, run  # noqa: E402


def main() -> None:
    model_path, source = Path(sys.argv[1]), Path(sys.argv[2])
    sys.path.insert(0, str(source))
    import pandas as pd
    import torch
    from model import load_model, load_tokenizer

    model = load_weights(load_model(), model_path)
    tokenizer = load_tokenizer()
    frame = pd.read_csv(HERE / "holdout.csv")
    correct = 0
    with torch.no_grad():
        for start in range(0, len(frame), 64):
            batch = frame.iloc[start : start + 64]
            inputs = tokenizer(list(batch["sentence"]), padding=True, truncation=True, max_length=128, return_tensors="pt")
            predicted = model(**inputs).logits.argmax(-1).numpy()
            correct += int((predicted == batch["label"].to_numpy()).sum())
    report("accuracy", "max", correct / len(frame), len(frame))


if __name__ == "__main__":
    run(main)
