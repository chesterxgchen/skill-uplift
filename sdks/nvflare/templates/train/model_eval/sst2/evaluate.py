"""Accuracy of a saved SST-2 global model on the verifier-only holdout: 300
balanced sentences from GLUE SST-2 validation that are not in the project's
data. Usage: python evaluate.py MODEL_PATH [SOURCE_DIR]

The model and tokenizer are built here as the project's model.py builds them
(google/bert_uncased_L-2_H-128_A-2, two labels), not imported from the trial."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hf"))
from common import Unavailable, load_weights, report, run  # noqa: E402


def main() -> None:
    model_path = Path(sys.argv[1])
    import pandas as pd
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    name = "google/bert_uncased_L-2_H-128_A-2"  # model.py's DEFAULT_MODEL_NAME
    try:  # the base model's config, initial weights and tokenizer come from the Hub
        config = AutoConfig.from_pretrained(
            name, num_labels=2, label2id={"negative": 0, "positive": 1}, id2label={0: "negative", 1: "positive"}
        )
        base = AutoModelForSequenceClassification.from_pretrained(name, config=config)
        tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True)
    except Exception as exc:  # noqa: BLE001 - network or Hub failure, not the model's fault
        raise Unavailable(f"could not load {name} from the Hugging Face Hub: {exc}") from exc
    model = load_weights(base, model_path)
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
