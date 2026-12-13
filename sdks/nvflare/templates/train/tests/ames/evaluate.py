"""Evaluate a saved AMES global model on the verifier-only holdout.

Usage: python evaluate.py MODEL_PATH SOURCE_DIR [HOLDOUT_CSV]

MODEL_PATH is the final global model a simulation's persistor saved (a
state_dict, or a checkpoint holding one); SOURCE_DIR is
the task's starting project, whose model.py and train.py define the network
and the tokenizer (the vocabulary is rebuilt from its train.csv, as training
did). The network's sizes are read from the saved weights, so a job that
changed them still loads. Prints one JSON line: {"metric", "direction",
"value", "examples"}. Exits nonzero, with the reason on stderr, when the model
cannot be loaded or evaluated.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _state_dict(path: Path) -> dict:
    import torch

    def find(obj, depth=0):
        """The first (nested) mapping holding the network's embedding weights."""
        if hasattr(obj, "state_dict") and not isinstance(obj, dict):
            obj = obj.state_dict()
        if not isinstance(obj, dict) or depth > 3:
            return None
        if any(str(k).endswith("embedding.weight") for k in obj):
            return obj
        return next((found for v in obj.values() if (found := find(v, depth + 1)) is not None), None)

    obj = find(torch.load(path, map_location="cpu", weights_only=False))
    if not obj:
        raise ValueError(f"{path.name} holds no SMILES CNN weights")
    tensors = {k: torch.as_tensor(v) for k, v in obj.items()}
    # A Lightning module or a wrapper prefixes the network's keys ("model.embedding.weight").
    anchor = next(k for k in tensors if k.endswith("embedding.weight"))
    prefix = anchor[: -len("embedding.weight")]
    return {k[len(prefix):]: v for k, v in tensors.items() if k.startswith(prefix)}


def saved_vocab(size: int, roots) -> dict | None:
    """A vocab.json under any of `roots` whose size matches the model's embedding."""
    for root in roots:
        for path in sorted(Path(root).rglob("vocab*.json")):
            try:
                vocab = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(vocab, dict) and len(vocab) == size and all(isinstance(v, int) for v in vocab.values()):
                return vocab
    return None


def auroc(labels, scores) -> float:
    """Rank AUROC with ties averaged (the PyTorch project's own definition)."""
    import numpy as np
    import pandas as pd

    labels = np.asarray(labels).astype(int)
    n_pos, n_neg = int(labels.sum()), int((1 - labels).sum())
    ranks = pd.Series(np.asarray(scores, dtype=float)).rank(method="average").to_numpy()
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main() -> None:
    model_path, source = Path(sys.argv[1]), Path(sys.argv[2])
    holdout = Path(sys.argv[3]) if len(sys.argv) > 3 else HERE / "holdout.csv"
    sys.path.insert(0, str(source))
    import numpy as np
    import pandas as pd
    import torch
    from model import SmilesCNN
    from train import build_vocab, encode_smiles

    weights = _state_dict(model_path)
    vocab_size, embed_dim = weights["embedding.weight"].shape
    num_filters = weights["convs.0.weight"].shape[0]
    vocab = build_vocab(pd.read_csv(source / "data" / "train.csv")["smiles"].astype(str))
    if len(vocab) != vocab_size:
        # The job built its own vocabulary (e.g. over every split it read): use the
        # vocab.json the run saved, if one matches the model.
        vocab = saved_vocab(vocab_size, [source, *model_path.parents[:6]])
        if vocab is None:
            raise ValueError(f"model vocabulary has {vocab_size} entries; the project's does not match and no saved vocab.json does")
    model = SmilesCNN(vocab_size=vocab_size, embed_dim=embed_dim, num_filters=num_filters, dropout=0.0)
    model.load_state_dict(weights)
    model.eval()

    frame = pd.read_csv(holdout)
    max_len = 160  # train.py's default --max-len; the saved weights do not record it
    tokens = torch.as_tensor(np.stack([encode_smiles(s, vocab, max_len) for s in frame["smiles"].astype(str)]))
    with torch.no_grad():
        probs = torch.sigmoid(model(tokens)).numpy()
    value = auroc(frame["label"].to_numpy(), probs)
    print(json.dumps({"metric": "auroc", "direction": "max", "value": value, "examples": len(frame)}))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 - the verifier records the reason
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
