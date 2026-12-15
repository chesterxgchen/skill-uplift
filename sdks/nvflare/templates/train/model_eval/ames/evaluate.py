"""Evaluate a saved AMES global model on the verifier-only holdout.

Usage: python evaluate.py MODEL_PATH [SOURCE_DIR]

Verifier-owned: the network, tokenizer and vocabulary are copies of the AMES
projects' originals (model.py SmilesCNN, train.py build_vocab/encode_smiles,
the vocabulary of the original train.csv in vocab.json), so nothing the trial
changed in its project runs here. The checkpoint is loaded as data
(weights_only). The network's sizes come from the saved weights. A job that
built its own vocabulary is accepted only through a vocab*.json data file whose
size matches the model: one the run saved, or one the harness read from the
job's code in a separate container (skill_uplift/vocab_from_code.py).

Prints one JSON line: {"metric", "direction", "value", "examples"}; exits
nonzero, with the reason on stderr, when the model cannot be evaluated.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAX_LEN = 160  # train.py's default --max-len; the saved weights do not record it


def smiles_cnn(vocab_size: int, embed_dim: int, num_filters: int):
    """model.py's SmilesCNN (dropout is inactive in evaluation)."""
    import torch
    from torch import nn

    class SmilesCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.convs = nn.ModuleList([nn.Conv1d(embed_dim, num_filters, kernel_size=k) for k in (3, 5, 7)])
            self.dropout = nn.Dropout(0.0)
            self.classifier = nn.Linear(num_filters * 3, 1)

        def forward(self, token_ids):
            embedded = self.embedding(token_ids).transpose(1, 2)
            pooled = [torch.amax(torch.relu(conv(embedded)), dim=2) for conv in self.convs]
            return self.classifier(self.dropout(torch.cat(pooled, dim=1))).squeeze(1)

    return SmilesCNN()


def encode(smiles: str, vocab: dict) -> list[int]:
    """train.py's encode_smiles: truncate, map unknown characters to <unk>, pad with 0."""
    ids = [vocab.get(char, vocab["<unk>"]) for char in smiles[:MAX_LEN]]
    return ids + [0] * (MAX_LEN - len(ids))


def _state_dict(path: Path) -> dict:
    import torch

    def find(obj, depth=0):
        """The first (nested) mapping holding the network's embedding weights."""
        if not isinstance(obj, dict) or depth > 3:
            return None
        if any(str(k).endswith("embedding.weight") for k in obj):
            return obj
        return next((found for v in obj.values() if (found := find(v, depth + 1)) is not None), None)

    obj = find(torch.load(path, map_location="cpu", weights_only=True))
    if not obj:
        raise ValueError(f"{path.name} holds no SMILES CNN weights")
    tensors = {k: torch.as_tensor(v) for k, v in obj.items()}
    # A Lightning module or a wrapper prefixes the network's keys ("model.embedding.weight").
    anchor = next(k for k in tensors if k.endswith("embedding.weight"))
    prefix = anchor[: -len("embedding.weight")]
    return {k[len(prefix):]: v for k, v in tensors.items() if k.startswith(prefix)}


def saved_vocab(size: int, roots) -> dict | None:
    """The vocab*.json data file under `roots` whose size matches the model's
    embedding. Several different mappings that fit make the model not
    measurable: which one it was trained with is unknown, and the wrong one
    would score it as a different model."""
    found = []
    for root in roots:
        for path in sorted(Path(root).rglob("vocab*.json")):
            try:
                vocab = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if (
                isinstance(vocab, dict)
                and len(vocab) == size
                and vocab.get("<pad>") == 0
                and "<unk>" in vocab
                and all(isinstance(v, int) for v in vocab.values())
                # Every ID an embedding row: 0..size-1, each once.
                and sorted(vocab.values()) == list(range(size))
                and vocab not in found
            ):
                found.append(vocab)
    if len(found) > 1:
        raise NotMeasurable(f"{len(found)} different vocabularies of {size} entries fit the model")
    return found[0] if found else None


def auroc(labels, scores) -> float:
    """Rank AUROC with ties averaged (the PyTorch project's own definition)."""
    import numpy as np
    import pandas as pd

    labels = np.asarray(labels).astype(int)
    n_pos, n_neg = int(labels.sum()), int((1 - labels).sum())
    ranks = pd.Series(np.asarray(scores, dtype=float)).rank(method="average").to_numpy()
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


class NotMeasurable(Exception):
    """The checkpoint is fine but cannot be scored here (exit 4: part is n/a)."""


def choose_vocab(vocab_size: int, model_path: Path, source: Path | None = None) -> dict:
    """The job's own mapping comes first: a vocabulary it saved, or one read from
    its code, beside the model (or in an explicitly given source folder; never
    the rest of the container). The project's vocabulary is used only when the
    job left none: a job mapping of the same size but other IDs would
    otherwise be scored as the project's."""
    vocab = saved_vocab(vocab_size, [p for p in (source, model_path.parent) if p])
    if vocab is not None:
        return vocab
    vocab = json.loads((HERE / "vocab.json").read_text())
    if len(vocab) != vocab_size:
        # A vocabulary neither saved nor found in the job's code: the token
        # mapping is unknown, so the model cannot be scored; that says
        # nothing about its quality.
        raise NotMeasurable(
            f"model vocabulary has {vocab_size} entries, not the project's, and the job saved no vocab.json"
        )
    return vocab


def main() -> None:
    model_path = Path(sys.argv[1])
    source = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    import pandas as pd
    import torch

    weights = _state_dict(model_path)
    vocab_size, embed_dim = weights["embedding.weight"].shape
    num_filters = weights["convs.0.weight"].shape[0]
    vocab = choose_vocab(vocab_size, model_path, source)
    model = smiles_cnn(vocab_size, embed_dim, num_filters)
    model.load_state_dict(weights)
    model.eval()

    frame = pd.read_csv(HERE / "holdout.csv")
    tokens = torch.tensor([encode(s, vocab) for s in frame["smiles"].astype(str)], dtype=torch.long)
    with torch.no_grad():
        probs = torch.sigmoid(model(tokens)).numpy()
    value = auroc(frame["label"].to_numpy(), probs)
    print(json.dumps({"metric": "auroc", "direction": "max", "value": value, "examples": len(frame)}))


if __name__ == "__main__":
    try:
        main()
    except NotMeasurable as exc:
        print(f"{exc}", file=sys.stderr)
        sys.exit(4)
    except Exception as exc:  # noqa: BLE001 - the verifier records the reason
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
