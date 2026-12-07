#!/usr/bin/env python3
"""Train a small PyTorch SMILES CNN on the AMES dataset.

The script follows a common supervised-learning workflow:

1. Read train/validation/test CSV files.
2. Convert SMILES strings into fixed-length numeric token sequences.
3. Train a PyTorch model on the training split.
4. Pick the best checkpoint using validation AUROC.
5. Report final metrics on the held-out test split.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model import SmilesCNN


PROJECT_DIR = Path(__file__).resolve().parent

# Special vocabulary tokens. Padding fills unused positions in short SMILES
# strings, and unknown handles characters not seen during training.
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


# ---------------------------------------------------------------------------
# 1. Command-line options
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Define the knobs a user can change without editing code."""
    parser = argparse.ArgumentParser(description="Train a SMILES CNN for AMES.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "data")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_DIR / "outputs")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-len", type=int, default=160)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--num-filters", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# 2. Reproducibility and device setup
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    """Make runs more repeatable by seeding the main random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 3. Data reading and SMILES tokenization
# ---------------------------------------------------------------------------


def load_split(data_dir: Path, name: str) -> pd.DataFrame:
    """Load one split CSV and keep only the columns used for training."""
    path = data_dir / f"{name}.csv"
    if not path.exists():
        raise SystemExit(
            f"Missing {path}. Download the dataset first:\n"
            "  python3 download_data.py"
        )

    frame = pd.read_csv(path)
    missing = {"smiles", "label"}.difference(frame.columns)
    if missing:
        raise SystemExit(f"{path} is missing required columns: {sorted(missing)}")

    frame = frame[["smiles", "label"]].dropna().copy()
    frame["smiles"] = frame["smiles"].astype(str)
    frame["label"] = frame["label"].astype(np.float32)
    return frame


def build_vocab(smiles_values: Iterable[str]) -> dict[str, int]:
    """Create a character-to-ID mapping from training SMILES only."""
    chars = sorted({char for smiles in smiles_values for char in smiles})
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    vocab.update({char: index + 2 for index, char in enumerate(chars)})
    return vocab


def encode_smiles(smiles: str, vocab: dict[str, int], max_len: int) -> np.ndarray:
    """Turn one SMILES string into a fixed-length array of integer token IDs."""
    encoded = np.zeros(max_len, dtype=np.int64)
    unk_id = vocab[UNK_TOKEN]

    # Truncate long SMILES and leave trailing zeros as padding for short SMILES.
    for index, char in enumerate(smiles[:max_len]):
        encoded[index] = vocab.get(char, unk_id)
    return encoded


class SmilesDataset(Dataset):
    """PyTorch Dataset wrapper around encoded SMILES and binary labels."""

    def __init__(self, frame: pd.DataFrame, vocab: dict[str, int], max_len: int) -> None:
        self.inputs = np.stack(
            [encode_smiles(smiles, vocab, max_len) for smiles in frame["smiles"]]
        )
        self.labels = frame["label"].to_numpy(dtype=np.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.inputs[index], dtype=torch.long),
            torch.tensor(self.labels[index], dtype=torch.float32),
        )


def make_loader(
    frame: pd.DataFrame,
    vocab: dict[str, int],
    max_len: int,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    """Create a DataLoader, which gives PyTorch batches during training."""
    dataset = SmilesDataset(frame, vocab, max_len)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def load_data_frames(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read all dataset splits in one place so main() stays easy to follow."""
    train_frame = load_split(data_dir, "train")
    valid_frame = load_split(data_dir, "valid")
    test_frame = load_split(data_dir, "test")
    return train_frame, valid_frame, test_frame


def build_data_loaders(
    train_frame: pd.DataFrame,
    valid_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    vocab: dict[str, int],
    args: argparse.Namespace,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build train/validation/test DataLoaders with consistent tokenization."""
    train_loader = make_loader(
        train_frame,
        vocab,
        args.max_len,
        args.batch_size,
        shuffle=True,
    )
    valid_loader = make_loader(
        valid_frame,
        vocab,
        args.max_len,
        args.batch_size,
        shuffle=False,
    )
    test_loader = make_loader(
        test_frame,
        vocab,
        args.max_len,
        args.batch_size,
        shuffle=False,
    )
    return train_loader, valid_loader, test_loader


# ---------------------------------------------------------------------------
# 4. Metrics
# ---------------------------------------------------------------------------


def binary_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Compute AUROC for binary labels without requiring scikit-learn.

    AUROC measures whether positive examples tend to receive higher scores than
    negative examples. A value near 0.5 is random; 1.0 is perfect ranking.
    """
    labels = labels.astype(np.int64)
    scores = scores.astype(np.float64)
    positives = labels == 1
    negatives = labels == 0
    n_pos = int(positives.sum())
    n_neg = int(negatives.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    # Rank scores while giving tied values the same average rank.
    order = np.argsort(scores)
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    rank = 1
    index = 0
    while index < len(scores):
        next_index = index + 1
        while next_index < len(scores) and sorted_scores[next_index] == sorted_scores[index]:
            next_index += 1
        avg_rank = (rank + rank + (next_index - index) - 1) / 2.0
        ranks[order[index:next_index]] = avg_rank
        rank += next_index - index
        index = next_index

    pos_rank_sum = ranks[positives].sum()
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """Run the model without training and return loss, accuracy, and AUROC."""
    model.eval()
    losses: list[float] = []
    all_labels: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    # no_grad disables gradient tracking, which saves memory during evaluation.
    with torch.no_grad():
        for token_ids, labels in loader:
            token_ids = token_ids.to(device)
            labels = labels.to(device)

            logits = model(token_ids)
            loss = criterion(logits, labels)
            probs = torch.sigmoid(logits)

            losses.append(float(loss.item()) * len(labels))
            all_labels.append(labels.detach().cpu().numpy())
            all_probs.append(probs.detach().cpu().numpy())

    labels_np = np.concatenate(all_labels)
    probs_np = np.concatenate(all_probs)
    preds_np = (probs_np >= 0.5).astype(np.float32)
    return {
        "loss": float(sum(losses) / len(labels_np)),
        "accuracy": float((preds_np == labels_np).mean()),
        "auroc": binary_auroc(labels_np, probs_np),
    }


def metric_is_better(current: dict[str, float], best: dict[str, float] | None) -> bool:
    """Decide whether the newest validation metrics should replace the best checkpoint."""
    if best is None:
        return True

    current_auc = current["auroc"]
    best_auc = best["auroc"]
    if not math.isnan(current_auc) and (math.isnan(best_auc) or current_auc > best_auc):
        return True
    if math.isnan(current_auc) and math.isnan(best_auc):
        return current["loss"] < best["loss"]
    return False


# ---------------------------------------------------------------------------
# 5. Model, loss, optimizer, and training loop
# ---------------------------------------------------------------------------


def build_model(args: argparse.Namespace, vocab: dict[str, int], device: torch.device) -> nn.Module:
    """Create the neural network and move it to CPU/GPU/MPS."""
    model = SmilesCNN(
        vocab_size=len(vocab),
        embed_dim=args.embed_dim,
        num_filters=args.num_filters,
        dropout=args.dropout,
    )
    return model.to(device)


def build_loss_and_optimizer(
    model: nn.Module,
    train_frame: pd.DataFrame,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[nn.Module, torch.optim.Optimizer, float]:
    """Create the loss function and optimizer used for learning.

    pos_weight helps if mutagenic and non-mutagenic classes are imbalanced.
    """
    pos_count = float(train_frame["label"].sum())
    neg_count = float(len(train_frame) - pos_count)
    pos_weight_value = neg_count / max(pos_count, 1.0)
    pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    return criterion, optimizer, pos_weight_value


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Run one full pass over the training data and update model weights."""
    model.train()
    total_loss = 0.0
    total_items = 0

    for token_ids, labels in loader:
        token_ids = token_ids.to(device)
        labels = labels.to(device)

        # Standard PyTorch training step:
        # clear old gradients, compute loss, backpropagate, update weights.
        optimizer.zero_grad(set_to_none=True)
        logits = model(token_ids)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * len(labels)
        total_items += len(labels)

    return total_loss / total_items


def train_and_save_best_checkpoint(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    checkpoint_path: Path,
    checkpoint_args: dict[str, object],
    vocab: dict[str, int],
    epochs: int,
    device: torch.device,
) -> tuple[dict[str, float], list[dict[str, object]]]:
    """Train for several epochs and save the checkpoint with best validation AUROC."""
    best_valid: dict[str, float] | None = None
    history: list[dict[str, object]] = []

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        valid_metrics = evaluate(model, valid_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "valid": valid_metrics})

        if metric_is_better(valid_metrics, best_valid):
            best_valid = valid_metrics
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "vocab": vocab,
                    "args": checkpoint_args,
                    "valid_metrics": valid_metrics,
                },
                checkpoint_path,
            )

        print(
            f"epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} | "
            f"valid_loss={valid_metrics['loss']:.4f} | "
            f"valid_acc={valid_metrics['accuracy']:.4f} | "
            f"valid_auroc={valid_metrics['auroc']:.4f}"
        )

    if best_valid is None:
        raise RuntimeError("Training did not run any epochs.")
    return best_valid, history


# ---------------------------------------------------------------------------
# 6. Saving outputs
# ---------------------------------------------------------------------------


def make_output_paths(out_dir: Path) -> tuple[Path, Path, Path]:
    """Create the output directory and return paths for saved artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "best_model.pt"
    vocab_path = out_dir / "vocab.json"
    metrics_path = out_dir / "metrics.json"
    return checkpoint_path, vocab_path, metrics_path


def make_serializable_args(args: argparse.Namespace) -> dict[str, object]:
    """Convert command-line arguments into values that JSON/PyTorch can save cleanly."""
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def save_json(path: Path, value: object) -> None:
    """Write a Python object as readable JSON."""
    with path.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2)


# ---------------------------------------------------------------------------
# 7. Main script
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    if args.max_len < 7:
        raise SystemExit("--max-len must be at least 7 for the largest CNN kernel.")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Step 1: load the data that download_data.py created.
    train_frame, valid_frame, test_frame = load_data_frames(args.data_dir)

    # Step 2: build the SMILES vocabulary from the training split only.
    # This avoids leaking validation/test information into preprocessing.
    vocab = build_vocab(train_frame["smiles"])
    train_loader, valid_loader, test_loader = build_data_loaders(
        train_frame,
        valid_frame,
        test_frame,
        vocab,
        args,
    )

    # Step 3: create the model and training objects.
    model = build_model(args, vocab, device)
    criterion, optimizer, pos_weight_value = build_loss_and_optimizer(
        model,
        train_frame,
        args,
        device,
    )

    # Step 4: prepare paths and save the vocabulary used by this run.
    checkpoint_path, vocab_path, metrics_path = make_output_paths(args.out_dir)
    checkpoint_args = make_serializable_args(args)
    save_json(vocab_path, vocab)

    print(f"Training on {device}")
    print(
        f"Rows: train={len(train_frame)}, valid={len(valid_frame)}, test={len(test_frame)}; "
        f"vocab={len(vocab)}; pos_weight={pos_weight_value:.3f}"
    )

    # Step 5: train and keep the best validation checkpoint.
    best_valid, history = train_and_save_best_checkpoint(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        criterion=criterion,
        optimizer=optimizer,
        checkpoint_path=checkpoint_path,
        checkpoint_args=checkpoint_args,
        vocab=vocab,
        epochs=args.epochs,
        device=device,
    )

    # Step 6: reload the best checkpoint before test evaluation.
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics = evaluate(model, test_loader, criterion, device)

    metrics = {
        "best_valid": best_valid,
        "test": test_metrics,
        "history": history,
    }
    save_json(metrics_path, metrics)

    print(
        "test | "
        f"loss={test_metrics['loss']:.4f} | "
        f"acc={test_metrics['accuracy']:.4f} | "
        f"auroc={test_metrics['auroc']:.4f}"
    )
    print(f"Saved best checkpoint to {checkpoint_path}")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
