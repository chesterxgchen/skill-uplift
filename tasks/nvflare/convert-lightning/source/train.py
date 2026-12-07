#!/usr/bin/env python3
"""Train the AMES SMILES CNN with PyTorch Lightning.

A pure PyTorch Lightning rewrite of ``../ames/train.py``. Same model
(``model.py``), tokenization, loss, and optimizer; metrics use ``torchmetrics``
(the idiomatic Lightning pattern). Produces the same artifacts
(``vocab.json``, ``metrics.json``, ``best_model.pt``).

1. Read train/validation/test CSV files.
2. Convert SMILES strings into fixed-length numeric token sequences.
3. Train with a Lightning ``Trainer``.
4. Pick the best checkpoint using validation AUROC (``ModelCheckpoint``).
5. Report final metrics on the held-out test split.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader, Dataset
from torchmetrics.classification import BinaryAUROC, BinaryAccuracy

from model import SmilesCNN

PROJECT_DIR = Path(__file__).resolve().parent

# Special vocabulary tokens. Padding fills unused positions in short SMILES
# strings; unknown handles characters not seen during training.
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


# ---------------------------------------------------------------------------
# 1. CLI options (same knobs as ../ames/train.py)
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a SMILES CNN for AMES with Lightning.")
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
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# 2. Data reading and SMILES tokenization (identical to ../ames/train.py)
# ---------------------------------------------------------------------------


def load_split(data_dir: Path, name: str) -> pd.DataFrame:
    path = data_dir / f"{name}.csv"
    if not path.exists():
        raise SystemExit(
            f"Missing {path}. Download the dataset first:\n  python3 download_data.py"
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
    chars = sorted({char for smiles in smiles_values for char in smiles})
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    vocab.update({char: index + 2 for index, char in enumerate(chars)})
    return vocab


def encode_smiles(smiles: str, vocab: dict[str, int], max_len: int) -> np.ndarray:
    encoded = np.zeros(max_len, dtype=np.int64)
    unk_id = vocab[UNK_TOKEN]
    for index, char in enumerate(smiles[:max_len]):
        encoded[index] = vocab.get(char, unk_id)
    return encoded


class SmilesDataset(Dataset):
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


class SmilesDataModule(pl.LightningDataModule):
    """Owns the AMES splits and the SMILES vocabulary built from the train split."""

    def __init__(self, data_dir: Path, max_len: int, batch_size: int, num_workers: int) -> None:
        super().__init__()
        self.data_dir = Path(data_dir)
        self.max_len = max_len
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.vocab: dict[str, int] = {}
        self.pos_weight: float = 1.0
        self._train: Optional[SmilesDataset] = None
        self._valid: Optional[SmilesDataset] = None
        self._test: Optional[SmilesDataset] = None
        self._ready = False

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def setup(self, stage: Optional[str] = None) -> None:
        if self._ready:  # idempotent: train.py calls setup() before the Trainer does
            return
        train_frame = load_split(self.data_dir, "train")
        valid_frame = load_split(self.data_dir, "valid")
        test_frame = load_split(self.data_dir, "test")
        # Build vocab from the training split only (no val/test leakage).
        self.vocab = build_vocab(train_frame["smiles"])
        # pos_weight balances mutagenic vs non-mutagenic classes (neg / pos).
        pos_count = float(train_frame["label"].sum())
        neg_count = float(len(train_frame) - pos_count)
        self.pos_weight = neg_count / max(pos_count, 1.0)
        self._train = SmilesDataset(train_frame, self.vocab, self.max_len)
        self._valid = SmilesDataset(valid_frame, self.vocab, self.max_len)
        self._test = SmilesDataset(test_frame, self.vocab, self.max_len)
        self._ready = True

    def train_dataloader(self) -> DataLoader:
        return DataLoader(self._train, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers)

    def val_dataloader(self) -> DataLoader:
        return DataLoader(self._valid, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)

    def test_dataloader(self) -> DataLoader:
        return DataLoader(self._test, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)


# ---------------------------------------------------------------------------
# 3. LightningModule (torchmetrics for accuracy + AUROC; pos-weighted BCE)
# ---------------------------------------------------------------------------


class LitSmilesCNN(pl.LightningModule):
    def __init__(self, vocab_size, embed_dim, num_filters, dropout, lr, weight_decay, pos_weight):
        super().__init__()
        self.save_hyperparameters()
        self.model = SmilesCNN(vocab_size, embed_dim, num_filters, dropout)
        self.register_buffer("pos_weight", torch.tensor([pos_weight], dtype=torch.float32))
        # Separate metric instances per stage so their internal state never mixes.
        self.val_acc = BinaryAccuracy()
        self.val_auroc = BinaryAUROC()
        self.test_acc = BinaryAccuracy()
        self.test_auroc = BinaryAUROC()
        # Per-epoch validation metrics, recorded for metrics.json parity.
        self.history: list[dict[str, object]] = []

    def forward(self, token_ids):
        return self.model(token_ids)

    def _loss(self, logits, labels):
        return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=self.pos_weight)

    def training_step(self, batch, _):
        token_ids, labels = batch
        loss = self._loss(self(token_ids), labels)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=labels.size(0))
        return loss

    def evaluate(self, batch, stage):
        """Shared validation/test step (mirrors the Lightning CIFAR10 baseline).

        torchmetrics objects accumulate across the epoch; Lightning computes and
        resets them when logged. ``BinaryAUROC``/``BinaryAccuracy`` accept logits
        directly (they apply sigmoid internally).
        """
        token_ids, labels = batch
        logits = self(token_ids)
        loss = self._loss(logits, labels)
        acc = getattr(self, f"{stage}_acc")
        auroc = getattr(self, f"{stage}_auroc")
        acc.update(logits, labels.int())
        auroc.update(logits, labels.int())
        self.log(f"{stage}_loss", loss, prog_bar=True, batch_size=labels.size(0))
        self.log(f"{stage}_acc", acc, prog_bar=True)
        self.log(f"{stage}_auroc", auroc, prog_bar=True)

    def validation_step(self, batch, _):
        self.evaluate(batch, "val")

    def test_step(self, batch, _):
        self.evaluate(batch, "test")

    def on_train_epoch_end(self):
        # After the epoch's validation loop, train_loss and val_* are in
        # callback_metrics. Record one history entry per trained epoch.
        cm = self.trainer.callback_metrics
        if "val_auroc" not in cm:
            return
        self.history.append(
            {
                "epoch": int(self.current_epoch) + 1,
                "train_loss": float(cm["train_loss"]) if "train_loss" in cm else None,
                "valid": {
                    "loss": float(cm["val_loss"]),
                    "accuracy": float(cm["val_acc"]),
                    "auroc": float(cm["val_auroc"]),
                },
            }
        )

    def configure_optimizers(self):
        return torch.optim.AdamW(
            self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay
        )


# ---------------------------------------------------------------------------
# 4. Best-checkpoint bookkeeping and JSON output
# ---------------------------------------------------------------------------


def metric_is_better(current: dict[str, float], best: dict[str, float] | None) -> bool:
    if best is None:
        return True
    current_auc, best_auc = current["auroc"], best["auroc"]
    if not math.isnan(current_auc) and (math.isnan(best_auc) or current_auc > best_auc):
        return True
    if math.isnan(current_auc) and math.isnan(best_auc):
        return current["loss"] < best["loss"]
    return False


def best_valid_from_history(history: list[dict[str, object]]) -> dict[str, float]:
    best: dict[str, float] | None = None
    for entry in history:
        if metric_is_better(entry["valid"], best):  # type: ignore[index]
            best = entry["valid"]  # type: ignore[index]
    if best is None:
        raise RuntimeError("Training did not run any epochs.")
    return best


def save_json(path: Path, value: object) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2)


def make_serializable_args(args: argparse.Namespace) -> dict[str, object]:
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    if args.max_len < 7:
        raise SystemExit("--max-len must be at least 7 for the largest CNN kernel.")

    pl.seed_everything(args.seed, workers=True)

    datamodule = SmilesDataModule(args.data_dir, args.max_len, args.batch_size, args.num_workers)
    datamodule.setup("fit")  # build vocab / pos_weight before constructing the model

    model = LitSmilesCNN(
        vocab_size=datamodule.vocab_size,
        embed_dim=args.embed_dim,
        num_filters=args.num_filters,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        pos_weight=datamodule.pos_weight,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "vocab.json", datamodule.vocab)
    print(f"Vocab={datamodule.vocab_size}; pos_weight={datamodule.pos_weight:.3f}")

    checkpoint_cb = ModelCheckpoint(
        dirpath=out_dir, filename="best_model", monitor="val_auroc", mode="max", save_top_k=1
    )
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        callbacks=[checkpoint_cb],
        logger=CSVLogger(save_dir=str(out_dir), name="lightning_logs"),
        num_sanity_val_steps=0,  # match ../ames: validate only after each train epoch
        log_every_n_steps=10,
    )

    trainer.fit(model, datamodule=datamodule)
    test_result = trainer.test(model, datamodule=datamodule, ckpt_path="best")[0]
    test_metrics = {
        "loss": test_result["test_loss"],
        "accuracy": test_result["test_acc"],
        "auroc": test_result["test_auroc"],
    }

    best_valid = best_valid_from_history(model.history)
    save_json(
        out_dir / "metrics.json",
        {"best_valid": best_valid, "test": test_metrics, "history": model.history},
    )

    # Plain-PyTorch-style checkpoint for parity with ../ames (the Lightning
    # .ckpt from ModelCheckpoint is also kept).
    best = LitSmilesCNN.load_from_checkpoint(checkpoint_cb.best_model_path)
    torch.save(
        {
            "model_state": best.model.state_dict(),
            "vocab": datamodule.vocab,
            "args": make_serializable_args(args),
            "valid_metrics": best_valid,
        },
        out_dir / "best_model.pt",
    )

    print(
        f"test | loss={test_metrics['loss']:.4f} | "
        f"acc={test_metrics['accuracy']:.4f} | auroc={test_metrics['auroc']:.4f}"
    )
    print(f"Saved best checkpoint, best_model.pt, and metrics.json to {out_dir}")


if __name__ == "__main__":
    main()
