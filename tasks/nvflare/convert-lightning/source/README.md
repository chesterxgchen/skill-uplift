# AMES mutagenicity — PyTorch Lightning version

A **pure PyTorch Lightning** rewrite of the plain-PyTorch training job in
`../ames`. It trains the same character-level SMILES CNN to predict binary AMES
mutagenicity, on the same train/valid/test splits, and produces the same
artifacts. This is *not* a federated-learning / NVFLARE job.

## What is the same as `../ames`

- **Model** — `model.py` (`SmilesCNN`) is unchanged.
- **Tokenization & vocab** — char-level vocab built from the training split only
  (`<pad>`=0, `<unk>`=1), fixed `--max-len` encoding (truncate + zero-pad).
- **Loss** — pos-weighted `BCEWithLogitsLoss` (`pos_weight = neg/pos` from train).
- **Optimizer** — `AdamW(lr, weight_decay)`.
- **Metrics** — loss, accuracy, and a scikit-learn-free AUROC (identical function).
- **Checkpoint selection** — best validation AUROC.
- **Outputs** — `outputs/vocab.json`, `outputs/metrics.json`, `outputs/best_model.pt`
  (same dict structure: `model_state`, `vocab`, `args`, `valid_metrics`).
- **CLI flags** — same names/defaults (`--epochs`, `--batch-size`, `--lr`,
  `--weight-decay`, `--max-len`, `--embed-dim`, `--num-filters`, `--dropout`,
  `--seed`).

## What changed (Lightning-specific)

Same file layout as `../ames` (`model.py`, `download_data.py`, `train.py`). Only
`train.py` was rewritten:

- `train.py` now defines a `SmilesDataModule(LightningDataModule)` and a
  `LitSmilesCNN(LightningModule)`, and drives a Lightning `Trainer` with
  `ModelCheckpoint(monitor="valid_auroc", mode="max")`.
- Validation runs once per epoch (`num_sanity_val_steps=0`) to match the original
  loop order.
- Device selection is automatic: the Lightning accelerator is `gpu` when CUDA is
  available, otherwise `cpu`.
- A Lightning `.ckpt` is also written alongside `best_model.pt`.
- `model.py` and `download_data.py` are copied from `../ames` unchanged.

## Get the data

```bash
python3 -m pip install -r requirements-download.txt
python3 download_data.py          # writes data/train.csv, valid.csv, test.csv
```

(The CSV splits are also already present in `data/`, copied from `../ames/data`.)

## Install and train

```bash
python3 -m pip install -r requirements-train.txt
python3 train.py                  # 20 epochs, defaults
python3 train.py --epochs 1       # quick smoke test
```
