# AMES Mutagenicity Prediction

This is a small first drug-discovery machine learning project using the public
AMES dataset from Therapeutics Data Commons. The task is binary classification:
given a molecule represented as a SMILES string, predict whether it is likely to
be mutagenic.

Mutagenicity is relevant in early drug discovery because molecules that damage
DNA or increase mutation risk can become safety liabilities. This project is not
a replacement for wet-lab testing or regulatory toxicology. It is a practical
starter workflow for learning how molecular data is downloaded, split, encoded,
trained on, and evaluated with PyTorch.

## Problem

Input:

- A molecular SMILES string, for example a text representation of atoms, bonds,
  rings, and branches.

Output:

- `0`: predicted non-mutagenic
- `1`: predicted mutagenic

Learning setup:

- Supervised binary classification.
- The model learns from labeled molecules in `train.csv`.
- Validation data is used to choose the best checkpoint.
- Test data is held out until final evaluation.

## Data

`download_data.py` uses `tdc.single_pred.Tox(name="AMES")` from Therapeutics
Data Commons and writes normalized CSV files:

- `data/train.csv`
- `data/valid.csv`
- `data/test.csv`
- `data/metadata.json`

Each CSV contains:

- `smiles`: molecular structure as a SMILES string
- `label`: binary AMES mutagenicity label
- `Drug_ID`: included when provided by TDC

The default split is `scaffold`, which tries to separate molecules by chemical
scaffold. This is usually a stricter and more realistic test than a random
split, because molecules with very similar structures are less likely to appear
in both training and test sets. If scaffold splitting fails in the local TDC
environment, the downloader falls back to a random split and records the actual
split method in `metadata.json`.

## Model

The model is a lightweight PyTorch character-level CNN over SMILES strings:

1. Build a character vocabulary from the training SMILES.
2. Convert each SMILES string into a fixed-length sequence of character IDs.
3. Embed character IDs into dense vectors.
4. Apply 1D convolution filters with kernel sizes `3`, `5`, and `7`.
5. Max-pool the convolution outputs across the sequence.
6. Use a linear classifier to produce one binary logit.

The model definition lives in `model.py`. Training, evaluation, checkpointing,
and metrics live in `train.py`.

This is intentionally simple. It does not use RDKit descriptors, molecular
fingerprints, graph neural networks, pretrained chemical language models, or 3D
conformer information. That makes it a good first baseline before moving to a
more chemically informed model.

## Assumptions

- SMILES strings contain enough signal for a starter mutagenicity classifier.
- A character-level model can learn useful local SMILES patterns, but it does not
  explicitly understand molecular graphs.
- Labels are treated as binary and directly supervised.
- The training vocabulary is fixed; unseen characters at validation or test time
  are mapped to `<unk>`.
- SMILES longer than `--max-len` are truncated, and shorter strings are padded.
- Scaffold split performance is expected to be lower but more realistic than
  random split performance.
- Metrics are useful for model comparison, not proof that the model is safe for
  real drug-development decisions.

## Metrics

`train.py` reports:

- loss
- accuracy
- AUROC

AUROC is the main metric to watch because it evaluates ranking quality across
classification thresholds. Accuracy is included because it is easy to read, but
it can be misleading if the dataset is imbalanced.

## Setup

For the data download step:

```bash
cd ames
python3 -m pip install -r requirements-download.txt
```

For training:

```bash
cd ames
python3 -m pip install -r requirements-train.txt
```

## Download Data

```bash
python3 download_data.py
```

This writes:

- `data/train.csv`
- `data/valid.csv`
- `data/test.csv`
- `data/metadata.json`

The default split is scaffold split, which is more realistic for molecules. If
that fails in your environment, the script falls back to a random split.

## Train

```bash
python3 train.py --epochs 20
```

Outputs are saved in `outputs/`:

- `best_model.pt`
- `vocab.json`
- `metrics.json`

Useful options:

```bash
python3 train.py --epochs 30 --batch-size 64 --lr 0.001
python3 train.py --max-len 220
```

Training uses CUDA automatically when `torch.cuda.is_available()` is true;
otherwise it uses CPU.

## Interpreting Results

The first goal is to establish a working baseline, not to maximize leaderboard
performance. Reasonable next checks are:

- Compare scaffold split against random split.
- Try different `--max-len`, `--embed-dim`, and `--num-filters` values.
- Inspect false positives and false negatives.
- Compare this SMILES CNN against Morgan fingerprints plus logistic regression
  or random forest.
- Later, move to a graph neural network for hERG Karim or another larger ADMET
  task.
