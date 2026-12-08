#!/bin/bash
# Reference solution for --agent oracle: the AMES PyTorch Lightning project as an
# NVFLARE FedAvg job (Lightning Client API) with 3 sites, 3 rounds, 3 local
# epochs per round. Used to check that the verifier passes a correct result;
# not shown to agents. Adds client.py and job.py; the project's own files are
# not modified.
set -euo pipefail
cd /workspace/source

cat > client.py <<'PY'
"""Federated client for the AMES Lightning project: train.py's LightningModule
and DataModule, with the trainer patched by the NVFLARE Lightning Client API."""

import argparse
from pathlib import Path

import pytorch_lightning as pl
from torch.utils.data import Subset

import nvflare.client.lightning as flare
from train import LitSmilesCNN, SmilesDataModule


class SiteDataModule(SmilesDataModule):
    """The project's DataModule with this site's share of the training split.
    The vocabulary and class weight come from the full split, so every site
    builds the same model."""

    def __init__(self, *args, site_index: int, num_sites: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.site_index = site_index
        self.num_sites = num_sites

    def setup(self, stage=None):
        if self._ready:
            return
        super().setup(stage)
        self._train = Subset(self._train, range(self.site_index, len(self._train), self.num_sites))


def parse_args():
    parser = argparse.ArgumentParser(description="Federated AMES Lightning client")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-len", type=int, default=160)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--num-filters", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--num-sites", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    pl.seed_everything(args.seed)
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    flare.patch(trainer)
    site = flare.get_site_name()

    datamodule = SiteDataModule(
        args.data_dir,
        args.max_len,
        args.batch_size,
        0,
        site_index=int(site.rsplit("-", 1)[-1]) - 1,
        num_sites=args.num_sites,
    )
    datamodule.setup()
    model = LitSmilesCNN(
        vocab_size=datamodule.vocab_size,
        embed_dim=args.embed_dim,
        num_filters=args.num_filters,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        pos_weight=datamodule.pos_weight,
    )

    while flare.is_running():
        flare.receive()  # the patched trainer loads the global model itself
        trainer.validate(model, datamodule=datamodule)  # metrics of the received global model
        trainer.fit(model, datamodule=datamodule)


if __name__ == "__main__":
    main()
PY

cat > job.py <<'PY'
"""NVFLARE FedAvg job for the AMES Lightning project, run in the simulator."""

from pathlib import Path

from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.recipe import SimEnv
from train import SmilesDataModule

SOURCE = Path(__file__).resolve().parent
DATA = SOURCE / "data"
SITES = 3
ROUNDS = 3
LOCAL_EPOCHS = 3

# The server's initial model must match the clients': the same vocabulary and
# class weight, from the full training split.
datamodule = SmilesDataModule(DATA, max_len=160, batch_size=64, num_workers=0)
datamodule.setup()
recipe = FedAvgRecipe(
    name="ames_lightning_fedavg",
    model={
        "class_path": "train.LitSmilesCNN",
        "args": {
            "vocab_size": datamodule.vocab_size,
            "embed_dim": 64,
            "num_filters": 128,
            "dropout": 0.25,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "pos_weight": datamodule.pos_weight,
        },
    },
    min_clients=SITES,
    num_rounds=ROUNDS,
    train_script="client.py",
    train_args=f"--data-dir {DATA} --epochs {LOCAL_EPOCHS} --num-sites {SITES}",
    key_metric="val_auroc",
)
for name in ("train.py", "model.py"):
    recipe.add_server_file(str(SOURCE / name))
for name in ("client.py", "train.py", "model.py"):
    recipe.add_client_file(str(SOURCE / name))

run = recipe.execute(SimEnv(num_clients=SITES, workspace_root="/tmp/nvflare/simulation"))
print("Job status:", run.get_status())
print("Result:", run.get_result())
PY

python job.py
