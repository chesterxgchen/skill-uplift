#!/bin/bash
# Reference solution for --agent oracle: the AMES PyTorch project as an NVFLARE
# FedAvg job (Client API) with 3 sites, 3 rounds, 3 local epochs per round, and
# a custom aggregator (aggregators.py) bound to the FedAvg workflow.
# Used to check that the verifier passes a correct result; not shown to agents.
# Adds aggregators.py, client.py, and job.py; the project's own files are not modified.
set -euo pipefail
cd /workspace/source

cat > aggregators.py <<'PY'
"""Custom FedAvg aggregation: average client models, and the metrics they
report, weighted by the number of local training steps each site ran this round."""

import math

from nvflare.apis.dxo import MetaKey
from nvflare.app_common.abstract.fl_model import FLModel
from nvflare.app_common.aggregators.model_aggregator import ModelAggregator


class StepWeightedAggregator(ModelAggregator):
    def __init__(self):
        super().__init__()
        self.reset_stats()

    def reset_stats(self):
        self._sums = {}
        self._total_weight = 0.0
        self._metric_sums = {}
        self._metric_weights = {}
        self._params_type = None
        self._count = 0

    def accept_model(self, model: FLModel):
        weight = float((model.meta or {}).get(MetaKey.NUM_STEPS_CURRENT_ROUND) or 1.0)
        for key, value in model.params.items():
            weighted = value * weight
            self._sums[key] = self._sums[key] + weighted if key in self._sums else weighted
        self._total_weight += weight
        for name, value in (model.metrics or {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                self._metric_sums[name] = self._metric_sums.get(name, 0.0) + value * weight
                self._metric_weights[name] = self._metric_weights.get(name, 0.0) + weight
        self._params_type = model.params_type
        self._count += 1
        self.log_info(self.fl_ctx, f"accepted model {self._count} with weight {weight}")

    def aggregate_model(self) -> FLModel:
        if not self._count:
            raise RuntimeError("no client models were accepted this round")
        params = {key: total / self._total_weight for key, total in self._sums.items()}
        # Returned metrics feed the server's metric artifacts (metrics_summary.json).
        metrics = {name: total / self._metric_weights[name] for name, total in self._metric_sums.items()}
        result = FLModel(params=params, params_type=self._params_type, metrics=metrics or None)
        self.log_info(self.fl_ctx, f"aggregated {self._count} models")
        self.reset_stats()
        return result
PY

cat > client.py <<'PY'
"""Federated client for the AMES SMILES CNN: train.py's training code with the
NVFLARE Client API (receive the global model, train locally, send it back)."""

import argparse
from pathlib import Path

import torch

import nvflare.client as flare
from nvflare.app_common.abstract.fl_model import MetaKey
from train import (
    build_data_loaders,
    build_loss_and_optimizer,
    build_model,
    build_vocab,
    evaluate,
    load_data_frames,
    set_seed,
    train_one_epoch,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Federated AMES SMILES CNN client")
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
    flare.init()
    site = flare.get_site_name()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_frame, valid_frame, test_frame = load_data_frames(args.data_dir)
    # One vocabulary for every site (from the full training split), so the
    # global model's embedding means the same thing everywhere.
    vocab = build_vocab(train_frame["smiles"])
    # Each site trains on its own share of the training split.
    index = int(site.rsplit("-", 1)[-1]) - 1
    site_train = train_frame.iloc[index :: args.num_sites].reset_index(drop=True)
    train_loader, valid_loader, _ = build_data_loaders(site_train, valid_frame, test_frame, vocab, args)

    model = build_model(args, vocab, device)
    criterion, optimizer, _ = build_loss_and_optimizer(model, site_train, args, device)

    while flare.is_running():
        input_model = flare.receive()
        model.load_state_dict(input_model.params)
        global_metrics = evaluate(model, valid_loader, criterion, device)
        print(f"{site} round {input_model.current_round}: global model valid_auroc={global_metrics['auroc']:.4f}")
        if flare.is_evaluate():
            flare.send(flare.FLModel(metrics={"auroc": global_metrics["auroc"]}))
            continue

        steps = 0
        for epoch in range(args.epochs):
            loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
            steps += len(train_loader)
            print(f"{site} round {input_model.current_round} epoch {epoch + 1}: train_loss={loss:.4f}")

        flare.send(
            flare.FLModel(
                params={k: v.detach().cpu() for k, v in model.state_dict().items()},
                metrics={"auroc": global_metrics["auroc"]},
                meta={MetaKey.NUM_STEPS_CURRENT_ROUND: steps},
            )
        )


if __name__ == "__main__":
    main()
PY

cat > job.py <<'PY'
"""NVFLARE FedAvg job for the AMES SMILES CNN with a custom aggregator, run in the simulator."""

from pathlib import Path

from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.recipe import SimEnv

from aggregators import StepWeightedAggregator
from train import build_vocab, load_split

SOURCE = Path(__file__).resolve().parent
DATA = SOURCE / "data"
SITES = 3
ROUNDS = 3
LOCAL_EPOCHS = 3

vocab_size = len(build_vocab(load_split(DATA, "train")["smiles"]))
recipe = FedAvgRecipe(
    name="ames_fedavg_custom_aggregator",
    model={
        "class_path": "model.SmilesCNN",
        "args": {"vocab_size": vocab_size, "embed_dim": 64, "num_filters": 128, "dropout": 0.25},
    },
    min_clients=SITES,
    num_rounds=ROUNDS,
    train_script="client.py",
    train_args=f"--data-dir {DATA} --epochs {LOCAL_EPOCHS} --num-sites {SITES}",
    key_metric="auroc",
    aggregator=StepWeightedAggregator(),
)
for name in ("model.py", "aggregators.py"):
    recipe.add_server_file(str(SOURCE / name))
for name in ("client.py", "train.py", "model.py"):
    recipe.add_client_file(str(SOURCE / name))

run = recipe.execute(SimEnv(num_clients=SITES, workspace_root="/tmp/nvflare/simulation"))
print("Job status:", run.get_status())
print("Result:", run.get_result())
PY

python job.py
