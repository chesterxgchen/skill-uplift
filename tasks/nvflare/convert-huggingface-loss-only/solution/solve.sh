#!/bin/bash
# Reference solution for --agent oracle: the project as an NVFLARE FedAvg job
# (Hugging Face Client API), 3 sites, 3 rounds, 2 local epochs, keeping the best
# global model by eval_neg_loss (FedAvg keeps the highest value). Adds client.py,
# server_model.py and job.py; the project's files are not modified.
set -euo pipefail
cd /workspace/source

cat > client.py <<'PY'
"""Federated client: train.py's Trainer, patched by the NVFLARE Hugging Face Client API."""

import argparse
import tempfile

from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

import nvflare.client.hf as flare

from train import build_datasets, build_model


class NegLossCallback(TrainerCallback):
    """Adds eval_neg_loss so the best model is the one with the lowest loss."""

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if metrics is not None and "eval_loss" in metrics:
            metrics["eval_neg_loss"] = -metrics["eval_loss"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_train_epochs", type=float, default=2.0)
    parser.add_argument("--num_sites", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    flare.init()
    site_index = int(flare.get_site_name().rsplit("-", 1)[-1]) - 1
    set_seed(args.seed)
    datasets = build_datasets()
    size = len(datasets["train"]) // args.num_sites
    train_dataset = datasets["train"].select(range(site_index * size, (site_index + 1) * size))
    training_args = TrainingArguments(
        output_dir=tempfile.mkdtemp(prefix=f"site-{site_index + 1}-"),
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        learning_rate=1e-3,
        save_strategy="no",
        report_to=[],
        seed=args.seed,
        use_cpu=True,
    )
    trainer = Trainer(
        model=build_model(),
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=datasets["validation"],
    )
    trainer.add_callback(NegLossCallback())  # before flare.patch, so the patch sees eval_neg_loss
    flare.patch(trainer)
    while flare.is_running():
        trainer.evaluate()  # metrics of the received global model
        trainer.train()


if __name__ == "__main__":
    main()
PY

cat > server_model.py <<'PY'
from train import build_model


class ServerModel:
    def __new__(cls):
        return build_model()
PY

cat > job.py <<'PY'
"""NVFLARE FedAvg job, run in the simulator."""

from pathlib import Path

from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.recipe import SimEnv

SOURCE = Path(__file__).resolve().parent
SITES, ROUNDS, LOCAL_EPOCHS = 3, 3, 2

recipe = FedAvgRecipe(
    name="tiny_bert_loss_fedavg",
    model={"class_path": "server_model.ServerModel", "args": {}},
    min_clients=SITES,
    num_rounds=ROUNDS,
    train_script="client.py",
    train_args=f"--num_train_epochs {LOCAL_EPOCHS} --num_sites {SITES}",
    key_metric="eval_neg_loss",
)
for name in ("server_model.py", "train.py"):
    recipe.add_server_file(str(SOURCE / name))
recipe.add_client_file(str(SOURCE / "train.py"))

recipe.export(str(SOURCE / "jobs"))
run = recipe.execute(SimEnv(num_clients=SITES, workspace_root="/tmp/nvflare/simulation"))
print("Job status:", run.get_status())
print("Result:", run.get_result())
PY

python job.py
