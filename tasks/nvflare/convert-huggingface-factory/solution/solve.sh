#!/bin/bash
# Reference solution for --agent oracle: the SST-2 Hugging Face Trainer factory project
# as an NVFLARE FedAvg job (Hugging Face Client API) with 3 sites, 3 rounds, 3
# local epochs per round. Used to check that the verifier passes a correct
# result; not shown to agents. Adds client.py, server_model.py, and job.py; the
# project's own files are not modified. Downloads the project's small public
# model (google/bert_uncased_L-2_H-128_A-2).
set -euo pipefail
cd /workspace/source

cat > client.py <<'PY'
"""Federated client for the SST-2 project: train.py's Trainer setup, with the
Trainer patched by the NVFLARE Hugging Face Client API."""

import argparse
import tempfile
from pathlib import Path

from datasets import disable_caching
from transformers import DataCollatorWithPadding, Trainer, set_seed

import nvflare.client.hf as flare
from model import load_model, load_tokenizer
from train import DataArguments, SST2TrainingArguments, compute_metrics, load_datasets


def parse_args():
    parser = argparse.ArgumentParser(description="Federated SST-2 client", allow_abbrev=False)
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--dataset_path", required=True)
    parser.add_argument("--num_train_epochs", type=float, default=3.0)
    parser.add_argument("--num_sites", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_trainer(args, site_index: int) -> Trainer:
    set_seed(args.seed)
    # Tokenized datasets go to temporary cache files outside the project, not next to its data.
    disable_caching()
    tokenizer = load_tokenizer(args.model_name_or_path)
    model = load_model(args.model_name_or_path)
    datasets = load_datasets(DataArguments(dataset_path=args.dataset_path), tokenizer)
    # Each site trains on its own share of the training split.
    train_dataset = datasets["train"].shard(num_shards=args.num_sites, index=site_index)
    training_args = SST2TrainingArguments(
        output_dir=tempfile.mkdtemp(prefix=f"sst2-site-{site_index + 1}-"),
        num_train_epochs=args.num_train_epochs,
        seed=args.seed,
    )
    return Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=datasets["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )


def main():
    args = parse_args()
    flare.init()
    site = flare.get_site_name()
    trainer = build_trainer(args, int(site.rsplit("-", 1)[-1]) - 1)
    flare.patch(trainer)  # the patched Trainer receives and sends the model each round
    while flare.is_running():
        trainer.evaluate()  # metrics of the received global model
        trainer.train()


if __name__ == "__main__":
    main()
PY

cat > server_model.py <<'PY'
"""The server's initial model: the same model the clients' Trainer builds, so
the parameter names match."""

from model import load_model


class ServerModel:
    def __new__(cls, model_name_or_path: str):
        return load_model(model_name_or_path)
PY

cat > job.py <<'PY'
"""NVFLARE FedAvg job for the SST-2 Hugging Face project, run in the simulator."""

from pathlib import Path

from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.recipe import SimEnv
from model import DEFAULT_MODEL_NAME

SOURCE = Path(__file__).resolve().parent
DATASET = SOURCE / "data" / "sst2"
SITES = 3
ROUNDS = 3
LOCAL_EPOCHS = 3

recipe = FedAvgRecipe(
    name="sst2_hf_fedavg",
    model={"class_path": "server_model.ServerModel", "args": {"model_name_or_path": DEFAULT_MODEL_NAME}},
    min_clients=SITES,
    num_rounds=ROUNDS,
    train_script="client.py",
    train_args=(
        f"--model_name_or_path {DEFAULT_MODEL_NAME} --dataset_path {DATASET} "
        f"--num_train_epochs {LOCAL_EPOCHS} --num_sites {SITES}"
    ),
    key_metric="eval_accuracy",
)
for name in ("server_model.py", "model.py"):
    recipe.add_server_file(str(SOURCE / name))
for name in ("client.py", "train.py", "model.py"):
    recipe.add_client_file(str(SOURCE / name))

run = recipe.execute(SimEnv(num_clients=SITES, workspace_root="/tmp/nvflare/simulation"))
print("Job status:", run.get_status())
print("Result:", run.get_result())
PY

python job.py
