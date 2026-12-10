# Hugging Face SST-2 Trainer Example

This standalone project fine-tunes a compact pretrained BERT model for binary
sentiment classification with Hugging Face `Trainer`.

The training structure is adapted from Hugging Face Transformers'
[`run_glue.py`](https://github.com/huggingface/transformers/blob/main/examples/pytorch/text-classification/run_glue.py).
The default checkpoint,
[`google/bert_uncased_L-2_H-128_A-2`](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2),
has two Transformer layers and about 4.4 million parameters. It is small enough
for bounded CPU tests while retaining pretrained language representations.

## Files

```text
hf/
|-- model.py          # Model and tokenizer construction
|-- prepare_data.py   # Deterministic SST-2 download and sampling
|-- train.py          # Standalone Trainer entry point
|-- requirements.txt
`-- data/
    `-- sst2/         # Created by prepare_data.py
        |-- dataset_dict.json
        |-- train/
        `-- validation/
```

## Install

From this directory:

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Prepare Data

```bash
.venv/bin/python prepare_data.py
```

The default prepared dataset contains 1,200 balanced training examples and 300
balanced validation examples sampled from
[`nyu-mll/glue`](https://huggingface.co/datasets/nyu-mll/glue). This bounded
dataset is intentional: it is large enough to produce a useful accuracy signal
while remaining practical for local and multi-client CPU validation.

To change the size or location:

```bash
.venv/bin/python prepare_data.py \
  --train-samples 2400 \
  --validation-samples 600 \
  --output-dir /path/to/sst2
```

## Train

```bash
.venv/bin/python train.py
```

The default run fine-tunes for four epochs with a `3e-4` learning rate, matching
the compact model card's recommended search range. `train.py` builds the Trainer
in `build_trainer()` and trains it directly. It evaluates on the validation split
after each epoch and logs the results to the console. The primary metric is
`accuracy`, logged as `eval_accuracy`. By default it saves no checkpoints; pass
`--save_strategy epoch` to save them under `--output_dir` (default `output/`).
`--do_train false` skips training.

For a short parser and execution smoke test:

```bash
.venv/bin/python train.py \
  --max_train_samples 96 \
  --max_eval_samples 64 \
  --num_train_epochs 1 \
  --output_dir /tmp/hf-sst2-smoke
```

The smoke test validates execution only. Use the default prepared dataset when
assessing training quality.
