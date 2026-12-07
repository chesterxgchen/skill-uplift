#!/usr/bin/env python
# Copyright 2020 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Model and tokenizer construction for SST-2 text classification."""

from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


DEFAULT_MODEL_NAME = "google/bert_uncased_L-2_H-128_A-2"
LABEL_NAMES = ("negative", "positive")


def load_tokenizer(model_name_or_path: str = DEFAULT_MODEL_NAME, cache_dir: str | None = None):
    return AutoTokenizer.from_pretrained(
        model_name_or_path,
        cache_dir=cache_dir,
        use_fast=True,
        trust_remote_code=False,
    )


def load_model(model_name_or_path: str = DEFAULT_MODEL_NAME, cache_dir: str | None = None):
    label2id = {name: index for index, name in enumerate(LABEL_NAMES)}
    id2label = {index: name for name, index in label2id.items()}
    config = AutoConfig.from_pretrained(
        model_name_or_path,
        cache_dir=cache_dir,
        num_labels=len(LABEL_NAMES),
        finetuning_task="sst2",
        label2id=label2id,
        id2label=id2label,
        trust_remote_code=False,
    )
    return AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        cache_dir=cache_dir,
        config=config,
        trust_remote_code=False,
    )
