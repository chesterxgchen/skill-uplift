# Tiny transcriber

Trains a two-layer BERT token tagger, built from a local config (no download),
that maps each input token to an output word, on synthetic sequences generated
from a fixed seed. Evaluation on a held-out split reports word error rate (WER),
where lower is better.

    pip install -r requirements.txt
    python train.py --num_train_epochs 2
