# Tiny text classifier

Trains a two-layer BERT classifier, built from a local config (no download), on
synthetic token sequences generated from a fixed seed. Training only: there is
no evaluation split and no metric.

    pip install -r requirements.txt
    python train.py --num_train_epochs 2
