"""PyTorch model definitions for AMES mutagenicity prediction."""

from __future__ import annotations

import torch
from torch import nn


class SmilesCNN(nn.Module):
    """Character-level CNN for binary classification from SMILES tokens."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        num_filters: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(embed_dim, num_filters, kernel_size=kernel_size)
                for kernel_size in (3, 5, 7)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(num_filters * len(self.convs), 1)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(token_ids).transpose(1, 2)
        pooled = []
        for conv in self.convs:
            features = torch.relu(conv(embedded))
            pooled.append(torch.amax(features, dim=2))
        features = torch.cat(pooled, dim=1)
        return self.classifier(self.dropout(features)).squeeze(1)
