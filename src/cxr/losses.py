import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .labels import DISEASES


def compute_pos_weight(df: pd.DataFrame, max_weight: float = 20.0) -> torch.Tensor:
    """Per-class neg/pos ratio computed only over rows where the label is known."""
    w = []
    for d in DISEASES:
        col = df[d].dropna()
        pos, neg = (col == 1).sum(), (col == 0).sum()
        w.append(float(np.clip(neg / max(pos, 1), 1.0, max_weight)))
    return torch.tensor(w, dtype=torch.float32)


class MaskedBCE(nn.Module):
    """BCE-with-logits that ignores unlabeled entries; optional focal term and class weighting."""

    def __init__(self, pos_weight: torch.Tensor | None = None, focal_gamma: float = 0.0):
        super().__init__()
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else None)
        self.gamma = focal_gamma

    def forward(self, logits, y, mask):
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=self.pos_weight, reduction="none")
        if self.gamma > 0:
            p = torch.sigmoid(logits)
            pt = p * y + (1 - p) * (1 - y)
            loss = loss * (1 - pt) ** self.gamma
        return (loss * mask).sum() / mask.sum().clamp(min=1.0)
