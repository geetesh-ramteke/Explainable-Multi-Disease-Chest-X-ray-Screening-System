import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import CXRDataset
from .labels import DISEASES
from .models import build_model


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ck["arch"], len(ck["diseases"]), pretrained=False, img_size=ck["img_size"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


@torch.no_grad()
def predict_logits(model, df, img_size, device, batch_size=64, num_workers=4):
    """Returns (logits [N,C], y [N,C] with NaN for unknown)."""
    loader = DataLoader(CXRDataset(df, img_size, train=False), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    logits = []
    for x, _, _ in loader:
        logits.append(model(x.to(device)).float().cpu().numpy())
    y = df[DISEASES].to_numpy(dtype=np.float32)
    return np.concatenate(logits), y
