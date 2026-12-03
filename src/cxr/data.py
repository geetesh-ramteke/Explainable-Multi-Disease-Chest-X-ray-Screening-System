"""Image loading (PNG/JPG/DICOM), transforms and the masked multi-label dataset."""
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

from .labels import DISEASES

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def dicom_to_pil(fp) -> Image.Image:
    """Read a DICOM path or file-like object into an 8-bit grayscale PIL image."""
    import pydicom

    ds = pydicom.dcmread(fp)
    arr = ds.pixel_array.astype(np.float32)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = arr.max() - arr
    lo, hi = np.percentile(arr, [0.5, 99.5])
    arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1)
    return Image.fromarray((arr * 255).astype(np.uint8))


def load_image(path) -> Image.Image:
    if str(path).lower().endswith((".dcm", ".dicom")):
        return dicom_to_pil(path)
    return Image.open(path).convert("L")


def build_transforms(img_size: int, train: bool):
    ops = [T.Resize((img_size, img_size))]
    if train:
        # No horizontal flip: heart position is clinically meaningful.
        ops += [T.RandomAffine(7, translate=(0.05, 0.05), scale=(0.9, 1.1)), T.ColorJitter(0.2, 0.2)]
    ops += [T.Grayscale(3), T.ToTensor(), T.Normalize(MEAN, STD)]
    return T.Compose(ops)


class CXRDataset(Dataset):
    """Returns (image, labels, mask). Unknown labels (NaN) get mask=0 and are ignored by the loss."""

    def __init__(self, df: pd.DataFrame, img_size: int = 224, train: bool = False):
        self.paths = df["path"].tolist()
        y = df[DISEASES].to_numpy(dtype=np.float32)
        self.mask = (~np.isnan(y)).astype(np.float32)
        self.y = np.nan_to_num(y, nan=0.0)
        self.tf = build_transforms(img_size, train)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = self.tf(load_image(self.paths[i]))
        return x, torch.from_numpy(self.y[i]), torch.from_numpy(self.mask[i])
