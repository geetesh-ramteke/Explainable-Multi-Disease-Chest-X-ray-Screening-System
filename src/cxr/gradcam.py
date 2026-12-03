"""Grad-CAM for DenseNet (last feature map) and ViT (last block tokens reshaped to a grid)."""
import base64
import io

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image


class GradCAM:
    def __init__(self, model, arch: str):
        self.model, self.acts, self.grads = model, None, None
        layer = model.features if arch == "densenet121" else model.blocks[-1].norm1
        layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inp, out):
        self.acts = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "grads", g))

    @staticmethod
    def _to_grid(t):
        if t.ndim == 3:  # ViT tokens [B, 1+N, C] -> [B, C, H, W]
            t = t[:, 1:, :]
            n = int(t.shape[1] ** 0.5)
            t = t.reshape(t.size(0), n, n, t.size(2)).permute(0, 3, 1, 2)
        return t

    def __call__(self, x: torch.Tensor, class_indices):
        """Returns (logits [C], list of CAMs in [0,1] with the input's spatial size)."""
        self.model.eval()
        with torch.enable_grad():
            logits = self.model(x)
            cams = []
            for k, c in enumerate(class_indices):
                self.model.zero_grad(set_to_none=True)
                logits[0, c].backward(retain_graph=k < len(class_indices) - 1)
                a, g = self._to_grid(self.acts), self._to_grid(self.grads)
                w = g.mean(dim=(2, 3), keepdim=True)
                cam = F.relu((w * a).sum(dim=1, keepdim=True))
                cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
                cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
                cams.append(cam.detach().cpu().numpy())
        return logits.detach()[0].cpu().numpy(), cams


def overlay(gray: Image.Image, cam: np.ndarray, strength: float = 0.6) -> Image.Image:
    base = np.asarray(gray.convert("RGB"), dtype=np.float32) / 255.0
    heat = colormaps["jet"](cam)[..., :3]
    a = cam[..., None] * strength
    return Image.fromarray((np.clip(base * (1 - a) + heat * a, 0, 1) * 255).astype(np.uint8))


def to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
