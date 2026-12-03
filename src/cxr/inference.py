"""Predictor used by the API: calibrated probabilities, uncertainty flag and Grad-CAM overlays."""
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .calibration import apply_calibration, decide, sigmoid
from .data import build_transforms, dicom_to_pil
from .gradcam import GradCAM, overlay, to_data_uri
from .labels import DISEASES
from .utils import get_device, load_checkpoint

DISCLAIMER = "Research prototype. Not a medical device and not a diagnosis. A clinician must review every image."


class Predictor:
    def __init__(self, checkpoint: str, calibration: str | None = None):
        self.device = get_device()
        self.model, ck = load_checkpoint(checkpoint, self.device)
        self.arch, self.img_size = ck["arch"], ck["img_size"]
        self.tf = build_transforms(self.img_size, train=False)
        self.cam = GradCAM(self.model, self.arch)

        n = len(DISEASES)
        self.T, self.B, self.thr, self.margin, self.calibrated = np.ones(n), np.zeros(n), np.full(n, 0.5), 0.10, False
        calibration = calibration or str(Path(checkpoint).with_name("calibration.json"))
        if Path(calibration).exists():
            c = json.load(open(calibration))
            self.T = np.array([c["temperatures"][d] for d in DISEASES])
            self.B = np.array([c.get("biases", {}).get(d, 0.0) for d in DISEASES])
            self.thr = np.array([c["thresholds"][d] for d in DISEASES])
            self.margin, self.calibrated = c["uncertain_margin"], True

    @staticmethod
    def decode(data: bytes, filename: str = "") -> Image.Image:
        if filename.lower().endswith((".dcm", ".dicom")):
            return dicom_to_pil(io.BytesIO(data))
        return Image.open(io.BytesIO(data)).convert("L")

    def predict(self, img: Image.Image, explain: bool = True) -> dict:
        gray = img.resize((self.img_size, self.img_size))
        x = self.tf(img).unsqueeze(0).to(self.device)
        if explain:
            logits, cams = self.cam(x, list(range(len(DISEASES))))
        else:
            with torch.no_grad():
                logits, cams = self.model(x)[0].float().cpu().numpy(), None
        probs = apply_calibration(logits, self.T, self.B)

        results = []
        for i, d in enumerate(DISEASES):
            r = {"disease": d, "probability": float(probs[i]), "raw_probability": float(sigmoid(logits[i])),
                 "threshold": float(self.thr[i]), "status": decide(float(probs[i]), float(self.thr[i]), self.margin)}
            if cams is not None:
                r["heatmap"] = to_data_uri(overlay(gray, cams[i]))
            results.append(r)

        needs_review = any(r["status"] == "uncertain" for r in results) or not self.calibrated
        return {"model": self.arch, "calibrated": self.calibrated, "uncertain_margin": self.margin,
                "needs_review": needs_review, "image": to_data_uri(gray) if explain else None,
                "predictions": results, "disclaimer": DISCLAIMER}
