"""FastAPI service.  uvicorn app.main:app --host 0.0.0.0 --port 8000"""
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from cxr.inference import Predictor

MODEL_PATH = os.getenv("MODEL_PATH", "models/best.pt")
CALIB_PATH = os.getenv("CALIB_PATH", "models/calibration.json")
MAX_BYTES = int(os.getenv("MAX_UPLOAD_MB", "25")) * 1024 * 1024
STATIC = Path(__file__).parent / "static"
state: dict = {"predictor": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if Path(MODEL_PATH).exists():
        state["predictor"] = Predictor(MODEL_PATH, CALIB_PATH if Path(CALIB_PATH).exists() else None)
    yield


app = FastAPI(title="Explainable Chest X-ray Screening", version="0.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    p = state["predictor"]
    return {"status": "ok" if p else "model_missing", "model": p.arch if p else None, "calibrated": p.calibrated if p else None}


@app.post("/predict")
async def predict(file: UploadFile = File(...), explain: bool = True):
    p = state["predictor"]
    if p is None:
        raise HTTPException(503, f"No model found at {MODEL_PATH}. Mount a trained checkpoint (see README).")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File too large.")
    try:
        img = p.decode(data, file.filename or "")
    except Exception:
        raise HTTPException(400, "Could not read this file. Upload a PNG, JPG or DICOM chest X-ray.")
    return p.predict(img, explain=explain)
