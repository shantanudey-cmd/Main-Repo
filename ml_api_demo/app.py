"""Step 2: The API. Loads the saved model ONCE and serves predictions over HTTP.

Run:  uvicorn app:app --reload
Docs: http://127.0.0.1:8000/docs   (auto-generated, interactive)
"""
import json
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

MODEL_DIR = Path("model")
ADMIN_KEY = os.environ.get("ADMIN_KEY", "change-me")  # protects /reload
state = {}  # holds the model in memory so we load it once, not per request


def load_model():
    """Load model + metadata from disk into memory (used at startup AND on /reload)."""
    model = joblib.load(MODEL_DIR / "model.joblib")
    meta = json.loads((MODEL_DIR / "metadata.json").read_text())
    state["model"], state["meta"] = model, meta  # swap in only after both loaded OK


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()  # Runs once at startup
    yield
    state.clear()  # Runs at shutdown


app = FastAPI(title="Iris Model API", version="1.0", lifespan=lifespan)


# ---- Input / output "contracts" (Pydantic validates automatically) ----
class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., gt=0, lt=20, description="cm")
    sepal_width: float = Field(..., gt=0, lt=20, description="cm")
    petal_length: float = Field(..., gt=0, lt=20, description="cm")
    petal_width: float = Field(..., gt=0, lt=20, description="cm")


class Prediction(BaseModel):
    predicted_class: str
    probabilities: dict[str, float]
    model_version: str


class BatchRequest(BaseModel):
    instances: list[IrisFeatures] = Field(..., min_length=1, max_length=1000)


def _to_row(f: IrisFeatures) -> list[float]:
    return [f.sepal_length, f.sepal_width, f.petal_length, f.petal_width]


def _predict(rows: list[list[float]]) -> list[Prediction]:
    model, meta = state["model"], state["meta"]
    proba = model.predict_proba(np.array(rows))
    out = []
    for p in proba:
        idx = int(np.argmax(p))
        out.append(
            Prediction(
                predicted_class=meta["classes"][idx],
                probabilities={c: round(float(v), 4) for c, v in zip(meta["classes"], p)},
                model_version=meta["version"],
            )
        )
    return out


# ---- Endpoints ----
@app.get("/health")
def health():
    """Is the service alive and is a model loaded? Used by monitors/orchestrators."""
    return {"status": "ok", "model_loaded": "model" in state}


@app.get("/model-info")
def model_info():
    return state["meta"]


@app.post("/reload")
def reload_model(x_admin_key: str = Header(default="")):
    """Called by the AutoML pipeline after it saves a better model. No restart needed."""
    if not secrets.compare_digest(x_admin_key, ADMIN_KEY):
        raise HTTPException(status_code=401, detail="invalid admin key")
    load_model()
    return {"status": "reloaded", "model_version": state["meta"]["version"]}


@app.post("/predict", response_model=Prediction)
def predict(features: IrisFeatures):
    return _predict([_to_row(features)])[0]


@app.post("/predict-batch", response_model=list[Prediction])
def predict_batch(req: BatchRequest):
    if not req.instances:
        raise HTTPException(status_code=422, detail="instances must not be empty")
    return _predict([_to_row(i) for i in req.instances])
