from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel

APP_VERSION = "0.1.0"
MODEL_PATH = Path("model/model.joblib")

app = FastAPI(title="PrediMBDS API", version=APP_VERSION)


class PredictRequest(BaseModel):
    features: list[float]


@app.get("/version")
def get_version() -> dict[str, str]:
    return {"version": APP_VERSION}


@app.post("/predict")
def predict(payload: PredictRequest) -> dict[str, int]:
    model = joblib.load(MODEL_PATH)
    pred = int(model.predict([payload.features])[0])
    return {"prediction": pred}
