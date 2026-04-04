import os
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

class StarFeatures(BaseModel):
    alpha: float
    delta: float
    u: float
    g: float
    r: float
    i: float
    z: float
    redshift: float

# ← everything below is outside the class
app = FastAPI(title="AstroPredict API")

base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
scaler = joblib.load(os.path.join(base, "models/scaler.pkl"))
model  = joblib.load(os.path.join(base, "models/best_model.pkl"))

label_map = {0: "GALAXY", 1: "QSO", 2: "STAR"}

@app.post("/predict")
def astropredict(features: StarFeatures):
    data = pd.DataFrame([{
        "alpha": features.alpha,
        "delta": features.delta,
        "u": features.u,
        "g": features.g,
        "r": features.r,
        "i": features.i,
        "z": features.z,
        "redshift": features.redshift
    }])

    data["color_ug"] = data["u"] - data["g"]
    data["color_gr"] = data["g"] - data["r"]
    data["color_ri"] = data["r"] - data["i"]
    data["color_iz"] = data["i"] - data["z"]

    data_scaled = scaler.transform(data)
    data_scaled = pd.DataFrame(data_scaled, columns=data.columns)

    prediction  = model.predict(data_scaled)[0]
    probability = model.predict_proba(data_scaled)[0][prediction]

    return {
        "prediction": int(prediction),
        "label": label_map[prediction],
        "probability": round(float(probability), 4)
    }

if __name__ == "__main__":
    uvicorn.run("src.api:app", host="127.0.0.1", port=8000, reload=True)