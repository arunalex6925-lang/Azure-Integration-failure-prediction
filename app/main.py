from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import os
import numpy as np

# FastAPI App
app = FastAPI(title="Integration Failure Prediction API")

# Resolve Base Directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "model", "integration_model.pkl")
FEATURE_PATH = os.path.join(BASE_DIR, "model", "feature_columns.pkl")


# Load Model Artifacts
if not os.path.exists(MODEL_PATH):
    raise RuntimeError(" integration_model.pkl not found. Run train_model.py")

if not os.path.exists(FEATURE_PATH):
    raise RuntimeError(" feature_columns.pkl not found. Run train_model.py")

model = joblib.load(MODEL_PATH)
feature_columns = joblib.load(FEATURE_PATH)

# Request Schema (Business-Friendly)
class PredictionRequest(BaseModel):
    status_code: int
    duration_ms: int
    cpu_usage_pct: float
    memory_usage_mb: float
    queue_length: int
    connector_type: str
    source_system: str
    destination_system: str
    severity: str

# Feature Builder
def build_feature_vector(request: PredictionRequest, feature_columns: list):
    # Initialize all features to 0
    feature_dict = dict.fromkeys(feature_columns, 0)

    # Numeric features
    feature_dict["status_code"] = request.status_code
    feature_dict["duration_ms"] = request.duration_ms
    feature_dict["cpu_usage_pct"] = request.cpu_usage_pct
    feature_dict["memory_usage_mb"] = request.memory_usage_mb
    feature_dict["queue_length"] = request.queue_length

    # Engineered features
    feature_dict["is_error"] = 1 if request.severity.upper() == "ERROR" else 0
    feature_dict["high_duration"] = 1 if request.duration_ms > 5000 else 0

    # One-hot encoded categorical features
    categorical_keys = [
        f"connector_type_{request.connector_type.upper()}",
        f"source_system_{request.source_system.upper()}",
        f"destination_system_{request.destination_system.upper()}",
        f"severity_{request.severity.upper()}",
    ]

    for key in categorical_keys:
        if key not in feature_dict:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid categorical value: {key}"
            )
        feature_dict[key] = 1

    # Return numpy array in correct order
    return np.array([[feature_dict[col] for col in feature_columns]])

# Prediction Endpoint
@app.post("/integration/Failure/predict")
def predict(request: PredictionRequest):
    features = build_feature_vector(request, feature_columns)
    prediction = model.predict(features)[0]

    return {
        "result": "Failure" if prediction == 1 else "Success"
    }

# Health Check (Optional but Recommended)
@app.get("/health")
def health():
    return {
        "status": "UP",
        "model_loaded": True,
        "feature_count": len(feature_columns)
    }
