"""
main.py
=======
FastAPI backend for Diabetes Prediction.

Loads the trained Logistic Regression model and serves predictions via REST API.

Endpoints:
----------
GET  /                  → Health check
GET  /model/info        → Model metadata and metrics
POST /predict           → Single prediction
POST /predict/batch     → Batch predictions

Run with:
    cd backend
    uvicorn main:app --reload --port 8000
"""

import json
import os
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional


# ═══════════════════════════════════════════════════════════════════════════
# LOAD MODEL
# ═══════════════════════════════════════════════════════════════════════════

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "model_params.json")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found at {MODEL_PATH}. Run train.py first!"
    )

with open(MODEL_PATH, "r") as f:
    model_data = json.load(f)

# Extract model components
weights = np.array(model_data["weights"])
bias = model_data["bias"]
feature_names = model_data["feature_names"]
train_mean = np.array(model_data["train_mean"])
train_std = np.array(model_data["train_std"])
metrics = model_data["metrics"]


# ═══════════════════════════════════════════════════════════════════════════
# INFERENCE FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def sigmoid(z):
    """Sigmoid activation — same as in our from-scratch implementation."""
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def predict_diabetes(features: dict) -> dict:
    """
    Run inference on a single patient's features.
    
    Steps:
    1. Extract features in the correct order
    2. Scale using training set statistics
    3. Compute linear combination + sigmoid
    4. Return probability and classification
    """
    # Build feature array in correct order
    x = np.array([features[name] for name in feature_names])

    # Scale (same transform as during training)
    x_scaled = (x - train_mean) / train_std

    # Forward pass
    z = np.dot(x_scaled, weights) + bias
    probability = float(sigmoid(z))

    # Classification
    prediction = 1 if probability >= 0.5 else 0

    # Risk level
    if probability < 0.3:
        risk_level = "Low"
    elif probability < 0.5:
        risk_level = "Moderate"
    elif probability < 0.7:
        risk_level = "High"
    else:
        risk_level = "Very High"

    # Feature contributions (which features pushed the prediction most)
    contributions = {}
    for i, name in enumerate(feature_names):
        contrib = float(x_scaled[i] * weights[i])
        contributions[name] = round(contrib, 4)

    return {
        "prediction": prediction,
        "label": "Diabetic" if prediction == 1 else "Not Diabetic",
        "probability": round(probability, 4),
        "risk_level": risk_level,
        "feature_contributions": contributions,
    }


# ═══════════════════════════════════════════════════════════════════════════
# FASTAPI APP
# ═══════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="Diabetes Prediction API",
    description=(
        "Predicts diabetes risk using Logistic Regression trained on the "
        "Pima Indians Diabetes dataset. Model built from scratch — no sklearn."
    ),
    version="1.0.0",
)

# CORS — allow React frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict to your frontend's domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request/Response Schemas ─────────────────────────────────────────────

class PatientData(BaseModel):
    """Input features for a single patient."""
    Pregnancies: float = Field(..., ge=0, le=20, description="Number of pregnancies")
    Glucose: float = Field(..., ge=0, le=300, description="Plasma glucose concentration (mg/dL)")
    BloodPressure: float = Field(..., ge=0, le=200, description="Diastolic blood pressure (mm Hg)")
    SkinThickness: float = Field(..., ge=0, le=100, description="Triceps skin fold thickness (mm)")
    Insulin: float = Field(..., ge=0, le=900, description="2-Hour serum insulin (mu U/ml)")
    BMI: float = Field(..., ge=0, le=70, description="Body mass index")
    DiabetesPedigreeFunction: float = Field(..., ge=0, le=3, description="Diabetes pedigree function")
    Age: float = Field(..., ge=21, le=100, description="Age in years")

    class Config:
        json_schema_extra = {
            "example": {
                "Pregnancies": 6,
                "Glucose": 148,
                "BloodPressure": 72,
                "SkinThickness": 35,
                "Insulin": 0,
                "BMI": 33.6,
                "DiabetesPedigreeFunction": 0.627,
                "Age": 50
            }
        }


class PredictionResponse(BaseModel):
    prediction: int
    label: str
    probability: float
    risk_level: str
    feature_contributions: dict


class BatchPredictionRequest(BaseModel):
    patients: List[PatientData]


class ModelInfoResponse(BaseModel):
    model_type: str
    features: List[str]
    training_metrics: dict
    test_metrics: dict
    roc_auc: float


# ── Endpoints ────────────────────────────────────────────────────────────

@app.get("/")
def health_check():
    """Health check — confirm the API is running."""
    return {
        "status": "healthy",
        "model": "Logistic Regression (from scratch)",
        "dataset": "Pima Indians Diabetes",
        "features": len(feature_names),
    }


@app.get("/model/info", response_model=ModelInfoResponse)
def get_model_info():
    """Return model metadata and performance metrics."""
    return {
        "model_type": "Logistic Regression (from scratch, NumPy only)",
        "features": feature_names,
        "training_metrics": {
            "accuracy": metrics["train"]["accuracy"],
            "precision": metrics["train"]["precision"],
            "recall": metrics["train"]["recall"],
            "f1_score": metrics["train"]["f1_score"],
        },
        "test_metrics": {
            "accuracy": metrics["test"]["accuracy"],
            "precision": metrics["test"]["precision"],
            "recall": metrics["test"]["recall"],
            "f1_score": metrics["test"]["f1_score"],
        },
        "roc_auc": metrics["roc_auc"],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(patient: PatientData):
    """
    Predict diabetes for a single patient.
    
    Send patient medical features and get back:
    - prediction (0 or 1)
    - label ("Diabetic" or "Not Diabetic")
    - probability (0.0 to 1.0)
    - risk_level ("Low", "Moderate", "High", "Very High")
    - feature_contributions (how much each feature influenced the prediction)
    """
    try:
        features = patient.model_dump()
        result = predict_diabetes(features)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch")
def predict_batch(request: BatchPredictionRequest):
    """Predict diabetes for multiple patients at once."""
    results = []
    for patient in request.patients:
        features = patient.model_dump()
        result = predict_diabetes(features)
        results.append(result)
    return {"predictions": results, "count": len(results)}
