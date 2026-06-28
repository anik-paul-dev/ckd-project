"""
CKD Prediction API — Hugging Face Space (FastAPI)
Run: uvicorn app:app --host 0.0.0.0 --port 7860
"""
import os, joblib, numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── Keras import (works in both TF 2.x environments) ──────────
try:
    import tensorflow as tf
    _load_keras = tf.keras.models.load_model
except Exception:
    from keras.models import load_model as _load_keras

app = FastAPI(title="CKD Prediction API")

# Allow calls from Vercel frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Feature column order (must match training) ─────────────────
FEATURE_COLS = [
    'age', 'blood_pressure', 'specific_gravity', 'albumin', 'sugar',
    'red_blood_cells', 'pus_cell', 'pus_cell_clumps', 'bacteria',
    'blood_glucose_random', 'blood_urea', 'serum_creatinine', 'sodium',
    'potassium', 'haemoglobin', 'packed_cell_volume',
    'white_blood_cell_count', 'red_blood_cell_count',
    'hypertension', 'diabetes_mellitus', 'coronary_artery_disease',
    'appetite', 'peda_edema', 'aanemia'
]

MODEL_NAMES = [
    'KNN', 'Decision Tree', 'Random Forest', 'AdaBoost',
    'Gradient Boosting', 'Stochastic GB', 'XGBoost',
    'CatBoost', 'Extra Trees', 'LightGBM',
    'Neural Network', 'Federated Learning'
]

# ── Load models once at startup ────────────────────────────────
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')

scaler = None
ml_models = {}
keras_models = {}

def load_all_models():
    global scaler, ml_models, keras_models

    scaler = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))

    pk_map = {
        'KNN': 'knn.pkl', 'Decision Tree': 'dtc.pkl',
        'Random Forest': 'rf.pkl', 'AdaBoost': 'ada.pkl',
        'Gradient Boosting': 'gb.pkl', 'Stochastic GB': 'sgb.pkl',
        'XGBoost': 'xgb.pkl', 'CatBoost': 'cat.pkl',
        'Extra Trees': 'etc.pkl', 'LightGBM': 'lgbm.pkl',
    }
    for name, fname in pk_map.items():
        path = os.path.join(MODELS_DIR, fname)
        if os.path.exists(path):
            ml_models[name] = joblib.load(path)

    for label, fname in [('Neural Network', 'nn_model.keras'),
                          ('Federated Learning', 'fl_global_model.keras')]:
        path = os.path.join(MODELS_DIR, fname)
        if os.path.exists(path):
            keras_models[label] = _load_keras(path)

load_all_models()


# ── Request schema ─────────────────────────────────────────────
class PatientInput(BaseModel):
    age: float
    blood_pressure: float
    specific_gravity: float
    albumin: float
    sugar: float
    red_blood_cells: int          # 1=normal, 0=abnormal
    pus_cell: int                 # 1=normal, 0=abnormal
    pus_cell_clumps: int          # 1=present, 0=notpresent
    bacteria: int                 # 1=present, 0=notpresent
    blood_glucose_random: float
    blood_urea: float
    serum_creatinine: float
    sodium: float
    potassium: float
    haemoglobin: float
    packed_cell_volume: float
    white_blood_cell_count: float
    red_blood_cell_count: float
    hypertension: int             # 1=yes, 0=no
    diabetes_mellitus: int        # 1=yes, 0=no
    coronary_artery_disease: int  # 1=yes, 0=no
    appetite: int                 # 1=good, 0=poor
    peda_edema: int               # 1=yes, 0=no
    aanemia: int                  # 1=yes, 0=no


@app.get("/")
def root():
    return {"status": "CKD Prediction API is running", "models_loaded": len(ml_models) + len(keras_models)}


@app.post("/predict")
def predict(patient: PatientInput):
    x_input = np.array([[getattr(patient, col) for col in FEATURE_COLS]], dtype=float)
    x_scaled = scaler.transform(x_input)

    results = []

    for name in MODEL_NAMES:
        if name in ml_models:
            mdl = ml_models[name]
            prob = float(mdl.predict_proba(x_scaled)[0][1]) if hasattr(mdl, 'predict_proba') else float(mdl.predict(x_scaled)[0])
            pred = int(mdl.predict(x_scaled)[0])
        elif name in keras_models:
            mdl = keras_models[name]
            prob = float(mdl.predict(x_scaled, verbose=0)[0][0])
            pred = 1 if prob >= 0.5 else 0
        else:
            continue

        results.append({
            "model": name,
            "prediction": "CKD" if pred == 1 else "No CKD",
            "ckd_risk_pct": round(prob * 100, 2)
        })

    if not results:
        return {"error": "No models loaded"}

    risks = [r["ckd_risk_pct"] for r in results]
    votes_ckd = sum(1 for r in results if r["prediction"] == "CKD")
    ensemble = "CKD" if votes_ckd > len(results) / 2 else "No CKD"
    avg_risk = round(sum(risks) / len(risks), 2)

    return {
        "results": results,
        "ensemble": {
            "majority_vote": ensemble,
            "average_risk_pct": avg_risk,
            "ckd_votes": votes_ckd,
            "total_models": len(results)
        }
    }
