"""
app.py : expose la fonction de prédiction (churn) comme service REST.
"""

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import load_model, predict_customer

MODEL_PATH = "classifier.joblib"

app = FastAPI(title="API Churn", version="1.0")

# Le modèle est chargé une seule fois, au démarrage du serveur
model = load_model(MODEL_PATH)


class CustomerFeatures(BaseModel):
    """Caractéristiques d'un client (même ordre que dans main.py)."""

    credit_score: float
    geography: int
    age: int
    tenure: int
    balance: float
    num_of_products: int
    has_cr_card: int
    is_active_member: int
    estimated_salary: float

    model_config = {
        "json_schema_extra": {
            "example": {
                "credit_score": 850,
                "geography": 0,
                "age": 43,
                "tenure": 2,
                "balance": 125510.82,
                "num_of_products": 1,
                "has_cr_card": 1,
                "is_active_member": 1,
                "estimated_salary": 79084.10,
            }
        }
    }


@app.get("/")
def index():
    """Page d'accueil de l'API."""
    return {"message": "API Churn : utilisez POST /predict"}


@app.post("/predict")
def predict(features: CustomerFeatures):
    """Prédit si un client va quitter la banque (1 = churn, 0 = reste)."""
    try:
        customer = [
            features.credit_score,
            features.geography,
            features.age,
            features.tenure,
            features.balance,
            features.num_of_products,
            features.has_cr_card,
            features.is_active_member,
            features.estimated_salary,
        ]
        prediction = predict_customer(model, customer)
        return {"prediction": int(np.ravel(prediction)[0])}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
