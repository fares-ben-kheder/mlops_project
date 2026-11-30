"""
model_pipeline.py
Pipeline ML modulaire pour la prédiction du churn (Churn_Modelling.csv).
"""

import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

TARGET = "Exited"
COLUMNS_TO_DROP = ["RowNumber", "CustomerId", "Surname", "Geography"]
GENDER_MAP = {"Female": 0, "Male": 1}
FEATURES = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]


def prepare_data(csv_path, test_size=0.2, random_state=1):
    """Charge et prétraite les données.

    Returns:
        tuple: (x_train, x_test, y_train, y_test)
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}")
    if not 0 < test_size < 1:
        raise ValueError("test_size doit être compris entre 0 et 1 (exclus).")

    df = pd.read_csv(csv_path)
    df = df.drop(columns=COLUMNS_TO_DROP)
    df["Gender"] = df["Gender"].map(GENDER_MAP)

    x = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(x, y, test_size=test_size, random_state=random_state)


def train_model(x_train, y_train, random_state=1):
    """Entraîne un RandomForestClassifier."""
    model = RandomForestClassifier(random_state=random_state)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Affiche accuracy, matrice de confusion et rapport de classification."""
    y_pred = model.predict(x_test)
    print(f"Accuracy : {accuracy_score(y_test, y_pred) * 100:.2f} %")
    print("Matrice de confusion :")
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))


def save_model(model, path="classifier.joblib"):
    """Sauvegarde le modèle sur disque."""
    joblib.dump(model, path)
    print(f"Modèle sauvegardé : {path}")


def load_model(path="classifier.joblib"):
    """Charge un modèle sauvegardé."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Modèle introuvable : {path}")
    return joblib.load(path)


def predict_customer(model, customer, columns=FEATURES):
    """Prédit pour un client (liste de 9 valeurs). 1 = churn, 0 = reste."""
    if len(customer) != len(columns):
        raise ValueError(f"{len(columns)} valeurs attendues, {len(customer)} reçues.")
    return int(model.predict(pd.DataFrame([customer], columns=columns))[0])
