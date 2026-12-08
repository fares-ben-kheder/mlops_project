"""
model_pipeline.py
Pipeline ML modulaire pour la prédiction du churn (Churn_Modelling.csv).
"""

import os

import tempfile
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

# Configuration MLflow
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = "churn_prediction"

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


def setup_mlflow():
    """Connecte le code au serveur MLflow."""
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)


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
    """Entraîne un RandomForestClassifier et le suit avec MLflow."""
    setup_mlflow()
    with mlflow.start_run(run_name="random_forest") as run:
        model = RandomForestClassifier(random_state=random_state)
        model.fit(x_train, y_train)

        mlflow.log_param("n_estimators", model.n_estimators)
        mlflow.log_param("max_depth", model.max_depth)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("n_train_samples", len(x_train))

        mlflow.sklearn.log_model(
            sk_model=model,
            name="random_forest_model",
            input_example=x_train.head(3),
            serialization_format="cloudpickle",
        )
        # L'identifiant du run est sauvegardé avec le modèle
        model.mlflow_run_id_ = run.info.run_id
    return model


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle et enregistre métriques et rapport dans MLflow."""
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"Accuracy : {accuracy * 100:.2f} %")
    print("Matrice de confusion :")
    print(matrix)
    print(report)

    setup_mlflow()
    with mlflow.start_run(run_id=getattr(model, "mlflow_run_id_", None)):
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision_score(y_test, y_pred))
        mlflow.log_metric("recall", recall_score(y_test, y_pred))
        mlflow.log_metric("f1_score", f1_score(y_test, y_pred))

        # Rapport d'évaluation enregistré comme artefact
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "evaluation_report.txt")
            with open(path, "w", encoding="utf-8") as file:
                file.write(f"Matrice de confusion :\n{matrix}\n\n{report}")
            mlflow.log_artifact(path)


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
