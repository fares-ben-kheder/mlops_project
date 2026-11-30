"""
main.py : exécute les étapes du pipeline via des arguments CLI.
"""

import argparse
import os
import shutil
import time

from model_pipeline import (
    evaluate_model,
    load_model,
    predict_customer,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML - Churn")
    parser.add_argument("--data", default=DATA_PATH, help="chemin du CSV")
    parser.add_argument("--model", default=MODEL_PATH, help="chemin du modèle")
    parser.add_argument("--prepare", action="store_true", help="préparer les données")
    parser.add_argument("--train", action="store_true", help="entraîner et sauvegarder")
    parser.add_argument(
        "--save", action="store_true", help="archiver le modèle (copie datée)"
    )
    parser.add_argument(
        "--load", action="store_true", help="charger le modèle sauvegardé"
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="évaluer le modèle sauvegardé"
    )
    parser.add_argument(
        "--predict", action="store_true", help="prédire un client exemple"
    )
    parser.add_argument("--all", action="store_true", help="train + evaluate")
    args = parser.parse_args()

    if not any(
        [
            args.prepare,
            args.train,
            args.save,
            args.load,
            args.evaluate,
            args.predict,
            args.all,
        ]
    ):
        parser.print_help()
        return

    if args.prepare:
        print("== Préparation des données ==")
        x_train, x_test, y_train, y_test = prepare_data(args.data)
        print("x_train:", x_train.shape, "x_test:", x_test.shape)

    if args.train or args.all:
        print("== Préparation des données ==")
        x_train, _, y_train, _ = prepare_data(args.data)
        print("== Entraînement ==")
        model = train_model(x_train, y_train)
        save_model(model, args.model)

    if args.save:
        os.makedirs("models", exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        dest = f"models/classifier_{stamp}.joblib"
        shutil.copy(args.model, dest)
        print("Modèle archivé dans", dest)

    if args.load:
        model = load_model(args.model)
        print("Modèle chargé :", type(model).__name__)

    if args.evaluate or args.all:
        if args.all:
            print("== Évaluation ==")
        _, x_test, _, y_test = prepare_data(args.data)
        evaluate_model(load_model(args.model), x_test, y_test)

    if args.predict:
        model = load_model(args.model)
        customer = [850, 0, 43, 2, 125510.82, 1, 1, 1, 79084.10]
        print(
            "Prédiction (1 = churn, 0 = reste) :",
            predict_customer(model, customer),
        )


if __name__ == "__main__":
    main()
