"""
Model training script for crop disease risk prediction.

Business goal: Train multiple supervised models and keep the best one
according to `ROC-AUC` so explainability (SHAP/LIME) is applied to the
most reliable predictor.
"""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


FEATURES = [
    "soil_moisture",
    "temperature",
    "rainfall",
    "humidity",
    "nitrogen_level",
    "pH_level",
    "sunlight_hours",
    "pesticide_used",
    "crop_age_days",
    "region_encoded",
]
TARGET = "disease_risk"


def evaluate_classifier(model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """
    Evaluate a binary classifier.

    WHY: We track `ROC-AUC` alongside accuracy/F1 because it is more robust to
    class imbalance than accuracy alone and aligns with risk ranking quality.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
    }


def main() -> None:
    """Train models and save the best estimator + preprocessing artifacts."""
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "crop_data.csv"
    model_dir = project_root / "model"

    os.makedirs(model_dir, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(f"Missing dataset at {data_path}. Run data/generate_data.py first.")

    print("Loading dataset...", end=" ")
    df = pd.read_csv(data_path)
    print("Done")

    X = df[FEATURES].to_numpy(dtype=float)
    y = df[TARGET].to_numpy(dtype=int)

    print("Splitting into train/test (80/20)...", end=" ")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print("Done")

    print("Fitting StandardScaler... ", end="")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("Done")

    models: dict[str, object] = {}

    print("Training Random Forest...", end=" ")
    rf = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")
    rf.fit(X_train_scaled, y_train)
    models["random_forest"] = rf
    print("Done")

    print("Training XGBoost...", end=" ")
    xgb = XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
    )
    xgb.fit(X_train_scaled, y_train)
    models["xgboost"] = xgb
    print("Done")

    print("Training Logistic Regression...", end=" ")
    lr = LogisticRegression(max_iter=2000, class_weight="balanced", solver="lbfgs")
    lr.fit(X_train_scaled, y_train)
    models["logistic_regression"] = lr
    print("Done")

    print("\nEvaluating models...")
    results: dict[str, dict] = {}
    for name, model in models.items():
        metrics = evaluate_classifier(model, X_test_scaled, y_test)
        results[name] = metrics
        print(
            f"- {name}: accuracy={metrics['accuracy']:.3f}, f1={metrics['f1']:.3f}, roc_auc={metrics['roc_auc']:.3f}"
        )

    best_name = max(results.keys(), key=lambda n: results[n]["roc_auc"])
    best_model = models[best_name]

    print(f"\nBest model by ROC-AUC: {best_name} ({results[best_name]['roc_auc']:.3f})")

    print("Saving best model, scaler, and feature names...", end=" ")
    joblib.dump(best_model, model_dir / "best_model.pkl")
    joblib.dump(scaler, model_dir / "scaler.pkl")
    joblib.dump(FEATURES, model_dir / "feature_names.pkl")
    print("Done")


if __name__ == "__main__":
    main()

