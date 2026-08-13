"""
Flask API for crop disease risk prediction with explainability.

Endpoints:
  - POST /predict: return predicted class + probability
  - POST /explain/shap: return SHAP values for the given input
  - POST /explain/lime: return top LIME features for the given input
  - GET /health: health check
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from flask import Flask, jsonify, request
from lime.lime_tabular import LimeTabularExplainer
from sklearn.model_selection import train_test_split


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


def is_tree_ensemble(model: object) -> bool:
    """Return True if the model is compatible with SHAP TreeExplainer."""
    return hasattr(model, "estimators_") or hasattr(model, "get_booster")


def as_float(value: Any) -> float:
    """Convert a JSON scalar to float and raise ValueError if not possible."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    # Try parsing stringified numbers.
    return float(str(value))


def validate_payload(payload: Any) -> tuple[list[float], list[str]]:
    """
    Validate request JSON and return (values_in_feature_order, errors).

    WHY: Explainability endpoints depend on exact feature ordering; strict
    validation prevents silent mismatches between keys and model inputs.
    """
    if not isinstance(payload, dict):
        return [], ["Request body must be a JSON object with feature fields."]

    missing = [k for k in FEATURES if k not in payload]
    if missing:
        return [], [f"Missing required fields: {', '.join(missing)}"]

    values: list[float] = []
    errors: list[str] = []
    for k in FEATURES:
        try:
            values.append(as_float(payload[k]))
        except Exception:
            errors.append(f"Field `{k}` must be numeric.")

    return values, errors


def build_predict_fn(model) -> Any:
    """Create a predict_proba function compatible with LIME."""
    def _predict_proba(x_scaled: np.ndarray) -> np.ndarray:
        """Predict class probabilities from scaled features (for LIME)."""
        x_scaled = np.asarray(x_scaled, dtype=float)
        return model.predict_proba(x_scaled)

    return _predict_proba


def main() -> None:
    """Run the Flask app with preloaded artifacts."""
    project_root = Path(__file__).resolve().parents[1]
    model_dir = project_root / "model"
    data_path = project_root / "data" / "crop_data.csv"

    if not (model_dir / "best_model.pkl").exists():
        raise FileNotFoundError("Missing model artifacts. Run python model/train.py first.")
    if not data_path.exists():
        raise FileNotFoundError("Missing dataset. Run python data/generate_data.py first.")

    best_model = joblib.load(model_dir / "best_model.pkl")
    scaler = joblib.load(model_dir / "scaler.pkl")
    feature_names = joblib.load(model_dir / "feature_names.pkl")

    # Recreate the training split so LIME perturbation distribution matches what
    # the model saw during training.
    df = pd.read_csv(data_path)
    X = df[FEATURES].to_numpy(dtype=float)
    y = df["disease_risk"].to_numpy(dtype=int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train_scaled = scaler.transform(X_train)

    # Pre-create explainers for better request latency.
    if is_tree_ensemble(best_model):
        shap_explainer = shap.TreeExplainer(best_model)
    else:
        shap_explainer = shap.Explainer(best_model, X_train_scaled)

    lime_explainer = LimeTabularExplainer(
        training_data=X_train_scaled,
        feature_names=feature_names,
        class_names=["low", "high"],
        mode="classification",
        discretize_continuous=True,
        random_state=42,
    )

    predict_fn = build_predict_fn(best_model)

    app = Flask(__name__)

    # Sample curl:
    #
    # curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d '{
    #   "soil_moisture": 35, "temperature": 24, "rainfall": 80, "humidity": 78,
    #   "nitrogen_level": 120, "pH_level": 6.4, "sunlight_hours": 5.5,
    #   "pesticide_used": 0, "crop_age_days": 200, "region_encoded": 2
    # }'
    #
    # curl -X POST http://127.0.0.1:5000/explain/shap -H "Content-Type: application/json" -d '{...}'
    # curl -X POST http://127.0.0.1:5000/explain/lime -H "Content-Type: application/json" -d '{...}'

    @app.get("/health")
    def health() -> Any:
        """Return service health status."""
        return jsonify({"status": "ok"})

    @app.post("/predict")
    def predict() -> Any:
        """Predict disease risk for the given feature input."""
        try:
            payload = request.get_json(silent=True)
            values, errors = validate_payload(payload)
            if errors:
                return jsonify({"error": errors[0]}), 400

            x = np.asarray(values, dtype=float).reshape(1, -1)
            x_scaled = scaler.transform(x)

            proba = best_model.predict_proba(x_scaled)[0, 1]
            pred = int(proba >= 0.5)

            return jsonify(
                {
                    "prediction": {"disease_risk": pred, "probability_high": float(proba)},
                }
            )
        except Exception as e:
            return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

    @app.post("/explain/shap")
    def explain_shap() -> Any:
        """Return SHAP values for a given input."""
        try:
            payload = request.get_json(silent=True)
            values, errors = validate_payload(payload)
            if errors:
                return jsonify({"error": errors[0]}), 400

            x = np.asarray(values, dtype=float).reshape(1, -1)
            x_scaled = scaler.transform(x)

            proba = best_model.predict_proba(x_scaled)[0, 1]
            pred = int(proba >= 0.5)

            if hasattr(shap_explainer, "shap_values"):
                shap_values_raw = shap_explainer.shap_values(x_scaled)
                expected = getattr(shap_explainer, "expected_value", 0.0)
            else:
                sv = shap_explainer(x_scaled)
                shap_values_raw = sv.values
                expected = sv.base_values

            if isinstance(shap_values_raw, list):
                shap_values_vec = shap_values_raw[1][0]
                if isinstance(expected, (list, np.ndarray)):
                    base_value = expected[1]
                else:
                    base_value = expected
            else:
                shap_values_vec = shap_values_raw[0]
                base_value = expected[0] if isinstance(expected, (list, np.ndarray)) else expected

            shap_values_dict = {name: float(val) for name, val in zip(feature_names, shap_values_vec)}

            return jsonify(
                {
                    "prediction": {"disease_risk": pred, "probability_high": float(proba)},
                    "base_value": float(base_value),
                    "shap_values": shap_values_dict,
                }
            )
        except Exception as e:
            return jsonify({"error": f"SHAP explanation failed: {str(e)}"}), 500

    @app.post("/explain/lime")
    def explain_lime() -> Any:
        """Return top LIME features influencing the prediction."""
        try:
            payload = request.get_json(silent=True)
            values, errors = validate_payload(payload)
            if errors:
                return jsonify({"error": errors[0]}), 400

            x = np.asarray(values, dtype=float).reshape(1, -1)
            x_scaled = scaler.transform(x)

            proba = best_model.predict_proba(x_scaled)[0, 1]
            pred = int(proba >= 0.5)

            exp = lime_explainer.explain_instance(
                x_scaled[0],
                predict_fn,
                labels=(1,),
                num_features=10,
            )

            items = exp.as_list(label=1)

            def parse_feature(desc: str) -> str:
                """Best-effort parse of LIME feature text into a feature name."""
                d = desc.strip()
                # LIME bin text can start either with the feature name
                # ("humidity <= 0.23") or with a threshold
                # ("0.01 < humidity <= 0.84"). Prefer substring match.
                for name in feature_names:
                    if name in d:
                        return name
                return d.split(" ")[0]

            parsed = []
            for desc, weight in items:
                parsed.append(
                    {
                        "feature": parse_feature(str(desc)),
                        "weight": float(weight),
                        "description": str(desc),
                    }
                )

            # Top by absolute weight.
            parsed_sorted = sorted(parsed, key=lambda x: abs(x["weight"]), reverse=True)[:5]

            return jsonify(
                {
                    "prediction": {"disease_risk": pred, "probability_high": float(proba)},
                    "top_lime_features": parsed_sorted,
                }
            )
        except Exception as e:
            return jsonify({"error": f"LIME explanation failed: {str(e)}"}), 500

    # Note: for production you would use gunicorn/uwsgi. This is sufficient for local dev.
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)


if __name__ == "__main__":
    main()

