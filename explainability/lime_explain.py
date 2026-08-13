"""
LIME explanations for crop disease risk predictions.

Business goal: Provide human-readable, instance-level explanations using local
surrogates. This complements SHAP's additive feature attributions by showing
how small feature perturbations influence the predicted risk.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
import shap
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
TARGET = "disease_risk"


def is_tree_ensemble(model: object) -> bool:
    """Return True if the model is compatible with SHAP TreeExplainer."""
    return hasattr(model, "estimators_") or hasattr(model, "get_booster")


def extract_feature_name(lime_feature_desc: str, feature_names: list[str]) -> str:
    """
    Extract the feature name from LIME's textual bin description.

    Example LIME strings may look like: "humidity <= 0.23" or "pH_level > 0.10".
    We return the feature name prefix that matches `feature_names`.
    """
    desc = lime_feature_desc.strip()
    # LIME bin strings are inconsistent: they may start with the feature name
    # ("humidity <= 0.23") OR start with a threshold ("0.01 < humidity <= 0.84").
    # We therefore extract by substring match first.
    for name in feature_names:
        if name in desc:
            return name

    # Fallback: use the first token (best effort).
    return desc.split(" ")[0]


def choose_sample_indices(test_probs: np.ndarray) -> dict[str, int]:
    """
    Choose indices for high-risk, low-risk, and borderline samples.

    WHY: The three samples are meant to cover distinct explanation regimes:
      - high-risk: strongest positive prediction
      - low-risk: strongest negative prediction
      - borderline: decision boundary (probability near 0.5)
    """
    high_idx = int(np.argmax(test_probs))
    low_idx = int(np.argmin(test_probs))

    borderline_idx = int(np.argmin(np.abs(test_probs - 0.5)))

    # Avoid duplicates; if the closest-to-0.5 is already used, take the next best.
    used = {high_idx, low_idx}
    if borderline_idx in used:
        candidates = np.argsort(np.abs(test_probs - 0.5))
        borderline_idx = int(next(idx for idx in candidates if int(idx) not in used))

    return {"high": high_idx, "low": low_idx, "borderline": borderline_idx}


def main() -> None:
    """Generate LIME explanations and compare against SHAP."""
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "crop_data.csv"
    model_dir = project_root / "model"
    output_dir = project_root / "outputs" / "lime"
    os.makedirs(output_dir, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(f"Missing dataset at {data_path}. Run data/generate_data.py first.")
    if not (model_dir / "best_model.pkl").exists():
        raise FileNotFoundError(f"Missing model artifacts in {model_dir}. Run model/train.py first.")

    print("Loading model + scaler + data for LIME...", end=" ")
    best_model = joblib.load(model_dir / "best_model.pkl")
    scaler = joblib.load(model_dir / "scaler.pkl")
    feature_names = joblib.load(model_dir / "feature_names.pkl")
    df = pd.read_csv(data_path)
    print("Done")

    X = df[FEATURES].to_numpy(dtype=float)
    y = df[TARGET].to_numpy(dtype=int)

    print("Preparing the same train/test split as training...", end=" ")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("Done")

    def predict_proba_fn(x_scaled: np.ndarray) -> np.ndarray:
        """Predict class probabilities for LIME perturbations (expects scaled inputs)."""
        return best_model.predict_proba(np.asarray(x_scaled, dtype=float))

    print("Selecting representative samples (high/low/borderline)...", end=" ")
    test_probs = best_model.predict_proba(X_test_scaled)[:, 1]
    chosen = choose_sample_indices(test_probs)
    print("Done")

    # Create LIME explainer over the scaled feature space so it matches model input.
    # WHY: The model was trained on standardized features; LIME must perturb in the
    # same space to stay faithful.
    print("Fitting LIME tabular explainer...", end=" ")
    explainer = LimeTabularExplainer(
        training_data=X_train_scaled,
        feature_names=feature_names,
        class_names=["low", "high"],
        mode="classification",
        discretize_continuous=True,
        random_state=42,
    )
    print("Done")

    sample_map = [
        (0, "high", chosen["high"]),
        (1, "low", chosen["low"]),
        (2, "borderline", chosen["borderline"]),
    ]

    # For SHAP-vs-LIME comparison we compute SHAP values for all test points once.
    print("Computing SHAP values for comparison (same test split)...", end=" ")
    if is_tree_ensemble(best_model):
        shap_explainer = shap.TreeExplainer(best_model)
        shap_values_raw = shap_explainer.shap_values(X_test_scaled)
        expected_value = shap_explainer.expected_value
    else:
        shap_explainer = shap.Explainer(best_model, X_train_scaled)
        shap_values_raw = shap_explainer(X_test_scaled).values
        expected_value = shap_explainer(X_test_scaled).base_values

    if isinstance(shap_values_raw, list):
        shap_values = np.asarray(shap_values_raw[1])
    else:
        shap_values = np.asarray(shap_values_raw)
    print("Done")

    # Helper to get SHAP top features for a sample.
    def shap_top_features(sample_idx: int, k: int = 5) -> list[str]:
        """Return top SHAP features by absolute contribution for a given sample."""
        vals = shap_values[sample_idx]
        order = np.argsort(np.abs(vals))[::-1][:k]
        return [feature_names[i] for i in order]

    print("\nGenerating LIME explanations and printing top drivers...\n")
    for file_idx, label, test_index in sample_map:
        prob = float(test_probs[test_index])
        pred_class = int(prob >= 0.5)

        print(f"Sample {file_idx} ({label}): test_index={test_index}, model P(high)={prob:.3f}, pred={pred_class}")

        exp = explainer.explain_instance(
            X_test_scaled[test_index],
            predict_proba_fn,
            labels=(1,),
            num_features=10,
        )

        out_html = output_dir / f"sample_{file_idx}_explanation.html"
        exp.save_to_file(str(out_html))

        # LIME as_list gives tuples: (feature_description, weight)
        lime_items = exp.as_list(label=1)
        # Parse to feature names and sort by absolute weight.
        parsed = []
        for desc, weight in lime_items:
            fname = extract_feature_name(str(desc), feature_names)
            parsed.append((fname, float(weight), str(desc)))
        parsed_sorted = sorted(parsed, key=lambda t: abs(t[1]), reverse=True)

        top5 = parsed_sorted[:5]
        print("Top 5 LIME-influencing features:")
        for fname, weight, desc in top5:
            sign = "+" if weight >= 0 else "-"
            print(f" - {fname}: {sign}{abs(weight):.4f} (bin: {desc})")

        # SHAP vs LIME agreement/disagreement for this sample.
        shap_top5 = shap_top_features(test_index, k=5)
        lime_top5 = [t[0] for t in top5]

        overlap = sorted(set(shap_top5).intersection(set(lime_top5)))
        if not overlap:
            print(f"SHAP vs LIME overlap: 0 features")
        else:
            # Compare direction: SHAP sign for feature vs LIME weight sign.
            lime_weight_map = {fname: w for fname, w, _ in top5}
            sign_matches = 0
            for fname in overlap:
                f_idx = feature_names.index(fname)
                shap_sign = 1 if shap_values[test_index, f_idx] >= 0 else -1
                lime_sign = 1 if lime_weight_map[fname] >= 0 else -1
                if shap_sign == lime_sign:
                    sign_matches += 1

            print(f"SHAP vs LIME overlap: {len(overlap)} features; sign matches: {sign_matches}/{len(overlap)}")
            disagree_features = []
            for fname in overlap:
                f_idx = feature_names.index(fname)
                shap_sign = 1 if shap_values[test_index, f_idx] >= 0 else -1
                lime_sign = 1 if lime_weight_map[fname] >= 0 else -1
                if shap_sign != lime_sign:
                    disagree_features.append(fname)
            if disagree_features:
                print(f"Disagreeing features: {', '.join(disagree_features)}")

        print(f"Saved LIME HTML: {out_html.relative_to(project_root)}\n")

    print("LIME explanations completed")


if __name__ == "__main__":
    main()

