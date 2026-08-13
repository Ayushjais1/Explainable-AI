"""
SHAP explanations for the crop disease risk prediction model.

Business goal: Provide explainable evidence for why the model predicts high vs
low disease risk, both globally (feature importance) and locally (per-sample
attribution).
"""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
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
    # RandomForestClassifier exposes `estimators_`, xgboost exposes `get_booster()`.
    return hasattr(model, "estimators_") or hasattr(model, "get_booster")


def save_matplotlib_figure(output_path: Path, title: str | None = None) -> None:
    """Save the current matplotlib figure at the required DPI."""
    if title:
        plt.gcf().suptitle(title)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    """Compute SHAP values and generate required plots."""
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "crop_data.csv"
    model_dir = project_root / "model"
    output_dir = project_root / "outputs" / "shap"
    os.makedirs(output_dir, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(f"Missing dataset at {data_path}. Run data/generate_data.py first.")

    if not (model_dir / "best_model.pkl").exists():
        raise FileNotFoundError(f"Missing model artifacts in {model_dir}. Run model/train.py first.")

    print("Loading model + scaler + feature names for SHAP...", end=" ")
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
    X_test_scaled = scaler.transform(X_test)
    X_train_scaled = scaler.transform(X_train)
    print("Done")

    print("Computing SHAP values...", end=" ")
    if is_tree_ensemble(best_model):
        explainer = shap.TreeExplainer(best_model)
        shap_values_raw = explainer.shap_values(X_test_scaled)
        expected_value = explainer.expected_value
    else:
        # Fallback for non-tree models (e.g., logistic regression). This keeps the
        # project runnable even if the best model isn't a tree ensemble.
        explainer = shap.Explainer(best_model, X_train_scaled)
        shap_values_raw = explainer(X_test_scaled).values
        expected_value = explainer(X_test_scaled).base_values

    # Handle binary-class SHAP output formats.
    if isinstance(shap_values_raw, list):
        shap_values = shap_values_raw[1]
        if isinstance(expected_value, (list, np.ndarray)):
            expected_value = expected_value[1]
    else:
        shap_values = shap_values_raw
        if isinstance(expected_value, np.ndarray) and expected_value.ndim > 0:
            expected_value = expected_value[0]

    shap_values = np.asarray(shap_values)
    expected_value = float(np.asarray(expected_value))
    print("Done")

    # 1) Global summary plot (beeswarm).
    print("Saving SHAP summary (beeswarm) plot...", end=" ")
    shap.summary_plot(
        shap_values,
        X_test_scaled,
        feature_names=feature_names,
        show=False,
        max_display=10,
    )
    ax = plt.gca()
    ax.set_xlabel("SHAP value (impact on model output)")
    save_matplotlib_figure(output_dir / "shap_summary_beeswarm.png", title="SHAP Summary (Beeswarm)")
    print("Done")

    # 2) Bar plot - mean absolute SHAP values.
    print("Saving SHAP bar plot (mean |SHAP|)...", end=" ")
    shap.summary_plot(
        shap_values,
        X_test_scaled,
        feature_names=feature_names,
        plot_type="bar",
        show=False,
        max_display=10,
    )
    ax = plt.gca()
    ax.set_xlabel("Mean absolute SHAP value")
    save_matplotlib_figure(output_dir / "shap_bar_mean_abs.png", title="SHAP Feature Importance (Mean |SHAP|)")
    print("Done")

    # Compute top features once for later plots.
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    top_feature_indices = np.argsort(mean_abs)[::-1]
    top2 = [feature_names[i] for i in top_feature_indices[:2]]

    # 3) Waterfall plot for first 3 test samples.
    print("Saving SHAP waterfall plots for first 3 samples...", end=" ")
    first_k = min(3, shap_values.shape[0])
    for i in range(first_k):
        exp = shap.Explanation(
            values=shap_values[i],
            base_values=expected_value,
            data=X_test_scaled[i],
            feature_names=feature_names,
        )
        shap.plots.waterfall(exp, show=False, max_display=10)
        ax = plt.gca()
        ax.set_xlabel("Contribution to SHAP value")
        save_matplotlib_figure(output_dir / f"shap_waterfall_sample_{i}.png", title=f"SHAP Waterfall - Sample {i}")
    print("Done")

    # 4) Dependence plot for top 2 features.
    print("Saving SHAP dependence plots for top 2 features...", end=" ")
    for feat in top2:
        shap.dependence_plot(
            feat,
            shap_values,
            X_test_scaled,
            feature_names=feature_names,
            show=False,
        )
        ax = plt.gca()
        ax.set_xlabel(f"{feat} value (standardized)")
        ax.set_ylabel("SHAP value")
        save_matplotlib_figure(output_dir / f"shap_dependence_{feat}.png", title=f"SHAP Dependence - {feat}")
    print("Done")

    # Print top 5 most important features by mean absolute SHAP.
    print("Top 5 important features (by mean |SHAP|):")
    mean_shap = np.mean(shap_values, axis=0)
    for idx in top_feature_indices[:5]:
        print(
            f"- {feature_names[idx]}: mean SHAP={mean_shap[idx]:.4f} (mean |SHAP|={mean_abs[idx]:.4f})"
        )


if __name__ == "__main__":
    main()

