"""
Synthetic crop disease dataset generator.

Business goal: Create a realistic enough dataset so downstream model training and
explanations (SHAP/LIME) reflect typical agricultural risk drivers like humidity,
rainfall, plant age, and pesticide usage.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Compute the sigmoid function element-wise."""
    return 1.0 / (1.0 + np.exp(-x))


def make_disease_risk_probability(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """
    Convert feature thresholds into a risk probability.

    WHY: In real systems, disease risk is rarely purely linear; it is driven by
    threshold-like effects (e.g., high humidity periods) plus smaller continuous
    influences. We approximate that behavior with a log-odds score then sample
    disease presence from the resulting probability.
    """
    region_base = {0: 0.0, 1: 0.15, 2: 0.35, 3: 0.25, 4: 0.45}
    region_term = df["region_encoded"].map(region_base).astype(float).to_numpy()

    humidity = df["humidity"].to_numpy()
    rainfall = df["rainfall"].to_numpy()
    soil_moisture = df["soil_moisture"].to_numpy()
    temperature = df["temperature"].to_numpy()
    sunlight_hours = df["sunlight_hours"].to_numpy()
    pesticide_used = df["pesticide_used"].to_numpy()
    crop_age_days = df["crop_age_days"].to_numpy()
    nitrogen = df["nitrogen_level"].to_numpy()
    pH = df["pH_level"].to_numpy()

    # Threshold-style contributions (step-ish behavior).
    humidity_term = np.where(humidity >= 80, 1.10, np.where(humidity >= 70, 0.60, -0.10))
    rainfall_term = np.where(rainfall >= 120, 0.70, np.where(rainfall >= 60, 0.35, -0.15))
    soil_moisture_term = np.where(soil_moisture >= 50, 0.55, np.where(soil_moisture >= 35, 0.20, -0.10))

    # Most fungal/leaf diseases thrive in "moderately warm" bands.
    temperature_term = np.where(
        (temperature >= 16) & (temperature <= 28),
        0.45,
        np.where((temperature < 10) | (temperature > 32), -0.25, 0.10),
    )

    sunlight_term = np.where(sunlight_hours <= 3.0, 0.60, np.where(sunlight_hours <= 6.0, 0.25, -0.20))

    pesticide_term = np.where(pesticide_used == 1, -0.70, 0.20)

    # Older crops have had more exposure cycles.
    age_term = np.where(crop_age_days >= 240, 0.65, np.where(crop_age_days >= 120, 0.35, -0.15))

    # High nitrogen can increase susceptibility (lush growth); extreme pH stresses.
    nitrogen_term = np.where(nitrogen >= 160, 0.40, np.where(nitrogen >= 110, 0.25, np.where(nitrogen <= 40, -0.10, 0.05)))
    pH_term = np.where((pH <= 5.2) | (pH >= 7.6), 0.35, np.where((pH >= 5.8) & (pH <= 7.0), -0.05, 0.12))

    # Base intercept (controls overall prevalence) + additive noise for realism.
    noise = rng.normal(loc=0.0, scale=0.65, size=len(df))
    intercept = -2.3

    logit = (
        intercept
        + region_term
        + humidity_term
        + rainfall_term
        + soil_moisture_term
        + temperature_term
        + sunlight_term
        + pesticide_term
        + age_term
        + nitrogen_term
        + pH_term
        + noise
    )

    return sigmoid(logit)


def generate_synthetic_crop_dataset(rows: int = 2000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic crop disease dataset.

    Features:
      - soil_moisture (%)
      - temperature (°C)
      - rainfall (mm)
      - humidity (%)
      - nitrogen_level (ppm)
      - pH_level
      - sunlight_hours
      - pesticide_used (0/1)
      - crop_age_days
      - region_encoded (0-4)
    Target:
      - disease_risk (0 = low, 1 = high)
    """
    rng = np.random.default_rng(seed)

    soil_moisture = rng.uniform(10, 65, size=rows).round(1)
    temperature = rng.uniform(5, 36, size=rows).round(1)
    rainfall = rng.uniform(0, 220, size=rows).round(1)
    humidity = rng.uniform(25, 100, size=rows).round(1)
    nitrogen_level = rng.uniform(10, 200, size=rows).round(1)
    pH_level = rng.uniform(4.5, 8.5, size=rows).round(2)
    sunlight_hours = rng.uniform(0, 12, size=rows).round(2)

    # Pesticide adoption is more likely when humidity/rainfall is higher.
    pesticide_prob = sigmoid(-2.0 + 0.02 * humidity + 0.007 * rainfall - 0.03 * sunlight_hours)
    pesticide_used = (rng.random(rows) < pesticide_prob).astype(int)

    crop_age_days = rng.integers(0, 365, size=rows)
    region_encoded = rng.integers(0, 5, size=rows)

    df = pd.DataFrame(
        {
            "soil_moisture": soil_moisture,
            "temperature": temperature,
            "rainfall": rainfall,
            "humidity": humidity,
            "nitrogen_level": nitrogen_level,
            "pH_level": pH_level,
            "sunlight_hours": sunlight_hours,
            "pesticide_used": pesticide_used,
            "crop_age_days": crop_age_days,
            "region_encoded": region_encoded,
        }
    )

    risk_probability = make_disease_risk_probability(df, rng=rng)
    disease_risk = (rng.random(rows) < risk_probability).astype(int)
    df["disease_risk"] = disease_risk

    return df


def main() -> None:
    """Generate and save `data/crop_data.csv` for model training."""
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"
    out_path = data_dir / "crop_data.csv"

    os.makedirs(data_dir, exist_ok=True)

    print("Generating synthetic crop dataset (2000 rows)...", end=" ")
    df = generate_synthetic_crop_dataset(rows=2000, seed=42)
    df.to_csv(out_path, index=False)
    high_rate = float(df["disease_risk"].mean())
    print(f"Done (high risk rate: {high_rate:.2%})")


if __name__ == "__main__":
    main()

