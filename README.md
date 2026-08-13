# Crop Disease Risk Prediction (Explainable AI)

This project trains a disease-risk classifier on a synthetic crop dataset and generates **explainable AI** outputs using **SHAP** and **LIME**.  
It also exposes a small **Flask API** for prediction and explanation.

## Project Structure

- `data/generate_data.py` generates `data/crop_data.csv`
- `model/train.py` trains 3 models and saves the best one
- `explainability/shap_explain.py` creates SHAP plots under `outputs/shap/`
- `explainability/lime_explain.py` creates LIME HTML files under `outputs/lime/`
- `app/app.py` serves a Flask API with `/predict`, `/explain/shap`, and `/explain/lime`

## Setup

1. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

2. Ensure you run commands from the `xai-crop-project/` folder:
   ```bash
   cd xai-crop-project
   ```

3. (Recommended) Activate the virtual environment so imports like `shap` work:
   ```bash
   # Windows PowerShell
   .\.venv\Scripts\Activate.ps1
   ```

## Run End-to-End (Required Order)

The entire project runs in sequence with:

```bash
python data/generate_data.py && python model/train.py && python explainability/shap_explain.py && python explainability/lime_explain.py
```

What you should get:
- `data/crop_data.csv`
- `model/best_model.pkl`, `model/scaler.pkl`, `model/feature_names.pkl`
- `outputs/shap/*.png`
- `outputs/lime/sample_0_explanation.html`, `outputs/lime/sample_1_explanation.html`, `outputs/lime/sample_2_explanation.html`

## Flask API

Start the API:

```bash
python app/app.py
```

### Test the API (Step by Step)

1. Open the health check in your browser:
   - `http://127.0.0.1:5000/health`

2. If you open `http://127.0.0.1:5000/` (the root `/`), you will get **“Not Found”** because the app intentionally doesn’t define a `/` route.

3. Use the same JSON payload for all `POST` endpoints:
   ```json
   {
     "soil_moisture": 35,
     "temperature": 24,
     "rainfall": 80,
     "humidity": 78,
     "nitrogen_level": 120,
     "pH_level": 6.4,
     "sunlight_hours": 5.5,
     "pesticide_used": 0,
     "crop_age_days": 200,
     "region_encoded": 2
   }
   ```

4. Test endpoints with curl:
   - Health check:
     ```bash
     curl http://127.0.0.1:5000/health
     ```
   - Predict:
     ```bash
     curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d '{
       "soil_moisture": 35, "temperature": 24, "rainfall": 80, "humidity": 78,
       "nitrogen_level": 120, "pH_level": 6.4, "sunlight_hours": 5.5,
       "pesticide_used": 0, "crop_age_days": 200, "region_encoded": 2
     }'
     ```
   - SHAP explanation:
     ```bash
     curl -X POST http://127.0.0.1:5000/explain/shap -H "Content-Type: application/json" -d '{
       "soil_moisture": 35, "temperature": 24, "rainfall": 80, "humidity": 78,
       "nitrogen_level": 120, "pH_level": 6.4, "sunlight_hours": 5.5,
       "pesticide_used": 0, "crop_age_days": 200, "region_encoded": 2
     }'
     ```
   - LIME explanation:
     ```bash
     curl -X POST http://127.0.0.1:5000/explain/lime -H "Content-Type: application/json" -d '{
       "soil_moisture": 35, "temperature": 24, "rainfall": 80, "humidity": 78,
       "nitrogen_level": 120, "pH_level": 6.4, "sunlight_hours": 5.5,
       "pesticide_used": 0, "crop_age_days": 200, "region_encoded": 2
     }'
     ```

### Sample Prediction Request

```bash
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d '{
  "soil_moisture": 35,
  "temperature": 24,
  "rainfall": 80,
  "humidity": 78,
  "nitrogen_level": 120,
  "pH_level": 6.4,
  "sunlight_hours": 5.5,
  "pesticide_used": 0,
  "crop_age_days": 200,
  "region_encoded": 2
}'
```

### Sample Prediction Response

```json
{
  "prediction": {
    "disease_risk": 1,
    "probability_high": 0.72
  }
}
```

## What the SHAP Plots Tell Us

1. **Summary plot (beeswarm)**  
   Shows how each feature affects the model across the whole test set. Points spread to indicate how strongly a feature can push predictions up or down.

2. **Bar plot (mean absolute SHAP values)**  
   Ranks features by overall importance (average magnitude of their contribution), ignoring whether the contribution is positive or negative.

3. **Waterfall plot (first 3 samples)**  
   Breaks down one prediction into a sequence: starting from the baseline (`base_value`), each feature adds/subtracts contribution, and the sum lands at the model’s final output for that specific sample.

4. **Dependence plot (top 2 features)**  
   Shows how a feature’s value relates to its SHAP contribution. This helps you see non-linear patterns and interaction effects (even if interactions are subtle).

## SHAP vs LIME — When to Use Which

**Use SHAP when:**
- You want **consistent, additive explanations** with both global and local interpretability.
- You care about ranking features by importance across the dataset.
- You need explanations that are usually more stable across runs (given the same model/input).

**Use LIME when:**
- You want **human-readable, local “why”** explanations as if the model were a simple model near the specific instance.
- You want to see explanations in terms of feature bins/ranges.
- You are comfortable with small variability (LIME is a local surrogate and can vary with sampling settings).

In this project, SHAP and LIME are compared on the same 3 samples to show where they agree/disagree.

