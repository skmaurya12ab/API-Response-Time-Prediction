"""
main.py
=======
Runs the complete API Response Time Prediction pipeline end-to-end:

    1. Generate synthetic dataset
    2. Load + summarize + clean data
    3. Exploratory Data Analysis (saves plots to images/)
    4. Feature engineering
    5. Preprocessing (encoding, scaling, train/test split)
    6. Train & compare 5 regression models
    7. Evaluate the best model (saves diagnostic plots to images/)
    8. Save the best model + supporting artifacts to models/
    9. Save the model comparison table to reports/

Run with:  python main.py   (from the project root)
"""

from __future__ import annotations

import json
import os
import pickle
import sys

import pandas as pd

# Make src/ importable regardless of the current working directory.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_generator import generate_dataset          # noqa: E402
from data_cleaning import clean_data, summarize       # noqa: E402
from eda import run_eda                               # noqa: E402
from feature_engineering import engineer_features     # noqa: E402
from preprocessing import encode_features, split_and_scale, TARGET_COL  # noqa: E402
from model_training import train_and_compare, select_best_model, save_model  # noqa: E402
from model_evaluation import run_model_evaluation     # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
IMAGES_DIR = os.path.join(ROOT, "images")
MODELS_DIR = os.path.join(ROOT, "models")
REPORTS_DIR = os.path.join(ROOT, "reports")

for d in (DATA_DIR, IMAGES_DIR, MODELS_DIR, REPORTS_DIR):
    os.makedirs(d, exist_ok=True)


def main() -> None:
    print("=" * 70)
    print("STEP 1: GENERATING SYNTHETIC DATASET")
    print("=" * 70)
    raw_df = generate_dataset(n_rows=55_000)
    raw_path = os.path.join(DATA_DIR, "api_response_data.csv")
    raw_df.to_csv(raw_path, index=False)
    print(f"Saved raw dataset: {raw_path} ({len(raw_df):,} rows)")

    print("\n" + "=" * 70)
    print("STEP 2: DATA LOADING, SUMMARY & CLEANING")
    print("=" * 70)
    summarize(raw_df)
    clean_df = clean_data(raw_df)
    clean_path = os.path.join(DATA_DIR, "api_response_data_clean.csv")
    clean_df.to_csv(clean_path, index=False)
    print(f"Saved cleaned dataset: {clean_path} ({len(clean_df):,} rows)")

    print("\n" + "=" * 70)
    print("STEP 3: EXPLORATORY DATA ANALYSIS")
    print("=" * 70)
    run_eda(clean_df, out_dir=IMAGES_DIR)

    print("\n" + "=" * 70)
    print("STEP 4: FEATURE ENGINEERING")
    print("=" * 70)
    engineered_df = engineer_features(clean_df)
    engineered_path = os.path.join(DATA_DIR, "api_response_data_engineered.csv")
    engineered_df.to_csv(engineered_path, index=False)
    print(f"Saved engineered dataset: {engineered_path}")

    print("\n" + "=" * 70)
    print("STEP 5: PREPROCESSING (ENCODING, SCALING, SPLIT)")
    print("=" * 70)
    encoded_df = encode_features(engineered_df)
    X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler = split_and_scale(encoded_df)
    feature_columns = X_train.columns.tolist()

    print("\n" + "=" * 70)
    print("STEP 6: MODEL TRAINING & COMPARISON")
    print("=" * 70)
    comparison_df, fitted_models, predictions = train_and_compare(
        X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled
    )
    print("\nModel comparison table:")
    print(comparison_df.to_string(index=False))
    comparison_df.to_csv(os.path.join(REPORTS_DIR, "model_comparison.csv"), index=False)

    best_name, best_model = select_best_model(comparison_df, fitted_models)
    best_pred = predictions[best_name]

    print("\n" + "=" * 70)
    print("STEP 7: EVALUATING THE BEST MODEL (VISUAL REPORTS)")
    print("=" * 70)
    imp_df = run_model_evaluation(
        y_test, best_pred, best_model, feature_columns, best_name, out_dir=IMAGES_DIR
    )
    if imp_df is not None:
        imp_df.to_csv(os.path.join(REPORTS_DIR, "feature_importance.csv"), index=False)

    print("\n" + "=" * 70)
    print("STEP 8: SAVING MODEL ARTIFACTS")
    print("=" * 70)
    model_path = os.path.join(MODELS_DIR, "best_model.pkl")
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    columns_path = os.path.join(MODELS_DIR, "feature_columns.pkl")
    save_model(best_model, model_path, scaler=scaler, scaler_path=scaler_path,
               feature_columns=feature_columns, columns_path=columns_path)

    # Save defaults for the fields the prediction CLI does NOT collect
    # (day_of_week, server_region, server_load, disk_io_percent,
    # thread_count) so /app/predict_cli.py can build a complete feature
    # row from partial user input. Medians/modes come from the training data.
    defaults = {
        "day_of_week": int(engineered_df["day_of_week"].map(
            {d: i for i, d in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])}
        ).mode()[0]),
        "server_region": engineered_df["server_region"].mode()[0],
        "server_load": float(engineered_df["server_load"].median()),
        "disk_io_percent": float(engineered_df["disk_io_percent"].median()),
        "thread_count": float(engineered_df["thread_count"].median()),
    }
    with open(os.path.join(MODELS_DIR, "inference_defaults.pkl"), "wb") as f:
        pickle.dump(defaults, f)
    print(f"Inference defaults saved -> {os.path.join(MODELS_DIR, 'inference_defaults.pkl')}")

    # Save response-time quantile thresholds used to map a numeric
    # prediction to a human-readable performance category.
    quantiles = engineered_df[TARGET_COL].quantile([0.20, 0.45, 0.70, 0.90]).tolist()
    metadata = {
        "best_model_name": best_name,
        "uses_scaling": best_name == "Linear Regression",
        "performance_thresholds_ms": {
            "excellent_below": round(quantiles[0], 1),
            "good_below": round(quantiles[1], 1),
            "moderate_below": round(quantiles[2], 1),
            "slow_below": round(quantiles[3], 1),
        },
        "test_set_metrics": comparison_df.iloc[0].to_dict(),
    }
    with open(os.path.join(MODELS_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved -> {os.path.join(MODELS_DIR, 'metadata.json')}")
    print("\nPerformance category thresholds (ms):", metadata["performance_thresholds_ms"])

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(f"Best model: {best_name}")
    print(comparison_df.to_string(index=False))


if __name__ == "__main__":
    main()
