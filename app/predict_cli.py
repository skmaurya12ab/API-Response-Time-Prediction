"""
predict_cli.py
===============
Interactive command-line prediction tool.

The user enters the 11 request/server metrics the project spec requires
(CPU usage, memory usage, active users, request size, response size,
DB query time, network latency, cache hit rate, request method, API
endpoint, time of day). Five fields used during training but NOT
collected here (day_of_week, server_region, server_load, disk_io_percent,
thread_count) are filled in with sensible defaults learned from the
training data (see models/inference_defaults.pkl) -- exactly the kind
of "unknown context" situation a real inference-time service faces.

Run with:  python app/predict_cli.py   (from the project root)
"""

from __future__ import annotations

import json
import os
import pickle
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from feature_engineering import engineer_features        # noqa: E402
from preprocessing import NUMERIC_COLS_TO_SCALE           # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")

VALID_METHODS = ["GET", "POST", "PUT", "DELETE"]
VALID_ENDPOINTS = ["auth", "search", "read", "write", "file_upload", "analytics", "health_check"]


# ----------------------------------------------------------------------
# Artifact loading
# ----------------------------------------------------------------------
def load_artifacts() -> dict:
    """Load every artifact main.py saved during training."""
    with open(os.path.join(MODELS_DIR, "best_model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "scaler.pkl"), "rb") as f:
        scaler = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "feature_columns.pkl"), "rb") as f:
        feature_columns = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "inference_defaults.pkl"), "rb") as f:
        defaults = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "metadata.json"), "r") as f:
        metadata = json.load(f)
    return {
        "model": model,
        "scaler": scaler,
        "feature_columns": feature_columns,
        "defaults": defaults,
        "metadata": metadata,
    }


# ----------------------------------------------------------------------
# Input collection with validation
# ----------------------------------------------------------------------
def _prompt_float(label: str, low: float, high: float) -> float:
    while True:
        try:
            value = float(input(f"{label} [{low}-{high}]: ").strip())
            if not (low <= value <= high):
                print(f"  -> Please enter a value between {low} and {high}.")
                continue
            return value
        except ValueError:
            print("  -> Please enter a valid number.")


def _prompt_int(label: str, low: int, high: int) -> int:
    while True:
        try:
            value = int(input(f"{label} [{low}-{high}]: ").strip())
            if not (low <= value <= high):
                print(f"  -> Please enter a whole number between {low} and {high}.")
                continue
            return value
        except ValueError:
            print("  -> Please enter a valid whole number.")


def _prompt_choice(label: str, choices: list[str]) -> str:
    choices_display = "/".join(choices)
    while True:
        value = input(f"{label} ({choices_display}): ").strip().upper()
        # Match case-insensitively against the canonical choice list.
        for choice in choices:
            if value == choice.upper():
                return choice
        print(f"  -> Please enter one of: {choices_display}")


def collect_user_input() -> dict:
    """Prompt the user for the 11 request-time inputs the spec requires."""
    print("\nEnter the request/server metrics below.\n")
    return {
        "cpu_usage_percent": _prompt_float("CPU Usage (%)", 0, 100),
        "memory_usage_percent": _prompt_float("Memory Usage (%)", 0, 100),
        "active_users": _prompt_int("Active Users", 0, 20000),
        "request_size_kb": _prompt_float("Request Size (KB)", 0, 10000),
        "response_size_kb": _prompt_float("Response Size (KB)", 0, 20000),
        "db_query_time_ms": _prompt_float("Database Query Time (ms)", 0, 10000),
        "network_latency_ms": _prompt_float("Network Latency (ms)", 0, 5000),
        "cache_hit_rate_percent": _prompt_float("Cache Hit Rate (%)", 0, 100),
        "request_method": _prompt_choice("Request Method", VALID_METHODS),
        "api_endpoint_category": _prompt_choice("API Endpoint", VALID_ENDPOINTS),
        "time_of_day_hour": _prompt_int("Time of Day (0-23 hour)", 0, 23),
    }


# ----------------------------------------------------------------------
# Feature construction (mirrors training exactly, reusing the same
# engineer_features() function so there is a single source of truth
# for how derived features are computed)
# ----------------------------------------------------------------------
def build_feature_row(user_input: dict, artifacts: dict) -> pd.DataFrame:
    defaults = artifacts["defaults"]
    feature_columns = artifacts["feature_columns"]

    # 1. Assemble a single-row DataFrame with every RAW column the
    #    training pipeline saw, mixing user input with saved defaults
    #    for the columns this CLI doesn't collect.
    raw_row = {
        **user_input,
        "day_of_week": defaults["day_of_week"],  # already ordinal-encoded (0=Mon..6=Sun)
        "server_region": defaults["server_region"],
        "server_load": defaults["server_load"],
        "disk_io_percent": defaults["disk_io_percent"],
        "thread_count": defaults["thread_count"],
    }
    raw_df = pd.DataFrame([raw_row])

    # 2. Run the exact same feature engineering used at training time.
    engineered = engineer_features(raw_df)

    # 3. Manually one-hot encode request_method / api_endpoint_category /
    #    server_region to match the exact dummy columns the model was
    #    trained on (day_of_week is already ordinal, not one-hot).
    final_row = {col: 0 for col in feature_columns}
    for col in feature_columns:
        if col in engineered.columns:
            final_row[col] = engineered.iloc[0][col]

    one_hot_prefixes = {
        "request_method": engineered.iloc[0]["request_method"],
        "api_endpoint_category": engineered.iloc[0]["api_endpoint_category"],
        "server_region": engineered.iloc[0]["server_region"],
    }
    for prefix, chosen_value in one_hot_prefixes.items():
        dummy_col = f"{prefix}_{chosen_value}"
        if dummy_col in final_row:
            final_row[dummy_col] = 1
        # if chosen_value was the "drop_first" baseline category, every
        # dummy column for that group correctly stays 0.

    final_df = pd.DataFrame([final_row])[feature_columns]  # enforce exact training column order
    return final_df


def predict_response_time(final_df: pd.DataFrame, artifacts: dict) -> float:
    model = artifacts["model"]
    scaler = artifacts["scaler"]
    feature_columns = artifacts["feature_columns"]

    if artifacts["metadata"]["uses_scaling"]:
        # Only Linear Regression needs scaled inputs; tree ensembles don't.
        scaled_df = final_df.copy()
        cols_present = [c for c in NUMERIC_COLS_TO_SCALE if c in feature_columns]
        scaled_df[cols_present] = scaler.transform(final_df[cols_present])
        prediction = model.predict(scaled_df)[0]
    else:
        prediction = model.predict(final_df)[0]

    return max(float(prediction), 0.0)  # response time can never be negative


def categorize_performance(predicted_ms: float, thresholds: dict) -> str:
    """Map a numeric prediction to a human-readable performance category
    using quantile-based thresholds computed from the training data
    distribution (see main.py, Step 8)."""
    if predicted_ms < thresholds["excellent_below"]:
        return "Excellent"
    elif predicted_ms < thresholds["good_below"]:
        return "Good"
    elif predicted_ms < thresholds["moderate_below"]:
        return "Moderate"
    elif predicted_ms < thresholds["slow_below"]:
        return "Slow"
    else:
        return "Critical"


# ----------------------------------------------------------------------
# Main interactive loop
# ----------------------------------------------------------------------
def main() -> None:
    print("=" * 60)
    print("  API RESPONSE TIME PREDICTOR")
    print("=" * 60)

    try:
        artifacts = load_artifacts()
    except FileNotFoundError as e:
        print(f"\nError: could not find a required model artifact ({e}).")
        print("Run `python main.py` from the project root first to train the model.")
        return

    print(f"Loaded model: {artifacts['metadata']['best_model_name']}")

    while True:
        try:
            user_input = collect_user_input()
            final_df = build_feature_row(user_input, artifacts)
            prediction_ms = predict_response_time(final_df, artifacts)
            category = categorize_performance(
                prediction_ms, artifacts["metadata"]["performance_thresholds_ms"]
            )

            print("\n" + "-" * 40)
            print(f"  Predicted API Response Time: {prediction_ms:.2f} ms")
            print(f"  Performance Category:        {category}")
            print("-" * 40)
        except Exception as e:  # noqa: BLE001 -- top-level guard for a CLI tool
            print(f"\nSomething went wrong while predicting: {e}")
            print("Please try again.")

        again = input("\nPredict another request? (y/n): ").strip().lower()
        if again != "y":
            print("Goodbye!")
            break


if __name__ == "__main__":
    main()
