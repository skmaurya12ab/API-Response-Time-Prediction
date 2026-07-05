"""
model_training.py
==================
Trains and compares five regression models, computes evaluation metrics,
selects the best model, and persists it to disk.
"""

from __future__ import annotations

import pickle
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor

RANDOM_STATE = 42


def get_models() -> Dict[str, object]:
    """Return the dictionary of models to train and compare.

    Hyperparameters are kept modest (e.g. n_estimators=150, max_depth
    limits) so the whole comparison trains in a reasonable time on
    ~50k rows while still being representative of each algorithm's
    strengths.
    """
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=12, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=150, max_depth=16, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=150, max_depth=16, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=150, max_depth=4, learning_rate=0.1, random_state=RANDOM_STATE
        ),
    }


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, MSE, RMSE, and R^2 for a set of predictions."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


def train_and_compare(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    X_train_scaled: pd.DataFrame,
    X_test_scaled: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, object], Dict[str, np.ndarray]]:
    """Train every model, evaluate on the test set, and return:

    - a comparison DataFrame (one row per model)
    - the dict of fitted model objects
    - a dict of test-set predictions per model (used later for plots)
    """
    models = get_models()
    results = []
    fitted_models = {}
    predictions = {}

    for name, model in models.items():
        # Linear Regression uses scaled features (gradient/distance-based);
        # tree-based models are trained on the raw, unscaled features since
        # they split on thresholds and are unaffected by feature scale.
        if name == "Linear Regression":
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

        metrics = evaluate_predictions(y_test, y_pred)
        metrics["Model"] = name
        results.append(metrics)
        fitted_models[name] = model
        predictions[name] = y_pred

        print(f"{name:20s} | MAE={metrics['MAE']:.2f}  RMSE={metrics['RMSE']:.2f}  R2={metrics['R2']:.4f}")

    comparison_df = pd.DataFrame(results)[["Model", "MAE", "MSE", "RMSE", "R2"]]
    comparison_df = comparison_df.sort_values("R2", ascending=False).reset_index(drop=True)
    return comparison_df, fitted_models, predictions


def select_best_model(comparison_df: pd.DataFrame, fitted_models: Dict[str, object]):
    """Pick the model with the highest R2 score (best explains variance
    in response time -- our primary criterion for a regression task
    where relative accuracy across the full range matters more than
    e.g. classification accuracy)."""
    best_name = comparison_df.iloc[0]["Model"]
    print(f"\nBest model: {best_name} (R2={comparison_df.iloc[0]['R2']:.4f})")
    return best_name, fitted_models[best_name]


def save_model(model, path: str, scaler=None, scaler_path: str | None = None,
               feature_columns: list[str] | None = None, columns_path: str | None = None) -> None:
    """Persist the trained model (and optionally the scaler + feature
    column order) using Python's standard `pickle` serialization."""
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"Model saved -> {path}")

    if scaler is not None and scaler_path is not None:
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)
        print(f"Scaler saved -> {scaler_path}")

    if feature_columns is not None and columns_path is not None:
        with open(columns_path, "wb") as f:
            pickle.dump(feature_columns, f)
        print(f"Feature column order saved -> {columns_path}")
