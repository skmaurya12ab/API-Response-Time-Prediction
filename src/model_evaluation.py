"""
model_evaluation.py
====================
Generates visual diagnostic reports for the best model: actual vs
predicted, residual plot, error distribution, and feature importance.
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep")


def _save(fig: plt.Figure, out_dir: str, name: str) -> None:
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_actual_vs_predicted(y_test: pd.Series, y_pred: np.ndarray, model_name: str, out_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_test, y_pred, alpha=0.25, s=12, color="steelblue")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", linewidth=2, label="Perfect prediction")
    ax.set_xlabel("Actual Response Time (ms)")
    ax.set_ylabel("Predicted Response Time (ms)")
    ax.set_title(f"Actual vs Predicted -- {model_name}")
    ax.legend()
    fig.tight_layout()
    _save(fig, out_dir, "08_actual_vs_predicted.png")


def plot_residuals(y_test: pd.Series, y_pred: np.ndarray, model_name: str, out_dir: str) -> None:
    residuals = y_test.values - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].scatter(y_pred, residuals, alpha=0.25, s=12, color="darkorange")
    axes[0].axhline(0, color="red", linestyle="--")
    axes[0].set_xlabel("Predicted Response Time (ms)")
    axes[0].set_ylabel("Residual (Actual - Predicted)")
    axes[0].set_title(f"Residual Plot -- {model_name}")

    sns.histplot(residuals, kde=True, ax=axes[1], color="mediumpurple")
    axes[1].set_title("Residual Distribution")
    axes[1].set_xlabel("Residual (ms)")

    fig.tight_layout()
    _save(fig, out_dir, "09_residual_plot.png")


def plot_error_distribution(y_test: pd.Series, y_pred: np.ndarray, model_name: str, out_dir: str) -> None:
    abs_pct_error = np.abs((y_test.values - y_pred) / y_test.values) * 100
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(abs_pct_error, bins=50, kde=True, ax=ax, color="crimson")
    ax.set_xlabel("Absolute Percentage Error (%)")
    ax.set_title(f"Prediction Error Distribution -- {model_name}")
    ax.set_xlim(0, np.percentile(abs_pct_error, 99))
    fig.tight_layout()
    _save(fig, out_dir, "10_error_distribution.png")


def plot_feature_importance(model, feature_names: list[str], model_name: str, out_dir: str, top_n: int = 15) -> None:
    """Plot feature importances. Falls back gracefully for Linear
    Regression, which exposes coefficients rather than `feature_importances_`."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        title = f"Feature Importance -- {model_name}"
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_)
        title = f"Absolute Coefficient Magnitude -- {model_name}"
    else:
        print(f"Model {model_name} exposes neither feature_importances_ nor coef_; skipping plot.")
        return

    imp_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    imp_df = imp_df.sort_values("importance", ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(9, 8))
    sns.barplot(x="importance", y="feature", data=imp_df, ax=ax, color="seagreen")
    ax.set_title(title)
    fig.tight_layout()
    _save(fig, out_dir, "11_feature_importance.png")

    return imp_df


def run_model_evaluation(
    y_test: pd.Series,
    y_pred: np.ndarray,
    model,
    feature_names: list[str],
    model_name: str,
    out_dir: str = "../images",
) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    plot_actual_vs_predicted(y_test, y_pred, model_name, out_dir)
    plot_residuals(y_test, y_pred, model_name, out_dir)
    plot_error_distribution(y_test, y_pred, model_name, out_dir)
    imp_df = plot_feature_importance(model, feature_names, model_name, out_dir)
    print("\nModel evaluation visuals complete.")
    return imp_df
