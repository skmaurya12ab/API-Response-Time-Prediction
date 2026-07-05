"""
eda.py
======
Exploratory Data Analysis: generates and saves all visualizations used to
understand the cleaned dataset before modeling.
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")  # non-interactive backend: safe for headless script execution
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep")

NUMERIC_COLS = [
    "cpu_usage_percent", "memory_usage_percent", "active_users",
    "request_size_kb", "response_size_kb", "db_query_time_ms",
    "network_latency_ms", "cache_hit_rate_percent", "server_load",
    "disk_io_percent", "thread_count", "response_time_ms",
]


def _save(fig: plt.Figure, out_dir: str, name: str) -> None:
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_histograms(df: pd.DataFrame, out_dir: str) -> None:
    """Distribution of every numeric feature."""
    fig, axes = plt.subplots(4, 3, figsize=(18, 16))
    for ax, col in zip(axes.flatten(), NUMERIC_COLS):
        sns.histplot(df[col], kde=True, ax=ax, color="steelblue")
        ax.set_title(col)
    fig.suptitle("Feature Distributions", fontsize=16, y=1.02)
    fig.tight_layout()
    _save(fig, out_dir, "01_histograms.png")


def plot_boxplots(df: pd.DataFrame, out_dir: str) -> None:
    """Boxplots to visualize spread and outliers per numeric feature."""
    fig, axes = plt.subplots(4, 3, figsize=(18, 16))
    for ax, col in zip(axes.flatten(), NUMERIC_COLS):
        sns.boxplot(y=df[col], ax=ax, color="salmon")
        ax.set_title(col)
    fig.suptitle("Boxplots (Outlier Overview)", fontsize=16, y=1.02)
    fig.tight_layout()
    _save(fig, out_dir, "02_boxplots.png")


def plot_scatter_vs_target(df: pd.DataFrame, out_dir: str) -> None:
    """Each feature vs. the target, to visually inspect relationships."""
    feature_cols = [c for c in NUMERIC_COLS if c != "response_time_ms"]
    fig, axes = plt.subplots(4, 3, figsize=(18, 16))
    sample = df.sample(min(4000, len(df)), random_state=42)  # subsample for readable scatter
    for ax, col in zip(axes.flatten(), feature_cols):
        sns.scatterplot(x=sample[col], y=sample["response_time_ms"], ax=ax, alpha=0.35, s=12)
        ax.set_title(f"{col} vs response_time_ms")
    fig.tight_layout()
    _save(fig, out_dir, "03_scatter_vs_target.png")


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: str) -> None:
    """Pearson correlation heatmap across all numeric features."""
    fig, ax = plt.subplots(figsize=(12, 10))
    corr = df[NUMERIC_COLS].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, square=True)
    ax.set_title("Correlation Heatmap")
    fig.tight_layout()
    _save(fig, out_dir, "04_correlation_heatmap.png")


def plot_pairplot(df: pd.DataFrame, out_dir: str) -> None:
    """Pairplot of the most target-correlated features (full pairplot on
    all 12 numeric columns would be 144 subplots -- unreadable and slow --
    so we select the top few most informative ones)."""
    corr_with_target = df[NUMERIC_COLS].corr()["response_time_ms"].abs().sort_values(ascending=False)
    top_features = corr_with_target.index[1:6].tolist()  # skip target itself, take top 5
    sample = df.sample(min(2000, len(df)), random_state=42)
    grid = sns.pairplot(sample[top_features + ["response_time_ms"]], corner=True, plot_kws={"alpha": 0.35, "s": 12})
    grid.fig.suptitle("Pairplot: Top Correlated Features", y=1.02)
    grid.fig.savefig(os.path.join(out_dir, "05_pairplot.png"), dpi=130, bbox_inches="tight")
    plt.close(grid.fig)
    print(f"Saved {os.path.join(out_dir, '05_pairplot.png')}")


def plot_categorical_relationships(df: pd.DataFrame, out_dir: str) -> None:
    """How categorical features relate to response time."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    sns.boxplot(x="request_method", y="response_time_ms", data=df, ax=axes[0, 0])
    axes[0, 0].set_title("Response Time by Request Method")

    order = df.groupby("api_endpoint_category", observed=True)["response_time_ms"].median().sort_values().index
    sns.boxplot(x="api_endpoint_category", y="response_time_ms", data=df, ax=axes[0, 1], order=order)
    axes[0, 1].set_title("Response Time by Endpoint Category")
    axes[0, 1].tick_params(axis="x", rotation=30)

    sns.boxplot(x="server_region", y="response_time_ms", data=df, ax=axes[1, 0])
    axes[1, 0].set_title("Response Time by Server Region")

    sns.lineplot(x="time_of_day_hour", y="response_time_ms", data=df, ax=axes[1, 1], errorbar="sd")
    axes[1, 1].set_title("Response Time by Hour of Day")

    fig.tight_layout()
    _save(fig, out_dir, "06_categorical_relationships.png")


def plot_distribution_of_target(df: pd.DataFrame, out_dir: str) -> None:
    """Dedicated distribution plot for the target, with a log-scale view
    since response-time data is right-skewed."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(df["response_time_ms"], kde=True, ax=axes[0], color="mediumseagreen")
    axes[0].set_title("Response Time Distribution")

    sns.histplot(df["response_time_ms"], kde=True, ax=axes[1], color="darkorange", log_scale=True)
    axes[1].set_title("Response Time Distribution (log scale)")
    fig.tight_layout()
    _save(fig, out_dir, "07_target_distribution.png")


def run_eda(df: pd.DataFrame, out_dir: str = "../images") -> None:
    """Run every EDA plotting function and save results to out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    plot_histograms(df, out_dir)
    plot_boxplots(df, out_dir)
    plot_scatter_vs_target(df, out_dir)
    plot_correlation_heatmap(df, out_dir)
    plot_pairplot(df, out_dir)
    plot_categorical_relationships(df, out_dir)
    plot_distribution_of_target(df, out_dir)
    print("\nEDA complete. All plots saved to", out_dir)


if __name__ == "__main__":
    data = pd.read_csv("../data/api_response_data_clean.csv")
    run_eda(data)
