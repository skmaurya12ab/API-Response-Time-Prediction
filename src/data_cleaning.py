"""
data_cleaning.py
=================
Handles missing values, duplicates, data-type correction, and outlier
detection/handling for the raw API response-time dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


NUMERIC_COLUMNS = [
    "cpu_usage_percent", "memory_usage_percent", "active_users",
    "request_size_kb", "response_size_kb", "db_query_time_ms",
    "network_latency_ms", "cache_hit_rate_percent", "time_of_day_hour",
    "server_load", "disk_io_percent", "thread_count", "response_time_ms",
]

CATEGORICAL_COLUMNS = [
    "request_method", "api_endpoint_category", "day_of_week", "server_region",
]


def load_data(path: str) -> pd.DataFrame:
    """Load the raw CSV and print a quick summary, the way a real
    analysis notebook would start."""
    df = pd.read_csv(path)
    print(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns from {path}")
    return df


def summarize(df: pd.DataFrame) -> None:
    """Print dataset info and descriptive statistics."""
    print("\n--- df.info() ---")
    df.info()
    print("\n--- df.describe() ---")
    print(df.describe(include="all").transpose())
    print("\n--- Missing values per column ---")
    print(df.isna().sum()[df.isna().sum() > 0])
    print(f"\n--- Duplicate rows: {df.duplicated().sum()} ---")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full cleaning pipeline and return a clean copy.

    Steps
    -----
    1. Drop exact duplicate rows.
    2. Enforce correct dtypes for numeric and categorical columns.
    3. Impute missing numeric values with the column median (robust to
       the right-skew we expect in latency/time columns).
    4. Detect and cap outliers using the IQR method (winsorizing rather
       than dropping, since extreme-but-real server spikes carry signal).
    """
    df = df.copy()

    # 1. Duplicates -----------------------------------------------------
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Removed {before - len(df):,} duplicate rows.")

    # 2. Data type correction --------------------------------------------
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype("category")

    # 3. Missing value imputation -----------------------------------------
    missing_before = df.isna().sum().sum()
    for col in NUMERIC_COLUMNS:
        if df[col].isna().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
    print(f"Imputed {missing_before:,} missing numeric values using column medians.")

    # 4. Outlier detection & capping (IQR method) -------------------------
    # We cap (winsorize) rather than delete: a 9000ms response time spike
    # under heavy load is a real, informative data point -- not noise to
    # be thrown away. Deleting it would teach the model to ignore
    # exactly the high-load scenarios where accurate prediction matters most.
    outlier_report = {}
    skip_cap = {"time_of_day_hour"}  # bounded categorical-like feature, not a "metric" to cap
    for col in NUMERIC_COLUMNS:
        if col in skip_cap:
            continue
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        outlier_report[col] = n_outliers
        df[col] = df[col].clip(lower=lower, upper=upper)

    print("\nOutliers capped per column (IQR method):")
    for col, n in outlier_report.items():
        if n > 0:
            print(f"  {col}: {n:,} values capped")

    return df


if __name__ == "__main__":
    raw = load_data("../data/api_response_data.csv")
    summarize(raw)
    cleaned = clean_data(raw)
    cleaned.to_csv("../data/api_response_data_clean.csv", index=False)
    print("\nSaved cleaned dataset -> ../data/api_response_data_clean.csv")
