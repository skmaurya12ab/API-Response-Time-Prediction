"""
preprocessing.py
================
Encodes categorical variables, scales numeric features where appropriate,
and produces the final train/test split used by every model.
"""

from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET_COL = "response_time_ms"

# Nominal categories (no inherent order) -> One-Hot Encoding.
# One-Hot avoids implying a false ordinal relationship (e.g. it would be
# wrong to encode "auth"=0, "search"=1, ... since endpoint categories have
# no natural ranking).
ONE_HOT_COLS = ["request_method", "api_endpoint_category", "server_region"]

# day_of_week has a natural cyclical order (Mon < Tue < ... < Sun), so we
# use an ordinal Label Encoding instead of blowing it up into 7 dummy
# columns -- this keeps the "distance" between days meaningful for
# tree-based models and reduces dimensionality.
DAY_ORDER = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# Columns that benefit from scaling: this only matters for Linear
# Regression (distance/gradient-based). Tree-based models (Decision
# Tree, Random Forest, Extra Trees, Gradient Boosting) are invariant to
# monotonic feature scaling, so we keep a single scaled copy for Linear
# Regression rather than degrading interpretability of tree models by
# scaling everything unconditionally.
NUMERIC_COLS_TO_SCALE = [
    "cpu_usage_percent", "memory_usage_percent", "active_users",
    "request_size_kb", "response_size_kb", "db_query_time_ms",
    "network_latency_ms", "cache_hit_rate_percent", "time_of_day_hour",
    "server_load", "disk_io_percent", "thread_count",
    "total_payload_kb", "resource_pressure_index", "effective_db_time_ms",
    "users_per_thread", "load_latency_interaction",
]


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply Label Encoding (day_of_week) and One-Hot Encoding (nominal cols)."""
    df = df.copy()

    # Label Encoding for the ordinal day_of_week column.
    df["day_of_week"] = df["day_of_week"].map({d: i for i, d in enumerate(DAY_ORDER)})

    # One-Hot Encoding for nominal columns. drop_first=True avoids the
    # "dummy variable trap" (perfect multicollinearity) for the linear model,
    # at no cost to tree models.
    df = pd.get_dummies(df, columns=ONE_HOT_COLS, drop_first=True)

    return df


def split_and_scale(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Split into train/test sets and produce a scaled version of the
    features for use with Linear Regression.

    Returns
    -------
    X_train, X_test : unscaled features (used by tree-based models)
    y_train, y_test : target values
    X_train_scaled, X_test_scaled : scaled features (used by Linear Regression)
    scaler : the fitted StandardScaler (saved for use at inference time)
    """
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Fit the scaler ONLY on training data to prevent test-set leakage,
    # then apply the same transform to the test set.
    scaler = StandardScaler()
    cols_present = [c for c in NUMERIC_COLS_TO_SCALE if c in X_train.columns]

    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[cols_present] = scaler.fit_transform(X_train[cols_present])
    X_test_scaled[cols_present] = scaler.transform(X_test[cols_present])

    print(f"Train set: {X_train.shape[0]:,} rows | Test set: {X_test.shape[0]:,} rows")
    print(f"Feature count after encoding: {X.shape[1]}")

    return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler


if __name__ == "__main__":
    data = pd.read_csv("../data/api_response_data_engineered.csv")
    encoded = encode_features(data)
    X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler = split_and_scale(encoded)
    print(X_train.dtypes)
