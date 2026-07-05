"""
feature_engineering.py
=======================
Creates derived features that give the models signal that isn't directly
present in any single raw column.
"""

from __future__ import annotations

import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features to the cleaned dataframe.

    Each new feature is explained inline: what it captures, and why it
    should help a regression model predict response time more accurately
    than the raw columns alone.
    """
    df = df.copy()

    # 1. total_payload_kb: request + response size combined.
    #    Why: network/serialization cost scales with TOTAL bytes moved,
    #    not request and response size independently. Combining them
    #    gives the model a single, more directly causal signal.
    df["total_payload_kb"] = df["request_size_kb"] + df["response_size_kb"]

    # 2. resource_pressure_index: average of CPU and memory usage.
    #    Why: CPU and memory usage are highly correlated (both driven by
    #    load) and individually noisy. Averaging them creates a smoother,
    #    more stable "how busy is this server right now" signal.
    df["resource_pressure_index"] = (df["cpu_usage_percent"] + df["memory_usage_percent"]) / 2

    # 3. effective_db_time_ms: DB query time discounted by cache hit rate.
    #    Why: a cache hit avoids most of the DB cost. Raw db_query_time_ms
    #    and cache_hit_rate_percent interact multiplicatively in reality
    #    (this mirrors exactly how the target was generated), so giving
    #    the model this interaction directly saves it from having to
    #    approximate a multiplication using tree splits.
    df["effective_db_time_ms"] = df["db_query_time_ms"] * (1 - df["cache_hit_rate_percent"] / 100)

    # 4. users_per_thread: active_users divided by thread_count.
    #    Why: this approximates how "stretched" the server's thread pool
    #    is. The same active_users count means very different things for
    #    a server with 20 threads vs. 400 threads.
    df["users_per_thread"] = df["active_users"] / df["thread_count"].replace(0, 1)

    # 5. is_business_hours: 1 if time_of_day_hour is in [9, 21], else 0.
    #    Why: traffic (and therefore load) is not linear across the day;
    #    it's roughly step-shaped between "business hours" and "off
    #    hours." A binary flag lets linear models capture that step
    #    directly instead of trying to fit a smooth curve to a step function.
    df["is_business_hours"] = df["time_of_day_hour"].between(9, 21).astype(int)

    # 6. is_heavy_endpoint: 1 for endpoints known to be I/O or compute heavy.
    #    Why: encodes prior domain knowledge (file uploads and analytics
    #    queries are inherently heavier) as an explicit binary signal,
    #    supplementing the one-hot encoded endpoint category.
    heavy_endpoints = {"file_upload", "analytics"}
    df["is_heavy_endpoint"] = df["api_endpoint_category"].isin(heavy_endpoints).astype(int)

    # 7. load_latency_interaction: server_load * network_latency_ms.
    #    Why: a slow network combined with a loaded server compounds
    #    delay (queueing effects), which is a multiplicative, not
    #    additive, relationship -- worth exposing explicitly.
    df["load_latency_interaction"] = df["server_load"] * df["network_latency_ms"]

    print(f"Feature engineering complete. Added 7 new features. "
          f"Total columns: {df.shape[1]}")
    return df


if __name__ == "__main__":
    data = pd.read_csv("../data/api_response_data_clean.csv")
    engineered = engineer_features(data)
    engineered.to_csv("../data/api_response_data_engineered.csv", index=False)
    print("Saved -> ../data/api_response_data_engineered.csv")
    print(engineered.head())
