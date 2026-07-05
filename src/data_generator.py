"""
data_generator.py
==================
Generates a realistic synthetic dataset simulating backend API server traffic.

Design philosophy
------------------
Random data (e.g. `np.random.uniform` for every column, including the target)
would let a model "learn" nothing meaningful. Instead, every feature here is
drawn from a distribution that mimics real server behavior, and the target
(API Response Time) is built as a *causal function* of the features plus
noise -- exactly like a real production system, where response time is
driven by CPU load, DB query time, network latency, etc.

This means:
    - Features correlate with each other the way real metrics do
      (e.g. high active_users -> high cpu_usage -> high response_time).
    - The target has a genuine, learnable signal, not just noise.
    - Categorical features (endpoint, method, region) shift the baseline
      the way they would in real systems (e.g. a "file_upload" endpoint
      is inherently slower than a "health_check" endpoint).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# A fixed seed makes the dataset reproducible -- anyone running this script
# gets byte-for-byte the same data, which matters for reproducible ML work.
RANDOM_SEED = 42


def _clip(series: np.ndarray, low: float, high: float) -> np.ndarray:
    """Clip a numeric array into a realistic [low, high] range.

    Real-world percentages/rates can't go below 0% or above 100%, so we
    clip after adding Gaussian noise (which can push values out of range).
    """
    return np.clip(series, low, high)


def generate_dataset(n_rows: int = 55_000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate a synthetic API server-metrics dataset.

    Parameters
    ----------
    n_rows : int
        Number of rows (API requests) to simulate. Defaults to 55,000,
        comfortably above the required 50,000.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        The full synthetic dataset, including the target column
        'response_time_ms'.
    """
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # 1. Categorical "context" features
    #    These are generated FIRST because several numeric features
    #    (like cpu_usage) depend on them -- e.g. traffic is heavier
    #    during business hours, which drives CPU/memory up.
    # ------------------------------------------------------------------
    request_methods = rng.choice(
        ["GET", "POST", "PUT", "DELETE"],
        size=n_rows,
        p=[0.55, 0.30, 0.10, 0.05],  # GET dominates real API traffic
    )

    endpoint_categories = rng.choice(
        ["auth", "search", "read", "write", "file_upload", "analytics", "health_check"],
        size=n_rows,
        p=[0.10, 0.20, 0.25, 0.15, 0.08, 0.12, 0.10],
    )

    server_regions = rng.choice(
        ["us-east", "us-west", "eu-west", "ap-south"],
        size=n_rows,
        p=[0.35, 0.20, 0.25, 0.20],
    )

    # Time of day as an hour 0-23, weighted toward business hours (9am-9pm)
    hour_weights = np.array(
        [1, 1, 1, 1, 1, 2, 3, 5, 7, 9, 10, 10, 9, 9, 10, 10, 9, 9, 8, 7, 5, 3, 2, 1],
        dtype=float,
    )
    hour_weights /= hour_weights.sum()
    time_of_day = rng.choice(np.arange(24), size=n_rows, p=hour_weights)

    day_of_week = rng.choice(
        ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
        size=n_rows,
        p=[0.16, 0.16, 0.16, 0.16, 0.16, 0.10, 0.10],  # slightly less traffic on weekends
    )
    is_weekend = np.isin(day_of_week, ["Sat", "Sun"]).astype(int)

    # ------------------------------------------------------------------
    # 2. Traffic / load features
    #    active_users is the "root cause" variable: more concurrent users
    #    pushes CPU, memory, DB time, and server load all upward together,
    #    which is how real systems behave (shared underlying cause).
    # ------------------------------------------------------------------
    business_hour_boost = np.where((time_of_day >= 9) & (time_of_day <= 21), 1.4, 0.7)
    weekend_factor = np.where(is_weekend == 1, 0.75, 1.0)

    base_users = rng.gamma(shape=2.0, scale=180.0, size=n_rows)
    active_users = (base_users * business_hour_boost * weekend_factor).round().astype(int)
    active_users = np.clip(active_users, 1, 5000)

    # A single latent "system stress" factor (0-1) driven by active_users.
    # This creates realistic correlation between CPU, memory, load, disk IO.
    load_pressure = _clip(active_users / 3000 + rng.normal(0, 0.08, n_rows), 0, 1)

    cpu_usage = _clip(15 + load_pressure * 70 + rng.normal(0, 6, n_rows), 1, 100)
    memory_usage = _clip(20 + load_pressure * 60 + rng.normal(0, 7, n_rows), 1, 100)
    server_load = _clip(load_pressure * 10 + rng.normal(0, 0.7, n_rows), 0, 10)  # 0-10 load avg
    disk_io = _clip(10 + load_pressure * 80 + rng.normal(0, 10, n_rows), 0, 100)  # MB/s-ish %
    thread_count = _clip(
        20 + load_pressure * 180 + rng.normal(0, 15, n_rows), 4, 512
    ).round().astype(int)

    # ------------------------------------------------------------------
    # 3. Request-shape features
    # ------------------------------------------------------------------
    endpoint_size_base = {
        "auth": 2.0, "search": 6.0, "read": 4.0, "write": 8.0,
        "file_upload": 250.0, "analytics": 15.0, "health_check": 0.5,
    }
    req_size_base = np.array([endpoint_size_base[e] for e in endpoint_categories])
    request_size_kb = _clip(
        req_size_base * rng.lognormal(mean=0, sigma=0.5, size=n_rows), 0.1, 5000
    )

    method_response_mult = {"GET": 1.0, "POST": 1.3, "PUT": 1.2, "DELETE": 0.6}
    resp_mult = np.array([method_response_mult[m] for m in request_methods])
    response_size_kb = _clip(
        req_size_base * resp_mult * rng.lognormal(mean=0.2, sigma=0.6, size=n_rows),
        0.1, 8000,
    )

    # ------------------------------------------------------------------
    # 4. Downstream / infra features
    # ------------------------------------------------------------------
    endpoint_db_base = {
        "auth": 15, "search": 40, "read": 20, "write": 35,
        "file_upload": 10, "analytics": 90, "health_check": 2,
    }
    db_base = np.array([endpoint_db_base[e] for e in endpoint_categories])
    db_query_time_ms = _clip(
        db_base * (0.5 + load_pressure) * rng.lognormal(0, 0.35, n_rows), 0.5, 2000
    )

    region_latency_base = {"us-east": 8, "us-west": 12, "eu-west": 20, "ap-south": 35}
    region_base = np.array([region_latency_base[r] for r in server_regions])
    network_latency_ms = _clip(
        region_base * rng.lognormal(0, 0.3, n_rows), 1, 500
    )

    # Cache hit rate: higher server load slightly erodes effective cache
    # performance (cache eviction under pressure), but it's mostly
    # independent -- reflecting real cache tuning.
    cache_hit_rate = _clip(
        80 - load_pressure * 15 + rng.normal(0, 10, n_rows), 0, 100
    )

    # ------------------------------------------------------------------
    # 5. Target: API Response Time (ms)
    #    Built as a weighted sum of the true "causal" drivers, each with
    #    a realistic coefficient, then perturbed with multiplicative
    #    log-normal noise (response times in the real world are always
    #    right-skewed, never negative, and occasionally spike -- a
    #    log-normal noise term reproduces that shape naturally).
    # ------------------------------------------------------------------
    endpoint_overhead = {
        "auth": 25, "search": 60, "read": 30, "write": 55,
        "file_upload": 180, "analytics": 150, "health_check": 5,
    }
    overhead = np.array([endpoint_overhead[e] for e in endpoint_categories])

    cache_speedup = (cache_hit_rate / 100) * 0.4  # good cache cuts up to 40% off DB cost
    effective_db_time = db_query_time_ms * (1 - cache_speedup)

    base_response_time = (
        overhead
        + effective_db_time * 1.0
        + network_latency_ms * 1.0
        + (request_size_kb + response_size_kb) * 0.05
        + cpu_usage * 1.8
        + memory_usage * 0.6
        + server_load * 12
        + (thread_count / 10)
        + (disk_io * 0.5)
    )

    noise = rng.lognormal(mean=0, sigma=0.18, size=n_rows)
    response_time_ms = _clip(base_response_time * noise, 1, 20000)

    # ------------------------------------------------------------------
    # 6. Assemble DataFrame
    # ------------------------------------------------------------------
    df = pd.DataFrame(
        {
            "cpu_usage_percent": cpu_usage.round(2),
            "memory_usage_percent": memory_usage.round(2),
            "active_users": active_users,
            "request_size_kb": request_size_kb.round(2),
            "response_size_kb": response_size_kb.round(2),
            "db_query_time_ms": db_query_time_ms.round(2),
            "network_latency_ms": network_latency_ms.round(2),
            "cache_hit_rate_percent": cache_hit_rate.round(2),
            "request_method": request_methods,
            "api_endpoint_category": endpoint_categories,
            "time_of_day_hour": time_of_day,
            "day_of_week": day_of_week,
            "server_region": server_regions,
            "server_load": server_load.round(2),
            "disk_io_percent": disk_io.round(2),
            "thread_count": thread_count,
            "response_time_ms": response_time_ms.round(2),
        }
    )

    # ------------------------------------------------------------------
    # 7. Inject realistic data-quality issues
    #    A real-world dataset is never perfectly clean. We deliberately
    #    inject a small number of missing values and duplicate rows so
    #    the Data Cleaning stage of the pipeline has genuine work to do
    #    (this is done AFTER the target is computed, so it doesn't
    #    corrupt the causal signal above).
    # ------------------------------------------------------------------
    missing_cols = [
        "cpu_usage_percent", "memory_usage_percent", "cache_hit_rate_percent",
        "network_latency_ms", "db_query_time_ms",
    ]
    for col in missing_cols:
        missing_idx = rng.choice(n_rows, size=int(n_rows * 0.004), replace=False)
        df.loc[missing_idx, col] = np.nan

    # Duplicate ~0.3% of rows (simulates logging/retry duplication)
    dup_idx = rng.choice(n_rows, size=int(n_rows * 0.003), replace=False)
    df = pd.concat([df, df.loc[dup_idx]], ignore_index=True)

    # Shuffle rows so duplicates aren't trivially adjacent
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    return df


if __name__ == "__main__":
    dataset = generate_dataset()
    out_path = "../data/api_response_data.csv"
    dataset.to_csv(out_path, index=False)
    print(f"Generated {len(dataset):,} rows -> {out_path}")
    print(dataset.head())
