"""Task 2 helpers: load the preprocessed hourly data and cut it into (input, target) windows."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ holds config.py
import numpy as np
import pandas as pd

from config import T2_HOURLY_CSV, T2_SCALER_CSV, TARGET, INPUT_HOURS, HORIZON


def load_hourly():
    """Scaled hourly table (one row per hour, gaps kept as empty rows) and the scaler (train mean / std)."""
    df = pd.read_csv(T2_HOURLY_CSV, parse_dates=["Date Time"], index_col="Date Time")
    scaler = pd.read_csv(T2_SCALER_CSV, index_col="feature")
    features = [c for c in df.columns if c != "split"]
    return df, scaler, features


def make_windows(df, features, split):
    """Windows that lie completely inside one split and contain no missing hour.

    X[i] = all features at hours t-23 ... t   -> shape (INPUT_HOURS, n_features)
    y[i] = scaled temperature at hours t+1 ... t+5 -> shape (HORIZON,)
    origin[i] = timestamp of hour t (the last observed hour)
    """
    part = df[df["split"] == split]
    values = part[features].to_numpy(dtype="float32")
    target = part[TARGET].to_numpy(dtype="float32")
    total = INPUT_HOURS + HORIZON
    n = len(part) - total + 1
    if n <= 0:
        return np.empty((0, INPUT_HOURS, len(features)), "float32"), np.empty((0, HORIZON), "float32"), part.index[:0]

    # a window is valid only if none of its 29 hours is missing
    missing = np.isnan(values).any(axis=1).astype(int)
    csum = np.concatenate([[0], np.cumsum(missing)])
    ok = (csum[total:] - csum[:-total]) == 0

    X = np.lib.stride_tricks.sliding_window_view(values, INPUT_HOURS, axis=0)[:n]   # (n, features, 24)
    X = np.transpose(X, (0, 2, 1))[ok]
    y = np.lib.stride_tricks.sliding_window_view(target[INPUT_HOURS:], HORIZON)[:n][ok]
    origin = part.index[INPUT_HOURS - 1: INPUT_HOURS - 1 + n][ok]
    return np.ascontiguousarray(X), np.ascontiguousarray(y), origin


def inverse_target(y_scaled, scaler):
    """Scaled temperature -> degrees Celsius."""
    return y_scaled * scaler.loc[TARGET, "std"] + scaler.loc[TARGET, "mean"]
