"""Task 2 - Step 2: clean, resample to hourly, engineer features, split 70/15/15, scale, cut windows."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ holds config.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import (JENA_CSV, T2_RESULTS, T2_FIGURES, TARGET, INPUT_HOURS, HORIZON,
                    TRAIN_RATIO, VAL_RATIO, MAX_INTERP_HOURS, T2_DROP, T2_HOURLY_CSV, T2_SCALER_CSV)
from t2_utils import load_hourly, make_windows

steps = []          # cleaning log: one row per step

# ---------- 1. load and clean the 10-minute data ----------
df = pd.read_csv(JENA_CSV)
df["Date Time"] = pd.to_datetime(df["Date Time"], format="%d.%m.%Y %H:%M:%S")
steps.append({"step": "Raw 10-minute data", "rows": len(df), "note": ""})

df = df.sort_values("Date Time", kind="stable")
n_before = len(df)
df = df.drop_duplicates("Date Time", keep="first").reset_index(drop=True)
steps.append({"step": "Sort by time, remove duplicate timestamps", "rows": len(df),
              "note": f"{n_before - len(df)} duplicate rows removed"})

n_bad = 0
for col in ["wv (m/s)", "max. wv (m/s)"]:
    bad = df[col] == -9999
    n_bad += int(bad.sum())
    df.loc[bad, col] = 0.0
steps.append({"step": "Wind speed -9999 (sensor error) set to 0", "rows": len(df),
              "note": f"{n_bad} values fixed"})

# ---------- 2. hourly grid ----------
hourly = df[(df["Date Time"].dt.minute == 0) & (df["Date Time"].dt.second == 0)].set_index("Date Time")
steps.append({"step": "Keep the measurement on the hour (every 6th reading)", "rows": len(hourly), "note": ""})
grid = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h", name="Date Time")
hourly = hourly.reindex(grid)
n_missing = int(hourly[TARGET].isna().sum())
steps.append({"step": "Put on a complete hourly grid (missing hours = empty rows)", "rows": len(hourly),
              "note": f"{n_missing} missing hours"})

# ---------- 3. wind as a vector (before interpolation: angles cannot be interpolated linearly) ----------
wd = np.deg2rad(hourly.pop("wd (deg)"))
wv = hourly.pop("wv (m/s)")
max_wv = hourly.pop("max. wv (m/s)")
hourly["Wx"] = wv * np.cos(wd)
hourly["Wy"] = wv * np.sin(wd)
hourly["max Wx"] = max_wv * np.cos(wd)
hourly["max Wy"] = max_wv * np.sin(wd)

# ---------- 4. fill only short gaps ----------
is_na = hourly[TARGET].isna()
run_id = (is_na != is_na.shift()).cumsum()
run_len = is_na.groupby(run_id).transform("sum")
short = is_na & (run_len <= MAX_INTERP_HOURS)
interpolated = hourly.interpolate(method="time", limit_area="inside")
hourly.loc[short] = interpolated.loc[short]
gap_table = (pd.DataFrame({"start": is_na[is_na].index.to_series().groupby(run_id[is_na]).min(),
                           "hours": is_na[is_na].groupby(run_id[is_na]).size()})
             .reset_index(drop=True))
gap_table["action"] = np.where(gap_table["hours"] <= MAX_INTERP_HOURS, "linear interpolation",
                               "left empty (no window may cross it)")
gap_table.to_csv(os.path.join(T2_RESULTS, "t2_missing_hours.csv"), index=False)
print("=== Missing hours on the hourly grid ===")
print(gap_table.to_string(index=False))
steps.append({"step": f"Interpolate gaps of at most {MAX_INTERP_HOURS} hours", "rows": len(hourly),
              "note": f"{int(short.sum())} hours filled, {int(hourly[TARGET].isna().sum())} hours left empty"})

# ---------- 5. time of day / time of year ----------
seconds = hourly.index.map(pd.Timestamp.timestamp).to_numpy()
day, year = 24 * 60 * 60, 365.2425 * 24 * 60 * 60
hourly["Day sin"] = np.sin(seconds * 2 * np.pi / day)
hourly["Day cos"] = np.cos(seconds * 2 * np.pi / day)
hourly["Year sin"] = np.sin(seconds * 2 * np.pi / year)
hourly["Year cos"] = np.cos(seconds * 2 * np.pi / year)

# ---------- 6. drop near-duplicate variables ----------
hourly = hourly.drop(columns=T2_DROP)
features = [TARGET] + [c for c in hourly.columns if c != TARGET]
hourly = hourly[features]
steps.append({"step": "Drop near-duplicate variables", "rows": len(hourly), "note": ", ".join(T2_DROP)})

feature_table = pd.DataFrame({"feature": features})
feature_table["source"] = np.select(
    [feature_table["feature"].isin(["Wx", "Wy", "max Wx", "max Wy"]),
     feature_table["feature"].str.contains("sin|cos")],
    ["from wv / max. wv and wd", "from the timestamp"], "original variable")
dropped = pd.DataFrame({"feature": T2_DROP + ["wv (m/s)", "max. wv (m/s)", "wd (deg)"],
                        "source": ["dropped: corr 0.996823 with T (degC)",
                                   "dropped: corr 0.999997 with sh (g/kg)",
                                   "dropped: corr 0.999851 with sh (g/kg)"]
                                  + ["replaced by the wind vector"] * 3})
pd.concat([feature_table.assign(used=True), dropped.assign(used=False)]).to_csv(
    os.path.join(T2_RESULTS, "t2_features.csv"), index=False)
print("\nInput features (%d):" % len(features), features)

# ---------- 7. chronological split 70 / 15 / 15 ----------
n = len(hourly)
train_end, val_end = int(n * TRAIN_RATIO), int(n * (TRAIN_RATIO + VAL_RATIO))
hourly["split"] = "test"
hourly.iloc[:train_end, hourly.columns.get_loc("split")] = "train"
hourly.iloc[train_end:val_end, hourly.columns.get_loc("split")] = "val"

# ---------- 8. standardise with the TRAINING statistics only ----------
train_rows = hourly.loc[hourly["split"] == "train", features]
scaler = pd.DataFrame({"mean": train_rows.mean(), "std": train_rows.std()})
scaler.index.name = "feature"
scaler.to_csv(T2_SCALER_CSV)
scaled = hourly.copy()
scaled[features] = (hourly[features] - scaler["mean"]) / scaler["std"]
scaled.to_csv(T2_HOURLY_CSV)
print("\nScaler (training mean / std):")
print(scaler.to_string())

# ---------- 9. windows: 24 hours in -> 5 hours out ----------
df_s, scaler_r, feats = load_hourly()
summary, windows = [], {}
for split in ["train", "val", "test"]:
    part = df_s[df_s["split"] == split]
    X, y, origin = make_windows(df_s, feats, split)
    windows[split] = (X, y, origin)
    summary.append({"split": split, "first_hour": part.index.min(), "last_hour": part.index.max(),
                    "hours": len(part), "missing_hours": int(part[TARGET].isna().sum()),
                    "possible_windows": len(part) - INPUT_HOURS - HORIZON + 1, "windows": len(X),
                    "X_shape": str(X.shape), "y_shape": str(y.shape)})
summary = pd.DataFrame(summary)
summary["windows_%"] = 100 * summary["windows"] / summary["windows"].sum()
summary.to_csv(os.path.join(T2_RESULTS, "t2_split_summary.csv"), index=False)
print("\n=== Split and windows ===")
print(summary.to_string(index=False))

# ---------- 10. sanity checks ----------
for split, (X, y, origin) in windows.items():
    assert not np.isnan(X).any() and not np.isnan(y).any(), split
    assert X.shape[1:] == (INPUT_HOURS, len(feats)) and y.shape[1] == HORIZON
X_tr, y_tr, o_tr = windows["train"]
_, _, o_va = windows["val"]
_, _, o_te = windows["test"]
assert o_tr.max() < o_va.min() and o_va.max() < o_te.min(), "splits overlap in time"
# the last input hour and the first target of the first training window, read back from the raw table
t0 = o_tr[0]
raw_T = hourly.loc[t0 + pd.Timedelta(hours=1), TARGET]
assert abs(scaler.loc[TARGET, "std"] * y_tr[0, 0] + scaler.loc[TARGET, "mean"] - raw_T) < 1e-3
assert abs(scaler.loc[TARGET, "std"] * X_tr[0, -1, 0] + scaler.loc[TARGET, "mean"] - hourly.loc[t0, TARGET]) < 1e-3
train_scaled = df_s.loc[df_s["split"] == "train", feats]
print("\nChecks passed: no missing values in any window, splits do not overlap, targets match the raw data.")
print("Training features after scaling: max |mean| = %.2e, std between %.6f and %.6f"
      % (train_scaled.mean().abs().max(), train_scaled.std().min(), train_scaled.std().max()))

pd.DataFrame(steps).to_csv(os.path.join(T2_RESULTS, "t2_cleaning_log.csv"), index=False)
print("\n=== Cleaning log ===")
print(pd.DataFrame(steps).to_string(index=False))

# ---------- figures ----------
colours = {"train": "steelblue", "val": "darkorange", "test": "seagreen"}
fig, ax = plt.subplots(figsize=(12, 4))
for split, c in colours.items():
    part = hourly[hourly["split"] == split][TARGET]
    ax.plot(part.index, part.values, lw=0.3, color=c,
            label=f"{split}: {part.index.min():%d.%m.%Y} - {part.index.max():%d.%m.%Y}")
for _, g in gap_table[gap_table["hours"] > MAX_INTERP_HOURS].iterrows():
    ax.axvline(g["start"], color="red", ls="--", lw=0.8)
ax.plot([], [], color="red", ls="--", lw=0.8, label="gap left empty")
ax.set_ylabel("T (degC)")
ax.set_title("Chronological split 70 / 15 / 15 of the hourly data")
leg = ax.legend(loc="lower left", fontsize=8)
for line in leg.get_lines():
    line.set_linewidth(2)
plt.tight_layout()
plt.savefig(os.path.join(T2_FIGURES, "t2_split.png"), dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(12, 5))
ax.violinplot([train_scaled[c].dropna() for c in feats], showextrema=False)
ax.set_xticks(range(1, len(feats) + 1))
ax.set_xticklabels(feats, rotation=60, ha="right")
ax.axhline(0, color="gray", lw=0.6)
ax.set_ylabel("Standardised value")
ax.set_title("Training features after standardisation (mean 0, SD 1)")
plt.tight_layout()
plt.savefig(os.path.join(T2_FIGURES, "t2_features_scaled.png"), dpi=150)
plt.close()

i = len(X_tr) // 2
t_in = pd.date_range(end=o_tr[i], periods=INPUT_HOURS, freq="h")
t_out = pd.date_range(start=o_tr[i] + pd.Timedelta(hours=1), periods=HORIZON, freq="h")
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t_in, X_tr[i, :, 0] * scaler.loc[TARGET, "std"] + scaler.loc[TARGET, "mean"], marker="o", ms=3,
        color="steelblue", label=f"Input: {INPUT_HOURS} hours (all {len(feats)} features, T shown)")
ax.plot(t_out, y_tr[i] * scaler.loc[TARGET, "std"] + scaler.loc[TARGET, "mean"], marker="s",
        color="darkred", label=f"Target: next {HORIZON} hours of T")
ax.axvline(o_tr[i], color="gray", ls=":", lw=1)
ax.set_ylabel("T (degC)")
ax.set_title(f"One training window (last observed hour: {o_tr[i]:%d.%m.%Y %H:%M})")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(T2_FIGURES, "t2_window_example.png"), dpi=150)
plt.close()

print("\nDone. Processed data in data/processed/, tables in results/, figures in figures/.")
