"""Task 2 - Step 1: data check and exploratory data analysis of Jena Climate 2009-2016."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ holds config.py
import zipfile
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import (RAW_DIR, T2_RESULTS, T2_FIGURES, JENA_URL, JENA_ZIP, JENA_CSV,
                    TARGET, INPUT_HOURS, HORIZON)

# ---------- download dataset if missing ----------
if not os.path.exists(JENA_CSV):
    if not os.path.exists(JENA_ZIP):
        print("Downloading Jena Climate...")
        urllib.request.urlretrieve(JENA_URL, JENA_ZIP)
    with zipfile.ZipFile(JENA_ZIP) as z:
        z.extractall(RAW_DIR)

df = pd.read_csv(JENA_CSV)
df["Date Time"] = pd.to_datetime(df["Date Time"], format="%d.%m.%Y %H:%M:%S")
FEATURES = [c for c in df.columns if c != "Date Time"]

print("File:", JENA_CSV)
print("Shape:", df.shape)
print("Columns:", list(df.columns))
print(df.head().to_string())

# ---------- data integrity check (raw 10-minute data) ----------
step = df["Date Time"].diff()
check = pd.Series({
    "Rows": len(df),
    "Variables (excluding Date Time)": len(FEATURES),
    "First timestamp": df["Date Time"].min(),
    "Last timestamp": df["Date Time"].max(),
    "Most common time step": step.mode()[0],
    "Missing values": int(df.isna().sum().sum()),
    "Duplicate rows": int(df.duplicated().sum()),
    "Duplicate timestamps": int(df["Date Time"].duplicated().sum()),
    "Timestamps out of order": int((step < pd.Timedelta(0)).sum()),
    "Gaps longer than 10 minutes": int((step > pd.Timedelta(minutes=10)).sum()),
    "Longest gap": step.max(),
    "wv (m/s) = -9999": int((df["wv (m/s)"] == -9999).sum()),
    "max. wv (m/s) = -9999": int((df["max. wv (m/s)"] == -9999).sum()),
}, name="value")
check.to_csv(os.path.join(T2_RESULTS, "t2_data_check.csv"), header=True, index_label="check")
print("\n=== Data integrity check (10-minute data) ===")
print(check.to_string())

# fix order and duplicates first, then look for real gaps in time
df = df.sort_values("Date Time").drop_duplicates("Date Time").reset_index(drop=True)
step = df["Date Time"].diff()
print("\nAfter sorting and removing duplicate timestamps:", len(df), "rows")
print("Gaps longer than 10 minutes:", int((step > pd.Timedelta(minutes=10)).sum()))

gaps = df.loc[step > pd.Timedelta(minutes=10), "Date Time"].to_frame("gap_ends_at")
gaps["gap_starts_after"] = df["Date Time"].shift(1)[gaps.index]
gaps["gap_length"] = gaps["gap_ends_at"] - gaps["gap_starts_after"]
gaps = gaps.sort_values("gap_length", ascending=False)[["gap_starts_after", "gap_ends_at", "gap_length"]]
gaps.to_csv(os.path.join(T2_RESULTS, "t2_time_gaps.csv"), index=False)
print("\nLongest 5 gaps:")
print(gaps.head().to_string(index=False))

# ---------- descriptive statistics of the raw data ----------
desc = df[FEATURES].describe().T
desc.to_csv(os.path.join(T2_RESULTS, "t2_descriptive_stats_raw.csv"))
print("\n=== Descriptive statistics (raw) ===")
print(desc.to_string())

# the wind speed sensors write -9999 when they fail: replace with 0 (same fix as the TensorFlow tutorial)
for col in ["wv (m/s)", "max. wv (m/s)"]:
    df.loc[df[col] == -9999, col] = 0.0
print("\nAfter fix: min wv =", df["wv (m/s)"].min(), "| min max. wv =", df["max. wv (m/s)"].min())

# ---------- hourly data (the resolution used for modelling) ----------
hourly = df[(df["Date Time"].dt.minute == 0) & (df["Date Time"].dt.second == 0)].copy()
hourly = hourly.drop_duplicates("Date Time").set_index("Date Time")
full_range = pd.date_range(hourly.index.min(), hourly.index.max(), freq="h")
missing_hours = full_range.difference(hourly.index)
hourly_check = pd.Series({
    "Hourly rows (timestamps on the hour)": len(hourly),
    "Expected hours from first to last": len(full_range),
    "Missing hours": len(missing_hours),
    "Missing hours (%)": 100 * len(missing_hours) / len(full_range),
}, name="value")
hourly_check.to_csv(os.path.join(T2_RESULTS, "t2_hourly_check.csv"), header=True, index_label="check")
print("\n=== Hourly data ===")
print(hourly_check.to_string())

desc_h = hourly[FEATURES].describe().T
desc_h.to_csv(os.path.join(T2_RESULTS, "t2_descriptive_stats_hourly.csv"))

# ---------- target over time ----------
T = hourly[TARGET]
fig, axes = plt.subplots(2, 1, figsize=(12, 7))
axes[0].plot(T.index, T.values, lw=0.3, color="steelblue")
axes[0].plot(T.rolling(24 * 30, center=True).mean(), color="darkred", lw=1.2, label="30-day moving average")
axes[0].set_title("Hourly air temperature, Jena 2009-2016")
axes[0].set_ylabel("T (degC)")
axes[0].legend(loc="lower left")
week = T["2016-07-01":"2016-07-14"]
axes[1].plot(week.index, week.values, marker=".", ms=3, lw=0.8, color="steelblue")
axes[1].set_title("Two weeks in detail (1-14 July 2016): clear day-night cycle")
axes[1].set_ylabel("T (degC)")
plt.tight_layout()
plt.savefig(os.path.join(T2_FIGURES, "t2_target_series.png"), dpi=150)
plt.close()

# ---------- all variables over time ----------
fig, axes = plt.subplots(7, 2, figsize=(13, 16), sharex=True)
for ax, col in zip(axes.ravel(), FEATURES):
    ax.plot(hourly.index, hourly[col], lw=0.2, color="steelblue")
    ax.set_title(col, fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(T2_FIGURES, "t2_features_over_time.png"), dpi=120)
plt.close()

# ---------- distributions ----------
fig, axes = plt.subplots(4, 4, figsize=(14, 11))
for ax, col in zip(axes.ravel(), FEATURES):
    ax.hist(hourly[col], bins=50, color="steelblue")
    ax.set_title(col, fontsize=10)
for ax in axes.ravel()[len(FEATURES):]:
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(T2_FIGURES, "t2_distributions.png"), dpi=120)
plt.close()

# ---------- correlation ----------
corr = hourly[FEATURES].corr()
plt.figure(figsize=(11, 9))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, annot_kws={"size": 7})
plt.title("Pearson correlation between variables (hourly data)")
plt.tight_layout()
plt.savefig(os.path.join(T2_FIGURES, "t2_correlation_heatmap.png"), dpi=150)
plt.close()

corr_target = corr[TARGET].drop(TARGET).sort_values(key=np.abs, ascending=False).to_frame("corr_with_T")
corr_target.to_csv(os.path.join(T2_RESULTS, "t2_correlation_with_target.csv"), index_label="variable")
print("\n=== Correlation with", TARGET, "===")
print(corr_target.to_string())

pairs = []
for i, a in enumerate(FEATURES):
    for b in FEATURES[i + 1:]:
        if abs(corr.loc[a, b]) >= 0.95:
            pairs.append({"variable_1": a, "variable_2": b, "corr": corr.loc[a, b]})
pairs = pd.DataFrame(pairs, columns=["variable_1", "variable_2", "corr"])
pairs = pairs.sort_values("corr", key=np.abs, ascending=False)
pairs.to_csv(os.path.join(T2_RESULTS, "t2_high_correlation_pairs.csv"), index=False)
print("\n=== Pairs with |corr| >= 0.95 (redundant information) ===")
print(pairs.to_string(index=False))

# ---------- seasonality: day-night and yearly cycles ----------
by_hour = T.groupby(T.index.hour).agg(["mean", "std"])
by_month = T.groupby(T.index.month).agg(["mean", "std"])
by_year = T.groupby(T.index.year).agg(["mean", "min", "max", "count"])
by_year = by_year[by_year.index <= 2016]          # 2017 holds only the last timestamp (01.01.2017 00:00)
by_hour.to_csv(os.path.join(T2_RESULTS, "t2_temperature_by_hour.csv"), index_label="hour")
by_month.to_csv(os.path.join(T2_RESULTS, "t2_temperature_by_month.csv"), index_label="month")
by_year.to_csv(os.path.join(T2_RESULTS, "t2_temperature_by_year.csv"), index_label="year")
print("\n=== Temperature by hour of day ===")
print(by_hour.to_string())
print("\n=== Temperature by month ===")
print(by_month.to_string())
print("\n=== Temperature by year ===")
print(by_year.to_string())

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(by_hour.index, by_hour["mean"], marker="o", color="steelblue")
axes[0].fill_between(by_hour.index, by_hour["mean"] - by_hour["std"], by_hour["mean"] + by_hour["std"],
                     color="steelblue", alpha=0.15, label="mean ± 1 SD")
axes[0].set_xticks(range(0, 24, 2))
axes[0].set_title("Daily cycle: mean temperature by hour")
axes[0].set_xlabel("Hour of day")
axes[0].set_ylabel("T (degC)")
axes[0].legend()
axes[1].plot(by_month.index, by_month["mean"], marker="o", color="darkred")
axes[1].fill_between(by_month.index, by_month["mean"] - by_month["std"], by_month["mean"] + by_month["std"],
                     color="darkred", alpha=0.15, label="mean ± 1 SD")
axes[1].set_xticks(range(1, 13))
axes[1].set_title("Yearly cycle: mean temperature by month")
axes[1].set_xlabel("Month")
axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(T2_FIGURES, "t2_seasonality.png"), dpi=150)
plt.close()

# ---------- autocorrelation of the target (on the full hourly grid) ----------
T_grid = T.reindex(full_range)
max_lag = 72
acf = pd.Series({lag: T_grid.autocorr(lag) for lag in range(1, max_lag + 1)}, name="autocorrelation")
acf.to_csv(os.path.join(T2_RESULTS, "t2_autocorrelation.csv"), index_label="lag_hours")
print("\n=== Autocorrelation of T ===")
print(acf.loc[[1, 2, 3, 4, 5, 6, 12, 24, 48, 72]].to_string())

plt.figure(figsize=(10, 4))
plt.bar(acf.index, acf.values, color="steelblue")
plt.axvline(INPUT_HOURS, color="darkred", ls="--", label=f"{INPUT_HOURS} h = input window")
plt.xlabel("Lag (hours)")
plt.ylabel("Autocorrelation")
plt.title("Autocorrelation of hourly temperature")
plt.ylim(0, 1)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(T2_FIGURES, "t2_autocorrelation.png"), dpi=150)
plt.close()

# ---------- how much does T change over the forecast horizon? ----------
rows = []
for h in range(1, HORIZON + 1):
    diff = (T_grid.shift(-h) - T_grid).dropna()
    rows.append({"hours_ahead": h, "mean_abs_change": diff.abs().mean(),
                 "rmse_of_change": np.sqrt((diff ** 2).mean()), "max_abs_change": diff.abs().max()})
change = pd.DataFrame(rows)
change.to_csv(os.path.join(T2_RESULTS, "t2_change_by_horizon.csv"), index=False)
print("\n=== Change of T over the next h hours (= error of 'tomorrow = today' at each step) ===")
print(change.to_string(index=False))

# ---------- wind: speed + direction vs wind vector ----------
wd_rad = np.deg2rad(hourly["wd (deg)"])
wx = hourly["wv (m/s)"] * np.cos(wd_rad)
wy = hourly["wv (m/s)"] * np.sin(wd_rad)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
h0 = axes[0].hist2d(hourly["wd (deg)"], hourly["wv (m/s)"], bins=(50, 50), vmax=400, cmap="Blues")
plt.colorbar(h0[3], ax=axes[0])
axes[0].set_xlabel("Wind direction (deg)")
axes[0].set_ylabel("Wind speed (m/s)")
axes[0].set_title("Before: direction in degrees (0 and 360 look far apart)")
h1 = axes[1].hist2d(wx, wy, bins=(50, 50), vmax=400, cmap="Blues")
plt.colorbar(h1[3], ax=axes[1])
axes[1].set_xlabel("Wind X (m/s)")
axes[1].set_ylabel("Wind Y (m/s)")
axes[1].set_title("After: wind vector (Wx, Wy)")
axes[1].set_aspect("equal")
plt.tight_layout()
plt.savefig(os.path.join(T2_FIGURES, "t2_wind_vector.png"), dpi=150)
plt.close()

print("\nDone. Tables saved to results/, figures saved to figures/.")
