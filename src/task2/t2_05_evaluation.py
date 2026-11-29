"""Task 2 - Step 5: evaluate the persistence baseline and the two Encoder-Decoder models on the test set."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ holds config.py
import config  # noqa: F401  (sets the plotting backend and TensorFlow log level first)
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import keras

from config import MODELS_DIR, T2_RESULTS, T2_FIGURES, TARGET, INPUT_HOURS, HORIZON
from t2_utils import load_hourly, make_windows, inverse_target
from t2_models import attention_weights, regression_metrics

df, scaler, features = load_hourly()
X_test, y_test, origin = make_windows(df, features, "test")
y_true = inverse_target(y_test, scaler)                       # (samples, 5) in degC
print("Test windows:", X_test.shape, "| first forecast made at", origin[0], "| last at", origin[-1])

# ---------- predictions ----------
t_col = features.index(TARGET)
preds = {"Persistence": inverse_target(np.repeat(X_test[:, -1, t_col:t_col + 1], HORIZON, axis=1), scaler)}
MODELS = {"Seq2Seq LSTM": "t2_seq2seq", "Seq2Seq LSTM + Attention": "t2_seq2seq_attention"}
loaded = {}
for label, name in MODELS.items():
    loaded[label] = keras.models.load_model(os.path.join(MODELS_DIR, f"{name}.keras"))
    preds[label] = inverse_target(loaded[label].predict(X_test, batch_size=1024, verbose=0), scaler)

# ---------- metrics per forecast step and overall ----------
rows = []
for label, p in preds.items():
    for s in range(HORIZON):
        rows.append({"model": label, "step": f"t+{s + 1}", **regression_metrics(y_true[:, s], p[:, s])})
    rows.append({"model": label, "step": "all 5 steps", **regression_metrics(y_true, p)})
by_step = pd.DataFrame(rows)
by_step.to_csv(os.path.join(T2_RESULTS, "t2_test_metrics_by_step.csv"), index=False)
print("\n=== Test metrics by forecast step (MAE, RMSE in degC) ===")
print(by_step.to_string(index=False))

overall = by_step[by_step["step"] == "all 5 steps"].drop(columns="step").set_index("model")
base_rmse = overall.loc["Persistence", "RMSE"]
overall["RMSE_reduction_vs_persistence_%"] = 100 * (1 - overall["RMSE"] / base_rmse)
for label, name in MODELS.items():
    with open(os.path.join(T2_RESULTS, f"{name}_summary.json")) as f:
        s = json.load(f)
    overall.loc[label, "parameters"] = s["parameters"]
    overall.loc[label, "best_epoch"] = s["best_epoch"]
    overall.loc[label, "train_time_min"] = s["train_time_min"]
overall.to_csv(os.path.join(T2_RESULTS, "t2_test_metrics.csv"))
print("\n=== Test metrics over all 5 steps ===")
print(overall.to_string())

# ---------- error by month (best model vs persistence) ----------
months = np.array([(origin + pd.Timedelta(hours=s + 1)).month for s in range(HORIZON)]).T   # month of each target
best_label = overall.drop(index="Persistence")["RMSE"].idxmin()
month_rows = []
for m in range(1, 13):
    mask = months == m
    if mask.any():
        month_rows.append({"month": m, "targets": int(mask.sum()),
                           f"MAE {best_label}": float(np.abs(preds[best_label] - y_true)[mask].mean()),
                           "MAE Persistence": float(np.abs(preds["Persistence"] - y_true)[mask].mean())})
by_month = pd.DataFrame(month_rows)
by_month.to_csv(os.path.join(T2_RESULTS, "t2_test_mae_by_month.csv"), index=False)
print(f"\n=== MAE by month of the target (best model: {best_label}) ===")
print(by_month.to_string(index=False))

# ---------- attention weights ----------
att_model = loaded["Seq2Seq LSTM + Attention"]
W = attention_weights(att_model, X_test)                       # (samples, 5, 24)
mean_W = pd.DataFrame(W.mean(axis=0), index=[f"t+{s + 1}" for s in range(HORIZON)],
                      columns=[f"t-{INPUT_HOURS - 1 - j}" if j < INPUT_HOURS - 1 else "t" for j in range(INPUT_HOURS)])
mean_W.to_csv(os.path.join(T2_RESULTS, "t2_attention_mean_weights.csv"))
print("\n=== Mean attention weight on each input hour (rows: forecast step) ===")
print(mean_W.to_string())
print("Input hour with the largest mean weight:", dict(mean_W.idxmax(axis=1)))

# ---------- figures ----------
colours = {"Persistence": "gray", "Seq2Seq LSTM": "steelblue", "Seq2Seq LSTM + Attention": "darkred"}

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for label, name in MODELS.items():
    h = pd.read_csv(os.path.join(T2_RESULTS, f"{name}_history.csv"), index_col="epoch")
    axes[0].plot(h.index, h["val_loss"], marker=".", color=colours[label], label=label)
    axes[1].plot(h.index, h["val_mae_degC"], marker=".", color=colours[label], label=label)
axes[0].set_title("Validation loss (MSE, standardised)")
axes[1].set_title("Validation MAE (degC)")
for ax in axes:
    ax.set_xlabel("Epoch")
    ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(T2_FIGURES, "t2_learning_curves.png"), dpi=150)
plt.close()

steps = by_step[by_step["step"] != "all 5 steps"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for label in preds:
    part = steps[steps["model"] == label]
    for ax, metric in zip(axes, ["MAE", "RMSE", "NSE"]):
        ax.plot(part["step"], part[metric], marker="o", color=colours[label], label=label)
for ax, metric in zip(axes, ["MAE (degC)", "RMSE (degC)", "NSE"]):
    ax.set_title(f"Test {metric} by forecast step")
    ax.set_xlabel("Forecast step")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(T2_FIGURES, "t2_metrics_by_step.png"), dpi=150)
plt.close()

fig, axes = plt.subplots(2, 1, figsize=(12, 7))
for ax, (start, title) in zip(axes, [("2016-01-10", "Winter week"), ("2016-07-10", "Summer week")]):
    lo, hi = pd.Timestamp(start), pd.Timestamp(start) + pd.Timedelta(days=7)
    for s, style in [(0, "-"), (HORIZON - 1, "--")]:
        t_target = origin + pd.Timedelta(hours=s + 1)
        sel = (t_target >= lo) & (t_target < hi)
        if s == 0:
            ax.plot(t_target[sel], y_true[sel, 0], color="black", lw=1.2, label="Actual")
        ax.plot(t_target[sel], preds[best_label][sel, s], style, color=colours[best_label], lw=1,
                label=f"{best_label}, forecast made {s + 1} h before")
    ax.set_title(f"{title} in the test set ({lo:%d.%m.%Y} - {hi:%d.%m.%Y})")
    ax.set_ylabel("T (degC)")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(T2_FIGURES, "t2_forecast_examples.png"), dpi=150)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, s in zip(axes, [0, HORIZON - 1]):
    met = regression_metrics(y_true[:, s], preds[best_label][:, s])
    ax.scatter(y_true[:, s], preds[best_label][:, s], s=2, alpha=0.3, color=colours[best_label])
    lim = [y_true.min() - 1, y_true.max() + 1]
    ax.plot(lim, lim, color="black", lw=0.8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Actual T (degC)")
    ax.set_ylabel("Predicted T (degC)")
    ax.set_title(f"{best_label}, step t+{s + 1}\nR2 = {met['R2']:.4f}, RMSE = {met['RMSE']:.4f} degC")
plt.tight_layout()
plt.savefig(os.path.join(T2_FIGURES, "t2_scatter.png"), dpi=150)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw={"width_ratios": [1.6, 1]})
im = axes[0].imshow(mean_W.values, aspect="auto", cmap="viridis")
axes[0].set_xticks(range(INPUT_HOURS))
axes[0].set_xticklabels(mean_W.columns, rotation=90, fontsize=8)
axes[0].set_yticks(range(HORIZON))
axes[0].set_yticklabels(mean_W.index)
axes[0].set_xlabel("Input hour (t = last observed hour)")
axes[0].set_ylabel("Forecast step")
axes[0].set_title("Mean attention weights on the test set")
plt.colorbar(im, ax=axes[0])
for s in [0, HORIZON - 1]:
    axes[1].plot(range(INPUT_HOURS), mean_W.iloc[s].values, marker=".", label=f"forecast t+{s + 1}")
axes[1].set_xticks(range(0, INPUT_HOURS, 3))
axes[1].set_xticklabels(mean_W.columns[::3], rotation=90, fontsize=8)
axes[1].set_title("Mean weight per input hour")
axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(T2_FIGURES, "t2_attention_weights.png"), dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(by_month["month"], by_month[f"MAE {best_label}"], marker="o", color=colours[best_label], label=best_label)
ax.plot(by_month["month"], by_month["MAE Persistence"], marker="o", color="gray", label="Persistence")
ax.set_xticks(range(1, 13))
ax.set_xlabel("Month of the forecast hour")
ax.set_ylabel("MAE over the 5 steps (degC)")
ax.set_title("Test error by month")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(T2_FIGURES, "t2_error_by_month.png"), dpi=150)
plt.close()

print("\nDone. Tables saved to results/, figures saved to figures/.")
