"""Task 2 - Step 6: load the saved models and predict (no training).

1. Predicts every test window and saves the forecasts next to the actual values.
2. Recomputes the test metrics from these forecasts (they must equal results/t2_test_metrics.csv).
3. Forecasts the 5 hours after the last observation in the data (01.01.2017 00:00).
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ holds config.py
import config  # noqa: F401  (sets the plotting backend and TensorFlow log level first)
import numpy as np
import pandas as pd
import keras

from config import MODELS_DIR, T2_RESULTS, TARGET, INPUT_HOURS, HORIZON
from t2_utils import load_hourly, make_windows, inverse_target
from t2_models import regression_metrics

MODELS = {"seq2seq": "t2_seq2seq", "seq2seq_attention": "t2_seq2seq_attention"}

df, scaler, features = load_hourly()
X_test, y_test, origin = make_windows(df, features, "test")
y_true = inverse_target(y_test, scaler)

out = pd.DataFrame({"forecast_made_at": origin})
for s in range(HORIZON):
    out[f"actual_t+{s + 1}"] = y_true[:, s]
metrics = []
models = {}
for short, name in MODELS.items():
    path = os.path.join(MODELS_DIR, f"{name}.keras")
    models[short] = keras.models.load_model(path)
    print("Loaded", path)
    pred = inverse_target(models[short].predict(X_test, batch_size=1024, verbose=0), scaler)
    for s in range(HORIZON):
        out[f"{short}_t+{s + 1}"] = pred[:, s]
    metrics.append({"model": name, **regression_metrics(y_true, pred)})

out.to_csv(os.path.join(T2_RESULTS, "t2_test_predictions.csv"), index=False)
print(f"\nSaved {len(out)} test forecasts to results/t2_test_predictions.csv")
print(out.head().to_string(index=False))
print("\n=== Test metrics recomputed from the saved models (all 5 steps) ===")
print(pd.DataFrame(metrics).to_string(index=False))

# ---------- forecast after the last observation ----------
last = df[features].iloc[-INPUT_HOURS:]
assert not last.isna().any().any(), "the last 24 hours contain a missing hour"
x = last.to_numpy(dtype="float32")[None, ...]
future = pd.date_range(last.index[-1] + pd.Timedelta(hours=1), periods=HORIZON, freq="h")
table = pd.DataFrame({"hour": future})
for short in MODELS:
    table[short] = inverse_target(models[short].predict(x, verbose=0)[0], scaler)
print(f"\n=== Forecast of {TARGET} for the 5 hours after the last observation "
      f"({last.index[-1]:%d.%m.%Y %H:%M}, T = {inverse_target(last[TARGET].iloc[-1], scaler):.2f} degC) ===")
print(table.to_string(index=False))
