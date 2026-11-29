"""Task 2 - Step 7 (robustness check): is the difference between the two models larger than the effect of
random initialisation? Both models are retrained with 3 random seeds and evaluated on the test set.
The models trained here are not saved; the main models stay those of steps 3 and 4.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ holds config.py
import config  # noqa: F401  (sets the plotting backend and TensorFlow log level first)
import time
import pandas as pd
import keras

from config import T2_RESULTS, TARGET, T2_BATCH, T2_EPOCHS, T2_PATIENCE, T2_LR
from t2_utils import load_hourly, make_windows, inverse_target
from t2_models import build_seq2seq, regression_metrics

SEEDS = [42, 43, 44]

df, scaler, features = load_hourly()
X_tr, y_tr, _ = make_windows(df, features, "train")
X_va, y_va, _ = make_windows(df, features, "val")
X_te, y_te, _ = make_windows(df, features, "test")
y_true = inverse_target(y_te, scaler)

rows = []
for seed in SEEDS:
    for attention in [False, True]:
        keras.utils.set_random_seed(seed)
        model = build_seq2seq(len(features), attention=attention)
        model.compile(optimizer=keras.optimizers.Adam(T2_LR), loss="mse", metrics=["mae"])
        start = time.time()
        hist = model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=T2_EPOCHS, batch_size=T2_BATCH,
                         shuffle=True, verbose=0,
                         callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=T2_PATIENCE,
                                                                  restore_best_weights=True)])
        pred = inverse_target(model.predict(X_te, batch_size=1024, verbose=0), scaler)
        val_loss = hist.history["val_loss"]
        row = {"seed": seed, "model": "Seq2Seq LSTM + Attention" if attention else "Seq2Seq LSTM",
               "epochs_run": len(val_loss), "best_epoch": int(pd.Series(val_loss).idxmin()) + 1,
               "train_time_min": (time.time() - start) / 60, **regression_metrics(y_true, pred)}
        rows.append(row)
        print(row, flush=True)

runs = pd.DataFrame(rows)
runs.to_csv(os.path.join(T2_RESULTS, "t2_seed_check_runs.csv"), index=False)
summary = runs.groupby("model")[["R2", "NSE", "MAE", "RMSE"]].agg(["mean", "std", "min", "max"])
summary.to_csv(os.path.join(T2_RESULTS, "t2_seed_check_summary.csv"))
print("\n=== Test metrics over all 5 steps, 3 seeds per model ===")
print(runs.to_string(index=False))
print("\n=== Mean / SD / min / max over the 3 seeds ===")
print(summary.to_string())
