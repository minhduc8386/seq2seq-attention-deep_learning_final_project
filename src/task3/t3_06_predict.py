"""Task 3 - Step 6: load the saved models and read amounts (no training).

1. Reads every test image with both models and saves the results next to the true labels.
2. Recomputes the sequence accuracy (must equal results/t3_test_metrics.csv).
3. Reads one image file given on the command line, e.g.
   python src/t3_06_predict.py data/raw/ORAND-CAR-2014/CAR-A/a_test_images/a_car_007000.png
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ holds config.py
import config  # noqa: F401  (sets the plotting backend and TensorFlow log level first)
import sys
import numpy as np
import pandas as pd
import keras

from config import MODELS_DIR, T3_RESULTS
from t3_utils import load_split, to_model_input
from t3_models import greedy_decode

MODELS = {"cnn_lstm": "t3_cnn_lstm", "cnn_lstm_attention": "t3_cnn_lstm_attention"}
models = {}
for short, name in MODELS.items():
    path = os.path.join(MODELS_DIR, f"{name}.keras")
    models[short] = keras.models.load_model(path)
    print("Loaded", path)

X, _, _, labels, subsets = load_split("test")
d = np.load(os.path.join(os.path.dirname(MODELS_DIR), "data", "processed", "t3_data.npz"))
out = pd.DataFrame({"file": d["file_test"], "subset": subsets, "true": labels.astype(str)})
for short in MODELS:
    _, out[short] = greedy_decode(models[short], X)
out.to_csv(os.path.join(T3_RESULTS, "t3_test_predictions.csv"), index=False)
print(f"\nSaved {len(out)} test predictions to results/t3_test_predictions.csv")
print(out.head(10).to_string(index=False))
print("\nSequence accuracy recomputed from the saved models:")
for short in MODELS:
    print(f"  {short}: {np.mean(out['true'] == out[short]):.6f}")

if len(sys.argv) > 1:
    img = to_model_input(sys.argv[1])[None, ..., None]
    for short in MODELS:
        print(f"{os.path.basename(sys.argv[1])} -> {short}: {greedy_decode(models[short], img)[1][0]}")
