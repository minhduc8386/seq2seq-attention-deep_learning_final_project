"""Task 3 - Step 4: train the CNN encoder + LSTM decoder with Bahdanau attention."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ holds config.py
import config  # noqa: F401  (sets the plotting backend and TensorFlow log level first)
import keras

from config import RANDOM_STATE
from t3_utils import load_split
from t3_models import build_model, train_model

keras.utils.set_random_seed(RANDOM_STATE)

X_tr, Yin_tr, Yout_tr, _, _ = load_split("train")
X_va, Yin_va, Yout_va, _, _ = load_split("val")
print("Train:", X_tr.shape, Yin_tr.shape, "| Validation:", X_va.shape, Yin_va.shape)

model = build_model(attention=True)
train_model(model, "t3_cnn_lstm_attention", (X_tr, Yin_tr, Yout_tr), (X_va, Yin_va, Yout_va))
