"""Task 2 - Step 4: train the Seq2Seq LSTM Encoder-Decoder with Bahdanau attention."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ holds config.py
import config  # noqa: F401  (sets the plotting backend and TensorFlow log level first)
import keras

from config import RANDOM_STATE, TARGET
from t2_utils import load_hourly, make_windows
from t2_models import build_seq2seq, train_model

keras.utils.set_random_seed(RANDOM_STATE)

df, scaler, features = load_hourly()
X_train, y_train, _ = make_windows(df, features, "train")
X_val, y_val, _ = make_windows(df, features, "val")
print("X_train:", X_train.shape, "| y_train:", y_train.shape)
print("X_val  :", X_val.shape, "| y_val  :", y_val.shape)

model = build_seq2seq(n_features=len(features), attention=True)
train_model(model, "t2_seq2seq_attention", X_train, y_train, X_val, y_val, target_std=scaler.loc[TARGET, "std"])
