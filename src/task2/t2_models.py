"""Task 2: Encoder-Decoder models, training helper and evaluation metrics."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ holds config.py
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import keras
from keras import layers

from config import (MODELS_DIR, T2_RESULTS, T2_FIGURES, INPUT_HOURS, HORIZON, TARGET,
                    T2_UNITS, T2_BATCH, T2_EPOCHS, T2_PATIENCE, T2_LR)


def build_seq2seq(n_features, attention, units=T2_UNITS):
    """LSTM encoder -> LSTM decoder that outputs the next HORIZON hours of temperature.

    Encoder: reads the 24 input hours; its last hidden state h and cell state c summarise them.
    Decoder: starts from (h, c) and runs HORIZON steps; its input at every step is h (RepeatVector).
    Attention (additive, Bahdanau formula): at each decoder step a score is computed for each of the 24
    encoder outputs, score = v . tanh(W_q * decoder_state + W_k * encoder_output); the softmax of the
    scores weights the encoder outputs into a context vector, which is joined to the decoder output.

    Two simplifications compared with the lecture slides:
    - the query is the decoder output of the CURRENT step (Bahdanau uses the state of the previous step);
    - the decoder input at every step is the encoder summary h, not the previous prediction
      (the output is a number, so feeding back predictions is not needed for a 5-step forecast).
    """
    inp = keras.Input(shape=(INPUT_HOURS, n_features), name="past_24_hours")
    enc_seq, h, c = layers.LSTM(units, return_sequences=True, return_state=True, name="encoder_lstm")(inp)
    dec_in = layers.RepeatVector(HORIZON, name="repeat_encoder_state")(h)
    dec_seq = layers.LSTM(units, return_sequences=True, name="decoder_lstm")(dec_in, initial_state=[h, c])
    if attention:
        query = layers.Dense(units, use_bias=False, name="W_query")(dec_seq)
        key = layers.Dense(units, use_bias=False, name="W_key")(enc_seq)
        context = layers.AdditiveAttention(name="bahdanau_attention")([query, enc_seq, key])
        dec_seq = layers.Concatenate(name="decoder_and_context")([dec_seq, context])
    out = layers.TimeDistributed(layers.Dense(1), name="output_per_step")(dec_seq)
    out = layers.Reshape((HORIZON,), name="forecast_5_hours")(out)
    return keras.Model(inp, out, name="seq2seq_attention" if attention else "seq2seq")


def attention_weights(model, X, batch=2000):
    """Attention weights of a trained attention model: shape (samples, HORIZON, INPUT_HOURS).

    Same formula as keras AdditiveAttention: score = sum(scale * tanh(query + key)), softmax over the
    24 input hours. Row [i, s, :] tells how much forecast step s of sample i looks at each input hour.
    """
    sub = keras.Model(model.input, [model.get_layer("W_query").output, model.get_layer("W_key").output])
    att = model.get_layer("bahdanau_attention")
    scale = np.asarray(att.scale) if att.use_scale else 1.0
    Q, K = sub.predict(X, batch_size=1024, verbose=0)                  # (n, 5, units), (n, 24, units)
    out = []
    for i in range(0, len(X), batch):
        q, k = Q[i:i + batch], K[i:i + batch]
        s = np.sum(scale * np.tanh(q[:, :, None, :] + k[:, None, :, :]), axis=-1)
        s = np.exp(s - s.max(axis=-1, keepdims=True))
        out.append(s / s.sum(axis=-1, keepdims=True))
    return np.concatenate(out)


def train_model(model, name, X_tr, y_tr, X_va, y_va, target_std):
    """Train with early stopping, save the best model (.keras), history, summary and learning curve."""
    model.compile(optimizer=keras.optimizers.Adam(T2_LR), loss="mse", metrics=["mae"])
    model.summary()
    path = os.path.join(MODELS_DIR, f"{name}.keras")
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=T2_PATIENCE, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(path, monitor="val_loss", save_best_only=True),
    ]
    start = time.time()
    hist = model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=T2_EPOCHS, batch_size=T2_BATCH,
                     shuffle=True, callbacks=callbacks, verbose=2)
    minutes = (time.time() - start) / 60

    h = pd.DataFrame(hist.history)
    h.index = np.arange(1, len(h) + 1)
    h["mae_degC"] = h["mae"] * target_std            # MAE on scaled data x SD = MAE in degC
    h["val_mae_degC"] = h["val_mae"] * target_std
    h.to_csv(os.path.join(T2_RESULTS, f"{name}_history.csv"), index_label="epoch")
    best = int(h["val_loss"].idxmin())
    summary = {"model": name, "parameters": int(model.count_params()), "epochs_run": len(h),
               "best_epoch": best, "best_val_loss_scaled_mse": float(h.loc[best, "val_loss"]),
               "best_val_mae_degC": float(h.loc[best, "val_mae_degC"]),
               "train_time_min": minutes, "batch_size": T2_BATCH, "learning_rate": T2_LR,
               "units": T2_UNITS, "max_epochs": T2_EPOCHS, "patience": T2_PATIENCE}
    with open(os.path.join(T2_RESULTS, f"{name}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(h.index, h["loss"], label="train")
    axes[0].plot(h.index, h["val_loss"], label="validation")
    axes[0].set_title("Loss (MSE on standardised temperature)")
    axes[1].plot(h.index, h["mae_degC"], label="train")
    axes[1].plot(h.index, h["val_mae_degC"], label="validation")
    axes[1].set_title("MAE (degC)")
    for ax in axes:
        ax.axvline(best, color="gray", ls=":", label=f"best epoch ({best})")
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.suptitle(name)
    plt.tight_layout()
    plt.savefig(os.path.join(T2_FIGURES, f"{name}_curve.png"), dpi=150)
    plt.close()
    return model, summary


def regression_metrics(y_true, y_pred):
    """R2 = squared Pearson correlation; NSE = 1 - SSE / SST (Nash-Sutcliffe); MAE and RMSE in degC."""
    y_true, y_pred = np.ravel(y_true), np.ravel(y_pred)
    err = y_pred - y_true
    return {"R2": float(np.corrcoef(y_true, y_pred)[0, 1] ** 2),
            "NSE": float(1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2)),
            "MAE": float(np.mean(np.abs(err))),
            "RMSE": float(np.sqrt(np.mean(err ** 2)))}
