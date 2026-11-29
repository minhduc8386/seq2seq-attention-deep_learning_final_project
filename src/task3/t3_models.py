"""Task 3: CNN encoder + LSTM decoder (with or without attention), training helper, greedy decoding, metrics."""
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

from config import (MODELS_DIR, T3_RESULTS, T3_FIGURES, IMG_HEIGHT, IMG_WIDTH, DEC_STEPS, PAD, START,
                    VOCAB_SIZE, T3_UNITS, T3_EMBED, T3_BATCH, T3_EPOCHS, T3_PATIENCE, T3_LR)
from t3_utils import decode_tokens


def conv_block(x, filters, pool, name):
    """Conv 3x3 -> Batch Normalization -> ReLU -> Max pooling."""
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    x = layers.Activation("relu", name=f"{name}_relu")(x)
    return layers.MaxPooling2D(pool, name=f"{name}_pool")(x)


def build_model(attention, units=T3_UNITS):
    """Image + previous tokens -> probability of the next token at each of the 9 decoder steps.

    Encoder: 4 conv blocks turn the 32 x 192 image into a 1 x 48 x 256 feature map, i.e. a sequence
    of 48 column vectors read from left to right (each column covers a narrow vertical strip of the image).
    A bidirectional LSTM (64 units each way) reads this sequence; its 48 outputs (128 values each) are the
    encoder outputs h_1 ... h_48, and its final states form the context vector c = initial (h0, c0) of the decoder.
    Decoder (LSTM): reads the previous token (<start>, then the digits) and predicts the next token.
    Attention (additive, Bahdanau formula): at each step the decoder scores the 48 columns,
    softmax -> weights, weighted sum of the columns -> context, joined to the decoder output.
    """
    img = keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 1), name="image")
    x = layers.Rescaling(1.0 / 255, name="scale_0_1")(img)
    x = keras.Sequential([layers.RandomRotation(0.01, fill_mode="constant", fill_value=1.0),
                          layers.RandomTranslation(0.05, 0.03, fill_mode="constant", fill_value=1.0),
                          layers.RandomContrast(0.2)], name="augmentation")(x)   # active only in training
    x = conv_block(x, 32, (2, 2), "block1")    # 16 x 96
    x = conv_block(x, 64, (2, 2), "block2")    # 8 x 48
    x = conv_block(x, 128, (2, 1), "block3")   # 4 x 48
    x = conv_block(x, 256, (4, 1), "block4")   # 1 x 48
    columns = layers.Reshape((IMG_WIDTH // 4, 256), name="columns")(x)                  # (48, 256)
    # bidirectional LSTM over the 48 columns: each column vector now also knows its neighbours and its position
    enc_seq, fh, fc, bh, bc = layers.Bidirectional(
        layers.LSTM(units // 2, return_sequences=True, return_state=True), name="encoder_bilstm")(columns)
    h0 = layers.Concatenate(name="context_h")([fh, bh])     # final states of both directions = context vector
    c0 = layers.Concatenate(name="context_c")([fc, bc])

    prev = keras.Input(shape=(DEC_STEPS,), dtype="int32", name="previous_tokens")
    emb = layers.Embedding(VOCAB_SIZE, T3_EMBED, name="token_embedding")(prev)
    dec_seq = layers.LSTM(units, return_sequences=True, name="decoder_lstm")(emb, initial_state=[h0, c0])
    if attention:
        query = layers.Dense(units, use_bias=False, name="W_query")(dec_seq)
        key = layers.Dense(units, use_bias=False, name="W_key")(enc_seq)
        context = layers.AdditiveAttention(name="bahdanau_attention")([query, enc_seq, key])
        dec_seq = layers.Concatenate(name="decoder_and_context")([dec_seq, context])
    out = layers.Dense(VOCAB_SIZE, activation="softmax", name="next_token")(dec_seq)
    return keras.Model([img, prev], out, name="cnn_lstm_attention" if attention else "cnn_lstm")


def train_model(model, name, train, val):
    """train / val = (X, decoder input, decoder target). Padding positions get weight 0 in the loss."""
    (X_tr, Yin_tr, Yout_tr), (X_va, Yin_va, Yout_va) = train, val
    w_tr = (Yout_tr != PAD).astype("float32")
    w_va = (Yout_va != PAD).astype("float32")
    model.compile(optimizer=keras.optimizers.Adam(T3_LR), loss="sparse_categorical_crossentropy",
                  weighted_metrics=["accuracy"])
    model.summary()
    path = os.path.join(MODELS_DIR, f"{name}.keras")
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=T3_PATIENCE, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(path, monitor="val_loss", save_best_only=True),
    ]
    start = time.time()
    hist = model.fit([X_tr, Yin_tr], Yout_tr, sample_weight=w_tr,
                     validation_data=([X_va, Yin_va], Yout_va, w_va),
                     epochs=T3_EPOCHS, batch_size=T3_BATCH, shuffle=True, callbacks=callbacks, verbose=2)
    minutes = (time.time() - start) / 60

    h = pd.DataFrame(hist.history)
    h.index = np.arange(1, len(h) + 1)
    h.to_csv(os.path.join(T3_RESULTS, f"{name}_history.csv"), index_label="epoch")
    best = int(h["val_loss"].idxmin())
    summary = {"model": name, "parameters": int(model.count_params()), "epochs_run": len(h),
               "best_epoch": best, "best_val_loss": float(h.loc[best, "val_loss"]),
               "best_val_token_accuracy": float(h.loc[best, "val_accuracy"]),
               "train_time_min": minutes, "batch_size": T3_BATCH, "learning_rate": T3_LR,
               "units": T3_UNITS, "embedding": T3_EMBED, "max_epochs": T3_EPOCHS, "patience": T3_PATIENCE}
    with open(os.path.join(T3_RESULTS, f"{name}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(h.index, h["loss"], label="train")
    axes[0].plot(h.index, h["val_loss"], label="validation")
    axes[0].set_title("Loss (cross-entropy per token)")
    axes[1].plot(h.index, h["accuracy"], label="train")
    axes[1].plot(h.index, h["val_accuracy"], label="validation")
    axes[1].set_title("Token accuracy (correct next token, decoder fed the true previous tokens)")
    for ax in axes:
        ax.axvline(best, color="gray", ls=":", label=f"best epoch ({best})")
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.suptitle(name)
    plt.tight_layout()
    plt.savefig(os.path.join(T3_FIGURES, f"{name}_curve.png"), dpi=150)
    plt.close()
    return model, summary


def greedy_decode(model, X, batch=512):
    """Prediction without the true labels: start with <start>, at each step take the most likely token
    and feed it back as the next input. Returns the token ids (n, 9) and the digit strings."""
    n = len(X)
    prev = np.zeros((n, DEC_STEPS), dtype="int32")
    prev[:, 0] = START
    tokens = np.zeros((n, DEC_STEPS), dtype="int32")
    for t in range(DEC_STEPS):
        probs = model.predict([X, prev], batch_size=batch, verbose=0)
        tokens[:, t] = probs[:, t].argmax(axis=-1)
        if t + 1 < DEC_STEPS:
            prev[:, t + 1] = tokens[:, t]
    return tokens, [decode_tokens(t) for t in tokens]


def attention_weights(model, X, tokens, batch=512):
    """Attention weights (n, 9, 48) of the attention model while it generates `tokens`.
    Same formula as keras AdditiveAttention: score = sum(scale * tanh(query + key)), softmax over the 48 columns."""
    prev = np.zeros_like(tokens)
    prev[:, 0] = START
    prev[:, 1:] = tokens[:, :-1]
    sub = keras.Model(model.inputs, [model.get_layer("W_query").output, model.get_layer("W_key").output])
    Q, K = sub.predict([X, prev], batch_size=batch, verbose=0)
    att = model.get_layer("bahdanau_attention")
    scale = np.asarray(att.scale) if att.use_scale else 1.0
    s = np.sum(scale * np.tanh(Q[:, :, None, :] + K[:, None, :, :]), axis=-1)
    s = np.exp(s - s.max(axis=-1, keepdims=True))
    return s / s.sum(axis=-1, keepdims=True)


def amount_metrics(true_labels, pred_labels):
    """Labels read as numbers. An empty prediction counts as 0. Metrics on the amount and on log10(amount + 1).
    R2 = squared Pearson correlation; NSE = 1 - SSE / SST."""
    y = np.array([float(s) for s in true_labels])
    p = np.array([float(s) if s else 0.0 for s in pred_labels])
    out = {}
    for tag, a, b in [("", y, p), ("log10_", np.log10(y + 1), np.log10(p + 1))]:
        err = b - a
        out[f"{tag}R2"] = float(np.corrcoef(a, b)[0, 1] ** 2)
        out[f"{tag}NSE"] = float(1 - np.sum(err ** 2) / np.sum((a - a.mean()) ** 2))
        out[f"{tag}MAE"] = float(np.mean(np.abs(err)))
        out[f"{tag}RMSE"] = float(np.sqrt(np.mean(err ** 2)))
    return out
