"""Task 3 - Step 5: evaluate the two models on the official test set (greedy decoding, no true labels used)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ holds config.py
import config  # noqa: F401  (sets the plotting backend and TensorFlow log level first)
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import keras

from config import MODELS_DIR, T3_RESULTS, T3_FIGURES, RANDOM_STATE, IMG_WIDTH
from t3_utils import load_split
from t3_models import greedy_decode, attention_weights, amount_metrics

X, _, _, labels, subsets = load_split("test")
labels = labels.astype(str)
print("Test images:", X.shape)

MODELS = {"CNN-LSTM": "t3_cnn_lstm", "CNN-LSTM + Attention": "t3_cnn_lstm_attention"}
preds, tokens, loaded = {}, {}, {}
for label, name in MODELS.items():
    loaded[label] = keras.models.load_model(os.path.join(MODELS_DIR, f"{name}.keras"))
    tokens[label], preds[label] = greedy_decode(loaded[label], X)
    preds[label] = np.array(preds[label])


def scores(true, pred):
    return {"images": len(true),
            "sequence_accuracy": float(np.mean(true == pred)),
            "empty_predictions": int(np.sum(pred == "")),
            "wrong_length": int(np.sum(np.char.str_len(true) != np.char.str_len(pred))),
            **amount_metrics(true, pred)}


# ---------- overall and per subset ----------
rows = []
for label in MODELS:
    for part in ["ALL", "CAR-A", "CAR-B"]:
        mask = np.ones(len(labels), bool) if part == "ALL" else subsets == part
        rows.append({"model": label, "subset": part, **scores(labels[mask], preds[label][mask])})
table = pd.DataFrame(rows)
for label, name in MODELS.items():
    with open(os.path.join(T3_RESULTS, f"{name}_summary.json")) as f:
        s = json.load(f)
    table.loc[table["model"] == label, "parameters"] = s["parameters"]
    table.loc[table["model"] == label, "train_time_min"] = s["train_time_min"]
table.to_csv(os.path.join(T3_RESULTS, "t3_test_metrics.csv"), index=False)
pd.set_option("display.width", 250)
print("\n=== Test results (sequence accuracy = whole amount read correctly; MAE, RMSE on the amount) ===")
print(table.to_string(index=False))

# ---------- accuracy by number of digits ----------
lengths = np.char.str_len(labels)
by_len = pd.DataFrame({"digits": sorted(set(lengths))})
by_len["images"] = [int(np.sum(lengths == n)) for n in by_len["digits"]]
for label in MODELS:
    by_len[label] = [float(np.mean(preds[label][lengths == n] == labels[lengths == n])) for n in by_len["digits"]]
by_len.to_csv(os.path.join(T3_RESULTS, "t3_accuracy_by_length.csv"), index=False)
print("\n=== Sequence accuracy by number of digits ===")
print(by_len.to_string(index=False))

best = table[table["subset"] == "ALL"].set_index("model")["sequence_accuracy"].idxmax()
print("\nBest model (sequence accuracy):", best)
wrong = labels != preds[best]
err = pd.DataFrame({"true": labels[wrong], "predicted": preds[best][wrong]}).value_counts().head(15)
print("\nMost frequent errors of the best model:")
print(err.to_string())

# ---------- figures ----------
colours = {"CNN-LSTM": "steelblue", "CNN-LSTM + Attention": "darkred"}
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for label, name in MODELS.items():
    h = pd.read_csv(os.path.join(T3_RESULTS, f"{name}_history.csv"), index_col="epoch")
    axes[0].plot(h.index, h["val_loss"], marker=".", color=colours[label], label=label)
    axes[1].plot(h.index, h["val_accuracy"], marker=".", color=colours[label], label=label)
axes[0].set_title("Validation loss (cross-entropy per token)")
axes[1].set_title("Validation token accuracy")
for ax in axes:
    ax.set_xlabel("Epoch")
    ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(T3_FIGURES, "t3_learning_curves.png"), dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(9, 4))
w = 0.38
for k, label in enumerate(MODELS):
    ax.bar(by_len["digits"] + (k - 0.5) * w, by_len[label], width=w, color=colours[label], label=label)
for _, r in by_len.iterrows():
    ax.text(r["digits"], 1.02, f"n={int(r['images'])}", ha="center", fontsize=8)
ax.set_ylim(0, 1.1)
ax.set_xlabel("Number of digits in the amount")
ax.set_ylabel("Sequence accuracy")
ax.set_title("Test sequence accuracy by number of digits")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
plt.tight_layout()
plt.savefig(os.path.join(T3_FIGURES, "t3_accuracy_by_length.png"), dpi=150)
plt.close()

rng = np.random.default_rng(RANDOM_STATE)
pick = np.concatenate([rng.choice(np.where(~wrong)[0], 6, replace=False), rng.choice(np.where(wrong)[0], 6, replace=False)])
fig, axes = plt.subplots(4, 3, figsize=(12, 5.5))
for ax, i in zip(axes.ravel(), pick):
    ax.imshow(X[i, ..., 0], cmap="gray", vmin=0, vmax=255)
    ok = labels[i] == preds[best][i]
    ax.set_title(f"true {labels[i]} | predicted {preds[best][i] or '(empty)'}", fontsize=9,
                 color="darkgreen" if ok else "darkred")
    ax.axis("off")
fig.suptitle(f"{best}: 6 correct (green) and 6 wrong (red) test images")
plt.tight_layout()
plt.savefig(os.path.join(T3_FIGURES, "t3_examples.png"), dpi=130)
plt.close()

y_log = np.log10(labels.astype(float) + 1)
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, label in zip(axes, MODELS):
    p_log = np.log10(np.array([float(s) if s else 0.0 for s in preds[label]]) + 1)
    ax.scatter(y_log, p_log, s=4, alpha=0.3, color=colours[label])
    lim = [0, max(y_log.max(), p_log.max()) + 0.3]
    ax.plot(lim, lim, color="black", lw=0.8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    m = table[(table["model"] == label) & (table["subset"] == "ALL")].iloc[0]
    ax.set_title(f"{label}\nlog10 scale: R2 = {m['log10_R2']:.4f}, NSE = {m['log10_NSE']:.4f}")
    ax.set_xlabel("log10(true amount + 1)")
    ax.set_ylabel("log10(predicted amount + 1)")
plt.tight_layout()
plt.savefig(os.path.join(T3_FIGURES, "t3_amount_scatter.png"), dpi=150)
plt.close()

# attention maps: where the attention model looks while it writes each digit
att_label = "CNN-LSTM + Attention"
correct_att = np.where(labels == preds[att_label])[0]
show = rng.choice(correct_att, 3, replace=False)
W = attention_weights(loaded[att_label], X[show], tokens[att_label][show])      # (3, 9, 48)
fig, axes = plt.subplots(6, 1, figsize=(9, 11), gridspec_kw={"height_ratios": [1, 1.6] * 3})
for k, i in enumerate(show):
    n_steps = len(preds[att_label][i]) + 1                                      # digits + <end>
    axes[2 * k].imshow(X[i, ..., 0], cmap="gray", vmin=0, vmax=255, aspect="auto")
    axes[2 * k].set_title(f"Test image, label {labels[i]}, predicted {preds[att_label][i]}", fontsize=10)
    axes[2 * k].axis("off")
    heat = np.repeat(W[k, :n_steps], IMG_WIDTH // W.shape[-1], axis=1)          # 48 columns -> 192 pixels
    axes[2 * k + 1].imshow(heat, aspect="auto", cmap="viridis")
    axes[2 * k + 1].set_yticks(range(n_steps))
    axes[2 * k + 1].set_yticklabels(list(preds[att_label][i]) + ["<end>"], fontsize=8)
    axes[2 * k + 1].set_xticks([])
    axes[2 * k + 1].set_ylabel("output")
fig.suptitle("Attention weights: each row = one generated token, bright = image columns the decoder looks at")
plt.tight_layout()
plt.savefig(os.path.join(T3_FIGURES, "t3_attention_maps.png"), dpi=130)
plt.close()

print("\nDone. Tables saved to results/, figures saved to figures/.")
