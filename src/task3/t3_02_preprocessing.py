"""Task 3 - Step 2: images -> 32 x 192 grayscale arrays, labels -> token sequences, train / validation / test."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ holds config.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import (PROJECT_DIR, RAW_DIR, T3_RESULTS, T3_FIGURES, RANDOM_STATE, T3_VAL_RATIO, IMG_HEIGHT, IMG_WIDTH,
                    MAX_DIGITS, DEC_STEPS, PAD, START, END, VOCAB_SIZE, T3_NPZ)
from t3_utils import to_model_input, encode_label, decode_tokens

# ---------- 1. image list from the EDA (t3_01_eda.py) ----------
index = pd.read_csv(os.path.join(T3_RESULTS, "t3_index.csv"), dtype={"label": str})
print("Images listed by the EDA:", len(index))
assert index["label"].str.fullmatch(r"\d+").all() and index["length"].max() <= MAX_DIGITS

# ---------- 2. remove duplicate images inside the training data only (test set stays official) ----------
dups = pd.read_csv(os.path.join(T3_RESULTS, "t3_duplicate_images.csv"), dtype={"label": str})
dups_train = dups[dups["split"] == "train"]
drop_files = dups_train[dups_train.duplicated("md5", keep="first")]["file"].tolist()
index = index[~((index["split"] == "train") & index["file"].isin(drop_files))].reset_index(drop=True)
print("Duplicate training images removed:", drop_files)

# ---------- 3. split: 15% of each subset's official training images -> validation ----------
rng = np.random.default_rng(RANDOM_STATE)
index["set"] = np.where(index["split"] == "test", "test", "train")
for subset in ["CAR-A", "CAR-B"]:
    idx = index[(index["subset"] == subset) & (index["split"] == "train")].index.to_numpy()
    n_val = int(round(len(idx) * T3_VAL_RATIO))
    index.loc[rng.choice(idx, size=n_val, replace=False), "set"] = "val"

summary = pd.crosstab(index["subset"], index["set"], margins=True, margins_name="TOTAL")[["train", "val", "test", "TOTAL"]]
summary.to_csv(os.path.join(T3_RESULTS, "t3_split_summary.csv"))
print("\n=== Images per set ===")
print(summary.to_string())

# ---------- 4. images and labels -> arrays ----------
arrays = {}
for s in ["train", "val", "test"]:
    part = index[index["set"] == s]
    X = np.stack([to_model_input(os.path.join(RAW_DIR, p)) for p in part["path"]])
    enc = [encode_label(lab) for lab in part["label"]]
    arrays.update({f"X_{s}": X,
                   f"Yin_{s}": np.array([e[0] for e in enc], dtype=np.int32),
                   f"Yout_{s}": np.array([e[1] for e in enc], dtype=np.int32),
                   f"label_{s}": part["label"].to_numpy().astype(str),
                   f"subset_{s}": part["subset"].to_numpy().astype(str),
                   f"file_{s}": part["file"].to_numpy().astype(str)})
    print(f"{s}: X {X.shape} {X.dtype}, decoder input / target {arrays[f'Yin_{s}'].shape}")
np.savez_compressed(T3_NPZ, **arrays)
index.to_csv(os.path.join(T3_RESULTS, "t3_sets.csv"), index=False)

# ---------- 5. checks ----------
for s in ["train", "val", "test"]:
    decoded = [decode_tokens(t) for t in arrays[f"Yout_{s}"]]
    assert decoded == list(arrays[f"label_{s}"]), s
    assert (arrays[f"Yin_{s}"][:, 0] == START).all()
assert not set(arrays["file_train"]) & set(arrays["file_val"]), "train and validation overlap"
print("\nChecks passed: every target sequence decodes back to its label; train and validation do not overlap.")

# ---------- 6. vocabulary and encoding examples ----------
vocab = pd.DataFrame({"token_id": range(VOCAB_SIZE),
                      "token": ["<pad>", "<start>", "<end>"] + [str(d) for d in range(10)]})
vocab.to_csv(os.path.join(T3_RESULTS, "t3_vocabulary.csv"), index=False)
examples = pd.DataFrame([{"label": lab, "decoder_input": list(encode_label(lab)[0]),
                          "decoder_target": list(encode_label(lab)[1])}
                         for lab in ["60", "2250", "12345678"]])
examples.to_csv(os.path.join(T3_RESULTS, "t3_encoding_examples.csv"), index=False)
print("\nVocabulary:", dict(zip(vocab["token"], vocab["token_id"])))
print(examples.to_string(index=False))

# ---------- 7. figure: what the model sees ----------
Xtr, labs, subs = arrays["X_train"], arrays["label_train"], arrays["subset_train"]
pick = rng.choice(len(Xtr), size=12, replace=False)
fig, axes = plt.subplots(4, 3, figsize=(12, 5))
for ax, i in zip(axes.ravel(), pick):
    ax.imshow(Xtr[i], cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"{subs[i]} | label {labs[i]}", fontsize=9)
    ax.axis("off")
fig.suptitle(f"Model input: grayscale {IMG_HEIGHT} x {IMG_WIDTH}, aspect ratio kept, white padding")
plt.tight_layout()
plt.savefig(os.path.join(T3_FIGURES, "t3_model_inputs.png"), dpi=130)
plt.close()

print("\nDone. Arrays saved to", os.path.relpath(T3_NPZ, PROJECT_DIR))
