"""Task 3 - Step 1: data check and exploratory data analysis of ORAND-CAR-2014 (handwritten amounts on bank cheques)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ holds config.py
import re
import glob
import hashlib
import tarfile
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

from config import (RAW_DIR, T3_RESULTS, T3_FIGURES, ORAND_URL, ORAND_TAR, RANDOM_STATE,
                    IMG_HEIGHT, IMG_WIDTH)


def find_label_files():
    return sorted(f for f in glob.glob(os.path.join(RAW_DIR, "**", "*.txt"), recursive=True)
                  if re.search(r"gt", os.path.basename(f), re.I))


# ---------- download / extract dataset if missing ----------
if not find_label_files():
    if not os.path.exists(ORAND_TAR):
        print("Downloading ORAND-CAR-2014...")
        urllib.request.urlretrieve(ORAND_URL, ORAND_TAR)
    with tarfile.open(ORAND_TAR) as tar:
        try:
            tar.extractall(RAW_DIR, filter="data")
        except TypeError:                     # Python without the 'filter' argument
            tar.extractall(RAW_DIR)

label_files = find_label_files()
print("Label files found:")
for f in label_files:
    print("  ", os.path.relpath(f, RAW_DIR))

# index every image under the data folder by file name
all_images = {}
for ext in ("png", "jpg", "jpeg", "bmp", "tif", "tiff"):
    for p in glob.glob(os.path.join(RAW_DIR, "**", f"*.{ext}"), recursive=True):
        all_images.setdefault(os.path.basename(p), []).append(p)

# ---------- read labels: one line = "<image file> <digit string>" ----------
rows = []
for lf in label_files:
    name = os.path.basename(lf).lower()
    subset = "CAR-A" if name.startswith("a") or "car-a" in lf.lower() else "CAR-B"
    split = "train" if "train" in name else "test"
    lf_dir = os.path.dirname(lf)
    with open(lf, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            fname, label = parts[0], "".join(parts[1:])
            candidates = all_images.get(os.path.basename(fname), [])
            # prefer the image that sits next to this label file (same subset / split)
            same_dir = [c for c in candidates if c.startswith(lf_dir)]
            path = (same_dir or candidates or [None])[0]
            rows.append({"subset": subset, "split": split, "file": fname, "label": label, "path": path})

df = pd.DataFrame(rows)
print("\nLabelled samples:", len(df))
print(df[["subset", "split", "file", "label"]].head().to_string(index=False))

# ---------- data integrity check ----------
info = []
for path in df["path"]:
    if path is None:
        info.append((False, None, None, None, None))
        continue
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            w, h, mode = im.size[0], im.size[1], im.mode
        with open(path, "rb") as f:
            md5 = hashlib.md5(f.read()).hexdigest()
        info.append((True, w, h, mode, md5))
    except Exception:
        info.append((False, None, None, None, None))
df[["readable", "width", "height", "mode", "md5"]] = pd.DataFrame(info, index=df.index)
df["only_digits"] = df["label"].str.fullmatch(r"\d+")
df["length"] = df["label"].str.len()

labelled_paths = set(df["path"].dropna())
unlabelled = sum(1 for paths in all_images.values() for p in paths if p not in labelled_paths)

check = df.groupby(["subset", "split"]).agg(
    labelled_samples=("label", "size"),
    image_not_found=("path", lambda s: int(s.isna().sum())),
    unreadable=("readable", lambda s: int((~s.astype(bool)).sum())),
    label_not_only_digits=("only_digits", lambda s: int((~s).sum())),
    duplicate_images=("md5", lambda s: int(s.dropna().duplicated().sum())),
)
check.loc[("ALL", "ALL"), :] = check.sum()
check = check.astype(int)
check.to_csv(os.path.join(T3_RESULTS, "t3_data_check.csv"))
print("\n=== Data integrity check ===")
print(check.to_string())
print("Image files without a label:", unlabelled)

# the same image in both train and test would leak test data into training
cross = []
for subset in ["CAR-A", "CAR-B"]:
    part = df[(df["subset"] == subset) & df["md5"].notna()]
    train_md5 = set(part.loc[part["split"] == "train", "md5"])
    cross.append({"subset": subset,
                  "test_images_identical_to_a_train_image": int(part.loc[part["split"] == "test", "md5"].isin(train_md5).sum())})
cross = pd.DataFrame(cross)
cross.to_csv(os.path.join(T3_RESULTS, "t3_train_test_duplicates.csv"), index=False)
print(cross.to_string(index=False))
dups = df[df["md5"].notna() & df.duplicated("md5", keep=False)].sort_values("md5")[["subset", "split", "file", "label", "md5"]]
dups.to_csv(os.path.join(T3_RESULTS, "t3_duplicate_images.csv"), index=False)
print("Duplicate image files (same content):")
print(dups.to_string(index=False))
non_digit = df.loc[~df["only_digits"], "label"].unique()
print("Labels with characters other than 0-9:", list(non_digit[:20]))

ok = df[df["readable"].astype(bool)].copy()

# ---------- dataset size ----------
size = pd.crosstab(ok["subset"], ok["split"], margins=True, margins_name="TOTAL")
size.to_csv(os.path.join(T3_RESULTS, "t3_dataset_size.csv"))
print("\n=== Usable images per subset and split ===")
print(size.to_string())

# ---------- image size ----------
ok["aspect_ratio"] = ok["width"] / ok["height"]
img_stats = ok.groupby("subset")[["width", "height", "aspect_ratio"]].describe().T
img_stats.to_csv(os.path.join(T3_RESULTS, "t3_image_size_stats.csv"))
print("\n=== Image size (pixels) ===")
print(img_stats.to_string())
print("Colour modes:", ok["mode"].value_counts().to_dict())

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for subset, colour in [("CAR-A", "steelblue"), ("CAR-B", "darkorange")]:
    part = ok[ok["subset"] == subset]
    axes[0].hist(part["width"], bins=50, alpha=0.6, color=colour, label=subset)
    axes[1].hist(part["height"], bins=50, alpha=0.6, color=colour, label=subset)
    axes[2].hist(part["aspect_ratio"], bins=50, alpha=0.6, color=colour, label=subset)
for ax, title in zip(axes, ["Width (px)", "Height (px)", "Aspect ratio (width / height)"]):
    ax.set_title(title)
    ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(T3_FIGURES, "t3_image_size.png"), dpi=150)
plt.close()

# ---------- labels: length, digit frequency, amount ----------
length = pd.crosstab(ok["length"], [ok["subset"], ok["split"]])
length.to_csv(os.path.join(T3_RESULTS, "t3_label_length.csv"))
print("\n=== Number of digits per label ===")
print(length.to_string())
print("Shortest label:", ok["length"].min(), "| longest label:", ok["length"].max(),
      "| mean length:", ok["length"].mean())

fig, ax = plt.subplots(figsize=(9, 4))
length_share = pd.crosstab(ok["length"], ok["subset"], normalize="columns") * 100
length_share.plot(kind="bar", ax=ax, color=["steelblue", "darkorange"], rot=0)
ax.set_xlabel("Number of digits in the label")
ax.set_ylabel("% of images in the subset")
ax.set_title("Label length")
plt.tight_layout()
plt.savefig(os.path.join(T3_FIGURES, "t3_label_length.png"), dpi=150)
plt.close()

digits = ok[ok["only_digits"]]
digit_counts = pd.DataFrame({s: pd.Series(list("".join(digits.loc[digits["subset"] == s, "label"])))
                             .value_counts().reindex(list("0123456789"), fill_value=0)
                             for s in ["CAR-A", "CAR-B"]})
digit_counts["TOTAL"] = digit_counts.sum(axis=1)
digit_counts["share_%"] = 100 * digit_counts["TOTAL"] / digit_counts["TOTAL"].sum()
digit_counts.to_csv(os.path.join(T3_RESULTS, "t3_digit_frequency.csv"), index_label="digit")
print("\n=== Frequency of each digit ===")
print(digit_counts.to_string())

fig, ax = plt.subplots(figsize=(9, 4))
digit_counts[["CAR-A", "CAR-B"]].plot(kind="bar", ax=ax, color=["steelblue", "darkorange"], rot=0)
ax.set_xlabel("Digit")
ax.set_ylabel("Count")
ax.set_title("How often each digit appears in the labels")
plt.tight_layout()
plt.savefig(os.path.join(T3_FIGURES, "t3_digit_frequency.png"), dpi=150)
plt.close()

amount = digits["label"].astype(float)
amount_stats = amount.groupby(digits["subset"]).describe().T
amount_stats.to_csv(os.path.join(T3_RESULTS, "t3_amount_stats.csv"))
print("\n=== Amount written on the cheque (label read as a number) ===")
print(amount_stats.to_string())

fig, ax = plt.subplots(figsize=(9, 4))
for subset, colour in [("CAR-A", "steelblue"), ("CAR-B", "darkorange")]:
    vals = amount[digits["subset"] == subset]
    ax.hist(np.log10(vals[vals > 0]), bins=40, alpha=0.6, color=colour, label=subset)
ax.set_xlabel("log10(amount)")
ax.set_ylabel("Number of images")
ax.set_title("Amounts span several orders of magnitude (log scale)")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(T3_FIGURES, "t3_amount_distribution.png"), dpi=150)
plt.close()

# ---------- do test labels also appear in train? (risk of memorising whole strings) ----------
overlap = []
for subset in ["CAR-A", "CAR-B"]:
    train_labels = set(ok[(ok["subset"] == subset) & (ok["split"] == "train")]["label"])
    test = ok[(ok["subset"] == subset) & (ok["split"] == "test")]
    overlap.append({"subset": subset,
                    "distinct_train_labels": len(train_labels),
                    "distinct_test_labels": test["label"].nunique(),
                    "test_images_with_label_seen_in_train": int(test["label"].isin(train_labels).sum()),
                    "test_images": len(test)})
overlap = pd.DataFrame(overlap)
overlap["share_%"] = 100 * overlap["test_images_with_label_seen_in_train"] / overlap["test_images"]
overlap.to_csv(os.path.join(T3_RESULTS, "t3_label_overlap.csv"), index=False)
print("\n=== Test labels already seen in train ===")
print(overlap.to_string(index=False))

# ---------- sample images ----------
groups = [(s, sp) for s in ["CAR-A", "CAR-B"] for sp in ["train", "test"]]
fig, axes = plt.subplots(len(groups), 4, figsize=(14, 2.2 * len(groups)))
for r, (s, sp) in enumerate(groups):
    part = ok[(ok["subset"] == s) & (ok["split"] == sp)]
    for c, (_, row) in enumerate(part.sample(min(4, len(part)), random_state=RANDOM_STATE).iterrows()):
        axes[r, c].imshow(Image.open(row["path"]).convert("L"), cmap="gray")
        axes[r, c].set_title(f"{s} {sp} | label: {row['label']}", fontsize=9)
for ax in axes.ravel():
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(T3_FIGURES, "t3_sample_grid.png"), dpi=130)
plt.close()

# ---------- pixel intensity (grayscale, 0-255) ----------
sample = ok.groupby("subset").sample(300, random_state=RANDOM_STATE, replace=False)
pix = {s: np.concatenate([np.asarray(Image.open(p).convert("L")).ravel()
                          for p in sample.loc[sample["subset"] == s, "path"]]) for s in ["CAR-A", "CAR-B"]}
fig, ax = plt.subplots(figsize=(9, 4))
for subset, colour in [("CAR-A", "steelblue"), ("CAR-B", "darkorange")]:
    ax.hist(pix[subset], bins=64, alpha=0.6, color=colour, label=subset, density=True)
ax.set_xlabel("Grayscale value (0 = black, 255 = white)")
ax.set_ylabel("Density")
ax.set_title("Pixel intensity (300 random images per subset)")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(T3_FIGURES, "t3_pixel_intensity.png"), dpi=150)
plt.close()

# ---------- choosing the model input size ----------
# resize keeps the aspect ratio: scale to the target height, then pad the width with white.
# An image fits when (width / height) x target height <= target width.
aspect = ok["width"] / ok["height"]
print("\nAspect ratio percentiles:", aspect.quantile([0.5, 0.9, 0.95, 0.99, 1.0]).to_dict())
candidates = []
for h, w in [(32, 128), (32, 160), (32, 192), (48, 256), (64, 256), (64, 384)]:
    fits = aspect * h <= w
    candidates.append({"height": h, "width": w, "width_over_height": w / h,
                       "images_that_fit": int(fits.sum()), "images_that_fit_%": 100 * fits.mean(),
                       "chosen": (h, w) == (IMG_HEIGHT, IMG_WIDTH)})
candidates = pd.DataFrame(candidates)
candidates.to_csv(os.path.join(T3_RESULTS, "t3_resize_check.csv"), index=False)
print("\n=== Input size candidates (images wider than the target are squeezed to fit) ===")
print(candidates.to_string(index=False))


def to_model_input(path):
    img = Image.open(path).convert("L")
    new_w = min(IMG_WIDTH, max(1, round(img.width * IMG_HEIGHT / img.height)))   # squeeze if too wide
    img = img.resize((new_w, IMG_HEIGHT))
    canvas = Image.new("L", (IMG_WIDTH, IMG_HEIGHT), 255)
    canvas.paste(img, (0, 0))
    return canvas


examples = ok.sample(4, random_state=RANDOM_STATE + 1)
fig, axes = plt.subplots(4, 2, figsize=(11, 6.5), gridspec_kw={"width_ratios": [1, 1.2]})
for r, (_, row) in enumerate(examples.iterrows()):
    axes[r, 0].imshow(Image.open(row["path"]).convert("L"), cmap="gray")
    axes[r, 0].set_title(f"Original {row['width']}x{row['height']} | {row['label']}", fontsize=9)
    axes[r, 1].imshow(to_model_input(row["path"]), cmap="gray", vmin=0, vmax=255)
    axes[r, 1].set_title(f"Model input {IMG_WIDTH}x{IMG_HEIGHT} (scaled + padded)", fontsize=9)
for ax in axes.ravel():
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(T3_FIGURES, "t3_resize_preview.png"), dpi=130)
plt.close()

ok[["subset", "split", "file", "label", "length", "width", "height"]].assign(
    path=ok["path"].map(lambda p: os.path.relpath(p, RAW_DIR))
).to_csv(os.path.join(T3_RESULTS, "t3_index.csv"), index=False)

print("\nDone. Tables saved to results/, figures saved to figures/.")
