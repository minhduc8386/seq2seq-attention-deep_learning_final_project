"""Task 3 helpers: image -> model input, label <-> tokens, load the preprocessed arrays, metrics."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/ holds config.py
import numpy as np
from PIL import Image

from config import IMG_HEIGHT, IMG_WIDTH, DEC_STEPS, PAD, START, END, T3_NPZ


def to_model_input(path):
    """Grayscale, scale to height 32 keeping the aspect ratio, pad the width with white up to 192.
    The few images that would be wider than 192 after scaling are squeezed to 192."""
    img = Image.open(path).convert("L")
    new_w = min(IMG_WIDTH, max(1, round(img.width * IMG_HEIGHT / img.height)))
    img = img.resize((new_w, IMG_HEIGHT), Image.BILINEAR)
    canvas = Image.new("L", (IMG_WIDTH, IMG_HEIGHT), 255)
    canvas.paste(img, (0, 0))
    return np.asarray(canvas, dtype=np.uint8)


def encode_label(label):
    """'2250' -> decoder input  [<start>, 2, 2, 5, 0, <pad>, ...]
               decoder target [2, 2, 5, 0, <end>, <pad>, ...]   (digit d has token id d + 3)"""
    digits = [int(ch) + 3 for ch in label]
    dec_in = [START] + digits
    dec_out = digits + [END]
    dec_in += [PAD] * (DEC_STEPS - len(dec_in))
    dec_out += [PAD] * (DEC_STEPS - len(dec_out))
    return dec_in, dec_out


def decode_tokens(tokens):
    """Token ids -> digit string, stopping at the first <end> (or <pad>/<start>)."""
    out = []
    for t in tokens:
        if t in (END, PAD, START):
            break
        out.append(str(int(t) - 3))
    return "".join(out)


def load_split(split):
    """Images (n, 32, 192, 1) uint8, decoder input / target (n, 9), label strings, subset names."""
    d = np.load(T3_NPZ, allow_pickle=False)
    return (d[f"X_{split}"][..., None], d[f"Yin_{split}"], d[f"Yout_{split}"],
            d[f"label_{split}"], d[f"subset_{split}"])
