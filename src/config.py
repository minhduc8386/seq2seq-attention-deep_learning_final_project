import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib
matplotlib.use("Agg")

# paths
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(PROJECT_DIR, "data", "raw")
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
FIGURES_DIR = os.path.join(PROJECT_DIR, "figures")

# each task writes its tables, logs and figures to its own sub-folder
T2_RESULTS = os.path.join(RESULTS_DIR, "task2")
T3_RESULTS = os.path.join(RESULTS_DIR, "task3")
T2_FIGURES = os.path.join(FIGURES_DIR, "task2")
T3_FIGURES = os.path.join(FIGURES_DIR, "task3")

for folder in [RAW_DIR, MODELS_DIR, T2_RESULTS, T3_RESULTS, T2_FIGURES, T3_FIGURES,
               os.path.join(T2_RESULTS, "logs"), os.path.join(T3_RESULTS, "logs")]:
    os.makedirs(folder, exist_ok=True)

RANDOM_STATE = 42

# ---------- Task 2: Jena Climate ----------
JENA_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip"
JENA_ZIP = os.path.join(RAW_DIR, "jena_climate_2009_2016.csv.zip")
JENA_CSV = os.path.join(RAW_DIR, "jena_climate_2009_2016.csv")
TARGET = "T (degC)"
INPUT_HOURS = 24          # look-back window
HORIZON = 5               # forecast t+1 ... t+5
TRAIN_RATIO, VAL_RATIO = 0.70, 0.15   # chronological split; the last 15% is the test set
MAX_INTERP_HOURS = 3      # missing runs up to 3 h are interpolated; longer gaps are left empty
# near-duplicate variables removed (see results/t2_high_correlation_pairs.csv)
T2_DROP = ["Tpot (K)", "H2OC (mmol/mol)", "VPact (mbar)"]
PROCESSED_DIR = os.path.join(PROJECT_DIR, "data", "processed")
T2_HOURLY_CSV = os.path.join(PROCESSED_DIR, "t2_hourly_scaled.csv")
T2_SCALER_CSV = os.path.join(PROCESSED_DIR, "t2_scaler.csv")
os.makedirs(PROCESSED_DIR, exist_ok=True)
# training (Task 2)
T2_UNITS = 64             # LSTM units in the encoder and in the decoder
T2_BATCH = 256
T2_EPOCHS = 30
T2_PATIENCE = 5           # early stopping on validation loss
T2_LR = 1e-3              # Adam learning rate

# ---------- Task 3: ORAND-CAR-2014 ----------
ORAND_URL = "https://www.orand.cl/orand_car/ORAND-CAR-2014.tar.gz"
ORAND_TAR = os.path.join(RAW_DIR, "ORAND-CAR-2014.tar.gz")
ORAND_DIR = os.path.join(RAW_DIR, "ORAND-CAR-2014")
IMG_HEIGHT, IMG_WIDTH = 32, 192   # model input; width/height = 6 fits 99.45% of the images (see t3_resize_check.csv)
T3_VAL_RATIO = 0.15       # share of the official training images kept for validation (per subset)
MAX_DIGITS = 8            # longest label in the data
DEC_STEPS = MAX_DIGITS + 1          # decoder steps: up to 8 digits + <end>
PAD, START, END = 0, 1, 2           # special tokens; digit d has id d + 3
VOCAB_SIZE = 13
T3_NPZ = os.path.join(PROCESSED_DIR, "t3_data.npz")
# training (Task 3)
T3_UNITS = 128            # LSTM units of the decoder
T3_EMBED = 32             # size of the token embedding
T3_BATCH = 64
T3_EPOCHS = 60
T3_PATIENCE = 8
T3_LR = 1e-3
