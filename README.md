# Attention-Based Multi-Step Temperature Forecasting and Handwritten Digit String Recognition

Deep Learning course – Final project (Project 2), DSEB65A, National Economics University (NEU).

The project has two tasks, both built on the same idea: an **encoder** reads the input, an **attention** layer chooses which part of the input to look at, and a **decoder** produces the output step by step.

| | Task 2 – Multi-step forecasting | Task 3 – Image-to-sequence |
|---|---|---|
| Data | [Jena Climate 2009–2016](https://www.kaggle.com/datasets/mnassrib/jena-climate) (Max Planck Institute for Biogeochemistry) | [ORAND-CAR-2014](https://www.orand.cl/icfhr2014-hdsr/) (ICFHR 2014 competition) |
| Input | Last 24 hours of 16 features (weather variables, wind vector, time of day / year) | Grayscale image of the amount written on a bank cheque |
| Output | Air temperature `T (degC)` for the next 5 hours (t+1 … t+5) | The digit string of the amount |
| Model | LSTM Encoder–Decoder (Seq2Seq) + Bahdanau attention | CNN + BiLSTM encoder, LSTM decoder + Bahdanau attention |
| Metrics | R², NSE, MAE, RMSE | Sequence accuracy; R², NSE, MAE, RMSE on the amount |

## Key findings from the EDA

**Task 2 – Jena Climate** (`results/task2/logs/t2_01_eda.log`)
- 420,551 rows every 10 minutes, 01.01.2009 00:10 – 01.01.2017 00:00, 14 variables, no missing values.
- Problems found: 327 duplicate rows, 2 timestamps out of order, 18 values of `wv` and 20 of `max. wv` equal to -9999 (sensor error), 5 gaps longer than 10 minutes (longest: 3 days 02:20 in October 2016). After sorting and removing duplicates: 420,224 rows.
- Hourly data (used for modelling): 70,037 rows; 91 of 70,128 hours are missing (0.129763%).
- The temperature has a strong daily cycle (mean 6.338520 °C at 05:00, 12.796886 °C at 15:00) and yearly cycle (mean -0.121440 °C in January, 19.251534 °C in July).
- Autocorrelation: 0.992694 at lag 1 h, 0.764181 at 12 h, back up to 0.918396 at 24 h, so a 24-hour input window covers one full daily cycle.
- The temperature changes on average 0.712346 °C in 1 hour and 2.797430 °C in 5 hours: later steps of the forecast are harder.
- Several variables carry almost the same information (e.g. `sh` and `H2OC`: correlation 0.999997; `T` and `Tpot`: 0.996823).

**Task 3 – ORAND-CAR-2014** (`results/task3/logs/t3_01_eda.log`)
- 11,719 images: CAR-A 5,793 (2,009 train / 3,784 test), CAR-B 5,926 (3,000 train / 2,926 test). All images readable, all labels contain only digits 0–9.
- 3 pairs of identical images inside the same split; no test image is identical to a training image.
- Images are small (median 157 × 53 px in CAR-A, 182 × 56 px in CAR-B) and contain noise: background patterns, lines, dots and dashes that are not part of the label.
- Labels have 2–8 digits (mean 5.0682652103421795); CAR-B amounts are larger (median 118,067 vs 10,267 in CAR-A). The digit 0 makes up 34.258776% of all digits.
- Many test labels also occur in training (22.806554% of CAR-A test images, 53.554340% of CAR-B), so results must be read at the digit level too, not only as whole strings.
- Model input 32 × 192 px (keep aspect ratio, pad with white) fits 99.453878% of the images without squeezing.

## Task 2 – Preprocessing (`t2_02_preprocessing.py`)
1. Sort by time, remove 327 duplicate rows, set the 38 wind speed values of -9999 to 0.
2. Keep the measurement on the hour and put it on a complete hourly grid (70,128 hours, 91 missing).
3. Turn wind speed + direction into a vector (Wx, Wy, max Wx, max Wy).
4. Interpolate gaps of at most 3 hours (2 gaps of 1 hour). The gaps of 15 hours (Sep 2014) and 74 hours (Oct 2016) are left empty and no window may cross them.
5. Add time of day and time of year as sin / cos.
6. Drop near-duplicate variables: `Tpot` (corr 0.996823 with `T`), `H2OC` (0.999997 with `sh`), `VPact` (0.999851 with `sh`). 16 input features remain.
7. Split in time order 70 / 15 / 15, standardise every feature with the mean and SD of the training part only.
8. Cut windows: 24 hours of all 16 features as input, `T (degC)` of the next 5 hours as output.

| Split | Period | Hours | Windows |
|---|---|---|---|
| Train | 01.01.2009 01:00 – 08.08.2014 09:00 | 49,089 | 49,061 |
| Validation | 08.08.2014 10:00 – 20.10.2015 16:00 | 10,519 | 10,448 |
| Test | 20.10.2015 17:00 – 01.01.2017 00:00 | 10,520 | 10,390 |

Input shape `(24, 16)`, output shape `(5,)`. Source: `results/task2/t2_split_summary.csv`.

## Task 2 – Models (`t2_models.py`, `t2_03_seq2seq.py`, `t2_04_seq2seq_attention.py`)

| | Seq2Seq LSTM | Seq2Seq LSTM + Attention |
|---|---|---|
| Encoder | LSTM(64) reads the 24 input hours; its last states (h, c) summarise them | same, and all 24 encoder outputs are kept |
| Decoder | `RepeatVector(5)` of h → LSTM(64) started from (h, c) → one output per step | same |
| Attention | – | Bahdanau (additive): score = v · tanh(W_q · decoder output + W_k · encoder output), softmax over the 24 hours, weighted sum of the encoder outputs = context; context is joined to the decoder output |
| Output | `TimeDistributed(Dense(1))` → 5 temperatures | same |
| Parameters | 53,825 | 62,145 |

Two simplifications compared with the lecture slides (chapter 8–9): the attention query is the decoder output of the current step (Bahdanau's original formula uses the decoder state of the previous step), and the decoder receives the encoder summary h at every step instead of its own previous prediction. The score formula itself is Bahdanau's additive form.

Training: Adam (learning rate 0.001), loss MSE on the standardised temperature, batch 256, at most 30 epochs, early stopping on validation loss (patience 5, best weights restored), best model saved with `ModelCheckpoint`. Seed 42. TensorFlow 2.21.0, Keras 3.15.1 (the same versions as the midterm project). Both models stopped after 17 epochs (best epoch 12). Training on CPU took 1.379065 min (Seq2Seq) and 2.148308 min (Seq2Seq + Attention).

The **persistence baseline** repeats the last observed temperature for all 5 hours; a model is only useful if it beats it.

## Task 2 – Results on the test set (10,390 windows, 20.10.2015 – 01.01.2017)

| Model | R² | NSE | MAE (°C) | RMSE (°C) | RMSE reduction vs persistence |
|---|---|---|---|---|---|
| Persistence | 0.900065 | 0.897471 | 1.709673 | 2.503362 | – |
| Seq2Seq LSTM | 0.977257 | 0.976977 | 0.855177 | 1.186259 | 52.613365% |
| Seq2Seq LSTM + Attention | 0.976748 | 0.976325 | 0.870028 | 1.202944 | 51.946880% |

Metrics over all 5 steps; source `results/task2/t2_test_metrics.csv`. Per step (`results/task2/t2_test_metrics_by_step.csv`), the MAE of Seq2Seq LSTM grows from 0.494597 °C at t+1 to 1.170342 °C at t+5, and that of persistence from 0.680520 °C to 2.654463 °C.

Definitions: R² = squared Pearson correlation between actual and predicted values; NSE = 1 − Σ(actual − predicted)² / Σ(actual − mean of actual)²; MAE and RMSE in °C.

Main findings:
- Both Encoder–Decoder models halve the error of the persistence baseline, and the gain grows with the horizon.
- The two models are equally good: the difference (MAE 0.855177 vs 0.870028 °C) is smaller than the change caused by the random seed (see the appendix below).
- The attention weights are almost even over the 24 input hours (0.038497 – 0.045680, even spread = 1/24 = 0.041667) and grow towards the most recent hours (`results/task2/t2_attention_mean_weights.csv`). With only 24 input hours, the final encoder state already carries most of the information, so attention has little to add.
- By month of the forecast hour, the MAE of Seq2Seq LSTM is highest in July (0.989825 °C) and April (0.958556 °C) and lowest in October (0.736649 °C); persistence is much worse in April–September, when the temperature changes fastest during the day (`results/task2/t2_test_mae_by_month.csv`).

## Task 3 – Preprocessing (`t3_02_preprocessing.py`)
1. Grayscale, scale to a height of 32 px keeping the aspect ratio, pad the width with white to 192 px (the few wider images are squeezed).
2. Remove the one duplicate image in the training data (b_car_004864.png); the official test set is unchanged.
3. Keep 15% of each subset's training images for validation (seed 42).
4. Tokens: `<pad>` = 0, `<start>` = 1, `<end>` = 2, digit d = d + 3 (13 tokens). The decoder runs 9 steps (up to 8 digits + `<end>`). For "2250": decoder input `[<start>, 2, 2, 5, 0, <pad>, …]`, target `[2, 2, 5, 0, <end>, <pad>, …]`.

| Set | CAR-A | CAR-B | Total |
|---|---|---|---|
| Train | 1,708 | 2,549 | 4,257 |
| Validation | 301 | 450 | 751 |
| Test (official) | 3,784 | 2,926 | 6,710 |

## Task 3 – Models (`t3_models.py`, `t3_03_cnn_lstm.py`, `t3_04_cnn_lstm_attention.py`)

| Part | Layers | Output |
|---|---|---|
| Input | Rescaling 1/255; augmentation during training only (small rotation, shift, contrast; no flipping) | (32, 192, 1) |
| CNN | 4 blocks Conv 3×3 → BatchNorm → ReLU → MaxPool (32, 64, 128, 256 filters; the last two pool only the height) | (1, 48, 256) |
| Encoder RNN | Reshape to 48 columns → Bidirectional LSTM (64 + 64) | 48 vectors of 128 = encoder outputs |
| Context | Final states of both directions → initial (h, c) of the decoder | 128, 128 |
| Decoder | Embedding(13, 32) of the previous token → LSTM(128) | (9, 128) |
| Attention (2nd model) | Bahdanau additive score on the 48 encoder outputs, softmax, weighted sum; joined to the decoder output | (9, 256) |
| Output | Dense(13, softmax) | (9, 13) |

Parameters: 638,157 (no attention), 672,717 (attention). Training: Adam 0.001, cross-entropy of the next token with weight 0 on `<pad>`, the true previous token as decoder input (teacher forcing), batch 64, at most 60 epochs, early stopping (patience 8). Prediction: greedy search (start with `<start>`, feed back the most likely token, stop at `<end>`). Training on CPU took 23.440674 min (45 epochs, best 37) and 19.251034 min (35 epochs, best 27).

A first version without the BiLSTM (each of the 48 CNN columns went through a Dense layer straight to attention, and the context vector came from Flatten + Dense) reached only 55.392810% (no attention) and 35.019973% (attention) sequence accuracy on the validation set; with the BiLSTM it is 64.580559% and 84.687084%. Without the BiLSTM each column only describes a narrow strip of the image and nothing about its position, which most likely kept attention from moving from one digit to the next.

## Task 3 – Results on the official test set (6,710 images)

| Model | Sequence accuracy | CAR-A | CAR-B | R² (log10) | NSE (log10) | MAE (log10) |
|---|---|---|---|---|---|---|
| CNN-LSTM | 63.010432% | 61.046512% | 65.550239% | 0.892593 | 0.891329 | 0.099533 |
| CNN-LSTM + Attention | **85.648286%** | 84.804440% | 86.739576% | 0.927920 | 0.926648 | 0.066205 |

Sequence accuracy = share of images whose whole amount is read exactly right. R², NSE, MAE on log10(amount + 1); on the raw amount the attention model has R² 0.479404, NSE 0.471208, MAE 67,688.267362, RMSE 840,432.472520 – a single missing zero in a large amount gives a huge error. Source: `results/task3/t3_test_metrics.csv`.

Main findings:
- Attention raises the sequence accuracy from 63.010432% to 85.648286%. The gain grows with the length of the amount: for 6 digits 54.325069% → 84.407713%, for 7 digits 21.311475% → 57.377049% (`results/task3/t3_accuracy_by_length.csv`).
- The attention maps (`figures/task3/t3_attention_maps.png`) move from left to right, one digit after another: the decoder looks at the part of the image where the next digit is written.
- The most frequent errors of the attention model are a missing 0 in long runs of zeros (500000 read as 50000, 3000000 as 300000): several identical circles side by side are hard to count.

## Appendix – Task 2 seed check (`t2_07_seed_check.py`, optional)
Both models were retrained with seeds 42, 43, 44. Mean test MAE: 0.851551 °C (SD 0.006620) without attention, 0.858618 °C (SD 0.014822) with attention; with seed 44 the attention model is the better one (0.841865 vs 0.855565 °C). Source: `results/task2/t2_seed_check_summary.csv`.

## Repository structure
```
├── src/
│   ├── config.py                      paths and settings shared by both tasks
│   ├── task2/                         Task 2 – temperature forecasting (Jena Climate)
│   │   ├── t2_utils.py                load the processed data, cut windows, convert back to degC
│   │   ├── t2_models.py               model builder, training helper, metrics, attention weights
│   │   ├── t2_01_eda.py               data check + EDA
│   │   ├── t2_02_preprocessing.py     cleaning, features, split, scaling, windows
│   │   ├── t2_03_seq2seq.py           train Seq2Seq LSTM
│   │   ├── t2_04_seq2seq_attention.py train Seq2Seq LSTM + Bahdanau attention
│   │   ├── t2_05_evaluation.py        test-set evaluation of persistence + the 2 models
│   │   ├── t2_06_predict.py           load the saved models and predict (no training)
│   │   └── t2_07_seed_check.py        retrain both models with 3 seeds (optional)
│   └── task3/                         Task 3 – reading handwritten amounts (ORAND-CAR-2014)
│       ├── t3_utils.py                image -> model input, label <-> tokens, load arrays
│       ├── t3_models.py               model builder, training helper, greedy decoding, metrics
│       ├── t3_01_eda.py               data check + EDA
│       ├── t3_02_preprocessing.py     images 32 x 192, tokens, validation split
│       ├── t3_03_cnn_lstm.py          train CNN-LSTM
│       ├── t3_04_cnn_lstm_attention.py  train CNN-LSTM + attention
│       ├── t3_05_evaluation.py        test-set evaluation of the 2 models
│       └── t3_06_predict.py           load the saved models and read images (no training)
├── data/
│   ├── raw/                           downloaded data (not on GitHub)
│   └── processed/                     created by the preprocessing scripts (not on GitHub)
├── results/
│   ├── task2/                         Task 2 tables (+ logs/ = console output of each script)
│   └── task3/                         Task 3 tables (+ logs/)
├── figures/
│   ├── task2/                         Task 2 figures
│   └── task3/                         Task 3 figures
├── models/                            the 4 trained models (.keras)
├── report/                            final report (Word)
├── HUONG_DAN_VAN_DAP.md               oral-exam guide (Vietnamese)
└── ON_TAP_PROJECT_CUOI_KY.md          full review of the project (Vietnamese)
```

## How to run
Python 3.10+:
```bash
pip install -r requirements.txt
python src/task2/t2_01_eda.py             # Task 2 EDA (downloads Jena Climate if it is not in data/raw/)
python src/task2/t2_02_preprocessing.py   # Task 2 preprocessing -> data/processed/
python src/task2/t2_03_seq2seq.py             # train, ~1.5 min on CPU -> models/t2_seq2seq.keras
python src/task2/t2_04_seq2seq_attention.py   # train, ~2 min on CPU   -> models/t2_seq2seq_attention.keras
python src/task2/t2_05_evaluation.py          # test-set metrics and figures
python src/task2/t2_06_predict.py             # load the saved models and predict
python src/task2/t2_07_seed_check.py          # optional, ~11 min: retrain both models with 3 seeds
python src/task3/t3_01_eda.py             # Task 3 EDA (downloads ORAND-CAR-2014 if it is not in data/raw/)
python src/task3/t3_02_preprocessing.py   # Task 3 preprocessing -> data/processed/t3_data.npz
python src/task3/t3_03_cnn_lstm.py        # train, ~25 min on CPU
python src/task3/t3_04_cnn_lstm_attention.py   # train, ~20 min on CPU
python src/task3/t3_05_evaluation.py      # test-set metrics and figures
python src/task3/t3_06_predict.py [image.png]   # load the saved models; optionally read one image
```
Run the commands from the project folder. Each script prints its results and saves its tables to `results/task2/` or `results/task3/`, its console output to the `logs/` sub-folder there, and its figures to `figures/task2/` or `figures/task3/`.

If the automatic download is blocked, download the two files by hand (links in `data/README.md`) and put them in `data/raw/`.

## Team
| Name | Role |
|---|---|
| | |
| | |
| | |

## References
- Max Planck Institute for Biogeochemistry. Weather Station Jena, 2009–2016. TensorFlow time series tutorial: https://www.tensorflow.org/tutorials/structured_data/time_series
- Diem, M., Fiel, S., Kleber, F., Sablatnig, R., Saavedra, J. M., Contreras, D., Barrios, J. M., & Oliveira, L. S. (2014). ICFHR 2014 Competition on Handwritten Digit String Recognition in Challenging Datasets (HDSRC 2014). *Proceedings of ICFHR 2014*.
- Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural Machine Translation by Jointly Learning to Align and Translate. *ICLR*.
