# Results

All files are created by the scripts in `src/`. Task 2 (Jena Climate) files are in `task2/`, Task 3 (ORAND-CAR-2014) files in `task3/`.

## Task 2 – Jena Climate, folder `task2/` (`t2_01_eda.py`)

| File | Content |
|---|---|
| `t2_data_check.csv` | Integrity check of the raw 10-minute data: rows, time range, missing values, duplicates, gaps, sensor errors (-9999) |
| `t2_time_gaps.csv` | Every gap longer than 10 minutes, longest first |
| `t2_descriptive_stats_raw.csv` | Count, mean, SD, min, quartiles, max of the 14 variables before cleaning |
| `t2_hourly_check.csv` | Hourly data: rows kept, expected hours, missing hours |
| `t2_descriptive_stats_hourly.csv` | Same statistics on the hourly data after fixing wind speed |
| `t2_correlation_with_target.csv` | Correlation of each variable with `T (degC)` |
| `t2_high_correlation_pairs.csv` | Pairs of variables with \|correlation\| ≥ 0.95 |
| `t2_temperature_by_hour.csv`, `t2_temperature_by_month.csv`, `t2_temperature_by_year.csv` | Mean (and spread) of the temperature by hour, month, year |
| `t2_autocorrelation.csv` | Autocorrelation of the hourly temperature, lag 1–72 h |
| `t2_change_by_horizon.csv` | How much the temperature changes 1–5 hours ahead |

## Task 2 – preprocessing (`t2_02_preprocessing.py`)

| File | Content |
|---|---|
| `t2_cleaning_log.csv` | Each cleaning step and the number of rows after it |
| `t2_missing_hours.csv` | Every run of missing hours on the hourly grid and what was done with it |
| `t2_features.csv` | The 16 input features (and where they come from) and the dropped variables (and why) |
| `t2_split_summary.csv` | Train / validation / test: period, hours, missing hours, number of windows, array shapes |

The scaled hourly table and the scaler (training mean / SD of each feature) are saved in `data/processed/`.

## Task 2 – training and evaluation (`t2_03` – `t2_07`)

| File | Content | Script |
|---|---|---|
| `t2_seq2seq_history.csv`, `t2_seq2seq_attention_history.csv` | Loss and MAE per epoch (train and validation; MAE also in degC) | t2_03, t2_04 |
| `t2_seq2seq_summary.json`, `t2_seq2seq_attention_summary.json` | Parameters, epochs run, best epoch, best validation loss / MAE, training time, settings | t2_03, t2_04 |
| `t2_test_metrics.csv` | **Main table:** R², NSE, MAE, RMSE on the test set over all 5 steps, RMSE reduction vs persistence, parameters, training time | t2_05 |
| `t2_test_metrics_by_step.csv` | R², NSE, MAE, RMSE for each forecast step t+1 … t+5 | t2_05 |
| `t2_test_mae_by_month.csv` | MAE of the best model and of persistence by month of the forecast hour | t2_05 |
| `t2_attention_mean_weights.csv` | Mean attention weight of each forecast step on each of the 24 input hours | t2_05 |
| `t2_test_predictions.csv` | Every test forecast of both models next to the actual values (degC) | t2_06 |
| `t2_seed_check_runs.csv`, `t2_seed_check_summary.csv` | Both models retrained with seeds 42, 43, 44: test metrics per run, and mean / SD / min / max | t2_07 |

R² is the squared Pearson correlation; NSE = 1 − SSE / SST. MAE and RMSE are in degC.

## Task 3 – ORAND-CAR-2014, folder `task3/` (`t3_01_eda.py`)

| File | Content |
|---|---|
| `t3_data_check.csv` | Per subset and split: labelled samples, missing / unreadable images, non-digit labels, duplicate images |
| `t3_dataset_size.csv` | Usable images per subset (CAR-A, CAR-B) and split (train, test) |
| `t3_image_size_stats.csv` | Width, height and aspect ratio of the images |
| `t3_label_length.csv` | Number of digits per label |
| `t3_digit_frequency.csv` | How often each digit 0–9 appears |
| `t3_amount_stats.csv` | The label read as a number (amount on the cheque) |
| `t3_label_overlap.csv` | How many test labels also appear in the training set |
| `t3_duplicate_images.csv` | Image files with identical content |
| `t3_train_test_duplicates.csv` | Test images identical to a training image (data leakage check) |
| `t3_resize_check.csv` | Candidate model input sizes and how many images fit each; the chosen size is 32 × 192 |
| `t3_index.csv` | One row per usable image: subset, split, file, label, size, path |

## Logs
`task2/logs/` and `task3/logs/` hold the console output of each script from the run that produced these files.

## Task 3 – preprocessing, training and evaluation (`t3_02` – `t3_06`)

| File | Content | Script |
|---|---|---|
| `t3_sets.csv` | Every image with its subset, official split and set used here (train / val / test) | t3_02 |
| `t3_split_summary.csv` | Images per set and subset (4,257 train / 751 validation / 6,710 test) | t3_02 |
| `t3_vocabulary.csv` | The 13 tokens and their ids | t3_02 |
| `t3_encoding_examples.csv` | How labels become decoder input and target sequences | t3_02 |
| `t3_cnn_lstm_history.csv`, `t3_cnn_lstm_attention_history.csv` | Loss and token accuracy per epoch (train and validation) | t3_03, t3_04 |
| `t3_cnn_lstm_summary.json`, `t3_cnn_lstm_attention_summary.json` | Parameters, epochs run, best epoch, best validation loss, training time, settings | t3_03, t3_04 |
| `t3_test_metrics.csv` | **Main table:** sequence accuracy, empty outputs, wrong number of digits, R² / NSE / MAE / RMSE on the amount and on log10(amount + 1), for all test images and per subset | t3_05 |
| `t3_accuracy_by_length.csv` | Sequence accuracy by number of digits | t3_05 |
| `t3_test_predictions.csv` | Every test image read by both models next to the true label | t3_06 |

Sequence accuracy = share of images whose whole digit string is read right. An empty prediction counts as amount 0.

