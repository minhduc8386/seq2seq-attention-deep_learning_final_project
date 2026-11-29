# Figures

All figures are created by the scripts in `src/`. Task 2 figures are in `task2/`, Task 3 figures in `task3/`.

| File | Content | Script |
|---|---|---|
| `t2_target_series.png` | Hourly temperature 2009–2016 with 30-day moving average, and two weeks in detail | t2_01 |
| `t2_features_over_time.png` | The 14 variables over time | t2_01 |
| `t2_distributions.png` | Histogram of each variable | t2_01 |
| `t2_correlation_heatmap.png` | Correlation matrix of the 14 variables | t2_01 |
| `t2_seasonality.png` | Mean temperature by hour of day and by month | t2_01 |
| `t2_autocorrelation.png` | Autocorrelation of the temperature, lag 1–72 h | t2_01 |
| `t2_wind_vector.png` | Wind as speed + direction vs as a vector (Wx, Wy) | t2_01 |
| `t2_split.png` | Temperature coloured by train / validation / test, with the two long gaps | t2_02 |
| `t2_features_scaled.png` | Distribution of the 16 training features after standardisation | t2_02 |
| `t2_window_example.png` | One training window: 24 input hours and the 5 target hours | t2_02 |
| `t2_seq2seq_curve.png`, `t2_seq2seq_attention_curve.png` | Learning curves (loss, MAE in degC) of each model | t2_03, t2_04 |
| `t2_learning_curves.png` | Validation loss and MAE of the two models | t2_05 |
| `t2_metrics_by_step.png` | Test MAE, RMSE, NSE for each forecast step, 3 models | t2_05 |
| `t2_forecast_examples.png` | Actual vs forecast 1 h and 5 h ahead, one winter and one summer week of the test set | t2_05 |
| `t2_scatter.png` | Predicted vs actual temperature at t+1 and t+5 | t2_05 |
| `t2_attention_weights.png` | Mean attention weights (forecast step × input hour) | t2_05 |
| `t2_error_by_month.png` | Test MAE by month, best model vs persistence | t2_05 |
| `t3_sample_grid.png` | 4 sample images from each subset and split, with labels | t3_01 |
| `t3_image_size.png` | Width, height and aspect ratio of the images | t3_01 |
| `t3_label_length.png` | Number of digits per label | t3_01 |
| `t3_digit_frequency.png` | Frequency of each digit | t3_01 |
| `t3_amount_distribution.png` | Amounts on a log scale | t3_01 |
| `t3_pixel_intensity.png` | Grayscale pixel values | t3_01 |
| `t3_resize_preview.png` | Original images and the 32 × 192 model input | t3_01 |
| `t3_model_inputs.png` | Preprocessed 32 × 192 model inputs with labels | t3_02 |
| `t3_cnn_lstm_curve.png`, `t3_cnn_lstm_attention_curve.png` | Learning curves (loss, token accuracy) of each model | t3_03, t3_04 |
| `t3_learning_curves.png` | Validation loss and token accuracy of the two models | t3_05 |
| `t3_accuracy_by_length.png` | Test sequence accuracy by number of digits | t3_05 |
| `t3_examples.png` | Test images read correctly and wrongly by the best model | t3_05 |
| `t3_amount_scatter.png` | True vs predicted amount (log scale) | t3_05 |
| `t3_attention_maps.png` | Where the attention model looks while it writes each digit | t3_05 |

