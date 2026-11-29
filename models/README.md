# Models

Created by the training scripts and kept in the repository (17 MB in total), so the predict scripts run without training first. Saved with Keras 3.15.1 / TensorFlow 2.21.0.

| File | Model | Script |
|---|---|---|
| `t2_seq2seq.keras` | Task 2: Seq2Seq LSTM (53,825 parameters) | t2_03 |
| `t2_seq2seq_attention.keras` | Task 2: Seq2Seq LSTM + Bahdanau attention (62,145 parameters) | t2_04 |
| `t3_cnn_lstm.keras` | Task 3: CNN + BiLSTM encoder, LSTM decoder (638,157 parameters) | t3_03 |
| `t3_cnn_lstm_attention.keras` | Task 3: same + Bahdanau attention (672,717 parameters) | t3_04 |

Load a model with `keras.models.load_model("models/<file>")`; `src/task2/t2_06_predict.py` and `src/task3/t3_06_predict.py` show how to use them.
