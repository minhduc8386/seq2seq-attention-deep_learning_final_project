# Hướng dẫn vấn đáp – Project cuối kỳ Deep Learning

Đề tài: **Attention-Based Multi-Step Temperature Forecasting and Handwritten Digit String Recognition**

Tài liệu này giúp mọi thành viên nắm được toàn bộ dự án: làm gì, vì sao làm vậy, code nằm ở đâu và trả lời câu hỏi thế nào. Mọi con số đều lấy từ thư mục `results/`.

---

## A. Giới thiệu dự án trong 1 phút

> Nhóm em làm hai bài toán dùng chung một khung **Encoder – Attention – Decoder**.
> **Task 2:** dự báo nhiệt độ 5 giờ tới từ 24 giờ thời tiết trước đó, dữ liệu Jena Climate 2009–2016. Encoder và decoder đều là LSTM.
> **Task 3:** đọc số tiền viết tay trên séc ngân hàng, dữ liệu ORAND-CAR-2014. Encoder là CNN đọc ảnh, decoder là LSTM sinh từng chữ số.
> Với mỗi task, nhóm so sánh mô hình **không có** và **có** Bahdanau attention.
> Kết quả: Task 2 cả hai mô hình giảm khoảng 52% sai số so với cách dự báo "giữ nguyên nhiệt độ giờ cuối", nhưng attention không giúp thêm vì đầu vào chỉ 24 giờ. Task 3 attention giúp rõ rệt: tỷ lệ đọc đúng cả số tiền tăng từ 63.010432% lên 85.648286%, và hình attention cho thấy mô hình nhìn lần lượt từng chữ số từ trái sang phải.

---

## B. Lý thuyết cần nắm (khớp slide chương 7–9)

| Khái niệm | Trả lời ngắn |
|---|---|
| RNN | Mạng có **hidden state** H_t mang thông tin các bước trước: H_t = φ(X_t·W_xh + H_{t−1}·W_hh + b). Cùng bộ trọng số dùng cho mọi bước. |
| Vấn đề của RNN | Gradient bị nhân với W_hh qua nhiều bước nên **tiêu biến** (vanishing) hoặc **bùng nổ** (exploding), khó nhớ thông tin xa. |
| LSTM | Thêm **memory cell** C_t và 3 cổng: **forget** (quên bao nhiêu), **input** (ghi bao nhiêu), **output** (đưa ra bao nhiêu). C_t = F_t⊙C_{t−1} + I_t⊙C̃_t. Cell được cập nhật bằng phép **cộng** nên gradient đi qua nhiều bước mà ít bị mất. |
| GRU | Bản gọn của LSTM: 2 cổng (reset, update), không có cell riêng. |
| Encoder–Decoder | Encoder đọc input và nén thành **context vector c**; decoder sinh output **từng bước**, bắt đầu từ c. |
| Vì sao cần Attention | Một vector c cố định là **nút thắt cổ chai**: input dài thì mất thông tin. Attention cho decoder **nhìn lại toàn bộ** output của encoder ở mỗi bước. |
| Cách tính Attention | (1) tính điểm giữa query (trạng thái decoder) và từng key (output encoder); (2) softmax ra trọng số α, dương và tổng bằng 1; (3) context = Σ α_i·h_i. |
| Bahdanau | Điểm tính bằng mạng nhỏ kiểu **cộng**: e = vᵀ·tanh(W_s·s + W_h·h_i). Bản gốc dùng trạng thái decoder ở **bước trước**. |
| Luong | Điểm tính bằng phép **nhân** (dot, general, concat), dùng trạng thái decoder ở **bước hiện tại**, nhanh hơn. |
| Greedy search | Mỗi bước chọn token có xác suất cao nhất, đưa vào bước sau, dừng ở `<end>`. Beam search giữ k chuỗi tốt nhất; nhóm không dùng. |
| MAE / RMSE | Sai số tuyệt đối trung bình / căn của sai số bình phương trung bình. RMSE phạt lỗi lớn nặng hơn. |
| NSE | 1 − Σ(y−ŷ)² / Σ(y−ȳ)². Bằng 1 là hoàn hảo; bằng 0 là không hơn dự báo bằng giá trị trung bình; âm là tệ hơn. |
| R² | Bình phương hệ số tương quan Pearson giữa giá trị thật và dự đoán (định nghĩa của slide). Khác NSE: R² không phạt sai lệch cố định (bias), NSE thì có. |

---

## C. Task 2 – Dự báo nhiệt độ

### C.1. Dữ liệu và EDA (`src/task2/t2_01_eda.py`)
- 420.551 dòng, đo 10 phút/lần, 01/01/2009 00:10 – 01/01/2017 00:00, 14 biến, không ô trống.
- Lỗi tìm được: 327 dòng trùng, 2 mốc thời gian sai thứ tự, 18 giá trị `wv` và 20 giá trị `max. wv` bằng −9999, 5 khoảng trống > 10 phút (dài nhất 3 ngày 02:20 vào 10/2016).
- Chu kỳ ngày: trung bình thấp nhất lúc 05:00 (6.338520 °C), cao nhất lúc 15:00 (12.796886 °C). Chu kỳ năm: tháng 1 là −0.121440 °C, tháng 7 là 19.251534 °C.
- Tự tương quan: 0.992694 ở độ trễ 1 giờ, 0.764181 ở 12 giờ, tăng lại 0.918396 ở 24 giờ.

### C.2. Tiền xử lý (`src/task2/t2_02_preprocessing.py`)
| Bước | Lý do (câu trả lời khi bị hỏi) |
|---|---|
| Xóa dòng trùng, sắp xếp lại thời gian, −9999 → 0 | Dữ liệu lỗi sẽ làm mô hình học sai. |
| Lấy số đo đúng giờ, đặt lên lưới đủ 70.128 giờ | Dữ liệu 10 phút quá dày; dự báo theo giờ là đủ và nhẹ hơn. |
| Gió → vector (Wx, Wy) | 359° và 1° gần nhau ngoài thực tế nhưng xa nhau khi là số. |
| Chỉ nội suy chỗ thiếu ≤ 3 giờ (2 chỗ 1 giờ); 2 khoảng 15 giờ và 74 giờ để trống, không cửa sổ nào đi qua | Nội suy 3 ngày là bịa dữ liệu; khoảng 74 giờ nằm trong tập test. |
| Sin/cos theo giờ trong ngày và ngày trong năm | Để 23h và 0h, tháng 12 và tháng 1 nằm gần nhau. |
| Bỏ `Tpot`, `H2OC`, `VPact` | Gần như trùng thông tin (tương quan 0.996823 – 0.999997). Còn 16 đặc trưng. |
| Chia theo thời gian 70/15/15, **không xáo trộn** | Nếu xáo trộn, mô hình được "nhìn thấy tương lai" khi train → kết quả đẹp giả (rò rỉ dữ liệu). |
| Chuẩn hóa bằng mean/std của **tập train** | Cũng để tránh rò rỉ: tập val/test không được ảnh hưởng tới việc chuẩn hóa. |
| Cửa sổ 24 giờ vào → 5 giờ ra | 24 giờ = 1 chu kỳ ngày (tự tương quan tăng lại ở 24 giờ). |

Số mẫu (cửa sổ): train 49.061, validation 10.448, test 10.390. Input (24, 16), output (5,).

### C.3. Mô hình (`src/task2/t2_models.py`, hàm `build_seq2seq`)
- Encoder: `LSTM(64)` đọc 24 giờ → trạng thái cuối h, c.
- Decoder: `RepeatVector(5)` lặp h cho 5 bước → `LSTM(64)` bắt đầu từ (h, c) → `TimeDistributed(Dense(1))` → 5 nhiệt độ.
- Bản attention: thêm `W_query`, `W_key` (Dense) và `AdditiveAttention` (công thức Bahdanau) giữa output decoder và 24 output encoder; nối context với output decoder.
- Tham số: 53.825 (không attention), 62.145 (có attention).
- Huấn luyện (`train_model`): Adam lr 0.001, loss MSE, batch 256, tối đa 30 epoch, EarlyStopping patience 5, ModelCheckpoint.

**Hai chỗ khác slide (phải biết):**
1. Query của attention là output decoder ở **bước hiện tại** (Bahdanau gốc dùng bước trước). Đây là cách lớp `AdditiveAttention` của Keras làm việc; công thức tính điểm vẫn là của Bahdanau.
2. Decoder nhận **h lặp lại** ở mỗi bước, không nhận dự đoán bước trước. Lý do: đầu ra là số thực, chỉ 5 bước, cách này đơn giản và ổn định.

### C.4. Kết quả (`results/task2/t2_test_metrics.csv`)
| Mô hình | R² | NSE | MAE (°C) | RMSE (°C) |
|---|---|---|---|---|
| Persistence | 0.900065 | 0.897471 | 1.709673 | 2.503362 |
| Seq2Seq LSTM | 0.977257 | 0.976977 | 0.855177 | 1.186259 |
| Seq2Seq LSTM + Attention | 0.976748 | 0.976325 | 0.870028 | 1.202944 |

- MAE của Seq2Seq tăng từ 0.494597 °C (t+1) lên 1.170342 °C (t+5); persistence từ 0.680520 lên 2.654463 °C.
- Train lại với 3 seed (`t2_07_seed_check.py`): MAE trung bình 0.851551 (không attention) và 0.858618 (có attention); seed 44 thì attention tốt hơn → hai mô hình **ngang nhau**.
- Trọng số attention gần như chia đều 24 giờ (0.038497 – 0.045680, chia đều là 0.041667), hơi nghiêng về các giờ gần nhất.

### C.5. Câu hỏi hay gặp – Task 2
| Câu hỏi | Trả lời |
|---|---|
| Persistence là gì, sao cần? | Dự báo 5 giờ tới bằng đúng nhiệt độ giờ cuối. Mô hình phải thắng cách đơn giản này mới có giá trị. |
| Vì sao attention không tốt hơn? | Đầu vào chỉ 24 giờ, trạng thái cuối của encoder đã đủ thông tin, không có "nút thắt" để attention gỡ. Trọng số attention gần như đều cho thấy điều đó. Chênh lệch nhỏ hơn dao động do seed. |
| Vì sao sai số tăng dần từ t+1 đến t+5? | Càng xa càng nhiều yếu tố chưa biết; ngay cả nhiệt độ thực cũng thay đổi trung bình 0.712346 °C sau 1 giờ và 2.797430 °C sau 5 giờ. |
| Vì sao R² và NSE gần nhau nhưng khác? | R² chỉ đo mức đi cùng nhau (tương quan); NSE còn phạt sai lệch cố định. Mô hình không bị lệch nhiều nên hai số gần nhau. |
| Adam là gì? (ngoài slide) | Là mini-batch gradient descent, nhưng mỗi trọng số có bước học tự điều chỉnh theo độ lớn gradient gần đây. Hội tụ nhanh, ít phải chỉnh learning rate. |
| EarlyStopping, ModelCheckpoint? (ngoài slide) | Dừng train khi val loss không giảm thêm 5 epoch và lấy lại trọng số tốt nhất; ModelCheckpoint lưu mô hình tốt nhất ra file `.keras`. Mục đích: tránh overfitting. |
| Vì sao loss là MSE? | Đầu ra là số thực (bài toán hồi quy) – giống linear regression ở chương 2. |
| Lưu và dùng lại mô hình thế nào? | `t2_06_predict.py`: `keras.models.load_model(...)`, dự đoán tập test, ra kết quả khớp đúng bảng; còn dự báo 5 giờ sau mốc cuối cùng của dữ liệu. |

---

## D. Task 3 – Đọc số tiền viết tay

### D.1. Dữ liệu và EDA (`src/task3/t3_01_eda.py`)
- 11.719 ảnh: CAR-A 5.793 (2.009 train / 3.784 test), CAR-B 5.926 (3.000 train / 2.926 test). Ảnh nhỏ (trung vị 157×53 và 182×56 px).
- Nhãn: chuỗi 2–8 chữ số (trung bình 5.0682652103421795). Dấu chấm, gạch ngang, dấu "=" trên séc **không** nằm trong nhãn.
- Không ảnh lỗi; 3 cặp ảnh trùng trong cùng tập; không ảnh test nào trùng ảnh train.
- Chữ số 0 chiếm 34.258776%. 53.554340% ảnh test CAR-B có nhãn đã xuất hiện trong train.

### D.2. Tiền xử lý (`src/task3/t3_02_preprocessing.py`, `src/task3/t3_utils.py`)
| Bước | Lý do |
|---|---|
| Ảnh xám, cao 32 px giữ tỷ lệ, thêm nền trắng đến rộng 192 px | Ảnh gốc có kích thước khác nhau; 32×192 giữ đúng tỷ lệ cho 99.453878% ảnh. |
| Bỏ 1 ảnh trùng trong train (b_car_004864.png) | Không cho mô hình học 2 lần cùng một ảnh; tập test giữ nguyên bản chính thức. |
| Lấy 15% train mỗi tập con làm validation | Để dừng sớm và chọn mô hình mà không đụng vào tập test. Được 4.257 train / 751 val / 6.710 test. |
| Mã hóa nhãn: 13 token (`<pad>`=0, `<start>`=1, `<end>`=2, chữ số d → d+3) | Giống tiền xử lý bài dịch máy ở chương 8: thêm token bắt đầu/kết thúc, pad cho cùng độ dài 9. |

Ví dụ "2250": input decoder = [<start>, 2, 2, 5, 0, <pad>…], target = [2, 2, 5, 0, <end>, <pad>…].

### D.3. Mô hình (`src/task3/t3_models.py`, hàm `build_model`)
- Encoder CNN: 4 khối Conv 3×3 → BatchNorm → ReLU → MaxPool (32, 64, 128, 256 bộ lọc). Hai khối đầu pool 2×2, hai khối sau chỉ pool **chiều cao** → còn 1 hàng × 48 cột × 256 kênh. Mỗi cột là một "lát dọc" của ảnh, đọc từ trái sang phải = **chuỗi 48 bước** cho attention.
- Sau CNN là **BiLSTM** (64 mỗi chiều, chương 7) đọc 48 cột theo cả hai chiều → 48 vector 128 chiều = output encoder h_1…h_48. Nhờ BiLSTM, mỗi cột "biết" cột bên cạnh và vị trí của nó, attention mới chọn đúng chỗ.
- Context vector: trạng thái cuối của 2 chiều BiLSTM, nối lại → trạng thái đầu h0, c0 của decoder (đúng như slide chương 8: encoder là RNN, trạng thái cuối = c).
- Decoder: Embedding(13, 32) → LSTM(128) → Dense(13, softmax): xác suất token tiếp theo ở mỗi bước.
- Bản attention: decoder chấm điểm 48 cột ở mỗi bước (Bahdanau), softmax, lấy tổng có trọng số làm context.
- Augmentation (chỉ khi train): xoay nhẹ, dịch, đổi tương phản. **Không lật ảnh** vì lật thì chữ số sai.
- Huấn luyện: Adam 0.001, cross-entropy, vị trí `<pad>` có trọng số 0, batch 64, tối đa 60 epoch, EarlyStopping patience 8.
- **Teacher forcing**: khi train, decoder nhận **chữ số đúng** của bước trước. Khi dự đoán (`greedy_decode`): bắt đầu bằng `<start>`, mỗi bước lấy token xác suất cao nhất, đưa vào bước sau, dừng ở `<end>`.

### D.4. Kết quả (`results/task3/t3_test_metrics.csv`)
| Mô hình | Đọc đúng cả chuỗi | CAR-A | CAR-B | R² (log10) | NSE (log10) | MAE (log10) |
|---|---|---|---|---|---|---|
| CNN-LSTM | 63.010432% | 61.046512% | 65.550239% | 0.892593 | 0.891329 | 0.099533 |
| CNN-LSTM + Attention | **85.648286%** | 84.804440% | 86.739576% | 0.927920 | 0.926648 | 0.066205 |

Trên số tiền gốc (không log), bản attention có R² 0.479404, NSE 0.471208, MAE 67,688.267362, RMSE 840,432.472520: chỉ cần thiếu một số 0 ở số tiền lớn là sai số rất lớn, nên nhóm báo thêm bản log10.

- Attention tăng tỷ lệ đọc đúng từ 63.010432% lên 85.648286%. Chuỗi càng dài attention càng giúp nhiều: 6 chữ số 54.325069% → 84.407713%; 7 chữ số 21.311475% → 57.377049%.
- Riêng nhóm 2 chữ số (chỉ 36 ảnh) bản không attention cao hơn (80.555556% so với 63.888889%): số ảnh quá ít nên không kết luận được.
- Hình `t3_attention_maps.png`: mỗi hàng là một chữ số được sinh ra, vùng sáng di chuyển từ trái sang phải, đúng vị trí chữ số đó trên ảnh → bằng chứng attention hoạt động đúng như lý thuyết.
- Lỗi hay gặp nhất: **thiếu một số 0** trong dãy nhiều số 0 (500000 đọc thành 50000; 3000000 thành 300000) vì nhiều vòng tròn giống nhau cạnh nhau khó đếm.
- Huấn luyện: 23.440674 phút (45 epoch, tốt nhất epoch 37) và 19.251034 phút (35 epoch, tốt nhất epoch 27). Tham số: 638.157 và 672.717.
- Nhóm đã thử bản đầu không có BiLSTM: trên tập validation, bản attention chỉ đúng 35.019973% (bản không attention 55.392810%). Có BiLSTM: 84.687084% và 64.580559%.

### D.5. Câu hỏi hay gặp – Task 3
| Câu hỏi | Trả lời |
|---|---|
| CNN biến ảnh thành chuỗi thế nào? | Pool chiều cao về 1 nhưng giữ chiều rộng 48 → 48 vector cột, đọc trái sang phải như 48 bước thời gian. |
| Sao cần BiLSTM sau CNN? | Mỗi cột sau CNN chỉ thấy một vùng nhỏ của ảnh. BiLSTM cho mỗi cột thêm thông tin cột hai bên và vị trí. Bản đầu tiên nhóm thử không có BiLSTM (context = Flatten + Dense): bản attention chỉ đọc đúng 35.019973% ảnh validation, kém hơn bản không attention (55.392810%), rất có thể vì attention không biết cột nào ở vị trí nào. Thêm BiLSTM thì cả hai bản đều tốt hơn (64.580559% và 84.687084%). |
| Teacher forcing là gì? | Khi train, đưa chữ số **đúng** của bước trước vào decoder (slide chương 8 mô tả ý này). Khi dự đoán không có nhãn nên đưa chữ số **tự đoán** vào. |
| Vì sao có token `<start>`, `<end>`, `<pad>`? | `<start>` để decoder có input ở bước đầu; `<end>` để biết khi nào dừng (độ dài thay đổi 2–8); `<pad>` để mọi nhãn dài bằng nhau (9), vị trí pad không tính vào loss. |
| Vì sao attention giúp ở Task 3 mà không giúp ở Task 2? | Mỗi chữ số nằm ở một chỗ khác nhau trên ảnh; không có attention, decoder chỉ thấy ảnh qua 1 vector c nên khó nhớ đủ chi tiết cho cả chuỗi. Có attention, mỗi bước nhìn đúng chỗ của chữ số tiếp theo (hình `t3_attention_maps.png`). |
| Sequence accuracy là gì? (ngoài slide) | Tỷ lệ ảnh đọc **đúng toàn bộ** số tiền – chính là accuracy của chương phân loại, áp dụng cho cả chuỗi. Sai 1 chữ số là tính sai cả ảnh. |
| Vì sao tính R², NSE, MAE, RMSE trên log10? | Số tiền từ 15 đến hơn 67 triệu; chỉ đọc sai một chữ số đầu ở số lớn là MAE/RMSE vọt lên. Log10 cho thấy mức sai theo "độ lớn". Chuỗi rỗng được tính là 0. |
| Sao không dùng CTC / CRNN? | Ngoài chương trình; đề yêu cầu CNN encoder + RNN decoder (+ attention), đúng như nhóm làm. |
| Sao không lật ảnh khi augmentation? | Chữ số bị lật không còn là chữ số đúng (2 lật thành ký tự khác). |

---

## E. Những phần ngoài slide và cách nói ngắn

| Phần | Câu trả lời 1 dòng |
|---|---|
| Adam | Mini-batch GD với bước học tự điều chỉnh cho từng trọng số. |
| EarlyStopping / ModelCheckpoint | Dừng khi val loss không giảm nữa, giữ mô hình tốt nhất, chống overfitting. |
| Teacher forcing | Khi train đưa token đúng của bước trước vào decoder. |
| Sequence accuracy | Accuracy trên cả chuỗi. |
| Persistence baseline | Giữ nguyên giá trị cuối cho 5 giờ tới. |
| Sin/cos thời gian, vector gió | Để giá trị đầu và cuối chu kỳ nằm gần nhau. |
| `AdditiveAttention` của Keras | Lớp tính sẵn công thức Bahdanau: score = v·tanh(query + key). |

---

## F. Trước buổi vấn đáp: chạy lại để chứng minh mô hình đã lưu

```bash
cd ~/Desktop/seq2seq-attention-project
source ../eurosat-lulc-classification/.venv/bin/activate     # cùng TensorFlow 2.21 / Keras 3.15.1
python src/task2/t2_06_predict.py
python src/task3/t3_06_predict.py data/raw/ORAND-CAR-2014/CAR-A/a_test_images/a_car_007000.png
```
Hai lệnh này **không train lại**: chỉ nạp file `.keras` trong `models/` và dự đoán, chạy trong vài phút. Kết quả in ra phải khớp bảng ở mục C.4 và D.4.
