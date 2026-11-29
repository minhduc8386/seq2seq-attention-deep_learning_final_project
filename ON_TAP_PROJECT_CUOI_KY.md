# Ôn tập toàn bộ project cuối kỳ Deep Learning

**Đề tài:** Attention-Based Multi-Step Temperature Forecasting and Handwritten Digit String Recognition
**Thư mục project:** `Desktop/seq2seq-attention-project`

Tài liệu này giảng lại từ đầu: đề bài yêu cầu gì, nhóm chọn hướng nào, làm từng bước ra sao và **vì sao** làm như vậy. Đọc lần lượt từ trên xuống là đủ để hiểu toàn bộ dự án và trả lời vấn đáp. Mọi con số đều lấy từ thư mục `results/` của project.

---

## Mục lục

1. Đề bài yêu cầu gì
2. Bức tranh tổng thể: nhóm chọn hướng đi nào
3. Kiến thức nền cần nắm (giảng lại)
4. Task 2: dự báo nhiệt độ 5 giờ tới
5. Task 3: đọc số tiền viết tay trên séc
6. So sánh hai task: bài học chính
7. Code nằm ở đâu, chạy thế nào
8. Những phần ngoài slide và cách giải thích
9. Câu hỏi tự kiểm tra (có đáp án)
10. Bảng số liệu cần nhớ

---

## 1. Đề bài yêu cầu gì

### 1.1. Các task

Đề gốc có 3 task, nhưng **Task 1 đã được bỏ**, nên nhóm chỉ làm Task 2 và Task 3.

| Task | Yêu cầu | Kiến trúc bắt buộc | Đánh giá |
|---|---|---|---|
| Task 2 | Trên một bộ dữ liệu chuỗi thời gian, dự báo **5 bước liên tiếp** trong tương lai | Encoder–Decoder (Seq2Seq) dựa trên RNN, có Attention | R², NSE, MAE, RMSE trên tập test |
| Task 3 | Trên một bộ dữ liệu ảnh, mỗi mẫu là **1 ảnh + 1 chuỗi đầu ra** (gợi ý: chuỗi chữ số viết tay, số trên đồng hồ điện, biển số xe) | CNN Encoder + RNN/LSTM Decoder, có thể thêm Attention | Metric phù hợp trên tập test |

Ràng buộc quan trọng: **mỗi nhóm phải dùng dataset khác với tất cả các nhóm khác.** Nhóm đã đối chiếu với file đăng ký của lớp trước khi chọn.

### 1.2. Mẫu báo cáo của cô

- **Part 1 – Theoretical Background:** RNN, Encoder–Decoder (Seq2Seq), Attention.
- **Part 2 – Practical Implementation:** mỗi task có 4 mục:
  1. Dataset Description: link tải, mô tả dữ liệu, số mẫu train / validation / test.
  2. Problem Description: Title, Research objectives, Input, Output, các bước giải quyết.
  3. Model Architecture and Design: kiến trúc, tham số, siêu tham số.
  4. Experimental Results: kết quả trên tập test.
- **Part 3 – Conclusion**, sau đó là **References**.

Trong mẫu, phần mô tả dataset chuỗi thời gian nằm ở Task 1. Vì Task 1 bị bỏ, báo cáo của nhóm đặt mục **2.1 Dataset Description** ngay đầu Task 2.

---

## 2. Bức tranh tổng thể: nhóm chọn hướng đi nào

### 2.1. Một khung chung cho cả hai task

Cả hai task dùng **cùng một ý tưởng**:

```
Input  →  ENCODER  →  (các vector mô tả input)  →  ATTENTION  →  DECODER  →  Output từng bước
```

| | Task 2 | Task 3 |
|---|---|---|
| Input | 24 giờ thời tiết × 16 đặc trưng | Ảnh séc xám 32 × 192 pixel |
| Encoder | LSTM(64) đọc 24 giờ | CNN 4 khối + BiLSTM đọc 48 cột ảnh |
| Attention | Bahdanau, trọng số trên 24 giờ | Bahdanau, trọng số trên 48 cột ảnh |
| Decoder | LSTM(64), sinh 5 bước | LSTM(128), sinh từng chữ số |
| Output | 5 nhiệt độ (°C), t+1 … t+5 | Chuỗi chữ số, kết thúc bằng `<end>` |

Hai task chỉ khác nhau ở **encoder** (LSTM đọc chuỗi số, CNN đọc ảnh) và ở **đầu ra** (số thực hay token). Hiểu kỹ Task 2 rồi thì Task 3 chỉ là "thay encoder bằng CNN, thay đầu ra số bằng đầu ra chữ số".

### 2.2. Vì sao chọn hai bộ dữ liệu này

**Task 2: Jena Climate 2009–2016** (trạm khí tượng Viện Max Planck, Đức)
- Chưa nhóm nào đăng ký. Nhóm 9 và 11 cũng làm thời tiết nhưng là dữ liệu Hà Nội và TP.HCM.
- Dữ liệu dài 8 năm, đo đều 10 phút/lần, hầu như không có ô trống.
- Nhiệt độ có chu kỳ ngày và chu kỳ năm rất rõ, nên mô hình học được và kết quả dễ giải thích.
- Có tutorial chính thức của TensorFlow dùng đúng bộ này, tiện để tham khảo và đối chiếu.

**Task 3: ORAND-CAR-2014** (số tiền viết tay trên séc ngân hàng thật, từ cuộc thi ICFHR 2014)
- Đúng gợi ý "chuỗi chữ số viết tay" của đề.
- Chỉ có 10 loại ký tự (0–9) nên bài toán gọn, dễ trình bày.
- Ảnh thật, có nhiễu (hoa văn nền, đường kẻ, dấu chấm, gạch ngang) nên không quá dễ, đủ để thấy rõ tác dụng của attention.
- Khác nhóm 10 (Multi-digit MNIST là ảnh ghép nhân tạo) và các nhóm làm biển số, đồng hồ điện.

### 2.3. Cách làm chung: luôn có mô hình để so sánh

Ở mỗi task, nhóm train **hai mô hình giống hệt nhau, chỉ khác có hay không có attention**. Lý do: chỉ có một mô hình thì không biết attention giúp được bao nhiêu. Task 2 có thêm một **baseline** cực kỳ đơn giản (persistence) để chứng minh mô hình thực sự có ích.

---

## 3. Kiến thức nền cần nắm (giảng lại)

### 3.1. Vì sao cần mạng hồi quy (RNN)

Mạng feedforward (MLP, chương 4) xem mỗi input là độc lập. Nhưng chuỗi thời gian hay chuỗi chữ số có **thứ tự**: nhiệt độ lúc 15h phụ thuộc nhiệt độ lúc 14h, chữ số thứ hai phụ thuộc chữ số thứ nhất.

RNN giải quyết bằng một **hidden state** H_t, giống như "trí nhớ ngắn hạn", được chuyền từ bước này sang bước sau:

```
H_t = tanh( X_t · W_xh  +  H_{t-1} · W_hh  +  b_h )
```

- X_t: input ở bước t; H_{t-1}: trí nhớ từ bước trước.
- **Cùng một bộ trọng số** W_xh, W_hh, b_h dùng cho mọi bước. Vì thế số tham số không tăng theo độ dài chuỗi.

**Vấn đề:** khi train (backpropagation through time), gradient phải đi ngược qua tất cả các bước, mỗi bước lại nhân với W_hh. Nhân nhiều lần một số nhỏ hơn 1 thì gradient tiến về 0 (**vanishing gradient**); lớn hơn 1 thì bùng nổ (**exploding gradient**). Kết quả là RNN thường khó nhớ thông tin ở xa.

### 3.2. LSTM: thêm "băng chuyền" trí nhớ

LSTM thêm một **memory cell** C_t và **3 cổng**. Mỗi cổng là một số trong khoảng (0, 1) (qua hàm sigmoid), giống như một cái van:

| Cổng | Câu hỏi nó trả lời |
|---|---|
| Forget gate F_t | Giữ lại bao nhiêu trí nhớ cũ? |
| Input gate I_t | Ghi thêm bao nhiêu thông tin mới? |
| Output gate O_t | Đưa ra ngoài bao nhiêu? |

```
C_t = F_t ⊙ C_{t-1}  +  I_t ⊙ C̃_t        (C̃_t: thông tin mới đề xuất)
H_t = O_t ⊙ tanh(C_t)
```

Điểm mấu chốt: C_t được cập nhật chủ yếu bằng **phép cộng**, không bị nhân đi nhân lại với cùng một ma trận. Gradient vì thế đi qua nhiều bước mà ít bị mất. Đây là lý do cả hai task đều dùng LSTM thay cho RNN thường.

**GRU** là bản gọn của LSTM: 2 cổng (reset, update), không có cell riêng. Nhóm không dùng nhưng cần biết.

**Số tham số của một lớp LSTM** = 4 × (units × (units + số input) + units). Có 4 vì có 3 cổng cộng 1 phần thông tin mới. Ví dụ encoder Task 2: 4 × (64 × (64 + 16) + 64) = **20.736**.

### 3.3. Bidirectional LSTM (BiLSTM)

BiLSTM gồm hai LSTM: một đọc chuỗi **từ trái sang phải**, một đọc **từ phải sang trái**, rồi nối kết quả lại. Mỗi vị trí vì thế biết cả phía trước lẫn phía sau nó. Nhóm dùng BiLSTM trong encoder của Task 3 (giải thích ở mục 5.4).

### 3.4. Encoder–Decoder (Seq2Seq)

Bài toán mẫu trên slide là dịch máy: câu vào và câu ra có độ dài khác nhau. Kiến trúc chia làm hai nửa:

- **Encoder:** đọc toàn bộ input, nén thành một **context vector c** (thường là trạng thái cuối của RNN).
- **Decoder:** một RNN khác, bắt đầu từ c, sinh output **từng bước một**. Mỗi bước dùng c, hidden state của nó và output của bước trước.

**Khi train và khi dự đoán, decoder được cho ăn khác nhau:**
- Khi train: ở mỗi bước, decoder nhận **token đúng** của bước trước. Cách này gọi là **teacher forcing**. Slide có mô tả ý này, chỉ không gọi tên.
- Khi dự đoán: không có nhãn, nên decoder nhận **token chính nó vừa đoán**.

**Cách chọn token khi dự đoán:**
- **Greedy search** (nhóm dùng): mỗi bước chọn token xác suất cao nhất, đưa vào bước sau, dừng khi gặp `<end>`.
- **Beam search:** giữ k chuỗi tốt nhất ở mỗi bước. Nhóm không dùng vì greedy đã đủ và đơn giản hơn.

### 3.5. Attention: gỡ "nút thắt cổ chai"

**Vấn đề:** Encoder–Decoder cơ bản bắt toàn bộ thông tin input phải đi qua **một** vector c. Input càng dài thì càng mất chi tiết. Đây là "nút thắt cổ chai".

**Ý tưởng:** encoder giữ lại **một vector cho mỗi vị trí** (h_1, h_2, …). Ở mỗi bước, decoder tự tính một context mới bằng cách **chọn lọc** xem nên nhìn vào vị trí nào.

**Thuật ngữ:** **Query** là trạng thái của decoder ("tôi đang cần gì?"); **Key** và **Value** là các vector của encoder ("mỗi vị trí có gì?").

**Ba bước tính attention ở mỗi bước của decoder:**

1. **Chấm điểm** từng vị trí: e_i = score(query, key_i).
2. **Softmax** để biến điểm thành trọng số: α_i = exp(e_i) / Σ_j exp(e_j). Các α_i đều dương và cộng lại bằng 1.
3. **Lấy tổng có trọng số:** context = Σ_i α_i · h_i.

**Ví dụ nhỏ:** encoder có 3 vị trí, điểm là [2.0; 0.5; −1.0].
- exp: [7.389; 1.649; 0.368], tổng 9.406.
- α = [0.786; 0.175; 0.039]: decoder nhìn chủ yếu vào vị trí 1.
- context = 0.786·h_1 + 0.175·h_2 + 0.039·h_3.

**Hai cách chấm điểm trên slide:**

| | Bahdanau (additive) | Luong (multiplicative) |
|---|---|---|
| Công thức | e = vᵀ · tanh(W_s·s + W_h·h_i) | dot: sᵀh_i; general: sᵀWh_i; concat |
| Query | trạng thái decoder ở **bước trước** s_{t−1} | trạng thái decoder ở **bước hiện tại** |
| Đặc điểm | dùng một mạng nhỏ để chấm điểm | phép nhân, nhanh hơn |

**Nhóm dùng công thức chấm điểm của Bahdanau** qua lớp `AdditiveAttention` của Keras, với Dense `W_query` và `W_key` làm W_s và W_h. Query là output decoder ở **bước hiện tại** (đây là cách lớp Keras hoạt động), tức về thời điểm thì giống Luong. Báo cáo ghi rõ điểm khác biệt này.

Self-attention, multi-head attention, Transformer, BERT (cuối chương 9) phát triển từ cùng ý tưởng nhưng bỏ RNN. Chúng nằm ngoài phạm vi project.

### 3.6. CNN dùng làm encoder cho ảnh (chương 5)

- **Convolution 3×3:** kernel trượt trên ảnh để phát hiện mẫu cục bộ (nét, cạnh, đường cong); kernel được học từ dữ liệu.
- **Batch Normalization:** chuẩn hóa activation theo từng mini-batch, giúp train ổn định và nhanh hơn.
- **ReLU:** thêm tính phi tuyến.
- **Max pooling:** giảm kích thước, giữ đặc trưng mạnh nhất.

**Mẹo của Task 3:** pool chiều cao về 1 nhưng **giữ chiều rộng**. Ảnh trở thành một **dãy 48 cột**, đọc từ trái sang phải, giống như một chuỗi thời gian 48 bước. Nhờ vậy decoder và attention dùng được như ở Task 2.

### 3.7. Metric đánh giá

Ký hiệu: y là giá trị thật, ŷ là dự đoán, ȳ là trung bình giá trị thật.

| Metric | Công thức | Ý nghĩa |
|---|---|---|
| MAE | trung bình \|y − ŷ\| | Sai trung bình bao nhiêu đơn vị (°C) |
| RMSE | √(trung bình (y − ŷ)²) | Như MAE nhưng phạt **lỗi lớn** nặng hơn |
| NSE | 1 − Σ(y − ŷ)² / Σ(y − ȳ)² | 1 là hoàn hảo; 0 là không hơn việc luôn đoán giá trị trung bình; âm là tệ hơn |
| R² | (hệ số tương quan Pearson giữa y và ŷ)² | Mức độ dự đoán "đi cùng" giá trị thật |

**R² khác NSE ở đâu?** Giả sử mô hình luôn đoán **cao hơn đúng 2 °C**. Dự đoán vẫn đi cùng giá trị thật hoàn hảo nên R² = 1, nhưng NSE < 1 vì vẫn có sai số. R² không phạt sai lệch cố định (bias), NSE thì có.

**Bẫy cần biết:** hàm `r2_score` của sklearn thực ra tính đúng công thức NSE. Nhóm tự viết R² theo định nghĩa của slide (bình phương Pearson) để hai metric không trùng nhau.

**Sequence accuracy** (Task 3): tỷ lệ ảnh đọc **đúng toàn bộ** chuỗi. Đây chính là accuracy của chương phân loại, áp dụng cho cả chuỗi; sai một chữ số là cả ảnh bị tính sai.

### 3.8. Huấn luyện: các công cụ được dùng

| Công cụ | Giải thích |
|---|---|
| Loss MSE (Task 2) | Đầu ra là số thực, giống linear regression ở chương 2 |
| Loss cross-entropy (Task 3) | Mỗi bước là phân loại 13 lớp (token), giống softmax regression ở chương 3 |
| Mini-batch | Mỗi lần cập nhật dùng một nhóm mẫu (256 ở Task 2, 64 ở Task 3), như chương 2.2 |
| Adam | Mini-batch gradient descent, nhưng mỗi trọng số có bước học tự điều chỉnh. Hội tụ nhanh, ít phải chỉnh learning rate |
| EarlyStopping | Dừng train khi validation loss không giảm thêm sau một số epoch (patience), lấy lại trọng số tốt nhất. Mục đích: chống overfitting |
| ModelCheckpoint | Lưu mô hình tốt nhất ra file `.keras` để dùng lại mà không phải train lại |
| Data augmentation (Task 3) | Biến đổi ngẫu nhiên ảnh train (xoay nhẹ, dịch, đổi tương phản) để giảm overfitting; chương 5.3 |
| Seed 42 | Cố định ngẫu nhiên để chạy lại ra đúng kết quả |

---

## 4. Task 2: dự báo nhiệt độ 5 giờ tới

### 4.1. Đề bài cụ thể của nhóm

- **Tên:** Dự báo nhiệt độ không khí ở Jena cho 5 giờ tới bằng LSTM Encoder–Decoder và Bahdanau attention.
- **Input:** 24 giờ gần nhất × 16 đặc trưng, dạng tensor (24, 16).
- **Output:** 5 giá trị nhiệt độ cho t+1, t+2, t+3, t+4, t+5 (°C).
- **Mục tiêu:**
  - dự báo tốt hơn baseline;
  - so sánh có và không có attention;
  - xem attention "nhìn" vào đâu.

### 4.2. Dữ liệu và EDA (`src/task2/t2_01_eda.py`)

**Bộ dữ liệu:**
- 420.551 dòng, đo **10 phút/lần**, từ 01/01/2009 00:10 đến 01/01/2017 00:00.
- 14 biến: áp suất, nhiệt độ, nhiệt độ thế vị, điểm sương, độ ẩm, các loại áp suất hơi nước, độ ẩm riêng, nồng độ hơi nước, mật độ không khí, tốc độ gió, tốc độ gió lớn nhất, hướng gió.
- Biến cần dự báo: `T (degC)`.

**EDA là để làm gì?** Để biết dữ liệu có lỗi gì, có quy luật gì, và để **lấy căn cứ** cho các quyết định ở bước sau. Mỗi phát hiện dưới đây đều dẫn tới một quyết định:

| Phát hiện | Con số | Dẫn tới quyết định |
|---|---|---|
| Dòng trùng | 327 dòng | Xóa |
| Mốc thời gian sai thứ tự | 2 chỗ | Sắp xếp lại |
| Tốc độ gió = −9999 (mã lỗi cảm biến) | 18 giá trị `wv`, 20 giá trị `max. wv` | Đặt về 0 |
| Khoảng trống thời gian | 5 khoảng > 10 phút; dài nhất 3 ngày 02:20 (10/2016), một khoảng 16 giờ (9/2014) | Không nội suy khoảng dài |
| Chu kỳ ngày | Trung bình thấp nhất lúc 05:00 (6.338520 °C), cao nhất lúc 15:00 (12.796886 °C) | Thêm sin/cos giờ trong ngày |
| Chu kỳ năm | Tháng 1: −0.121440 °C, tháng 7: 19.251534 °C | Thêm sin/cos ngày trong năm |
| Tự tương quan | 0.992694 ở độ trễ 1 giờ, giảm còn 0.764181 ở 12 giờ, **tăng lại 0.918396 ở 24 giờ** | Cửa sổ đầu vào = 24 giờ (đúng 1 chu kỳ ngày) |
| Nhiệt độ thay đổi theo thời gian | Trung bình 0.712346 °C sau 1 giờ, 2.797430 °C sau 5 giờ | Biết trước: bước càng xa càng khó |
| Biến gần như trùng nhau | `sh`–`H2OC` 0.999997; `VPact`–`sh` 0.999851; `T`–`Tpot` 0.996823 | Bỏ `Tpot`, `H2OC`, `VPact` |

**Tự tương quan** là tương quan giữa chuỗi và chính nó bị dịch đi k giờ. Giá trị tăng trở lại ở 24 giờ nghĩa là "nhiệt độ giờ này ngày hôm qua" rất giống "nhiệt độ giờ này hôm nay". Đó là bằng chứng của chu kỳ ngày.

### 4.3. Tiền xử lý (`src/task2/t2_02_preprocessing.py`)

**Bước 1 – Làm sạch:** sắp xếp theo thời gian, xóa 327 dòng trùng, sửa 38 giá trị −9999 về 0. Dữ liệu lỗi mà để nguyên thì mô hình sẽ học sai: một giá trị −9999 trong khi gió thật chỉ vài m/s sẽ làm méo toàn bộ phép chuẩn hóa.

**Bước 2 – Chuyển về theo giờ:** lấy số đo đúng giờ (1 trong 6 lần đo), đặt lên lưới đủ **70.128 giờ**, trong đó **91 giờ bị thiếu**. Dữ liệu 10 phút quá dày cho bài toán dự báo theo giờ; lấy theo giờ thì gọn hơn 6 lần.

**Bước 3 – Gió thành vector:** đổi (tốc độ, hướng) thành (Wx, Wy) = (tốc độ·cos(hướng), tốc độ·sin(hướng)). Hướng 359° và 1° gần như là một ngoài thực tế, nhưng là hai số rất xa nhau. Dạng vector giải quyết điều đó. Bước này làm **trước** khi nội suy, vì góc không thể nội suy tuyến tính (trung bình của 359° và 1° không phải 180°).

**Bước 4 – Xử lý giờ bị thiếu:** 91 giờ thiếu gồm 4 đoạn: 1 giờ, 1 giờ, 15 giờ và 74 giờ.
- Hai đoạn 1 giờ: **nội suy tuyến tính**. Trong 1 giờ nhiệt độ chỉ đổi khoảng 0.7 °C, nên lấy trung bình hai bên là hợp lý.
- Hai đoạn 15 giờ và 74 giờ: **để trống**, và **không cửa sổ nào được đi qua**. Nội suy 3 ngày tức là tự bịa ra dữ liệu. Đoạn 74 giờ lại nằm trong tập test, nếu bịa thì mô hình bị chấm điểm trên dữ liệu giả.

**Bước 5 – Đặc trưng thời gian:** thêm Day sin, Day cos, Year sin, Year cos. Nếu dùng giờ là số 0–23 thì 23h và 0h cách nhau 23 đơn vị dù thực tế liền nhau. Đặt lên vòng tròn bằng sin/cos thì chúng nằm cạnh nhau. Cần **cả sin và cos**, vì chỉ sin thì hai thời điểm khác nhau có thể cho cùng một giá trị.

**Bước 6 – Bỏ biến trùng:** bỏ `Tpot`, `H2OC`, `VPact`, còn **16 đặc trưng**: T, p, Tdew, rh, VPmax, VPdef, sh, rho, Wx, Wy, max Wx, max Wy, Day sin, Day cos, Year sin, Year cos. Biến gần như trùng nhau không thêm thông tin, chỉ làm mô hình nặng hơn.

**Bước 7 – Chia dữ liệu theo thời gian, không xáo trộn: 70 / 15 / 15**

| Tập | Thời gian | Số cửa sổ (mẫu) |
|---|---|---|
| Train | 01/01/2009 – 08/08/2014 | 49.061 |
| Validation | 08/08/2014 – 20/10/2015 | 10.448 |
| Test | 20/10/2015 – 01/01/2017 | 10.390 |

- **Vì sao không xáo trộn?** Nếu xáo trộn, một cửa sổ năm 2016 có thể vào tập train, còn cửa sổ năm 2014 vào tập test. Khi đó mô hình được "học tương lai để đoán quá khứ" và kết quả đẹp giả. Đây gọi là **rò rỉ dữ liệu**. Ngoài đời, ta chỉ có quá khứ để dự báo tương lai.
- **Vì sao 70/15/15 mà không phải 70/20/10?** Với 70/20/10, tập test chỉ từ tháng 3 đến tháng 12 năm 2016, không có mùa đông. Với 70/15/15, tập test dài khoảng 15 tháng, đủ cả 4 mùa.

**Bước 8 – Chuẩn hóa bằng mean và std của tập train:** mỗi đặc trưng được đưa về (x − mean_train) / std_train. Áp suất khoảng 1000 mbar còn sin/cos chỉ từ −1 đến 1; không chuẩn hóa thì biến có số lớn sẽ lấn át. Chỉ dùng thống kê của **tập train**, vì tính mean/std trên cả dữ liệu cũng là rò rỉ: thông tin của tập test lọt vào lúc train.

**Bước 9 – Cửa sổ trượt (sliding window):**

```
giờ:    t-23  t-22  ...  t-1   t   |  t+1  t+2  t+3  t+4  t+5
        <---- input: 24 giờ × 16 ---->  <---- output: 5 nhiệt độ ---->
```

Trượt mốc t đi 1 giờ là được một mẫu mới. Mỗi cửa sổ chiếm 29 giờ liên tục. Một đoạn dài N giờ cho N − 28 cửa sổ. Cửa sổ nào chạm vào giờ bị thiếu thì bị loại. Vì thế tập validation mất 43 cửa sổ (15 + 28) và tập test mất 102 cửa sổ (74 + 28).

### 4.4. Mô hình (`src/task2/t2_models.py`, hàm `build_seq2seq`)

**Dữ liệu chạy qua mô hình như sau** (shape là kích thước tensor của 1 mẫu):

| Lớp | Shape đầu ra | Làm gì |
|---|---|---|
| Input | (24, 16) | 24 giờ × 16 đặc trưng |
| Encoder `LSTM(64)` | chuỗi (24, 64) + h (64) + c (64) | Đọc 24 giờ; h, c cuối cùng tóm tắt cả 24 giờ = context vector |
| `RepeatVector(5)` | (5, 64) | Lặp h 5 lần, làm input cho 5 bước của decoder |
| Decoder `LSTM(64)` | (5, 64) | Bắt đầu từ (h, c) của encoder; mỗi bước ra một vector |
| *Chỉ bản attention:* `W_query`, `W_key` (Dense 64) | (5, 64), (24, 64) | Chiếu output decoder (query) và output encoder (key) |
| *Chỉ bản attention:* `AdditiveAttention` | (5, 64) | Mỗi bước decoder chấm điểm 24 giờ, softmax, lấy tổng có trọng số = context |
| *Chỉ bản attention:* `Concatenate` | (5, 128) | Nối output decoder với context |
| `TimeDistributed(Dense(1))` + Reshape | (5,) | Mỗi bước ra 1 nhiệt độ |

**Số tham số:**
- Không attention: 20.736 (encoder) + 33.024 (decoder) + 65 (Dense) = **53.825**.
- Có attention: thêm W_query 4.096, W_key 4.096, vector v 64, và Dense đầu ra thành 129 → **62.145**.

**Hai chỗ đơn giản hóa so với slide (phải biết để trả lời):**
1. **Query của attention** là output decoder ở **bước hiện tại**; Bahdanau gốc dùng bước trước. Công thức chấm điểm vẫn là của Bahdanau.
2. **Decoder nhận h lặp lại** ở mỗi bước, không nhận dự đoán của bước trước như slide. Lý do: đầu ra là số thực, chỉ 5 bước; cách này đơn giản, ổn định và không cần teacher forcing.

**Baseline persistence:** dự báo 5 giờ tới **bằng đúng nhiệt độ giờ cuối cùng**. Đây là cách dự báo "ngây thơ" nhất. Mô hình deep learning phải thắng nó thì mới có giá trị.

### 4.5. Huấn luyện (`src/task2/t2_03_seq2seq.py`, `src/task2/t2_04_seq2seq_attention.py`)

- **Thiết lập:** Adam (learning rate 0.001), loss MSE trên nhiệt độ đã chuẩn hóa, batch 256, tối đa 30 epoch, EarlyStopping patience 5, ModelCheckpoint, seed 42.
- **Kết quả train:** cả hai mô hình dừng sau 17 epoch, tốt nhất ở epoch 12. Thời gian trên CPU: 1.379065 phút và 2.148308 phút.

### 4.6. Kết quả (`results/task2/t2_test_metrics.csv`)

| Mô hình | R² | NSE | MAE (°C) | RMSE (°C) |
|---|---|---|---|---|
| Persistence | 0.900065 | 0.897471 | 1.709673 | 2.503362 |
| Seq2Seq LSTM | 0.977257 | 0.976977 | 0.855177 | 1.186259 |
| Seq2Seq LSTM + Attention | 0.976748 | 0.976325 | 0.870028 | 1.202944 |

**Đọc kết quả thế nào:**
1. **Cả hai mô hình hơn hẳn baseline:** RMSE giảm 52.613365%, tức sai số giảm khoảng một nửa.
2. **Sai số tăng theo bước dự báo nhưng chậm hơn baseline:**
   - MAE của Seq2Seq: 0.494597 °C (t+1) → 1.170342 °C (t+5).
   - MAE của persistence: 0.680520 °C → 2.654463 °C.
   - Lý do: càng xa càng nhiều điều chưa biết (mây, gió đổi, mưa). Mô hình học được quy luật chu kỳ nên không bị bỏ xa như baseline.
3. **Theo tháng:** MAE cao nhất vào tháng 7 (0.989825 °C) và tháng 4 (0.958556 °C), thấp nhất tháng 10 (0.736649 °C). Persistence kém hẳn từ tháng 4 đến tháng 9, khi nhiệt độ trong ngày thay đổi nhanh.

### 4.7. Vì sao attention KHÔNG giúp ở Task 2

Đây là câu chắc chắn bị hỏi.

**Bằng chứng 1 – Train lại với 3 seed** (`t2_07_seed_check.py`):
- MAE trung bình 0.851551 °C (SD 0.006620) khi không attention và 0.858618 °C (SD 0.014822) khi có attention.
- Ở seed 44, bản attention lại tốt hơn.
- Kết luận: chênh lệch nhỏ hơn mức dao động ngẫu nhiên, nên **hai mô hình ngang nhau**.

**Bằng chứng 2 – Trọng số attention** gần như chia đều cho 24 giờ (0.038497 – 0.045680; chia đều tuyệt đối là 1/24 ≈ 0.041667), chỉ hơi nghiêng về các giờ gần nhất.

**Giải thích:** attention sinh ra để gỡ nút thắt khi input **dài**. Với 24 giờ, trạng thái cuối của LSTM encoder đã đủ chứa thông tin cần thiết, nên không có nút thắt để gỡ. Hơn nữa, mọi giờ trong 24 giờ đều liên quan đến mọi bước dự báo, không có giờ nào đặc biệt cần "nhìn riêng". Task 3 thì ngược lại (xem mục 5.7).

---

## 5. Task 3: đọc số tiền viết tay trên séc

### 5.1. Đề bài cụ thể của nhóm

- **Tên:** Đọc số tiền viết tay trên séc bằng CNN encoder và LSTM decoder có Bahdanau attention.
- **Input:** ảnh xám (32, 192, 1). Khi train, decoder nhận thêm các token đúng của bước trước.
- **Output:** chuỗi tối đa 9 token (các chữ số, rồi `<end>`), đọc thành số tiền.
- **Mục tiêu:**
  - đọc cả chuỗi số mà **không cần cắt ảnh thành từng chữ số**;
  - đo xem attention giúp được bao nhiêu;
  - xem mô hình nhìn vào đâu khi viết mỗi chữ số.

### 5.2. Dữ liệu và EDA (`src/task3/t3_01_eda.py`)

**Bộ dữ liệu:**
- 11.719 ảnh vùng "số tiền bằng chữ số" cắt từ séc ngân hàng thật của hai nước.
- **CAR-A:** 5.793 ảnh (2.009 train / 3.784 test). **CAR-B:** 5.926 ảnh (3.000 train / 2.926 test).
- Ảnh PNG nhỏ: trung vị 157×53 px (CAR-A) và 182×56 px (CAR-B).
- **Nhãn:** chuỗi 2–8 chữ số (trung bình 5.0682652103421795 chữ số). Dấu chấm, gạch ngang, dấu "=" viết trên séc **không** nằm trong nhãn. Mô hình phải tự học cách bỏ qua chúng.

**Phát hiện từ EDA và quyết định tương ứng:**

| Phát hiện | Con số | Dẫn tới |
|---|---|---|
| Không ảnh lỗi, nhãn toàn chữ số | 0 lỗi | Dùng được hết |
| Ảnh trùng nội dung | 3 cặp, đều trong cùng một tập; không ảnh test nào trùng ảnh train | Bỏ 1 ảnh trùng trong train |
| 4 ảnh RGBA | – | Chuyển mọi ảnh sang ảnh xám |
| Tỷ lệ rộng/cao | 99.453878% ảnh có tỷ lệ ≤ 6 | Chọn kích thước 32 × 192 (tỷ lệ 6) |
| Độ dài nhãn khác nhau | CAR-A chủ yếu 4–5 chữ số, CAR-B chủ yếu 5–6 | Decoder phải sinh chuỗi độ dài thay đổi → cần `<end>` |
| Chữ số 0 rất nhiều | 34.258776% tổng số chữ số | Dễ hiểu vì số tiền hay tròn (100000…) |
| Số tiền chênh nhau rất lớn | 15 đến 67.491.288 | Tính metric thêm trên log10 |
| Nhãn test trùng nhãn train | 22.806554% (CAR-A), 53.554340% (CAR-B) | Lưu ý khi đọc kết quả: một phần là số tiền phổ biến |

### 5.3. Tiền xử lý (`src/task3/t3_02_preprocessing.py`, `src/task3/t3_utils.py`)

**Bước 1 – Ảnh về 32 × 192:** chuyển ảnh xám; co ảnh về cao 32 px **giữ nguyên tỷ lệ**; thêm nền trắng bên phải cho đủ rộng 192 px. Vài ảnh quá dài thì ép về 192.
- Vì sao giữ tỷ lệ: kéo giãn ảnh sẽ làm méo chữ số.
- Vì sao 32 × 192: tỷ lệ 6 vừa 99.453878% ảnh. Chiều cao 32 là đủ, vì ảnh gốc chỉ cao khoảng 53–56 px.

**Bước 2 – Bỏ ảnh trùng trong train:** chỉ 1 ảnh (b_car_004864.png). Tập test **giữ nguyên bản chính thức** để kết quả so được với người khác.

**Bước 3 – Tách validation:** lấy 15% ảnh train của **mỗi tập con** (seed 42).

| Tập | CAR-A | CAR-B | Tổng |
|---|---|---|---|
| Train | 1.708 | 2.549 | 4.257 |
| Validation | 301 | 450 | 751 |
| Test (chính thức) | 3.784 | 2.926 | 6.710 |

**Bước 4 – Mã hóa nhãn thành token** (giống tiền xử lý dịch máy ở chương 8):

| Token | `<pad>` | `<start>` | `<end>` | 0 | 1 | … | 9 |
|---|---|---|---|---|---|---|---|
| ID | 0 | 1 | 2 | 3 | 4 | … | 12 |

Tổng cộng 13 token. Nhãn dài nhất 8 chữ số, nên decoder chạy **9 bước** (8 chữ số + `<end>`).

**Ví dụ nhãn "2250":**
```
Input decoder:  [<start>, 2, 2, 5, 0, <pad>, <pad>, <pad>, <pad>]
Target:         [2, 2, 5, 0, <end>, <pad>, <pad>, <pad>, <pad>]
```
Target chính là input **dịch sang trái một bước**: ở mỗi vị trí, nhìn token hiện tại thì phải đoán token tiếp theo.

Ba token đặc biệt có vai trò riêng:
- `<start>`: để bước đầu tiên có input.
- `<end>`: để biết khi nào dừng, vì độ dài thay đổi từ 2 đến 8.
- `<pad>`: để mọi nhãn dài bằng nhau.

### 5.4. Mô hình (`src/task3/t3_models.py`, hàm `build_model`)

| Lớp | Shape đầu ra | Làm gì |
|---|---|---|
| Input + Rescaling(1/255) | (32, 192, 1) | Pixel về [0, 1] |
| Augmentation (chỉ khi train) | (32, 192, 1) | Xoay nhẹ, dịch, đổi tương phản. **Không lật** vì lật thì chữ số sai |
| Khối 1: Conv 3×3 (32) – BN – ReLU – MaxPool 2×2 | (16, 96, 32) | Nét, cạnh |
| Khối 2: Conv 3×3 (64) – BN – ReLU – MaxPool 2×2 | (8, 48, 64) | Bộ phận của chữ số |
| Khối 3: Conv 3×3 (128) – BN – ReLU – MaxPool **2×1** | (4, 48, 128) | Chỉ pool chiều cao |
| Khối 4: Conv 3×3 (256) – BN – ReLU – MaxPool **4×1** | (1, 48, 256) | Còn 1 hàng × 48 cột |
| Reshape | (48, 256) | Dãy 48 vector cột, đọc trái → phải |
| **BiLSTM (64 + 64)** | (48, 128) | Output encoder h_1 … h_48 |
| Trạng thái cuối 2 chiều, nối lại | (128), (128) | Context vector = trạng thái đầu (h0, c0) của decoder |
| Token trước + Embedding(13, 32) | (9, 32) | Biến token thành vector |
| Decoder LSTM(128) | (9, 128) | Mỗi bước ra một vector |
| *Chỉ bản attention:* W_query, W_key, AdditiveAttention, Concatenate | (9, 256) | Chấm điểm 48 cột, softmax, lấy context, nối với output decoder |
| Dense(13, softmax) | (9, 13) | Xác suất token tiếp theo ở mỗi bước |

Số tham số: **638.157** (không attention) và **672.717** (có attention).

**Vì sao pool chiều cao mà giữ chiều rộng?** Chữ số được viết từ trái sang phải. Giữ chiều rộng là giữ **thứ tự** đó; ảnh trở thành một chuỗi 48 bước giống chuỗi thời gian.

**Vì sao cần BiLSTM sau CNN?** Câu chuyện thật của nhóm:
- **Bản đầu** không có BiLSTM: 48 cột CNN đi thẳng vào attention, context vector tạo bằng Flatten + Dense. Trên tập validation, bản **không** attention đọc đúng 55.392810%, còn bản **có** attention chỉ 35.019973%. Attention còn làm tệ hơn.
- **Nguyên nhân (rất có thể):** mỗi cột CNN chỉ mô tả một lát dọc hẹp, không biết mình nằm ở đâu, không biết hàng xóm là gì. Attention không có cách nào "đi tiếp sang chữ số kế bên".
- **Thêm BiLSTM:** mỗi cột biết thêm thông tin hai bên và vị trí của mình. Trạng thái cuối của BiLSTM cũng là một context vector tự nhiên, đúng như slide chương 8 (encoder là RNN). Kết quả validation tăng lên 64.580559% (không attention) và **84.687084%** (có attention).
- **Bài học:** thử, thấy sai, tìm nguyên nhân, sửa. Đây là quy trình bình thường khi làm deep learning, có thể kể khi vấn đáp.

### 5.5. Train và dự đoán khác nhau thế nào (phần khó nhất)

**Khi train (teacher forcing):** đưa cả ảnh và **chuỗi token đúng** vào một lần. Mô hình đoán cả 9 vị trí cùng lúc.
```
Input decoder: <start>  2   2   5   0   <pad> ...
Đoán:            2      2   5   0  <end>   ...    ← so với target để tính loss
```

**Loss:** cross-entropy ở mỗi vị trí, nhưng vị trí `<pad>` có **trọng số 0**. Phần đệm không phải nội dung thật, không được tính vào loss. Code làm bằng `sample_weight = (target != PAD)`.

**Khi dự đoán (greedy search, hàm `greedy_decode`):** không có nhãn, nên phải đoán từng bước:
```
Bước 1: input [<start>]            → đoán "2"
Bước 2: input [<start>, 2]         → đoán "2"
Bước 3: input [<start>, 2, 2]      → đoán "5"
Bước 4: input [<start>, 2, 2, 5]   → đoán "0"
Bước 5: input [<start>, 2, 2, 5, 0]→ đoán <end>  → dừng, kết quả "2250"
```
Nếu đoán sai một chữ số ở giữa, chữ số sai đó được đưa vào bước sau và có thể kéo theo lỗi tiếp. Đây là điểm yếu của greedy.

### 5.6. Huấn luyện (`src/task3/t3_03_cnn_lstm.py`, `src/task3/t3_04_cnn_lstm_attention.py`)

- **Thiết lập:** Adam 0.001, batch 64, tối đa 60 epoch, EarlyStopping patience 8.
- **Không attention:** 45 epoch, tốt nhất epoch 37, 23.440674 phút.
- **Có attention:** 35 epoch, tốt nhất epoch 27, 19.251034 phút. Bản này học nhanh hơn và tốt hơn rõ.

### 5.7. Kết quả (`results/task3/t3_test_metrics.csv`, tập test chính thức 6.710 ảnh)

| Mô hình | Đọc đúng cả chuỗi | CAR-A | CAR-B | R² (log10) | NSE (log10) | MAE (log10) |
|---|---|---|---|---|---|---|
| CNN-LSTM | 63.010432% | 61.046512% | 65.550239% | 0.892593 | 0.891329 | 0.099533 |
| CNN-LSTM + Attention | **85.648286%** | 84.804440% | 86.739576% | 0.927920 | 0.926648 | 0.066205 |

**Attention giúp càng nhiều khi chuỗi càng dài** (`results/task3/t3_accuracy_by_length.csv`):

| Số chữ số | Số ảnh | Không attention | Có attention |
|---|---|---|---|
| 4 | 1.494 | 68.607764% | 88.888889% |
| 5 | 2.716 | 67.047128% | 87.518409% |
| 6 | 1.815 | 54.325069% | 84.407713% |
| 7 | 244 | 21.311475% | 57.377049% |

Đây chính là lý thuyết "nút thắt cổ chai" được kiểm chứng: không có attention, cả ảnh phải nén vào một vector c, chuỗi càng dài càng mất chi tiết. Riêng nhóm 2 chữ số (chỉ 36 ảnh), bản không attention cao hơn (80.555556% so với 63.888889%), nhưng nhóm này quá ít ảnh để kết luận.

**Hình attention (`figures/task3/t3_attention_maps.png`):** mỗi hàng là một chữ số được sinh ra. Vùng sáng (trọng số lớn) **di chuyển từ trái sang phải**, đúng vị trí chữ số đang được viết. Đến `<end>`, trọng số tản ra phần trắng bên phải. Mô hình tự học được việc "căn chỉnh" mà không ai chỉ cho nó chữ số nằm ở đâu.

**Vì sao R², NSE trên số tiền gốc lại thấp?** Bản attention có R² 0.479404, NSE 0.471208 dù đọc đúng 85% ảnh. Số tiền chênh nhau rất lớn: chỉ cần đọc 3.000.000 thành 300.000 là sai 2,7 triệu, và một vài lỗi như vậy chiếm gần hết tổng bình phương sai số. Tính trên **log10(số tiền + 1)**, tức sai số theo "độ lớn", thì R² là 0.927920. Báo cáo trình bày cả hai.

**Lỗi hay gặp nhất:** **thiếu một số 0** trong dãy nhiều số 0: 500000 thành 50000 (7 lần), 3000000 thành 300000 (6 lần), 200000 thành 20000 (5 lần). Nhiều vòng tròn giống hệt nhau cạnh nhau thì khó đếm. Trong 963 ảnh bản attention đọc sai, có 400 ảnh sai **số lượng** chữ số. Không có ảnh nào trả về chuỗi rỗng.

---

## 6. So sánh hai task: bài học chính

| | Task 2 | Task 3 |
|---|---|---|
| Độ dài input | 24 bước | 48 cột ảnh |
| Mỗi output phụ thuộc vào | Gần như toàn bộ 24 giờ | Đúng một vùng nhỏ của ảnh (chỗ có chữ số đó) |
| Attention giúp? | Không (ngang nhau) | Có, rất rõ (63% → 86%) |
| Trọng số attention | Gần như chia đều | Tập trung, di chuyển trái → phải |

**Kết luận chung:** attention hữu ích khi **mỗi output cần một phần cụ thể của input**, và input đủ dài để một context vector cố định trở thành nút thắt. Khi input ngắn và output cần thông tin của cả input, attention ít có gì để thêm.

**Hạn chế và hướng cải thiện** (dùng khi bị hỏi "nếu có thêm thời gian thì làm gì"):
- **Task 2:** dùng thêm dự báo thời tiết hoặc dữ liệu trạm lân cận để giảm sai số ở t+4, t+5.
- **Task 3:**
  - có ít ảnh train (4.257): thêm dữ liệu hoặc augmentation mạnh hơn sẽ giảm overfitting (token accuracy train 98.430490%, validation 96.789485%);
  - thử beam search thay greedy, hoặc dùng trạng thái decoder bước trước làm query như Bahdanau gốc;
  - train lại với nhiều seed như đã làm ở Task 2.

---

## 7. Code nằm ở đâu, chạy thế nào

| File | Làm gì |
|---|---|
| `src/config.py` | Đường dẫn và mọi tham số dùng chung (kích thước ảnh, tỷ lệ chia, số epoch…) |
| `src/task2/t2_utils.py` | Đọc dữ liệu đã xử lý, cắt cửa sổ (`make_windows`), đổi ngược về °C |
| `src/task2/t2_models.py` | Xây mô hình (`build_seq2seq`), train (`train_model`), metric (`regression_metrics`), trọng số attention |
| `src/task2/t2_01_eda.py` → `t2_07_seed_check.py` | EDA → tiền xử lý → train 2 mô hình → đánh giá → dự đoán → kiểm tra seed |
| `src/task3/t3_utils.py` | Ảnh → input 32×192 (`to_model_input`), nhãn ↔ token (`encode_label`, `decode_tokens`) |
| `src/task3/t3_models.py` | Xây mô hình (`build_model`), train, `greedy_decode`, trọng số attention, metric số tiền |
| `src/task3/t3_01_eda.py` → `t3_06_predict.py` | EDA → tiền xử lý → train 2 mô hình → đánh giá → dự đoán |

Các thư mục khác:
- `results/task2/`, `results/task3/`: bảng số liệu (CSV, JSON) của từng task; log của từng lần chạy nằm trong thư mục con `logs/`.
- `figures/task2/`, `figures/task3/`: hình của từng task.
- `models/`: 4 mô hình đã train (`.keras`).
- `report/Report_DL_Group7_Final.docx`: báo cáo.
- `HUONG_DAN_VAN_DAP.md`: bảng hỏi–đáp ngắn gọn.

**Chạy lại để chứng minh mô hình (không train lại, vài phút):**
```bash
cd ~/Desktop/seq2seq-attention-project
source ../eurosat-lulc-classification/.venv/bin/activate
python src/task2/t2_06_predict.py
python src/task3/t3_06_predict.py data/raw/ORAND-CAR-2014/CAR-A/a_test_images/a_car_007000.png
```

Lệnh thứ hai in ra:
- sequence accuracy 0.630104 và 0.856483, khớp bảng kết quả;
- số đọc được từ ảnh mẫu là 1500, đúng với nhãn.

---

## 8. Những phần ngoài slide và cách giải thích

| Phần | Giải thích ngắn |
|---|---|
| Adam | Mini-batch gradient descent với bước học tự điều chỉnh cho từng trọng số |
| EarlyStopping / ModelCheckpoint | Dừng khi validation loss không giảm nữa; lưu mô hình tốt nhất; chống overfitting |
| Teacher forcing | Khi train, decoder nhận token đúng của bước trước (slide có mô tả ý này) |
| Sequence accuracy | Accuracy áp dụng cho cả chuỗi |
| Persistence baseline | Dự báo bằng giá trị giờ cuối, mốc tối thiểu phải vượt |
| Sin/cos thời gian, vector gió | Để điểm đầu và cuối của một chu kỳ nằm gần nhau |
| `AdditiveAttention` của Keras | Lớp tính sẵn công thức Bahdanau: điểm = v · tanh(query + key) |
| `RepeatVector`, `TimeDistributed` | Lặp một vector nhiều lần / áp cùng một lớp Dense cho từng bước |
| Trọng số 0 cho `<pad>` | Không tính phần đệm vào loss |

**Những thứ nhóm cố ý KHÔNG dùng** (vì ngoài chương trình, dễ bị hỏi vặn): CTC loss, CRNN, metric CER / edit distance, beam search, Transformer.

---

## 9. Câu hỏi tự kiểm tra (có đáp án)

**1. Vì sao dùng LSTM mà không dùng RNN thường?**
RNN bị vanishing gradient vì gradient bị nhân lặp lại với W_hh. LSTM có memory cell cập nhật bằng phép cộng, cùng 3 cổng forget / input / output, nên nhớ được thông tin xa hơn.

**2. Context vector là gì? Ở Task 2 và Task 3 nó là gì?**
Là bản tóm tắt input mà encoder chuyển cho decoder. Task 2: trạng thái cuối (h, c) của LSTM encoder. Task 3: trạng thái cuối hai chiều của BiLSTM, nối lại.

**3. Vì sao cần attention?**
Một context vector cố định là nút thắt cổ chai, input dài thì mất chi tiết. Attention cho mỗi bước decoder nhìn lại toàn bộ output encoder và chọn phần cần thiết.

**4. Tính attention gồm những bước nào?**
Chấm điểm query với từng key, softmax ra trọng số (dương, tổng bằng 1), rồi lấy tổng có trọng số của các value.

**5. Bahdanau khác Luong ở đâu?**
Bahdanau chấm điểm kiểu cộng (mạng nhỏ với tanh) và dùng trạng thái decoder bước trước. Luong chấm điểm kiểu nhân và dùng trạng thái hiện tại.

**6. Nhóm dùng attention giống hệt Bahdanau không?**
Công thức chấm điểm là của Bahdanau. Query là output decoder ở bước hiện tại, theo cách lớp `AdditiveAttention` của Keras hoạt động.

**7. Vì sao chia dữ liệu Task 2 theo thời gian mà không xáo trộn?**
Để không rò rỉ tương lai vào tập train. Ngoài đời chỉ có quá khứ để dự báo tương lai.

**8. Vì sao chuẩn hóa chỉ bằng mean/std của tập train?**
Cũng để tránh rò rỉ: tập validation và test phải là dữ liệu "chưa từng thấy".

**9. Vì sao input 24 giờ?**
Tự tương quan tăng trở lại ở 24 giờ (0.918396): một ngày là một chu kỳ trọn vẹn.

**10. Vì sao không nội suy khoảng trống 74 giờ?**
Nội suy 3 ngày là bịa dữ liệu, mà khoảng này lại nằm trong tập test. Nhóm để trống và loại mọi cửa sổ đi qua nó.

**11. NSE bằng 0 hay âm nghĩa là gì?**
Bằng 0 là không hơn việc luôn đoán giá trị trung bình; âm là còn tệ hơn thế.

**12. R² và NSE khác nhau thế nào?**
R² là bình phương tương quan, không phạt sai lệch cố định. NSE so sai số với phương sai, có phạt.

**13. Vì sao attention không giúp ở Task 2?**
Input chỉ 24 giờ, trạng thái cuối encoder đã đủ thông tin; trọng số attention gần như đều. Chênh lệch giữa hai mô hình nhỏ hơn dao động khi đổi seed.

**14. Vì sao attention giúp rõ ở Task 3?**
Mỗi chữ số nằm ở một vùng riêng của ảnh, và chuỗi dài thì một vector c không chứa đủ chi tiết. Hình attention cho thấy mô hình nhìn đúng từng chữ số từ trái sang phải.

**15. CNN biến ảnh thành chuỗi thế nào?**
Pool chiều cao về 1 nhưng giữ chiều rộng 48, được 48 vector cột đọc từ trái sang phải.

**16. Teacher forcing là gì? Khi dự đoán thì sao?**
Khi train, đưa token đúng của bước trước vào decoder. Khi dự đoán, đưa token tự đoán vào (greedy), dừng ở `<end>`.

**17. Vì sao cần `<start>`, `<end>`, `<pad>`?**
`<start>` cho bước đầu có input; `<end>` để biết khi nào dừng vì độ dài thay đổi; `<pad>` để mọi nhãn cùng độ dài (pad có trọng số 0 trong loss).

**18. Vì sao không lật ảnh khi augmentation?**
Lật thì chữ số không còn đúng.

**19. Vì sao cần BiLSTM sau CNN?**
Bản không có BiLSTM: attention chỉ đọc đúng 35.019973% ảnh validation, vì các cột không mang thông tin vị trí và hàng xóm. Có BiLSTM: 84.687084%.

**20. Vì sao R² trên số tiền gốc thấp dù đọc đúng 85%?**
Số tiền chênh nhau rất lớn; thiếu một số 0 ở số lớn tạo sai số hàng triệu, chi phối toàn bộ. Trên log10 thì R² là 0.927920.

---

## 10. Bảng số liệu cần nhớ

| Mục | Số liệu |
|---|---|
| Jena: số dòng gốc | 420.551 (10 phút/lần, 2009–2016, 14 biến) |
| Jena: lưới theo giờ | 70.128 giờ, thiếu 91 |
| Task 2: số cửa sổ train / val / test | 49.061 / 10.448 / 10.390 |
| Task 2: input / output | (24, 16) / (5,) |
| Task 2: tham số | 53.825 / 62.145 |
| Task 2: MAE persistence / Seq2Seq / Attention | 1.709673 / 0.855177 / 0.870028 °C |
| Task 2: R², NSE tốt nhất | 0.977257, 0.976977 |
| Task 2: giảm RMSE so với baseline | 52.613365% |
| Task 2: MAE t+1 → t+5 (Seq2Seq) | 0.494597 → 1.170342 °C |
| ORAND-CAR: số ảnh | 11.719 (CAR-A 5.793, CAR-B 5.926) |
| Task 3: ảnh train / val / test | 4.257 / 751 / 6.710 |
| Task 3: kích thước input | 32 × 192, 13 token, 9 bước decoder |
| Task 3: tham số | 638.157 / 672.717 |
| Task 3: đọc đúng cả chuỗi | 63.010432% → **85.648286%** (có attention) |
| Task 3: R² trên log10 | 0.892593 → 0.927920 |
| Task 3: bản đầu không BiLSTM (validation) | 55.392810% / 35.019973% |
