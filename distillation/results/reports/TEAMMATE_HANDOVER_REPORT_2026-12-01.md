# Báo cáo Tổng hợp Thực nghiệm Distillation cho Bài toán SUDO

> **Ngày cập nhật:** 01/12/2026  
> **Bộ slide đi kèm:** [SUDO_Distillation_Handover_2026-12-01.pptx](SUDO_Distillation_Handover_2026-12-01.pptx) (10 slide, sơ đồ luồng vector sắc nét + biểu đồ 600 DPI).  
> **Mục đích:** Trình bày ngắn gọn, dễ hiểu về bài toán, dữ liệu Teacher, cơ chế hoạt động của 4 chiến thuật Distillation, bảng kết quả chi tiết trên tập Test & Validation (kèm đối chiếu Frontier LLMs), các kỹ thuật bổ trợ và kết luận tổng quát.

---

## 1. Tổng quan bài toán & Thiết lập thực nghiệm

- **Bài toán:** Cho trước 2 bài đánh giá (`Review 1` và `Review 2`) do cùng một người dùng viết cho 2 sản phẩm bia khác nhau. Mô hình cần suy luận ngầm xem người dùng đánh giá sản phẩm nào tốt hơn trên **4 khía cạnh**: `Appearance` (Ngoại hình), `Aroma` (Mùi hương), `Palate` (Cảm giác miệng), `Taste` (Hương vị).
- **Nhãn đầu ra cho từng khía cạnh:** `R1` (Review 1 tốt hơn), `R2` (Review 2 tốt hơn), `SAME` (ngang nhau), hoặc `MISSING` (không đủ thông tin để so sánh).
- **Dữ liệu & Chia tập (tách hoàn toàn theo người dùng để tránh rò rỉ):**
  - **Train:** `3,320` cặp (`13,280` slots).
  - **Validation:** `420` cặp (`42` người dùng × `10` cặp; dùng để chọn checkpoint tốt nhất).
  - **Test:** `410` cặp (`41` người dùng × `10` cặp; `1,062` nhãn chuẩn khác `MISSING`).
- **Mô hình Student & Thước đo:** Huấn luyện mô hình nhỏ `Qwen3-1.7B` (QLoRA) trên **cùng ngân sách dữ liệu cố định (`3,320` cặp/epoch)** cho mọi chiến thuật để đảm bảo so sánh công bằng. Thước đo chính là **Macro-Class F1** trên 3 lớp `R1 / R2 / SAME`, báo cáo kèm **Micro F1** và F1 từng khía cạnh.

---

## 2. Tổng hợp Dữ liệu Teacher

Dữ liệu Teacher chỉ được sinh **offline trên tập Train (`3,320` cặp)** nhằm trích xuất các câu bằng chứng ngắn từ 2 review để dạy Student học sâu hơn.

### 2.1. Các bộ dữ liệu Teacher sử dụng trong báo cáo

| Bộ dữ liệu Teacher | Nguồn & Cách xây dựng | Tỉ lệ đạt chuẩn (Pass) | Mô tả chi tiết & Vai trò |
|---|---|---:|---|
| **Dữ liệu Bằng chứng Teacher GPT** *(Nguồn chính)* | Sinh bằng mô hình GPT theo quy trình 2 vòng: (1) trích xuất bằng chứng cho 4 khía cạnh; (2) rà soát và sửa lại các mẫu chưa đạt. | **`3,312 / 3,320`** (`99.8%`) | Trích dẫn các cụm từ/câu ngắn nguyên văn từ Review 1 & Review 2 giải thích cho từng khía cạnh. Độ phủ gần như tuyệt đối và ngữ nghĩa sạch nhất — dùng làm nguồn chính cho cả 4 chiến thuật. |
| **Dữ liệu Bằng chứng Teacher Qwen 8B** *(Nguồn mở đối chứng)* | Sinh bằng mô hình mã nguồn mở `Qwen3-8B` (1 lượt sinh + bộ lọc kiểm định tự động). | **`1,802 / 3,320`** (`54.3%`) | Đóng vai trò mốc đối chứng giữa Teacher mã nguồn mở và Teacher thương mại (GPT). Không có vòng rà soát sửa lỗi nên tỉ lệ bị loại cao hơn, dùng để đo trực tiếp tác động của chất lượng dữ liệu Teacher. |
| **Dữ liệu Định vị câu Bằng chứng** *(Span Alignment)* | Tự động tìm khớp chính xác (kèm chuẩn hóa dấu câu) từng cụm bằng chứng của Teacher GPT ngược lại văn bản Review 1 & Review 2 gốc để xác định tọa độ bắt đầu – kết thúc. | **`3,320 / 3,320`** (`0` đoạn lỗi khớp, `~34,000` đoạn) | Đánh dấu trực tiếp các từ/đoạn chữ quan trọng ngay trong 2 bài review gốc và tách riêng theo 4 khía cạnh (`Appearance / Aroma / Palate / Taste`). Làm nhãn mục tiêu cho chiến thuật **Token Localization** giúp mô hình học cách chỉ ra đúng câu mô tả khía cạnh thay vì chỉ sinh lại văn bản. |

### 2.2. Giải thích tiêu chí "Đạt chuẩn (Pass)"
Một mẫu bằng chứng của Teacher chỉ được tính là **Pass** khi vượt qua đồng thời 3 kiểm định tự động:
1. **Đúng nguyên văn (Grounded):** Mọi cụm từ trích xuất phải thực sự xuất hiện trong văn bản Review 1 hoặc Review 2, loại bỏ hoàn toàn tình trạng mô hình tự suy diễn hoặc bịa chi tiết.
2. **Đúng cấu trúc & Ngắn gọn:** Đầy đủ đúng 4 khía cạnh theo định dạng quy định và ngắn gọn (không chép lại cả bài review dài).
3. **Không làm lộ nhãn đáp án:** Bằng chứng chỉ mô tả thông tin của từng review độc lập, tuyệt đối không chứa từ khóa tiết lộ nhãn kết quả (`R1 / R2 / SAME`).

---

## 3. Cơ chế hoạt động của 4 Chiến thuật Distillation

### 3.1. Distillation cơ bản (Evidence Distillation)
- **Luồng hoạt động:**
  1. *Offline:* Teacher trích dẫn bằng chứng ngắn cho 4 khía cạnh trên tập Train.
  2. *Train:* Student chỉ nhận đầu vào là `(Review 1, Review 2)` và học đồng thời dự đoán 4 nhãn chuẩn cùng bằng chứng ngắn của Teacher (theo 2 cách tổ chức: sinh nối tiếp `[4 Nhãn → Bằng chứng]` trong một chuỗi, hoặc tách thành 2 tác vụ song song trong cùng chu kỳ huấn luyện).
  3. *Test:* Student chỉ đọc `(Review 1, Review 2)`, sinh thẳng 4 nhãn rồi dừng — không gọi Teacher và không cần sinh văn bản giải thích.
- **Ưu / Nhược:** Đơn giản nhất, suy luận gọn nhẹ và đạt đỉnh đơn mô hình cao nhất (`0.6995` Macro F1). Hạn chế là quyết định nhãn không trực tiếp đọc nội dung bằng chứng được sinh ra.

### 3.2. Evidence–Label Bridge
- **Luồng hoạt động:**
  1. *Train:* Huấn luyện đồng thời **3 luồng song song** trên cùng một Student dùng chung trọng số:
     - *Luồng 1 (Chính):* `(Review 1, Review 2) → 4 Nhãn chuẩn`.
     - *Luồng 2 (Phụ):* `(Review 1, Review 2) → Bằng chứng Teacher`.
     - *Luồng 3 (Bridge — Cầu nối):* `(Review 1, Review 2 + Bằng chứng Teacher) → 4 Nhãn chuẩn`, dùng tỷ trọng nhỏ để ép Student học cách suy luận từ bằng chứng sang nhãn mà không lệ thuộc đường tắt.
  2. *Test:* Bỏ hoàn toàn bằng chứng Teacher, chỉ đưa `(Review 1, Review 2)` vào Student.
- **Ưu / Nhược:** Đạt điểm trung bình họ cao nhất (`0.6920`), ổn định và mạnh nhất ở lớp khó `SAME` (`0.6660`). Hạn chế là có độ lệch giữa Train (được nhìn sẵn bằng chứng Teacher) và Test (không có), nên rất nhạy nếu tăng quá mạnh tỷ trọng luồng Bridge.

### 3.3. Token Localization
- **Luồng hoạt động:**
  1. *Offline:* Đối chiếu câu bằng chứng của Teacher GPT về vị trí từng token trong 2 review (tách 4 kênh cho 4 khía cạnh).
  2. *Train:* Từ biểu diễn ẩn của Student trên `(Review 1, Review 2)`, kiến trúc rẽ làm **2 nhánh song song**:
     - *Nhánh 1 (Chính):* Dự đoán 4 nhãn so sánh.
     - *Nhánh 2 (Localization):* Chấm điểm từng từ/câu trong 2 review xem vị trí nào mô tả từng khía cạnh, đối chiếu với nhãn vị trí chuẩn từ Teacher để kéo sự chú ý của mô hình vào đúng câu chứa thông tin.
  3. *Test:* **Tháo bỏ hoàn toàn nhánh phụ Localization**, chỉ giữ lại nhánh dự đoán nhãn chính.
- **Ưu / Nhược:** Không làm tăng tốc độ hay bộ nhớ lúc suy luận (`0%` chi phí thêm lúc Test), có độ lệch chuẩn thấp nhất trong cả 4 chiến thuật (`std = 0.0027`). Tuy nhiên tác dụng thiên về ổn định biểu diễn nên chưa vượt mốc đỉnh của Distillation cơ bản.

### 3.4. Retrieval Few-Shot (RAG)
- **Luồng hoạt động:**
  1. *Offline:* Chuyển toàn bộ `3,320` cặp Train thành kho vector ngữ nghĩa bằng bộ mã hóa embedding (kho tìm kiếm tuyệt đối không chứa Validation hay Test).
  2. *Train:* Với mỗi cặp review đang học, truy xuất các cặp tương tự nhất trong kho Train (loại chính cặp đang xét), ghép các cặp mẫu kèm nhãn đúng vào đầu prompt làm ví dụ tham chiếu; chỉ tính sai số (loss) trên phần dự đoán của cặp mục tiêu.
  3. *Test:* Tiếp tục truy xuất các cặp ví dụ tương tự từ kho Train ghép vào đầu prompt trước khi Student dự đoán 4 nhãn.
- **Ưu / Nhược:** Hỗ trợ tốt ở một số khía cạnh khó như `Taste` (`0.6986`) và giữ điểm Validation/Test sát nhau. Đánh đổi là prompt đầu vào dài gần gấp đôi, tốn thêm bộ nhớ GPU và thời gian chạy cả lúc Train lẫn Test.

---

## 4. Tổng hợp Kết quả Thực nghiệm (Cùng ngân sách `3,320` cặp/epoch)

### 4.1. Bảng tóm tắt theo từng Chiến thuật (Tập Test — `410` cặp)

| Phương pháp / Chiến thuật | Nguồn Teacher | Val Macro | **Test Macro** | **Test Micro** | App | Aro | Pal | Tas | **Test Mean ± Std (n)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline (`T5-large + LoRA`, không Distill)** | Không | 0.6554 | **0.6363** | 0.6298 | — | — | — | — | — |
| **Student `Qwen3-1.7B` (Chỉ học nhãn, không Distill)** | Không | 0.6914 | **0.6702** | 0.6645 | 0.6987 | 0.6923 | 0.6019 | 0.6644 | `0.6597 ± 0.0091` (`n=3`) |
| **Distillation cơ bản (Teacher Qwen 8B)** | Qwen 8B | 0.6933 | **0.6911** | 0.6860 | 0.7007 | 0.7404 | 0.5985 | 0.6954 | `0.6798 ± 0.0109` (`n=7`) |
| **Distillation cơ bản (Teacher GPT)** | GPT | 0.6873 | **0.6995** | **0.6927** | **0.7285** | 0.7314 | **0.6838** | 0.6661 | `0.6895 ± 0.0064` (`n=12`) |
| **Evidence–Label Bridge** | GPT | 0.6830 | **0.6957** | **0.6910** | 0.6910 | 0.7299 | 0.6561 | 0.6953 | **`0.6920 ± 0.0032`** (`n=3`) |
| **Token Localization** | GPT | 0.6890 | **0.6929** | 0.6872 | 0.6907 | 0.7306 | 0.6516 | 0.6877 | `0.6884 ± 0.0027` (`n=5`) |
| **Retrieval Few-Shot (RAG)** | GPT | 0.6804 | **0.6897** | 0.6853 | 0.6911 | 0.7085 | 0.6355 | **0.6986** | `0.6773 ± 0.0093` (`n=6`) |

*Ghi chú: Hai dòng **Distillation cơ bản** áp dụng cùng chiến thuật nhưng chạy trên 2 nguồn dữ liệu Teacher khác nhau (**Qwen 8B** vs **GPT**) nhằm cho thấy rõ tác động của chất lượng dữ liệu Teacher (`+0.97 pts` trung bình và độ lệch chuẩn giảm gần một nửa).*

---

### 4.2. Bảng chi tiết từng lần chạy theo 4 chiến thuật

#### A. Distillation cơ bản — Teacher GPT (`n = 12` lần chạy)

| # | Biến thể chính | Val Macro | Test Macro | Test Micro | App | Aro | Pal | Tas | R1 | R2 | SAME |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Label-First + Cân bằng loss + Sym-TTA | 0.6873 | **0.6995** | **0.6927** | 0.7285 | 0.7314 | **0.6838** | 0.6661 | 0.7256 | 0.7192 | 0.6538 |
| 2 | Label-First + Model Soup + Sym-TTA | 0.6872 | **0.6977** | **0.6924** | 0.7000 | 0.7261 | 0.6452 | **0.7026** | 0.7389 | 0.6940 | 0.6603 |
| 3 | Label-First cơ bản | 0.6889 | 0.6965 | 0.6919 | 0.7087 | 0.7217 | 0.6711 | 0.6843 | — | — | — |
| 4 | Multi-task (Nhãn + Bằng chứng) | 0.6975 | 0.6931 | 0.6864 | 0.6858 | 0.7364 | 0.6456 | 0.6915 | — | — | — |
| 5 | Label-First chuẩn + Sym-TTA | 0.6887 | 0.6925 | 0.6871 | 0.7220 | 0.7111 | 0.6655 | 0.6722 | 0.7034 | 0.7115 | **0.6625** |
| 6 | Label-First + Swap + Model Soup (Mention Gating) | 0.6975 | 0.6895 | 0.6839 | 0.6994 | 0.7240 | 0.6565 | 0.6727 | 0.7354 | 0.6981 | 0.6351 |
| 7 | Label-First + Swap + Model Soup (bản mở rộng) | 0.6946 | 0.6886 | 0.6838 | 0.7170 | 0.7356 | 0.6497 | 0.6564 | 0.7158 | 0.7020 | 0.6479 |
| 8 | Label-First + Ràng buộc thứ tự (Ordinal) | 0.6891 | 0.6864 | 0.6800 | 0.7089 | 0.7149 | 0.6209 | 0.6840 | 0.7214 | 0.6965 | 0.6413 |
| 9 | Multi-task + Ràng buộc thứ tự (Ordinal) | 0.6882 | 0.6843 | 0.6792 | 0.6762 | **0.7515** | 0.6291 | 0.6710 | 0.7175 | 0.6910 | 0.6443 |
| 10 | Label-First đối chứng khớp cấu hình Qwen 8B | 0.6928 | 0.6835 | 0.6779 | 0.6727 | 0.7303 | 0.6334 | 0.6840 | — | — | — |
| 11 | Multi-task cơ bản (tỉ lệ bằng chứng nhỏ hơn) | 0.6941 | 0.6827 | 0.6772 | 0.6891 | 0.7141 | 0.6402 | 0.6764 | — | — | — |
| 12 | Label-First (giảm mạnh phần bằng chứng) | **0.6986** | 0.6796 | 0.6738 | 0.7038 | 0.7127 | 0.6342 | 0.6628 | 0.7031 | 0.7005 | 0.6353 |

#### B. Distillation cơ bản — Teacher Qwen 8B (`n = 7` lần chạy)

| # | Biến thể chính | Val Macro | Test Macro | Test Micro | App | Aro | Pal | Tas |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Multi-task cơ bản (lần 2) | **0.6933** | **0.6911** | **0.6860** | 0.7007 | 0.7404 | 0.5985 | 0.6954 |
| 2 | Label-First cơ bản (lần 1) | — | 0.6882 | 0.6823 | — | — | — | — |
| 3 | Multi-task (tăng lượng bằng chứng) | 0.6737 | 0.6851 | 0.6785 | 0.6719 | 0.7286 | 0.6474 | 0.6848 |
| 4 | Multi-task cơ bản (lần 1) | — | 0.6837 | 0.6770 | — | — | — | — |
| 5 | Label-First cơ bản (lần 2) | — | 0.6779 | 0.6714 | — | — | — | — |
| 6 | Multi-task đối chứng khớp cấu hình GPT | 0.6785 | 0.6730 | 0.6664 | 0.6974 | 0.7090 | 0.6223 | 0.6564 |
| 7 | Label-First đối chứng khớp cấu hình GPT | 0.6815 | 0.6593 | 0.6510 | 0.6493 | 0.7308 | 0.5958 | 0.6496 |

#### C. Evidence–Label Bridge — Teacher GPT (`n = 3` + 1 thử nghiệm Self-Bridge)

| # | Biến thể chính | Val Macro | Test Macro | Test Micro | App | Aro | Pal | Tas | R1 | R2 | SAME |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Bridge tỷ trọng chuẩn (vừa phải) | 0.6830 | **0.6957** | **0.6910** | 0.6910 | 0.7299 | 0.6561 | **0.6953** | 0.7240 | 0.6971 | **0.6660** |
| 2 | Bridge tăng gấp đôi số mẫu & trọng số | **0.6996** | 0.6906 | 0.6850 | 0.7082 | 0.7197 | 0.6607 | 0.6713 | 0.7250 | 0.7025 | 0.6443 |
| 3 | Bridge tăng nhẹ trọng số + kết hợp Localization | 0.6913 | 0.6897 | 0.6838 | 0.6980 | 0.7314 | 0.6385 | 0.6817 | 0.7253 | 0.7067 | 0.6372 |
| — | *Thử nghiệm Self-Bridge (Student tự sinh bằng chứng)* | 0.6940 | 0.6863 | 0.6795 | 0.7047 | 0.7270 | 0.6210 | 0.6770 | 0.7273 | 0.6974 | 0.6343 |

#### D. Token Localization — Teacher GPT (`n = 5` kèm bằng chứng + `3` bản chỉ nhãn & đối chứng)

| # | Biến thể chính | Val Macro | Test Macro | Test Micro | App | Aro | Pal | Tas | R1 | R2 | SAME |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Localization 4 kênh tách riêng theo khía cạnh | 0.6890 | **0.6929** | **0.6872** | 0.6907 | 0.7306 | 0.6516 | **0.6877** | 0.7295 | 0.7085 | 0.6407 |
| 2 | Localization 4 kênh + Swap + Model Soup | **0.6955** | 0.6883 | 0.6825 | 0.6868 | **0.7447** | **0.6612** | 0.6638 | 0.7223 | 0.6981 | 0.6445 |
| 3 | Localization 1 kênh gộp (seed 2) | 0.6801 | 0.6882 | 0.6845 | **0.7246** | 0.7289 | 0.6074 | 0.6728 | 0.7226 | 0.6881 | **0.6538** |
| 4 | Localization 1 kênh gộp (seed 1) | 0.6829 | 0.6866 | 0.6798 | 0.7055 | 0.7348 | 0.6499 | 0.6587 | 0.7156 | 0.7077 | 0.6366 |
| 5 | Localization 4 kênh + Ràng buộc thứ tự | 0.6793 | 0.6862 | 0.6780 | 0.7092 | 0.7258 | 0.6252 | 0.6740 | 0.7227 | 0.7118 | 0.6240 |
| — | *Chỉ học nhãn + Localization (không sinh bằng chứng, TB 3 lần)* | 0.6759 | 0.6713 | 0.6653 | 0.6789 | 0.7054 | 0.6109 | 0.6695 | 0.7075 | 0.6956 | 0.6108 |
| — | *Đối chứng chỉ học nhãn (không Localization, TB 3 lần)* | 0.6832 | 0.6597 | 0.6533 | 0.6788 | 0.7040 | 0.5962 | 0.6445 | 0.6930 | 0.6796 | 0.6065 |

#### E. Retrieval Few-Shot / RAG — Teacher GPT (`n = 6` lần chạy)

| # | Biến thể chính | Val Macro | Test Macro | Test Micro | App | Aro | Pal | Tas | R1 | R2 | SAME |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | RAG 2 ví dụ mẫu (Multi-task, đủ bằng chứng) | 0.6804 | **0.6897** | **0.6853** | 0.6911 | 0.7085 | **0.6355** | **0.6986** | — | — | — |
| 2 | Compact RAG (nén ngắn ví dụ) + Model Soup | 0.6830 | 0.6842 | 0.6794 | **0.7080** | 0.7183 | 0.6306 | 0.6707 | 0.7196 | 0.6795 | **0.6535** |
| 3 | RAG 2 ví dụ mẫu (tỉ lệ bằng chứng ít hơn) | 0.6799 | 0.6788 | 0.6757 | 0.6638 | 0.7116 | 0.6209 | 0.6921 | — | — | — |
| 4 | RAG 1 ví dụ mẫu | **0.6911** | 0.6771 | 0.6716 | 0.7074 | 0.6809 | 0.5981 | 0.6885 | — | — | — |
| 5 | RAG 2 ví dụ + Kết hợp Localization 4 kênh | 0.6624 | 0.6700 | 0.6651 | 0.6633 | 0.7078 | 0.6276 | 0.6670 | 0.6843 | 0.7030 | 0.6226 |
| 6 | Compact RAG 1 ví dụ rút gọn | 0.6541 | 0.6641 | 0.6580 | 0.6685 | **0.7257** | 0.5860 | 0.6592 | 0.7028 | 0.6632 | 0.6263 |

---

## 5. Đối chiếu với Frontier LLMs Zero-shot (Tập Validation — `420` cặp)

Hai mô hình Frontier LLM mạnh được chạy đánh giá trực tiếp ở chế độ **Zero-shot (Thinking High)** trên toàn bộ tập Validation (`420` cặp, `1,680` slots, `0` lỗi định dạng):

| Mô hình | Thiết lập | **Val Macro F1** | **Val Micro F1** | R1 F1 | R2 F1 | SAME F1 | App | Aro | Pal | Tas |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gemini Neon (High)** | Zero-shot LLM | **0.6036** | 0.6009 | 0.6597 | 0.6620 | 0.4892 | 0.6268 | 0.6572 | 0.5749 | 0.5535 |
| **GPT (High)** | Zero-shot LLM | **0.6142** | 0.6113 | 0.6677 | 0.6676 | 0.5074 | 0.6488 | 0.6711 | 0.5549 | 0.5661 |
| **Baseline (`T5-large + LoRA`)** | Fine-tuned | **0.6554** | 0.6501 | — | — | — | — | — | — | — |
| **Student `1.7B` — Distillation cơ bản** | Distilled | **0.6873** | — | — | — | — | — | — | — | — |
| **Student `1.7B` — Token Localization** | Distilled | **0.6890** | — | — | — | — | — | — | — | — |
| **Student `1.7B` — Evidence–Label Bridge** | Distilled | **0.6996** | — | — | — | — | — | — | — | — |

- Student `1.7B` sau distillation vượt **GPT High** từ **`+7.3` đến `+8.5` điểm** và vượt **Gemini Neon High** từ **`+8.4` đến `+9.6` điểm** Val Macro F1.
- Cả hai mô hình zero-shot đều yếu nhất ở lớp `SAME` (`0.489–0.507`) và hai khía cạnh `Palate / Taste` (`0.554–0.575`) do chưa được hiệu chỉnh theo phân phối đặc thù của bài toán.

---

## 6. Các Kỹ thuật Bổ trợ — Cơ chế & Tác động Thực tế

| Kỹ thuật bổ trợ | Vấn đề gặp phải | Cách xử lý | Tác động thực tế trên các runs đã chạy |
|---|---|---|---|
| **Suy luận đối xứng 2 chiều (Symmetric TTA)** | Cùng một cặp review nhưng đảo vị trí đầu vào lúc đánh giá đôi khi cho hai dự đoán mâu thuẫn. | Chạy mô hình cả hai chiều `(R1, R2)` và `(R2, R1)`, quy đổi xác suất về cùng chiều rồi lấy trung bình. | **Mạnh & rõ rệt nhất:** cải thiện ở **6/6 lần chạy (`100%`)**, tăng **`+0.17` → `+3.28` điểm** Test Macro F1 (trung bình **`+1.64` điểm**); kéo mô hình đỉnh lên **`0.6995`**. |
| **Lật đối xứng dữ liệu (50/50 Swap)** | Mô hình dễ thiên lệch theo thứ tự đứng trước/sau của 2 review (`R1` vs `R2`). | Khi huấn luyện, đảo ngẫu nhiên `(Review 1, Review 2)` với xác suất 50% đồng thời đổi nhãn `R1 ↔ R2`. | **Hỗ trợ nền:** giữ điểm Validation ổn định quanh `0.695–0.700`, giữ độ lệch F1 giữa `R1` và `R2` thấp (`~1.8` điểm) và làm bệ đỡ cho bước suy luận 2 chiều. |
| **Trung bình trọng số mô hình (Model Soup)** | Hiệu năng giữa các chu kỳ huấn luyện cuối dao động nhẹ; chọn một điểm dừng đơn lẻ dễ bị nhiễu Validation. | Lấy trung bình trọng số các checkpoint cuối tốt nhất (chọn trên tập Validation), không tăng chi phí suy luận. | **Có chọn lọc, không gây hại:** vượt checkpoint đơn ở **6/12 lần chạy** (`+0.03` → `+0.91` điểm Val, góp phần đạt `0.6977` Test); các lần còn lại tự giữ checkpoint đơn tốt nhất. |
| **Lọc bằng chứng theo khía cạnh (Mention Gating)** | Một số mẫu bằng chứng bị gắn nhãn thiếu thông tin sai hoặc lẫn nội dung ngoài khía cạnh đang xét. | Dùng quy tắc tự động kiểm tra sự xuất hiện từng khía cạnh trong bài review trước khi huấn luyện. | **Làm sạch dữ liệu tốt:** phát hiện & che **`653`** mẫu gắn nhãn thiếu bị sai (`0` lỗi ảo giác), cải thiện nhẹ trên Validation nhưng điểm Test tương đương bản chưa lọc (`0.688–0.696`). |

---

## 7. Các Hướng đã thử chưa hiệu quả & Kết luận tổng quát

### 7.1. Một số hướng nổi bật đã thử nhưng chưa hiệu quả
- **Tăng quá nhiều mẫu hoặc trọng số cho luồng Bridge:** Trong luồng Bridge, mô hình được nhìn sẵn bằng chứng Teacher ở đầu vào để học suy ra nhãn. Khi thử tăng gấp đôi số mẫu Bridge (`512 → 1,024`) hoặc tăng hệ số loss (`0.1 → 0.15–0.5`), điểm Validation có lúc tăng lên `0.6996`, nhưng sang tập Test — nơi không có sẵn bằng chứng Teacher — điểm lại giảm ngược (**`-0.5` đến `-1.0` điểm F1**) do mô hình ỷ lại vào "đường tắt" đọc bằng chứng sẵn thay vì tự rút thông tin từ 2 review thô.
- **Để Student nhỏ tự sinh bằng chứng rồi tự phân loại (Self-Bridge / sinh bằng chứng trước lúc Test):** Student `1.7B` tự viết bằng chứng còn sai sót, làm lỗi lan truyền sang bước phân loại nhãn và kéo dài đáng kể thời gian suy luận.
- **Tách 4 khía cạnh thành 4 truy vấn độc lập:** Làm mô hình mất bối cảnh liên hệ giữa 4 khía cạnh trong cùng cặp review, khiến hiệu năng giảm mạnh xuống `0.5725`.
- **Sắp xếp dữ liệu theo độ khó đơn lẻ (Curriculum):** Huấn luyện tăng dần độ khó mà không kết hợp cơ chế hỗ trợ khác cho kết quả thấp hơn cách trộn dữ liệu ngẫu nhiên tiêu chuẩn (`0.6722`).

### 7.2. Kết luận tổng quát
1. **Hiệu quả rõ rệt của Distillation trên mô hình nhỏ:** Distillation giúp `Qwen3-1.7B` vượt Baseline truyền thống (`T5-large`) từ **`+5.3` đến `+6.3` điểm** Macro F1, vượt chính mô hình `1.7B` chỉ học nhãn từ **`+1.8` đến `+3.2` điểm** trung bình, và vượt xa hai Frontier LLM chạy zero-shot (**GPT**, **Gemini**) tới **`+7.3` → `+9.6` điểm** trên tập Validation.
2. **Chất lượng dữ liệu Teacher đóng vai trò then chốt:** Nâng chất lượng nguồn bằng chứng từ Teacher `Qwen 8B` (`54.3%` đạt chuẩn) lên Teacher `GPT` (`99.8%` đạt chuẩn) mang lại mức cải thiện rõ ràng và ổn định hơn mọi thay đổi kiến trúc phức tạp.
3. **Bốn chiến thuật hội tụ gần nhau trên dữ liệu sạch:** Khi dùng cùng nguồn Teacher GPT sạch, cả 4 chiến thuật đều nằm trong dải **`0.690–0.700` Test Macro F1**. Tùy mục tiêu thực tế: **Distillation cơ bản** cho đỉnh đơn mô hình cao nhất (`0.6995`) và gọn nhẹ nhất; **Bridge** cho điểm trung bình cao nhất (`0.6920`); **Token Localization** ổn định nhất (`std = 0.0027`, không tăng chi phí suy luận); còn **RAG** tốn thêm bộ nhớ và thời gian truy xuất mà chưa vượt các hướng nhẹ hơn.
