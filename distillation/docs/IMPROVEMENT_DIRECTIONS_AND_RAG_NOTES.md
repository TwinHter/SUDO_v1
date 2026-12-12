# Ghi chú Hướng Cải thiện Chung & RAG cho SUDO (Cập nhật 23/11/2026)

> **Mục đích:** Tài liệu tra cứu ngắn gọn, dễ đọc để bám sát các hướng cải thiện đã kiểm chứng (tổng hợp từ thực nghiệm 23/11, kiểm toán mã nguồn, phản biện 2 bản Gemini Deep Research và nghiên cứu paper RAG 2020–2025) và dễ bổ sung thêm context ở các phiên sau.

---

## 0. Nguyên tắc cứng của dự án (Không phá vỡ)

1. **Dữ liệu cấm:** **TUYỆT ĐỐI KHÔNG dùng `beer-com-sentences_train.csv` hoặc `beer-com-sentences_test.csv`** cho train, lọc span, pooling hay tuning; **KHÔNG dùng các cột điểm số `Rate` (`appearanceRate_1`, ...)** kể cả làm nhãn phụ lúc train. Mọi cải tiến chỉ dùng **Gold train pairs (`3,320` cặp) + Teacher `GPT0611` + văn bản review gốc**.
2. **Chống data leak lên Test:** Mọi quyết định chọn kiến trúc, hyperparameters, ngưỡng hậu xử lý và trọng số ensemble **chỉ thực hiện trên Validation (`420` cặp / `42` reviewers)** hoặc **Train OOF-CV (`332` reviewers)**. Tập **Test (`410` cặp / `41` reviewers)** khóa kín làm holdout cuối cùng, chỉ mở đúng 1 lần khi chốt mô hình *(lưu ý: do các đợt trước đã từng nhìn Test nên mọi báo cáo cuối phải ghi nhận rõ điều này và lấy cải thiện nhất quán trên Val đa seed / Train OOF-CV làm thước đo chính)*.
3. **Suy luận chuẩn:** Đầu vào Val/Test luôn là **từng cặp độc lập `(Review 1, Review 2)`**, reviews-only (không ratings, không reviewer ID, không Teacher evidence, không transitivity chéo giữa các cặp lúc test).
4. **Ràng buộc phần cứng:** `Qwen/Qwen3-1.7B` NF4 4-bit QLoRA, native **FP16** trên **Kaggle 2× Tesla T4 (16 GB VRAM/GPU)**, mục tiêu `<= 3–4h`/run.

### Mốc tham chiếu nhanh trên Validation (`420` cặp / `42` reviewers, `GPT0611`, Seed `42`)
- **Đỉnh đơn lẻ trên Val:** `V3.1 Rationale k1660` (`0.6975`) · `V3.3 4-ch` (`0.6890`, đỉnh e2) · `V3.1 LF k900` (`0.6889`) · `V9.1_Ord B2` (`0.6886`) · `V3.4 RAG-2` (`0.6804`) · `V9 B2` (`0.6720`) · `V3.5 RAG+4ch` (`0.6624`, `29` flips) · `V8.1 A1` (`0.6574`).
- **Zero-train 7-model Hard Vote trên Val:** **`0.7017`**, Val Exact **`39.76%`** *(chưa gồm `V3.1 Rationale`/`V3.1 LF`; thắng model tốt nhất bên trong nhóm 7 model là `V3.3 4-ch 0.6890` với `+1.27 pts`, `P = 92.8%` theo 5,000× reviewer-clustered bootstrap, nhưng 95% CI trên 42 reviewers rộng `±1.6 pts`)*.
- **2 dấu hiệu cốt lõi đo trực tiếp trên Val (đã hiệu chỉnh sau kiểm chứng chéo):**
  1. `Val gold_label_ce` (NLL) trên mọi run Track A tăng **`+21%` đến `+40%`** từ Epoch 1–2 (`0.18–0.20`) sang Epoch 3 (`0.23–0.28`): ở bản thuần sinh văn bản (`V3.1 Rationale/LF`), Val F1 vẫn tăng tới Epoch 3 nên đây là **mất hiệu chuẩn (overconfidence)**; còn ở các bản đa nhánh/head phụ (`V3.3 4-ch`, `V3.1_Ord`, `V6.1`, `V3.5`) và các bản chạy kéo dài 5 epoch (`V3.2 sv371874073`, `CE` nổ lên `0.3249`), hiện tượng này chuyển thành **suy giảm F1 thật sự sau Epoch 2–3**.
  2. Trên Val, mọi model đều đoán thiếu active: **`R→M FN = 70–99` >> `M→R FP = 30–50`** (nguyên nhân gốc: tỷ lệ review đề cập `palate` trên Val là `60.95%` so với `51.96%` trên Train, làm tỷ lệ cặp active $m_1 m_2$ ở `palate` nhảy từ `27.0%` trên Train lên `37.1%` trên Val).

---

## 1. Các hướng cải thiện CHUNG (Track A & Track B)

### 1.1. Sửa Hyperparameters, chống Overfit Epoch 3 & giảm phương sai
*Vấn đề:* Bộ tham số mặc định cũ chưa từng được sweep trên Val; mỗi review lặp 12–18 lần trong 3 epoch nên mô hình học vẹt nhanh.
- **Điều chuẩn QLoRA (Dettmers et al., NeurIPS 2023; Biderman et al., TMLR 2024):**
  - Tăng `lora_dropout: 0.05 → 0.10`.
  - Tăng `warmup_ratio: 3% → 8–10%` (`100–125` steps trong FP16 DDP).
  - Đặt `max_grad_norm = 0.3` và **clip riêng theo từng nhóm module** (không clip chung LoRA + head + verbalizer làm bóp nhánh yếu như `V8`).
  - Thử `lr = 1e-4` song song `2e-4` trên Track A.
- **Tách LR cho tham số vô hướng (scalar):** Mọi tham số ngưỡng/nhiệt độ/scale nhánh (như `half_gap` $\delta_{0,a}$, `tau`, `scale`) bắt buộc khởi tạo đúng vùng mục tiêu (`~1.15` cho ngưỡng hòa) và tách parameter group riêng (`lr ~ 1e-2, wd = 0`) vì với `lr = 5e-4` qua `1,245` steps, AdamW đi tối đa chỉ `~0.311` (nguyên nhân `V9.1` bị kẹt ở `0.72`).
- **Lưu dày + `Intra-run LoRA Checkpoint Soup / SWA` (Izmailov et al., UAI 2018; Wortsman et al., ICML 2022):** Eval và lưu checkpoint mỗi `0.5` epoch (`e1.5, e2.0, e2.5, e3.0`), lấy trung bình trọng số LoRA các checkpoint cuối **trong cùng một lượt chạy** (lưu ý: không cộng trực tiếp trọng số LoRA giữa các run khác seed nếu không cố định seed khởi tạo ma trận $A, B$) → phẳng cực tiểu, giảm Winner's Curse, **0 chi phí thêm lúc suy luận**.
- **`Label Smoothing` nhẹ ($\epsilon = 0.05$) & `LogitClip` (Wei et al., ICML 2023):** Trên Track A ưu tiên thử `Label Smoothing` ($\epsilon = 0.05$) hoặc giới hạn trên 4 vị trí token đáp án trước vì rẻ và không đổi cấu trúc softmax 151k vocab; trên Track B áp `LogitClip` $\|z\|_2 \le \tau$ trực tiếp tại head 4 lớp (`0` tham số thêm, `0` MB VRAM).

### 1.2. Xử lý nút thắt lớn nhất: Ranh giới `SAME ↔ R1/R2` (`65–73%` tổng lỗi)
*Vấn đề:* `SAME` là lớp active lớn nhất nhưng F1 thấp nhất (`8–11 pts` dưới `R1/R2`). Kiểm toán đồ thị $K_5$ (xem chi tiết tại Mục 6) chứng minh **`98.00%` tam giác active trên Train và `99.15%` trên Val tuân theo mô hình ngưỡng hòa 1 chiều Rao-Kupper ($|s_1 - s_2| < \delta_a$)**; việc `V9.1_Ordinal` thất bại không phải do trục 1D sai mà hoàn toàn do ngưỡng `half_gap` bị kẹt ở `0.72` (khi mở khóa $\delta \approx 1.08\text{–}1.275$ bằng 5-Fold Reviewer OOF-CV trên Val, `cls_only` của `V9.1_Ordinal` nhảy vọt từ **`0.5106` lên `0.6868` (`+17.62 pts`)**, `SAME_F1` tăng **`+45.11 pts`** lên `0.6282`).
- **Track B (`V9 B2` / `V9.1_Ordinal` / `V8.1`) — Ngưỡng hòa 1D Rao-Kupper chuẩn hóa + Mở rộng BTD 2D phần dư bị chặn (Rao & Kupper, 1967; Davidson, 1970):**
  - **Cốt lõi (1D Rao-Kupper):** Khởi tạo ngưỡng hòa $\delta_{0,a} = 1.15$ với parameter group riêng (`lr = 1e-2, wd = 0`).
  - **Mở rộng 2D BTD an toàn (Bounded-Residual Tie Width):** Thay vì để $\eta_a(x)$ tự do dễ overfit trên 42 reviewers, biểu diễn độ rộng vùng hòa phụ thuộc ngữ cảnh quanh điểm neo Rao-Kupper:
    $$\delta_a(x) = \delta_{0,a} + \alpha \tanh(w_a^\top h_a) \quad (\alpha \approx 0.35)$$
    giúp vừa giữ cấu trúc thứ tự 1D (`98–99%` dữ liệu), vừa cho phép nới rộng vùng `SAME` ở các cặp mơ hồ/bất định cao. Hoàn toàn tương thích đối xứng ($s_a \to -s_a$, $\delta_a(x)$ bất biến khi đảo cặp).
- **Track A (`V3.1` / `V3.3`):** Không gắn head phụ rồi bỏ lúc test (gây tranh gradient với LM head như `V3.3_Ordinal`); tinh chỉnh trực tiếp trên 4 token đáp án. *(Chỉ riêng `V3.1 Label-First` mới cân nhắc chỉnh `evidence_weight` vì chỉ `LF` ghép nhãn + evidence chung 1 chuỗi.)*

### 1.3. Triệt tiêu thiên lệch vị trí `R1 > R2` & lỗi đảo cực (`Flips`)
*Vấn đề:* Attention nhân quả từ trái sang phải khiến `R1` vượt `R2` từ `+1` đến `+4 pts` và sinh `11–19` flips trên Val (`29` ở `V3.5`).
- **Suy luận đối xứng — `Symmetric TTA` bằng trung bình Logit (`TTA-Geo`) (`0` giờ train — Wang et al., ACL 2024; Qin et al., NAACL 2024):**
  - Chạy cả `(R1, R2)` và `(R2, R1)`, đảo lại vị trí `R1 ↔ R2` của lượt đảo ($\pi$), rồi gộp theo **trung bình logit / log-prob**:
    $$z_{\text{sym}}(R_1, R_2) = \frac{1}{2}\Big(z(R_1, R_2) + \pi\big(z(R_2, R_1)\big)\Big)$$
  - *Lý do ưu việt:* Khi lượt thuận nghiêng `R1` và lượt đảo nghiêng `R2`, trung bình logit tự đẩy `SAME` lên thắng (còn trung bình xác suất tuyến tính vẫn để `R1/R2` thắng).
- **Huấn luyện đối xứng — `Swap Augmentation 50/50` (`0%` tăng compute — Li et al., ICLR 2024):**
  - Mỗi epoch đảo ngẫu nhiên `(R1, R2) ↔ (R2, R1)` ở 50% mẫu, **đảo đồng bộ nhãn `R1 ↔ R2`, span/evidence (`V3.3`/`V8`), và cache Reader (`V9`)**, giữ nguyên mốc `1,245` updates.

### 1.4. Khớp mục tiêu 3-class Macro-F1 & ranh giới `MISSING`
*Vấn đề:* 4-class CE coi 4 lớp ngang nhau, còn evaluator loại `MISSING/MISSING` và phạt `Real → MISSING` (FN) nặng gần gấp đôi `MISSING → Real` (FP).
- **Hậu xử lý có kiểm soát OOF (`0` giờ train) — 1-DOF Temperature Scaling + Bayes Plug-in (Guo et al., ICML 2017; Narasimhan et al., ICML 2015):**
  - Fit **1 tham số nhiệt độ $T > 0$** tối thiểu hóa NLL, sau đó lặp điểm bất động giải $(F_c^*, \pi_c, q_c)$ và áp công thức đóng:
    $$U(c \mid x) = \frac{2 p_c(x) - F_c^*}{\pi_c + q_c}, \quad \text{chọn } c \text{ thay vì MISSING khi } p_c(x) > \frac{F_c^*}{2} \approx 0.33\text{–}0.37$$
  - *Quy tắc bắt buộc:* Luôn đánh giá và báo cáo bằng **5-Fold Reviewer-Grouped Out-of-Fold CV trên Val** (hoặc lấy prior từ Train OOF), tuyệt đối không báo cáo số fit in-sample trên Val vì $(F_c^*, \pi_c, q_c)$ vẫn phụ thuộc phân phối mẫu.
- **Lúc huấn luyện:**
  - *Track B:* giữ tách 2 bước `Presence × Polarity`, nhưng **chuẩn hóa đồng bậc scale logit** (`log_softmax` có hệ số scale học được) để nhánh classifier không đè chết `verbalizer`; đồng thời lưu ý **bẫy co tích số xác suất** ($m_1 \cdot m_2 < 0.5$ khi $m_1 = m_2 = 0.68$, làm tăng vọt lỗi `R→M FN` ở `V8.1_A1`) và giám sát nhánh presence bằng **nhãn mention cấp review $m_{i,a} \in \{0,1\}$ suy từ Gold $K_5$** thay vì nhãn `NONE` nhiễu của Teacher.

### 1.5. Xử lý nhiễu `Palate` & cắt cụt `Taste` (Thuần `GPT0611` + Gold $K_5$)
- **Lọc nhiễu `GPT0611` ở cấp từng review bằng đồ thị Gold $K_5$ (`Side-Level Gold-K5 Mention Gating` — Đột phá mới, xem Mục 6.2):**
  - Suy ra chính xác nhãn đề cập cấp review $m_{i,a} \in \{0, 1\}$ cho toàn bộ `1,660` review $\times 4$ khía cạnh trên tập Train từ đồ thị $K_5$ của `3,320` cặp Gold (`khớp 99.98%`).
  - Dùng $m_{i,a}$ cắt bỏ **`490` span Teacher bịa trên các review không đề cập ($m_{i,a}=0$)** trong tập `K=1660` (riêng `palate` chiếm **`277/490 = 56.5%`**!) và che (mask) **`653` nhãn `NONE` sai của Teacher trên các review có đề cập ($m_{i,a}=1$)** (trong đó có `417` ca nằm ở các cặp `MISSING` chỉ 1 bên vắng mặt mà pair-level gating cũ không thể phát hiện).
- **Mở rộng span `Taste` sang trọn câu gốc (Sentence MIL dùng chính văn bản review gốc):** vá việc Teacher cắt cụt ở trần 12 từ mà không dùng thêm dữ liệu nhãn câu ngoài.
- **Cải tiến riêng cho Track B:**
  - Trên `V9 B2`: kết hợp bộ lọc $m_{i,a}$ cấp review ở trên với test A/B `KD_VALIDITY_POLICY="non_none_only"` (có sẵn trong [build_evidence_classifier_notebooks.py](file:///Users/henry/Documents/hehe/NLP-Group/SUDO/distillation/experiments/resources/build_evidence_classifier_notebooks.py#L39)).
  - **Cross-Aspect Interaction Block:** thêm 1 lớp self-attention nhẹ (`<50K` params) trên 4 vector query `[B, 4, D]` trước khi phân loại để vá điểm mù đoán độc lập 4 khía cạnh của Track B.

### 1.6. Kỷ luật đánh giá đa Seed & Thu hoạch Ensemble
- **Cross-Family Soft Ensemble (`Track A + Track B`):** trung bình xác suất mềm sau Symmetric TTA.
- **Lưu ý chi phí tính toán thực tế trên Kaggle:**
  - *OOF Ensemble Self-Distillation* đòi hỏi train $K$ fold $\times$ mỗi họ mô hình (~`24h` GPU trước bước chưng cất `<3h`), còn *4-Fold Train OOF-CV* tốn ~`12h`/cấu hình (nặng so với quota ~`30h/tuần` của Kaggle).
  - Do đó, quy trình thực dụng và chặt chẽ nhất là: sàng lọc bằng **Val đa chỉ số + Intra-run LoRA Soup + 1,000× Reviewer-Clustered Bootstrap**, sau đó xác nhận ứng viên đơn lẻ tốt nhất bằng **2–3 seeds độc lập trên Val** trước khi mở khóa **Test đúng 1 lần duy nhất**.

---

## 2. Chẩn đoán & 5 hướng cải thiện RAG cho SUDO (Kèm kết quả kiểm chứng dừng Text-RAG)

### 2.1. Vì sao RAG văn bản (`V3.4` & `V3.5`) không ổn và nên DỪNG?
Số liệu đo trực tiếp trên `420` cặp Validation:
- `V3.4 RAG-2` (`Val 0.6804`) và `V3.5 RAG+4ch` (`Val 0.6624`, `29` flips) đều **thấp hơn 0-shot** (`V3.1 Rationale 0.6975`, `V3.3 4-ch 0.6890`) mà tốn ~`2×` thời gian/VRAM.
- **Kiểm toán trực tiếp trên index Validation:**
  - `V3.4` (BGE cosine): `Demo MISSING% = 23.7%` (lệch hubness), `Presence agree = 72.1%`, nhưng **`ACTIVE polarity agree = 35.43%`** (ngang đoán mò `~34%`!).
  - `V3.5` (BGE + CSLS + Orient): sửa hubness (`MISSING% = 31.9%`) và đẩy `ACTIVE polarity agree = 41.85%`, nhưng **`58%` nhãn active demo vẫn ngược chiều query**, và **`14.3%` (`60/420`) cặp lấy cả 2 demo từ cùng 1 reviewer**.
- **Bằng chứng thực nghiệm chốt hạ (kiểm tra theo gợi ý Oracle Demo của Claude — Min et al., EMNLP 2022):**
  - Khi tách riêng **`559` active slots trên Val mà `V3.5` lấy được ít nhất 1 demo khớp đúng nhãn Gold**, độ chính xác của `V3.5` (`66.37%`) **vẫn thua 0-shot `V3.3 4-ch` (`69.05%`, kém `-2.68%`)**; ở `516` active slots không có demo khớp nhãn, `V3.5` thua `-2.91%` (`62.60%` vs `65.50%`).
  - **Kết luận:** Nhồi văn bản demo làm loãng attention của `Qwen3-1.7B` (`median 1,162` tokens) bất kể nhãn demo đúng hay sai. **Đóng băng toàn bộ hướng train Text-RAG mới (`V3.6`)** để dồn GPU cho 0-shot Track A & Track B.

### 2.2. Năm hướng RAG đã khảo sát (Lưu làm tham chiếu học thuật; chỉ thử mục #1 hoặc #5 ở chế độ 0h Eval-only)

| # | Hướng RAG | Paper nền tảng | Cơ chế & Ghi chú rủi ro trên SUDO |
|---|---|---|---|
| **1** | **$k$NN trong Không gian Ẩn** *(0 token thừa, thử 0h train)* | `kNN-LM` (Khandelwal et al., ICLR 2020); `kNN-Prompt` (Shi et al., EMNLP 2022); `Decoupled kNN` (Liang et al., 2023) | Dùng vector ẩn theo từng khía cạnh $z_a$ của `V9`/`V3.3` lập datastore `6,640` cặp train, nội suy $P = (1-\lambda_a)P_{\text{model}} + \lambda_a P_{\text{kNN}}$. *Lưu ý rủi ro (Claude):* datastore lấy từ tập Train mà model đã học thuộc nên phân phối $P_{\text{kNN}}$ dễ trùng dự đoán của model; phải tune $\lambda_a$ qua Reviewer OOF-CV. |
| **2** | **Task-Trained / Multi-Perspective Pairwise Retriever** | `EPR` (Rubin et al., NAACL 2022); `UDR` (Li et al., ACL 2023); `LLM-R` (Wang et al., EACL 2024); `Multi-Perspective ABSA` (Wang et al., LREC-COLING 2024) | Fine-tune nhẹ `bge-base` theo độ khớp 4 nhãn so sánh. *(Tạm dừng vì ngay cả trên `559` slots có demo khớp nhãn Gold, Text-RAG vẫn thua 0-shot `-2.68%`.)* |
| **3** | **Compressed Evidence-Only Demos** *(Nén 3× bằng `GPT0611`)* | `LLMLingua` (Jiang et al., EMNLP 2023); `LLMLingua-2` (Pan et al., ACL 2024); `RAFT` (Zhang et al., 2024) | Nén mỗi demo Train thành 4 dòng trích dẫn `GPT0611` + 4 nhãn vàng (~`70` tokens/demo). |
| **4** | **Đa dạng & Tương phản ranh giới** | `CEIL` (Ye et al., ICML 2023) | Chặn trùng `profileName` giữa các demo; ghép 1 demo `SAME` + 1 demo `R1/R2`. |
| **5** | **Truy xuất thích ứng + Demo Dropout** | `Adaptive-RAG` (Jeong et al., NAACL 2024); `SeaKR` (Yao et al., 2024/2025); `RAFT` (Zhang et al., 2024); `RA-IT` (Xie et al., COLING 2025) | Chỉ dùng để chẩn đoán Eval-only trên checkpoint `V3.4` đã có sẵn (Exp #4 trong Track 1 Eval Suite). |

---

## 3. Những thứ BẮT BUỘC TRÁNH (Đã hiệu chỉnh)

1. **Dữ liệu & đánh giá:** Không dùng `beer-com-sentences_*.csv`; không dùng các cột điểm số `Rate` (`appearanceRate_1`, ...); không dùng Test để chọn model/hyperparams.
2. **6 bẫy thiết kế phản tác dụng trên quy mô SUDO:**
   - Tối ưu trực tiếp **Soft-F1 / SigmoidF1** trên micro-batch 2 cặp (42% batch thiếu lớp active hoặc thiếu `palate`).
   - **Grid-search đa tham số ngưỡng in-sample** trên 42 Val reviewers mà không qua Reviewer-Grouped OOF-CV.
   - **Đặt tham số ngưỡng vô hướng (`half_gap` $\delta_{0,a}$ của 1D CORAL/Rao-Kupper) chung nhóm `head_lr = 5e-4` khởi tạo thấp (`0.693`)**: làm ngưỡng hòa bị kẹt ở `0.72` thay vì vùng tối ưu `~1.10–1.25` và bóp nghẹt vùng `SAME` *(bản thân mô hình ngưỡng 1D Rao-Kupper KHÔNG sai — khi sửa $\delta$, `cls_only` đạt `0.6868` OOF trên Val)*.
   - **Naive LDAM / Naive Logit Adjustment** theo tần suất lớp $\pi_c$ (phạt nhầm `SAME` vì `SAME` là lớp active lớn nhất).
   - **Focal Loss $\gamma$ cao** (khuếch đại nhiễu ở các ca biên `SAME ↔ R1/R2`).
   - **Dual-pass R-Drop full-vocab** cho Track A (gấp đôi thời gian train lên 6–8h/seed).
3. **3 điểm Gemini nhầm so với codebase thật (đã kiểm tra code và loại bỏ):**
   - **KHÔNG** hạ `rho_a` của `V3.3 4-ch` xuống `0.0117–0.0637` (trong [rationale_localization.py](file:///Users/henry/Documents/hehe/NLP-Group/SUDO/distillation/experiments/resources/rationale_localization.py#L468-L539) loss đã là `p + rho * u`, chênh thật chỉ ~`2×` chứ không phải `>20×`, và hạ `rho` làm lệch ngược thêm).
   - **KHÔNG** sửa `V9 READER_CHECKPOINT_POLICY` sang "privileged val" (Val không có Teacher evidence và `reader_B2` đã tự tăng đơn điệu `0.6185 → 0.6432 → 0.6604` chọn `e3`).
   - **KHÔNG** đặt `λ_lbl = 2–3` cho `V3.1 Rationale` / `V3.3` vì mẫu `[LABEL]` và `[RATIONALE]` vốn đã tách riêng (`0%` evidence trong mẫu `[LABEL]`).

---

## 4. Lộ trình thực thi gọn theo thứ tự ưu tiên (Đã hiệu chỉnh sau tổng hợp Gemini × Claude)

1. **Bước 1 — Eval-only (`0h` train):** Chạy [SUDO_Track1_Eval_Suite.ipynb](file:///Users/henry/Documents/hehe/NLP-Group/SUDO/distillation/experiments/evaluation/SUDO_Track1_Eval_Suite.ipynb) ở chế độ **Val-only (`EVAL_TEST=False`)**: Symmetric TTA trung bình logit + **Sửa ngưỡng 1D Rao-Kupper OOF cho `V9.1_Ordinal`** + **5-Fold Reviewer OOF-CV Temp Scaling & Bayes Plug-in** + Cross-Family Soft Ensemble (kèm 1,000× reviewer-clustered bootstrap).
2. **Bước 2 — Lọc sạch dữ liệu `GPT0611` bằng đồ thị Gold $K_5$ (`0` tham số thêm, dùng chung cho cả Track A & Track B):** Áp dụng **Side-Level Gold-$K_5$ Mention Gating ($m_{i,a} \in \{0,1\}$)** để cắt bỏ `490` span Teacher bịa trên review không đề cập (`56.5%` ở `palate`) và che `653` nhãn `NONE` sai của Teacher trên review có đề cập trong tập `K=1660`.
3. **Bước 3 — Track B (`V9.2` Rao-Kupper / Bounded-BTD):** Khởi tạo ngưỡng hòa $\delta_{0,a} = 1.15$ với param group riêng (`lr=1e-2, wd=0`) + phần dư độ rộng hòa bị chặn $\delta_a(x) = \delta_{0,a} + \alpha \tanh(w_a^\top h_a)$ + giám sát nhánh presence bằng nhãn $m_{i,a}$ chuẩn từ Gold $K_5$ (có bù co xác suất $m_1 m_2$) + Swap 50/50 + Intra-run LoRA Soup (`e2.0, e2.5, e3.0`).
4. **Bước 4 — Track A (`V3.1` / `V3.3` 0-shot nâng cấp, tách từng biến số):**
   - *Run 4A:* Tập `K=1660` đã lọc sạch theo $m_{i,a}$ + **Swap Augmentation 50/50** + **Intra-run LoRA Soup (`e2.0, e2.5, e3.0`)**.
   - *Run 4B:* Cấu hình thắng 4A + **Label Smoothing nhẹ ($\epsilon = 0.05$)** trên token đáp án (hoặc điều chuẩn QLoRA `lora_dropout=0.10, warmup=8%`).
5. **Bước 5 — Chốt cuối đa Seed:** Xác nhận cấu hình đơn lẻ thắng cuộc bằng **2–3 seeds độc lập trên Val** (đo rõ trung bình ± SD và reviewer-bootstrap CI), sau đó mới mở khóa **Test đúng 1 lần duy nhất**. *(Đóng băng hoàn toàn hướng train Text-RAG `V3.6`.)*

---

## 5. Ghi chú bổ sung (Context Log — Cập nhật cho các phiên sau)

- **23/11/2026 (Đợt 1):** Khởi tạo tài liệu từ tổng hợp 6 runs ngày 23/11, kiểm toán Val-only, 2 bản Gemini Deep Research (`08_GEMINI_RESPONSE.md`, `08_GEMINI_RESPONSE_2.md`), và kiểm toán thực nghiệm RAG (`V3.4`/`V3.5`). Đã xóa hoàn toàn phụ thuộc `beer-com-sentences_*.csv` khỏi bộ Track 1 (`track1_eval_suite.py`, `build_track1_eval_notebook.py`, `pack_track1_data.py`, `SUDO_Track1_Eval_Suite.ipynb`).
- **23/11/2026 (Đợt 2):** Bổ sung **Mục 6** tổng hợp toàn bộ phản biện & phát hiện cấu trúc đồ thị $K_5$ của Claude, kết quả kiểm chứng thực nghiệm đối chiếu chéo Gemini × Claude (trên `3,320` cặp Train, `420` cặp Val, `source_spans.jsonl`, các run 5-epoch `V3.2`, và logits `V8.1`/`V9.1`), đồng thời hiệu chỉnh trực tiếp các kết luận ở Mục 0–4.
- *(Thêm các mốc thí nghiệm / quyết định mới ngay bên dưới dòng này.)*


---

## 6. Phản biện của Claude, Kiểm chứng Thực nghiệm Chéo & Tổng hợp Chốt Chiến lược (23/11/2026)

### 6.1. Tổng hợp đầy đủ các phản biện, phát hiện cấu trúc nhãn ($K_5$) và đề xuất của Claude

#### 6.1.1. Ba phản biện về suy luận & bốn lỗ hổng phương pháp trong bản ghi chú ban đầu
1. **Phân biệt "Mất hiệu chuẩn (Overconfidence)" vs "Overfit F1" ở Epoch 3:**
   - Trên mô hình đơn tốt nhất `V3.1 Rationale k1660` ([validation_history.csv](file:///Users/henry/Documents/hehe/NLP-Group/SUDO/distillation/results/student/student-qwen3-1.7b-v3.1-rationale-teacher-gpt0611-evidence-semantic-2026-11-08-complete-k1660-w1/semantic/rationale/validation_history.csv)), `Val Macro-F1` vẫn tăng đều `0.6306 (e1) → 0.6900 (e2) → 0.6975 (e3)` trong khi `gold_label_ce` (NLL) tăng `0.1820 → 0.2042 → 0.2306`.
   - Do đó, với nhánh thuần sinh văn bản, NLL tăng phản ánh **mô hình tự tin thái quá (miscalibration)** chứ chưa phải ranh giới quyết định F1 đã overfit; có thể xử lý phần hiệu chuẩn bằng Temperature Scaling hoặc Label Smoothing nhẹ mà không nhất thiết phải tăng mạnh dropout.
2. **Phương sai giữa các Seed lớn hơn nhiều mức cải thiện nhỏ (`< 1.0–1.5 pts`):**
   - Trong đợt `V3.2` ([2026-11_v3_2_to_v3_4_details.md](file:///Users/henry/Documents/hehe/NLP-Group/SUDO/distillation/results/reports/runs/2026-11_v3_2_to_v3_4_details.md#L19)), hiệu `Run B − Run A` trên Val đổi dấu hoàn toàn khi đổi seed (`-1.24 pts` ở `seed 42` sang `+1.00 pts` ở `seed 123`).
   - Ngoài ra, các con số đỉnh Val đều đang chọn từ `checkpoint-best-eN` trên chính tập Val (có thiên lệch chọn lọc), nên mọi so sánh 1 seed trên `42` Val reviewers có sai số chuẩn rộng.
3. **Bậc tự do thực tế của `Bayes Plug-in` & Độ lệch tỷ lệ `MISSING` giữa các tập:**
   - Các đại lượng $(F_c^*, \pi_c, q_c)$ và nhiệt độ $T$ đều ước lượng từ dữ liệu mẫu; nếu fit rồi chấm in-sample ngay trên cùng tập Val thì điểm F1 vẫn bị thổi phồng. Cần bắt buộc báo cáo bằng **Reviewer-Grouped Out-of-Fold CV** trên Val hoặc ước lượng prior từ Train OOF.
4. **Bốn điểm khuyết thực thi:**
   - Thiếu baseline đơn giản `Label Smoothing` ($\epsilon \approx 0.05$) trên Track A; áp `LogitClip` lên toàn bộ 151k vocab phức tạp hơn nhiều so với chỉ giới hạn trên 4 vị trí token đáp án.
   - Chi phí tính toán của *OOF Ensemble Self-Distillation* (`4 folds × nhiều họ model ≈ 24h` GPU trước bước chưng cất `<3h`) và *4-Fold Train OOF-CV* (`~12h`/cấu hình) rất nặng so với quota Kaggle `~30h/tuần`.
   - `$k$NN không gian ẩn` lấy datastore từ chính tập Train mà model đã học thuộc nhãn nên phân phối $P_{\text{kNN}}$ dễ trùng với dự đoán sẵn có của model, cộng thêm 4 hệ số trộn $\lambda_a$ phải tune trên Val.
   - Cổng `> 55–60% ACTIVE polarity agree` cho RAG chưa kiểm chứng giả định gốc: theo Min et al. (EMNLP 2022), độ khớp nhãn của demo trong ICL đôi khi ảnh hưởng rất ít so với độ dài ngữ cảnh — cần kiểm tra trực tiếp trên các mẫu mà demo đã khớp sẵn nhãn thật.

#### 6.1.2. Hai phát hiện mới của Claude từ cấu trúc đồ thị $K_5$ trên tập Train ([label_structure_audit.py](file:///Users/henry/.gemini/antigravity/brain/1902a20a-7e43-4806-add6-4b3c258d4334/scratch/label_structure_audit.py))
Trên tập Train (`3,320` cặp / `332` reviewers), `331/332` reviewers có đúng `5` bài review tạo thành đồ thị đầy đủ $K_5$ (`10` cặp tổ hợp):
1. **Phát hiện 1 — `MISSING` là thuộc tính cấp độ từng review, không phải thuộc tính phức tạp của cặp:**
   - Một cặp $(i, j)$ có nhãn `MISSING` ở khía cạnh $a$ khi và chỉ khi **ít nhất một trong hai review không đề cập khía cạnh đó**:
     $$\text{MISSING}_{ij,a} = 1 \iff (m_{i,a} = 0) \lor (m_{j,a} = 0), \qquad P(\text{MISSING}_{ij,a}) = 1 - m_{i,a}\, m_{j,a}$$
   - Quy tắc nhị phân cấp review này giải thích chính xác **`13,261 / 13,264` cặp-khía cạnh (`99.98%`, chỉ lệch `3` ô)** trên toàn bộ tập Train.
2. **Phát hiện 2 — Nhãn so sánh active tuân theo trục điểm 1 chiều kèm ngưỡng hòa (1D Rao–Kupper):**
   - Trong `7,190` tam giác $(i, j, k)$ mà cả 3 cặp đều active trên tập Train, `6,180` tam giác (`85.95%`) hoàn toàn bắc cầu nghiêm ngặt.
   - Trong `1,010` tam giác còn lại, có tới **`866` tam giác thuộc dạng bán bắc cầu của vùng hòa** ($i \approx j,\; j \approx k$ nhưng $i > k$), `136` ca `one_SAME`, và **chỉ có `8` chu trình ngược chiều nghiêm ngặt** ($i > j > k > i$).
   - Như vậy, mô hình điểm ẩn 1 chiều cấp review kèm ngưỡng hòa Rao–Kupper ($|s_{i,a} - s_{j,a}| < \delta_a \implies \text{SAME}$) giải thích được **`7,046 / 7,190` (`98.00%`)** tam giác active.

#### 6.1.3. Năm đề xuất cải thiện mới của Claude từ 2 phát hiện trên
1. **Giữ cấu trúc ngưỡng hòa 1D Rao–Kupper (tách LR riêng cho $\delta_a$):** Không bác bỏ mô hình trục 1D; sửa lỗi `half_gap` bị kẹt của `V9.1_Ordinal` và nhận diện rằng ~`12%` tam giác bán bắc cầu (`two_SAME`) là giới hạn nhiễu tự nhiên của nhãn con người ở ranh giới hòa.
2. **Dùng nhãn đề cập cấp review $m_{i,a} \in \{0, 1\}$ suy từ đồ thị Gold $K_5$ để lọc sạch evidence `GPT0611` trên tập Train:** Thay thế hoàn toàn cho hướng dùng `beer-com-sentences_train.csv` đã bị cấm — review nào có $m_{i,a} = 0$ mà Teacher trích span thì chắc chắn Teacher bịa; review nào có $m_{i,a} = 1$ mà Teacher trả `NONE` thì Teacher bỏ sót.
3. **Kiến trúc Siamese chấm điểm độc lập từng review (Track C):** Encode từng review độc lập ra $(m_a(R), s_a(R))$ để đạt đối xứng tuyệt đối (`0` flip, không cần TTA) và giảm số lần encode trên tập Train $K_5$.
4. **Phân rã bài toán `MISSING` theo $1 - m_1 m_2$ & Chẩn đoán đồ thị `0h` trên dự đoán Val hiện có:** Đếm xem trên tập Val có bao nhiêu lỗi `MISSING` của các model hiện tại vi phạm cấu trúc đồ thị cấp review $1 - m_1 m_2$.
5. **Kỷ luật SWA & Đa Seed:** Lưu ý chỉ cộng trực tiếp trọng số LoRA giữa các run khác nhau nếu cố định cùng seed khởi tạo ma trận LoRA; thử kiểm tra xem các run có tăng tiếp sau Epoch 3 không.

---

### 6.2. Kiểm chứng Thực nghiệm Độc lập & Phân tích Tổng hợp (Gemini × Claude)

Để phân xử khách quan giữa bản Gemini ban đầu và bản phản biện của Claude, toàn bộ 6 giả thuyết trên đã được chạy kiểm chứng trực tiếp trên dữ liệu `Train`/`Val`, file `source_spans.jsonl` của `GPT0611`, và logits/predictions đã lưu của 12 runs trong workspace:

| Trục vấn đề | Kết quả kiểm chứng định lượng trên Code & Artifact thật | Kết luận Tổng hợp (Góc nhìn chuẩn xác nhất) |
|---|---|---|
| **1. `gold_label_ce` ở Epoch 3 & Các bản chạy 5 Epochs** | • Kiểm tra toàn bộ lịch sử Val trên đĩa phát hiện dự án **đã có sẵn 2 bản chạy 5-epoch** của `V3.2` ([sv371874300](file:///Users/henry/Documents/hehe/NLP-Group/SUDO/distillation/results/student/student-qwen3-1.7b-v3.2-rationale-runa-gpt0611-semantic-2026-11-20-seed42-sv371874300) và [sv371874073](file:///Users/henry/Documents/hehe/NLP-Group/SUDO/distillation/results/student/student-qwen3-1.7b-v3.2-rationale-runb-gpt0611-semantic-2026-11-20-seed123-sv371874073)):<br>  – `V3.2 Run A` (Gold-only, 5 ep): `e1 0.6576 (CE 0.195) → e2 0.6772 (CE 0.203) → e3 0.6864 (CE 0.239) → e4 0.6882 (CE 0.269) → e5 0.6914 (CE 0.342)`.<br>  – `V3.2 Run B` (+Loc, 5 ep): `e1 0.5840 (CE 0.199) → e2 0.6211 (CE 0.233) → e3 0.6720 (CE 0.216, đỉnh) → e4 0.6629 (CE 0.248, tụt -0.91 pts) → e5 0.6676 (CE 0.325)`.<br>• Trong các bản 3-epoch: nhóm thuần sinh (`V3.1 Rat`, `V3.1 LF`, `V3.4`) đạt đỉnh F1 ở `e3`, nhưng **toàn bộ nhóm đa nhánh** (`V3.3 4-ch 0.6890`, `V3.1_Ord 0.6882`, `V6.1 0.6865`, `V3.5 0.6624`, `V3.3 Run C 0.6808`) **đều đạt đỉnh F1 ở `e2` rồi tụt ở `e3`**. | **Cả hai bên đều đúng một nửa:**<br>• Claude đúng ở chỗ với `V3.1 Rat/LF`, CE tăng ở `e3` là **mất hiệu chuẩn (overconfidence)** chứ chưa làm giảm F1.<br>• Gemini đúng ở chỗ với các mô hình có head phụ (`V3.3`, `V6.1`, `V3.1_Ord`) hoặc khi kéo lên 4–5 epochs (`CE` vọt lên `0.32–0.34`), overconfidence chuyển thành **suy giảm F1 thật sự**.<br>👉 **Giải pháp chốt:** Giữ trần **3 epochs**, dùng **Intra-run LoRA Soup (`e2.0, e2.5, e3.0`)** + **Temperature Scaling / Label Smoothing nhẹ ($\epsilon=0.05$)**. |
| **2. Ranh giới `SAME ↔ R1/R2`: 1D Rao–Kupper vs 2D BTD** | • Kiểm tra đồ thị $K_5$ trên **Validation (`420` cặp)** xác nhận cấu trúc 1D còn sạch hơn cả Train: `MISSING` khớp $1 - m_1 m_2$ tuyệt đối **`1,680 / 1,680` (`100.00%`)**; trong `946` tam giác active trên Val có `832` (`87.95%`) bắc cầu tuyệt đối, `106` ca `two_SAME`, `0` chu trình nghiêm ngặt → **1D Rao–Kupper khớp `938 / 946` (`99.15%`)**!<br>• Kiểm tra code `OrdinalQueryHead` của `V9.1_Ordinal` ([student_evidence_classifier.py](file:///Users/henry/Documents/hehe/NLP-Group/SUDO/distillation/experiments/resources/student_evidence_classifier.py)): hàm xác suất đang cài **chính là 1D Rao–Kupper** ($P(R_1\mid\text{act}) = \sigma(s_a - \delta_a)$).<br>• **Thử nghiệm chấn động (`0h` train) trên `coral_score` đã lưu của `V9.1_Ordinal` trên Val:** Khi giữ nguyên điểm 1D `coral_score` và chỉ tìm ngưỡng hòa $\delta$ bằng **5-Fold Reviewer-Grouped OOF-CV trên Val** ($\delta \approx 1.025\text{–}1.15$ thay vì mức bị kẹt `0.72`), điểm **`cls_only` Val F1 nhảy vọt từ `0.5106` lên `0.6868` (`+17.62 pts` OOF; `0.6900` in-sample ở $\delta=1.275$)**, và **`SAME_F1` vọt từ `0.1771` lên `0.6282` (`+45.11 pts`)**, vượt qua cả `V9 B2` (`0.6720`) tới **`+1.48 pts`**! | **Claude hoàn toàn đúng về bản chất toán học của 1D Rao–Kupper:**<br>• Đã gỡ "1D CORAL/Rao–Kupper" khỏi danh sách anti-patterns ở Mục 3. Việc `V9.1_Ordinal` bị sập nhánh `cls_only` 100% là do lỗi tối ưu (`half_gap` khởi tạo `0.693` với `lr=5e-4` bị kẹt ở `0.72`).<br>• Đồng thời, ý tưởng **2D BTD** của Gemini vẫn có giá trị bổ trợ cho các cặp có độ bất định khác nhau ở cùng $s_a \approx 0$, nhưng phải cài dưới dạng **phần dư bị chặn quanh ngưỡng Rao–Kupper**:<br>$$\delta_a(x) = \delta_{0,a} + \alpha \tanh(w_a^\top h_a)$$<br>với $\delta_{0,a}$ khởi tạo ở `1.15` và tách riêng param group (`lr=1e-2, wd=0`). |
| **3. Kiểm toán `GPT0611` bằng nhãn đề cập cấp review $m_{i,a}$ từ đồ thị Gold $K_5$** | • Đối chiếu trực tiếp $m_{i,a} \in \{0,1\}$ (suy từ đồ thị $K_5$ của `3,320` cặp Gold Train) với `source_spans.jsonl` của `GPT0611`:<br>  1. `GPT0611` tự nhất quán **`99.5%` (`6,612 / 6,644` nút review-aspect)** giữa 4 cặp chứa cùng một bài review.<br>  2. **Teacher bịa evidence trên review KHÔNG đề cập ($m_{i,a} = 0$ nhưng `status = valid`):** có **`1,135 / 6,715` (`16.9%`)** mặt review trên toàn bộ `3,320` cặp và **`490 / 3,321` (`14.8%`)** mặt review trong tập chọn lọc `K=1660`. Đặc biệt, riêng khía cạnh **`palate` chiếm tới `277 / 490` (`56.5%`) tổng số ca Teacher bịa** (`277` ở `palate` vs `76` `appearance`, `57` `aroma`, `80` `taste`)!<br>  3. **Teacher bỏ sót trả `NONE` trên review CÓ đề cập ($m_{i,a} = 1$ nhưng `status = NONE`):** trong tập `K=1660` có **`653` mặt review bị gán `NONE` giả** — gồm `236` ca nằm ở cặp active và **`417` ca nằm ở cặp `MISSING` mà review bên này có đề cập ($m_{i,a}=1$) còn review bên kia vắng mặt ($m_{j,a}=0$)**! | **Đề xuất 2 của Claude là phát hiện có ROI cao nhất cho dữ liệu huấn luyện (`100%` hợp lệ, không đụng `beer-com-sentences`):**<br>• Trước đây, pair-level gating chỉ biết cả cặp là `MISSING` ($m_{i,a}m_{j,a}=0$) nên không thể biết bên nào có đề cập, bên nào không, dẫn tới việc ép Student học `490` span bịa (nặng nhất ở `palate`) và `417` nhãn `NONE` giả trên các review thực sự có đề cập!<br>👉 **Triển khai ngay `Side-Level Gold-K5 Mention Gating`:** dùng $m_{i,a}$ lọc sạch toàn bộ **`1,143` tín hiệu giám sát bị nhiễu ở cấp từng review** trong `K=1660` cho cả Track A (`V3.1`/`V3.3`) lẫn Track B (`V8.1`/`V9`). |
| **4. Chẩn đoán đồ thị `MISSING` trên Val (`0h`) & Bẫy co tích số xác suất $m_1 \cdot m_2$** | • Chạy chẩn đoán 0h theo đề xuất của Claude trên dự đoán Val của 7 models: trong `105–135` lỗi `MISSING` (`FN + FP`) trên `1,680` slots, **chỉ có `6–15` slots (`4.4%–11.8%` tổng lỗi `MISSING`) vi phạm cấu trúc đồ thị cấp review $1 - m_1 m_2$** (`88%–96%` lỗi `MISSING` vốn đã nhất quán ở cấp từng bài review!).<br>• Kiểm tra code [student_evidence_classifier.py](file:///Users/henry/Documents/hehe/NLP-Group/SUDO/distillation/experiments/resources/student_evidence_classifier.py) cho thấy **`V8.1_A1` (`NullSinkEvidencePoolHead`) đã cài sẵn chính xác công thức $P(\text{MISSING}) = 1 - m_1 m_2$**, đạt tỷ lệ lỗi đồ thị thấp nhất (`6/1680 = 4.4%`), **nhưng lại có tổng lỗi `MISSING` cao nhất (`135` lỗi: `99` FN, `36` FP)**!<br>• **Nguyên nhân:** (i) Khi nhân 2 xác suất độc lập $m_1, m_2 \in (0,1)$, nếu cả hai bài đều khá chắc có đề cập ($m_1 = 0.68, m_2 = 0.68$) thì tích số bị co lại $m_1 m_2 = 0.462 < 0.50 \implies P(\text{MISSING}) = 0.538 > 0.50$, đẩy hàng loạt cặp active sang `Real → MISSING` FN; (ii) nhánh presence của `V8.1_A1` học trực tiếp từ `653` nhãn `NONE` sai của Teacher; và (iii) trên tập Val, tỷ lệ review đề cập `palate` tăng từ `51.96%` (Train) lên `60.95%` (Val). | **Cảnh báo kỹ thuật quan trọng khi áp dụng phân rã $1 - m_1 m_2$:**<br>• Không cần viết thêm head mới cho Track B vì `V8.1_A1` đã có sẵn cơ chế nhân xác suất cấp review.<br>• Muốn cơ chế $1 - m_1 m_2$ phát huy tác dụng mà không bị vọt lỗi `R→M FN` như `V8.1_A1`, bắt buộc phải kết hợp **2 sửa đổi**: (1) huấn luyện xác suất đề cập cấp review $m_{i,a}$ bằng **nhãn chuẩn suy từ đồ thị Gold $K_5$** (thay vì nhãn `NONE` của Teacher), và (2) **bù độ co tích số xác suất** (dùng trung bình hình học $\sqrt{m_1 m_2}$ hoặc hạ ngưỡng tích số $m_1 m_2 > \tau_a \approx 0.36$ theo Bayes Plug-in OOF). |
| **5. Kiến trúc Siamese độc lập từng review (Track C của Claude)** | • Dù người gán nhãn (đọc cả chùm 5 bài của cùng 1 user) tạo ra bảng nhãn khớp `98–99%` với điểm ẩn 1D cấp review, một mô hình `Qwen3-1.7B` 4-bit khi chỉ nhìn **1 bài review đơn lẻ cô lập** sẽ mất hoàn toàn khả năng **cross-attention trực tiếp giữa 2 bài** để đối chiếu cùng một chiều ngữ nghĩa con (ví dụ: hai bài cùng nói về độ đắng hoa bia hay hậu vị ngọt mạch nha ở `taste`, hoặc độ giữ bọt vs màu sắc ở `appearance`).<br>• Bằng chứng thực nghiệm: ngay cả Track B (`V8.1`/`V9`) đã encode chung cả cặp qua Transformer rồi mới pool tách 2 vector `u1_a, u2_a` để trừ nhau mà vẫn đang kém Track A cross-attention đầy đủ từ `0.9` đến `2.5 pts` trên Val (`0.6720–0.6886` vs `0.6975`). | **Không chuyển sang Pure Siamese không có cross-attention.**<br>• Thay vào đó, lấy đúng **tinh thần toán học phản đối xứng** của Claude đưa vào kiến trúc cặp: giữ nguyên joint encoding có cross-attention giữa $(R_1, R_2)$, nhưng ép đầu ra tuân theo cấu trúc phản đối xứng Rao–Kupper $s_{12,a}(R_1, R_2) = -s_{12,a}(R_2, R_1)$ thông qua **Symmetric TTA trung bình logit + Swap Augmentation 50/50** (đạt `0` flip tuyệt đối mà không mất ngữ cảnh so sánh trực tiếp). |
| **6. Kiểm định Bootstrap Ensemble, Bayes Plug-in OOF-CV & Phán quyết cuối cho Text-RAG** | • **5,000× Paired Reviewer-Clustered Bootstrap trên Val (`42` reviewers):** Ensemble 7 models hiện có (`0.7017` — chưa gồm `V3.1 Rat 0.6975` và `V3.1 LF 0.6889` do 2 artifact cũ ngày 08/11 không lưu file JSONL dự đoán Val từng cặp) thắng model tốt nhất bên trong tổ hợp 7 model là `V3.3 4-ch` (`0.6890`) với **`+1.27 pts` (`95% CI: [-0.0052, +0.0298]`, `P(Ens > Single) = 92.8%`)**, thắng `V3.1_Ord` (`0.6882`) với `+1.36 pts` (`P = 96.6%`), và thắng `V9 B2` (`0.6720`) với `+2.98 pts` (`P = 99.7%`).<br>• **Kiểm tra `1-DOF Temp Scaling + Bayes Plug-in` qua 5-Fold Reviewer-Grouped OOF-CV trên Val:**<br>  – `V8.1_A1` (`T=1.85`): Base `0.6574` → Unsupervised Plug-in OOF **`0.6599` (`+0.25 pts`)**; Gold-prior Plug-in OOF **`0.6639` (`+0.65 pts`)**.<br>  – `V9.1_Ord` (`T=1.40`): Base `0.6886` → Unsupervised Plug-in OOF **`0.6916` (`+0.30 pts`)**.<br>  – `V9_B1` (`T=1.78`): Base `0.6638` → OOF `0.6605` (`-0.33 pts`).<br>• **Phép thử định đoạt Text-RAG trên Val (`V3.5` vs 0-shot `V3.3 4-ch`):** Ngay cả trên **`559` active slots mà ít nhất 1 demo của `V3.5` khớp chính xác nhãn Gold**, độ chính xác của `V3.5` (`66.37%`) vẫn **thua 0-shot `V3.3 4-ch` (`69.05%`, kém `-2.68%`)**! | 1. **Về thống kê & Ensemble:** Claude hoàn toàn đúng rằng 95% CI trên 42 reviewers rộng `~±1.5–1.8 pts` và không nên tốn `~24h` GPU cho 4-Fold OOF Ensemble Self-Distillation; thay vào đó ưu tiên chạy **2–3 seeds trên Val** cho cấu hình đơn lẻ tốt nhất.<br>2. **Về Bayes Plug-in:** Độ lệch giữa In-sample và 5-Fold OOF của bản Unsupervised Fixed-Point rất nhỏ (`~0.05 pts`), nhưng bắt buộc luôn chấm qua **5-Fold Reviewer-Grouped OOF-CV** vì mức cải thiện vừa phải (`+0.25` đến `+0.65 pts`) và phụ thuộc mức lệch chuẩn của từng model.<br>3. **Về RAG:** Kết quả trên `559` slots khớp nhãn Gold chứng minh dứt điểm nhận định của Claude — **dừng hoàn toàn việc train thêm Text-RAG (`V3.6`)**. |

---

### 6.3. Kết luận Cụ thể & Thứ tự Ưu tiên Thực thi Chốt Cuối (Bản Chuẩn Hóa)

Từ sự kết hợp giữa phân tích hệ thống của Gemini, phát hiện cấu trúc đồ thị $K_5$ của Claude và kết quả kiểm chứng thực nghiệm ở Mục 6.2, dự án SUDO chốt **5 quyết định kỹ thuật cụ thể** theo thứ tự tỷ suất lợi nhuận trên chi phí tính toán (ROI) giảm dần:

1. **Quyết định 1 — Hoàn thiện & Chạy bộ Eval-only trên Val (`0` giờ train, ~30 phút trên Kaggle 2×T4):**
   - Khóa mặc định **`EVAL_TEST = False`** trong [track1_eval_suite.py](file:///Users/henry/Documents/hehe/NLP-Group/SUDO/distillation/experiments/resources/track1_eval_suite.py) và [SUDO_Track1_Eval_Suite.ipynb](file:///Users/henry/Documents/hehe/NLP-Group/SUDO/distillation/experiments/evaluation/SUDO_Track1_Eval_Suite.ipynb).
   - Thu hoạch ngay 3 cải thiện không tốn giờ train trên tập Val (tất cả đều chấm qua **5-Fold Reviewer-Grouped OOF-CV** và kiểm định **1,000× Reviewer-Clustered Bootstrap**):
     - **Symmetric TTA trung bình logit (`TTA-Geo`)** để xóa toàn bộ flips `R1 ↔ R2` và tự đẩy `SAME` lên khi hai chiều mâu thuẫn.
     - **Mở khóa ngưỡng hòa 1D Rao–Kupper OOF ($\delta \approx 1.08\text{–}1.15$)** cho nhánh `coral_score` của `V9.1_Ordinal` (đã kiểm chứng trên đĩa tăng từ `0.5106` lên **`0.6868` OOF** cho riêng nhánh `cls_only`).
     - **1-DOF Temperature Scaling + Bayes Plug-in OOF** và **Cross-Family Soft Ensemble (`Track A + Track B`)**.
2. **Quyết định 2 — Làm sạch dữ liệu Teacher `GPT0611` bằng `Side-Level Gold-K5 Mention Gating` (`0` tham số thêm, `100%` hợp lệ):**
   - Dùng trực tiếp nhãn đề cập cấp review $m_{i,a} \in \{0, 1\}$ suy từ đồ thị $K_5$ của `3,320` cặp Gold Train (`khớp 99.98%`, không dùng `beer-com-sentences_*.csv`, không dùng cột `Rate`):
     - **Gạt bỏ `490` span Teacher bịa** trên các mặt review không đề cập ($m_{i,a} = 0$) trong tập `K=1660` (xóa trực tiếp **`277` span nhiễu ở `palate`** — chiếm `56.5%` tổng số ca bịa).
     - **Che (mask) `653` nhãn `NONE` sai của Teacher** trên các mặt review thực sự có đề cập ($m_{i,a} = 1$, đặc biệt là `417` ca nằm trong các cặp `MISSING` một chiều) để không dạy sai Student rằng review đó vắng mặt khía cạnh.
3. **Quyết định 3 — Nâng cấp Track B (`V9.2` Rao–Kupper + Bounded-Residual BTD + Gold-$K_5$ Presence):**
   - Giữ cấu trúc ngưỡng hòa 1D Rao–Kupper làm trục chính, khởi tạo $\delta_{0,a} = 1.15$ trong parameter group riêng (`lr = 1e-2, wd = 0`) và cộng phần dư độ rộng hòa phụ thuộc ngữ cảnh bị chặn $\delta_a(x) = \delta_{0,a} + \alpha \tanh(w_a^\top h_a)$.
   - Huấn luyện nhánh presence cấp review bằng nhãn $m_{i,a}$ chuẩn từ Gold $K_5$ (thay cho nhãn `NONE` nhiễu của Teacher) kết hợp bù co tích số xác suất ($\sqrt{m_1 m_2}$ hoặc ngưỡng Bayes OOF), đồng bộ với **Swap Augmentation 50/50** và **Intra-run LoRA Soup (`e2.0, e2.5, e3.0`)**.
4. **Quyết định 4 — Nâng cấp Track A 0-shot (`V3.1 Rationale` / `V3.3 4-ch`) theo nguyên tắc tách biến số:**
   - **Đóng băng hoàn toàn hướng train Text-RAG (`V3.4`/`V3.5`/`V3.6`)** do đã chứng minh Text-RAG vẫn thua 0-shot `-2.68%` ngay cả trên `559` slots có demo khớp nhãn Gold.
   - Chạy tách bước trên 0-shot Track A: (i) Áp dụng bộ evidence `K=1660` đã làm sạch bởi `Side-Level Gold-K5 Mention Gating` + **Swap Augmentation 50/50** + **Intra-run LoRA Soup (`e2.0, e2.5, e3.0`)**; sau đó (ii) thử **Label Smoothing nhẹ ($\epsilon = 0.05$)** trên các token nhãn đáp án để sửa mất hiệu chuẩn Epoch 3 mà không làm phình chi phí tính toán.
5. **Quyết định 5 — Kỷ luật xác nhận Đa Seed vừa túi quota Kaggle:**
   - Không chạy *4-Fold OOF Ensemble Self-Distillation* (~`24h` GPU). Mọi cấu hình đơn lẻ thắng trên Val ở Quyết định 3 & 4 sẽ được xác nhận bằng **2–3 seeds độc lập trên Val** (báo cáo trung bình ± SD và Paired Reviewer-Clustered Bootstrap CI), rồi mới mở khóa **Test đúng 1 lần duy nhất** ở bước chốt báo cáo cuối cùng.
