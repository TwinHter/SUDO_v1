# Kiểm toán độc lập Paper 1 — Bản sửa đổi v2

*Question-Guided Prompting with Lexical Knowledge Enrichment for Implicit Comparative Opinion Mining*

**Khuyến nghị trước khi gửi reviewer — Cần sửa lớn về bằng chứng thực nghiệm.** Bản v2 đã biên dịch thành công trong trình soạn thảo Codex với highlight vàng bật. Ba hình PDF đang dùng khung tạm. Ba vấn đề khoa học còn mở là cách báo cáo trung bình nhiều lượt, giới hạn đầu vào khác nhau khi bỏ Knowledge Enrichment (KE) và điểm Validation của Qwen nằm trong bảng Test.

## Phạm vi và phiên bản

Báo cáo lưu đầy đủ nhận xét của vòng kiểm toán chỉ đọc và ghi riêng những thay đổi sau đó. Không đánh giá nội dung đồ họa. Không huấn luyện lại, không chạy bộ test của dự án. Các thống kê được tính từ log và dữ liệu có sẵn.

- [Bản gốc](paper1_wup_qa.tex) giữ nguyên. [Bản v2](paper1_wup_qa_v2.tex) đã được sửa lỗi biên dịch theo yêu cầu tiếp theo.
- [Inventory Phase 1](PHASE1_KAGGLE_RESULTS_INVENTORY.md) tổng hợp ba tài khoản Kaggle và [HTML Handoff](PAPER1_RESULTS_HANDOFF.html) ánh xạ số liệu trong bài về từng lượt chạy. Không tải lại các notebook Kaggle riêng tư trong vòng kiểm toán này.
- Code và output lịch sử được đọc từ Git tại `eda48fd83b56b9d4d2bc9a5f81d85eb210eee16f`. Notebook trong working tree đã qua bước xóa output ở `78a36a9`. Nguồn khác gồm [CSV SUDO](../../../data/sudo/data/reviews/), [notebook audit truncation](kaggle_runs/paper1_truncation_audit_kaggle.ipynb) và [bài báo SUDO gốc](https://arxiv.org/pdf/2601.13575).
- **Quy ước dòng** — L… mặc định chỉ [v2 sau khi sửa biên dịch](paper1_wup_qa_v2.tex). Các dòng từ L52 trở đi của bản review cũ tăng thêm 6 dòng. Ví dụ L381, L442, L449, L503 và L554 cũ tương ứng L387, L448, L455, L509 và L560 hiện tại. Số dòng có tên nguồn đi kèm thuộc nguồn đó.
- **Cập nhật về số lượt** — Vòng review đầu ghi nhận tuyên bố 10 lượt và placeholder danh sách seed. Trước khi sửa lỗi biên dịch, bản v2 đã chuyển thành 5 lượt với seed 40–44 tại L387, L448 và L455. Các điểm trong bảng vẫn trùng từng lượt đơn. L509 vẫn để trống hai bộ mean ± SD và kiểm định kèm p-value. Việc sửa LaTeX giữ nguyên nội dung nghiên cứu này.

## 1. Tổng hợp 7 yêu cầu

| # | Hạng mục | Trạng thái | Dẫn chứng dòng trong v2 | Thiếu sót hoặc rủi ro phản biện |
|---|---|---|---|---|
| 1 | Tách tác động của câu hỏi | **PARTIAL** | L442, L499–501, L509, L681–704 | Có hai mẫu prompt và chênh lệch F1 đúng. Chưa chứng minh giữ nguyên quy tắc NULL, chỉ dẫn đầu ra và seed ở v6/v8. |
| 2 | Độ tin cậy của KE | **GAP** | L387, L448, L455, L509 | Chưa đủ log để chứng minh 10 lượt trong bản review đầu hoặc 5 lượt mỗi biến thể trong bản hiện tại. Lệch độ dài input, thiếu SD và kiểm định. Nguyên nhân precision giảm còn là giả thuyết. |
| 3 | Kết quả bỏ KE | **PASS** | L537–546, L560 | Đủ 24 giá trị P/R/F1, khớp output Git. Nhận định `palate` tăng đúng với hai lượt đang trình bày. Điều kiện so sánh thuộc mục 2. |
| 4 | So sánh với SUDO | **PARTIAL** | L296–381, L411, L436–438, L507 | Hai cấu hình đã đặt cạnh nhau, có phân biệt nguồn điểm. Thiếu giới hạn do chưa chạy lại T5 baseline cùng cấu hình. |
| 5 | Khả năng tái lập | **PARTIAL** | L248–282, L311–335, L387, L576 | Tỷ lệ LoRA đúng. Chưa xác thực tất cả seed. Thuật toán KE và parser trong code tham chiếu khác mô tả. |
| 6 | Văn phong và bố cục | **PARTIAL** | L131–142, L252–276, L451–560, L580–627 | Đã phân biệt Neutral và NULL. Còn thiếu highlight, câu §4.3 chưa tự nhiên, số thứ tự bảng thay đổi và chưa kiểm tra vị trí float trên PDF. |
| 7 | Baseline Qwen | **PARTIAL** | L434, L487–489, L729–798 | Đúng tên model và có hai ví dụ cố định. Thiếu chi tiết QLoRA, decoding, parser, nguồn ví dụ và nhãn Validation. |

**Tổng cộng 1 PASS, 5 PARTIAL, 1 GAP.** PASS ở mục 3 giới hạn trong yêu cầu điền số và khớp nhận xét với bảng.

## 2. Kiểm toán số liệu và tính trung thực khoa học

### 2.1. Kết quả tổng thể — Table VI, L455–501

Điểm theo thứ tự **Precision / Recall / F1**, đơn vị %. Macro ở đây là Macro-Class trên ba lớp so sánh. Cột nguồn trỏ tới đúng lượt, không gộp những cấu hình khác nhau.

| Phương pháp | Micro P/R/F1 | Macro P/R/F1 | Nguồn đối chiếu | Đánh giá |
|---|---|---|---|---|
| FastText + SVM | 52.57 / 49.15 / 50.80 | 52.83 / 49.76 / 51.05 | SUDO Table 3 | Khớp |
| FastText + XGBoost | 52.03 / 42.28 / 46.65 | 53.65 / 41.38 / 46.22 | SUDO Table 3 | Khớp |
| Fine-tuned BART | 49.70 / 61.49 / 54.97 | 50.16 / 62.74 / 55.72 | SUDO Table 3 | Khớp |
| Fine-tuned T5 | 55.88 / 57.72 / 56.79 | 56.69 / 58.02 / 57.33 | SUDO Table 3 | Khớp |
| FLAN-T5-large | 47.44 / 49.81 / 48.60 | 49.66 / 50.49 / 49.27 | Inventory L130, v13 | Test, 1 lượt, s42 |
| Qwen2.5-1.5B-Instruct | 62.15 / 58.51 / 60.28 | 63.22 / 58.85 / 60.84 | Inventory L159, HTML L300–306 | **Validation**, c17 |
| Proposed | 62.09 / 64.78 / 63.41 | 62.64 / 65.54 / 63.97 | Inventory L123, v6 | Test, 1 lượt, 512 tokens |
| w/o KE | 63.16 / 62.81 / 62.98 | 63.99 / 63.57 / 63.63 | Inventory L84, Git `eda48fd` | Test, 1 lượt, **880 tokens** |
| w/o QA | 51.70 / 53.11 / 52.39 | 53.03 / 53.33 / 52.77 | Inventory L125, v8 | Test, 1 lượt, 512 tokens |

Bốn baseline có dấu `*` khớp [SUDO Table 3](https://arxiv.org/pdf/2601.13575#page=7). Bài nguồn báo cáo trung bình 10 lượt. V2 đã bỏ đúng dấu `*` của FLAN-T5 và Qwen tự chạy.

Inventory chỉ ghi trực tiếp Macro-F1 tổng thể của Qwen. Macro-P/R 63.22 / 58.85 khớp HTML và có thể suy ra từ phân bố nhãn Validation, F1 từng lớp cùng Micro-P/R. Không phát hiện sai số chép điểm trong 54 ô. Điểm Qwen thuộc split khác và số lượt giữa các hàng chưa đồng nhất.

### 2.2. Kết quả theo aspect — Table VII, L526–552

Hai baseline trích dẫn khớp [SUDO Table 4](https://arxiv.org/pdf/2601.13575#page=10). Full và w/o QA có đủ 8 F1 mỗi phương pháp trong Inventory. Mỗi bộ 16 ô P/R của hai phương pháp này nhất quán với số nhãn Test, các F1 và điểm tổng thể. Chưa có raw output v6/v8 để xác nhận trực tiếp 32 ô P/R đó. Cả 24 ô của w/o KE khớp output `baseline/notebooks/phuoc/25-06-no-enrichment-output.ipynb`, cell 15 tại `eda48fd`.

| Phương pháp | Aspect | Micro P/R/F1 | Macro P/R/F1 |
|---|---|---|---|
| Fine-tuned BART | Appearance | 57.53 / 62.45 / 59.89 | 58.11 / 64.66 / 60.91 |
| Fine-tuned BART | Aroma | 50.96 / 67.09 / 57.92 | 56.22 / 66.63 / 60.18 |
| Fine-tuned BART | Palate | 26.85 / 48.07 / 34.46 | 27.90 / 49.08 / 35.06 |
| Fine-tuned BART | Taste | 61.92 / 63.73 / 62.81 | 61.93 / 64.75 / 63.16 |
| Fine-tuned T5 | Appearance | 63.54 / 65.43 / 64.47 | 64.78 / 66.02 / 65.33 |
| Fine-tuned T5 | Aroma | 60.17 / 59.92 / 60.04 | 61.38 / 59.21 / 60.08 |
| Fine-tuned T5 | Palate | 44.79 / 47.51 / 46.11 | 45.15 / 46.45 / 45.57 |
| Fine-tuned T5 | Taste | 53.32 / 55.73 / 54.50 | 53.75 / 56.53 / 55.09 |
| Full v6 | Appearance | 68.27 / 68.77 / 68.52 | 69.78 / 69.46 / 69.27 |
| Full v6 | Aroma | 63.90 / 64.98 / 64.44 | 64.00 / 65.19 / 64.53 |
| Full v6 | Palate | 51.21 / 58.56 / 54.64 | 51.79 / 59.30 / 55.22 |
| Full v6 | Taste | 62.47 / 64.80 / 63.61 | 62.67 / 65.55 / 64.03 |
| w/o KE 880 | Appearance | 68.40 / 68.40 / 68.40 | 70.01 / 69.24 / 69.26 |
| w/o KE 880 | Aroma | 64.71 / 60.34 / 62.45 | 65.41 / 61.14 / 63.10 |
| w/o KE 880 | Palate | 54.97 / 58.01 / 56.45 | 56.41 / 58.08 / 56.96 |
| w/o KE 880 | Taste | 62.67 / 62.67 / 62.67 | 62.92 / 63.41 / 63.07 |
| w/o QA v8 | Appearance | 58.36 / 58.36 / 58.36 | 60.10 / 59.19 / 59.09 |
| w/o QA v8 | Aroma | 53.31 / 54.43 / 53.86 | 55.23 / 52.09 / 52.75 |
| w/o QA v8 | Palate | 32.98 / 34.81 / 33.87 | 34.63 / 34.00 / 33.39 |
| w/o QA v8 | Taste | 55.27 / 57.33 / 56.28 | 55.62 / 58.12 / 56.50 |

**Chênh lệch khi bỏ KE** tính bằng điểm phần trăm (pp), lấy w/o KE 880 trừ Full 512.

| Aspect | Δ Micro-F1 | Δ Macro-F1 | Δ Micro-Recall | Δ Macro-Recall |
|---|---:|---:|---:|---:|
| Appearance | −0.12 | −0.01 | −0.37 | −0.22 |
| Aroma | −1.99 | −1.43 | −4.64 | −4.05 |
| Palate | **+1.81** | **+1.74** | −0.55 | −1.22 |
| Taste | −0.94 | −0.96 | −2.13 | −2.14 |

L560 phản ánh đúng bảng. Recall giảm ở cả bốn aspect, nhiều nhất tại aroma và taste. Ở palate, precision tăng 3.76 pp micro và 4.62 pp macro, đủ để F1 tăng dù recall giảm. Có thể giữ mạch nhận định gốc nếu nói rõ quan sát này thuộc hai cấu hình khác giới hạn input.

### 2.3. Chênh lệch trong phần diễn giải

| Dòng v2 | Phép so sánh | Micro (pp) | Macro (pp) | Đánh giá |
|---|---|---:|---:|---|
| L85, L507, L566 | Full − SUDO T5, F1 | +6.62 | +6.64 | Đúng, làm tròn khoảng 6.6 |
| L509 | w/o QA − Full, F1 | −11.02 | −11.20 | Đúng |
| L509 | w/o KE − Full, F1 | −0.43 | −0.34 | Đúng |
| L509 | Full − w/o KE, precision | −1.07 | −1.35 | Đúng |
| L509 | Full − w/o KE, recall | +1.97 | +1.97 | Đúng |
| L560 | w/o KE − Full, palate F1 | +1.81 | +1.74 | Đúng |
| L560 | w/o QA − Full, palate F1 | −20.77 | −21.83 | Đúng |
| L560 | w/o QA − Full, aroma F1 | −10.58 | −11.78 | Đúng |

### 2.4. Số lượt, seed, độ lệch chuẩn và kiểm định

**L387, L448 và L455 chưa có đủ bằng chứng cho tuyên bố trung bình 5 lượt của mỗi phương pháp.** Khi review lần đầu, ba vị trí này ghi 10 lượt. Dữ liệu đối chiếu nằm ở Inventory L30–33, L73–76, L105–112, L123–130 và HTML L657–670.

| Full 512, WuP 0.8 | Micro-F1 Test | Macro-F1 Test |
|---|---:|---:|
| v6, chưa xác nhận seed | 63.41 | 63.97 |
| s40 | 59.57 | 60.00 |
| s41 | 60.68 | 61.27 |
| s43 | 61.90 | 62.56 |
| s44 | 59.65 | 60.11 |

Thống kê mô tả tính từ điểm Test đã làm tròn, sử dụng độ lệch chuẩn mẫu (`ddof=1`). Nhóm 5 lượt dựa trên phân loại cấu hình của Handoff, chưa xác nhận 5 seed độc lập.

| Cấu hình | Số lượt | Micro-F1 (%) | Macro-F1 (%) |
|---|---:|---:|---:|
| Full 512, gồm v6 và bốn seed tường minh | 5 | 61.04 ± 1.63 | 61.58 ± 1.69 |
| Full 512, chỉ s40/41/43/44 | 4 | 60.45 ± 1.09 | 60.985 ± 1.20 |
| w/o KE 512, v12, s43 | 1 | 61.59 | 62.16 |
| w/o KE 880, Git | 1 | 62.98 | 63.63 |
| w/o QA 512, v8 | 1 | 52.39 | 52.77 |

- Điểm v6 là cao nhất trong nhóm 5 lượt. Trung bình 61.04 / 61.58 khác 63.41 / 63.97 đang in ở hàng Full. Inventory L105 không ghi seed v6. Seed 42 ở v13 thuộc FLAN-T5. Cần log của chính Full trước khi gán v6 cho seed 42.
- Inventory L90 nhắc 64.08 / 64.68 cho T5 và 47.55 / 47.72 cho FLAN-T5. Các số này khác bản gốc lẫn v2 và chưa có danh sách lượt để tái lập trung bình. Không dùng chúng để điền placeholder.
- Chỉ xác định được **một cặp seed tường minh cùng giới hạn 512**. Ở s43, Full đạt 61.90 / 62.56, w/o KE đạt 61.59 / 62.16, chênh lệch Full trừ w/o KE là **+0.31 / +0.40 pp**. Còn phải xác nhận prompt và seed mà Trainer thực sự sử dụng.
- Mỗi nhóm chỉ có một lượt thì SD mẫu chưa xác định. Một cặp seed chưa đủ cho suy luận về độ ổn định giữa seed. **Chưa có p-value có ý nghĩa để báo cáo.** Thêm 2–3 cặp có thể giúp đánh giá sơ bộ. Tổng số lượt được công bố phải khớp số quan sát thực tế ở từng hàng.
- Khi đủ seed ghép cặp, đề xuất kiểm định hoán vị ghép cặp hai phía trên chênh lệch F1, xác định Macro-F1 là chỉ số chính. Nếu chỉ có prediction theo mẫu, có thể bootstrap ghép cặp theo 41 user của Test, giữ nguyên các cặp review thuộc cùng user. Báo rõ bootstrap đo bất định theo mẫu cho checkpoint cố định, còn SD giữa seed đo biến thiên huấn luyện.
- **Khung câu L509** cần ghi số lượt từng nhóm, mean ± SD, số seed ghép được, tên kiểm định và p-value nếu hợp lệ. Cụm `indicating that ... Knowledge Enrichment provides a modest, recall-oriented complement` kết luận trước khi có thống kê. Tách câu kết luận khỏi placeholder và viết theo bằng chứng sau khi tổng hợp.

### 2.5. Độ dài input và phạm vi ablation KE

| Thuộc tính | Full v6 | w/o KE đang dùng | w/o KE v12 |
|---|---|---|---|
| Input tối đa | 512 | **880** | 512 |
| Seed tường minh | Chưa rõ | Chưa rõ | 43 |
| Aspect definitions | Có | Không | Không |
| WordNet cues | Có | Không | Không |
| Macro-F1 Test | 63.97 | 63.63 | 62.16 |
| Palate Macro-F1 | 55.22 | 56.96 | 52.31 |

Inventory L21, L47, L84, L111, L129 và HTML L227–228 xác nhận hai yếu tố gây nhiễu ở L387 và L442. Giới hạn input thay đổi từ 512 sang 880. Ngoài ra, code bỏ cả định nghĩa aspect và cues, trong khi mô tả chỉ nói bỏ cues. Muốn tách riêng đóng góp của WordNet cần giữ lại định nghĩa, chỉ dẫn, quy tắc NULL, độ dài, seed và cấu hình huấn luyện.

Nếu dùng v12 cùng 512 tokens để so mô tả với v6, Macro-F1 của palate giảm từ 55.22 xuống 52.31. Hai lượt này chưa xác nhận cùng seed. Với cặp s43, Micro-F1 palate tăng từ 51.83 lên 51.99 (+0.16 pp) nhưng Macro-F1 giảm từ 52.85 xuống 52.31 (−0.54 pp). Có thể giữ kết quả 880 trong phân tích lịch sử, kèm giới hạn khi suy rộng.

### 2.6. Vì sao precision giảm — L509

Test có 1.062 nhãn active trên 1.640 vị trí. Từ số nhãn và P/R đã làm tròn, suy ra các tổng sau theo quy tắc ở L165–199.

| Cấu hình | TP | FP | FN |
|---|---:|---:|---:|
| Full v6 | 688 | 420 | 374 |
| w/o KE 880 | 667 | 389 | 395 |
| Full − w/o KE | +21 | +31 | −21 |

Full dự đoán đúng thêm 21 nhãn active và tạo thêm 31 FP. Điều này giải thích về mặt số học vì sao recall tăng và precision giảm. Các tổng chưa phân biệt lỗi `NULL → active` với nhầm lẫn giữa ba lớp active. L509 nên dùng `may reflect` hoặc `may be explained by` thay cho `arises because` cho tới khi có ma trận nhầm lẫn hoặc đối chiếu prediction.

### 2.7. Tách tác động của câu hỏi — L442, L509, L681–704

Bản thảo trình bày hai phần mở đầu sau.

```text
Full     Question: Which beer review is better for each aspect?
w/o QA   Compare [Review A] [SEP] [Review B]
```

Inventory L105, L107, L123 và L125 xác nhận v6/v8 cùng T5-large, WuP 0.8, 512 tokens, LR 3e-4 và checkpoint 3120. V8 đạt 52.39 / 52.77 trên Test. Không nhầm với v7 lỗi thiếu f-string hoặc run Git 880 tokens đạt 52.79 / 53.14.

Notebook `wup-wordnet/notebooks/phuoc/26-06-no-qa.ipynb` tại `eda48fd`, cell 5, bỏ cả `score:` và `Answer:`. Đây là lượt 880 khác v8. Cần xem đầy đủ source v8 để biết có giữ quy tắc NULL và output schema. Code tham chiếu `phuoc-code-22-07.ipynb` còn dùng câu `Question: Which the beer review is better for each aspect ?` và cách diễn đạt score khác Appendix A. Nếu trình bày mẫu đã biên tập, nên ghi rõ và cung cấp chuỗi nguyên văn của lượt thực nghiệm.

Chênh lệch −11.02 / −11.20 pp là đúng. Các cụm `primary contributor` và `confirming ... essential` ở L509, L560 và kết luận L566 vượt mức bằng chứng nếu nhiều phần prompt thay đổi cùng lúc.

### 2.8. So sánh với SUDO và khả năng tái lập

Cấu hình L311–375 được đối chiếu với `baseline/original/lm-based-model/sudo-t5-large.ipynb` tại `eda48fd`, cells 6, 10, 13–14 và [SUDO Appendix D](https://arxiv.org/pdf/2601.13575#page=12). Bài nguồn ghi LR mặc định 2e-4 và T5 tối đa 880. Các chi tiết LoRA, batch theo thiết bị và parser lấy từ notebook.

| Tham số | Proposed | SUDO T5 theo notebook |
|---|---|---|
| Backbone | google-t5/t5-large | google-t5/t5-large |
| LoRA rank / alpha | 16 / 16 | 8 / 16 |
| Target modules / dropout | q, v / 0.05 | q, v / 0.05 |
| Learning rate | 3e-4 | 2e-4 |
| Weight decay | 0.01 | 0.01 |
| Input / Target / Generation | 512 / 20 / 40 | 880 / 50 / 50 |
| FP16 | True | False |
| Batch mỗi thiết bị / gradient accumulation | 2 / 4 | 2 / 4 |
| Epochs | 15 | 15 |
| Chọn checkpoint | Val Macro-Class F1 cao nhất | Val Macro-Class F1 cao nhất |

- **L381** — `We adjust only ...` bỏ sót chênh lệch target length, generation length và định dạng output. Baseline dùng `Compare ... [SEP] ...` cùng chuỗi cặp khóa–giá trị, còn phương pháp đề xuất sinh tên aspect xen kẽ nhãn.
- **L438, L507** — Cần nói rõ chưa chạy lại T5 mạnh nhất dưới cấu hình của nhóm. Chênh lệch 6.64 pp Macro-F1 còn bao gồm khác biệt hyperparameters và cách tổng hợp số lượt.
- **HTML L284** — Ghi LR 1e-4 và input 512 cho SUDO T5, trái với notebook và Appendix D. Giữ LR 2e-4 và input 880 như v2. Dẫn riêng nguồn notebook cho rank và các thiết lập đặc thù.
- **L282** — 4.718.592 tham số LoRA chia cho khoảng 737,7 triệu tham số backbone cho tỷ lệ xấp xỉ 0,64% theo Inventory L26. Không có tuyên bố tiết kiệm thời gian thiếu bằng chứng. Nên ghi rõ batch hiệu dụng của Proposed là 2 × 4 × 2 GPU = 16.
- **L248–276** — Bản thảo mô tả seed sets thủ công, chọn duy nhất một aspect theo argmax và lấy top-4. Trong `wup-wordnet/notebooks/phuoc/phuoc-code-22-07.ipynb`, cell 7, code tạo seed từ định nghĩa, cho phép một từ vượt ngưỡng ở nhiều aspect rồi hợp các tập từ. [Notebook audit L318–393](kaggle_runs/paper1_truncation_audit_kaggle.ipynb#L318) cũng dùng cách này. Cần xác minh chính code v6 trước khi chốt mô tả §4.3.
- **L387** — Đã ghi Kaggle T4 ×2, cắt bên phải, greedy tối đa 40 tokens, chọn checkpoint theo Validation Macro-F1 và xử lý nhãn lỗi. Giới hạn 512 chỉ áp dụng đúng các lượt dùng 512. [Parser tham chiếu L715–727](kaggle_runs/paper1_truncation_audit_kaggle.ipynb#L715) khởi tạo mỗi nhãn bằng 2, đọc từng cặp token và chuyển giá trị bằng `float`. Số ngoài miền nhãn vẫn có thể được chấp nhận. Không nên khẳng định mọi dự đoán malformed đều về NULL nếu chưa xác minh parser của lượt chạy.

### 2.9. Baseline Qwen — L434, L487–489, L729–798

V2 đã sửa tên `Qwen3-1.5B` thành `Qwen2.5-1.5B-Instruct`, bổ sung hai ví dụ cố định và schema JSON, bỏ dấu `*` của kết quả tự chạy. Lượt cần truy vết là `twinhter/llm-sudo-rait-2-diagnosis`, c17, k=0 theo Inventory L137–159 và HTML L300–306.

| Hạng mục | Bằng chứng và việc cần bổ sung |
|---|---|
| Checkpoint | Ghi đủ `Qwen/Qwen2.5-1.5B-Instruct`. |
| Fine-tuning | Inventory L148 ghi QLoRA 4-bit. L434 chỉ ghi LoRA. |
| Few-shot | Hai ví dụ cố định khai báo trong code, theo thứ tự Example 1 → Example 2 → cặp truy vấn. `use_default_examples=True`, k=0, không truy xuất. Nêu nguồn hoặc cách chọn nếu có bằng chứng. |
| Training | Inventory L142 ghi r=16, α=32, dropout 0.05, áp dụng cho q/k/v/o/gate/up/down_proj, LR 1e-4, batch 1, tích lũy 16, 3 epochs, warmup 0.05, weight decay 0.01, seed 42, chọn theo `eval_loss`. |
| Độ dài | Inventory L148 ghi max_len 2048 và max_review_len 3072. Xác minh đơn vị token/ký tự và cấu hình thực tế của c17 trước khi điền. |
| Generation | Inventory ghi greedy. Code RAIT tham chiếu dùng `num_beams=3`, `max_new_tokens=64`, `early_stopping=True`. Chưa đủ căn cứ gán bộ tham số đó cho c17. |
| Parsing | Cần ghi cách trích JSON, ánh xạ `null → 2`, xử lý khóa thiếu, giá trị ngoài miền và output lỗi. |
| Mẫu prompt | Appendix B đã chuẩn hóa khoảng trắng, ký hiệu và xuống dòng so với ví dụ trong Git. Cần phân biệt bản trình bày dễ đọc với prompt nguyên văn. |
| Split | **Validation 420 pairs, 1.075 nhãn active**. L446 nói tất cả model dùng Test. Cần tách kết quả Val hoặc đánh giá lại trên Test 410 pairs. |

Đã đọc các notebook trong `baseline/notebooks/rait/`, gồm `llm-sudo-rait-2.ipynb`, `llm-sudo-rait-2-diagnostics.ipynb` và `llm-sudo-rait-2-diagnosis-31-05.ipynb`. Run Git k=0 tại c18 đạt 60.21 / 60.77, khác 60.28 / 60.84 của Kaggle diagnosis c17. Không ghép tham số của hai phiên bản khi chưa kiểm tra đúng cell.

### 2.10. Dữ liệu, nhãn, văn phong và tài liệu tham khảo

- **L131–142** — Table I phân biệt đúng Neutral (hai review có đề cập nhưng không có ưu tiên rõ) và NULL (ít nhất một review thiếu đề cập). Giữ phần giải thích tập trung ở đây. T5 dùng token 2 cho NULL.
- **L165–199** — Công thức Micro/Macro-F1 phù hợp evaluator. Đánh giá ba lớp −1, 0, 1. Active dự đoán thành NULL đóng góp FN, NULL dự đoán thành active đóng góp FP, NULL đúng không thêm TP.
- **L398–427** — CSV gốc xác nhận 3.320/420/410 pairs, tổng 4.150, lần lượt 332/42/41 user, không có user trùng giữa các split. Toàn bộ 16 ô phân bố nhãn khớp. Trung bình 95.5/93.5/104.3 từ mỗi review được tái lập khi đếm bằng biểu thức `\b\w+\b`. L413 nên nói rõ NULL phổ biến nhất khi gộp chung, riêng taste chỉ có 527 NULL.
- **L252** — Đã bổ sung phần định nghĩa synset. Câu bắt đầu bằng `Since`, sau đó dùng `let` và chuyển sang mệnh đề lấy giá trị lớn nhất còn gượng. Nên tách thành hai câu.
- **L110, L586** — [Ganapathibhotla và Liu (2008)](https://aclanthology.org/C08-1031/) tập trung xác định thực thể được ưu tiên. Cụm `extended to comparative relation extraction` chưa phản ánh đúng trọng tâm.
- **L580–627** — Không phát hiện khóa trích dẫn thiếu. Đã cập nhật đúng [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115). Tên model trong phần so sánh, bảng và phụ lục đã thống nhất.

## 3. Kiểm tra LaTeX và highlight vàng

### 3.1. Tính toàn vẹn của bản gốc và trạng thái biên dịch

Bản gốc có cùng Git blob hash `b1a50933deb3db93f6cc6eace286c4c572b7545f` trước và sau vòng review. File ở trạng thái untracked, nên không có bản trong HEAD để xác nhận lịch sử trước vòng này.

| Phiên bản | SHA-256 |
|---|---|
| Bản gốc giữ nguyên | `0fc984583caf193b6cbcf6311da15350875990e8b6060bdf41ce478c210a6a7d` |
| V2 khi review, ghi 10 lượt | `4583c7f50cb13ad609ad028a9745ec475d9d354804d4456590542f79297aef9d` |
| V2 trước sửa LaTeX, ghi 5 lượt | `b26dfa70cb85c73d727a8265117ff48bd119b161cfc7ef72ca31a407389e0439` |
| V2 sau sửa LaTeX và biên dịch thành công | `45c04d2659b9b00e6d0dc885f685a17dcaa8aa12aa549b2fe41d674b355d5954` |

Vòng đầu chỉ kiểm tra tĩnh. Sau khi tác giả yêu cầu ưu tiên sửa lỗi, đã sửa trực tiếp v2 và biên dịch thành công bằng trình soạn thảo Codex với `\revisionhighlighttrue`. Không thay đổi điểm thực nghiệm, prompt hoặc kết luận trong bước sửa lỗi. Chưa xác nhận riêng trên Overleaf hoặc ở chế độ tắt highlight.

| Dòng hiện tại | Lỗi hoặc cảnh báo | Cách xử lý |
|---|---|---|
| L52–56, L209, L222, L241 | Thiếu `pipeline_fig1.pdf`, `fig2_prompt.pdf` và `fig3_wordnet.pdf`. Trình biên dịch dừng ở hình đầu tiên. | `\paperfigure` kiểm tra file, dùng hình thật nếu có, hiển thị khung tạm có tên file khi thiếu. Giữ caption và label. Cần có đủ hình trước khi nộp. |
| L133 | Table I tràn cột 13.49 pt trong lần biên dịch đầu. | Giảm cỡ chữ và khoảng cách cột riêng bảng này. |
| L509, L560 | `Missing \endcsname inserted` tại `\ref` trong `\rev`. | Bọc hai tham chiếu bằng `\mbox{\ref{...}}`. |
| L560 | `Package soul Error: Reconstruction failed` ở đoạn so sánh palate. | Đổi hai khoảng trắng điều khiển sau `vs.` thành `vs.~` trong vùng tô vàng. |

### 3.2. Các phần thay đổi còn thiếu highlight

Danh sách dựa trên diff với bản gốc, đã cập nhật số dòng sau sửa LaTeX. Ưu tiên phần nội dung mới, tên mục và prompt. Các thay đổi định dạng cũng được liệt kê để tác giả áp dụng quy ước “mọi sửa đổi đều tô vàng”.

| Dòng v2 | Nội dung cần đánh dấu |
|---|---|
| L95 | Chữ nghiêng mới cho fruit, malt, sweetness, bitterness. |
| L107 | `Related work` đổi thành `Related Work`. |
| L180 | Bổ sung `$c \in \mathcal{C}$`. |
| L242 | Đổi chữ hoa/thường trong caption `Lexical Knowledge Enrichment pipeline`. |
| L248 | Đổi định dạng tên các aspect ở phần liệt kê seed sets. |
| L250 | Bổ sung `\cite{wordnet}`. |
| L252 | Bổ sung từ `lexical` trước `similarity`. |
| **L256, L258, L264** | Viết lại các câu giải thích công thức WuP, relevance và cách chọn aspect. |
| **L276** | Bổ sung `$a \in \mathcal{A}$`, `retained` và đổi thành `highest-scoring unique cues`. |
| L278, L282 | Đổi capitalization tiêu đề LoRA và bổ sung `($q$, $v$)`. |
| L294 | Đổi cấp `\section` thành `\subsection`. |
| L323, L329 | Rút gọn `gradient accumulation steps` và `generation`. |
| L411 | Đổi định dạng tên aspect và bổ sung `thereby preventing ...`. |
| L434 | Thêm trích dẫn T5 ngoài `\rev`. |
| L448 | Từ `three` được thêm ngoài vùng đánh dấu. |
| **L451** | Tiêu đề mới `Results and Analysis`. |
| L464–465, L495 | Đổi định dạng header và dấu gạch trước w/o Knowledge Enrichment. |
| L518–524 | Đổi Model thành Method, Micro/Macro-Average thành Micro/Macro-Averaged, F1-score thành F1. |
| L558, L560, L566 | Một số tên aspect và từ ví dụ mới được in nghiêng. |
| L610 | URL spaCy mới thêm nằm ngoài `\rev`. |
| L661 | Bổ sung ký hiệu hai review và chữ nghiêng tên aspect. |
| **L700–702** | Sửa định nghĩa score 0 trong prompt T5 chưa có nền vàng. |
| **L729, L748–794** | Tiêu đề Appendix B và toàn bộ prompt Qwen mới chưa có nền vàng. |

`revblock` đã khai báo tại L40 nhưng chưa được dùng trong các khối `Verbatim`. Nên sử dụng cơ chế tô nền block có thể tắt bằng cùng cờ highlight, tránh bọc trực tiếp môi trường verbatim trong `\rev`. Các thay đổi thuần khoảng trắng toán học ở L150, L154, L231, L274 và L286 không tạo khác biệt nội dung hiển thị.

### 3.3. Rà soát kỹ thuật và rủi ro còn lại

| Hạng mục | Kết quả |
|---|---|
| Cờ highlight | `\revisionhighlighttrue` đang bật ở L23. Có `\rev`, `\revmath`, `\revcell`, `\revrow` và nhánh tắt màu. |
| Ngoặc và môi trường | Cân bằng sau khi loại phần comment và nội dung Verbatim. |
| Label và tham chiếu | 15 label duy nhất, không thấy khóa thiếu hoặc trùng trong phần hoạt động. Caption và tham chiếu hình hợp lệ ở source. |
| Tài liệu tham khảo | 15 khóa `\bibitem`, đều được sử dụng, không thấy khóa `\cite` thiếu. |
| Ký tự | Không phát hiện ký tự non-ASCII trong source v2. |
| `soul` | Hai lỗi đã được tái hiện và sửa ở L509, L560. Duy trì cách bảo vệ nội dung phức tạp theo [tài liệu soul-ori](https://mirror.latigo.net/ctan/macros/generic/soul/soul-ori.pdf). |
| `colortbl` và `multirow` | L542–552 dùng `\multirow{-4}` ở dòng cuối để giảm nguy cơ nền che chữ. Cần xem PDF để xác nhận hiển thị. |
| `\revmath` | Các công thức dài trong `\colorbox` ở L169–196, L254 có nguy cơ tràn cột IEEE. Cần kiểm tra trực quan. |
| Phạm vi xác nhận | Biên dịch thành công với highlight bật trên Codex. Chưa đánh giá đồ họa, độ phủ màu thực tế của PDF, chế độ clean hoặc khả năng biên dịch riêng trên Overleaf. |

### 3.4. Số thứ tự bảng và vị trí phân tích

V2 có thêm caption riêng cho cấu hình SUDO. Thứ tự của bảy bảng đang hoạt động như sau.

| Bảng | Nội dung | Label |
|---|---|---|
| I | Định nghĩa nhãn | `tab:label_definition` |
| II | Hyperparameters của Proposed | `tab:hyperparameters` |
| III | Hyperparameters của SUDO T5 | `tab:sudo_hyperparameters` |
| IV | Thống kê dữ liệu | `tab:dataset_statistics` |
| V | Phân bố nhãn | `tab:label_distribution` |
| VI | Kết quả tổng thể | `tab:overall_results` |
| VII | Kết quả từng aspect | `tab:aspect_results` |

**Bảng 5 và 6 trong yêu cầu reviewer nay là Table VI và VII.** Cần cập nhật thư trả lời reviewer. Bảng theo aspect ở L511–556 nằm ngay trước phân tích L558–560 trong source. `table*` với tùy chọn `[t]` vẫn có thể nổi sang trang sau.

## 4. Danh sách sửa ưu tiên

### Must-fix — Trước khi gửi reviewer

- [ ] **L387, L448, L455, L509** — Đối chiếu số lượt và seed thực sự có log cho từng phương pháp. Loại tuyên bố trung bình chưa có bằng chứng. Đồng bộ abstract, bảng, phân tích và kết luận. Báo mean ± SD và kiểm định chỉ khi dữ liệu cho phép.
- [ ] **L442, L495–497, L542–546** — Công khai w/o KE dùng 880 tokens và bỏ cả definitions. Bổ sung đối chứng cùng 512 tokens, cùng definitions nếu muốn tách tác động riêng của WordNet. Giới hạn nhận xét palate theo đúng cấu hình.
- [ ] **L446, L487–489** — Đánh giá Qwen trên Test hoặc tách khỏi bảng Test và ghi rõ Validation.
- [ ] **L442, L509, L560** — Kiểm tra prompt v8 nguyên văn, quy tắc NULL, output schema và seed. Hạ mức kết luận nhân quả khi chưa kiểm soát hết biến.
- [ ] **L248–276, L387** — Khớp mô tả thuật toán KE, parser, cắt input và chọn checkpoint với code thực của v6.
- [ ] **L381, L438, L507** — Nêu các khác biệt cấu hình và giới hạn do chưa chạy lại SUDO T5 cùng điều kiện.
- [ ] **L434, L729–798** — Bổ sung cấu hình Qwen đúng phiên bản c17, nhất là quantization, cách chọn ví dụ, decoding và parsing.
- [ ] **Highlight và PDF** — Hoàn thiện mục 3.2, kiểm tra bản bật/tắt highlight và thay các khung tạm bằng đủ ba hình trước khi nộp.
- [x] **Lỗi chặn biên dịch** — Đã xử lý file hình thiếu, tham chiếu và khoảng trắng trong `soul`. Trình biên dịch của Codex xác nhận thành công với highlight bật.

### Nice-to-have — Hoàn thiện trình bày

- [ ] Tách câu L252 và chỉnh mô tả related work ở L110.
- [ ] Ghi rõ per-device batch và effective batch size 16 của Proposed.
- [ ] Báo tỷ lệ prompt bị cắt, vị trí bị cắt và phần bằng chứng mất đi nếu có kết quả audit thực tế.
- [ ] Cập nhật số bảng trong response letter và kiểm tra vị trí Table VII trên PDF.

**Kết luận** — Số học của các lượt lịch sử và chiều tăng F1 của palate trong bảng hiện tại đều khớp. Việc cần giải quyết trước khi gửi phản biện là truy vết từng hàng về đúng lượt chạy, đúng split và đúng điều kiện so sánh. Kết quả biên dịch thành công chỉ xác nhận phần kỹ thuật LaTeX.
