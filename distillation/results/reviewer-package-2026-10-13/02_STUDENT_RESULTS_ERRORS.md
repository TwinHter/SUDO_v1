# 02 — Kết quả Student, lỗi và chi phí

Đây là một phần của bộ báo cáo SUDO để AI review, cập nhật 13/10/2026. Toàn bộ bằng chứng cần dùng được viết trực tiếp trong các Markdown đính kèm; không có hyperlink hay yêu cầu mở dataset/notebook/checkpoint. Chỉ dùng các con số và nội dung đã ghi; thông tin thiếu được đánh dấu, không suy đoán. R01–R17 là mã run thống nhất trong cả năm file.


## 6. Toàn bộ kết quả V2/V3 đã chạy

| Run | Version | Teacher | Student | Strategy | Ngày UTC | Epoch max/best | Val F1 best | Test P macro | Test R macro | Test Macro F1 | Micro F1 | Acc main | Acc all | Pair exact |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R01 | V2 | 8B | 0.6B | label-first | 2026-10-12 | 5/3 | 0.6546 | 0.6905 | 0.6821 | 0.6839 | 0.6801 | 0.6855 | 0.7659 | 0.3512 |
| R02 | V2 | 8B | 0.6B | rationale | 2026-10-12 | 5/4 | 0.6700 | 0.6552 | 0.6520 | 0.6509 | 0.6478 | 0.6573 | 0.7402 | 0.3171 |
| R03 | V2 | 8B | 1.7B | label-first | 2026-10-03 | 3/2 | 0.6949 | 0.7010 | 0.6685 | 0.6840 | 0.6772 | 0.6638 | 0.7591 | 0.3537 |
| R04 | V2 | 8B | 1.7B | rationale | 2026-09-29 | 3/3 | 0.6822 | 0.6921 | 0.6797 | 0.6848 | 0.6792 | 0.6798 | 0.7634 | 0.3561 |
| R05 | V2 | 14B | 0.6B | label-first | 2026-10-11 | 5/4 | 0.6525 | 0.6627 | 0.6704 | 0.6663 | 0.6598 | 0.6648 | 0.7500 | 0.3317 |
| R06 | V2 | 14B | 0.6B | rationale | 2026-10-11 | 5/5 | 0.6666 | 0.6626 | 0.6471 | 0.6536 | 0.6472 | 0.6469 | 0.7409 | 0.3195 |
| R07 | V2 | 14B | 1.7B | label-first | 2026-10-12 | 3/3 | 0.6659 | 0.6553 | 0.6567 | 0.6547 | 0.6487 | 0.6563 | 0.7427 | 0.3244 |
| R08 | V2 | 14B | 1.7B | rationale | 2026-10-11 | 3/3 | 0.6901 | 0.6741 | 0.6733 | 0.6735 | 0.6670 | 0.6667 | 0.7549 | 0.3415 |
| R09 | V3 | 8B | 0.6B | label-first | 2026-10-12 | 5/3 | 0.6528 | 0.6776 | 0.6618 | 0.6683 | 0.6632 | 0.6601 | 0.7549 | 0.3732 |
| R10 | V3 | 8B | 0.6B | rationale | 2026-10-03 | 3/3 | 0.6434 | 0.6484 | 0.6346 | 0.6406 | 0.6355 | 0.6337 | 0.7360 | 0.3049 |
| R11 | V3 | 8B | 1.7B | label-first | 2026-10-03 | 3/2 | 0.6800 | 0.6928 | 0.6928 | 0.6928 | 0.6871 | 0.6874 | 0.7707 | 0.3512 |
| R12 | V3 | 8B | 1.7B | rationale | 2026-10-03 | 3/2 | 0.6903 | 0.6775 | 0.6783 | 0.6775 | 0.6704 | 0.6723 | 0.7555 | 0.3293 |
| R13 | V3 | 14B | 0.6B | label-first | 2026-10-12 | 5/4 | 0.6580 | 0.6634 | 0.6664 | 0.6645 | 0.6592 | 0.6638 | 0.7476 | 0.3268 |
| R14 | V3 | 14B | 0.6B | rationale | 2026-10-09 | 3/3 | 0.6414 | 0.6586 | 0.6470 | 0.6515 | 0.6463 | 0.6478 | 0.7415 | 0.3171 |
| R15 | V3 | 14B | 0.6B | rationale | 2026-10-10 | 5/5 | 0.6649 | 0.6660 | 0.6578 | 0.6588 | 0.6533 | 0.6620 | 0.7415 | 0.3098 |
| R16 | V3 | 14B | 1.7B | label-first | 2026-10-09 | 3/3 | 0.6801 | 0.6877 | 0.6893 | 0.6884 | 0.6827 | 0.6836 | 0.7652 | 0.3390 |
| R17 | V3 | 14B | 1.7B | rationale | 2026-10-09 | 3/3 | 0.6808 | 0.7023 | 0.7090 | 0.7053 | 0.6987 | 0.7053 | 0.7720 | 0.3463 |

Kết quả Macro-class F1 cao nhất quan sát được: **1.7B Rationale V3 ← 14B, F1 = 0,7053**. Pair-exact cao nhất: **0.6B Label-First V3 ← 8B, 0,3732 = 153/410 pairs đúng đủ bốn labels**. Hai tiêu chí chọn hai cấu hình khác nhau. Nếu mục tiêu là đúng cả bốn targets trên mỗi pair, không nên chỉ dùng headline F1. Checkpoint vẫn chọn bằng validation policy, không theo test.

### 6.1. Lịch sử V0/V1: bối cảnh, không ablation causal

| Run lịch sử | Main MacroF1 | Giới hạn so sánh |
|---|---|---|
| Baseline V0 no-enrichment25/06 | 0.6363 | Metric được xác nhận từ notebook output; architecture/settings/run budget không matched với matrix distillation |
| Rationale V1 8B explanation,19/09 | 0.6183 | Metric recovered; pipeline/input/targets khácV2 |
| Label-First V1 8B explanation,19/09 | 0.5148 | Metric recovered; chưa có replay/weighted objective nhưV2 |
| Rationale V1 14B explanation | 0.5674 | Report recovered; thiếu epoch/training provenance đầy đủ |
| Rationale V1 run16/09 | 0.6319 raw | Four-class evaluator cũ, không rank chung với main three-class policy |

Label-First V1 → V2 1.7B/8B tăng từ 0,5148 lên 0,6840 (+16,92 điểm), nhưng đồng thời thay supervision, replay, weighting và behavior khác. Không thể phân bổ mức tăng cho từng fix riêng. Baseline V0 → best V3 tăng 6,90 điểm là so sánh lịch sử; còn khác architecture/settings, nên chưa phải effect riêng của distillation.

## 7. Phân tích đầy đủ từng aspect và class

Các bảng dưới liệt kê **đủ 17 runs**, bao gồm R14 (3 epochs) và R15 (5 epochs) của cùng cấu hình Rationale V3 0.6B/14B. Các bảng comparison ở phần 8 dùng run gần nhất R15 để tránh đếm hai lần một cấu hình. P/R là macro-class precision/recall của aspect; F1 là macro-class F1. R1/R2/SAME là F1 từng class. `M→C`: gold MISSING nhưng predicted non-MISSING; `C→M`: gold non-MISSING nhưng predicted MISSING. Gold support cố định như bảng dataset.

### 7.1. appearance

| Run | P macro | R macro | F1 macro | R1 F1 | R2 F1 | SAME F1 | M→C | C→M |
|---|---|---|---|---|---|---|---|---|
| R01 | 0.7182 | 0.7045 | 0.7082 | 0.7273 | 0.7308 | 0.6667 | 4 | 1 |
| R02 | 0.6724 | 0.6451 | 0.6531 | 0.6490 | 0.6800 | 0.6303 | 4 | 3 |
| R03 | 0.7196 | 0.7214 | 0.7205 | 0.8072 | 0.7160 | 0.6381 | 4 | 4 |
| R04 | 0.7159 | 0.7139 | 0.7137 | 0.7778 | 0.6968 | 0.6667 | 4 | 0 |
| R05 | 0.6677 | 0.6748 | 0.6704 | 0.7117 | 0.7101 | 0.5894 | 4 | 3 |
| R06 | 0.6582 | 0.6442 | 0.6490 | 0.6968 | 0.6624 | 0.5877 | 5 | 3 |
| R07 | 0.6838 | 0.6770 | 0.6790 | 0.7205 | 0.6883 | 0.6283 | 4 | 1 |
| R08 | 0.6750 | 0.6776 | 0.6748 | 0.6923 | 0.7229 | 0.6091 | 4 | 0 |
| R09 | 0.7168 | 0.7089 | 0.7123 | 0.7439 | 0.7355 | 0.6575 | 4 | 4 |
| R10 | 0.6771 | 0.6397 | 0.6523 | 0.6757 | 0.6711 | 0.6102 | 4 | 6 |
| R11 | 0.7253 | 0.7064 | 0.7133 | 0.7403 | 0.7389 | 0.6608 | 4 | 4 |
| R12 | 0.6984 | 0.6907 | 0.6930 | 0.7308 | 0.7205 | 0.6278 | 4 | 2 |
| R13 | 0.6914 | 0.6485 | 0.6592 | 0.7237 | 0.6143 | 0.6397 | 4 | 3 |
| R14 | 0.6781 | 0.6580 | 0.6650 | 0.6974 | 0.6835 | 0.6140 | 5 | 5 |
| R15 | 0.7051 | 0.6833 | 0.6875 | 0.7027 | 0.7097 | 0.6500 | 5 | 0 |
| R16 | 0.7308 | 0.7169 | 0.7209 | 0.7451 | 0.7421 | 0.6754 | 4 | 2 |
| R17 | 0.7313 | 0.7107 | 0.7165 | 0.7451 | 0.7320 | 0.6723 | 4 | 1 |

Observed range **0.6490–0.7209**. Cao nhất: R16: V3, T14B, S1.7B, label-first. Thấp nhất: R06: V2, T14B, S0.6B, rationale.

V3 0.6B Label-First với Teacher 14B thấp hơn 8B **5,31 điểm appearance**, nhưng cao hơn **6,70 điểm palate**. Đây là trade-off theo aspect, không giảm đồng loạt. Teacher V2 ID 11 cho thấy appearance evidence có thật bị ghi NONE. Source grounding V3 không tự xác nhận preference/sentiment; màu đơn thuần không mặc nhiên thể hiện review được ưu tiên. Chưa có audit sentiment toàn corpus để định lượng lỗi này.

### 7.2. aroma

| Run | P macro | R macro | F1 macro | R1 F1 | R2 F1 | SAME F1 | M→C | C→M |
|---|---|---|---|---|---|---|---|---|
| R01 | 0.7424 | 0.7126 | 0.7227 | 0.7007 | 0.7500 | 0.7173 | 12 | 8 |
| R02 | 0.6929 | 0.7154 | 0.7034 | 0.7273 | 0.7018 | 0.6812 | 21 | 9 |
| R03 | 0.7681 | 0.6896 | 0.7197 | 0.7606 | 0.7083 | 0.6903 | 12 | 22 |
| R04 | 0.7308 | 0.7059 | 0.7153 | 0.7534 | 0.6990 | 0.6933 | 15 | 15 |
| R05 | 0.7215 | 0.6991 | 0.7092 | 0.7338 | 0.6972 | 0.6964 | 14 | 16 |
| R06 | 0.7415 | 0.6991 | 0.7165 | 0.7313 | 0.7170 | 0.7013 | 14 | 17 |
| R07 | 0.7023 | 0.6929 | 0.6960 | 0.7101 | 0.6909 | 0.6870 | 14 | 10 |
| R08 | 0.6928 | 0.6821 | 0.6867 | 0.6993 | 0.6972 | 0.6637 | 16 | 15 |
| R09 | 0.7464 | 0.7071 | 0.7223 | 0.7347 | 0.7327 | 0.6996 | 12 | 15 |
| R10 | 0.7453 | 0.7151 | 0.7287 | 0.7353 | 0.7455 | 0.7054 | 12 | 16 |
| R11 | 0.7335 | 0.7305 | 0.7319 | 0.7606 | 0.7130 | 0.7222 | 14 | 15 |
| R12 | 0.7310 | 0.6987 | 0.7138 | 0.7445 | 0.7091 | 0.6878 | 11 | 17 |
| R13 | 0.7447 | 0.7459 | 0.7429 | 0.7582 | 0.7736 | 0.6968 | 20 | 14 |
| R14 | 0.7282 | 0.6901 | 0.7065 | 0.7234 | 0.7115 | 0.6844 | 11 | 15 |
| R15 | 0.7133 | 0.7056 | 0.7049 | 0.7206 | 0.6916 | 0.7025 | 21 | 10 |
| R16 | 0.7302 | 0.7166 | 0.7231 | 0.7260 | 0.7455 | 0.6977 | 14 | 17 |
| R17 | 0.7291 | 0.7317 | 0.7290 | 0.7067 | 0.7778 | 0.7027 | 20 | 14 |

Observed range **0.6867–0.7429**. Cao nhất: R13: V3, T14B, S0.6B, label-first. Thấp nhất: R08: V2, T14B, S1.7B, rationale.

Aroma có **173/410 gold MISSING**. F1 cao nhất của aspect này là **0,7429**, thuộc 0.6B Label-First V3/14B. Điều này bác bỏ nhận định 14B yếu ở mọi aspect. Các từ “hoppy/fruity” cần ngữ cảnh smell/nose để được xem là aroma; không dùng keyword match làm semantic verdict.

### 7.3. palate

| Run | P macro | R macro | F1 macro | R1 F1 | R2 F1 | SAME F1 | M→C | C→M |
|---|---|---|---|---|---|---|---|---|
| R01 | 0.6406 | 0.5832 | 0.5992 | 0.6593 | 0.5474 | 0.5909 | 22 | 22 |
| R02 | 0.6059 | 0.6376 | 0.6207 | 0.6545 | 0.5941 | 0.6135 | 24 | 12 |
| R03 | 0.6242 | 0.5697 | 0.5953 | 0.6857 | 0.5859 | 0.5143 | 18 | 36 |
| R04 | 0.6122 | 0.6146 | 0.6124 | 0.6408 | 0.6214 | 0.5750 | 24 | 20 |
| R05 | 0.6263 | 0.6553 | 0.6397 | 0.6542 | 0.6796 | 0.5854 | 25 | 13 |
| R06 | 0.5773 | 0.5702 | 0.5731 | 0.6481 | 0.5361 | 0.5350 | 23 | 23 |
| R07 | 0.5602 | 0.5826 | 0.5697 | 0.6019 | 0.5794 | 0.5276 | 31 | 20 |
| R08 | 0.6238 | 0.6185 | 0.6211 | 0.6296 | 0.6471 | 0.5867 | 21 | 23 |
| R09 | 0.5808 | 0.5480 | 0.5618 | 0.6606 | 0.5055 | 0.5195 | 15 | 23 |
| R10 | 0.6018 | 0.5949 | 0.5981 | 0.6286 | 0.5962 | 0.5695 | 16 | 18 |
| R11 | 0.6164 | 0.6313 | 0.6229 | 0.6542 | 0.6239 | 0.5906 | 22 | 19 |
| R12 | 0.6429 | 0.6473 | 0.6441 | 0.6903 | 0.6186 | 0.6234 | 23 | 21 |
| R13 | 0.6192 | 0.6408 | 0.6288 | 0.6286 | 0.6606 | 0.5974 | 22 | 16 |
| R14 | 0.6111 | 0.6015 | 0.6049 | 0.6408 | 0.6061 | 0.5679 | 21 | 19 |
| R15 | 0.6183 | 0.6183 | 0.6161 | 0.6731 | 0.6122 | 0.5629 | 28 | 21 |
| R16 | 0.6249 | 0.6352 | 0.6279 | 0.6792 | 0.6250 | 0.5793 | 23 | 22 |
| R17 | 0.6174 | 0.6487 | 0.6312 | 0.6731 | 0.6545 | 0.5660 | 31 | 20 |

Observed range **0.5618–0.6441**. Cao nhất: R12: V3, T8B, S1.7B, rationale. Thấp nhất: R09: V3, T8B, S0.6B, label-first.

Palate có ít gold non-MISSING nhất (181), nhiều MISSING nhất (229), và F1 thấp nhất trong phần lớn cấu hình. Các ví dụ Teacher “good amount of head” và “nice ; 9.5% alcohol” cho thấy grounding chưa đủ để chọn mouthfeel evidence. Tuy vậy, V3 Label-First 0.6B/14B đạt palate 0,6288, cao hơn 8B 0,5618. Một thống kê quality tổng không giải thích được mọi aspect theo cùng chiều.

### 7.4. taste

| Run | P macro | R macro | F1 macro | R1 F1 | R2 F1 | SAME F1 | M→C | C→M |
|---|---|---|---|---|---|---|---|---|
| R01 | 0.6748 | 0.6909 | 0.6822 | 0.7105 | 0.6870 | 0.6490 | 12 | 2 |
| R02 | 0.6444 | 0.6265 | 0.6306 | 0.6545 | 0.6305 | 0.6066 | 13 | 7 |
| R03 | 0.6915 | 0.6602 | 0.6749 | 0.7210 | 0.6957 | 0.6081 | 4 | 18 |
| R04 | 0.6924 | 0.6678 | 0.6786 | 0.7054 | 0.7048 | 0.6258 | 5 | 11 |
| R05 | 0.6418 | 0.6514 | 0.6462 | 0.6463 | 0.7018 | 0.5906 | 11 | 6 |
| R06 | 0.6603 | 0.6512 | 0.6552 | 0.6840 | 0.6887 | 0.5928 | 8 | 8 |
| R07 | 0.6533 | 0.6528 | 0.6514 | 0.6727 | 0.6847 | 0.5968 | 8 | 1 |
| R08 | 0.6876 | 0.6866 | 0.6865 | 0.7296 | 0.7193 | 0.6105 | 7 | 11 |
| R09 | 0.6546 | 0.6519 | 0.6520 | 0.6857 | 0.6731 | 0.5973 | 10 | 9 |
| R10 | 0.5981 | 0.5993 | 0.5986 | 0.6009 | 0.6484 | 0.5467 | 12 | 10 |
| R11 | 0.6852 | 0.6866 | 0.6849 | 0.7206 | 0.7349 | 0.5993 | 4 | 5 |
| R12 | 0.6544 | 0.6677 | 0.6572 | 0.6818 | 0.7333 | 0.5563 | 15 | 7 |
| R13 | 0.6311 | 0.6422 | 0.6351 | 0.6426 | 0.6964 | 0.5663 | 11 | 9 |
| R14 | 0.6304 | 0.6324 | 0.6306 | 0.6352 | 0.6604 | 0.5962 | 13 | 6 |
| R15 | 0.6333 | 0.6263 | 0.6282 | 0.6520 | 0.6476 | 0.5849 | 11 | 6 |
| R16 | 0.6683 | 0.6771 | 0.6726 | 0.6975 | 0.7175 | 0.6027 | 8 | 5 |
| R17 | 0.7181 | 0.7217 | 0.7197 | 0.7404 | 0.7589 | 0.6598 | 6 | 6 |

Observed range **0.5986–0.7197**. Cao nhất: R17: V3, T14B, S1.7B, rationale. Thấp nhất: R10: V3, T8B, S0.6B, rationale.

Taste có **375 gold non-MISSING**, gồm 148 SAME; chỉ có 35 MISSING. Rationale V3 1.7B/14B đạt taste F1 **0,7197**, so với 8B **0,6572** (+6,26 điểm). Teacher V2 ID 13 lại bỏ taste evidence có thật. Evidence extraction không biểu diễn trực tiếp quan hệ ưu tiên; chưa có ablation giữ nguyên IDs để so extraction với relational explanation.

### 7.5. Class F1 tổng và thiên lệch output

| Run | R1 F1 | R2 F1 | SAME F1 | Pred R1 | Pred R2 | Pred SAME | Pred MISSING | Gold MISSING→class |
|---|---|---|---|---|---|---|---|---|
| R01 | 0.7049 | 0.6872 | 0.6596 | 284 | 287 | 508 | 561 | 50 |
| R02 | 0.6699 | 0.6514 | 0.6314 | 298 | 270 | 525 | 547 | 62 |
| R03 | 0.7461 | 0.6844 | 0.6216 | 320 | 266 | 434 | 620 | 38 |
| R04 | 0.7244 | 0.6865 | 0.6435 | 309 | 273 | 482 | 576 | 48 |
| R05 | 0.6834 | 0.6995 | 0.6159 | 312 | 311 | 455 | 562 | 54 |
| R06 | 0.6911 | 0.6608 | 0.6089 | 302 | 274 | 485 | 579 | 50 |
| R07 | 0.6817 | 0.6678 | 0.6146 | 296 | 295 | 496 | 553 | 57 |
| R08 | 0.6969 | 0.7041 | 0.6196 | 314 | 307 | 440 | 579 | 48 |
| R09 | 0.7068 | 0.6739 | 0.6242 | 339 | 257 | 456 | 588 | 41 |
| R10 | 0.6527 | 0.6632 | 0.6059 | 296 | 287 | 473 | 584 | 44 |
| R11 | 0.7231 | 0.7114 | 0.6439 | 324 | 298 | 441 | 577 | 44 |
| R12 | 0.7075 | 0.7059 | 0.6190 | 344 | 280 | 444 | 572 | 53 |
| R13 | 0.6859 | 0.6839 | 0.6238 | 333 | 281 | 463 | 563 | 57 |
| R14 | 0.6709 | 0.6667 | 0.6170 | 303 | 275 | 489 | 573 | 50 |
| R15 | 0.6829 | 0.6667 | 0.6267 | 289 | 272 | 529 | 550 | 65 |
| R16 | 0.7123 | 0.7119 | 0.6409 | 317 | 306 | 442 | 575 | 49 |
| R17 | 0.7227 | 0.7361 | 0.6571 | 316 | 297 | 469 | 558 | 61 |

Gold tổng: R1 = 326, R2 = 298, SAME = 438, MISSING = 578. Predicted count vượt support chưa tự động là bias xấu; cần xem FP/FN và F1. V2 Label-First/8B: Student 0.6B có R1 F1 thấp hơn 1.7B (0,7049 so với 0,7461), nhưng SAME cao hơn (0,6596 so với 0,6216). Đây là bù trừ đo được, không phải model nhỏ thắng trên mọi class.

### 7.6. Khả năng joint đủ bốn labels

| Run | Sai 0 | Sai 1 | Sai 2 | Sai 3 | Sai 4 | ≥2 sai /410 | Pair exact |
|---|---|---|---|---|---|---|---|
| R01 | 144 | 171 | 74 | 19 | 2 | 95 | 0.3512 |
| R02 | 130 | 166 | 88 | 20 | 6 | 114 | 0.3171 |
| R03 | 145 | 157 | 87 | 20 | 1 | 108 | 0.3537 |
| R04 | 146 | 160 | 85 | 18 | 1 | 104 | 0.3561 |
| R05 | 136 | 161 | 92 | 19 | 2 | 113 | 0.3317 |
| R06 | 131 | 161 | 94 | 20 | 4 | 118 | 0.3195 |
| R07 | 133 | 160 | 91 | 24 | 2 | 117 | 0.3244 |
| R08 | 140 | 166 | 77 | 26 | 1 | 104 | 0.3415 |
| R09 | 153 | 142 | 89 | 22 | 4 | 115 | 0.3732 |
| R10 | 125 | 166 | 94 | 21 | 4 | 119 | 0.3049 |
| R11 | 144 | 175 | 73 | 17 | 1 | 91 | 0.3512 |
| R12 | 135 | 171 | 85 | 16 | 3 | 104 | 0.3293 |
| R13 | 134 | 170 | 78 | 24 | 4 | 106 | 0.3268 |
| R14 | 130 | 162 | 95 | 20 | 3 | 118 | 0.3171 |
| R15 | 127 | 170 | 88 | 22 | 3 | 113 | 0.3098 |
| R16 | 139 | 178 | 74 | 17 | 2 | 93 | 0.3390 |
| R17 | 142 | 181 | 69 | 17 | 1 | 87 | 0.3463 |

Model F1 khoảng 0,70 vẫn có pair-exact khoảng 0,35. Best Macro model Rationale V3 1.7B/14B: **142 pairs đúng đủ bốn labels, 181 pairs sai một aspect, 87 pairs sai ít nhất hai aspect**. Label-First V3 0.6B/8B có 153 pairs đúng đủ bốn nhưng headline F1 chỉ 0,6683. Không sử dụng hard IDs từ test để train; bảng này chỉ mô tả lỗi đánh giá.

### 7.7. Confusion matrix cho hai ứng viên chính

**R01: V2, T8B, S0.6B, label-first**. Hàng=gold, cột=prediction.

**appearance**

| Gold \ Pred | R1 | R2 | SAME | MISSING |
|---|---|---|---|---|
| R1 | 56 | 1 | 26 | 0 |
| R2 | 2 | 57 | 21 | 0 |
| SAME | 12 | 16 | 77 | 1 |
| MISSING | 1 | 2 | 1 | 137 |

**aroma**

| Gold \ Pred | R1 | R2 | SAME | MISSING |
|---|---|---|---|---|
| R1 | 48 | 1 | 22 | 1 |
| R2 | 1 | 39 | 16 | 1 |
| SAME | 12 | 5 | 85 | 6 |
| MISSING | 4 | 2 | 6 | 161 |

**palate**

| Gold \ Pred | R1 | R2 | SAME | MISSING |
|---|---|---|---|---|
| R1 | 30 | 1 | 16 | 7 |
| R2 | 3 | 26 | 18 | 4 |
| SAME | 2 | 11 | 52 | 11 |
| MISSING | 2 | 6 | 14 | 207 |

**taste**

| Gold \ Pred | R1 | R2 | SAME | MISSING |
|---|---|---|---|---|
| R1 | 81 | 6 | 28 | 2 |
| R2 | 4 | 79 | 27 | 0 |
| SAME | 21 | 29 | 98 | 0 |
| MISSING | 5 | 6 | 1 | 23 |

**R17: V3, T14B, S1.7B, rationale**. Hàng=gold, cột=prediction.

**appearance**

| Gold \ Pred | R1 | R2 | SAME | MISSING |
|---|---|---|---|---|
| R1 | 57 | 0 | 26 | 0 |
| R2 | 2 | 56 | 22 | 0 |
| SAME | 10 | 16 | 79 | 1 |
| MISSING | 1 | 1 | 2 | 137 |

**aroma**

| Gold \ Pred | R1 | R2 | SAME | MISSING |
|---|---|---|---|---|
| R1 | 53 | 3 | 15 | 1 |
| R2 | 1 | 42 | 10 | 4 |
| SAME | 17 | 4 | 78 | 9 |
| MISSING | 7 | 2 | 11 | 153 |

**palate**

| Gold \ Pred | R1 | R2 | SAME | MISSING |
|---|---|---|---|---|
| R1 | 35 | 1 | 11 | 7 |
| R2 | 1 | 36 | 12 | 2 |
| SAME | 8 | 12 | 45 | 11 |
| MISSING | 6 | 10 | 15 | 198 |

**taste**

| Gold \ Pred | R1 | R2 | SAME | MISSING |
|---|---|---|---|---|
| R1 | 87 | 4 | 24 | 2 |
| R2 | 2 | 85 | 22 | 1 |
| SAME | 27 | 22 | 96 | 3 |
| MISSING | 2 | 3 | 1 | 29 |

## 10. Epoch, loss, token length và chi phí

| Run | Validation MacroF1 quaepochs | Bestepoch | Test GoldCE | Train h | Train examples | Eff.batch | Input/train token cap |
|---|---|---|---|---|---|---|---|
| R01 | 0.5765 → 0.6337 → 0.6546 → 0.6490 → 0.6480 | 3 | 0.2283 | 5.57 | 4743 | 8 | 1536/1792 |
| R02 | 0.6041 → 0.6287 → 0.6485 → 0.6700 → 0.6630 | 4 | 0.2621 | 5.16 | 4743 | 8 | 1536/1792 |
| R03 | 0.6607 → 0.6949 → 0.6849 | 2 | 0.1935 | 7.27 | 4743 | 8 | 1536/1792 |
| R04 | 0.6064 → 0.6648 → 0.6822 | 3 | 0.2037 | 6.91 | 4743 | 8 | 1536/1792 |
| R05 | 0.5850 → 0.6293 → 0.6477 → 0.6525 → 0.6513 | 4 | 0.3345 | 5.37 | 4592 | 8 | 1536/1792 |
| R06 | 0.5735 → 0.6477 → 0.6417 → 0.6579 → 0.6666 | 5 | 0.3453 | 4.86 | 4592 | 8 | 1536/1792 |
| R07 | 0.5981 → 0.6548 → 0.6659 | 3 | 0.2671 | 7.21 | 4592 | 8 | 1536/1792 |
| R08 | 0.6225 → 0.6871 → 0.6901 | 3 | 0.2140 | 6.61 | 4592 | 8 | 1536/1792 |
| R09 | 0.5911 → 0.6481 → 0.6528 → 0.6414 → 0.6395 | 3 | 0.2374 | 5.82 | 4743 | 8 | 1536/1792 |
| R10 | 0.5581 → 0.6146 → 0.6434 | 3 | 0.1893 | 3.19 | 4743 | 8 | 1792/2048 |
| R11 | 0.6275 → 0.6800 → 0.6720 | 2 | 0.1651 | 8.21 | 4743 | 8 | 1536/1792 |
| R12 | 0.6515 → 0.6903 → 0.6827 | 2 | 0.1530 | 7.24 | 4743 | 8 | 1792/2048 |
| R13 | 0.5847 → 0.6318 → 0.6575 → 0.6580 → 0.6507 | 4 | 0.3156 | 6.20 | 4743 | 8 | 1536/1792 |
| R14 | 0.5830 → 0.6286 → 0.6414 | 3 | 0.2119 | 3.22 | 4743 | 8 | 1536/1792 |
| R15 | 0.6055 → 0.6449 → 0.6620 → 0.6532 → 0.6649 | 5 | 0.3423 | 5.02 | 4743 | 8 | 1536/1792 |
| R16 | 0.6763 → 0.6623 → 0.6801 | 3 | 0.2531 | 8.86 | 4743 | 8 | 1536/1792 |
| R17 | 0.6226 → 0.6762 → 0.6808 | 3 | 0.1925 | 7.99 | 4743 | 8 | 1536/1792 |

0.6B Label-First V2/8B có validation F1 tăng đến epoch 3 rồi giảm ở epoch 4/5. Đây là curve quan sát được; chưa chứng minh overfitting là nguyên nhân. Rationale V3 0.6B/14B chạy 3 epochs đạt test F1 0,6515; chạy 5 epochs đạt 0,6588, nhưng pair-exact giảm 0,3171 → 0,3098. Tăng epochs không cải thiện mọi tiêu chí; hai run không thay cho multi-seed evaluation.

### 10.1. Errors theo độ dài input hiện tại

Length bins được tái tạo bằng prompt hiện tại, không phải historical input-token logs. Accuracy dưới đây tính raw match trên cả bốn trạng thái để phân tích, không thay main metric. Bins giữa các version có thể khác population do prompt lengths khác nhau; không so chéo như controlled experiment.

| Run | Input tokens | Pairs | All-label acc | Pairexact |
|---|---|---|---|---|
| R01 | <=600 | 296 | 0.7939 | 0.3885 |
| R01 | 601-800 | 101 | 0.6931 | 0.2475 |
| R01 | >800 | 13 | 0.6923 | 0.3077 |
| R09 | <=600 | 159 | 0.8066 | 0.4969 |
| R09 | 601-800 | 225 | 0.7222 | 0.2889 |
| R09 | >800 | 26 | 0.7212 | 0.3462 |
| R17 | <=600 | 327 | 0.7867 | 0.3853 |
| R17 | 601-800 | 71 | 0.7289 | 0.2254 |
| R17 | >800 | 12 | 0.6250 | 0.0000 |

Các bins không giữ cố định label difficulty, reviewer hoặc evidence. Dùng chúng để tìm nhóm lỗi cần kiểm tra, không để kết luận độ dài gây giảm F1 khi chưa có ablation.

### 10.2. Runtime/memory được log

| Run | Train h | Train peak allocated max/GiB | Train peak reserved max/GiB | Prediction sec /410pairs | Prediction peak allocated/GiB | Prediction peak reserved/GiB |
|---|---|---|---|---|---|---|
| R01 | 5.57 | 3.63 | 13.84 | 395.958 | 1.979 | 6.738 |
| R02 | 5.16 | 3.58 | 14.00 | 343.17 | 1.937 | 6.518 |
| R03 | 7.27 | 5.21 | 13.89 | 468.011 | 2.422 | 3.918 |
| R04 | 6.91 | 5.16 | 14.07 | 456.543 | 2.72 | 4.426 |
| R05 | 5.37 | 3.63 | 14.13 | 364.233 | 1.979 | 6.736 |
| R06 | 4.86 | 3.58 | 13.87 | 331.402 | 1.937 | 6.531 |
| R07 | 7.21 | 5.21 | 14.17 | 448.539 | 2.763 | 4.879 |
| R08 | 6.61 | 5.16 | 14.09 | 457.914 | 2.72 | 4.426 |
| R09 | 5.82 | 3.79 | 14.30 | 231.254 | 2.988 | 8.646 |
| R10 | 3.19 | 5.94 | 14.13 | 213.928 | 2.641 | 7.459 |
| R11 | 8.21 | 5.38 | 13.98 | 383.091 | 3.773 | 9.314 |
| R12 | 7.24 | 5.16 | 14.01 | 448.595 | 2.378 | 3.496 |
| R13 | 6.20 | 3.79 | 14.06 | 234.387 | 2.988 | 8.646 |
| R14 | 3.22 | 3.58 | 14.11 | 361.062 | 1.937 | 6.518 |
| R15 | 5.02 | 3.58 | 14.11 | 352.045 | 1.937 | 6.531 |
| R16 | 8.86 | 5.38 | 14.24 | 494.194 | 2.893 | 5.576 |
| R17 | 7.99 | 5.16 | 14.27 | 473.563 | 2.72 | 4.426 |

Metadata xác nhận hai GPU và effective batch 8 trong ma trận. Allocated khác reserved: reserved là bộ nhớ allocator giữ lại, không phải toàn bộ tensor đang hoạt động. Chỉ có peak/runtime, chưa có utilization time series; không thể kết luận hai GPU luôn 100% hoặc CPU không idle. Runtime còn phụ thuộc model, epochs, target length và môi trường chạy; không quy chi phí riêng cho Teacher size.

### 10.3. Hyperparameters thực sự được lưu trong checkpoint

Bảng này đọc từ `epoch_checkpoints[].train_settings`, không lấy defaults của notebook. Cùng effective batch chưa có nghĩa cùng micro-batch/gradient accumulation hoặc cùng context cap. Các biến token weights/EVAL không có trong record được ghi là chưa xác định, không tự điền.

| Run | LR | Batch/GPU | Grad accumulation | GPU | Effective batch | LoRA r/alpha/dropout | Input/train cap | Loss policy | Seed |
|---|---|---|---|---|---|---|---|---|
| R01 | 0.0002 | 1 | 4 | 2 | 8 | 16/32/0.05 | 1536/1792 | label_first_weighted_token_v2 | 42 |
| R02 | 0.0002 | 1 | 4 | 2 | 8 | 16/32/0.05 | 1536/1792 | per_example_mean_v1 | 42 |
| R03 | 0.0002 | 1 | 4 | 2 | 8 | 16/32/0.05 | 1536/1792 | label_first_weighted_token_v2 | 42 |
| R04 | 0.0002 | 1 | 4 | 2 | 8 | 16/32/0.05 | 1536/1792 | per_example_mean_v1 | 42 |
| R05 | 0.0002 | 1 | 4 | 2 | 8 | 16/32/0.05 | 1536/1792 | label_first_weighted_token_v2 | 42 |
| R06 | 0.0002 | 1 | 4 | 2 | 8 | 16/32/0.05 | 1536/1792 | per_example_mean_v1 | 42 |
| R07 | 0.0002 | 1 | 4 | 2 | 8 | 16/32/0.05 | 1536/1792 | label_first_weighted_token_v2 | 42 |
| R08 | 0.0002 | 1 | 4 | 2 | 8 | 16/32/0.05 | 1536/1792 | per_example_mean_v1 | 42 |
| R09 | 0.0002 | 1 | 4 | 2 | 8 | 16/32/0.05 | 1536/1792 | label_first_weighted_token_v3 | 42 |
| R10 | 0.0002 | 2 | 2 | 2 | 8 | 16/32/0.05 | 1792/2048 | per_example_mean_v1 | 42 |
| R11 | 0.0002 | 1 | 4 | 2 | 8 | 16/32/0.05 | 1536/1792 | label_first_weighted_token_v3 | 42 |
| R12 | 0.0002 | 1 | 4 | 2 | 8 | 16/32/0.05 | 1792/2048 | per_example_mean_v1 | 42 |
| R13 | 0.0002 | 1 | 4 | 2 | 8 | 16/32/0.05 | 1536/1792 | label_first_weighted_token_v3 | 42 |
| R14 | 0.0002 | 1 | 4 | 2 | 8 | 16/32/0.05 | 1536/1792 | per_example_mean_v1 | 42 |
| R15 | 0.0002 | 1 | 4 | 2 | 8 | 16/32/0.05 | 1536/1792 | per_example_mean_v1 | 42 |
| R16 | 0.0002 | 1 | 4 | 2 | 8 | 16/32/0.05 | 1536/1792 | label_first_weighted_token_v3 | 42 |
| R17 | 0.0002 | 1 | 4 | 2 | 8 | 16/32/0.05 | 1536/1792 | per_example_mean_v1 | 42 |

Dòng có batch/context cap khác là confound thực tế của comparison. Không quy peak-memory hoặc runtime chênh lệch chỉ cho Student size khi batch/context cũng thay đổi.

## 11. Ví dụ prediction sai có nguồn từ test

Các ví dụ dưới đây thuộc **R17: 1.7B Rationale V3 ← Teacher 14B**, model có Macro F1 cao nhất. Với mỗi aspect, lấy pair có direction reversal R1/R2 ngắn nhất để minh họa; nếu không có thì lấy mismatch ngắn nhất. Đây không phải mẫu ngẫu nhiên để ước lượng error rate. Gold được đọc từ CSV, không tự relabel. Không dùng các pair test này để train hard.

### appearance: test index 308; gold = R2, prediction = R1

```text
Review 1:
Had to confirm that my recollection of the draft version was correct, after having a disappointing bottle experience. This is about ten times better than the bottle! Color is touch lighter than the bottle, with a nice third-inch head that stuck it out through the whole pint. Soaring candied-citrus nose with an underlying malty crunchiness. Light and tingly on the palate with the citrus outshining the malt. Goes down really easily. Loses some points in my book for being a bit out of style, with too much citrus, and slightly higher carbonation than I'd expect in a Kolsch, but a damn tasty summer beer.

Review 2:
Gorgeous transparent mahogany. The head dissipates quickly. Lovely nose of pit fruits, especially plums, with a mouth-watering sour note. Thick and a bit sweet on the palate with a bit of a burnt sugar taste. Nowhere near as acidic or tangy as the nose indicated, and a bit short. This bottle-conditioned beer is probably a bit past its prime, but nowhere near the five and half years past its prime that its "Best Before" date of February 19, 1997 would indicate. This beer has been in my wine cellar since purchase some 5+ years ago.
```

Gold đủ bốn labels: `appearance=R2 aroma=R2 palate=R2 taste=SAME`.
Prediction: `appearance=R1 aroma=R2 palate=SAME taste=R1`.

Dẫn chứng này xác nhận lỗi output tại aspect cụ thể. Nó chưa xác định lỗi do Teacher pair nào, do weighting hay do capacity; cần ablation/attribution riêng để kết luận nguyên nhân.

### aroma: test index 27; gold = R1, prediction = R2

```text
Review 1:
Alongside the Paulaner, this is definetly a top-notch weissbier in all terms. Pours an opaque and so-to-speak impure yellow-beige tone, with a white-tan. An old, skunky smell fills up the room immediately with a very present wheat aroma and scarce hops. The taste is no different: soft, delicately aged and fermented with a low bitterness and a mouthfilling flavour that truly enhances your senses. Quite an experience.

Review 2:
I was first impressed by its beautiful appearance. a coppery, reddish translucent fliud poured softly into my 0.5l glass, with about an inch of slightly tan, thick foam. however, as i drew it nearer to my mouth the strong, malty and soury smell became more perceptible and less attractive for my first impression. i took a sip, nonetheless. a sweet, malty taste combined with a perceptible alcoholization and a considerable bitterness. a good taste, but not the best mouthfeel; i wouldn't drink three in a row.
```

Gold đủ bốn labels: `appearance=SAME aroma=R1 palate=MISSING taste=SAME`.
Prediction: `appearance=R2 aroma=R2 palate=MISSING taste=R1`.

Dẫn chứng này xác nhận lỗi output tại aspect cụ thể. Nó chưa xác định lỗi do Teacher pair nào, do weighting hay do capacity; cần ablation/attribution riêng để kết luận nguyên nhân.

### palate: test index 167; gold = R2, prediction = R1

```text
Review 1:
Displayed in a brown bottle, with born on date....WOOOHOOO!!! I cannot wait until every beer I try has a born on date......I'm getting very tired of drinking old beer. No ABV% anywhere. But anyway, the smell on this brew was not impressive at all. Slight grassy, with a mix of hay, but so faint, I'm surprised I picked it up at all. That is the only "bad" thing about this one though. Very smooth in the mouth, and going down. Absolutely a perfect beer for the hot, muggy days of summer. I loved the taste better than any other Kolsch I've tried elsewhere. After the 6'er was gone, I wished I could drive to get more......but decided against it. 90 degrees or above?......then try this one for sure!

Review 2:
Poured from 12oz brown bottle into freshly purchased pint glass. Bottled on date on bottom front of bottle. Not much head at all, but very nice looking amber/orange color. Only picked up a little malt/stale french bread when I took a big whiff. More malt as the first one went down. I found this beer to be quite "dry". My mouth felt very dry after the first one, and close to desert conditions after the sixth. But the drinkability made up for any shortcomings this beer had. Excellent session beer, and found quite cheap at local gas station($4.99 a 6'er!!! OH yeah!!). I cannot wait to try this one from the tap, I'm sure it's wayyy better.
```

Gold đủ bốn labels: `appearance=SAME aroma=R2 palate=R2 taste=SAME`.
Prediction: `appearance=MISSING aroma=SAME palate=R1 taste=R1`.

Dẫn chứng này xác nhận lỗi output tại aspect cụ thể. Nó chưa xác định lỗi do Teacher pair nào, do weighting hay do capacity; cần ablation/attribution riêng để kết luận nguyên nhân.

### taste: test index 199; gold = R1, prediction = R2

```text
Review 1:
Don't underestimate Summit, especially not this beer. Judging by the cost of this brew, I didn't think I would get much flavor, but I was wrong. The Hefe Weizen was terrific. It pours yellowy-orange, with a white head and average cloudiness for a wheat beer. Some chunky sediment at the bottom of the bottle, so be sure to swirl it around before you pour that last 1/3. This light and refreshing wheat had hints of citrus (lemon, bordering fruity) with an amazing aroma. Carbonation and foamy head were present for most of the consumtion. High marks for aroma, price, and drinkability on a hot day.

Review 2:
Pours orange / copper color, with a foamy head, and slightly cloudy. This beer hinted at a citrus flavor but smelled like more of a typical wheat grain aroma. Not overly carbonated. A good refreshing summer brew, and the price was $11 for a 12pk. -edit 2004- New label. Zesty lemon taste and acidic aroma.
```

Gold đủ bốn labels: `appearance=SAME aroma=R1 palate=MISSING taste=R1`.
Prediction: `appearance=SAME aroma=R1 palate=SAME taste=R2`.

Dẫn chứng này xác nhận lỗi output tại aspect cụ thể. Nó chưa xác định lỗi do Teacher pair nào, do weighting hay do capacity; cần ablation/attribution riêng để kết luận nguyên nhân.

## Confusion counts đầy đủ cho 17 runs × 4 aspects

Mỗi vector có thứ tự prediction **[R1, R2, SAME, MISSING]**. Mỗi hàng table là một run/aspect; bốn cột là bốn gold states. Tổng bốn vectors luôn410 pairs. Đây là exact counts tính từ predictions và CSV gold có sample hashes khớp; không phải counts mô phỏng.

| Run | Aspect | Gold R1 → predictions | Gold R2 → predictions | Gold SAME → predictions | Gold MISSING → predictions |
|---|---|---|---|---|---|
| R01 | appearance | [56, 1, 26, 0] | [2, 57, 21, 0] | [12, 16, 77, 1] | [1, 2, 1, 137] |
| R01 | aroma | [48, 1, 22, 1] | [1, 39, 16, 1] | [12, 5, 85, 6] | [4, 2, 6, 161] |
| R01 | palate | [30, 1, 16, 7] | [3, 26, 18, 4] | [2, 11, 52, 11] | [2, 6, 14, 207] |
| R01 | taste | [81, 6, 28, 2] | [4, 79, 27, 0] | [21, 29, 98, 0] | [5, 6, 1, 23] |
| R02 | appearance | [49, 1, 32, 1] | [5, 51, 23, 1] | [13, 17, 75, 1] | [1, 1, 2, 137] |
| R02 | aroma | [52, 1, 18, 1] | [1, 40, 14, 2] | [14, 10, 78, 6] | [4, 6, 11, 152] |
| R02 | palate | [36, 1, 11, 6] | [6, 30, 14, 1] | [8, 13, 50, 5] | [6, 6, 12, 205] |
| R02 | taste | [72, 5, 35, 5] | [5, 64, 41, 0] | [25, 20, 101, 2] | [1, 4, 8, 22] |
| R03 | appearance | [67, 0, 16, 0] | [3, 58, 19, 0] | [12, 23, 67, 4] | [1, 1, 2, 137] |
| R03 | aroma | [54, 1, 15, 2] | [1, 34, 16, 6] | [12, 4, 78, 14] | [3, 0, 9, 161] |
| R03 | palate | [36, 0, 10, 8] | [2, 29, 10, 10] | [10, 12, 36, 18] | [3, 7, 8, 211] |
| R03 | taste | [84, 2, 29, 2] | [3, 72, 29, 6] | [27, 21, 90, 10] | [2, 2, 0, 31] |
| R04 | appearance | [63, 0, 20, 0] | [3, 54, 23, 0] | [11, 20, 75, 0] | [2, 1, 1, 137] |
| R04 | aroma | [55, 1, 15, 1] | [1, 36, 15, 5] | [14, 7, 78, 9] | [4, 2, 9, 158] |
| R04 | palate | [33, 0, 14, 7] | [2, 32, 12, 5] | [10, 12, 46, 8] | [4, 8, 12, 205] |
| R04 | taste | [79, 2, 32, 4] | [0, 74, 33, 3] | [26, 21, 97, 4] | [2, 3, 0, 30] |
| R05 | appearance | [58, 2, 23, 0] | [4, 60, 15, 1] | [17, 26, 61, 2] | [1, 1, 2, 137] |
| R05 | aroma | [51, 1, 18, 2] | [0, 38, 14, 5] | [12, 9, 78, 9] | [4, 4, 6, 159] |
| R05 | palate | [35, 0, 13, 6] | [3, 35, 13, 0] | [8, 13, 48, 7] | [7, 4, 14, 204] |
| R05 | taste | [74, 6, 35, 2] | [6, 80, 23, 1] | [29, 28, 88, 3] | [3, 4, 4, 24] |
| R06 | appearance | [54, 1, 28, 0] | [3, 52, 24, 1] | [15, 22, 67, 2] | [0, 2, 3, 136] |
| R06 | aroma | [49, 2, 19, 2] | [0, 38, 14, 5] | [10, 7, 81, 10] | [3, 2, 9, 159] |
| R06 | palate | [35, 1, 11, 7] | [2, 26, 17, 6] | [12, 12, 42, 10] | [5, 7, 11, 206] |
| R06 | taste | [79, 4, 32, 2] | [2, 73, 34, 1] | [31, 21, 91, 5] | [2, 4, 2, 27] |
| R07 | appearance | [58, 1, 24, 0] | [4, 53, 23, 0] | [15, 19, 71, 1] | [1, 1, 2, 137] |
| R07 | aroma | [49, 1, 21, 1] | [1, 38, 14, 4] | [12, 12, 79, 5] | [4, 2, 8, 159] |
| R07 | palate | [31, 0, 15, 8] | [3, 31, 13, 4] | [10, 15, 43, 8] | [5, 10, 16, 198] |
| R07 | taste | [74, 5, 38, 0] | [2, 76, 31, 1] | [25, 29, 94, 0] | [2, 2, 4, 27] |
| R08 | appearance | [54, 1, 28, 0] | [3, 60, 17, 0] | [15, 24, 67, 0] | [1, 1, 2, 137] |
| R08 | aroma | [50, 1, 20, 1] | [0, 38, 14, 5] | [17, 8, 74, 9] | [4, 5, 7, 157] |
| R08 | palate | [34, 0, 13, 7] | [3, 33, 10, 5] | [9, 12, 44, 11] | [8, 6, 7, 208] |
| R08 | taste | [85, 4, 25, 3] | [1, 82, 23, 4] | [28, 29, 87, 4] | [2, 3, 2, 28] |
| R09 | appearance | [61, 0, 22, 0] | [4, 57, 18, 1] | [16, 15, 72, 3] | [0, 3, 1, 137] |
| R09 | aroma | [54, 1, 15, 2] | [2, 37, 14, 4] | [16, 5, 78, 9] | [3, 1, 8, 161] |
| R09 | palate | [36, 0, 9, 9] | [4, 23, 20, 4] | [13, 13, 40, 10] | [2, 4, 9, 214] |
| R09 | taste | [84, 5, 23, 5] | [6, 70, 33, 1] | [35, 21, 89, 3] | [3, 2, 5, 25] |
| R10 | appearance | [50, 0, 31, 2] | [3, 51, 25, 1] | [12, 19, 72, 3] | [0, 2, 2, 137] |
| R10 | aroma | [50, 1, 19, 2] | [0, 41, 12, 4] | [12, 7, 79, 10] | [2, 4, 6, 161] |
| R10 | palate | [33, 0, 13, 8] | [4, 31, 12, 4] | [9, 18, 43, 6] | [5, 4, 7, 213] |
| R10 | taste | [70, 6, 35, 6] | [7, 71, 30, 2] | [38, 26, 82, 2] | [1, 6, 5, 23] |
| R11 | appearance | [57, 0, 26, 0] | [3, 58, 18, 1] | [10, 18, 75, 3] | [1, 1, 2, 137] |
| R11 | aroma | [54, 3, 14, 1] | [1, 41, 11, 4] | [10, 10, 78, 10] | [5, 4, 5, 159] |
| R11 | palate | [35, 0, 13, 6] | [5, 34, 10, 2] | [7, 14, 44, 11] | [6, 10, 6, 207] |
| R11 | taste | [89, 2, 25, 1] | [3, 79, 27, 1] | [37, 22, 86, 3] | [1, 2, 1, 31] |
| R12 | appearance | [57, 0, 26, 0] | [2, 58, 19, 1] | [13, 22, 70, 1] | [1, 1, 2, 137] |
| R12 | aroma | [51, 2, 16, 3] | [1, 39, 12, 5] | [12, 11, 76, 9] | [1, 1, 9, 162] |
| R12 | palate | [39, 1, 8, 6] | [5, 30, 12, 4] | [9, 8, 48, 11] | [6, 7, 10, 206] |
| R12 | taste | [90, 1, 22, 4] | [3, 77, 30, 0] | [51, 15, 79, 3] | [3, 7, 5, 20] |
| R13 | appearance | [55, 0, 28, 0] | [3, 43, 33, 1] | [10, 15, 79, 2] | [1, 2, 1, 137] |
| R13 | aroma | [58, 1, 11, 2] | [0, 41, 12, 4] | [17, 6, 77, 8] | [6, 1, 13, 153] |
| R13 | palate | [33, 1, 12, 8] | [2, 36, 12, 1] | [11, 12, 46, 7] | [5, 9, 8, 207] |
| R13 | taste | [80, 2, 30, 5] | [13, 78, 18, 1] | [38, 28, 79, 3] | [1, 6, 4, 24] |
| R14 | appearance | [53, 0, 29, 1] | [4, 54, 21, 1] | [12, 21, 70, 3] | [0, 3, 2, 136] |
| R14 | aroma | [51, 1, 18, 2] | [2, 37, 15, 3] | [14, 7, 77, 10] | [2, 2, 7, 162] |
| R14 | palate | [33, 1, 13, 7] | [2, 30, 18, 1] | [7, 12, 46, 11] | [7, 5, 9, 208] |
| R14 | taste | [74, 3, 35, 5] | [8, 70, 32, 0] | [33, 21, 93, 1] | [1, 8, 4, 22] |
| R15 | appearance | [52, 0, 31, 0] | [3, 55, 22, 0] | [10, 18, 78, 0] | [0, 2, 3, 136] |
| R15 | aroma | [49, 1, 20, 2] | [0, 37, 17, 3] | [10, 8, 85, 5] | [5, 4, 12, 152] |
| R15 | palate | [35, 0, 15, 4] | [4, 30, 14, 3] | [5, 10, 47, 14] | [6, 7, 15, 201] |
| R15 | taste | [74, 5, 33, 5] | [2, 68, 40, 0] | [31, 23, 93, 1] | [3, 4, 4, 24] |
| R16 | appearance | [57, 0, 26, 0] | [4, 59, 17, 0] | [8, 19, 77, 2] | [1, 1, 2, 137] |
| R16 | aroma | [53, 1, 16, 2] | [2, 41, 9, 5] | [15, 8, 75, 10] | [4, 3, 7, 159] |
| R16 | palate | [36, 1, 9, 8] | [1, 35, 11, 4] | [9, 15, 42, 10] | [6, 10, 7, 206] |
| R16 | taste | [83, 4, 28, 2] | [2, 80, 27, 1] | [33, 25, 88, 2] | [3, 4, 1, 27] |
| R17 | appearance | [57, 0, 26, 0] | [2, 56, 22, 0] | [10, 16, 79, 1] | [1, 1, 2, 137] |
| R17 | aroma | [53, 3, 15, 1] | [1, 42, 10, 4] | [17, 4, 78, 9] | [7, 2, 11, 153] |
| R17 | palate | [35, 1, 11, 7] | [1, 36, 12, 2] | [8, 12, 45, 11] | [6, 10, 15, 198] |
| R17 | taste | [87, 4, 24, 2] | [2, 85, 22, 1] | [27, 22, 96, 3] | [2, 3, 1, 29] |

## TP/FP/FN/TN và P/R/F1 từng class, từng aspect

Chỉ ba class R1/R2/SAME thuộc main metric. MISSING vẫn tham gia FP/FN theo rule baseline đã nêu. TN là one-vs-rest trên toàn bộ410 aspect decisions. Supports là gold counts. Dữ liệu dưới đây lấy từ metrics đã được recompute và xác minh.

| Run | Aspect | Class | Support | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| R01 | appearance | R1 | 83 | 56 | 15 | 27 | 312 | 0.788732 | 0.674699 | 0.727273 |
| R01 | appearance | R2 | 80 | 57 | 19 | 23 | 311 | 0.750000 | 0.712500 | 0.730769 |
| R01 | appearance | SAME | 106 | 77 | 48 | 29 | 256 | 0.616000 | 0.726415 | 0.666667 |
| R01 | aroma | R1 | 72 | 48 | 17 | 24 | 321 | 0.738462 | 0.666667 | 0.700730 |
| R01 | aroma | R2 | 57 | 39 | 8 | 18 | 345 | 0.829787 | 0.684211 | 0.750000 |
| R01 | aroma | SAME | 108 | 85 | 44 | 23 | 258 | 0.658915 | 0.787037 | 0.717300 |
| R01 | palate | R1 | 54 | 30 | 7 | 24 | 349 | 0.810811 | 0.555556 | 0.659341 |
| R01 | palate | R2 | 51 | 26 | 18 | 25 | 341 | 0.590909 | 0.509804 | 0.547368 |
| R01 | palate | SAME | 76 | 52 | 48 | 24 | 286 | 0.520000 | 0.684211 | 0.590909 |
| R01 | taste | R1 | 117 | 81 | 30 | 36 | 263 | 0.729730 | 0.692308 | 0.710526 |
| R01 | taste | R2 | 110 | 79 | 41 | 31 | 259 | 0.658333 | 0.718182 | 0.686957 |
| R01 | taste | SAME | 148 | 98 | 56 | 50 | 206 | 0.636364 | 0.662162 | 0.649007 |
| R02 | appearance | R1 | 83 | 49 | 19 | 34 | 308 | 0.720588 | 0.590361 | 0.649007 |
| R02 | appearance | R2 | 80 | 51 | 19 | 29 | 311 | 0.728571 | 0.637500 | 0.680000 |
| R02 | appearance | SAME | 106 | 75 | 57 | 31 | 247 | 0.568182 | 0.707547 | 0.630252 |
| R02 | aroma | R1 | 72 | 52 | 19 | 20 | 319 | 0.732394 | 0.722222 | 0.727273 |
| R02 | aroma | R2 | 57 | 40 | 17 | 17 | 336 | 0.701754 | 0.701754 | 0.701754 |
| R02 | aroma | SAME | 108 | 78 | 43 | 30 | 259 | 0.644628 | 0.722222 | 0.681223 |
| R02 | palate | R1 | 54 | 36 | 20 | 18 | 336 | 0.642857 | 0.666667 | 0.654545 |
| R02 | palate | R2 | 51 | 30 | 20 | 21 | 339 | 0.600000 | 0.588235 | 0.594059 |
| R02 | palate | SAME | 76 | 50 | 37 | 26 | 297 | 0.574713 | 0.657895 | 0.613497 |
| R02 | taste | R1 | 117 | 72 | 31 | 45 | 262 | 0.699029 | 0.615385 | 0.654545 |
| R02 | taste | R2 | 110 | 64 | 29 | 46 | 271 | 0.688172 | 0.581818 | 0.630542 |
| R02 | taste | SAME | 148 | 101 | 84 | 47 | 178 | 0.545946 | 0.682432 | 0.606607 |
| R03 | appearance | R1 | 83 | 67 | 16 | 16 | 311 | 0.807229 | 0.807229 | 0.807229 |
| R03 | appearance | R2 | 80 | 58 | 24 | 22 | 306 | 0.707317 | 0.725000 | 0.716049 |
| R03 | appearance | SAME | 106 | 67 | 37 | 39 | 267 | 0.644231 | 0.632075 | 0.638095 |
| R03 | aroma | R1 | 72 | 54 | 16 | 18 | 322 | 0.771429 | 0.750000 | 0.760563 |
| R03 | aroma | R2 | 57 | 34 | 5 | 23 | 348 | 0.871795 | 0.596491 | 0.708333 |
| R03 | aroma | SAME | 108 | 78 | 40 | 30 | 262 | 0.661017 | 0.722222 | 0.690265 |
| R03 | palate | R1 | 54 | 36 | 15 | 18 | 341 | 0.705882 | 0.666667 | 0.685714 |
| R03 | palate | R2 | 51 | 29 | 19 | 22 | 340 | 0.604167 | 0.568627 | 0.585859 |
| R03 | palate | SAME | 76 | 36 | 28 | 40 | 306 | 0.562500 | 0.473684 | 0.514286 |
| R03 | taste | R1 | 117 | 84 | 32 | 33 | 261 | 0.724138 | 0.717949 | 0.721030 |
| R03 | taste | R2 | 110 | 72 | 25 | 38 | 275 | 0.742268 | 0.654545 | 0.695652 |
| R03 | taste | SAME | 148 | 90 | 58 | 58 | 204 | 0.608108 | 0.608108 | 0.608108 |
| R04 | appearance | R1 | 83 | 63 | 16 | 20 | 311 | 0.797468 | 0.759036 | 0.777778 |
| R04 | appearance | R2 | 80 | 54 | 21 | 26 | 309 | 0.720000 | 0.675000 | 0.696774 |
| R04 | appearance | SAME | 106 | 75 | 44 | 31 | 260 | 0.630252 | 0.707547 | 0.666667 |
| R04 | aroma | R1 | 72 | 55 | 19 | 17 | 319 | 0.743243 | 0.763889 | 0.753425 |
| R04 | aroma | R2 | 57 | 36 | 10 | 21 | 343 | 0.782609 | 0.631579 | 0.699029 |
| R04 | aroma | SAME | 108 | 78 | 39 | 30 | 263 | 0.666667 | 0.722222 | 0.693333 |
| R04 | palate | R1 | 54 | 33 | 16 | 21 | 340 | 0.673469 | 0.611111 | 0.640777 |
| R04 | palate | R2 | 51 | 32 | 20 | 19 | 339 | 0.615385 | 0.627451 | 0.621359 |
| R04 | palate | SAME | 76 | 46 | 38 | 30 | 296 | 0.547619 | 0.605263 | 0.575000 |
| R04 | taste | R1 | 117 | 79 | 28 | 38 | 265 | 0.738318 | 0.675214 | 0.705357 |
| R04 | taste | R2 | 110 | 74 | 26 | 36 | 274 | 0.740000 | 0.672727 | 0.704762 |
| R04 | taste | SAME | 148 | 97 | 65 | 51 | 197 | 0.598765 | 0.655405 | 0.625806 |
| R05 | appearance | R1 | 83 | 58 | 22 | 25 | 305 | 0.725000 | 0.698795 | 0.711656 |
| R05 | appearance | R2 | 80 | 60 | 29 | 20 | 301 | 0.674157 | 0.750000 | 0.710059 |
| R05 | appearance | SAME | 106 | 61 | 40 | 45 | 264 | 0.603960 | 0.575472 | 0.589372 |
| R05 | aroma | R1 | 72 | 51 | 16 | 21 | 322 | 0.761194 | 0.708333 | 0.733813 |
| R05 | aroma | R2 | 57 | 38 | 14 | 19 | 339 | 0.730769 | 0.666667 | 0.697248 |
| R05 | aroma | SAME | 108 | 78 | 38 | 30 | 264 | 0.672414 | 0.722222 | 0.696429 |
| R05 | palate | R1 | 54 | 35 | 18 | 19 | 338 | 0.660377 | 0.648148 | 0.654206 |
| R05 | palate | R2 | 51 | 35 | 17 | 16 | 342 | 0.673077 | 0.686275 | 0.679612 |
| R05 | palate | SAME | 76 | 48 | 40 | 28 | 294 | 0.545455 | 0.631579 | 0.585366 |
| R05 | taste | R1 | 117 | 74 | 38 | 43 | 255 | 0.660714 | 0.632479 | 0.646288 |
| R05 | taste | R2 | 110 | 80 | 38 | 30 | 262 | 0.677966 | 0.727273 | 0.701754 |
| R05 | taste | SAME | 148 | 88 | 62 | 60 | 200 | 0.586667 | 0.594595 | 0.590604 |
| R06 | appearance | R1 | 83 | 54 | 18 | 29 | 309 | 0.750000 | 0.650602 | 0.696774 |
| R06 | appearance | R2 | 80 | 52 | 25 | 28 | 305 | 0.675325 | 0.650000 | 0.662420 |
| R06 | appearance | SAME | 106 | 67 | 55 | 39 | 249 | 0.549180 | 0.632075 | 0.587719 |
| R06 | aroma | R1 | 72 | 49 | 13 | 23 | 325 | 0.790323 | 0.680556 | 0.731343 |
| R06 | aroma | R2 | 57 | 38 | 11 | 19 | 342 | 0.775510 | 0.666667 | 0.716981 |
| R06 | aroma | SAME | 108 | 81 | 42 | 27 | 260 | 0.658537 | 0.750000 | 0.701299 |
| R06 | palate | R1 | 54 | 35 | 19 | 19 | 337 | 0.648148 | 0.648148 | 0.648148 |
| R06 | palate | R2 | 51 | 26 | 20 | 25 | 339 | 0.565217 | 0.509804 | 0.536082 |
| R06 | palate | SAME | 76 | 42 | 39 | 34 | 295 | 0.518519 | 0.552632 | 0.535032 |
| R06 | taste | R1 | 117 | 79 | 35 | 38 | 258 | 0.692982 | 0.675214 | 0.683983 |
| R06 | taste | R2 | 110 | 73 | 29 | 37 | 271 | 0.715686 | 0.663636 | 0.688679 |
| R06 | taste | SAME | 148 | 91 | 68 | 57 | 194 | 0.572327 | 0.614865 | 0.592834 |
| R07 | appearance | R1 | 83 | 58 | 20 | 25 | 307 | 0.743590 | 0.698795 | 0.720497 |
| R07 | appearance | R2 | 80 | 53 | 21 | 27 | 309 | 0.716216 | 0.662500 | 0.688312 |
| R07 | appearance | SAME | 106 | 71 | 49 | 35 | 255 | 0.591667 | 0.669811 | 0.628319 |
| R07 | aroma | R1 | 72 | 49 | 17 | 23 | 321 | 0.742424 | 0.680556 | 0.710145 |
| R07 | aroma | R2 | 57 | 38 | 15 | 19 | 338 | 0.716981 | 0.666667 | 0.690909 |
| R07 | aroma | SAME | 108 | 79 | 43 | 29 | 259 | 0.647541 | 0.731481 | 0.686957 |
| R07 | palate | R1 | 54 | 31 | 18 | 23 | 338 | 0.632653 | 0.574074 | 0.601942 |
| R07 | palate | R2 | 51 | 31 | 25 | 20 | 334 | 0.553571 | 0.607843 | 0.579439 |
| R07 | palate | SAME | 76 | 43 | 44 | 33 | 290 | 0.494253 | 0.565789 | 0.527607 |
| R07 | taste | R1 | 117 | 74 | 29 | 43 | 264 | 0.718447 | 0.632479 | 0.672727 |
| R07 | taste | R2 | 110 | 76 | 36 | 34 | 264 | 0.678571 | 0.690909 | 0.684685 |
| R07 | taste | SAME | 148 | 94 | 73 | 54 | 189 | 0.562874 | 0.635135 | 0.596825 |
| R08 | appearance | R1 | 83 | 54 | 19 | 29 | 308 | 0.739726 | 0.650602 | 0.692308 |
| R08 | appearance | R2 | 80 | 60 | 26 | 20 | 304 | 0.697674 | 0.750000 | 0.722892 |
| R08 | appearance | SAME | 106 | 67 | 47 | 39 | 257 | 0.587719 | 0.632075 | 0.609091 |
| R08 | aroma | R1 | 72 | 50 | 21 | 22 | 317 | 0.704225 | 0.694444 | 0.699301 |
| R08 | aroma | R2 | 57 | 38 | 14 | 19 | 339 | 0.730769 | 0.666667 | 0.697248 |
| R08 | aroma | SAME | 108 | 74 | 41 | 34 | 261 | 0.643478 | 0.685185 | 0.663677 |
| R08 | palate | R1 | 54 | 34 | 20 | 20 | 336 | 0.629630 | 0.629630 | 0.629630 |
| R08 | palate | R2 | 51 | 33 | 18 | 18 | 341 | 0.647059 | 0.647059 | 0.647059 |
| R08 | palate | SAME | 76 | 44 | 30 | 32 | 304 | 0.594595 | 0.578947 | 0.586667 |
| R08 | taste | R1 | 117 | 85 | 31 | 32 | 262 | 0.732759 | 0.726496 | 0.729614 |
| R08 | taste | R2 | 110 | 82 | 36 | 28 | 264 | 0.694915 | 0.745455 | 0.719298 |
| R08 | taste | SAME | 148 | 87 | 50 | 61 | 212 | 0.635036 | 0.587838 | 0.610526 |
| R09 | appearance | R1 | 83 | 61 | 20 | 22 | 307 | 0.753086 | 0.734940 | 0.743902 |
| R09 | appearance | R2 | 80 | 57 | 18 | 23 | 312 | 0.760000 | 0.712500 | 0.735484 |
| R09 | appearance | SAME | 106 | 72 | 41 | 34 | 263 | 0.637168 | 0.679245 | 0.657534 |
| R09 | aroma | R1 | 72 | 54 | 21 | 18 | 317 | 0.720000 | 0.750000 | 0.734694 |
| R09 | aroma | R2 | 57 | 37 | 7 | 20 | 346 | 0.840909 | 0.649123 | 0.732673 |
| R09 | aroma | SAME | 108 | 78 | 37 | 30 | 265 | 0.678261 | 0.722222 | 0.699552 |
| R09 | palate | R1 | 54 | 36 | 19 | 18 | 337 | 0.654545 | 0.666667 | 0.660550 |
| R09 | palate | R2 | 51 | 23 | 17 | 28 | 342 | 0.575000 | 0.450980 | 0.505495 |
| R09 | palate | SAME | 76 | 40 | 38 | 36 | 296 | 0.512821 | 0.526316 | 0.519481 |
| R09 | taste | R1 | 117 | 84 | 44 | 33 | 249 | 0.656250 | 0.717949 | 0.685714 |
| R09 | taste | R2 | 110 | 70 | 28 | 40 | 272 | 0.714286 | 0.636364 | 0.673077 |
| R09 | taste | SAME | 148 | 89 | 61 | 59 | 201 | 0.593333 | 0.601351 | 0.597315 |
| R10 | appearance | R1 | 83 | 50 | 15 | 33 | 312 | 0.769231 | 0.602410 | 0.675676 |
| R10 | appearance | R2 | 80 | 51 | 21 | 29 | 309 | 0.708333 | 0.637500 | 0.671053 |
| R10 | appearance | SAME | 106 | 72 | 58 | 34 | 246 | 0.553846 | 0.679245 | 0.610169 |
| R10 | aroma | R1 | 72 | 50 | 14 | 22 | 324 | 0.781250 | 0.694444 | 0.735294 |
| R10 | aroma | R2 | 57 | 41 | 12 | 16 | 341 | 0.773585 | 0.719298 | 0.745455 |
| R10 | aroma | SAME | 108 | 79 | 37 | 29 | 265 | 0.681034 | 0.731481 | 0.705357 |
| R10 | palate | R1 | 54 | 33 | 18 | 21 | 338 | 0.647059 | 0.611111 | 0.628571 |
| R10 | palate | R2 | 51 | 31 | 22 | 20 | 337 | 0.584906 | 0.607843 | 0.596154 |
| R10 | palate | SAME | 76 | 43 | 32 | 33 | 302 | 0.573333 | 0.565789 | 0.569536 |
| R10 | taste | R1 | 117 | 70 | 46 | 47 | 247 | 0.603448 | 0.598291 | 0.600858 |
| R10 | taste | R2 | 110 | 71 | 38 | 39 | 262 | 0.651376 | 0.645455 | 0.648402 |
| R10 | taste | SAME | 148 | 82 | 70 | 66 | 192 | 0.539474 | 0.554054 | 0.546667 |
| R11 | appearance | R1 | 83 | 57 | 14 | 26 | 313 | 0.802817 | 0.686747 | 0.740260 |
| R11 | appearance | R2 | 80 | 58 | 19 | 22 | 311 | 0.753247 | 0.725000 | 0.738854 |
| R11 | appearance | SAME | 106 | 75 | 46 | 31 | 258 | 0.619835 | 0.707547 | 0.660793 |
| R11 | aroma | R1 | 72 | 54 | 16 | 18 | 322 | 0.771429 | 0.750000 | 0.760563 |
| R11 | aroma | R2 | 57 | 41 | 17 | 16 | 336 | 0.706897 | 0.719298 | 0.713043 |
| R11 | aroma | SAME | 108 | 78 | 30 | 30 | 272 | 0.722222 | 0.722222 | 0.722222 |
| R11 | palate | R1 | 54 | 35 | 18 | 19 | 338 | 0.660377 | 0.648148 | 0.654206 |
| R11 | palate | R2 | 51 | 34 | 24 | 17 | 335 | 0.586207 | 0.666667 | 0.623853 |
| R11 | palate | SAME | 76 | 44 | 29 | 32 | 305 | 0.602740 | 0.578947 | 0.590604 |
| R11 | taste | R1 | 117 | 89 | 41 | 28 | 252 | 0.684615 | 0.760684 | 0.720648 |
| R11 | taste | R2 | 110 | 79 | 26 | 31 | 274 | 0.752381 | 0.718182 | 0.734884 |
| R11 | taste | SAME | 148 | 86 | 53 | 62 | 209 | 0.618705 | 0.581081 | 0.599303 |
| R12 | appearance | R1 | 83 | 57 | 16 | 26 | 311 | 0.780822 | 0.686747 | 0.730769 |
| R12 | appearance | R2 | 80 | 58 | 23 | 22 | 307 | 0.716049 | 0.725000 | 0.720497 |
| R12 | appearance | SAME | 106 | 70 | 47 | 36 | 257 | 0.598291 | 0.660377 | 0.627803 |
| R12 | aroma | R1 | 72 | 51 | 14 | 21 | 324 | 0.784615 | 0.708333 | 0.744526 |
| R12 | aroma | R2 | 57 | 39 | 14 | 18 | 339 | 0.735849 | 0.684211 | 0.709091 |
| R12 | aroma | SAME | 108 | 76 | 37 | 32 | 265 | 0.672566 | 0.703704 | 0.687783 |
| R12 | palate | R1 | 54 | 39 | 20 | 15 | 336 | 0.661017 | 0.722222 | 0.690265 |
| R12 | palate | R2 | 51 | 30 | 16 | 21 | 343 | 0.652174 | 0.588235 | 0.618557 |
| R12 | palate | SAME | 76 | 48 | 30 | 28 | 304 | 0.615385 | 0.631579 | 0.623377 |
| R12 | taste | R1 | 117 | 90 | 57 | 27 | 236 | 0.612245 | 0.769231 | 0.681818 |
| R12 | taste | R2 | 110 | 77 | 23 | 33 | 277 | 0.770000 | 0.700000 | 0.733333 |
| R12 | taste | SAME | 148 | 79 | 57 | 69 | 205 | 0.580882 | 0.533784 | 0.556338 |
| R13 | appearance | R1 | 83 | 55 | 14 | 28 | 313 | 0.797101 | 0.662651 | 0.723684 |
| R13 | appearance | R2 | 80 | 43 | 17 | 37 | 313 | 0.716667 | 0.537500 | 0.614286 |
| R13 | appearance | SAME | 106 | 79 | 62 | 27 | 242 | 0.560284 | 0.745283 | 0.639676 |
| R13 | aroma | R1 | 72 | 58 | 23 | 14 | 315 | 0.716049 | 0.805556 | 0.758170 |
| R13 | aroma | R2 | 57 | 41 | 8 | 16 | 345 | 0.836735 | 0.719298 | 0.773585 |
| R13 | aroma | SAME | 108 | 77 | 36 | 31 | 266 | 0.681416 | 0.712963 | 0.696833 |
| R13 | palate | R1 | 54 | 33 | 18 | 21 | 338 | 0.647059 | 0.611111 | 0.628571 |
| R13 | palate | R2 | 51 | 36 | 22 | 15 | 337 | 0.620690 | 0.705882 | 0.660550 |
| R13 | palate | SAME | 76 | 46 | 32 | 30 | 302 | 0.589744 | 0.605263 | 0.597403 |
| R13 | taste | R1 | 117 | 80 | 52 | 37 | 241 | 0.606061 | 0.683761 | 0.642570 |
| R13 | taste | R2 | 110 | 78 | 36 | 32 | 264 | 0.684211 | 0.709091 | 0.696429 |
| R13 | taste | SAME | 148 | 79 | 52 | 69 | 210 | 0.603053 | 0.533784 | 0.566308 |
| R14 | appearance | R1 | 83 | 53 | 16 | 30 | 311 | 0.768116 | 0.638554 | 0.697368 |
| R14 | appearance | R2 | 80 | 54 | 24 | 26 | 306 | 0.692308 | 0.675000 | 0.683544 |
| R14 | appearance | SAME | 106 | 70 | 52 | 36 | 252 | 0.573770 | 0.660377 | 0.614035 |
| R14 | aroma | R1 | 72 | 51 | 18 | 21 | 320 | 0.739130 | 0.708333 | 0.723404 |
| R14 | aroma | R2 | 57 | 37 | 10 | 20 | 343 | 0.787234 | 0.649123 | 0.711538 |
| R14 | aroma | SAME | 108 | 77 | 40 | 31 | 262 | 0.658120 | 0.712963 | 0.684444 |
| R14 | palate | R1 | 54 | 33 | 16 | 21 | 340 | 0.673469 | 0.611111 | 0.640777 |
| R14 | palate | R2 | 51 | 30 | 18 | 21 | 341 | 0.625000 | 0.588235 | 0.606061 |
| R14 | palate | SAME | 76 | 46 | 40 | 30 | 294 | 0.534884 | 0.605263 | 0.567901 |
| R14 | taste | R1 | 117 | 74 | 42 | 43 | 251 | 0.637931 | 0.632479 | 0.635193 |
| R14 | taste | R2 | 110 | 70 | 32 | 40 | 268 | 0.686275 | 0.636364 | 0.660377 |
| R14 | taste | SAME | 148 | 93 | 71 | 55 | 191 | 0.567073 | 0.628378 | 0.596154 |
| R15 | appearance | R1 | 83 | 52 | 13 | 31 | 314 | 0.800000 | 0.626506 | 0.702703 |
| R15 | appearance | R2 | 80 | 55 | 20 | 25 | 310 | 0.733333 | 0.687500 | 0.709677 |
| R15 | appearance | SAME | 106 | 78 | 56 | 28 | 248 | 0.582090 | 0.735849 | 0.650000 |
| R15 | aroma | R1 | 72 | 49 | 15 | 23 | 323 | 0.765625 | 0.680556 | 0.720588 |
| R15 | aroma | R2 | 57 | 37 | 13 | 20 | 340 | 0.740000 | 0.649123 | 0.691589 |
| R15 | aroma | SAME | 108 | 85 | 49 | 23 | 253 | 0.634328 | 0.787037 | 0.702479 |
| R15 | palate | R1 | 54 | 35 | 15 | 19 | 341 | 0.700000 | 0.648148 | 0.673077 |
| R15 | palate | R2 | 51 | 30 | 17 | 21 | 342 | 0.638298 | 0.588235 | 0.612245 |
| R15 | palate | SAME | 76 | 47 | 44 | 29 | 290 | 0.516484 | 0.618421 | 0.562874 |
| R15 | taste | R1 | 117 | 74 | 36 | 43 | 257 | 0.672727 | 0.632479 | 0.651982 |
| R15 | taste | R2 | 110 | 68 | 32 | 42 | 268 | 0.680000 | 0.618182 | 0.647619 |
| R15 | taste | SAME | 148 | 93 | 77 | 55 | 185 | 0.547059 | 0.628378 | 0.584906 |
| R16 | appearance | R1 | 83 | 57 | 13 | 26 | 314 | 0.814286 | 0.686747 | 0.745098 |
| R16 | appearance | R2 | 80 | 59 | 20 | 21 | 310 | 0.746835 | 0.737500 | 0.742138 |
| R16 | appearance | SAME | 106 | 77 | 45 | 29 | 259 | 0.631148 | 0.726415 | 0.675439 |
| R16 | aroma | R1 | 72 | 53 | 21 | 19 | 317 | 0.716216 | 0.736111 | 0.726027 |
| R16 | aroma | R2 | 57 | 41 | 12 | 16 | 341 | 0.773585 | 0.719298 | 0.745455 |
| R16 | aroma | SAME | 108 | 75 | 32 | 33 | 270 | 0.700935 | 0.694444 | 0.697674 |
| R16 | palate | R1 | 54 | 36 | 16 | 18 | 340 | 0.692308 | 0.666667 | 0.679245 |
| R16 | palate | R2 | 51 | 35 | 26 | 16 | 333 | 0.573770 | 0.686275 | 0.625000 |
| R16 | palate | SAME | 76 | 42 | 27 | 34 | 307 | 0.608696 | 0.552632 | 0.579310 |
| R16 | taste | R1 | 117 | 83 | 38 | 34 | 255 | 0.685950 | 0.709402 | 0.697479 |
| R16 | taste | R2 | 110 | 80 | 33 | 30 | 267 | 0.707965 | 0.727273 | 0.717489 |
| R16 | taste | SAME | 148 | 88 | 56 | 60 | 206 | 0.611111 | 0.594595 | 0.602740 |
| R17 | appearance | R1 | 83 | 57 | 13 | 26 | 314 | 0.814286 | 0.686747 | 0.745098 |
| R17 | appearance | R2 | 80 | 56 | 17 | 24 | 313 | 0.767123 | 0.700000 | 0.732026 |
| R17 | appearance | SAME | 106 | 79 | 50 | 27 | 254 | 0.612403 | 0.745283 | 0.672340 |
| R17 | aroma | R1 | 72 | 53 | 25 | 19 | 313 | 0.679487 | 0.736111 | 0.706667 |
| R17 | aroma | R2 | 57 | 42 | 9 | 15 | 344 | 0.823529 | 0.736842 | 0.777778 |
| R17 | aroma | SAME | 108 | 78 | 36 | 30 | 266 | 0.684211 | 0.722222 | 0.702703 |
| R17 | palate | R1 | 54 | 35 | 15 | 19 | 341 | 0.700000 | 0.648148 | 0.673077 |
| R17 | palate | R2 | 51 | 36 | 23 | 15 | 336 | 0.610169 | 0.705882 | 0.654545 |
| R17 | palate | SAME | 76 | 45 | 38 | 31 | 296 | 0.542169 | 0.592105 | 0.566038 |
| R17 | taste | R1 | 117 | 87 | 31 | 30 | 262 | 0.737288 | 0.743590 | 0.740426 |
| R17 | taste | R2 | 110 | 85 | 29 | 25 | 271 | 0.745614 | 0.772727 | 0.758929 |
| R17 | taste | SAME | 148 | 96 | 47 | 52 | 215 | 0.671329 | 0.648649 | 0.659794 |
