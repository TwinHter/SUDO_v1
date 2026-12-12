# V6.4 Rationale + Bridge Evidence Dropout — tải ngày 02/12/2026

Hai run hoàn tất. ScriptVersionId được xác nhận trong `/kf/<ID>/` của từng signed output URL: v1→376771378; output latest tại thời điểm tải→376772269. Không coi latest là đúng nếu ID không trùng. Mốc checkpoint cho thấy training ngày01/12/2026 UTC; tiêu đề dùng ngày tải.

Cấu hình chung: Qwen3-1.7B NF4, LoRA16/32/0.05, 2GPU, LR1.5e-4, warmup0.03, 4epochs, seed42; 3.320 Gold pairs/epoch, 1.660 evidence-generation pairs, 1.024 Bridge pairs; dropout nguyên chunk25%, rotate_ids=False; evidence loss1.0, localization0, label smoothing0.05. Giữ inference không dùng Teacher evidence và evaluator MISSING hiện có.

| Version | Bridge scale | Best validation checkpoint | Val F1 | Test F1 | Exact | App | Aro | Pal | Tas | Invalid |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 376771378 | 0.1 | soup | 0.6946 | 0.6816 | 0.3488 | 0.6849 | 0.7366 | 0.6259 | 0.6690 | 0 |
| 376772269 | 0.2 | 3 | 0.6983 | 0.6772 | 0.3293 | 0.6572 | 0.7224 | 0.6149 | 0.6892 | 0 |

**376771378:** artifact `student-qwen3-1.7b-v6.4-bridge1024-s01-drop25-gpt0611-k5gated-sv376771378`. Training 295.1 phút; attempted/successful updates 1660/1660, skips0. Eligible Bridge pool1512; selected1.024;6.004 task sequences/epoch; Gold padding0. Best chọn theo strict-greater validation macro-class F1, không theo Test.

Validation history: 1=0.6642, 2=0.6837, 3=0.6919, 4=0.6849, soup=0.6946.

**376772269:** artifact `student-qwen3-1.7b-v6.4-bridge1024-s02-drop25-gpt0611-k5gated-sv376772269`. Training 297.6 phút; attempted/successful updates 1660/1660, skips0. Eligible Bridge pool1512; selected1.024;6.004 task sequences/epoch; Gold padding0. Best chọn theo strict-greater validation macro-class F1, không theo Test.

Validation history: 1=0.6491, 2=0.6903, 3=0.6983, 4=0.6838, soup=0.6895.

Chỉ tải và giữ một checkpoint tốt nhất/run (LoRA adapter + tokenizer + checkpoint metadata và auxiliary state), bỏ optimizer/RNG và toàn bộ checkpoint không được chọn. Giữ metrics, predictions, selection/spans/Bridge audits, events và provenance phục vụ phân tích sau. Đã kiểm tra download checksums, training key và validation score của checkpoint; JSON/JSONL parse thành công, test410IDs duy nhất/run, invalid0. Không chạy model/tests/training hay sửa source notebook.

## Hai phiên bản bổ sung — Bridge1400, dropout40% (02/12/2026)

Đúng phiên bản qua signed URL `/kf/<scriptVersionId>/`: `v4` → 376930962; latest tại lúc tải → 376931081. Cả hai complete, Qwen3-1.7B, Teacher GPT0611 K5-gated SHA `0008b038a48d0181c3bbd2c396e6d8c466b5b9139ae5be85b7945dfba286ba71`. Cấu hình nền như trên; Bridge tăng lên 1.400, dropout40%, 6.380 task sequences/epoch; vẫn 3.320 Gold và 1.660 evidence-generation pairs.

| Version | Bridge scale | Best checkpoint | Val F1 | Test F1 | Exact | App | Aro | Pal | Tas | Invalid |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 376930962 | 0.1 | 2 | 0.6902 | 0.6712 | 0.3439 | 0.6768 | 0.7335 | 0.6245 | 0.6479 | 0 |
| 376931081 | 0.2 | soup | 0.6888 | 0.6876 | 0.3537 | 0.6916 | 0.7344 | 0.6600 | 0.6678 | 0 |

**376930962:** `student-qwen3-1.7b-v6.4-bridge1400-s01-drop40-gpt0611-k5gated-sv376930962`. Training 294.9 phút; attempted/successful updates 1660/1660, skips0. Validation history: 1=0.6486, 2=0.6902, 3=0.6850, 4=0.6835, soup=0.6854.

**376931081:** `student-qwen3-1.7b-v6.4-bridge1400-s02-drop40-gpt0611-k5gated-sv376931081`. Training 293.3 phút; attempted/successful updates 1660/1660, skips0. Validation history: 1=0.6499, 2=0.6870, 3=0.6813, 4=0.6886, soup=0.6888.

Chỉ giữ checkpoint tốt nhất theo validation/run, kèm tokenizer, auxiliary state, metrics, predictions, spans và audit. Không tải các checkpoint còn lại, optimizer/RNG, encoded training caches hoặc worker/log dư. Đã đối chiếu checkpoint training key/validation score, SHA256 của mọi artifact, parse JSON/JSONL và đủ 410 test IDs duy nhất/run; invalid0. Không chạy tests/training hoặc sửa notebook.
