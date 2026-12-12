# V8/V9 — Chi tiết các đợt chạy & audit (`15/11`, `22/11` & `23/11/2026`)

> Bảng tổng hợp chính: [SUMMARY_EXPERIMENT_RESULTS.md](../SUMMARY_EXPERIMENT_RESULTS.md).

## Rollback Archive — `SUDO_Student_FeatureDistill_V9_2_RaoKupper.ipynb`
- **Đợt 24/11 (`sv373174416`, Val `0.6917`, Test `0.6921`, Exact `0.3707`)**: `epochs=3`, `FEATURE_KD={"dimension":128,"beta":1.0}`, `KD_VALIDITY_POLICY="all_selected"`, `lr=2e-4`, `head_lr=5e-4`, `verbalizer_lr=1e-4`, `threshold_lr=0.01`, `aux_cls_weight=0.25`, `ordinal_lambda=0.25`, `side_presence_lambda=0.25`, `lora_r=16/α=32/drop=0.05`, `weight_decay=0.01`, `warmup_ratio=0.05`, `swap_augmentation=True`, `lora_soup=True`.
- **Đợt 28/11 (đã hoàn tất — tải 29/11)**: `twinhter/notebook391bc8dfb2` (`sv375410074`) | `OUTPUT_DIR="/kaggle/working/student_v9_2_raokupper_3ep_ord0p15_lr15e5"`, `epochs=3`, `FEATURE_KD={"dimension":128,"beta":1.0}`, `KD_VALIDITY_POLICY="all_selected"`, `lr=1.5e-4`, `head_lr=3e-4`, `verbalizer_lr=1.5e-4`, `threshold_lr=0.01`, `aux_cls_weight=0.25`, `ordinal_lambda=0.15`, `side_presence_lambda=0.25`, `lora_r=16/α=32/drop=0.05`, `weight_decay=0.01`, `warmup_ratio=0.05`, `swap_augmentation=True`, `lora_soup=True`.
  - Artifact: `distillation/results/student/student-qwen3-1.7b-v9.2-b2-raokupper-3ep-ord0p15-lr15e5-gpt0611-k5gated-2026-11-29-sv375410074/` (`96.7 MB`; giữ `checkpoint-best-soup`, `reader_B2/`, `student_B2/`, manifests & logs).
  - Reader B2 Val: `e1=0.5802 → e2=0.6486 → e3=0.6800` (selected), `soup=0.6688`.
  - Student B2 Val (`420` pairs): `e1=0.6003 → e2=0.6455 → e3=0.6652`, **`soup=0.6681`** (selected, Exact `0.3476`).
  - Test (`410` pairs, `soup`): **Macro F1 `0.6796`** (`-1.25 pts` vs `V9.2` 24/11 `0.6921`), Exact `0.3561`, Invalid `0` | `R1=0.7226, R2=0.7015, SAME=0.6148` | `App=0.7189, Aro=0.7021, Pal=0.6281, Tas=0.6597`. (Hạ `lr`/`head_lr` làm thiếu hội tụ trong 3 epoch.)

## Cập nhật 23/11/2026 — `V8.1` Null-Sink Pooling & `V9.1_Ordinal` CORAL

### 1. `V8.1 A1` (`nguyentwinhter/v8-1-23-11`) — **COMPLETE** *(kỷ lục mới họ V8)*
- **Artifact**: `distillation/results/student/student-qwen3-1.7b-v8.1-a1-gpt0611-semantic-2026-11-23-seed42` (`Qwen3-1.7B_sem_v8.1_A1_e3_261122-203001Z`).
- **Cấu hình**: `family=pooling_nullsink`, Qwen3-1.7B, GPT0611, `lambda=1.0`, `tau=0.3`, `presence_lambda=0.25`, `aux_cls_weight=0.25`, `lora_lr=2e-4`, `head_lr=5e-4`, `verb_lr=1e-4`, `verbalizer_init=pretrained_embeddings`, `none_placeholder=[unquoted]`, native FP16, seed 42, `1.243/1.245` updates (`2` scaler-skipped ở e1), `~25.6 phút/epoch`.
- **Val Macro-Class F1**: e1 `0.6358` → e2 `0.6520` → **e3 `0.6574`** (best).
- **Test (best = e3)**: Macro-Class F1 **`0.6727`** (`+0.08 pts` vs `V8 A1` `0.6719`), Macro-Aspect `0.6669`, Micro `0.6660`, Pair Exact **`35.37%`** (`+0.98 pts`), Invalid `0`, tốc độ **`47.3s` / 410 pairs** (`8.66 pairs/s`, peak VRAM `2.86 GB`).
  - Per-aspect Test F1: Appearance `0.6732` (`-2.75`), Aroma `0.6845` (`-2.32`), **Palate `0.6254`** (`+2.86`), **Taste `0.6844`** (`+2.11`).
  - Per-class Test F1: R1 `0.7081`, R2 `0.6898`, SAME `0.6202` (`same_gap = 0.0787`).
  - Phân rã lỗi (`400` lỗi / 1.640 slots): `SAME ↔ R1/R2 = 290 (72.5%)` (`R→S: 155`, `S→R: 135`), `R1 ↔ R2` flip `15 (3.75%)`, `MISSING → Real` FP `41`, `Real → MISSING` FN `54`.
- **Audit (`branch_diagnostics`, `calibration`, `null_sink`)**:
  - `evidence_mass_per_aspect` (e3): `0.791 / 0.814 / 0.615 / 0.615`; `null_mass_on_evidence_sides = 0.0329` vs `null_mass_on_none_sides = 0.8952` (`3.483` supervised NONE sides).
  - Trên Test: **`classifier_only = 0.6698`** (`logit_rms = 6.20`, tăng vọt từ `0.2899` của `V8 A1`), `verbalizer_only = 0.1930` (`logit_rms = 0.22`), kết hợp **`0.6727`** (`+0.29 pts`).
  - `null_missing_separation = 0.8429` (`gold_missing = 0.8943`, `gold_active = 0.0515`; App `0.966/0.010`, Aro `0.908/0.083`, Pal `0.872/0.110`, Tas `0.684/0.034`).
  - Calibration: `ECE = 0.1094`, `gold_label_ce = 0.7391`, `mean_entropy = 0.3596`, `conf_correct = 0.8909` vs `conf_wrong = 0.7807`.

### 2. `V9.1_Ordinal B2` (`nguyentwinhter/v9-1-23-11`) — **COMPLETE**
- **Artifact**: `distillation/results/student/student-qwen3-1.7b-v9.1-ordinal-b2-gpt0611-semantic-2026-11-23-seed42` (`Qwen3-1.7B_sem_v9.1_student_B2_e3_261122-215754Z`).
- **Cấu hình**: `family=query_ordinal`, Qwen3-1.7B, GPT0611, `beta=1.0`, `T=2.0`, `w_kl=0.5`, `ordinal_lambda=0.25`, `aux_cls_weight=0.25`, `lora_lr=2e-4`, `head_lr=5e-4`, `verb_lr=1e-4`, native FP16, seed 42, Reader `1.243/1.245` (`2` skipped) / Student `1.242/1.245` (`3` skipped).
- **Reader B2**: Val Macro-Class F1 e1 `0.6007` → **e2 `0.6679`** (selected, `+0.75 pts` vs `V9 B2` Reader `0.6604`) → e3 `0.6672` (`~26.6 phút/ep`). Feature+logit cache (`1.660` pairs, `valid=[1660]*4`): train acc `85.4% / 90.3% / 89.5% / 82.4%`, entropy `0.397 / 0.427 / 0.341 / 0.534`, feature var `0.690 / 0.660 / 0.528 / 0.518`.
- **Student B2**: Val Macro-Class F1 e1 `0.6454` → e2 `0.6762` → **e3 `0.6886`** (`+1.66 pts` vs `V9 B2` Val `0.6720`, `~25.9 phút/ep`; `raw_ordinal_loss`: `0.4890 → 0.3370 → 0.2671`).
- **Test (best = e3)**: Macro-Class F1 **`0.6741`** (`-1.01 pts` vs `V9 B2` `0.6842`), Macro-Aspect `0.6675`, Micro `0.6670`, Pair Exact `34.63%`, Invalid `0`, tốc độ **`48.0s` / 410 pairs** (`8.54 pairs/s`, peak VRAM `2.86 GB`).
  - Per-aspect Test F1: **Appearance `0.6971`** (`+1.18`), Aroma `0.6973` (`-1.76`), Palate `0.6026` (`-5.13`), Taste `0.6732` (`-0.18`).
  - Per-class Test F1: R1 `0.7147`, R2 `0.6917`, SAME `0.6159` (`same_gap = 0.0873`).
  - Phân rã lỗi (`405` lỗi / 1.640 slots): `SAME ↔ R1/R2 = 296 (73.1%)` (`R→S: 152`, `S→R: 144`), `R1 ↔ R2` flip **`13 (3.21%)`** (giảm từ `17` ở `V9 B2`), `MISSING → Real` FP `58`, `Real → MISSING` FN `38`.
- **Audit (`branch_diagnostics`, `coral_geometry`, `calibration`)**:
  - CORAL ordering chuẩn: `coral_ordering_preserved = true`, `coral_score_mean_by_gold`: `R2 = -1.7474`, `SAME = -0.0793`, `R1 = +1.8743`; `ordinal_missing_separation = 0.7965` (`gold_missing = 0.8560`, `gold_active = 0.0595`).
  - Tuy nhiên `half_gap` học được khá hẹp (`0.712–0.743`, `b1≈+0.73, b2≈-0.73`) so với biên độ score `[-1.75, +1.87]` → nhánh `classifier_only = 0.4821` (`R1=0.6714, R2=0.6335`, **`SAME=0.1414`**), trong khi `verbalizer_only = 0.6609` (`SAME=0.6469`), kết hợp **`0.6741`**.
  - Calibration cải thiện rõ: `ECE = 0.0959`, `gold_label_ce = 0.6509` (tốt hơn `V8.1` `0.7391`), `mean_entropy = 0.4165`, `conf_correct = 0.8883` vs `conf_wrong = 0.7290`.

### 3. `V9 B1` — Matched FP16 Control (`nguynnguynhung/v9-23-11`) — **COMPLETE**
- **Artifact**: `distillation/results/student/student-qwen3-1.7b-v9-b1-gpt0611-semantic-2026-11-23-seed42` (`Qwen3-1.7B_sem_v9_student_B1_e3_261122-220749Z`).
- **Cấu hình**: Đối chứng khớp hoàn toàn với `V9 B2` (22/11) — native FP16, `pretrained_embeddings` verbalizer, `[unquoted]`, `beta=1.0`, `T=2.0`, `w_kl=0.5`, seed 42, Reader `1.242/1.245` (`3` skipped) / Student `1.242/1.245` (`3` skipped); điểm khác duy nhất là Reader B1 **không** nhận Teacher evidence (`UNAVAILABLE`).
- **Reader B1**: Val Macro-Class F1 e1 `0.6038` → e2 `0.6413` → **e3 `0.6718`** (`~26.5 phút/ep`). Feature+logit cache (`1.660` pairs): train acc `92.7% / 96.1% / 95.5% / 92.8%`, entropy `0.285 / 0.205 / 0.194 / 0.340`, feature var `0.440 / 0.395 / 0.238 / 0.338`.
- **Student B1**: Val Macro-Class F1 e1 `0.5876` → e2 `0.6621` → **e3 `0.6638`** (`~26.9 phút/ep`).
- **Test (best = e3)**: Macro-Class F1 **`0.6745`** (`+0.12 pts` vs `V9 B1` BF16 cũ `0.6733`), Macro-Aspect `0.6719`, Micro `0.6685`, Pair Exact **`35.85%`**, Invalid `0`, tốc độ **`48.3s` / 410 pairs** (`8.49 pairs/s`, peak VRAM `2.86 GB`).
  - Per-aspect Test F1: Appearance `0.6991`, Aroma `0.7209`, Palate `0.6068`, Taste `0.6608`.
  - Per-class Test F1: R1 `0.6838`, R2 `0.7094`, SAME `0.6303` (`same_gap = 0.0663`).
  - Phân rã lỗi (`396` lỗi): `SAME ↔ R1/R2 = 289 (73.0%)` (`R→S: 154`, `S→R: 135`), `R1 ↔ R2` flip `21 (5.30%)`, `MISSING → Real` FP `46`, `Real → MISSING` FN `40`.
- **Audit & Đối chiếu nhân quả `V9 B2 − V9 B1` (cùng FP16)**:
  - `branch_diagnostics`: `classifier_only = 0.6238` (`logit_rms = 1.13`), `verbalizer_only = 0.6641` (`logit_rms = 2.15`), kết hợp `0.6745`; `ECE = 0.1010`.
  - **`B2 (0.6842) − B1 (0.6745) = +0.97 pts` trên Test** (`+0.82 pts` trên Val), tập trung vào **Palate (`+4.71 pts`: `0.6539` vs `0.6068`)**, **Taste (`+1.42 pts`)** và đẩy `classifier_only` từ `0.6238 → 0.6630` (`+3.92 pts`) — xác nhận đóng góp thực của Teacher evidence trong Privileged-Reader KD dưới điều kiện khớp precision/head.

---

## Cập nhật 22/11/2026 — Sau khi nâng cấp FP16 + pretrained verbalizer + `[unquoted]`

### 1. `V8 A1` (`twinhter/v8-22-11`) — **COMPLETE**
- **Artifact**: `distillation/results/student/student-qwen3-1.7b-v8-a1-gpt0611-semantic-2026-11-22-seed42` (`checkpoint-best-e3`).
- **Cấu hình**: Qwen3-1.7B, GPT0611, `lambda=1.0`, `tau=0.3`, `verbalizer_init=pretrained_embeddings`, `none_placeholder=[unquoted]`, native FP16, seed 42, 3 epochs (~25.5 phút/epoch, nhanh hơn 2.6× so với 68 phút/epoch cũ).
- **Val Macro-Class F1**: e1 `0.6449` → e2 `0.6542` → **e3 `0.6770`** (best).
- **Test (best = e3)**: Macro-Class F1 **`0.6719`** (+2.13 pts so với V8 A1 cũ `0.6506`), Macro-Aspect `0.6671`, Micro `0.6664`, Exact Match `34.39%`, Invalid `0`.
  - Per-aspect Test F1: Appearance `0.7007`, Aroma `0.7077`, Palate `0.5968`, Taste `0.6633`.
- **Audit (`branch_diagnostics` & `evidence_mass`)**:
  - `evidence_mass_per_aspect` (e3): `0.929 / 0.892 / 0.769 / 0.700`; `raw_guide_loss`: `0.0161 → 0.0017`.
  - Trên Test: `verbalizer_only = 0.6625` (`logit_rms = 2.96`), `classifier_only = 0.2899` (`logit_rms = 0.87`), kết hợp `0.6719` (`+0.94 pts`).

### 2. `V9 B2` (`nguyentwinhter/v9-22-11`, `sv372602603`) — **COMPLETE** *(kỷ lục mới họ Track B)*
- **Artifact**: `distillation/results/student/student-qwen3-1.7b-v9-b2-gpt0611-semantic-2026-11-22-seed42-sv372602603` (`Qwen3-1.7B_sem_v9_student_B2_e3_261122-153126Z`). *(Bản chạy trước đó bị lỗi `TypeError` unary `-` ở cuối `cache_reader_features`, đã vá và chạy lại hoàn tất ở `sv372602603`.)*
- **Cấu hình**: Qwen3-1.7B, GPT0611, `beta=1.0`, `T=2.0`, `w_kl=0.5`, `head_lr=5e-4`, `verbalizer_init=pretrained_embeddings`, `none_placeholder=[unquoted]`, native FP16, seed 42, `1.242/1.245` updates (`3` scaler-skipped ở cả Reader và Student).
- **Reader B2**: Val Macro-Class F1 e1 `0.6185` → e2 `0.6432` → **e3 `0.6604`** (~26.1 phút/ep). Feature+logit cache (`1.660` pairs, `valid=[1660]*4`): train acc `93.4% / 96.1% / 94.2% / 92.7%`, entropy `0.248 / 0.209 / 0.205 / 0.321`, feature var `0.442 / 0.412 / 0.303 / 0.294`.
- **Student B2**: Val Macro-Class F1 e1 `0.6205` → e2 `0.6662` → **e3 `0.6720`** (~25.3 phút/ep; `z_var` e3 `0.421 / 0.393 / 0.282 / 0.279`, `cos` e3 `0.036–0.085`, `kl` e3 `0.155–0.213`).
- **Test (best = e3)**: Macro-Class F1 **`0.6842`** (`+1.09 pts` so với `V9 B1` `0.6733`, `+3.19 pts` so với `V9 B0` `0.6523`, `+1.23 pts` so với `V8 A1` `0.6719`), Macro-Aspect `0.6823`, Micro `0.6776`, Pair Exact `34.63%`, Invalid `0`, tốc độ **`47.1s` / 410 pairs** (`8.71 pairs/s`, peak VRAM `2.86 GB`).
  - Per-aspect Test F1: Appearance `0.6853`, Aroma `0.7149`, **Palate `0.6539`** (vượt cả `V3.3 4-ch` `0.6516` và `V3.4` `0.6355`), Taste `0.6750`.
  - Per-class Test F1: R1 `0.7200`, R2 `0.7045`, **SAME `0.6281`** (`gap = 0.084`). Phân rã lỗi (`388` lỗi): **`SAME ↔ R1/R2 = 282 (72.7%)`** (`R→S: 147`, `S→R: 135`), `R1 ↔ R2` flip `17`, `MISSING → Real` FP `48`, `Real → MISSING` FN `41`.
- **Audit (`branch_diagnostics`)**: `classifier_only = 0.6630` (`logit_rms = 1.12`), `verbalizer_only = 0.6827` (`logit_rms = 1.82`), kết hợp **`0.6842`** — hai nhánh cân bằng và khỏe, không bị sập nhánh như `V8 A1`.

### Hyperparams & Các lỗi đã phát hiện / khắc phục (`15/11 → 22/11`)
- **Hyperparams chuẩn**: Qwen3-1.7B NF4, LoRA `r=16/α=32/dropout=0.05` (`lr=2e-4`), head (`lr=5e-4`), `dim=128`, eff. batch `8` (`1.245` updates/3 ep), `max_grad_norm=1.0`, `warmup=5%`. `V8`: `λ=1.0, τ=0.3`. `V9`: `β=1.0`, `kd_temperature=2.0`, `logit_kd_weight=0.5`.
- **Lỗi hiệu năng 15/11 (`68 phút/epoch`)**: `compute_dtype=bfloat16` bị giả lập trên Tesla T4 (CC 7.5) → sửa sang **native FP16** giảm còn **`~25.5–26 phút/epoch`** (nhanh hơn `2.6×`, peak VRAM `~3.05 GB`).
- **Lỗi khởi tạo & placeholder 15/11**: `verbalizer` khởi tạo ngẫu nhiên gây chậm ở e1 (`0.2517`) và chuỗi `"NONE"` trùng từ tự nhiên → đổi sang **`pretrained_embeddings`** init + placeholder **`[unquoted]`**, đẩy e1 lên `0.6185` (V9 Reader) / `0.6449` (V8 A1) và Test V8 A1 lên `0.6719` (`+2.13 pts`).
- **Hạn chế còn tồn tại**: `V8` (trước khi vá `verbalizer_lr`/`aux_cls_weight`) dù attention bám span tốt (`ev_mass=0.70–0.93`) nhưng nhánh `classifier_only` yếu (`0.2899`) và `Palate` tụt (`0.5968`); `V9 B2` đạt kỷ lục Track B **`0.6842`** (`Palate 0.6539`) nhưng `SAME` vẫn là nút thắt lớn nhất (`0.6281`, `72.7%` lỗi ở biên `SAME ↔ R1/R2`).

---

## Audit & Review đợt 15/11/2026 (`V8 A0/A1`, `V9 B0/B1` — trước khi fix FP16/verbalizer)

Ngày: 15/11/2026. Phạm vi: Student Qwen3-1.7B, semantic, Teacher GPT 06/11. Tài liệu độc lập để gửi reviewer; các dữ kiện cần thiết được ghi trực tiếp, không cần mở hyperlinks. Chưa sửa implementation, chưa training hoặc inference thêm. A2/B2 chưa nằm trong phạm vi chạy tiếp hiện tại.

## 1. Kết luận hiện tại và mức độ chắc chắn

**V8/V9 đã thay cả cách đọc representation và cách dự đoán nhãn so với V3/V3.1. Vì vậy head là trọng tâm cần review, nhưng chưa có bằng chứng xác nhận head bị lỗi hoặc chính chiều 128 làm giảm F1.**

| Điều đã xác nhận | Điều chưa thể kết luận |
|---|---|
| A0/B0, hai baseline classification không auxiliary, đã thấp hơn các baseline generative tốt trước đây. | Toàn bộ khoảng cách là do head, thay vì tổ hợp head, input/prompt, objective và tối ưu hóa. |
| Head mới khởi tạo ngẫu nhiên; LoRA và head cùng được cập nhật. | Head không học hoặc gradient bị ngắt. Audit không ủng hộ nhận định này. |
| V8 A1 tăng evidence pooling mass và tăng nhẹ F1 so với A0. | Chú ý vào evidence đã chuyển thành năng lực so sánh đúng; tác dụng riêng của Teacher đã chắc chắn. |
| V9 B1 cải thiện so với B0. Reader B1 không được cấp evidence. | Evidence GPT không hữu ích trong V9. Chưa có kết quả B2 để đánh giá điều này. |
| Các runs đủ Gold exposure, đủ updates, không lỗi parse; mọi input nằm dưới token cap. | Implementation chắc chắn không còn bug. Các audit này chỉ loại trừ được một số dạng lỗi. |

Vấn đề nghiên cứu cần giải quyết trước: **hệ classification mới có giữ được khả năng so sánh của backbone pretrained không, và auxiliary hiện tại có tác động vào đúng quyết định nhãn không?**

## 2. Bài toán, dữ liệu và sự khác biệt với V3.1

- Input chính: hai beer reviews của cùng người viết. Predict đồng thời appearance, aroma, palate, taste.
- R1/R2: ưu tiên Review 1/2. SAME: hai phía có thông tin aspect nhưng không xác lập được ưu tiên rõ ràng hoặc đánh giá tương đương. MISSING: ít nhất một phía thiếu thông tin aspect theo annotation hiện tại.
- Dataset giữ nguyên: train 3.320 pairs/332 reviewers; validation 420/42; test 410/41. Một review được tái sử dụng trong nhiều pairs cùng split; 3.320 pairs không phải 3.320 văn bản độc lập hoàn toàn. Audit trước không thấy reviewer/exact review text overlap giữa các split.
- Teacher JSONL: `teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl`. Evidence có cấu trúc theo aspect và review; các chunks cách nhau bằng `;`, absence là `NONE`.
- Theo importer audit 14/11, 3.312/3.320 records được chấp nhận, gồm 2.842 effective High và 470 Low. V8/V9 cố định **1.660 High IDs** lấy nguyên từ Rationale V3.1.0 GPT audit, không chọn lại quota hoặc sửa Teacher evidence.
- Gold task vẫn học đủ 3.320 pairs, mỗi pair đủ bốn Gold labels. Teacher/audit status không thay Gold.

Ví dụ format Teacher, chỉ minh họa cấu trúc, không phải bằng chứng từ một sample thực tế:

```text
aroma: Review 1: faint citrus aroma ; subtle and delightful | Review 2: overpowering and unpleasant
```

| Thành phần | Rationale V3.1.0 | V8/V9 hiện tại |
|---|---|---|
| Cách predict | Autoregressive LM sinh label text. | Một forward cho logits `[batch, 4 aspects, 4 classes]`; argmax mỗi aspect. |
| Output head | Vocabulary/LM head pretrained. | Head classification mới, khởi tạo từ đầu. Backbone vẫn pretrained. |
| Teacher supervision | Selected pairs học thêm task sinh evidence, tách task labels. | V8: masks cho pooling loss. V9: feature targets từ một Reader đã train. |
| Kết nối giữa các nhãn | Sinh autoregressive có thể sử dụng labels đã sinh trước đó. | Bốn phân phối dùng chung backbone, nhưng CE cộng theo aspect; không condition trên labels dự đoán của aspect khác. |
| Inference evidence | Main Rationale label task không được cấp Teacher evidence. | Student V8/V9 không nhận Teacher evidence và không sinh evidence. |

Đối chiếu gần nhất là Rationale V3.1.0 GPT: cùng nguồn Teacher/SHA, cùng 1.660 selected IDs, 3.320 Gold pairs/epoch và 1.245 updates. Tuy nhiên số forward tokens, prompt, output head và auxiliary objective khác; đây không phải comparison chỉ đổi một loss.

## 3. Pipeline thực tế

### 3.1. Preprocessing và model input chung

```text
Dataset Gold + Teacher JSONL đã inference
  → preprocessing/label mapping hiện có
  → importer validate, normalize và giữ record theo priority
  → kiểm Teacher/data hash + cố định 1.660 selected High IDs
  → tokenization toàn chat, không truncation
  → backbone pretrained + LoRA + head mới
```

Gold labels được đưa vào tensor targets, không đưa vào text input. Các trường audit/gold-check/priority không được đưa vào model input. Teacher text chỉ đi vào Reader của B2; với A1 nó được dùng offline để tạo masks.

System prompt hiện tại, nguyên nội dung:

```text
You are an expert beer-review analyst comparing two reviews written by the same person.
Appearance: color, clarity, head/foam, lacing.
Aroma: smell, nose, aroma notes.
Palate: mouthfeel, body, carbonation, smoothness, texture.
Taste: flavor, sweetness, bitterness, aftertaste, finish.
R1: Review 1 is preferred. R2: Review 2 is preferred.
SAME: both contain aspect evidence without a clear preference.
MISSING: at least one review lacks sufficient aspect evidence.
Use explicit aspect-specific information; do not invent information or external beer knowledge.
Decide all four aspects using the four queries at the end.
```

User content của Student, giống nhau giữa train và validation/test:

```text
Review 1:
<full review 1>

Review 2:
<full review 2>

appearance: ?
aroma: ?
palate: ?
taste: ?
```

Chat template dùng system + user, `add_generation_prompt=False`, `enable_thinking=False`. Không có assistant target tokens vì không training bằng text generation.

Query positions được xác định bằng offsets của final tokenization tại dấu `?` sau từng tên aspect. Đây là tokens văn bản bình thường, không phải bốn special tokens mới. V9 đọc states tại các vị trí này. V8 dùng bốn learned query vectors riêng trong head; không dùng `query_positions` để lấy bốn query states.

### 3.2. V8: Evidence Pooling

```text
System + reviews + four textual queries
  → Qwen AutoModel + LoRA
  → last_hidden_state [B,T,2048]
  → Linear 2048→128 cho từng token
  → bốn learned aspect queries, mỗi query 128 chiều
  → softmax weights riêng trên tokens Review 1 / Review 2
  → pooled u1, u2 cho từng aspect
  → concat(u1, u2, u1-u2, u1*u2, global, aspect_query) [B,4,768]
  → Linear 768→128 → GELU → LayerNorm
  → shared Linear 128→4
  → logits [B,4,4] → bốn predicted labels

Gold labels ───────────────────────────────→ Gold CE
Teacher evidence → token masks → pooling mass → guide loss (chỉ train)
```

`global` là projected hidden state tại token cuối thực sự của toàn input, lặp lại cho bốn aspects. Nó có context của cả hai reviews. Token weights là một cơ chế pooling của head, **không phải attention matrices bên trong Transformer**.

Mỗi aspect dùng cùng learned query để score tokens của hai phía; masks Review 1/2 tạo hai softmax riêng. Teacher mask không thay predicted weights, không ép dùng Teacher-pooled vector. Train và inference đều dùng pooling Student tự học.

Với pair `i`, aspect `a`, review side `s`:

```text
L_gold(i) = mean_a CE(logits[i,a], gold[i,a])
mass(i,a,s) = sum_t pooling_weight[i,a,s,t] × evidence_mask[i,a,s,t]
side_loss(i,a,s) = max(0, tau - mass(i,a,s))²
L_guide(i) = mean side_loss trên valid sides của pair i
             (0 nếu pair không có valid side)
L(i) = L_gold(i) + lambda × L_guide(i)
```

- A0: `lambda=0`; A1: `lambda=1`, `tau=0.3`; dimension 128. A2 được định nghĩa là random masks nhưng chưa có kết quả trong tập phân tích này.
- Guide loss không biết nhãn preference R1/R2/SAME; hướng dẫn nhãn vẫn đến từ Gold CE. Difference/product và MLP cung cấp một kênh học so sánh, nhưng guide loss tự nó không xác lập quan hệ ưu tiên.
- Alignment theo từng chunk, contiguous sau Unicode/case/punctuation/whitespace normalization; offsets gắn vào full chat. Chunk nhiều vị trí là ambiguous. Một chunk lỗi làm side đó mất guide, Gold vẫn giữ.
- `NONE` không có lexical guide. Không selected cũng có guide loss bằng 0.

### 3.3. V9: Reader → frozen features → Student

```text
Stage 1 — Reader
  system + reviews + Teacher evidence hoặc UNAVAILABLE + four queries
    → Qwen AutoModel + LoRA
    → lấy hidden states tại bốn query positions [B,4,2048]
    → Linear 2048→128 → GELU → LayerNorm → z_reader [B,4,128]
    → shared Linear 128→4 → Gold CE

Stage 2 — Freeze và cache
  selected Reader checkpoint, eval mode, không gradient
    → forward 1.660 selected train pairs
    → cache FP16 z_reader [1660,4,128] + validity mask

Stage 3 — Student, khởi tạo mới
  system + reviews + four queries, không Teacher evidence
    → Qwen AutoModel + LoRA + cùng kiến trúc query head
    → z_student [B,4,128] + logits [B,4,4]
    → Gold CE + beta × feature loss
```

Reader có đoạn này ngay trước four queries:

```text
Teacher evidence:
<four aspect lines, hoặc UNAVAILABLE>
```

| Variant | Reader | Teacher evidence đi vào Reader? | Student |
|---|---|---|---|
| B0 đã chạy | Không train Reader/cache. | Không. | Gold CE, beta=0. |
| B1 đã chạy | Qwen3-1.7B train Gold CE; luôn `UNAVAILABLE`. | **Không**, kể cả selected pairs. | Gold CE + beta=1 feature KD từ Reader B1. |
| B2 chưa có kết quả ở đây | Cùng kiểu Reader; evidence ở selected pairs, còn lại `UNAVAILABLE`. | Có trên selected train pairs. | Feature KD từ Reader B2; chưa đánh giá hiệu quả. |

Reader và Student đều bắt đầu từ base Qwen; Student không warm-start từ Reader adapter hoặc generative checkpoint cũ. B0/B1 cùng Student initialization hash. Reader mặc định chọn epoch cuối để tạo cache; Student chọn best validation.

```text
distance(i,a) = 1 - cosine(z_student[i,a], stop_gradient(z_reader[i,a]))
L_feature(i) = mean distance trên valid aspects của selected pair i
               (0 trên non-selected pairs)
L(i) = mean_a CE(logits[i,a], gold[i,a]) + beta × L_feature(i)
```

`KD_VALIDITY_POLICY=all_selected`: đủ bốn aspects của 1.660 selected pairs được KD, kể cả both-NONE. Tổng 6.640 KD targets/epoch. B1 dùng cùng selection mặc dù Reader không thấy evidence. Feature loss không truyền gradient vào Reader và không matching logits hoặc phân phối class.

### 3.4. Update weights, checkpoint và validation/test

| Thành phần | Cấu hình thực tế |
|---|---|
| Backbone | Qwen3-1.7B, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, NF4 double quantization. |
| Trainable | LoRA r16/alpha32/dropout0.05 trên q/k/v/o/gate/up/down projections; toàn bộ custom head. Base weights ngoài LoRA frozen. |
| Head storage | Parameters FP32; forward nằm trong autocast, không được hiểu là mọi phép tính head đều FP32. Pooling scores/CE/cosine có ép FP32 theo code. |
| Optimizer | Một AdamW parameter group chung cho LoRA và head: LR2e-4, weight decay0.01. Không có head-specific LR hoặc giai đoạn chỉ train head. |
| Schedule | Linear decay về 0 trong ba epoch; warmup0; global gradient clipping1.0. |
| Batch/DDP | Hai T4; batch/GPU1, accumulation4 → effective batch8; shuffle `seed+epoch`; seed42 cho Python/NumPy/CPU/CUDA. |
| Budget | 3.320 Gold pairs/epoch, mỗi pair đúng một Gold CE đủ bốn aspects; 415 updates/epoch, 1.245 updates/stage. Không append evidence examples. |
| Normalization | Backward theo tổng real pairs trong accumulation window; DDP average được bù đúng world size, không chia thêm lần nữa cho accumulation. Main runs không padding. |
| Input cap | 2.048 toàn chat, không truncate. Max thực đo Student train/val/test: 1.201/1.132/868. Reader B1 train max1.207. |
| Validation | Sau mỗi epoch, đủ420pairs, reviews-only Student; CE cùng forward, bốn argmax rồi serialize để dùng evaluator hiện có. |
| Checkpoint | Student best validation macro-class F1; tie chọn epoch sau. Reader B1 chọn epoch3 theo `last_epoch`. Checkpoint gồm LoRA + `head.pt` + tokenizer/config/metadata. |
| Test | Đủ410pairs, chỉ selected Student checkpoint, reviews-only, không Teacher/audit/Gold input. Không sinh evidence; không có evidence score trong headline F1. |

**Precision cần reviewer lưu ý:** `run_setup.json` của tất cả runs ghi `compute_dtype=torch.bfloat16`, GPU là hai Tesla T4. Guide trước mô tả FP16 trên T4; cần dùng log thực tế khi review. Code chọn dtype bằng `torch.cuda.is_bf16_supported()` không có đối số, bật GradScaler chỉ khi dtype là FP16. Vì vậy trong các runs BF16 này, scaler tắt; “0 scaler-skipped updates” không phải bằng chứng kiểm chứng tính ổn định của một run FP16. Chưa có đối chứng để quy F1 cho precision hoặc kết luận kernel đã chạy native/emulated theo cách nào.

Môi trường trong run: Python3.13.16, torch2.11.0+cu130, transformers4.56.2, peft0.21.2, bitsandbytes0.50.2, accelerate1.10.1, tokenizers0.22.2. Không mặc định môi trường này tương đương các runs tháng10.

## 4. Kết quả và audit quan trọng

### 4.1. Metrics và tính hợp lệ của phép so

Macro-class F1 dưới đây là trung bình F1 R1/R2/SAME theo evaluator hiện có. MISSING không vào trung bình như lớp thứ tư, nhưng Gold MISSING bị đoán thành ba lớp vẫn có thể tạo FP. Training CE vẫn có đủ bốn classes. Không đổi semantics này khi phân tích.

| Run | Selected epoch | Best val F1 | Test F1 | Ghi chú |
|---|---:|---:|---:|---|
| V3 Rationale, Teacher Qwen14B | Theo validation | 0.6808 | 0.7053 | Mốc lịch sử; Teacher, head, auxiliary và budget khác. |
| V6.1 Rationale, GPT01/11 | 3 | 0.6655 | 0.7022 | Mốc lịch sử; GPT corpus và bridge khác. |
| V3.1.0 Rationale, GPT06/11 | 3 | 0.6975 | 0.6931 | Cùng Teacher/SHA, selected1.660 IDs và Gold updates với runs mới. |
| V3.1.0 Label-First, GPT06/11 | 3 | 0.6928 | 0.6835 | Selected1.200 IDs; không coi coverage matched. |
| V8 A0 | 2 | 0.6492 | 0.6415 | Không guide loss. |
| V8 A1 | 3 | 0.6509 | 0.6506 | Guide loss từ Teacher masks. |
| V9 B0 | 3 | 0.6637 | 0.6523 | Không Reader/KD. |
| V9 B1 | 3 | 0.6757 | 0.6733 | KD từ no-evidence Reader. |

F1 các runs mới và ba mốc Rationale V3/Qwen14B, V6.1/GPT01/11, V3.1.0/GPT06/11 đã được tính lại từ saved predictions: khớp metrics. Cùng410sample hashes; Gold của runs mới đối chiếu CSV gốc: khớp. Không có dấu hiệu khoảng cách do lấy nhầm split hoặc nhầm micro/macro F1.

| Test macro F1 theo aspect | Rationale V3.1.0 GPT06/11 | A0 | A1 | B0 | B1 |
|---|---:|---:|---:|---:|---:|
| Appearance | 0.6858 | 0.6707 | 0.6316 | 0.6911 | 0.6570 |
| Aroma | 0.7364 | 0.6645 | 0.7205 | 0.6660 | 0.7112 |
| Palate | 0.6456 | 0.6152 | 0.6075 | 0.6062 | 0.6395 |
| Taste | 0.6915 | 0.6145 | 0.6369 | 0.6371 | 0.6734 |

| Test F1 theo class | Rationale V3.1.0 GPT06/11 | A0 | A1 | B0 | B1 |
|---|---:|---:|---:|---:|---:|
| R1 | 0.7326 | 0.6783 | 0.6786 | 0.6804 | 0.6918 |
| R2 | 0.7102 | 0.6775 | 0.6758 | 0.6788 | 0.7088 |
| SAME | 0.6364 | 0.5687 | 0.5972 | 0.5978 | 0.6192 |

A1 cải thiện aroma/SAME so với A0 nhưng giảm appearance; B1 cải thiện ba aspects nhưng giảm appearance so với B0. Không có improvement đồng đều. Cả A1/B1 đều có 278/438 Gold SAME đúng; A1 có215 SAME FP, B1 có182, Rationale đối chiếu có162. Vấn đề không chỉ là recall SAME mà còn phân biệt SAME với preference có hướng.

### 4.2. Learning trajectory

Train CE là online mean trong epoch, không phải score tất cả train bằng cùng checkpoint. Validation CE là score toàn split tại checkpoint cuối epoch. Không so trị số CE này với token CE của generative V3.1 như cùng một đại lượng.

| Stage | Val F1 e1 / e2 / e3 | Train Gold CE e1→e3 | Val Gold CE e1→e3 |
|---|---|---|---|
| A0 | 0.6315 / 0.6492 / 0.6445 | 0.8766→0.2664 | 0.7313→0.7978 |
| A1 | 0.6155 / 0.6411 / 0.6509 | 0.8620→0.2737 | 0.7239→0.7653 |
| B0 | 0.4898 / 0.6175 / 0.6637 | 1.0217→0.3987 | 0.9229→0.6992 |
| Reader B1 | 0.2517 / 0.6202 / 0.6685 | 1.0348→0.4678 | 0.9439→0.6633 |
| Student B1 | 0.6203 / 0.6743 / 0.6757 | 0.8996→0.3269 | 0.6858→0.6834 |

A0/A1 fit train tiến triển nhưng validation CE xấu hơn ở cuối; chưa đủ chứng minh một nguyên nhân overfitting duy nhất, nhưng không ủng hộ lời giải đơn giản “cứ tăng epochs”. B0 vẫn tiến triển rõ ở epoch3; B1 gần plateau về validation F1 từ epoch2. Không nên gọi cả V8/V9 là cùng một kiểu chưa hội tụ.

### 4.3. V8 có thực sự dùng evidence không?

| Coverage trên selected1.660 pairs | Số lượng |
|---|---:|
| Review/aspect sides có thể xét | 13.280 |
| Aligned và có lexical guidance | 9.695 |
| NONE, không có lexical target | 3.483 |
| Ambiguous chunks, bỏ guidance side | 102 |
| Actual guided pairs A1 | 1.655 |
| Actual guided aspects A1 | 5.696 |

102 ambiguous sides chỉ chiếm1,04% non-NONE sides. Không có bằng chứng pipeline làm mất phần lớn Teacher supervision do alignment.

| Online pooling audit | A0 e3 | A1 e3 |
|---|---:|---:|
| Mean evidence mass trên valid sides | 0.3247 | 0.4024 |
| Uniform reference mass | 0.0950 | 0.0950 |
| Fraction valid sides đạt mass≥0.3 | 51,82% | 71,83% |

A0 vẫn có các thống kê này để audit, nhưng lambda0 nên không học guide loss. A1 thay đổi pooling behavior thực sự. Tuy nhiên các số này đo trên train, online, không phải evidence localization trên validation/test.

A1 weighted guide loss e1/e2/e3: 0.007698 / 0.002169 / 0.002181. Tỷ phần trong `mean Gold CE + mean weighted guide` tương ứng0,885% /0,449% /0,791%. Đây là **tỷ phần giá trị loss, không phải gradient**. Khi side đạt threshold0.3, phần phạt của side bằng0, dù vẫn có70% pooling mass ở nơi khác. Thiết kế có chủ đích không ép toàn bộ mass vào evidence; mức threshold này chưa được chứng minh tối ưu.

### 4.4. V9 có học feature targets không?

B1 có1.660selected pairs ×4aspects =6.640 KD targets/epoch. Cache metadata xác nhận `input_has_evidence=false`, `reader_variant=B1`, `targets_frozen=true`. Caching không phải gọi lại GPT.

Student B1 mean feature loss toàn Gold pool e1/e2/e3: 0.18997 /0.08274 /0.05609. Vì đúng50%pairs nhận KD và mỗi selected pair có đủ4valid aspects, mean cosine similarity trên selected targets suy ra xấp xỉ0.6201→0.8878. Đây là fit representation targets trên train, chưa chứng minh hiểu evidence hoặc tăng hiệu quả so sánh.

Frozen Reader feature variance trung bình theo chiều, lần lượt appearance/aroma/palate/taste: 0.7398 /0.7535 /0.5928 /0.6249. Không thấy collapse toàn bộ về một vector hằng; metric này không kiểm chứng được effective rank, class separation hoặc giữ đầy đủ thông tin so sánh.

Reader B1 validation0.6685; Student B1 validation0.6757. Không có cơ sở gọi Reader score là trần cứng của Student, và cũng chưa có Teacher evidence contribution trong comparison này.

### 4.5. Head và LoRA có nhận gradient không?

Kiểm checkpoint `head.pt` xác nhận:

| Head | Shapes chính | Số parameters |
|---|---|---:|
| V8 | token projection `[128,2048]`, queries `[4,128]`, pair projection `[128,768]`, classifier `[4,128]` | 361.988 |
| V9 Reader/Student | projection `[128,2048]`, classifier `[4,128]` | 263.044 mỗi model |

Các lớp này được tạo mới bằng `nn.Linear`, query vectors bằng random normal; không lấy weights từ vocabulary head pretrained. Đây là compression2048→128, không phải lượng tử hóa backbone xuống128chiều.

Gradient diagnostics tại accumulation window/update đầu, rank0, trước global clipping:

| Stage | Head L2 / số tensors nonzero | LoRA L2 / số tensors nonzero |
|---|---|---|
| A1 | 22.2960 /9trên9 | 2.4840 /196trên392 |
| Student B1 | 10.8726 /6trên6 | 1.5226 /196trên392 |

Các gradients được ghi hữu hạn; hai rank đều có diagnostics. Một phần LoRA tensors bằng0 ở update đầu không tự chứng minh bug, vì zero-initialization của một nhánh LoRA có thể tạo hiện tượng này. Không có trajectory gradient theo từng nhóm về sau, không có gradient cosine giữa Gold/auxiliary, không có attribution riêng auxiliary→backbone.

Head có raw group norm lớn hơn LoRA ở cửa sổ đầu. Điều này đáng review cùng một LR/global clipping chung, nhưng **không chứng minh head lấn át gradient hoặc gây F1 thấp**: norms chưa được chuẩn hóa theo số parameters và chỉ đo tại một thời điểm.

### 4.6. Budget, runtime và bất định

- Tất cả năm stages A0/A1/B0/ReaderB1/StudentB1: mỗi epoch3.320actual Gold exposures,415successful updates; tổng1.245/stage;0dummy padding;0scaler-skipped updates. Selected checkpoint A0 ở830updates, A1/B0/B1 ở1.245updates; tổng training vẫn cùng1.245 Student updates.
- B1 còn chi phí train Reader1.245updates và frozen forward cache. Student-update budget matched với B0 không có nghĩa tổng pipeline compute matched.
- Train wall cộng ba epochs, chưa gồm validation/load: A0~199,8phút; A1~203,3; B0~195,1; ReaderB1~203,7; StudentB1~201,2; cacheB1~10phút.
- Test410pairs: A1~156,7giây; B1~157,8giây; Rationale V3.1.0 GPT~560,2giây riêng generation. Các số từ sessions riêng, không phải benchmark hardware/precision kiểm soát. Classification có lợi về thời gian và không lỗi format, dù hiện thua F1.
- Một seed42; không phải nhiều seed. Mốc0.7053 là tốt nhất trong nhiều cấu hình đã xem, không phải kỳ vọng mọi run phải đạt0.7.

Kiểm tra bổ sung trên saved test predictions: paired bootstrap10.000lần, seed42, resample41reviewer groups với replacement, cùng group weights cho hai models; mỗi lần tính lại macro-class F1 từ TP/FP/FN, giữ MISSING semantics:

| Chênh lệch test F1 | Điểm đo | Khoảng bootstrap95% |
|---|---:|---|
| A1−A0 | +0.0091 | [−0.0183, +0.0343] |
| B1−B0 | +0.0209 | [−0.0013, +0.0440] |
| A1−Rationale V3.1.0 GPT06/11 | −0.0425 | [−0.0706, −0.0138] |
| B1−Rationale V3.1.0 GPT06/11 | −0.0198 | [−0.0453, +0.0062] |

Khoảng này điều kiện trên checkpoints đã train, không chứa bất định training seed, không hiệu chỉnh việc đã xem nhiều runs/test nhiều lần. Nó ủng hộ nhận xét V8 A1 còn khoảng cách rõ trên tập hiện tại; chưa đủ kết luận B1 kém bền vững hoặc auxiliary gains đã chắc chắn.

## 5. Phân tích head: đâu là vấn đề thật, đâu mới là giả thuyết?

| Điểm cần review | Cơ sở từ code/audit | Đánh giá hiện tại |
|---|---|---|
| **Thay LM head pretrained bằng head mới làm đổi bài toán tối ưu** | A0/B0 thấp; head khởi tạo mới; backbone chỉ LoRA; optimizer/schedule giữ gần generative runs. | Nghi vấn ưu tiên cao. Head mới là hợp lệ về mặt kỹ thuật, nhưng chưa có baseline đủ mạnh để nói adaptation đã bảo toàn khả năng so sánh. Không khẳng định causal attribution. |
| **Bottleneck128 trước classifier** | V8 compress từng token trước pooling; V9 compress query states; shapes checkpoint đã xác nhận. | Có thể làm mất thông tin hoặc đơn giản hóa quá mức. Chưa đo information loss hoặc đối chiếu head không bottleneck; không mặc định128là sai. |
| **Một LR/schedule/global clipping cho head random và LoRA pretrained** | Một AdamW group; warmup0; không head warm-up; head norm đầu lớn hơn. | Cần reviewer đánh giá mức phù hợp. Chưa có bằng chứng phải tăng/giảm LR theo một hệ số cụ thể; giữ LR cũ không tự tạo comparison tối ưu công bằng. |
| **V8 pooling có bất đối xứng causal** | Tokens Review1 xuất hiện trước Review2 nên các states Review1 chưa thấy Review2; states Review2 có thể thấy Review1. Learned aspect query là tĩnh, không sinh từ toàn pair. | Tính chất kiến trúc đã xác nhận. Có thể hạn chế so sánh cân xứng, nhưng global-last-token và pair MLP vẫn thấy thông tin cả hai phía. Không được mô tả thành “model hoàn toàn không so sánh hai reviews”. Chưa định lượng tác động. |
| **Guide loss hướng dẫn vị trí hơn là quyết định** | Loss chỉ dùng mass tại Teacher masks, threshold0.3; không có relation target phụ. Mass tăng, F1 tăng nhỏ và không đều aspects. | Mismatch về nội dung supervision là rõ từ thiết kế; tác động nhân quả lên F1 chưa tách được. Tăng lambda không tự thêm thông tin quan hệ đang thiếu. |
| **V9 matching một learned feature space** | Cosine tại128chiều sau projection/GELU/LayerNorm; Reader/Student train riêng; không matching class distribution hoặc quan hệ giữa pairs. | Targets có thể chứa tín hiệu task hữu ích nhưng cũng chứa đặc tính representation không thiết yếu cho quyết định. B1 đã có gain nên không được gọi cơ chế vô dụng. Chưa có feature-quality diagnostic đủ mạnh. |
| **Bốn nhãn không còn autoregressive** | CE mean theo4aspects; không teacher-forced previous label tokens trong classifier. | Thay đổi thật so với generative formulation. Shared backbone vẫn cho phép tương tác thông tin aspects; không có bằng chứng label dependency là nguyên nhân chính. |
| **Precision/runtime khác mô tả và có thể khác các mốc cũ** | Logs hiện tại ghi BF16, guide mô tả FP16 trênT4. | Cần làm rõ và ghi đúng trước claim về head/throughput. Chưa có bằng chứng đây là nguyên nhân F1 thấp. |

Hai điểm không nên quy lỗi hiện tại: (1) Teacher evidence bị mất gần hết qua importer/alignment; actual coverage không ủng hộ điều đó. (2) Head/LoRA bị frozen nhầm hoặc không nhận gradient; diagnostics không ủng hộ. Các checks không loại trừ mọi bug về representation hoặc tối ưu.

## 6. Nội dung cần reviewer quyết định trước khi sửa

1. **Head và readout:** có đang thay quá nhiều thành phần so với backbone generative phù hợp dữ liệu ít? Có nên đơn giản hóa readout hoặc giữ đường dự đoán tận dụng pretrained label space? Nếu đề xuất đổi head, chỉ rõ giữ thành phần nào và vì sao; không mặc định classification luôn kém hoặc LM head luôn tốt hơn.
2. **Representation:** bottleneck, shared aspect head và causal pooling có phù hợp so sánh hai reviews không? Một thay đổi tối thiểu nào có thể kiểm chứng nghi vấn mà không gộp thêm nhiều enhancement?
3. **Optimization:** head random và LoRA có cần cách tối ưu khác nhau? Có dấu hiệu nào đủ mạnh để ưu tiên một sửa đổi thay vì chỉ đoán LR/epochs? Validation plateau/CE cần được đọc riêng cho V8 và V9.
4. **Auxiliary objective:** guide/cosine đang truyền thông tin gì, thiếu gì để phục vụ R1/R2/SAME? Đề xuất phải phân biệt tập trung vào evidence, fit feature targets và cải thiện quyết định nhãn.
5. **Claim:** phân loại rõ bug tái hiện được, nhược điểm thiết kế, giả thuyết tối ưu và thiếu phép đo. Không lấy attention mass/feature fit/High priority làm bằng chứng Student hiểu so sánh.

Ưu tiên hiện tại là review và làm rõ hệ classification/head, **chưa yêu cầu A2/B2 hoặc thêm full runs**. Không đổi Gold/data split/evaluator để cải thiện số đo. Các lựa chọn sửa nêu trên là câu hỏi review, chưa được implement hoặc khẳng định hiệu quả.

## 7. Nguồn thực tế và giới hạn audit

Code đã inspect:

```text
distillation/experiments/training/student_v8/SUDO_Student_EvidencePooling_V8.ipynb
distillation/experiments/training/student_v9/SUDO_Student_FeatureDistill_V9.ipynb
distillation/experiments/resources/student_evidence_classifier.py
distillation/experiments/resources/build_evidence_classifier_notebooks.py
```

Hàm/classes trọng tâm: `render_input`, `encode_pair`, `EvidencePoolHead`, `QueryHead`, `JointClassifier`, `load_classifier`, `gold_ce`, `guide_values`, `feature_values`, `loss_vectors`, `backward_pair_sum`, `train_classifier`, `evaluate_classifier`, `cache_reader_features`, `compute_dtype`.

Artifact identity, không suy variant từ tên kernel:

| Variant | Kernel | scriptVersionId | Kaggle version |
|---|---|---:|---:|
| A0 | nguyentwinhter/v8-15-11 | 369605900 | 3 |
| A1 | nguyentwinhter/v8-15-11 | 369610164 | 6 |
| B0 | twinhter/v9-15-11 | 369604342 | 1 |
| B1 | twinhter/v9-15-11 | 369614123 | 4 |

Các result folders dưới `distillation/results/student/`:

```text
student-qwen3-1.7b-v8-a0-gpt0611-semantic-2026-11-15-sv369605900
student-qwen3-1.7b-v8-a1-gpt0611-semantic-2026-11-15-sv369610164
student-qwen3-1.7b-v9-b0-gpt0611-semantic-2026-11-15-sv369604342
student-qwen3-1.7b-v9-b1-gpt0611-semantic-2026-11-15-sv369614123
student-qwen3-1.7b-v3.1.0-rationale-teacher-gpt0611-semantic-2026-11-14-complete-k1660-w1
```

Nguồn facts: `completed.json`, `run_setup.json`, `training_history.json`, `supervision_coverage.json`, `gradient_diagnostics_rank*.json`, validation/test metrics và predictions, `fixed_selection.json`, V9 feature-cache metadata, cùng tensor shapes trong selected checkpoint `head.pt`. Teacher SHA256: `91399d53ebc3ebc14d49a802783f92201673577d3ef750d397735ecdd1307b86`; train data hash: `6d09d2a4b1fcef2a`; selected IDs hash: `f90010845908891dd7ba424ea4c944dda6c57cea51fc765777bbabf269d41ab3`.

Các run-local `control_comparison_v2.json` đang `incomplete` vì controls chạy sessions riêng chưa được tập hợp đầy đủ. Điều này không đồng nghĩa train failed hoặc đã có matched-control certification. Khi phân tích A0/A1 và B0/B1 ở đây, đã đối chiếu manifests về data/Teacher/selection, Student initialization trong từng family, settings và actual updates.

Audit hiện có đủ để xác nhận execution, coverage và một phần fit supervision. Chưa có: group-gradient trajectory, Gold-vs-aux gradient alignment, effective-rank/label-separability của features, evidence localization trên held-out, swap-invariance diagnostic, hoặc nhiều training seeds. Không dùng các đại lượng chưa đo để khẳng định head hỏng, Student hiểu evidence hay Teacher là nguyên nhân làm giảm performance.

## Đợt tải 24/11/2026 — V9.2 B2 Rao–Kupper, K5-gated, Swap & Soup

Hai kernel COMPLETE. Đối chiếu cấu hình bằng completed/run_setup/checkpoint metadata; không suy cấu hình từ tên kernel. Chỉ lưu best-validation Student checkpoint mỗi run; Reader giữ metrics/history/metadata, không tải weights. Không chạy test suite hoặc sửa implementation.

### V9.2 B2 — 3 epochs / ordinal_lambda=0.25

- Kernel: `twinhter/normal-sudo-student-featuredistill-v9-2`, scriptVersionId **373174416** (mọi URL output xác thực đều cùng `/kf/373174416/`).
- Artifact: `distillation/results/student/student-qwen3-1.7b-v9.2-b2-raokupper-3ep-ord0p25-gpt0611-k5gated-2026-11-24-sv373174416/`.
- Qwen3-1.7B, seed42; 3,320 Gold/epoch; 1,660 selected IDs, hash `f90010845908891dd7ba424ea4c944dda6c57cea51fc765777bbabf269d41ab3`; Teacher SHA256 `0008b038a48d0181c3bbd2c396e6d8c466b5b9139ae5be85b7945dfba286ba71`. Two-GPU execution, NF4/FP16. Existing evaluator/MISSING semantics retained.
- LR LoRA=0.0002, head=0.0005, verbalizer=0.0001, threshold=0.01; warmup=0.05; LoRA16/32/dropout0.05; batch1/GPU × accumulation4; swap and intra-run soup enabled. Objective: {"kind": "feature_kd", "gold_weight": 1.0, "beta": 1.0, "kd_temperature": 2.0, "logit_kd_weight": 0.5, "aux_cls_weight": 0.25, "ordinal_lambda": 0.25, "side_presence_lambda": 0.25}.
- Reader selected epoch **3**, best validation **0.674711**; updates **1243/1245**. Reader validation uses its privileged Reader input; do not compare its score as reviews-only Student evaluation.
- Student selected epoch **3**, validation **0.691691**, test **0.692120**, exact **0.370732**. Student soup validation=0.691167, below selected checkpoint.
- Test aspects: App=0.711340, Aro=0.733824, Pal=0.642789, Tas=0.674202. Test410 unique sample hashes, four valid predictions each; 0 invalid; inference 50.2s. Student updates **1242/1245**, GradScaler skips=3.
- Student validation history: 1=0.620485, 2=0.661048, 3=0.691691, soup=0.691167.
- Curated 81 files: one best Student adapter/head/tokenizer, Reader/Student audit/history/predictions/reports, selection/gating/source/cache metadata and logs. No Reader weights, non-selected checkpoint weights, training_state or feature/preprocessing tensors.
- Checks: selected checkpoint path and training key agree with completed manifest; best score matches validation candidates; safetensors byte-length/header and head.pt container verified; retained hashes recorded in download_provenance.json.

### V9.2 B2 — 4 epochs / ordinal_lambda=0.5

- Kernel: `twinhter/sudo-student-featuredistill-v9-2`, scriptVersionId **373173744** (mọi URL output xác thực đều cùng `/kf/373173744/`).
- Artifact: `distillation/results/student/student-qwen3-1.7b-v9.2-b2-raokupper-4ep-ord0p5-gpt0611-k5gated-2026-11-24-sv373173744/`.
- Qwen3-1.7B, seed42; 3,320 Gold/epoch; 1,660 selected IDs, hash `f90010845908891dd7ba424ea4c944dda6c57cea51fc765777bbabf269d41ab3`; Teacher SHA256 `0008b038a48d0181c3bbd2c396e6d8c466b5b9139ae5be85b7945dfba286ba71`. Two-GPU execution, NF4/FP16. Existing evaluator/MISSING semantics retained.
- LR LoRA=0.00015, head=0.0008, verbalizer=0.0001, threshold=0.005; warmup=0.05; LoRA16/32/dropout0.05; batch1/GPU × accumulation4; swap and intra-run soup enabled. Objective: {"kind": "feature_kd", "gold_weight": 1.0, "beta": 1.0, "kd_temperature": 2.0, "logit_kd_weight": 0.5, "aux_cls_weight": 0.25, "ordinal_lambda": 0.5, "side_presence_lambda": 0.25}.
- Reader selected epoch **soup**, best validation **0.674558**; updates **1657/1660**. Reader validation uses its privileged Reader input; do not compare its score as reviews-only Student evaluation.
- Student selected epoch **4**, validation **0.674979**, test **0.686704**, exact **0.373171**. Student soup validation=0.669575, below selected checkpoint.
- Test aspects: App=0.704020, Aro=0.715814, Pal=0.626651, Tas=0.681326. Test410 unique sample hashes, four valid predictions each; 0 invalid; inference 48.8s. Student updates **1657/1660**, GradScaler skips=3.
- Student validation history: 1=0.629906, 2=0.670768, 3=0.660701, 4=0.674979, soup=0.669575.
- Curated 91 files: one best Student adapter/head/tokenizer, Reader/Student audit/history/predictions/reports, selection/gating/source/cache metadata and logs. No Reader weights, non-selected checkpoint weights, training_state or feature/preprocessing tensors.
- Checks: selected checkpoint path and training key agree with completed manifest; best score matches validation candidates; safetensors byte-length/header and head.pt container verified; retained hashes recorded in download_provenance.json.


## Đợt tải 24/11/2026 — V8.2 A1 Null-Sink + Rao–Kupper (`sv373178271`)

- Kernel `nguynnguynhung/sudo-student-evidencepooling-v8-2`: COMPLETE; version verified consistently in authenticated session-output `/kf/373178271/` file URLs.
- Artifact: `distillation/results/student/student-qwen3-1.7b-v8.2-a1-nullsink-raokupper-gpt0611-k5gated-2026-11-24-sv373178271/`.
- Settings: Qwen3-1.7B, seed42, 2×Tesla T4, NF4/FP16; LoRA16/32/dropout0.05, batch1/GPU × accumulation4; swap augmentation and intra-run soup enabled. 3 epochs; LoRA LR2e-4, head5e-4, verbalizer1e-4, threshold1e-2, warmup5%; ordinal_lambda0.25, guide lambda1.0/tau0.3, presence_lambda0.25, aux_cls0.25.
- Gold count=3320; fixed selected IDs=1660, selection hash `f90010845908891dd7ba424ea4c944dda6c57cea51fc765777bbabf269d41ab3`.
- Training completed 3 epochs; selected best-validation epoch **3**, validation macro-class F1 **0.668859**, test **0.674018**, exact **0.343902**. Soup was evaluated but not selected.
- Validation history: 1=0.599653, 2=0.657898, 3=0.668859, soup=0.662511.
- Test aspects: appearance=0.633828, aroma=0.700920, palate=0.663188, taste=0.684653. Test410 records /1,640 labels, 0 invalid; evaluator/MISSING semantics unchanged.
- Successful optimizer updates **1243/1245**, GradScaler skips=2. Retained **53** files including one best checkpoint (adapter + head + tokenizer), reports, predictions, manifests, audit and logs. Excluded non-selected weights, optimizer/RNG state, tensor caches and generated worker files.
- Artifact checks: best checkpoint metadata agrees with validation history/training key; safetensors payload length and head ZIP container checked; SHA256 of every retained file recorded in download_provenance.json.



---

## Đợt 28/11/2026 — `V9.3` SpanCompareBTD (`nguynnguynhung/sudo-student-v9-3-spancomparebtd`)
- **Trạng thái**: Hoàn tất 100% (`0` invalid); Reader B2 chọn `e1` trên internal privileged dev, Student chọn `e2_0` trên Val.
- **Artifact**: `distillation/results/student/student-qwen3-1.7b-v9.3-spancompare-btd-gpt0611-semantic-2026-11-28-seed42/` (giữ `student/checkpoints/`, `reader_B2/`, `reader_cache/`, metrics, predictions & logs; đã bỏ `student/best_merged_fp16/` 3.2 GB).
- **Validation candidates (`420` pairs, Sym-TTA)**:
  - **`e2_0`**: Macro F1 **`0.6562`**, Exact `0.3524` (`R1=0.6723`, `R2=0.6845`, `SAME=0.6119`) → **selected**
  - `e2_5`: Macro F1 `0.6322`, Exact `0.3214`
  - `e3_0`: Macro F1 `0.6327`, Exact `0.3357`
  - `soup_fp16`: Macro F1 `0.6493`, Exact `0.3500` (`R1=0.6393`, `R2=0.6835`, `SAME=0.6251`)
- **Test (`410` pairs, `e2_0` + Sym-TTA)**:
  - **Macro F1 `0.6324`**, Exact `0.3195`, Invalid `0`
  - Per-class: `R1=0.6502`, `R2=0.6471`, `SAME=0.6000`
  - Per-aspect: `App=0.6841`, `Aro=0.6918`, `Pal=0.4912`, `Tas=0.6199`

---

## Đợt 29/11/2026 — `V9.2` B2 Rao–Kupper NonNone (`dim=256, β=1.5, LoRA r=32`, `twinhter/student-featuredistill-v9-2-29-11`)
- **Trạng thái**: Hoàn tất 100% (`0` invalid); Student chọn `e3` trên Val (soup `0.6795` thấp hơn `e3` `0.6808`).
- **Artifact**: `distillation/results/student/student-qwen3-1.7b-v9.2-b2-raokupper-nonnone-dim256-b1p5-lora32-3ep-gpt0611-k5gated-2026-11-29-seed42/` (`164.2 MB`; giữ `checkpoint-best-e3` + `reader_B2/` + `student_B2/` + metadata/logs; loại bỏ Reader weights, non-selected checkpoints, `training_state.pt`, `features/` & `preprocessing/`).
- **Cấu hình chính**: `Qwen3-1.7B` (rev `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`), NF4/FP16, 2×T4 DDP, `seed=42`, `LoRA r=32, α=64, dropout=0.10`, `dim=256`, `kd_validity_policy=non_none_only`, `objective={gold_weight: 1.0, beta: 1.5, kd_temperature: 2.0, logit_kd_weight: 0.5, aux_cls_weight: 0.25, ordinal_lambda: 0.15, side_presence_lambda: 0.35}`, `3` epochs (`3,320` Gold/ep, `1,660` selected IDs, `gold_k5_mention_gating=True`).
- **Reader B2 (privileged input, `1243/1245` updates, `2` skips)**: `val e1=0.5471`, `e2=0.6378`, **`e3=0.6544`** (selected, Exact `0.3238`), `soup=0.6532`.
- **Student B2 (reviews-only, `1241/1245` updates, `4` skips)**:
  - Val (`420` pairs): `e1=0.6003`, `e2=0.6677`, **`e3=0.6808`** (selected, Exact `0.3524`, `0` invalid), `soup=0.6795` (Exact `0.3548`).
  - **Test (`410` pairs, `e3`, `48.1s`, `8.52 pairs/s`, VRAM peak `2.95/3.38 GB`)**:
    - **Macro F1 `0.6728`** (`-1.93 pts` vs `V9.2` 24/11 `0.6921`; `-0.68 pts` vs `V9.2` 29/11 `sv375410074` `0.6796`), Exact `0.3561`, Invalid `0`.
    - Per-class: `R1=0.6961`, `R2=0.7020`, `SAME=0.6202`.
    - Per-aspect: `App=0.6934`, `Aro=0.6968`, `Pal=0.6076`, `Tas=0.6727`.
    - Diagnostics: `ECE=0.0793`, `classifier_only=0.6676`, `verbalizer_only=0.6588`, `coral_ordering_preserved=True` (`R2=-2.15 < SAME=-0.04 < R1=+2.16`), `missing_sep=0.8269`.

