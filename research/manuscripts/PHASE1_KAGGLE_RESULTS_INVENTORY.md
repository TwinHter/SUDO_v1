# Phase 1 (Paper 1: WUP-QA & RAIT) — Tổng hợp Thuật toán, Hyperparameters & Kết quả

- **Ngày tổng hợp:** 2026-12-29 *(cập nhật đủ 27 versions của `nhphuoc/notebook771b15ea92` kể cả `v27 s46`, và hoàn tất 6 run ghép cặp 3-seed `With KE vs Without KE` theo §4.3 & §5.4)*
- **Nguồn:** Toàn bộ 3 tài khoản Kaggle **`nguyentwinhter`** (120 kernels, đã quét đủ `current_version_number` & probe `v1..v5` giai đoạn T4–T8/2026), **`nguynnguynhung`** (76 kernels + đủ 13 versions `v1`–`v13` của `notebookf0fee1bb2f`), **`twinhter`** (125 kernels, đã quét đủ `current_version_number` T5–T8/2026), và kernel công khai **`nhphuoc/notebook771b15ea92`** (`v1`–`v27`), bỏ qua Phase 2 Distillation, aspect-wise/multi-task/hierarchy và dự án ngoài SUDO, kèm đối chiếu Git history (`commit eda48fd`).
- **Dataset chung:** SUDO Beer Reviews (`nhphuoc/data-training` cho Nhóm A; `twinhter/sudo-retrieval-1` cho Nhóm B) — split cố định `3,320` train / `420` val / `410` test.
- **Tình trạng artifact / checkpoint trên 3 tài khoản (đã kiểm chứng đủ version trên cả 3 acc):**
  - `nguyentwinhter`: 9/11 kernel Nhóm A/B có `current_version=0` (đã probe `v1` đều `404` — chỉ có Quick Save kèm cell output, không có checkpoint rời); 2 kernel có `v1` là `25-06-no-erichment` (bị cancel ở giây `418`, 0 eval/0 file) và `23-06-full` (`gpu=False`, render HTML trong `9.8s`, 0 eval/0 file).
  - `twinhter`: các run T5-large đều có `current_version=0` (Quick Save kèm cell output) → **chỉ còn log metric**, không có file checkpoint T5-large rời. *(Riêng `twinhter` có dataset `twinhter/checkpoint-1-rait` 132 MB của nhánh Qwen RAIT.)*
  - `nguynnguynhung`: **`nguynnguynhung/notebookf0fee1bb2f`** có chuỗi Saved Version hoàn chỉnh (**13 versions `v1`–`v13`** đều `COMPLETE` và còn nguyên 22 output files kèm best checkpoint `t5-large-lora/checkpoint-*` trên Kaggle) — đặc biệt **`v6`** (khớp 100% Paper 1 `t5-large`, Test Macro **`63.97%`**, `checkpoint-3120`).
  - `nhphuoc` *(public)*: **`nhphuoc/notebook771b15ea92`** có **27 versions (`v1`–`v27`)**, trong đó **18 versions hoàn thành tới Test** đều còn nguyên 22 output files kèm best checkpoint `t5-large-lora/checkpoint-*` (xem Mục 1.7) — nổi bật **`v27` (`seed=46`)** đạt Test **`63.42 / 63.99%`** (`checkpoint-3120`, tái lập độc lập kết quả Paper 1 trên seed mới).

---

## 1. Nhóm A — WUP-QA (`T5-large` / `FLAN-T5-large` / `BART-large` + QA + WordNet WuP)

### 1.1. Tóm tắt thuật toán (gọn)
- **Khung sinh chuỗi Seq2Seq (QA):** Đóng gói cặp `Review A` + `Review B` thành câu hỏi so sánh 4 khía cạnh (`appearance`, `aroma`, `palate`, `taste`), kèm định nghĩa khía cạnh và thang điểm (`-1`: B tốt hơn, `0`: tương đương/không so sánh được, `1`: A tốt hơn, `2`: `NULL`), yêu cầu sinh chuỗi `appearance <y> aroma <y> palate <y> taste <y>`.
- **Làm giàu từ vựng WordNet Wu-Palmer (WuP):** Dùng `spaCy (en_core_web_sm)` lemmatize danh từ (`NOUN`/`PROPN`), lọc từ khớp trực tiếp seed hoặc có điểm WuP vượt ngưỡng `WUP_THRESHOLD`, rồi nối danh sách từ khóa gợi ý vào từng dòng định nghĩa khía cạnh.
- **Các biến thể chính trong bảng dưới:**
  - *Standard WuP-QA (`22-07-*`, `26-06-full`):* `NOUN+PROPN`, lọc theo ngưỡng `WUP_THRESHOLD` (`0.7 / 0.8 / 0.9`), gom chung cues 2 review.
  - *Margin / Top-k & Split A/B (`26-06-top6`, `28-06-*`):* chỉ lấy `NOUN`, thêm điều kiện khoảng cách giữa aspect tốt nhất và nhì (`best - second >= WUP_MARGIN`), bản `28-06-*` tách riêng cues `Review A` và `Review B`.
  - *Ablation:* `25-06-no-enrichment` bỏ hoàn toàn định nghĩa & WordNet cues; `26-06-no-qa` bỏ khung câu hỏi QA.
- **Đánh giá:** 3 lớp $\{-1, 0, 1\}$ (bỏ `2 = NULL`), chọn checkpoint tốt nhất theo `eval_macro_f1_class` trên tập `val`, giải mã greedy.

### 1.2. Bảng Hyperparameters (Nhóm A)

> Tham số cố định chung cho các run `T5-large`: `target_modules=["q","v"]` (`4,718,592` / `737.7M` params = `0.64%`), `lora_dropout=0.05`, `bias="none"`, `per_device_bs=2`, `grad_accum=4` (eff. BS = `16` trên T4 x2), `weight_decay=0.01`, `fp16=True`, `save_total_limit=2`, `metric_for_best_model="eval_macro_f1_class"`.

| Nguồn & Run | Ngày | Model | Biến thể thuật toán | WuP / Margin | `max_in` / `tgt` / `gen` | LoRA `r,α` | LR / Warmup | Epochs | Seed |
|---|---|---|---|---|---:|---|---|---:|---:|
| **nguyentwinhter** `22-07-seed43-08` | 2026-07-22 | `t5-large` | WuP-QA chuẩn (`NOUN+PROPN`, gom cues) | `0.8` / — | `512 / 20 / 40` | `16, 16` | `3e-4` / `0` | 15 | `43` |
| **nguyentwinhter** `paper1-truncation-audit-kaggle` | 2026-12-24 | `t5-large` | WuP-QA chuẩn + Audit cắt 512 & Counterfactual `@1024` (**còn ckpt**) | `0.8` / — | `512 / 20 / 40` *(+1024)* | `16, 16` | `3e-4` / `0` | 15 | `43` |
| **twinhter** `22-07-seed41-08` (Run 1: s41) | 2026-07-23 | `t5-large` | WuP-QA chuẩn (`NOUN+PROPN`, gom cues) | `0.8` / — | `512 / 20 / 40` | `16, 16` | `3e-4` / `0` | 15 | `41` |
| **twinhter** `22-07-seed41-08` (Run 2: s40) | 2026-07-23 | `t5-large` | WuP-QA chuẩn (`NOUN+PROPN`, gom cues) | `0.8` / — | `512 / 20 / 40` | `16, 16` | `3e-4` / `0` | 15 | `40` |
| **twinhter** `22-07-seed44-08` | 2026-07-22 | `t5-large` | WuP-QA chuẩn (`NOUN+PROPN`, gom cues) | `0.8` / — | `512 / 20 / 40` | `16, 16` | `3e-4` / `0` | 15 | `44` |
| **nguynnguynhung** `notebookf0fee1bb2f` (`v1`–`v13`) | 2026-06–07 | `t5-large` / `flan-t5-large` | **13 versions hoàn chỉnh còn checkpoint** (xem bảng chi tiết Mục 1.5) | `0.8 / 0.85 / 0.9 / 0.95` | `512` & `880` / `20` / `40` | `16, 16` | `3e-4` (`v5`: `2e-4`) | 15 | `v12:43`, `v13:42` |
| **nguyentwinhter** `22-07-seed43-41-07` (s43) | 2026-07-23 | `t5-large` | WuP-QA chuẩn (`NOUN+PROPN`, gom cues) | `0.7` / — | `512 / 20 / 40` | `16, 16` | `3e-4` / `0` | 15 | `43` |
| **nguyentwinhter** `22-07-seed43-41-07` (s41) | 2026-07-23 | `t5-large` | WuP-QA chuẩn (`NOUN+PROPN`, gom cues) | `0.7` / — | `512 / 20 / 40` | `16, 16` | `3e-4` / `0` | 15 *(dừng ep 5)* | `41` |
| **nguynnguynhung** `fork-of-notebookf0fee1bb2f` | 2026-06-29 | `t5-large` | WuP-QA chuẩn *(0 output)* | `0.8` / — | `512 / 20 / 40` | `16, 16` | `3e-4` / `0` | 15 *(chưa chạy)* | *không set* |
| **twinhter** `28-06-full-enh` | 2026-06-28 | `t5-large` | WuP-QA + Margin + tách cues A/B (`NOUN`) | `0.8` / `0.01` | `880 / 32 / 32` | `16, 32` | `3e-4` / `0.05` | 15 | *không set* |
| **twinhter** `28-06-full` | 2026-06-28 | `t5-large` | WuP-QA + Margin + tách cues A/B (`NOUN`) | `0.90` / `0.08` | `880 / 20 / 32` | `16, 16` | `3e-4` / `0` | 15 *(dừng ep 9)* | *không set* |
| **nguyentwinhter** `28-06-full` | 2026-06-28 | `t5-large` | WuP-QA + Margin + tách cues A/B (`NOUN`) | `0.85` / `0.04` | `880 / 20 / 32` | `16, 16` | `3e-4` / `0` | 15 | *không set* |
| **nguyentwinhter** `28-06-full-enh` | 2026-06-28 | `t5-large` | WuP-QA + Margin + tách cues A/B (`NOUN`) | `0.85` / `0.01` | `880 / 32 / 32` | `16, 32` | `2e-4` / `0.05` | 15 | *không set* |
| **nguyentwinhter** `26-06-full-enrichment-wup09-top6` | 2026-06-27 | `t5-large` | WuP-QA + Margin + Top-6 (`NOUN`, gom cues) | `0.9` / `0.06` | `880 / 20 / 32` | `16, 16` | `3e-4` / `0` | 15 | *không set* |
| **nguyentwinhter** `26-06-full` | 2026-06-27 | `t5-large` | WuP-QA chuẩn (`NOUN+PROPN`, gom cues) | `0.9` / — | `880 / 20 / 32` | `16, 16` | `3e-4` / `0` | 15 | *không set* |
| **twinhter** `26-06-no-qa` *(trùng Git `eda48fd`)* | 2026-06-26 | `t5-large` | WuP không khung QA (`NOUN+PROPN`) | `0.8` / — | `880 / 20 / 40` | `16, 16` | `3e-4` / `0` | 15 | *không set* |
| **nguyentwinhter** & **nguynnguynhung** `25-06-no-erichment` | 2026-06-26 | `t5-large` | QA không enrichment *(bị hủy / 0 output)* | — | `512 / 20 / 40` | `16, 16` | `3e-4` / `0` | 20 *(hủy)* | *không set* |
| **nguyentwinhter** `23-06-full` & **twinhter** `23-06-no-instruction` | 2026-06-24 | `bart-large` | WuP-QA (`q_proj, v_proj`, *0 output*) | `0.8` / — | `512 / 20 / 40` | `16, 16` | `2e-4` / `0` | 15 *(chưa có KQ)* | *không set* |
| *Git `eda48fd`:* `25-06-no-enrichment-output` | ~2026-06-25 | `t5-large` | QA không enrichment (bỏ định nghĩa & cues) | — | `880 / 20 / 40` | `16, 16` | `3e-4` / `0` | 15 | *không set* |

### 1.3. Kết quả trên tập Validation — Best Epoch & Thống kê Training (Nhóm A)

| Run | Best Ep | Train Runtime / Avg Train Loss | Best Ep Train / Val Loss | Val Micro P / R / **F1** | Val Macro-Class P / R / **F1** | Val Macro-Aspect F1 | Val Per-Aspect Macro-F1 (App / Aro / Pal / Tas) | Last Ep (15) Val Macro-F1 |
|---|---:|---|---|---:|---:|---:|---|---:|
| `nguyentwinhter/22-07-seed43-08` (`s43`, `512`) | **15/15** | `5.71h` (`20,553s`) / `1.8924` | `0.8234` / `0.1473` | `62.67 / 61.21 /` **`61.93%`** | `63.46 / 61.81 /` **`62.62%`** | `61.56%` | `67.74 / 67.25 / 53.64 / 57.62` | `62.62%` |
| `nguyentwinhter/paper1-truncation-audit-kaggle` (`s43`, `512`) | **13/15** | `5.65h` (`338.9m`, `9.5GB`) / — | — / — | `62.79 / 62.33 /` **`62.56%`** | `63.77 / 62.78 /` **`63.16%`** | `62.08%` | `66.84 / 68.02 / 52.99 / 60.47` | — |
| `twinhter/22-07-seed41-08` (`s41`, `512`) | **11/15** | `5.74h` (`20,650s`) / `1.9223` | `1.0278` / `0.1447` | `63.63 / 63.63 /` **`63.63%`** | `65.26 / 63.84 /` **`64.33%`** | `63.49%` | `67.02 / 69.41 / 56.64 / 60.88` | `63.47%` |
| `twinhter/22-07-seed41-08` (`s40`, `512`) | **11/15** | `5.80h` (`20,896s`) / `1.9068` | `0.9986` / `0.1486` | `62.54 / 60.56 /` **`61.53%`** | `63.94 / 60.86 /` **`62.05%`** | `60.26%` | `67.21 / 64.43 / 49.61 / 59.80` | `61.59%` |
| `twinhter/22-07-seed44-08` (`s44`, `512`) | **11/15** | `5.49h` (`19,750s`) / `1.9234` | `1.0506` / `0.1463` | `63.77 / 62.05 /` **`62.89%`** | `64.56 / 62.59 /` **`63.44%`** | `62.58%` | `66.75 / 64.90 / 58.78 / 59.88` | `62.80%` |
| `twinhter/28-06-full-enh` (`α=32`, `3e-4`, `880`) | **14/15** | `8.05h` (`28,983s`) / `2.5033` | `1.1709` / `0.2756` | `66.09 / 64.19 /` **`65.13%`** | `66.66 / 64.81 /` **`65.72%`** | `64.60%` | `68.11 / 66.41 / 58.69 / 65.17` | `65.65%` |
| `twinhter/28-06-full` (`0.90/0.08`, `880`) | 9/9 *(dừng)* | *chưa xong* | `1.1701` / `0.1517` | `61.30 / 58.05 /` `59.63%` | `63.02 / 58.36 /` `60.45%` | `58.48%` | `61.05 / 66.38 / 44.80 / 61.71` | — |
| `nguynnguynhung/notebookf0fee1bb2f v13` (`flan-t5`, s42) | **13/15** | `~6.3h` (`23,110s` tổng) / `1.2879` *(ep15)* | `1.3695` / `0.1721` | `54.04 / 53.49 /` **`53.76%`** | `55.38 / 54.10 /` **`54.55%`** | `51.51%` | `55.78 / 56.25 / 35.60 / 58.39` | `53.87%` |
| `22-07-seed43-41-07` (s43) | **15/15** | `5.78h` (`20,806s`) / `1.9000` | `0.8789` / `0.1464` | `63.27 / 61.21 /` **`62.22%`** | `64.05 / 61.76 /` **`62.88%`** | `62.05%` | `67.25 / 67.32 / 55.43 / 58.22` | `62.88%` |
| `22-07-seed43-41-07` (s41) | 5/5 *(dừng)* | *chưa xong* | `1.3960` / `0.1691` | `57.60 / 51.81 /` `54.55%` | `58.33 / 52.27 /` `55.12%` | `52.87%` | `60.98 / 57.47 / 38.64 / 54.39` | — |
| `28-06-full` | **11/15** | `7.67h` (`27,619s`) / `1.8860` | `1.0682` / `0.1429` | `64.88 / 60.84 /` **`62.79%`** | `65.31 / 61.41 /` **`63.28%`** | `61.39%` | `66.47 / 67.28 / 49.34 / 62.49` | `62.90%` |
| `28-06-full-enh` | **10/15** | `7.88h` (`28,366s`) / `2.8972` | `1.8385` / `0.2548` | `65.57 / 63.07 /` **`64.30%`** | `66.29 / 63.60 /` **`64.89%`** | `63.65%` | `67.12 / 71.33 / 54.04 / 62.11` | `64.14%` |
| `26-06-full-enrichment-wup09-top6` | **14/15** | `7.88h` (`28,377s`) / `1.8530` | `0.9787` / `0.1513` | `65.67 / 61.02 /` **`63.26%`** | `67.12 / 61.28 /` **`63.97%`** | `62.19%` | `65.28 / 69.87 / 49.56 / 64.07` | `62.93%` |
| `26-06-full` | **11/15** | `8.11h` (`29,208s`) / `1.8889` | `1.0129` / `0.1415` | `65.11 / 61.12 /` **`63.05%`** | `66.75 / 61.43 /` **`63.88%`** | `62.55%` | `67.11 / 70.05 / 51.69 / 61.35` | `63.74%` |
| *Git:* `25-06-no-enrichment-output` | **12/15** | `7.89h` (`28,409s`) / `1.7716` | `0.8788` / `0.1400` | `66.67 / 63.44 /` **`65.01%`** | `67.33 / 63.92 /` **`65.54%`** | `64.71%` | `66.97 / 69.73 / 58.94 / 63.21` | `65.22%` |
| *Git:* `26-06-no-qa` | **13/15** | — | `1.1863` / `0.1667` | `56.51 / 53.30 /` **`54.86%`** | `58.31 / 53.62 /` **`55.72%`** | `52.98%` | `57.68 / 57.90 / 38.04 / 58.32` | `55.61%` |

### 1.4. Kết quả trên tập Test — Overall & Per-Aspect (Nhóm A)

| Run | Test Loss / Eval Time | Test Micro P / R / **F1** | Test Macro-Class P / R / **F1** | Test Macro-Aspect P / R / **F1** | Appearance (Mi / **Ma** F1) | Aroma (Mi / **Ma** F1) | Palate (Mi / **Ma** F1) | Taste (Mi / **Ma** F1) |
|---|---|---|---|---|---|---|---|---|
| `nguyentwinhter/22-07-seed43-08` (`512`, `WUP=0.8`, `s43`) | `0.1546` / `183s` | `60.67 / 63.18 /` **`61.90%`** | `61.26 / 64.15 /` **`62.56%`** | `60.66 / 63.29 /` `61.76%` | `65.80` / **`66.56`** | `63.62` / **`64.15`** | `51.83` / **`52.85`** | `63.10` / **`63.47`** |
| `nguyentwinhter/paper1-truncation-audit-kaggle` (`512`, `WUP=0.8`, `s43`) | — (`@512` / `@1024`: `62.29/62.90%`) | `59.34 / 62.52 /` **`60.89%`** | `60.05 / 63.54 /` **`61.50%`** | `59.30 / 62.82 /` `60.61%` | `64.43` / **`65.15`** | `61.57` / **`61.80`** | `51.13` / **`52.11`** | `63.07` / **`63.38`** |
| `twinhter/22-07-seed41-08` (`512`, `WUP=0.8`, `s41`) | `0.1548` / `196s` | `58.85 / 62.62 /` **`60.68%`** | `59.60 / 63.09 /` **`61.27%`** | `59.08 / 61.92 /` `60.19%` | `68.27` / **`69.25`** | `61.85` / **`62.23`** | `47.79` / **`47.98`** | `61.02` / **`61.30`** |
| `twinhter/22-07-seed41-08` (`512`, `WUP=0.8`, `s40`) | `0.1571` / `195s` | `58.10 / 61.11 /` **`59.57%`** | `58.88 / 61.33 /` **`60.00%`** | `58.10 / 60.30 /` `59.01%` | `66.42` / **`67.08`** | `60.85` / **`60.64`** | `47.49` / **`48.09`** | `59.87` / **`60.26`** |
| `twinhter/22-07-seed44-08` (`512`, `WUP=0.8`, `s44`) | `0.1480` / `183s` | `58.51 / 60.83 /` **`59.65%`** | `58.77 / 61.85 /` **`60.11%`** | `58.56 / 60.57 /` `59.09%` | `65.68` / **`66.50`** | `62.05` / **`62.34`** | `46.60` / **`47.30`** | `60.39` / **`60.23`** |
| `twinhter/28-06-full-enh` (`880`, `WUP=0.8/0.01`, `α=32`, `3e-4`) | `0.2714` / `286s` | `63.14 / 64.03 /` **`63.58%`** | `63.62 / 65.24 /` **`64.23%`** | `63.28 / 64.79 /` **`63.75%`** | `65.68` / **`66.52`** | `65.97` / **`66.40`** | `57.53` / **`58.03`** | `63.56` / **`64.07`** |
| `nguynnguynhung/notebookf0fee1bb2f v13` (`flan-t5`, `512`, `s42`) | `0.1755` / `205s` | `47.44 / 49.81 /` **`48.60%`** | `49.66 / 50.49 /` **`49.27%`** | `47.60 / 47.83 /` `46.44%` | `55.25` / **`55.95`** | `49.90` / **`48.46`** | `29.71` / **`28.57`** | `52.34` / **`52.77`** |
| `22-07-seed43-41-07` (`512`, `WUP=0.7`, `s43`) | `0.1544` / `184s` | `60.44 / 61.86 /` **`61.14%`** | `61.09 / 62.54 /` **`61.71%`** | `60.32 / 61.21 /` `60.47%` | `63.93` / **`64.82`** | `61.83` / **`61.74`** | `50.00` / **`50.61`** | `64.39` / **`64.69`** |
| `28-06-full` (`880`, `WUP=0.85/0.04`) | `0.1435` / `265s` | `62.52 / 62.05 /` **`62.29%`** | `62.72 / 63.18 /` **`62.87%`** | `62.28 / 62.11 /` `62.06%` | `66.91` / **`67.67`** | `63.20` / **`63.39`** | `53.78` / **`54.38`** | `62.43` / **`62.79`** |
| `28-06-full-enh` (`880`, `α=32`, `lr=2e-4`) | `0.2603` / `269s` | `60.43 / 61.11 /` **`60.77%`** | `61.22 / 61.46 /` **`61.32%`** | `61.03 / 60.53 /` `60.52%` | `65.68` / **`66.66`** | `64.10` / **`63.72`** | `50.81` / **`51.18`** | `60.05` / **`60.53`** |
| `26-06-full-enrichment-wup09-top6` (`880`) | `0.1442` / `277s` | `62.79 / 61.96 /` **`62.37%`** | `63.91 / 62.18 /` **`62.95%`** | `63.25 / 60.89 /` `61.86%` | `66.29` / **`67.08`** | `62.34` / **`62.51`** | `53.78` / **`53.61`** | `63.66` / **`64.23`** |
| `26-06-full` (`880`, `WUP=0.9`) | `0.1428` / `275s` | `60.63 / 61.49 /` **`61.06%`** | `61.72 / 61.97 /` **`61.81%`** | `60.70 / 60.21 /` `60.26%` | `67.41` / **`68.28`** | `59.49` / **`59.77`** | `48.35` / **`48.94`** | `63.60` / **`64.05`** |
| *Git:* `25-06-no-enrichment-output` (`880`) | `0.1443` / `278s` | `63.16 / 62.81 /` **`62.98%`** | `63.99 / 63.57 /` **`63.63%`** | `63.69 / 62.97 /` `63.10%` | `68.40` / **`69.26`** | `62.45` / **`63.10`** | `56.45` / **`56.96`** | `62.67` / **`63.07`** |
| *Git:* `26-06-no-qa` (`880`, bỏ QA) | `0.1648` / `284s` | `52.94 / 52.64 /` **`52.79%`** | `54.12 / 52.74 /` **`53.14%`** | `52.70 / 50.46 /` `51.01%` | `53.53` / **`54.37`** | `51.07` / **`49.03`** | `41.90` / **`42.06`** | `58.47` / **`58.57`** |

> **Thống kê đối chiếu quan trọng (Nhóm A):**
> - **Gap Val → Test:** Các run tháng 6 (`880` token) có khoảng cách Val–Test trung bình `-1.0` đến `-3.6` điểm Macro-F1 (riêng `28-06-full-enh` tụt mạnh từ `64.89%` xuống `61.32%`); bản `22-07-seed43-08` (`512` token, `WUP=0.8`) ổn định nhất (`Val 62.62% → Test 62.56%`, lệch `-0.06%`).
> - **Thời gian & độ dài chuỗi:** Chạy ở `512` token tốn `~5.7h` train (`183s` test eval), còn `880` token tốn `~7.7–8.1h` train (`265–284s` test eval).
> - **So với số báo cáo trong Paper 1** (Proposed `T5-large` trung bình 10 runs: Micro `64.08%`, Macro `64.68%`; `FLAN-T5-large`: Micro `47.55%`, Macro `47.72%`): **`nguynnguynhung/notebookf0fee1bb2f` (`v6`)** đạt Test Micro **`63.41%`** / Macro **`63.97%`** (App `69.27`, Aro `64.53`, Pal `55.22`, Tas `64.03`) với đúng cấu hình Paper 1 và **còn nguyên checkpoint `t5-large-lora/checkpoint-3120` trên Kaggle**.

### 1.5. Chi tiết đầy đủ toàn bộ 13 Versions (`v1`–`v13`) của `nguynnguynhung/notebookf0fee1bb2f` (đều còn checkpoint trên Kaggle)

> Tham số cố định ở cả 13 versions: `LoRA r=16, α=16, dropout=0.05, q/v` (`4,718,592` params = `0.64%`), `bs=2 × grad_accum=4`, `wd=0.01`, `fp16=True`, `epochs=15`, `tgt=20`, `gen=40`, `POS=NOUN+PROPN`, chọn best checkpoint theo `eval_macro_f1_class`.

#### (a) Thuật toán, Hyperparameters & Validation (Best Epoch)

| Ver | Model | Biến thể thuật toán / Prompt | WuP | `max_in` | LR | Seed | Total Time | Best Ckpt (Ep) | Best Ep Tr / Val Loss | Val Micro P / R / **F1** | Val Macro-Class P / R / **F1** | Val Macro-Asp F1 | Val Per-Aspect Macro-F1 (App / Aro / Pal / Tas) | Last Ep Val Ma |
|---|---|---|---|---:|---|---:|---:|---|---|---:|---:|---:|---|---:|
| **`v1`** | `t5-large` | Định nghĩa + cues **đặt trước** `Review A/B` + `Instruction:` | `0.9` | `512` | `3e-4` | — | `5.71h` | `ckpt-2704` (13) | `0.9068 / 0.1536` | `61.63 / 57.67 /` `59.59%` | `62.84 / 58.07 /` **`60.31%`** | `58.60%` | `62.70 / 65.02 / 48.24 / 58.44` | `59.34%` |
| **`v2`** | `t5-large` | `Review A/B` lên trước + tách `[A mentions] [B mentions]` + `Instruction:` | `0.9` | `512` | `3e-4` | — | `5.80h` | `ckpt-3120` (15) | `0.9017 / 0.1512` | `62.23 / 60.84 /` `61.52%` | `63.15 / 61.24 /` **`62.16%`** | `60.87%` | `65.70 / 62.97 / 54.50 / 60.30` | `62.16%` |
| **`v3`** | `flan-t5-large` | Gom cues `[Relevant words...]` + `Instruction:` | `0.9` | `512` | `3e-4` | — | `6.04h` | `ckpt-2912` (14) | `1.4278 / 0.1710` | `50.63 / 52.19 /` `51.40%` | `52.79 / 52.40 /` **`52.10%`** | `49.85%` | `52.41 / 54.16 / 37.75 / 55.06` | `52.07%` |
| **`v4`** | `t5-large` | Gom cues `[The words include in review:]` + `Instruction:` | `0.8` | `512` | `3e-4` | — | `5.94h` | `ckpt-2912` (14) | `0.9905 / 0.1519` | `62.39 / 60.19 /` `61.27%` | `63.13 / 60.80 /` **`61.94%`** | `60.45%` | `64.77 / 66.84 / 50.83 / 59.34` | `61.87%` |
| **`v5`** | `t5-large` | Prompt Paper 1 chuẩn (bỏ `Instruction:`), thử **`lr=2e-4`** | `0.8` | `512` | `2e-4` | — | `6.03h` | `ckpt-2288` (11) | `1.1549 / 0.1541` | `59.85 / 59.07 /` `59.46%` | `61.06 / 59.36 /` **`59.96%`** | `58.16%` | `64.53 / 62.54 / 48.70 / 56.88` | `59.67%` |
| **`v6`** | `t5-large` | **Prompt Paper 1 chuẩn (Best checkpoint)** | `0.8` | `512` | `3e-4` | — | `5.95h` | **`ckpt-3120` (15)** | `0.8545 / 0.1434` | `63.56 / 61.49 /` **`62.51%`** | `64.86 / 61.90 /` **`63.29%`** | `62.24%` | `68.00 / 64.18 / 56.41 / 60.36` | `63.29%` |
| **`v7`** | `t5-large` | Ablation bỏ QA (`Compare {rev1} [SEP] {rev2}` — *lỗi thiếu `f`-string*) | `0.8` | `512` | `3e-4` | — | `5.99h` | `ckpt-416` (2) | `1.8362 / 0.2335` | `35.71 / 30.70 /` `33.02%` | `24.29 / 28.02 /` `24.20%` | `16.91%` | `16.41 / 16.37 / 05.79 / 29.06` | `23.78%` |
| **`v8`** | `t5-large` | **Ablation bỏ QA** (`f"Compare {rev1} [SEP] {rev2}"` + WuP `0.8`) | `0.8` | `512` | `3e-4` | — | `5.78h` | `ckpt-3120` (15) | `1.0334 / 0.1620` | `56.02 / 55.44 /` `55.73%` | `57.90 / 55.51 /` **`56.38%`** | `55.10%` | `57.24 / 56.70 / 48.76 / 57.69` | `56.38%` |
| **`v9`** | `t5-large` | Prompt Paper 1 chuẩn, nâng **`WUP=0.95` & `max_in=880`** | `0.95` | `880` | `3e-4` | — | `8.14h` | `ckpt-2496` (12) | `0.7636 / 0.1530` | `65.33 / 60.65 /` `62.90%` | `66.33 / 61.21 /` **`63.66%`** | `61.11%` | `67.27 / 66.94 / 45.04 / 65.20` | `63.53%` |
| **`v10`** | `t5-large` | Inline sentinel **`<extra_id_0> word <extra_id_1>`** trong review + defs | `0.85` | `880` | `3e-4` | — | `8.29h` | `ckpt-3120` (15) | `1.0493 / 0.1628` | `58.81 / 56.84 /` `57.81%` | `59.78 / 57.47 /` **`58.44%`** | `56.58%` | `59.86 / 64.77 / 44.29 / 57.38` | `58.44%` |
| **`v11`** | `t5-large` | Bullet `*` trong review + `Aspect definitions` (không `<extra_id>`, không list cues) | `0.85` | `880` | `3e-4` | — | `8.22h` | `ckpt-2704` (13) | `0.7882 / 0.1462` | `65.99 / 63.35 /` **`64.64%`** | `67.18 / 63.43 /` **`65.14%`** | `64.57%` | `68.08 / 70.38 / 58.63 / 61.17` | `64.53%` |
| **`v12`** | `t5-large` | **Ablation bỏ Enrichment** (QA thuần, bỏ cả defs & cues, `512`) | — | `512` | `3e-4` | `43` | `5.66h` | `ckpt-2912` (14) | `0.9201 / 0.1469` | `65.61 / 63.35 /` **`64.46%`** | `66.61 / 63.71 /` **`65.08%`** | `64.18%` | `67.36 / 68.51 / 57.10 / 63.76` | `64.87%` |
| **`v13`** | `flan-t5-large` | **Baseline FLAN-T5-large** (Prompt Paper 1 chuẩn) | `0.8` | `512` | `3e-4` | `42` | `6.48h` | `ckpt-2704` (13) | `1.3128 / 0.1721` | `54.04 / 53.49 /` `53.76%` | `55.38 / 54.10 /` **`54.55%`** | `51.51%` | `55.78 / 56.25 / 35.60 / 58.39` | `53.87%` |

#### (b) Kết quả trên tập Test (`410` pairs — `v1`–`v13`)

| Ver | Tóm tắt cấu hình | Test Loss / Time | Test Micro P / R / **F1** | Test Macro-Class P / R / **F1** | Test Macro-Asp **F1** | Appearance (Mi / **Ma** F1) | Aroma (Mi / **Ma** F1) | Palate (Mi / **Ma** F1) | Taste (Mi / **Ma** F1) |
|---|---|---:|---|---|---:|---|---|---|---|
| **`v1`** | `t5-large`, defs trước, `WUP=0.9`, `512` | — | `57.62%` *(F1)* | **`58.13%`** *(F1)* | `56.77%` | `62.94` / **`63.97`** | `59.32` / **`58.70`** | `45.09` / **`45.55`** | `58.51` / **`58.86`** |
| **`v2`** | `t5-large`, tách A/B mentions, `WUP=0.9`, `512` | — | `61.80%` *(F1)* | **`62.44%`** *(F1)* | `61.81%` | `64.44` / **`65.18`** | `64.14` / **`64.61`** | `54.11` / **`54.68`** | `62.29` / **`62.78`** |
| **`v3`** | `flan-t5-large`, `WUP=0.9`, `512` | — | `50.84%` *(F1)* | **`51.12%`** *(F1)* | `48.73%` | `55.11` / **`54.44`** | `51.63` / **`49.99`** | `35.18` / **`34.40`** | `55.40` / **`56.10`** |
| **`v4`** | `t5-large`, `WUP=0.8` + `Instruction:`, `512` | — | **`63.00%`** *(F1)* | **`63.54%`** *(F1)* | `62.71%` | `68.27` / **`69.06`** | `61.73` / **`62.04`** | `55.44` / **`55.64`** | `63.86` / **`64.12`** |
| **`v5`** | `t5-large`, `WUP=0.8`, **`lr=2e-4`**, `512` | `0.1609` / `195s` | `55.80 / 58.47 /` `57.10%` | `56.13 / 58.79 /` **`57.41%`** | `56.14%` | `63.59` / **`64.34`** | `58.78` / **`57.98`** | `44.80` / **`44.55`** | `57.48` / **`57.71`** |
| **`v6`** | **`t5-large`, Paper 1 chuẩn (`WUP=0.8`, `512`, `3e-4`)** | `0.1514` / `179s` | `62.09 / 64.78 /` **`63.41%`** | `62.64 / 65.54 /` **`63.97%`** | **`63.26%`** | `68.52` / **`69.27`** | `64.44` / **`64.53`** | `54.64` / **`55.22`** | `63.61` / **`64.03`** |
| **`v7`** | `t5-large`, `no-qa` *(lỗi thiếu `f`-string)* | `0.2382` / `184s` | `33.01 / 28.72 /` `30.72%` | `21.15 / 25.57 /` `22.42%` | `15.64%` | `34.74` / `15.97` | `32.76` / `15.12` | `06.06` / `05.42` | `32.83` / `26.04` |
| **`v8`** | `t5-large`, **`no-qa`**, `WUP=0.8`, `512` | `0.1697` / `178s` | `51.70 / 53.11 /` `52.39%` | `53.03 / 53.33 /` **`52.77%`** | `50.43%` | `58.36` / **`59.09`** | `53.86` / **`52.75`** | `33.87` / **`33.39`** | `56.28` / **`56.50`** |
| **`v9`** | `t5-large`, `WUP=0.95`, `880` | `0.1478` / `283s` | `61.80 / 60.64 /` `61.22%` | `62.31 / 61.41 /` **`61.75%`** | `60.65%` | `67.03` / **`67.80`** | `61.95` / **`62.07`** | `50.28` / **`50.71`** | `61.72` / **`62.03`** |
| **`v10`** | `t5-large`, inline `<extra_id_0/1>`, `880` | `0.1596` / `289s` | `55.67 / 55.46 /` `55.57%` | `56.86 / 56.18 /` **`56.12%`** | `54.68%` | `58.80` / **`59.42`** | `59.23` / **`59.22`** | `42.54` / **`42.51`** | `57.26` / **`57.58`** |
| **`v11`** | `t5-large`, bullet `*` + defs (không cues), `880` | `0.1448` / `272s` | `62.49 / 62.43 /` **`62.46%`** | `63.22 / 63.22 /` **`63.08%`** | `62.33%` | `66.79` / **`67.59`** | `65.39` / **`65.63`** | `52.37` / **`53.43`** | `62.32` / **`62.67`** |
| **`v12`** | `t5-large`, **`no-enrichment`**, `512`, `s43` | `0.1489` / `183s` | `61.13 / 62.05 /` `61.59%` | `61.77 / 62.61 /` **`62.16%`** | `61.16%` | `67.90` / **`68.49`** | `61.94` / **`61.66`** | `51.99` / **`52.31`** | `61.64` / **`62.17`** |
| **`v13`** | `flan-t5-large`, Paper 1 chuẩn, `512`, `s42` | `0.1755` / `205s` | `47.44 / 49.81 /` `48.60%` | `49.66 / 50.49 /` **`49.27%`** | `46.44%` | `55.25` / **`55.95`** | `49.90` / **`48.46`** | `29.71` / **`28.57`** | `52.34` / **`52.77`** |

### 1.6. Audit cắt chuỗi 512 token & so sánh tỷ lệ lỗi (`nguyentwinhter/paper1-truncation-audit-kaggle`, `seed=43`, `2026-12-24`)
- **Môi trường & tài nguyên:** Kaggle 2×T4 (`torch 2.11`, `transformers 5.20.2`, `peft 0.21.2`), `338.86 phút` (`5.65h`), Peak VRAM `9.5 GB`, trainable `4,718,592 / 742,358,016` (`0.6356%`), Best Ep `13/15` (`checkpoint-2704`, reload verified, `best_lora_adapter` đã lưu), **Malformed outputs: `0/410` (`0.00%`)**.
- **Part A — Tỷ lệ cắt 512 token trước khi cắt (4,150 cặp):**
  - `Train` (`3320`): Mean `540.6` / Max `1671` | Any `>512`: **`1566 (47.17%)`** | Prompt-tail only: `1327 (39.97%: 499 instr / 828 cues)` | Review-text cut: `239 (7.20%: 226 RevB / 13 RevA)` | No-Enrich `>512`: `20.09%` | `>880`: `5.00%`.
  - `Val` (`420`): Mean `534.3` / Max `1487` | Any `>512`: **`214 (50.95%)`** | Tail-only: `189 (45.00%)` | Review-cut: `25 (5.95%)` | No-Enrich `>512`: `20.71%` | `>880`: `3.57%`.
  - `Test` (`410`): Mean `577.8` / Max `1139` | Any `>512`: **`273 (66.59%)`** | Tail-only: `253 (61.71%: 80 instr / 173 cues)` | Review-cut: `20 (4.88%: 20 RevB / 0 RevA)` | No-Enrich `>512`: `28.54%` | `>880`: `4.39%`.
  - `Total` (`4150`): Mean `543.7` / Max `1671` | Any `>512`: **`2053 (49.47%)`** | Tail-only: **`1769 (42.63%)`** | Review-cut: **`284 (6.84%)`** | No-Enrich `>512`: `20.99%` | `>880`: `4.80%`.
- **Part B — Tỷ lệ lỗi & F1 trên Test (`@512` vs Counterfactual `@1024` cùng checkpoint):**
  - `All test (@512)`: All-4 Err `29.70%`, Active Err `37.48%`, Micro-F1 `60.89%`, Macro-F1 `61.50%`.
  - `Intact (<=512, 137 pairs)`: All-4 Err **`20.44%`**, Active Err **`32.44%`**, Micro-F1 `65.56%`, Macro-F1 **`66.14%`**.
  - `Truncated (>512, 273 pairs)`: All-4 Err **`34.34%`** (`+13.90` pp, `z=5.81, Fisher p<0.001`), Active Err **`39.12%`** (`+6.68` pp, `p=0.056`), Micro-F1 `59.35%`, Macro-F1 **`59.91%`** (`-6.23` pp).
    - `Prompt-tail only (253 pairs)`: All-4 Err `32.91%`, Active Err `38.15%`, Macro-F1 `60.96%`.
    - `Review-text cut (20 pairs)`: All-4 Err **`52.50%`**, Active Err **`48.65%`**, Micro-F1 `49.35%`, Macro-F1 **`41.82%`**.
  - `Counterfactual @1024` (cùng checkpoint): All Test **`62.29 / 62.90%`** (`+1.40` pp), `>512` subset **`61.21 / 61.77%`** (`+1.86` pp; `44` slots fixed vs `27` broken = `+17` net), `review-cut` subset **`53.25 / 49.39%`** (**`+7.57` pp Macro-F1**).

### 1.7. Chi tiết toàn bộ 27 Versions (`v1`–`v27`) của `nhphuoc/notebook771b15ea92` (Public, còn checkpoint)

> Kiểm tra trực tiếp từng dòng code của tất cả 27 versions (`google-t5/t5-large`, `nhphuoc/data-training`, `bs=2 × grad_accum=4`, `wd=0.01`, `fp16=True`, `LoRA r=16, α=16, q/v` ngoại trừ `v1, v3, v4` dùng `r=8, α=16`). Các bản lỗi/hủy ở 0–1 epoch: `v3` (1 ep, `1.20%`), `v8, v9, v11, v14, v19, v22, v25` (0 file); `v23` (`seed=44`, `-- w/o KE @512`) dừng sớm ở epoch `6/15` (`Val 60.25%`, chưa đánh giá Test).

| Ver | Biến thể thuật toán (xác minh từ code nguồn) | WuP | `max_in/tgt/gen` | LR / Ep | Seed | Best Ep (`ckpt`) | Val Mi / **Ma** F1 | Test Micro P / R / **F1** | Test Macro-Class P / R / **F1** | Test Per-Aspect Macro-F1 (App / Aro / Pal / Tas) |
|---|---|---:|---|---|---:|---|---:|---|---|---|
| **`v27`** | **Paper 1 chuẩn** *(code y hệt `hung_v6` / `v26`, chỉ đổi `set_seed(46)`; `5.72h`, `eval_loss=0.1516`)* | `0.8` | `512/20/40` | `3e-4` / `15` | `46` | `15/15` (`3120`) | `62.64 /` **`63.24%`** | `62.55 / 64.31 /` **`63.42%`** | `62.94 / 65.27 /` **`63.99%`** | `70.51 / 64.40 / 53.09 / 64.44` |
| **`v26`** | **Paper 1 chuẩn** *(y hệt `hung_v6`; `scriptVersionId=389248851`, trùng 100% số `twinhter s40` nhưng còn ckpt)* | `0.8` | `512/20/40` | `3e-4` / `15` | `40` | `11/15` (`2288`) | `61.53 /` **`62.05%`** | `58.10 / 61.11 /` **`59.57%`** | `58.88 / 61.33 /` **`60.00%`** | `67.08 / 60.64 / 48.09 / 60.26` |
| **`v24`** | **Ablation `-- w/o KE` chuẩn `512`** *(code y hệt `hung_v12`, bỏ cả defs & cues)* | — | `512/20/40` | `3e-4` / `15` | `41` | `11/15` (`2288`) | `63.87 /` **`64.33%`** | `60.95 / 62.62 /` **`61.77%`** | `61.34 / 62.93 /` **`62.09%`** | `67.95 / 65.28 / 47.62 / 62.96` |
| **`v23`** | Ablation `-- w/o KE` chuẩn `512` *(y hệt `v24`, dừng sớm ep 6)* | — | `512/20/40` | `3e-4` / `6/15` | `44` | `6/6` (`1248`) | `59.73 /` `60.25%` | *Chưa chạy Test* | — | — |
| **`v21`** | **WUP-QA + dòng `Instruction:`** *(code y hệt `hung_v4`)* | `0.8` | `512/20/40` | `3e-4` / `15` | — | `15/15` (`3120`) | `62.84 /` **`63.48%`** | `60.50 / 63.75 /` **`62.08%`** | `61.04 / 64.32 /` **`62.59%`** | `67.57 / 62.12 / 54.85 / 62.86` |
| **`v20`** | WUP-QA + dòng `Instruction:`, thử **`lr=2e-4`** | `0.8` | `512/20/40` | `2e-4` / `15` | — | `15/15` (`3120`) | `59.15 /` `59.88%` | `55.68 / 57.25 /` **`56.45%`** | `56.95 / 57.82 /` **`57.04%`** | `62.86 / 60.85 / 45.90 / 55.91` |
| **`v16`** | **WUP-QA + `Instruction:`** *(code gán `0.8` rồi ghi đè thành **`0.9`**)* | `0.9` | `512/20/40` | `3e-4` / `15` | — | `13/15` (`2704`) | `63.05 /` **`63.65%`** | **`62.90%`** *(F1)* | **`63.53%`** *(F1)* | `67.02 / 65.09 / 55.53 / 63.78` |
| **`v17`** | WUP-QA + `Instruction:` *(cùng code `v16`)* | `0.9` | `512/20/40` | `3e-4` / `15` | — | `11/15` (`2288`) | `63.78 /` **`64.35%`** | `60.96%` *(F1)* | **`61.47%`** *(F1)* | `66.32 / 61.03 / 48.65 / 64.16` |
| **`v15`** | WUP-QA + `Instruction:`, tag `[Similar words: ...]` | `0.9` | `512/20/40` | `3e-4` / `15` | — | `12/15` (`2496`) | `60.53 /` `61.16%` | `61.05%` *(F1)* | **`61.63%`** *(F1)* | `63.80 / 63.48 / 49.19 / 64.46` |
| **`v10`** | **QA + `definition of aspects:` + `Instruction:` (KHÔNG có WordNet cues)** | — | `512/20/20` | `3e-4` / `13` | — | `11/13` (`2288`) | `62.93 /` **`63.53%`** | `60.05%` *(F1)* | **`60.55%`** *(F1)* | `68.50 / 63.06 / 52.24 / 56.85` |
| **`v18`** | Bỏ QA → `Compare [SEP]` + `Instruction:` + WuP | `0.9` | `512/20/40` | `3e-4` / `15` | — | `15/15` (`3120`) | `47.50 /` `46.79%` | `44.20%` *(F1)* | `42.40%` *(F1)* | `42.88 / 41.44 / 30.17 / 47.17` |
| **`v13`** | WUP-QA + `Instruction:`, tag `[related: ...]`, `lr=2e-4` | `0.8` | `512/20/40` | `2e-4` / `15` | — | `14/15` (`2912`) | `60.69 /` `61.22%` | `57.88%` *(F1)* | `58.49%` *(F1)* | `64.53 / 60.81 / 47.38 / 57.55` |
| **`v6`** | QA + `Instruction:` (không defs/cues, nhãn `None`), `lr=2e-4` | — | `512/20/20` | `2e-4` / `15` | — | `14/15` (`2912`) | `60.36 /` `61.04%` | `59.24%` *(F1)* | `59.92%` *(F1)* | `67.56 / 63.93 / 45.57 / 58.46` |
| **`v7`** | `Task:` thay `Question:` + `Instruction:` (không defs/cues, nhãn `None`) | — | `512/20/20` | `2e-4` / `15` | — | `13/15` (`2704`) | `60.15 /` `61.02%` | `58.56%` *(F1)* | `59.25%` *(F1)* | `67.39 / 61.42 / 46.96 / 57.47` |
| **`v5`** | `Task:` + reasoning ngắn (`target=64`), `lr=2e-4` | — | `512/64/80` | `2e-4` / `15` | — | `11/15` (`2288`) | `59.46 /` `59.77%` | `54.81 / 55.74 /` `55.28%` | `55.19 / 56.68 /` `55.67%` | `62.33 / 57.29 / 50.57 / 49.80` |
| **`v1`** | `Compare [SEP]` cơ bản (`LoRA r=8, α=16`, giống SUDO) | — | `880/50/50` | `2e-4` / `15` | — | `12/15` (`2496`) | `52.39 /` `52.95%` | `46.62 / 46.14 /` `46.38%` | `47.47 / 45.87 /` `46.53%` | `50.72 / 43.39 / 30.23 / 49.64` |
| **`v2, v4, v12`** | Thử nghiệm prompt sớm / `lr=5e-4` / chèn inline WuP | — | `880` / `512` | `2e-4`/`5e-4` | — | — | `33.7 / 18.6 / 46.4%` | `40.28 / 33.47 / 40.19%` | `33.35 / 20.12 / 39.42%` | — |

> **Tổng hợp bổ sung từ `nhphuoc/notebook771b15ea92`:**
> - **Bổ sung run `-- w/o Enrichment @512` thứ 2 (`v24`, `seed=41`, `61.77 / 62.09%`):** Code y hệt `nguynnguynhung v12` (`seed=43`, `61.59 / 62.16%`) → trung bình 2 seed `-- w/o KE @512` (bỏ cả defs & cues) là **`61.68 ± 0.13%` Micro / `62.13 ± 0.05%` Macro**. *(So khớp từng seed với bản có KE ở `512`: `s43` có KE hơn `+0.31/+0.40` pp [`61.90/62.56` vs `61.59/62.16`], còn `s41` không KE hơn `+1.09/+0.82` pp [`61.77/62.09` vs `60.68/61.27`].)*
> - **Bổ sung bản chỉ bỏ WordNet cues nhưng giữ `definition of aspects:` (`v10`, `512`, `13 ep`):** Test **`60.05 / 60.55%`** (`Val 63.53%`).
> - **Bổ sung nhánh WUP-QA + `Instruction:` (`512`, `lr=3e-4`):** `v16` (`WUP=0.9`, `62.90 / 63.53%`), `v17` (`WUP=0.9`, `60.96 / 61.47%`), `v21` (`WUP=0.8`, `62.08 / 62.59%`, cùng code `hung_v4` `63.00 / 63.54%`) — và `v20` (`lr=2e-4`, `56.45 / 57.04%`) tái xác nhận `lr=3e-4` vượt `2e-4` hơn `+5.5` điểm.
> - **Bổ sung `v27` (`seed=46`, `COMPLETE`, `5.72h`, `ckpt-3120`):** Code diff với `v26` đúng 1 dòng (`set_seed(40)` → `set_seed(46)`). Đạt Test **`63.42%` Micro-F1 / `63.99%` Macro-F1** (`Macro-Aspect F1 = 63.11%`; App `70.51`, Aro `64.40`, Pal `53.09`, Tas `64.44`) — tái lập độc lập mốc headline Paper 1 (`63.41 / 63.97%`) trên seed tường minh mới với checkpoint còn sống. Tổng hợp **6 run** cấu hình chuẩn Paper 1 (`v6, s43, s41, s40/v26, s44, v27 s46`): Micro-F1 = **`61.44 ± 1.75%`** (`59.57–63.42`), Macro-F1 = **`61.98 ± 1.81%`** (`60.00–63.99`); riêng **5 seed tường minh** (`40, 41, 43, 44, 46`): Micro-F1 = **`61.04 ± 1.63%`**, Macro-F1 = **`61.58 ± 1.70%`**.
> - **Xác nhận trùng lặp & checkpoint:** `v26` (`scriptVersionId=389248851`, `seed=40`) trùng 100% số liệu `twinhter/22-07-seed41-08 (s40)` nhưng có lưu checkpoint công khai (`ckpt-2288`).

### 1.8. Thí nghiệm ghép cặp có kiểm soát 3 Seeds (`With KE` vs. `Without KE`, `MAX_CUES_PER_REVIEW = 4`, 2026-12-29)

> Chạy trên cùng môi trường Kaggle Python 3.13 (`torch 2.11`, `transformers 5.20.2`, `peft 0.21.2`, `T4 x2`), khớp 100% §4.3 (`MAX_CUES_PER_REVIEW = 4` gộp theo lemma, `WuP = 0.8`) và §5.4 (`Without KE` **giữ nguyên `definition of aspects:`**, chỉ bỏ WordNet cues). Cả 6/6 run hoàn thành sạch (`0/410` output lỗi), lưu đủ 410 test predictions & `best_lora_adapter/` tại [kaggle_ke_6runs/results/](file:///Users/henry/Documents/hehe/NLP-Group/SUDO/research/manuscripts/kaggle_ke_6runs/results/).

| Run & Link Kaggle | Chế độ | Seed | Thời gian (`s`) | Best Ep | Val Ma-F1 | Test Micro P / R / **F1** | Test Macro-Class P / R / **F1** | Test Per-Aspect Macro-F1 (App / Aro / Pal / Tas) |
|---|---|---:|---:|---:|---:|---|---|---|
| [`nguyentwinhter/run1-ke-seed41`](https://www.kaggle.com/code/nguyentwinhter/run1-ke-seed41?scriptVersionId=389582926) | **With KE** | `41` | `21,045s` (`5.85h`) | `14` | `63.76%` | `62.08 / 63.65 /` **`62.85%`** | `62.82 / 64.07 /` **`63.37%`** | `68.62 / 64.87 / 47.48 / 66.16` |
| [`nguyentwinhter/run2-noke-seed41`](https://www.kaggle.com/code/nguyentwinhter/run2-noke-seed41?scriptVersionId=389586145) | **Without KE** | `41` | `20,918s` (`5.81h`) | `12` | `62.00%` | `58.72 / 60.26 /` `59.48%` | `58.88 / 61.30 /` `59.99%` | `66.87 / 60.40 / 49.23 / 60.04` |
| [`twinhter/run3-ke-seed43`](https://www.kaggle.com/code/twinhter/run3-ke-seed43?scriptVersionId=389583650) | **With KE** | `43` | `21,182s` (`5.88h`) | `10` | `64.11%` | `60.13 / 62.05 /` `61.08%` | `60.36 / 63.05 /` `61.58%` | `69.04 / 63.56 / 49.05 / 60.81` |
| [`twinhter/run4-noke-seed43`](https://www.kaggle.com/code/twinhter/run4-noke-seed43?scriptVersionId=389583900) | **Without KE** | `43` | `20,759s` (`5.77h`) | `15` | `63.15%` | `60.14 / 62.81 /` `61.45%` | `60.72 / 63.63 /` `62.01%` | `67.64 / 59.52 / 51.52 / 64.42` |
| [`nguynnguynhung/run5-ke-seed44`](https://www.kaggle.com/code/nguynnguynhung/run5-ke-seed44?scriptVersionId=389584725) | **With KE** | `44` | `21,200s` (`5.89h`) | `14` | `63.16%` | `60.02 / 62.05 /` **`61.02%`** | `60.65 / 62.92 /` **`61.71%`** | `64.26 / 65.60 / 49.00 / 63.64` |
| [`nguynnguynhung/run6-noke-seed44`](https://www.kaggle.com/code/nguynnguynhung/run6-noke-seed44?scriptVersionId=389584910) | **Without KE** | `44` | `21,323s` (`5.92h`) | `13` | `63.15%` | `59.74 / 61.21 /` `60.47%` | `60.28 / 62.11 /` `61.07%` | `67.43 / 61.66 / 53.13 / 59.94` |

- **Trung bình ± SD (3 seeds `{41, 43, 44}`, Test 410 cặp):**
  - **With KE:** Micro = `60.74 ± 1.16` / `62.59 ± 0.92` / **`61.65 ± 1.04%`** · Macro = `61.28 ± 1.34` / `63.35 ± 0.63` / **`62.22 ± 1.00%`**
  - **Without KE:** Micro = `59.53 ± 0.74` / `61.42 ± 1.29` / **`60.46 ± 0.98%`** · Macro = `59.96 ± 0.96` / `62.35 ± 1.18` / **`61.02 ± 1.01%`**
  - **Chênh lệch ghép cặp ($\Delta = \text{KE} - \text{noKE}$):** Micro-F1 = **`+1.19 ± 1.95` pp** (`paired t = 1.052, p = 0.403`), Macro-F1 = **`+1.20 ± 1.96` pp** (`paired t = 1.056, p = 0.402`; pair-clustered bootstrap 10,000 resamples trên 410 cặp: 95% CI `[-0.19, +2.60]`, `p = 0.091`).
  - **Kiểm định Exact Two-Sided McNemar (gộp 3 seed = 4,920 slot):** KE sửa **`353`** lỗi so với **`299`** lỗi mới (`+54` net, $\chi^2 = 4.308$, **`p = 0.0378`**; riêng `seed=41`: `139` vs `87`, `p = 0.0007`). Số dự đoán non-NULL gần như không đổi (`1,094.3` vs `1,095.7`/run).
  - **Theo từng khía cạnh (3-seed Mean ± SD, Macro-F1 & paired t-test `df=2`):**
    - `Appearance`: `67.31 ± 2.65` vs `67.32 ± 0.40` ($\Delta = -0.01$ pp, `p = 0.997`) — gần như không đổi.
    - `Aroma`: **`64.68 ± 1.03` vs `60.53 ± 1.07`** (**$\Delta = +4.15 \pm 0.28$ pp**, **`t = 25.59, p = 0.0015`**; thắng 3/3 seeds, Micro-F1 $\Delta = +4.16$ pp, `p = 0.0104`).
    - `Palate`: **`48.51 ± 0.89` vs `51.29 ± 1.96`** ($\Delta = -2.78 \pm 1.22$ pp, `t = -3.95, p = 0.0584`; Macro-Recall $\Delta = -3.64$ pp, `p = 0.0061`; bỏ KE cao hơn trên cả 3/3 seeds).
    - `Taste`: **`63.54 ± 2.67` vs `61.46 ± 2.56`** ($\Delta = +2.07 \pm 5.06$ pp, `p = 0.552`; thắng 2/3 seeds).

### 1.9. Ablation Direct Prompting (`-- w/o Question`, `run7`–`run9`, 3 seeds `41, 43, 44`, 2026-12-29)

> Giữ nguyên 100% mã nguồn, WordNet cues (`MAX_CUES_PER_REVIEW = 4`, `WuP = 0.8`), `definition of aspects:`, quy tắc `score:` (`NULL = 2`), `T5-large` và LoRA của Mục 1.8; chỉ thay 2 dòng khung QA (`Question: ... / Answer:`) bằng lệnh trực tiếp (`Task: Compare Review A and Review B for each aspect. / Output:`). Lưu đủ 3 JSON chuẩn tại [kaggle_direct_3runs/results/](file:///Users/henry/Documents/hehe/NLP-Group/SUDO/research/manuscripts/kaggle_direct_3runs/results/).

| Run & Link Kaggle | Chế độ | Seed | Thời gian (`s`) | Best Ep | Val Ma-F1 | Test Micro P / R / **F1** | Test Macro-Class P / R / **F1** | Test Per-Aspect Macro-F1 (App / Aro / Pal / Tas) |
|---|---|---:|---:|---:|---:|---|---|---|
| [`nguyentwinhter/run7-direct-seed41`](https://www.kaggle.com/code/nguyentwinhter/run7-direct-seed41) | **Direct Prompting** | `41` | `21,016s` (`5.84h`) | `14` | `62.40%` | `60.78 / 61.58 /` **`61.18%`** | `61.76 / 62.03 /` **`61.77%`** | `65.23 / 67.21 / 49.41 / 61.79` |
| [`nguyentwinhter/run8-direct-seed43`](https://www.kaggle.com/code/nguyentwinhter/run8-direct-seed43) | **Direct Prompting** | `43` | `21,407s` (`5.95h`) | `11` | `61.67%` | `60.53 / 62.52 /` **`61.51%`** | `61.80 / 63.20 /` **`62.17%`** | `69.10 / 65.17 / 49.44 / 61.79` |
| [`twinhter/run9-direct-seed44`](https://www.kaggle.com/code/twinhter/run9-direct-seed44) | **Direct Prompting** | `44` | `21,082s` (`5.86h`) | `14` | `62.74%` | `61.01 / 62.62 /` **`61.80%`** | `61.68 / 63.08 /` **`62.35%`** | `66.66 / 64.34 / 52.02 / 62.82` |

- **So khớp đủ 3 seeds (`41, 43, 44`, Test 410 cặp, `0/410` malformed):**
  - **Proposed (Question-Guided + KE):** Micro = `60.74 ± 1.16 / 62.59 ± 0.92 /` **`61.65 ± 1.04%`** · Macro = `61.28 ± 1.34 / 63.35 ± 0.63 /` **`62.22 ± 1.00%`** (Val Ma-F1 **`63.67 ± 0.48%`**).
  - **Direct Prompting (`Task:/Output:` + KE):** Micro = `60.77 ± 0.24 / 62.24 ± 0.57 /` **`61.50 ± 0.31%`** · Macro = `61.75 ± 0.06 / 62.77 ± 0.65 /` **`62.10 ± 0.30%`** (Val Ma-F1 `62.27 ± 0.55%`).
  - **Without KE (QA, giữ defs, bỏ cues):** Micro = `59.53 ± 0.74 / 61.42 ± 1.29 /` **`60.46 ± 0.98%`** · Macro = `59.96 ± 0.96 / 62.35 ± 1.18 /` **`61.02 ± 1.01%`** (Val Ma-F1 `62.76 ± 0.67%`).
  - **Chênh lệch ($\text{QA} - \text{Direct}$):** Test Micro-F1 **`+0.15` pp** (`p = 0.861`), Macro-F1 **`+0.12` pp** (`p = 0.886`), Micro-Recall `+0.35` pp, Macro-Recall `+0.58` pp; Val Macro-F1 **`+1.40` pp** (QA thắng 3/3 seeds).
  - **Exact McNemar (gộp 4,920 slots):** QA sửa `311` vs Direct sửa `291` (`+20` net, `p = 0.439`; riêng `seed=41`: `114` vs `85`, **`p = 0.047`**).

---

## 2. Nhóm B — RAIT & WuP-RAIT (`Qwen2.5-1.5B-Instruct`)

### 2.1. Tóm tắt thuật toán (gọn)
- **RAIT (`llm-sudo-rait-2`):** Fine-tune Causal LM (`Qwen2.5-1.5B-Instruct`) bằng QLoRA 4-bit, nhập system prompt + `2` ví dụ mặc định cố định (`use_default_examples=True`) + `k ∈ {0, 1, 2}` ví dụ truy xuất từ tập train (`sudo-retrieval-1`), sinh JSON 4 khóa `{"appearance", "aroma", "palate", "taste"}` với giá trị `-1, 0, 1, null`.
- **WuP-RAIT (`notebook4b3e6d67bf`):** Cùng khung RAIT (FP16 LoRA, `k=1` + 2 ví dụ mặc định), cộng thêm mục `ENRICHED ASPECT WORDS` rút trích bằng `spaCy + WordNet WuP` (`wup >= 0.85`, loại từ nhập nhằng cross-aspect `>= 0.5`, tối đa 4 từ/aspect), mask prompt token khi tính loss.

### 2.2. Bảng Hyperparameters (Nhóm B)

> Tham số cố định chung: `Qwen/Qwen2.5-1.5B-Instruct`, LoRA `r=16, α=32, dropout=0.05`, 7 modules (`q/k/v/o/gate/up/down_proj` → **`18,464,768` / `1,562,179,072` = `1.1820%`** trainable params), `lr=1e-4`, `bs=1`, `grad_accum=16` (eff. BS = `16`), `epochs=3`, `warmup_ratio=0.05`, `weight_decay=0.01`, `max_grad_norm=1.0`, `gradient_checkpointing=True`, `seed=42`, chọn best checkpoint theo `eval_loss`.

| Nguồn & Run | Ngày | Quant / Precision | `k` RAG + Default | `max_len` / `max_review_len` | WuP Enrichment | Decoding |
|---|---|---|---:|---:|---|---|
| `nguyentwinhter/paper1-qwen-test-eval-kaggle` | 2026-12-25 | FP16 LoRA | `0` RAG + `2` default | `2048` / `1500` | Tắt | Beam search (`num_beams=3`, `max_new_tokens=64`) — **đã eval cả Val & Test (410)** |
| `nguyentwinhter/notebook4b3e6d67bf` | 2026-08-18 | FP16 LoRA | `1` RAG + `2` default | `2048` / `1500` | Bật (`wup>=0.85`, `cross<0.5`, `max 4/asp`, `NOUN+PROPN`) | Beam search (`num_beams=3`, `max_new_tokens=64`) |
| `twinhter/notebookb0f34305c0` | 2026-08-18 | FP16 LoRA | `1` RAG + `2` default | `2048` / `1500` | Bật (`wup>=0.85`, custom `enrichment_wup_seeds`) | Beam/Standard JSON decode |
| `twinhter/llm-sudo-rait-2-diagnosis` (c17, c19) | 2026-06-26 | QLoRA 4-bit | `0` (c17) & `2` (c19) RAG + `2` default | `2048` / `3072` | Tắt | Greedy/Standard JSON decode *(c17 khớp số `60.28 / 60.84`)* |
| `twinhter/llm-sudo-rait-2` *(trùng Git `eda48fd`)* (c16, c17, c18) | 2026-05-31 | QLoRA 4-bit | `1` / `2` / `0` RAG + `2` default | `3072` / `2048` | Tắt | Greedy/Standard JSON decode |

### 2.3. Kết quả trên tập Validation (`420` pairs) & Held-Out Test (`410` pairs — Nhóm B)

> Các notebook cũ chỉ log tập **Validation**; run mới **`nguyentwinhter/paper1-qwen-test-eval-kaggle`** tái lập chính xác Val (`60.42 / 60.98%` vs `60.28 / 60.84%`) và bổ sung kết quả chuẩn trên tập **Test (410 cặp)** cho Paper 1 Table VI.

| Run | Split | Micro P / R / **F1** | Macro-Class P / R / **F1** | Per-Aspect Macro-F1 (App / Aro / Pal / Tas) | Ghi chú |
|---|---|---|---|---|---|
| **`nguyentwinhter/paper1-qwen-test-eval-kaggle`** (`k=0`) | **Test (410)** | `59.29 / 58.29 /` **`58.78%`** | `59.70 / 58.70 /` **`59.19%`** | `62.63 / 60.35 / 48.03 / 60.83` | **Đã cập nhật vào Paper 1 Table VI** (còn checkpoint `best_qwen_k0_lora`) |
| `nguyentwinhter/paper1-qwen-test-eval-kaggle` (`k=0`) | Val (420) | `62.14 / 58.79 /` **`60.42%`** | `63.36 / 59.05 /` **`60.98%`** | `63.42 / 61.95 / 48.49 / 62.32` | Khớp sát bản gốc c17 (`60.28 / 60.84%`) |

*(Các run cũ chỉ có kết quả Validation 420 pairs):*

| Run | Val Micro P / R / **F1** | Val Macro-Class **F1** | Per-Class F1 (`-1` / `0` / `1`) | Per-Aspect Macro-F1 (App / Aro / Pal / Tas) | Per-Aspect Micro-F1 (App / Aro / Pal / Tas) | Thống kê phụ (Diagnostics) |
|---|---|---|---|---|---|---|
| `nguyentwinhter/notebook4b3e6d67bf` (`WuP-RAIT`, `k=1`) | `63.75 / 59.72 /` **`61.67%`** | **`62.31%`** | `64.89 / 54.75 / 67.30` | `61.61 / 66.75 / 53.48 / 62.66` | `60.85 / 66.67 / 53.25 / 62.69` | 4-class Acc: `71.96%`; Exact-match 4 asp: `28.57%` (`120/420`); NULL P/R/F1: `84.25/93.72/88.73%`; Comparable P/R/F1: `96.23/90.14/93.08%` |
| `twinhter/notebookb0f34305c0` (`WuP-RAIT`, `k=1`, custom seeds) | `63.20 / 59.44 /` **`61.27%`** | **`61.97%`** | `62.80 / 55.17 / 67.95` | `62.65 / 64.08 / 49.70 / 64.24` | `62.27 / 64.05 / 49.22 / 63.95` | 4-class Acc: `71.73%`; Exact-match 4 asp: `30.24%` (`127/420`); NULL P/R/F1: `84.60/93.55/88.85%` |
| `twinhter/llm-sudo-rait-2-diagnosis` (`k=0`, c17) | `62.15 / 58.51 /` **`60.28%`** | **`60.84%`** | `61.24 / 54.83 / 66.46` | `63.27 / 62.00 / 47.23 / 62.49` | `63.35 / 62.34 / 46.63 / 62.70` | **Khớp chính xác 2 chữ số `60.28 / 60.84` trong Paper 1 Table VI** *(lưu ý: `TP+FN = 1,075` active slots là tập Val 420 cặp)* |
| `twinhter/llm-sudo-rait-2-diagnosis` (`k=2`, c19) | `65.12 / 61.30 /` **`63.15%`** | **`63.69%`** | `63.30 / 58.36 / 69.41` | `61.56 / 67.15 / 54.90 / 65.07` | `61.25 / 68.04 / 54.55 / 65.05` | 4-class Acc: `73.21%`; Exact-match: `28.81%` (`121/420`); NULL P/R/F1: `85.48/94.38/89.71%` |
| `twinhter/llm-sudo-rait-2` (`k=1`, c16) | `63.98 / 60.47 /` **`62.17%`** | **`62.74%`** | `63.71 / 56.48 / 68.03` | `61.41 / 64.94 / 50.91 / 65.61` | `61.03 / 65.70 / 50.62 / 65.77` | `k=1` RAG không WuP |
| `twinhter/llm-sudo-rait-2` (`k=2`, c17) | `65.22 / 61.40 /` **`63.25%`** | **`63.79%`** | `63.52 / 58.43 / 69.41` | `61.56 / 67.60 / 54.90 / 65.07` | `61.25 / 68.45 / 54.55 / 65.05` | **Cao nhất Nhóm B trên Val** (`63.79%` Macro-F1) |
| `twinhter/llm-sudo-rait-2` (`k=0`, c18) | `62.12 / 58.42 /` **`60.21%`** | **`60.77%`** | `61.02 / 54.83 / 66.46` | `63.27 / 61.65 / 47.23 / 62.49` | `63.35 / 62.05 / 46.63 / 62.70` | Cùng cấu hình `k=0` trước bản diagnosis |

> **Nhận xét nhanh Nhóm B:**
> - Trên cùng `k=1`, thêm WuP enrichment (`notebook4b3e6d67bf`) cải thiện `aroma` (`64.94 → 66.75`) và `palate` (`50.91 → 53.48`), nhưng giảm `taste` (`65.61 → 62.66`), khiến tổng thể Val hơi thấp hơn bản RAIT thuần (`62.31%` vs `62.74%`).
> - Lớp `0` (Neutral) là nút thắt lớn nhất ở mọi run Qwen (`F1 ~ 54.7–58.4%`, thấp hơn 8–12 điểm so với lớp `-1` và `1`).
