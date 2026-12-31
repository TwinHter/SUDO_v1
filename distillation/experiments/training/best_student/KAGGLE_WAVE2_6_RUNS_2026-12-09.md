# Kế Hoạch Wave 2 — 6 Runs Kaggle (`Qwen3-1.7B`, 09/12/2026)

> Bản lịch sử. Run07–10 đã được lưu trong Git. Xem [cách khôi phục](NOTEBOOK_RECOVERY.md).

> **Đã xuất sẵn 6 file `.ipynb` điền sẵn hyperparams (không cần copy-paste) trong thư mục:**
> `distillation/experiments/training/best_student/wave2_6_runs/`
> *(Settings ở **Cell 2**, dùng đường dẫn `/kaggle/input` chuẩn kèm tự dò thư mục bên trong `/kaggle/input` — gắn 2 dataset qua **Add Input**, bật **GPU T4 ×2 + Internet ON** rồi bấm **Run All**.)*
>
> Hoặc nếu muốn dùng thủ công 2 notebook gốc trong `distillation/experiments/training/best_student/`:
> 1. **`SUDO_V3_9_BestStudent_Full_Kaggle.ipynb`** → chạy **4 runs V3.9** (Runs 7–10: bộ 3 sweep tỷ lệ bỏ Format `6:1 / 2:1 / 1:1` trên `K=1,660, s42` + tăng Teacher Evidence `K=2,800`).
> 2. **`SUDO_V3_1_New_Kaggle.ipynb`** → chạy **2 runs V3.1 Rationale New** (Runs 11–12: đa seed `123` và `2026` → ghép `V3.1 08/11 s42` ra 3 seeds, kèm đo `swap_consistency`, `EVAL.batch_size=2`).
> *(+ **Wave 3 chạy sau:** đa seed `123 & 2026` cho công thức V3.9 chốt tốt nhất sau Wave 2 + tùy chọn sweep `4:1`.)*
>
> **Thiết lập Kaggle chung cho cả 6 runs:**
> - **Model:** `Qwen/Qwen3-1.7B` (`3 epochs`, `lr = 2e-4`, `eff_bs = 8`)
> - **GPU:** `GPU T4 ×2` (`NUM_GPUS = 2`) · **Internet:** `ON`
> - **2 Datasets (gắn qua Add Input trên Kaggle):**
>   1. `nhphuoc/data-training`
>   2. `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` *(Teacher raw GPT0611 — 2,842 High + 470 Low = 3,312 cặp hợp lệ)*
> - **Cách chạy nhanh (khuyến nghị):** Upload file `wave2_6_runs/RunXX_*.ipynb` tương ứng, gắn 2 dataset qua **Add Input**, bật `GPU T4 ×2` + `Internet ON`, rồi bấm **Run All**. *(Chỉ cần dán override vào Cell 2 nếu dùng 2 notebook gốc.)*

---

## 1. Bảng Tổng Quan 6 Runs Wave 2 (`Qwen3-1.7B`, 3 epochs)

| # | File chạy thẳng (`wave2_6_runs/`) | Tên gợi ý trên Kaggle | Seed (`SEL=42`) | Thay đổi so với mặc định | Mục đích khoa học |
|---|---|---|---:|---|---|
| **Run 7** | `Run07_V39_DropFormat_17B_s42.ipynb` | `v39-r7-nofmt-17b-s42` | `42` | `FORMAT_TOKEN_WEIGHT = 0.0` | **Bỏ hẳn Format Loss (`0.05 → 0.0`):** chỉ còn đúng 2 nhánh `Target + Evidence` (vì lúc Test không sinh format) |
| **Run 8** | `Run08_V39_EqualLoss_NoFmt_17B_s42.ipynb` | `v39-r8-eq11-nofmt-17b-s42` | `42` | `LABEL_DECISION_WEIGHT = 1.0`, `FORMAT_TOKEN_WEIGHT = 0.0`, `EVIDENCE_LOSS_WEIGHT = 1.0` | **Equal Weight 1:1 + Bỏ Format (`1.0 / 0.0 / 1.0`):** để Label và Evidence ngang trọng số 1:1 (như V3.1) để so trực tiếp với Run 7 (`3.0 / 0.0 / 0.5`) |
| **Run 9** | `Run09_V39_Ratio21_NoFmt_17B_s42.ipynb` | `v39-r9-r21-nofmt-17b-s42` | `42` | `LABEL_DECISION_WEIGHT = 2.0`, `FORMAT_TOKEN_WEIGHT = 0.0`, `EVIDENCE_LOSS_WEIGHT = 1.0` | **Tỷ lệ 2:1 (`Ev = 1/2 Target`) + Bỏ Format:** điểm giữa sạch giữa Run 7 (`6:1`) và Run 8 (`1:1`) trên cùng `K=1,660, s42` |
| **Run 10** | `Run10_V39_Ev2800_17B_s42.ipynb` | `v39-r10-ev2800-17b-s42` | `42` | `EVIDENCE_PAIRS = 2800`, `max_gap = 1.0`, `allow_smaller_quota = True` | **Tăng số mẫu Teacher Evidence** từ `1,660` lên `2,800` (100% High-priority sạch) xem có tăng F1 không |
| **Run 11** | `Run11_V31New_Rat_17B_s123.ipynb` | `v31new-r11-rat-17b-s123` | `123` | **Chạy thẳng mặc định** (`SEED = 123`) | Đa seed #2 cho **V3.1 Rationale** + đo `swap_consistency` trên Test |
| **Run 12** | `Run12_V31New_Rat_17B_s2026.ipynb` | `v31new-r12-rat-17b-s2026` | `2026` | `SEED = 2026` | Đa seed #3 → ghép `V3.1 08/11` (`s42`) đủ **3 seeds** cho V3.1 |
| *(Wave 3 — chạy sau)* | `SUDO_V3_9_BestStudent_Full_Kaggle.ipynb` | `v39-best-17b-s123 / s2026` | `123, 2026` | Đa seed cho cấu hình V3.9 chốt tốt nhất sau Wave 2 | Hoàn thiện **3 seeds (`42, 123, 2026`)** cho **V3.9 Best** |

---

## 2. Chi Tiết & Override Dự Phòng — 4 Runs V3.9

> Các file trong `wave2_6_runs/` đã điền sẵn mọi override bên dưới ở **Cell 2 (Settings)**. Chỉ cần copy-paste vào **Cell 2 (Settings)** ngay phía trên dòng `import os` nếu chạy từ notebook gốc `SUDO_V3_9_BestStudent_Full_Kaggle.ipynb`.

### Run 7 — Bỏ hẳn Format Loss (`FORMAT_TOKEN_WEIGHT = 0.0`, `1.7B`, `seed=42`)
- **File chạy thẳng:** `wave2_6_runs/Run07_V39_DropFormat_17B_s42.ipynb`
- **Tên Kaggle gợi ý:** `v39-r7-nofmt-17b-s42`
```python
# === Run 7: V3.9 Drop Format Loss (FTW=0.0, chỉ giữ Target 3.0 + Evidence 0.5) — 1.7B, seed=42 ===
FORMAT_TOKEN_WEIGHT = 0.0
SEED = 42
SELECTION_SEED = 42
OUTPUT_DIR = "/kaggle/working/best_student_r7_nofmt_17b_s42"
```

### Run 8 — Equal Loss 1:1 + Bỏ Format (`LDW=1.0, FTW=0.0, EW=1.0`, `1.7B`, `seed=42`)
- **File chạy thẳng:** `wave2_6_runs/Run08_V39_EqualLoss_NoFmt_17B_s42.ipynb`
- **Tên Kaggle gợi ý:** `v39-r8-eq11-nofmt-17b-s42`
```python
# === Run 8: V3.9 Equal Weight 1:1 + Drop Format (LDW=1.0, FTW=0.0, EW=1.0, K=1660) — 1.7B, seed=42 ===
LABEL_DECISION_WEIGHT = 1.0
FORMAT_TOKEN_WEIGHT = 0.0
EVIDENCE_LOSS_WEIGHT = 1.0
SEED = 42
SELECTION_SEED = 42
OUTPUT_DIR = "/kaggle/working/best_student_r8_eq11_nofmt_17b_s42"
```

### Run 9 — Tỷ lệ 2:1 (`Ev = 1/2 Target`) + Bỏ Format (`LDW=2.0, FTW=0.0, EW=1.0`, `1.7B`, `seed=42`)
- **File chạy thẳng:** `wave2_6_runs/Run09_V39_Ratio21_NoFmt_17B_s42.ipynb`
- **Tên Kaggle gợi ý:** `v39-r9-r21-nofmt-17b-s42`
```python
# === Run 9: V3.9 Ratio 2:1 + Drop Format (LDW=2.0, FTW=0.0, EW=1.0, K=1660) — 1.7B, seed=42 ===
LABEL_DECISION_WEIGHT = 2.0
FORMAT_TOKEN_WEIGHT = 0.0
EVIDENCE_LOSS_WEIGHT = 1.0
SEED = 42
SELECTION_SEED = 42
OUTPUT_DIR = "/kaggle/working/best_student_r9_ratio21_nofmt_17b_s42"
```

### Run 10 — Tăng Teacher Evidence (`EVIDENCE_PAIRS = 2800`, 100% High-priority sạch)
- **File chạy thẳng:** `wave2_6_runs/Run10_V39_Ev2800_17B_s42.ipynb`
- **Tên Kaggle gợi ý:** `v39-r10-ev2800-17b-s42`
- **Lưu ý:** File GPT0611 có `2,842` cặp High-priority sạch nên `K = 2,800` lấy trọn trong nhóm High (0 Low-priority, tăng ~1.7× so với 1,660).
```python
# === Run 10: V3.9 More Teacher Evidence (K=2800, 100% High-priority) — 1.7B, seed=42 ===
EVIDENCE_PAIRS = 2800
EVIDENCE_BALANCE = {"max_gap": 1.0, "allow_smaller_quota": True}
SEED = 42
SELECTION_SEED = 42
OUTPUT_DIR = "/kaggle/working/best_student_r10_ev2800_17b_s42"
```

---

## 3. Chi Tiết & Override Dự Phòng — 2 Runs V3.1 New

### Run 11 — V3.1 Rationale New (`1.7B`, `seed=123`)
- **File chạy thẳng:** `wave2_6_runs/Run11_V31New_Rat_17B_s123.ipynb`
- **Tên Kaggle gợi ý:** `v31new-r11-rat-17b-s123`
- **Không cần dán gì thêm** — upload `wave2_6_runs/Run11_V31New_Rat_17B_s123.ipynb`, bật `GPU T4 ×2` + Internet rồi bấm **Run All**.

### Run 12 — V3.1 Rationale New (`1.7B`, `seed=2026`)
- **File chạy thẳng:** `wave2_6_runs/Run12_V31New_Rat_17B_s2026.ipynb`
- **Tên Kaggle gợi ý:** `v31new-r12-rat-17b-s2026`
- *(Đã điền sẵn ở `wave2_6_runs/Run12_V31New_Rat_17B_s2026.ipynb`; chỉ dán 3 dòng dưới vào Cell 2 ngay phía trên dòng `import os` nếu chạy từ bản gốc `SUDO_V3_1_New_Kaggle.ipynb`)*:
```python
# === Run 12: V3.1 Rationale New — 1.7B, seed=2026 ===
SEED = 2026
SELECTION_SEED = 42
OUTPUT_DIR = "/kaggle/working/v31_new_rat_17b_s2026"
```

---

## 4. Các Run Chạy Sau (Wave 3 / Dự phòng trên Kaggle hoặc Colab 1 GPU)

### Wave 3 — Đa seed cho cấu hình V3.9 chốt tốt nhất (`1.7B`, `seed=123` và `seed=2026`)
```python
# === Đa seed V3.9 Best (điền LDW/FTW/EW/K theo bản thắng Wave 2) ===
SEED = 123  # Hoặc 2026
SELECTION_SEED = 42
OUTPUT_DIR = "/kaggle/working/best_student_w3_best_17b_s123"
# Nếu chạy Colab 1 GPU (L4/T4), bỏ comment 2 dòng dưới để giữ nguyên eff_bs=8:
# NUM_GPUS = 1
# TRAIN["gradient_accumulation"] = 8
```

### TODO Wave 3 — Sweep tỷ lệ Target : Evidence = `4:1` (`1.7B`, `seed=42`)
*(Chạy sau khi xem kết quả bộ 3 `6:1 / 2:1 / 1:1` của Run 7 / Run 9 / Run 8 và `K=2,800` của Run 10.)*

```python
# === TODO: Tỷ lệ 4:1 (LDW=3.0, EW=0.75 — bản sạch K=1,660 hoặc kết hợp K=2,800) ===
LABEL_DECISION_WEIGHT = 3.0
FORMAT_TOKEN_WEIGHT = 0.0
EVIDENCE_LOSS_WEIGHT = 0.75
# Chọn 1 trong 2 mức K:
EVIDENCE_PAIRS = 1660  # Hoặc đổi 2800 + EVIDENCE_BALANCE = {"max_gap": 1.0, "allow_smaller_quota": True}
SEED = 42
SELECTION_SEED = 42
OUTPUT_DIR = "/kaggle/working/best_student_w3_ratio41_k1660_17b_s42"
```
