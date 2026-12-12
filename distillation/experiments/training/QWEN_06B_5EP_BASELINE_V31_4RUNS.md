# 4 Bộ Hyperparameters Baseline Mở Rộng — `Qwen/Qwen3-0.6B` (5 Epochs, `V3.1`)

> **Cấu hình Kaggle chung cho cả 4 run:**
> - **Accelerator:** `GPU T4 ×2` | **Internet:** `ON`
> - **Datasets attach:**
>   - `nhphuoc/data-training`
>   - `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` *(bản **raw**)*
> - **Giữ nguyên:** `NUM_GPUS = 2`, `QUANT_4BIT = True`, `batch_size = 1`, `gradient_accumulation = 4` (eff. batch = `8`), `lora_r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05`, `learning_rate = 2e-4`, `SEED = 42`.
> - **Ý tưởng thiết kế:** Ghép với 2 baseline đã điền sẵn (`B0a: Rationale K=1660, w=1.0` và `B0b: Label-First K=900, w=1.0`), 4 run dưới đây hạ trọng số evidence **`EVIDENCE_LOSS_WEIGHT = 0.5`** trên trọn lưới **`2 × 2` (`Rationale / Label-First` × `K=900 / K=1660`)** — phù hợp với `0.6B` dung lượng nhỏ và tách sạch tác động của trọng số `w` (`1.0` vs `0.5`) và quota `K` (`900` vs `1660`).
> - **Cách dùng:** Dán khối Python tương ứng vào **cuối Cell 2 (ngay trước dòng `remember_worker_cell('settings')`)** của notebook `V3.1` tương ứng rồi bấm **Run All**.

---

## Tóm tắt nhanh 4 cấu hình mới

| # | Notebook | `EVIDENCE_PAIRS` (`K`) | `EVIDENCE_LOSS_WEIGHT` (`w`) | `epochs` key | So sánh trực tiếp |
|---:|---|---:|---:|---|---|
| **BL-1** | `SUDO_Student_Rationale_V3_1.ipynb` | **`900`** | **`0.5`** | `{"rationale": 5}` | Rationale gọn `K=900`, giảm áp lực evidence |
| **BL-2** | `SUDO_Student_Rationale_V3_1.ipynb` | **`1660`** | **`0.5`** | `{"rationale": 5}` | So 1 biến `w=1.0 → 0.5` với `B0a` (`K=1660`) |
| **BL-3** | `SUDO_Student_LabelFirst_V3_1.ipynb` | **`900`** | **`0.5`** | `{"label_first": 5}` | So 1 biến `w=1.0 → 0.5` với `B0b` (`K=900`) |
| **BL-4** | `SUDO_Student_LabelFirst_V3_1.ipynb` | **`1660`** | **`0.5`** | `{"label_first": 5}` | Đồng bộ `K=1660` cho Label-First + `w=0.5` |

---

## BL-1 — `V3.1 Rationale` (`K=900`, `w=0.5`)
- **Notebook:** `distillation/experiments/training/student_v3/SUDO_Student_Rationale_V3_1.ipynb`

```python
STUDENT_MODEL = "Qwen/Qwen3-0.6B"
OUTPUT_DIR = "/kaggle/working/rat_v31_gpt0611_s06_5ep_k900_w05"
EVIDENCE_PAIRS = 900
EVIDENCE_LOSS_WEIGHT = 0.5
TRAIN.update({
    "epochs": {"rationale": 5},
    "learning_rate": 2e-4,
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "weight_decay": 0.01,
})
SEED = 42
SELECTION_SEED = 42
```

---

## BL-2 — `V3.1 Rationale` (`K=1660`, `w=0.5`)
- **Notebook:** `distillation/experiments/training/student_v3/SUDO_Student_Rationale_V3_1.ipynb`

```python
STUDENT_MODEL = "Qwen/Qwen3-0.6B"
OUTPUT_DIR = "/kaggle/working/rat_v31_gpt0611_s06_5ep_k1660_w05"
EVIDENCE_PAIRS = 1660
EVIDENCE_LOSS_WEIGHT = 0.5
TRAIN.update({
    "epochs": {"rationale": 5},
    "learning_rate": 2e-4,
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "weight_decay": 0.01,
})
SEED = 42
SELECTION_SEED = 42
```

---

## BL-3 — `V3.1 Label-First` (`K=900`, `w=0.5`)
- **Notebook:** `distillation/experiments/training/student_v3/SUDO_Student_LabelFirst_V3_1.ipynb`

```python
STUDENT_MODEL = "Qwen/Qwen3-0.6B"
OUTPUT_DIR = "/kaggle/working/lf_v31_gpt0611_s06_5ep_k900_w05"
EVIDENCE_PAIRS = 900
EVIDENCE_LOSS_WEIGHT = 0.5
TRAIN.update({
    "epochs": {"label_first": 5},
    "learning_rate": 2e-4,
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "weight_decay": 0.01,
})
SEED = 42
SELECTION_SEED = 42
```

---

## BL-4 — `V3.1 Label-First` (`K=1660`, `w=0.5`)
- **Notebook:** `distillation/experiments/training/student_v3/SUDO_Student_LabelFirst_V3_1.ipynb`

```python
STUDENT_MODEL = "Qwen/Qwen3-0.6B"
OUTPUT_DIR = "/kaggle/working/lf_v31_gpt0611_s06_5ep_k1660_w05"
EVIDENCE_PAIRS = 1660
EVIDENCE_LOSS_WEIGHT = 0.5
TRAIN.update({
    "epochs": {"label_first": 5},
    "learning_rate": 2e-4,
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "weight_decay": 0.01,
})
SEED = 42
SELECTION_SEED = 42
```

---

*(Ghi chú: cả 2 notebook `V3.1` đều đã xác minh không có guard chặn `K=900/1660`, `w=0.5`, `Qwen3-0.6B` hay `5 epochs`. Nếu muốn thử thêm 1 biến thể `w=0.4` hoặc `SEED=123`, chỉ cần sửa đúng số tương ứng và đổi hậu tố `OUTPUT_DIR`.)*
