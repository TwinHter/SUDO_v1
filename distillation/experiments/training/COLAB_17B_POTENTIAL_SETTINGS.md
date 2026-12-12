# Bộ Hyperparameters Tiềm Năng — 5 Notebook Google Colab (`Qwen/Qwen3-1.7B`, 1 GPU)

> **Tóm tắt nhanh:** 10 cấu hình tiềm năng = **4 cấu hình Baseline** (`1A/1B` V3.1 Rationale + `2A/2B` V3.1 Label-First) + **6 cấu hình Adaptation** (`3A/3B` V6.2 Bridge + `4A/4B` V3.7/V3.3 Localization + `5A/5B` V3.9 Anti-Dilution).
>
> **Cách chạy trên Google Colab (4 bước):**
> 1. Mở link Colab bên dưới → **Runtime → Change runtime type** → chọn **L4 GPU** *(BF16 native, nhanh)* hoặc **T4 GPU** *(tắt High-RAM)*.
> 2. Trong **Cell 2 (Settings)**, dán đoạn code của cấu hình **A** hoặc **B** **ngay phía trên dòng `# === Google Colab: Mount Drive`** (mỗi cấu hình có `OUTPUT_DIR` riêng trên `MyDrive/SUDO/colab_runs/`, không đè lên nhau).
> 3. *(Tuỳ chọn tăng tốc trên L4)* Có thể thêm `TRAIN["batch_size"] = 2` hoặc `4` và `EVAL["batch_size"] = 4` (tất cả 5 notebook đều chấp nhận `batch_size >= 1` tự do, không assert lỗi chia hết; nên chỉnh `TRAIN["gradient_accumulation"]` sao cho `batch_size × gradient_accumulation = 8` nếu muốn giữ cùng effective batch).
> 4. Bấm **Run All** → đồng ý cấp quyền Mount Google Drive (lần đầu) → 2 Kaggle dataset public tự tải qua `kagglehub`, output/metrics/adapter tự lưu về Drive.

---

## 1. Baseline 1 — `V3.1 Rationale` (`GPT0611 raw`)
- **Colab URL:** https://colab.research.google.com/drive/1pRHln4Um8Lhrj5EMG9P-SvS0KQYYVr6H
- **Mốc đã có (`1.7B`):** `K=1660, w=1.0, 3ep, lr=2e-4` → Val `0.6975` / Test `0.6931`.

### 1A — Mượt hóa lịch học (`4 epochs`, `lr=1.5e-4`, giữ `K=1660, w=1.0`)
```python
OUTPUT_DIR = "/content/drive/MyDrive/SUDO/colab_runs/v3_1_rationale_17b_k1660_w1_4ep_lr15e5"
EVIDENCE_PAIRS = 1660
EVIDENCE_LOSS_WEIGHT = 1.0
TRAIN["epochs"] = {"rationale": 4}
TRAIN["learning_rate"] = 1.5e-4
```

### 1B — Giảm áp lực evidence (`w=0.5`, `3 epochs`, `lr=2e-4`, `K=1660`)
```python
OUTPUT_DIR = "/content/drive/MyDrive/SUDO/colab_runs/v3_1_rationale_17b_k1660_w05_3ep_lr2e4"
EVIDENCE_PAIRS = 1660
EVIDENCE_LOSS_WEIGHT = 0.5
TRAIN["epochs"] = {"rationale": 3}
TRAIN["learning_rate"] = 2e-4
```

---

## 2. Baseline 2 — `V3.1 Label-First` (`GPT0611 raw`)
- **Colab URL:** https://colab.research.google.com/drive/1otFqNikb0bbdn1qVchk6SQxsuPjtKXmM
- **Mốc đã có (`1.7B`):** `K=900, w=1.0, 3ep, lr=2e-4` → Val `0.6889` / Test `0.6965`.

### 2A — Giữ `K=900` đỉnh cũ, giảm `w=0.5` chống loãng nhãn (`3 epochs`, `lr=2e-4`)
```python
OUTPUT_DIR = "/content/drive/MyDrive/SUDO/colab_runs/v3_1_labelfirst_17b_k900_w05_3ep_lr2e4"
EVIDENCE_PAIRS = 900
EVIDENCE_LOSS_WEIGHT = 0.5
TRAIN["epochs"] = {"label_first": 3}
TRAIN["learning_rate"] = 2e-4
```

### 2B — Mở rộng `K=1660` + `w=0.5` + `4 epochs`, `lr=1.5e-4`
```python
OUTPUT_DIR = "/content/drive/MyDrive/SUDO/colab_runs/v3_1_labelfirst_17b_k1660_w05_4ep_lr15e5"
EVIDENCE_PAIRS = 1660
EVIDENCE_LOSS_WEIGHT = 0.5
TRAIN["epochs"] = {"label_first": 4}
TRAIN["learning_rate"] = 1.5e-4
```

---

## 3. Bridge — `V6.2` (`GPT0611 K5-gated`)
- **Colab URL:** https://colab.research.google.com/drive/1apxXOLB-a42IJcFctZlqwgF2WLs4_mSH
- **Mốc đã có (`1.7B`):** `Bridge 512×0.1, EW=1.0, 4ep` → Test `0.6957`; `Bridge 1024×0.2, EW=0.35, r=32` → Val `0.6996` / Test `0.6906`.

### 3A — `Bridge 512×0.10` + giảm `EW=0.5` + `4 epochs`, `lr=1.5e-4`, Swap/Soup ON (`LS=0.0`)
```python
OUTPUT_DIR = "/content/drive/MyDrive/SUDO/colab_runs/v6_2_bridge512_s01_ew05_4ep_lr15e5"
EVIDENCE_LOSS_WEIGHT = 0.5
TRAIN["epochs"] = {"rationale": 4}
TRAIN["learning_rate"] = 1.5e-4
TRAIN["warmup_ratio"] = 0.05
BRIDGE = {"pairs": 512, "task_scale": 0.10, "seed": 42}
LOCALIZATION = {"projection_dim": 128, "lambda_loc": 0.0, "rho": 0.1}
SWAP_AUGMENTATION = True
LABEL_SMOOTHING = 0.0
LORA_SOUP = True
```

### 3B — `Bridge 768×0.10` + nhẹ 4-ch Loc (`λ_loc=0.05`) + `EW=0.5`, `4 epochs`, `lr=1.5e-4`
```python
OUTPUT_DIR = "/content/drive/MyDrive/SUDO/colab_runs/v6_2_bridge768_s01_loc005_ew05_4ep_lr15e5"
EVIDENCE_LOSS_WEIGHT = 0.5
TRAIN["epochs"] = {"rationale": 4}
TRAIN["learning_rate"] = 1.5e-4
TRAIN["warmup_ratio"] = 0.05
BRIDGE = {"pairs": 768, "task_scale": 0.10, "seed": 42}
LOCALIZATION = {"projection_dim": 128, "lambda_loc": 0.05, "rho": 0.1}
SWAP_AUGMENTATION = True
LABEL_SMOOTHING = 0.0
LORA_SOUP = True
```

---

## 4. Token Localization 4-channel — `V3.7 / V3.3` (`GPT0611 K5-gated`)
- **Colab URL:** https://colab.research.google.com/drive/1avjMcc8Gqyd-9WTXY86vHDGCBRPyReUs
- **Mốc đã có (`1.7B`):** `V3.3 Run D` (`λ=0.1, EW=1.0, Swap/Soup OFF`) → Val `0.6890` / Test `0.6929`; `V3.7` (`4ep, LS=0.05, Swap/Soup ON`) → Val `0.6955` / Test `0.6883`.

### 4A — Khắc phục `V3.7`: tắt `LABEL_SMOOTHING=0.0` + `EW=0.5`, `4 epochs`, `lr=1.5e-4`, Swap/Soup ON
```python
OUTPUT_DIR = "/content/drive/MyDrive/SUDO/colab_runs/v3_7_loc01_ew05_ls0_4ep_lr15e5_swapsoup"
EVIDENCE_LOSS_WEIGHT = 0.5
TRAIN["epochs"] = {"rationale": 4}
TRAIN["learning_rate"] = 1.5e-4
TRAIN["warmup_ratio"] = 0.05
LOCALIZATION = {"projection_dim": 128, "lambda_loc": 0.10, "rho": 0.1}
SWAP_AUGMENTATION = True
LABEL_SMOOTHING = 0.0
LORA_SOUP = True
```

### 4B — Bản 4-ch thuần (Swap/Soup OFF): tăng nhẹ `λ_loc=0.15` + hạ `EW=0.5`, `3 epochs`, `lr=2e-4`
```python
OUTPUT_DIR = "/content/drive/MyDrive/SUDO/colab_runs/v3_3_loc015_ew05_3ep_lr2e4_pure"
EVIDENCE_LOSS_WEIGHT = 0.5
TRAIN["epochs"] = {"rationale": 3}
TRAIN["learning_rate"] = 2e-4
TRAIN["warmup_ratio"] = 0.05
LOCALIZATION = {"projection_dim": 128, "lambda_loc": 0.15, "rho": 0.1}
SWAP_AUGMENTATION = False
LABEL_SMOOTHING = 0.0
LORA_SOUP = False
```

---

## 5. Sym-TTA + Anti-Dilution — `V3.9` (`GPT0611 raw`)
- **Colab URL:** https://colab.research.google.com/drive/1Kd4kTWULdMzoA52x5z-vyXCZsjkI-2Dj
- **Mốc đã có (`1.7B`):** Đỉnh **`0.6995`** (`LDW=3.0, EW=0.5, m=0.15, pw=0.90, lr=2e-4, 3ep`); bản `lr=1.5e-4, pw=0.92` → **`0.6977`**.

### 5A — Ghép đỉnh `0.6995` + `4 epochs`, `lr=1.5e-4` *(FP16 Soup gộp `e3.0 / e3.5 / e4.0`)*
```python
OUTPUT_DIR = "/content/drive/MyDrive/SUDO/colab_runs/v3_9_antidilution_17b_ldw3_ew05_4ep_lr15e5"
EVIDENCE_LOSS_WEIGHT = 0.5
LABEL_DECISION_WEIGHT = 3.0
FORMAT_TOKEN_WEIGHT = 0.05
DECISION_LOSS = {
    "presence_pos_weight": 0.90,
    "active_targets": [[0.94, 0.01, 0.05], [0.01, 0.94, 0.05], [0.03, 0.03, 0.94]],
    "same_margin_weight": 0.15,
    "same_tau": 1.0,
}
TRAIN["epochs"] = {"rationale": 4}
TRAIN["learning_rate"] = 1.5e-4
TRAIN["warmup_ratio"] = 0.06
```

### 5B — Đánh mạnh vào ranh giới `SAME`: nới `same_margin_weight=0.20, same_tau=1.2` + `LDW=2.5, EW=0.65`, `3 epochs`, `lr=2e-4`
```python
OUTPUT_DIR = "/content/drive/MyDrive/SUDO/colab_runs/v3_9_antidilution_17b_ldw25_ew065_m020_tau12_3ep"
EVIDENCE_LOSS_WEIGHT = 0.65
LABEL_DECISION_WEIGHT = 2.5
FORMAT_TOKEN_WEIGHT = 0.05
DECISION_LOSS = {
    "presence_pos_weight": 0.90,
    "active_targets": [[0.94, 0.01, 0.05], [0.01, 0.94, 0.05], [0.03, 0.03, 0.94]],
    "same_margin_weight": 0.20,
    "same_tau": 1.2,
}
TRAIN["epochs"] = {"rationale": 3}
TRAIN["learning_rate"] = 2e-4
TRAIN["warmup_ratio"] = 0.06
```

---

*(Mẹo nếu cần chạy thêm **seed mới** cho cấu hình thắng nhất để báo cáo paper `mean ± std`: chỉ cần đổi `SEED = 123` [và `SELECTION_SEED = 123` ở V3.1/V6.2/V3.7] + thêm hậu tố `_seed123` vào `OUTPUT_DIR`.)*
