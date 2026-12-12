# Audit Chi Tiết — `Qwen3-0.6B` 5-Epoch `V3.9` Anti-Dilution + Sym-TTA (Tải 08/12/2026)

- **Kernel nguồn:** `nguynnguynhung/v3-9-gpt-0-6b-07-12` (3 phiên bản: `v5/sv379459252`, `v7/sv379459589`, `v9/sv379620552`)
- **Cấu hình chung:** `Qwen/Qwen3-0.6B` (NF4 4-bit QLoRA `r=16, α=32, dropout=0.05`, 2×T4 DDP, eff. batch `8`, `5` epochs = `2,075` updates, `warmup=0.06`, `wd=0.02`, `K=1,660` frozen GPT0611 raw, `EW=0.5`, `LDW=3.0`, `FTW=0.05`, `DECISION_LOSS={presence_pos_weight:0.90, same_margin_weight:0.15, same_tau:1.0}`, `LS=0.0`, `λ_loc=0.0`, đánh giá bằng exact FP16 merged weights + Sym-TTA).
- **Trạng thái:** **3/3 hoàn tất (`complete`)**, `2,071/2,075` updates (`4` skipped ở Epoch 1), `0` invalid predictions trên Test (`410` pairs / `1,640` slots), peak GPU `~1.62–1.79 GB`, train `~128–135` phút, test `~2.7–2.8` phút.

## 1. Bảng tổng hợp 3 run

| Ver / `sv` | `lr` | Seed | Selected | Val F1 (Sym-TTA) | Test Macro F1 (Sym-TTA) | Test Orig | Exact | App | Aro | Pal | Tas | `R1 / R2 / SAME` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v9 / 379620552` | `3e-4` | 123 | **`epoch_5.0`** | 0.6885 | **0.6926** *(Kỷ lục 0.6B)* | 0.6865 | **0.3707** | **0.7096** | **0.7435** | **0.6683** | 0.6602 | `0.7141 / 0.7040 / 0.6597` |
| `v5 / 379459252` | `2e-4` | 42 | **`epoch_4.0`** | **0.6905** | **0.6727** | 0.6692 | 0.3537 | 0.6729 | 0.7151 | 0.6177 | **0.6703** | `0.6754 / 0.7042 / 0.6385` |
| `v7 / 379459589` | `3e-4` | 42 | **`exact_fp16_soup`** | 0.6863 | 0.6665 | 0.6722 | 0.3000 | 0.6594 | 0.7075 | 0.6163 | 0.6686 | `0.6894 / 0.6733 / 0.6366` |

## 2. Chi tiết Validation candidates (`420` pairs, `Sym-TTA / orig / Exact`)

- **`sv379459252` (`lr=2e-4, seed=42`):**
  - `epoch_4.0`: **`0.6905`** (`0.6784`, Exact `0.3905`) → **selected**
  - `epoch_4.5`: `0.6748` (`0.6679`, Exact `0.3595`)
  - `epoch_5.0`: `0.6828` (`0.6682`, Exact `0.3786`)
  - `exact_fp16_soup`: `0.6859` (`0.6728`, Exact `0.3810`)
- **`sv379459589` (`lr=3e-4, seed=42`):**
  - `epoch_4.0`: `0.6795` (`0.6728`, Exact `0.3548`)
  - `epoch_4.5`: `0.6746` (`0.6721`, Exact `0.3643`)
  - `epoch_5.0`: `0.6844` (`0.6685`, Exact `0.3714`)
  - `exact_fp16_soup`: **`0.6863`** (`0.6727`, Exact `0.3643`) → **selected**
- **`sv379620552` (`lr=3e-4, seed=123`):**
  - `epoch_4.0`: `0.6802` (`0.6885`, Exact `0.3643`)
  - `epoch_4.5`: `0.6801` (`0.6870`, Exact `0.3524`)
  - `epoch_5.0`: **`0.6885`** (`0.6840`, Exact `0.3667`) → **selected**
  - `exact_fp16_soup`: `0.6871` (`0.6874`, Exact `0.3595`)

## 3. Nhận xét nhanh

- **`Qwen3-0.6B` `V3.9` Anti-Dilution + Sym-TTA vượt rất xa `0.6B V3.7 Loc4ch`:** trung bình 3 run đạt **`0.6773`** (so với `0.6480` của 4 run `0.6B V3.7`, **`+2.93 pts`**); đỉnh **`0.6926`** (`sv379620552`) lập **kỷ lục mới cho `0.6B`** (vượt mốc cũ `0.6839` gần `+0.9 pts`, ngang `1.7B V3.3/V3.1`).
- **Độ biến thiên theo seed ở `lr=3e-4` khá lớn** (`0.6665` vs `0.6926`, lệch `2.61 pts`), và ở `v7/sv379459589` `Sym-TTA` giảm nhẹ `-0.57 pts` so với `orig` (`0.6722`). Lưu ý còn bản `v10` (`sv379622016`, `lr=2e-4, seed=123`) trên cùng kernel nếu muốn hoàn thiện đủ cặp 2×2.

## 4. Đường dẫn lưu trữ curated (`distillation/results/student/`)

- `student-qwen3-0.6b-v3.9-antidilution-5ep-lr3e4-gpt0611-semantic-2026-12-08-seed123-sv379620552` (`checkpoints/epoch_5.0`, 44 files / 70.4 MiB)
- `student-qwen3-0.6b-v3.9-antidilution-5ep-lr2e4-gpt0611-semantic-2026-12-08-seed42-sv379459252` (`checkpoints/epoch_4.0`, 44 files / 70.4 MiB)
- `student-qwen3-0.6b-v3.9-antidilution-5ep-lr3e4-gpt0611-semantic-2026-12-08-seed42-sv379459589` (`checkpoints/epoch_4.0, 4.5, 5.0` cho exact FP16 soup, 66 files / 177.8 MiB)
