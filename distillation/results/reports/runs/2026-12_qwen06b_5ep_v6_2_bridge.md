# Audit Chi Tiết — `Qwen3-0.6B` 5-Epoch `V6.2` Bridge `512×0.10` + Swap/Soup (Tải 08/12/2026)

- **Kernel nguồn:** `nguyentwinhter/v6-2-gpt-0-6b-07-12` (đủ 4 phiên bản 2×2: `v4/sv379457197`, `v5/sv379638634`, `v2/sv379454405`, `v10/sv379663214`).
- **Cấu hình chung:** `Qwen/Qwen3-0.6B` (NF4 4-bit QLoRA `r=16, α=32, dropout=0.05`, 2×T4 DDP, eff. batch `8`, `5` epochs = `2,075` updates, `warmup=0.05`, `K=1,660` frozen GPT0611 K5-gated, `EW=1.0`, `BRIDGE={pairs:512, task_scale:0.10, seed:42}`, `λ_loc=0.0`, `SWAP_AUGMENTATION=True`, `LABEL_SMOOTHING=0.0`, `LORA_SOUP=True` gộp `e4.0/e4.5/e5.0`).
- **Trạng thái:** **4/4 hoàn tất (`complete`)**, `2,075/2,075` updates (`0` skip), `0` invalid predictions trên Test (`410` pairs / `1,640` slots), peak GPU `0.877 GB`, train `~275–312` phút, test `~7.2–8.2` phút.

## 1. Bảng tổng hợp 4 run (`lr ∈ {2e-4, 3e-4}` × `seed ∈ {42, 123}`)

| Ver / `sv` | `lr` | Seed | Best ckpt | Val Trajectory (`e1→e5 / soup`) | Best Val F1 | Test Macro F1 | Micro F1 | Exact | App | Aro | Pal | Tas | `R1 / R2 / SAME` |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v10 / 379663214` | `3e-4` | 123 | **`soup` (`e4/4.5/5`)** | `0.5929 → 0.6470 → 0.6343 → 0.6762 → 0.6751 / 0.6787` | **0.6787** | **0.6769** | **0.6701** | 0.3561 | 0.6622 | 0.7062 | 0.6256 | **0.6922** | `0.7006 / 0.6988 / 0.6311` |
| `v4 / 379457197` | `2e-4` | 42 | **`soup` (`e4/4.5/5`)** | `0.6208 → 0.6397 → 0.6580 → 0.6510 → 0.6697 / 0.6727` | 0.6727 | **0.6744** | 0.6694 | **0.3585** | 0.6805 | **0.7079** | **0.6300** | 0.6684 | `0.6848 / 0.6958 / 0.6425` |
| `v5 / 379638634` | `2e-4` | 123 | **`soup` (`e4/4.5/5`)** | `0.5989 → 0.6370 → 0.6541 → 0.6755 → 0.6614 / 0.6781` | 0.6781 | 0.6624 | 0.6561 | 0.3390 | 0.6689 | 0.6883 | 0.5949 | 0.6730 | `0.6881 / 0.6886 / 0.6105` |
| `v2 / 379454405` | `3e-4` | 42 | **`soup` (`e4/4.5/5`)** | `0.6199 → 0.6175 → 0.6501 → 0.6572 → 0.6609 / 0.6643` | 0.6643 | 0.6609 | 0.6558 | 0.3268 | **0.6970** | 0.6808 | 0.5978 | 0.6495 | `0.6898 / 0.6711 / 0.6218` |

## 2. Nhận xét nhanh

- **LoRA Soup (`e4.0/e4.5/e5.0`) thắng 4/4 trên Validation** (luôn vượt mọi epoch đơn lẻ `+0.25–0.34 pts`).
- Trung bình cả 4 run `0.6B V6.2 Bridge` đạt **`0.6687 ± 0.0071`** (đỉnh **`0.6769`**) — vượt rõ `0.6B V3.7 Loc4ch` (`0.6480`, `+2.07 pts`):
  - `lr=2e-4` (2 seeds): **`0.6684 ± 0.0060`** (`0.6744`, `0.6624`)
  - `lr=3e-4` (2 seeds): **`0.6689 ± 0.0080`** (`0.6609`, `0.6769`)

## 3. Đường dẫn lưu trữ curated (`distillation/results/student/`)

- `student-qwen3-0.6b-v6.2-bridge512-s01-5ep-lr3e4-gpt0611-k5gated-2026-12-08-seed123-sv379663214` (`checkpoint-best-soup`, 77 files / 77.4 MiB)
- `student-qwen3-0.6b-v6.2-bridge512-s01-5ep-lr2e4-gpt0611-k5gated-2026-12-08-seed42-sv379457197` (`checkpoint-best-soup`, 77 files / 77.4 MiB)
- `student-qwen3-0.6b-v6.2-bridge512-s01-5ep-lr2e4-gpt0611-k5gated-2026-12-08-seed123-sv379638634` (`checkpoint-best-soup`, 77 files / 77.4 MiB)
- `student-qwen3-0.6b-v6.2-bridge512-s01-5ep-lr3e4-gpt0611-k5gated-2026-12-08-seed42-sv379454405` (`checkpoint-best-soup`, 77 files / 77.4 MiB)
