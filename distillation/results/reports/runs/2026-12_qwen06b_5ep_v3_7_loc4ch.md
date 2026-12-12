# Audit Chi Tiết — `Qwen3-0.6B` 5-Epoch `V3.7/V3.3` 4-ch Token Localization (Tải 08/12/2026)

- **Kernel nguồn:** `twinhter/v3-7-gpt-0-6b-07-12` (4 phiên bản: `sv379457530`, `sv379457951`, `sv379623787`, `sv379624270`)
- **Cấu hình chung:** `Qwen/Qwen3-0.6B` (NF4 4-bit QLoRA `r=16, α=32, dropout=0.05`, 2×T4 DDP, eff. batch `8`, `5` epochs = `2,075` updates, `warmup=0.05`, `K=1,660` frozen GPT0611 K5-gated, `EW=1.0`, 4-channel Token Localization `λ_loc=0.1, ρ=0.1, dim=128`, `GOLD_K5_MENTION_GATING=True`, **ablation thuần:** `SWAP_AUGMENTATION=False`, `LABEL_SMOOTHING=0.0`, `LORA_SOUP=False`).
- **Trạng thái:** **4/4 hoàn tất (`complete`)**, `0` invalid prediction trên Test (`410` pairs / `1,640` slots), đã lọc giữ duy nhất best-epoch checkpoint (`checkpoint-best-e<N>/`) theo Val Macro-Class F1.

## 1. Bảng tổng hợp 4 run (`lr ∈ {2e-4, 3e-4}` × `seed ∈ {42, 123}`)

| `scriptVersionId` | `lr` | Seed | Best ep | Val Trajectory (`e1→e5`) | Best Val F1 | Test Macro F1 | Micro F1 | Exact | App | Aro | Pal | Tas | `R1 / R2 / SAME` | Train / Test time | Peak GPU |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `379457530` | `2e-4` | 42 | **4** | `0.5602 → 0.6354 → 0.6512 → 0.6585 → 0.6518` | 0.6585 | **0.6542** | 0.6493 | **0.3634** | 0.6409 | 0.6879 | **0.6173** | **0.6609** | `0.6677 / 0.6788 / 0.6161` | 190.3m / 462.9s | 0.877 GB |
| `379624270` | `2e-4` | 123 | **5** | `0.5931 → 0.6002 → 0.5978 → 0.6415 → 0.6431` | 0.6431 | **0.6512** | 0.6460 | 0.3415 | 0.6414 | **0.7220** | 0.5953 | 0.6429 | `0.6687 / 0.6679 / 0.6170` | 189.1m / 466.3s | 0.878 GB |
| `379457951` | `3e-4` | 42 | **4** | `0.5917 → 0.6444 → 0.6424 → 0.6616 → 0.6551` | 0.6616 | 0.6456 | 0.6411 | 0.3341 | **0.6629** | 0.6914 | 0.5480 | 0.6513 | `0.6637 / 0.6655 / 0.6075` | 178.0m / 432.3s | 0.877 GB |
| `379623787` | `3e-4` | 123 | **3** | `0.5873 → 0.6133 → 0.6626 → 0.6583 → 0.6611` | **0.6626** | 0.6410 | 0.6371 | 0.3268 | 0.6453 | 0.6886 | 0.5941 | 0.6278 | `0.6705 / 0.6897 / 0.5628` | 195.1m / 481.8s | 0.878 GB |

## 2. Nhận xét nhanh (2-seed)

- **`lr=2e-4` thắng rõ ràng và ổn định hơn `lr=3e-4` trên Test:**
  - `lr=2e-4`: Test Macro F1 = **`0.6527 ± 0.0015`** (`0.6542`, `0.6512`), `SAME` giữ ổn định (`0.6161` / `0.6170`), `Exact` cao hơn (`0.3634` / `0.3415`).
  - `lr=3e-4`: Test Macro F1 = **`0.6433 ± 0.0023`** (`0.6456`, `0.6410`) — dù Val đạt cao hơn (`0.6616–0.6626`), Test tụt `-0.94 pts` so với `lr=2e-4` do overfit Val (seed 42 tụt mạnh `palate=0.5480`, seed 123 sập `SAME=0.5628`).
- **Tối ưu hóa:** `sv379457530` có `1/2075` skipped scaler update; 3 run còn lại `2075/2075` (`0` skip).

## 3. Đường dẫn lưu trữ curated (`distillation/results/student/`)

- `student-qwen3-0.6b-v3.7-loc4ch-5ep-lr2e4-gpt0611-k5gated-2026-12-08-seed42-sv379457530` (`checkpoint-best-e4`, 70 files / 77.2 MiB)
- `student-qwen3-0.6b-v3.7-loc4ch-5ep-lr3e4-gpt0611-k5gated-2026-12-08-seed42-sv379457951` (`checkpoint-best-e4`, 70 files / 77.2 MiB)
- `student-qwen3-0.6b-v3.7-loc4ch-5ep-lr3e4-gpt0611-k5gated-2026-12-08-seed123-sv379623787` (`checkpoint-best-e3`, 70 files / 77.1 MiB)
- `student-qwen3-0.6b-v3.7-loc4ch-5ep-lr2e4-gpt0611-k5gated-2026-12-08-seed123-sv379624270` (`checkpoint-best-e5`, 70 files / 77.2 MiB)
