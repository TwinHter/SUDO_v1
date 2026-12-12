# Audit Chi Tiết — `Qwen3-0.6B` 5-Epoch `V3.1` Baseline (`nhphuoc`, Tải 10/12/2026)

- **Nguồn:** `nhphuoc/v3-1-rat-gpt-0-6b-07-12` (`V3.1 Rationale`, `K=1,660`, `w=1.0`, `seed=123`) và `nhphuoc/v3-1-gpt-lf-07-12` (`V3.1 Label-First`, `K=900`, `w=1.0`, `seed=123`).
- **Thiết lập chung:** `Qwen/Qwen3-0.6B`, 4-bit NF4 QLoRA (`r=16, α=32, dropout=0.05`), 5 epochs (`2,075/2,075` updates), Teacher GPT0611 raw (`sha256: 91399d53...`), `0` lỗi parse trên `410` test pairs.

## 1. Bảng kết quả

| Run | Kernel | Seed | `K` / `w` | Best ep | Val F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | `R1 / R2 / SAME` | Runtime (Train + Test) |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **V3.1 Rationale** | `nhphuoc/v3-1-rat-gpt-0-6b-07-12` | 123 | `1,660` / `1.0` | `5.0` | 0.6696 | **0.6627** | 0.3390 | 0.6500 | 0.7166 | 0.6061 | 0.6622 | `0.6809 / 0.6761 / 0.6311` | `174.7` + `7.5` phút |
| **V3.1 Label-First** | `nhphuoc/v3-1-gpt-lf-07-12` | 123 | `900` / `1.0` | `4.0` | 0.6647 | **0.6605** | 0.3244 | 0.6675 | 0.7209 | 0.6220 | 0.6341 | `0.6867 / 0.6928 / 0.6021` | `181.4` + `8.6` phút |

## 2. Audit theo epoch & Đường dẫn curated

- **V3.1 Rationale (`K=1,660`, `s123`):** Val theo epoch: `e1=0.6232`, `e2=0.6495`, `e3=0.6526`, `e4=0.6585`, **`e5=0.6696`** (Exact `0.3571`, selected). High/Low: `1,660 / 0`.
  - Curated: `distillation/results/student/student-qwen3-0.6b-v3.1-rationale-5ep-k1660-w1p0-gpt0611-semantic-2026-12-10-seed123` (`semantic/rationale/adapter`, 58 files / `55.1 MB`).
- **V3.1 Label-First (`K=900`, `s123`):** Val theo epoch: `e1=0.5879`, `e2=0.6407`, `e3=0.6469`, **`e4=0.6647`** (Exact `0.3452`, selected), `e5=0.6633`. High/Low: `900 / 0`.
  - Curated: `distillation/results/student/student-qwen3-0.6b-v3.1-label-first-5ep-k900-w1p0-gpt0611-semantic-2026-12-10-seed123` (`semantic/label_first/adapter`, 58 files / `55.0 MB`).
