# Wave 22 — Seed 7 (`Run104–114`, 11 Notebooks)

> [Khôi phục notebook](../NOTEBOOK_RECOVERY.md) bằng `python3 distillation/experiments/training/best_student/restore_notebook.py all` từ root repo trước khi dùng builder hoặc tải lên Kaggle.

Mở rộng đầy đủ toàn bộ các cấu hình huấn luyện trong bảng kết quả paper (Bảng IV, V, VI + Llama Flat 4-Logit CE) sang **seed mới `7`** (giữ nguyên `SELECTION_SEED = 42`, `pw = 0.9`, `p_w = 0.5`, khớp 1–1 với 3 seed cũ `42, 123, 2026`).

- **Qwen3-1.7B (4 runs):** `Full Model`, `Vocab CE`, `Flat 4-Logit CE`, `w/o Span Localization`.
- **Llama-3.2-1B-Instruct (4 runs):** `Full Model`, `Vocab CE`, `Flat 4-Logit CE`, `w/o Span Localization`.
- **Qwen3-0.6B (3 runs):** `Full Model`, `Vocab CE`, `w/o Span Localization`.
- *Lưu ý:* `Original-order decoding` được tự tính trong từng notebook `Full Model` nên không cần train riêng.

| Notebook | Backbone | Cấu hình | Seed | Dữ liệu Kaggle |
|---|---|---|---:|---|
| Run104 | `Qwen3-1.7B` | Full Model (Loc08) | 7 | Gold + teacher |
| Run105 | `Qwen3-1.7B` | Vocab CE | 7 | Gold + teacher |
| Run106 | `Qwen3-1.7B` | Flat 4-Logit CE | 7 | Gold + teacher |
| Run107 | `Qwen3-1.7B` | w/o Span Localization (Gold-Only Clean) | 7 | Gold |
| Run108 | `Llama-3.2-1B-Instruct` | Full Model (Loc08) | 7 | Gold + teacher |
| Run109 | `Llama-3.2-1B-Instruct` | Vocab CE | 7 | Gold + teacher |
| Run110 | `Llama-3.2-1B-Instruct` | Flat 4-Logit CE | 7 | Gold + teacher |
| Run111 | `Llama-3.2-1B-Instruct` | w/o Span Localization (Gold-Only Clean) | 7 | Gold |
| Run112 | `Qwen3-0.6B` | Full Model (Loc08) | 7 | Gold + teacher |
| Run113 | `Qwen3-0.6B` | Vocab CE | 7 | Gold + teacher |
| Run114 | `Qwen3-0.6B` | w/o Span Localization (Gold-Only Clean) | 7 | Gold |

## Cách chạy trên Kaggle
- Bật **GPU T4×2 + Internet**, bấm **Run All**.
- 8 notebook có `Loc08` gắn cả 2 dataset: `nhphuoc/data-training` và `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` (bản raw).
- 3 notebook `GoldOnlyClean` (`w/o Span Localization`) chỉ cần gắn `nhphuoc/data-training`.
- Mỗi notebook tự chạy DDP với `OUTPUT_DIR` riêng.
