# Wave 22 — Seed 7 (`Run104–114`, 11 Notebooks)

Mở rộng đầy đủ toàn bộ các cấu hình huấn luyện trong bảng kết quả paper (Bảng IV, V, VI + Llama Flat 4-Logit CE) sang **seed mới `7`** (giữ nguyên `SELECTION_SEED = 42`, `pw = 0.9`, `p_w = 0.5`, khớp 1–1 với 3 seed cũ `42, 123, 2026`).

- **Qwen3-1.7B (4 runs):** `Full Model`, `Vocab CE`, `Flat 4-Logit CE`, `w/o Span Localization`.
- **Llama-3.2-1B-Instruct (4 runs):** `Full Model`, `Vocab CE`, `Flat 4-Logit CE`, `w/o Span Localization`.
- **Qwen3-0.6B (3 runs):** `Full Model`, `Vocab CE`, `w/o Span Localization`.
- *Lưu ý:* `Original-order decoding` được tự tính trong từng notebook `Full Model` nên không cần train riêng.

| Notebook | Backbone | Cấu hình | Seed | Dữ liệu Kaggle |
|---|---|---|---:|---|
| [Run104](Run104_V39_Sem1Tok_Loc08_NoFormatNoSwap_PW09_PWeight05_17B_s7.ipynb) | `Qwen3-1.7B` | Full Model (Loc08) | 7 | Gold + teacher |
| [Run105](Run105_V39_Sem1Tok_Loc08VocabCE_NoFormatNoSwap_PW09_PWeight05_17B_s7.ipynb) | `Qwen3-1.7B` | Vocab CE | 7 | Gold + teacher |
| [Run106](Run106_V39_Sem1Tok_Loc08Flat4CE_NoFormatNoSwap_PW09_PWeight05_17B_s7.ipynb) | `Qwen3-1.7B` | Flat 4-Logit CE | 7 | Gold + teacher |
| [Run107](Run107_V39_Sem1Tok_GoldOnlyClean_NoFormatNoSwap_PW09_PWeight05_17B_s7.ipynb) | `Qwen3-1.7B` | w/o Span Localization (Gold-Only Clean) | 7 | Gold |
| [Run108](Run108_V39_Sem1Tok_Loc08_NoFormatNoSwap_PW09_PWeight05_Llama32_1B_s7.ipynb) | `Llama-3.2-1B-Instruct` | Full Model (Loc08) | 7 | Gold + teacher |
| [Run109](Run109_V39_Sem1Tok_Loc08VocabCE_NoFormatNoSwap_PW09_PWeight05_Llama32_1B_s7.ipynb) | `Llama-3.2-1B-Instruct` | Vocab CE | 7 | Gold + teacher |
| [Run110](Run110_V39_Sem1Tok_Loc08Flat4CE_NoFormatNoSwap_PW09_PWeight05_Llama32_1B_s7.ipynb) | `Llama-3.2-1B-Instruct` | Flat 4-Logit CE | 7 | Gold + teacher |
| [Run111](Run111_V39_Sem1Tok_GoldOnlyClean_NoFormatNoSwap_PW09_PWeight05_Llama32_1B_s7.ipynb) | `Llama-3.2-1B-Instruct` | w/o Span Localization (Gold-Only Clean) | 7 | Gold |
| [Run112](Run112_V39_Sem1Tok_Loc08_NoFormatNoSwap_PW09_PWeight05_06B_s7.ipynb) | `Qwen3-0.6B` | Full Model (Loc08) | 7 | Gold + teacher |
| [Run113](Run113_V39_Sem1Tok_Loc08VocabCE_NoFormatNoSwap_PW09_PWeight05_06B_s7.ipynb) | `Qwen3-0.6B` | Vocab CE | 7 | Gold + teacher |
| [Run114](Run114_V39_Sem1Tok_GoldOnlyClean_NoFormatNoSwap_PW09_PWeight05_06B_s7.ipynb) | `Qwen3-0.6B` | w/o Span Localization (Gold-Only Clean) | 7 | Gold |

## Cách chạy trên Kaggle
- Bật **GPU T4×2 + Internet**, bấm **Run All**.
- 8 notebook có `Loc08` gắn cả 2 dataset: `nhphuoc/data-training` và `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` (bản raw).
- 3 notebook `GoldOnlyClean` (`w/o Span Localization`) chỉ cần gắn `nhphuoc/data-training`.
- Mỗi notebook tự chạy DDP với `OUTPUT_DIR` riêng.
