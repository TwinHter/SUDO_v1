# Wave 24 — Qwen3-0.6B Flat 4-Logit CE (`Run126–130`, 5 Notebooks)

Hoàn thiện **ô duy nhất còn trống** trong Bảng VI và Phụ lục C (`Qwen/Qwen3-0.6B`, rev `c1899de289a04d12100db370d81485cdf75e47ca`, `DECISION_LOSS_MODE = '4logit_flat'`, tương đương `w_pres = w_+ = 1`) trên đủ **5 seeds** (`42, 123, 2026, 7, 999`), sao chép 1–1 từ notebook Main cùng seed (`Run74, 75, 76, 112, 123`).

Giữ nguyên prompt, nhãn đơn token, `K=1660` (`SELECTION_SEED=42`), `λ_loc=0.8`, `LDW=3.0`, `EW=FTW=0.0`, TrainSwap OFF, Sym-TTA ON. Chạy xong 5 run này đạt tròn **60/60 runs huấn luyện** đối xứng cả 3 mô hình nền × 4 cấu hình huấn luyện × 5 seeds (dòng thứ 5 `Original-order decoding` được tự tính trong `Full Model`).

| Notebook | Backbone | Cấu hình | Seed | Main cùng seed | Dữ liệu Kaggle |
|---|---|---|---:|---|---|
| [Run126](Run126_V39_Sem1Tok_Loc08Flat4CE_NoFormatNoSwap_PW09_PWeight05_06B_s42.ipynb) | `Qwen3-0.6B` | Flat 4-Logit CE | 42 | Run74 | Gold + teacher |
| [Run127](Run127_V39_Sem1Tok_Loc08Flat4CE_NoFormatNoSwap_PW09_PWeight05_06B_s123.ipynb) | `Qwen3-0.6B` | Flat 4-Logit CE | 123 | Run75 | Gold + teacher |
| [Run128](Run128_V39_Sem1Tok_Loc08Flat4CE_NoFormatNoSwap_PW09_PWeight05_06B_s2026.ipynb) | `Qwen3-0.6B` | Flat 4-Logit CE | 2026 | Run76 | Gold + teacher |
| [Run129](Run129_V39_Sem1Tok_Loc08Flat4CE_NoFormatNoSwap_PW09_PWeight05_06B_s7.ipynb) | `Qwen3-0.6B` | Flat 4-Logit CE | 7 | Run112 | Gold + teacher |
| [Run130](Run130_V39_Sem1Tok_Loc08Flat4CE_NoFormatNoSwap_PW09_PWeight05_06B_s999.ipynb) | `Qwen3-0.6B` | Flat 4-Logit CE | 999 | Run123 | Gold + teacher |

## Cách chạy trên Kaggle
- Gắn cả 2 dataset `nhphuoc/data-training` và `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` (bản raw) cho cả 5 notebook.
- Bật **GPU T4×2 + Internet**, chọn **Run All**.
- Mỗi notebook tự chạy DDP với `OUTPUT_DIR` riêng.
