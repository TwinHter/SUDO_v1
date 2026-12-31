# Wave 17 — 6 Runs Qwen3-0.6B: Paper 2 Finalized Method (`Loc08`) + Missing Ablations (Run 74–79)

> [Khôi phục notebook](../NOTEBOOK_RECOVERY.md) bằng `python3 distillation/experiments/training/best_student/restore_notebook.py all` từ root repo trước khi dùng builder hoặc tải lên Kaggle.

Bộ 6 notebook `Qwen/Qwen3-0.6B` (`rev c1899de289a04d12100db370d81485cdf75e47ca`, 3 epochs, LR `2e-4` LoRA / `5e-4` loc head, effective batch 8 trên 2×T4, `pw=0.9, p_w=0.5, FTW=0.0, EW=0.0, NoSwap, Sym-TTA ON`) khớp 1–1 với 3 run `0.6B Gold-Only Clean` đã có (`Run 59–61`):
- **Aux weights:** Không còn hardcode `ASPECT_AUX_WEIGHTS`; `LOCALIZATION['aspect_weights'] = None` (trung bình đều theo nhóm `(review, aspect)` hợp lệ, tự động theo tỷ lệ dữ liệu).

| # | Notebook | Vai trò | Seed | `lambda_loc` | `K` | `DECISION_LOSS_MODE` | `OUTPUT_DIR` |
|---:|---|---|---:|---:|---:|---|---|
| 74 | `Run74_V39_Sem1Tok_Loc08_NoFormatNoSwap_PW09_PWeight05_06B_s42.ipynb` | Full Model (Loc08, Two-Stage 4-Logit) | 42 | `0.8` | `1660` | `4logit` | `/kaggle/working/best_student_w17_r74_loc08_nofmt_noswap_pw09_p05_06b_s42` |
| 75 | `Run75_V39_Sem1Tok_Loc08_NoFormatNoSwap_PW09_PWeight05_06B_s123.ipynb` | Full Model (Loc08, Two-Stage 4-Logit) | 123 | `0.8` | `1660` | `4logit` | `/kaggle/working/best_student_w17_r75_loc08_nofmt_noswap_pw09_p05_06b_s123` |
| 76 | `Run76_V39_Sem1Tok_Loc08_NoFormatNoSwap_PW09_PWeight05_06B_s2026.ipynb` | Full Model (Loc08, Two-Stage 4-Logit) | 2026 | `0.8` | `1660` | `4logit` | `/kaggle/working/best_student_w17_r76_loc08_nofmt_noswap_pw09_p05_06b_s2026` |
| 77 | `Run77_V39_Sem1Tok_Loc08VocabCE_NoFormatNoSwap_PW09_PWeight05_06B_s42.ipynb` | w/o Two-Stage 4-Logit Loss (Vocab CE) | 42 | `0.8` | `1660` | `vocab_ce` | `/kaggle/working/best_student_w17_r77_loc08_vocabce_nofmt_noswap_pw09_p05_06b_s42` |
| 78 | `Run78_V39_Sem1Tok_Loc08VocabCE_NoFormatNoSwap_PW09_PWeight05_06B_s123.ipynb` | w/o Two-Stage 4-Logit Loss (Vocab CE) | 123 | `0.8` | `1660` | `vocab_ce` | `/kaggle/working/best_student_w17_r78_loc08_vocabce_nofmt_noswap_pw09_p05_06b_s123` |
| 79 | `Run79_V39_Sem1Tok_Loc08VocabCE_NoFormatNoSwap_PW09_PWeight05_06B_s2026.ipynb` | w/o Two-Stage 4-Logit Loss (Vocab CE) | 2026 | `0.8` | `1660` | `vocab_ce` | `/kaggle/working/best_student_w17_r79_loc08_vocabce_nofmt_noswap_pw09_p05_06b_s2026` |

## Cách chạy trên Kaggle
1. Import từng `.ipynb`, bật **GPU T4×2 + Internet**.
2. Cả 6 run (`Run 74–79`) đều attach `nhphuoc/data-training` và `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` raw.
3. Bấm **Run All**.
