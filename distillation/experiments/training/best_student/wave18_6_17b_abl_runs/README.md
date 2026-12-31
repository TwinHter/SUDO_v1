# Wave 18 — 6 Runs: 3× `Qwen3-1.7B` w/o Method 2 (`Vocab CE`) + 3× `Llama-3.2-1B-Instruct` Full Model (`Run 80–85`)

> [Khôi phục notebook](../NOTEBOOK_RECOVERY.md) bằng `python3 distillation/experiments/training/best_student/restore_notebook.py all` từ root repo trước khi dùng builder hoặc tải lên Kaggle.

Bộ 6 notebook trên 2×T4 (`3 epochs`, `LR=2e-4` LoRA / `5e-4` loc head, `eff batch=8`, `pw=0.9`, `p_w=0.5`, `FTW=0.0`, `EW=0.0`, `NoSwap`, `Sym-TTA ON`):
- **Runs 80–82 (`Qwen/Qwen3-1.7B`, rev `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`):** w/o Method 2 (`Loc08 + Vocab CE`) — khóa chặt bảng Ablation 3-seed trên `1.7B` (xóa Block (b) 1-seed cũ).
- **Runs 83–85 (`unsloth/Llama-3.2-1B-Instruct`, ungated exact mirror of `meta-llama/Llama-3.2-1B-Instruct`, rev `5a8abab4a5d6f164389b1079fb721cfab8d7126c`):** Full Model (`Loc08`, Two-Stage 4-Logit + Sym-TTA) — kiểm chứng tổng quát hóa sang kiến trúc ngoài Qwen (không cần HF token trên Kaggle).

| # | Notebook | Model | Vai trò | Seed | `lambda_loc` | `K` | `DECISION_LOSS_MODE` | `OUTPUT_DIR` |
|---:|---|---|---|---:|---:|---:|---|---|
| 80 | `Run80_V39_Sem1Tok_Loc08VocabCE_NoFormatNoSwap_PW09_PWeight05_17B_s42.ipynb` | `Qwen/Qwen3-1.7B` | Qwen3-1.7B w/o Method 2 (Loc08 + Vocab CE) | 42 | `0.8` | `1660` | `vocab_ce` | `/kaggle/working/best_student_w18_r80_loc08_vocabce_nofmt_noswap_pw09_p05_17b_s42` |
| 81 | `Run81_V39_Sem1Tok_Loc08VocabCE_NoFormatNoSwap_PW09_PWeight05_17B_s123.ipynb` | `Qwen/Qwen3-1.7B` | Qwen3-1.7B w/o Method 2 (Loc08 + Vocab CE) | 123 | `0.8` | `1660` | `vocab_ce` | `/kaggle/working/best_student_w18_r81_loc08_vocabce_nofmt_noswap_pw09_p05_17b_s123` |
| 82 | `Run82_V39_Sem1Tok_Loc08VocabCE_NoFormatNoSwap_PW09_PWeight05_17B_s2026.ipynb` | `Qwen/Qwen3-1.7B` | Qwen3-1.7B w/o Method 2 (Loc08 + Vocab CE) | 2026 | `0.8` | `1660` | `vocab_ce` | `/kaggle/working/best_student_w18_r82_loc08_vocabce_nofmt_noswap_pw09_p05_17b_s2026` |
| 83 | `Run83_V39_Sem1Tok_Loc08_NoFormatNoSwap_PW09_PWeight05_Llama32_1B_s42.ipynb` | `unsloth/Llama-3.2-1B-Instruct` | Llama-3.2-1B-Instruct Full Model (Loc08, Two-Stage 4-Logit) | 42 | `0.8` | `1660` | `4logit` | `/kaggle/working/best_student_w18_r83_loc08_nofmt_noswap_pw09_p05_llama32_1b_s42` |
| 84 | `Run84_V39_Sem1Tok_Loc08_NoFormatNoSwap_PW09_PWeight05_Llama32_1B_s123.ipynb` | `unsloth/Llama-3.2-1B-Instruct` | Llama-3.2-1B-Instruct Full Model (Loc08, Two-Stage 4-Logit) | 123 | `0.8` | `1660` | `4logit` | `/kaggle/working/best_student_w18_r84_loc08_nofmt_noswap_pw09_p05_llama32_1b_s123` |
| 85 | `Run85_V39_Sem1Tok_Loc08_NoFormatNoSwap_PW09_PWeight05_Llama32_1B_s2026.ipynb` | `unsloth/Llama-3.2-1B-Instruct` | Llama-3.2-1B-Instruct Full Model (Loc08, Two-Stage 4-Logit) | 2026 | `0.8` | `1660` | `4logit` | `/kaggle/working/best_student_w18_r85_loc08_nofmt_noswap_pw09_p05_llama32_1b_s2026` |

## Cách chạy trên Kaggle
1. Import từng `.ipynb`, bật **GPU T4×2 + Internet**.
2. Cả 6 run (`Run 80–85`) đều attach **`nhphuoc/data-training`** và **`nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`** raw.
3. `Run 83–85` dùng `unsloth/Llama-3.2-1B-Instruct` (ungated) nên **không cần HF token**; nên chạy thử `Run 83` trước ~5 phút để xác nhận preflight + tokenizer Llama-3.2 qua mượt rồi chạy song song `Run 84–85`.
4. Bấm **Run All**.
