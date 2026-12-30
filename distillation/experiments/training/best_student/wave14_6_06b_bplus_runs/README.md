# Wave 14 — 6 Runs `Qwen3-0.6B` đối chứng `Main B+` vs `Gold-Only` (`pw=0.9, p_w=0.5, FTW=0.0, NoSwap, Sym-TTA ON`)

Bộ 6 notebook `Qwen/Qwen3-0.6B` (`rev c1899de289a04d12100db370d81485cdf75e47ca`, 3 epochs, LR `2e-4`, effective batch 8 trên 2×T4) kiểm định trực tiếp đóng góp của Teacher evidence trên backbone nhỏ với **Phương án B+ (`EVIDENCE_LOSS_MODE='content_token_mean'`)**:
- Loại bỏ hoàn toàn hằng số cứng `ASPECT_AUX_WEIGHTS` (`0.4 / 0.75`).
- Loại bỏ `43.9%` token boilerplate (`aspect: Review 1: ... | Review 2: \n`) khỏi `L_evidence` (đưa về `group = -1`, không tính loss khi `FTW = 0.0`).
- Tính unweighted token-level mean CE trên đúng 8 vùng giá trị `<chunks or NONE>` của 4 aspect.
- Giữ `pw = 0.9, p_w = 0.5`, `LDW = 3.0`, `FTW = 0.0`, `Train Swap OFF`, `Lockstep Sym-TTA ON`, `No K5 / No Soup / No SAME Margin`.

| # | Notebook | Nhóm | Seed | `K` / `EW` | `EVIDENCE_LOSS_MODE` | `pw / p_w` | `OUTPUT_DIR` |
|---:|---|---|---:|---|---|---|---|
| 1 | [Run56 MainBPlus s42](Run56_V39_Sem1Tok_MainBPlus_NoFormatNoSwap_PW09_PWeight05_06B_s42.ipynb) | **Main B+** | 42 | `1,660` / `0.5` | `content_token_mean` | `0.9 / 0.5` | `/kaggle/working/best_student_w14_r56_main_bplus_nofmt_noswap_pw09_p05_06b_s42` |
| 2 | [Run57 MainBPlus s123](Run57_V39_Sem1Tok_MainBPlus_NoFormatNoSwap_PW09_PWeight05_06B_s123.ipynb) | **Main B+** | 123 | `1,660` / `0.5` | `content_token_mean` | `0.9 / 0.5` | `/kaggle/working/best_student_w14_r57_main_bplus_nofmt_noswap_pw09_p05_06b_s123` |
| 3 | [Run58 MainBPlus s2026](Run58_V39_Sem1Tok_MainBPlus_NoFormatNoSwap_PW09_PWeight05_06B_s2026.ipynb) | **Main B+** | 2026 | `1,660` / `0.5` | `content_token_mean` | `0.9 / 0.5` | `/kaggle/working/best_student_w14_r58_main_bplus_nofmt_noswap_pw09_p05_06b_s2026` |
| 4 | [Run59 GoldOnlyClean s42](Run59_V39_Sem1Tok_GoldOnlyClean_NoFormatNoSwap_PW09_PWeight05_06B_s42.ipynb) | **Gold-Only** | 42 | `0` / `0.0` | `content_token_mean` | `0.9 / 0.5` | `/kaggle/working/best_student_w14_r59_goldonly_clean_nofmt_noswap_pw09_p05_06b_s42` |
| 5 | [Run60 GoldOnlyClean s123](Run60_V39_Sem1Tok_GoldOnlyClean_NoFormatNoSwap_PW09_PWeight05_06B_s123.ipynb) | **Gold-Only** | 123 | `0` / `0.0` | `content_token_mean` | `0.9 / 0.5` | `/kaggle/working/best_student_w14_r60_goldonly_clean_nofmt_noswap_pw09_p05_06b_s123` |
| 6 | [Run61 GoldOnlyClean s2026](Run61_V39_Sem1Tok_GoldOnlyClean_NoFormatNoSwap_PW09_PWeight05_06B_s2026.ipynb) | **Gold-Only** | 2026 | `0` / `0.0` | `content_token_mean` | `0.9 / 0.5` | `/kaggle/working/best_student_w14_r61_goldonly_clean_nofmt_noswap_pw09_p05_06b_s2026` |

## Cách chạy trên Kaggle
Import từng notebook vào Kaggle, bật **GPU T4×2 + Internet**, attach đủ 2 datasets rồi **Run All**:
- Gold: `nhphuoc/data-training`
- Teacher GPT raw: `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`

Mỗi run xuất sẵn cả `Sym-TTA ON` lẫn `Original-Only` (`No Sym-TTA`) trên Val và Test.

Builder: [build_wave14_6_06b_bplus_runs.py](../../../resources/build_wave14_6_06b_bplus_runs.py).
