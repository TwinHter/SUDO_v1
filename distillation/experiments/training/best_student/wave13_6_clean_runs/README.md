# Wave 13 — 6 Clean Minimal-Recipe Runs (`FTW = 0.0`, unweighted Presence `pw = 1.0`, `p_w = 0.5`, `Train Swap OFF`, `Sym-TTA ON`)

Bộ 6 notebook cho phương án tối giản hóa cho paper — loại bỏ hoàn toàn `L_format` (`FORMAT_TOKEN_WEIGHT = 0.0`), đặt `presence_pos_weight = 1.0` (Presence BCE thuần không trọng số), đặt đều `ASPECT_AUX_WEIGHTS = (1.0, 1.0, 1.0, 1.0)` cho cả 4 aspect, và tắt `Train Swap`, khép kín **3 seed đối chứng 1–1 (`42 / 123 / 2026`)** giữa **Main (có GPT Teacher Evidence)** và **Gold-Only (không Teacher Evidence)**.

| # | Notebook | Nhóm | Seed | `K` / `EW` | `FTW` | `p_w` / `pw` | `Train Swap` / `Sym-TTA` | `OUTPUT_DIR` |
|---:|---|---|---:|---|---:|---|---|---|
| 1 | [Run50 MainClean s42](Run50_V39_Sem1Tok_MainClean_NoFormatNoSwap_PW10_PWeight05_17B_s42.ipynb) | **Main** | 42 | `1,660` / `0.5` | `0.0` | `0.5` / `1.0` | `OFF` / `ON` | `/kaggle/working/best_student_w13_r50_main_clean_nofmt_noswap_pw10_p05_s42` |
| 2 | [Run51 MainClean s123](Run51_V39_Sem1Tok_MainClean_NoFormatNoSwap_PW10_PWeight05_17B_s123.ipynb) | **Main** | 123 | `1,660` / `0.5` | `0.0` | `0.5` / `1.0` | `OFF` / `ON` | `/kaggle/working/best_student_w13_r51_main_clean_nofmt_noswap_pw10_p05_s123` |
| 3 | [Run52 MainClean s2026](Run52_V39_Sem1Tok_MainClean_NoFormatNoSwap_PW10_PWeight05_17B_s2026.ipynb) | **Main** | 2026 | `1,660` / `0.5` | `0.0` | `0.5` / `1.0` | `OFF` / `ON` | `/kaggle/working/best_student_w13_r52_main_clean_nofmt_noswap_pw10_p05_s2026` |
| 4 | [Run53 GoldOnlyClean s42](Run53_V39_Sem1Tok_GoldOnlyClean_NoFormatNoSwap_PW10_PWeight05_17B_s42.ipynb) | **Gold-Only** | 42 | `0` / `0.0` | `0.0` | `0.5` / `1.0` | `OFF` / `ON` | `/kaggle/working/best_student_w13_r53_goldonly_clean_nofmt_noswap_pw10_p05_s42` |
| 5 | [Run54 GoldOnlyClean s123](Run54_V39_Sem1Tok_GoldOnlyClean_NoFormatNoSwap_PW10_PWeight05_17B_s123.ipynb) | **Gold-Only** | 123 | `0` / `0.0` | `0.0` | `0.5` / `1.0` | `OFF` / `ON` | `/kaggle/working/best_student_w13_r54_goldonly_clean_nofmt_noswap_pw10_p05_s123` |
| 6 | [Run55 GoldOnlyClean s2026](Run55_V39_Sem1Tok_GoldOnlyClean_NoFormatNoSwap_PW10_PWeight05_17B_s2026.ipynb) | **Gold-Only** | 2026 | `0` / `0.0` | `0.0` | `0.5` / `1.0` | `OFF` / `ON` | `/kaggle/working/best_student_w13_r55_goldonly_clean_nofmt_noswap_pw10_p05_s2026` |

## Cách chạy trên Kaggle
Import từng notebook vào Kaggle, bật **GPU T4×2 + Internet**, attach đủ 2 datasets rồi **Run All**:
- Gold: `nhphuoc/data-training`
- Teacher GPT raw: `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`

Mỗi run đồng thời xuất sẵn cả `Sym-TTA ON` lẫn `Original-Only` (`No Sym-TTA`) trên Val và Test để đối chứng ablation Sym-TTA miễn phí trên đủ 3 seed.

Builder: [build_wave13_6_clean_runs.py](../../../resources/build_wave13_6_clean_runs.py).
