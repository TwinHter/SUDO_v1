# Wave 15 — 6 Runs `Qwen3-1.7B` 4-Channel Aspect Span Localization (`Loc-Only`, `pw=0.9, p_w=0.5, FTW=0.0, NoSwap, Sym-TTA ON`)

Bộ 6 notebook `Qwen/Qwen3-1.7B` (`rev 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, 3 epochs, LR `2e-4` LoRA / `5e-4` loc head, effective batch 8 trên 2×T4) đánh trực tiếp tín hiệu GPT teacher spans vào **review hidden states** (bỏ sinh chuỗi `<EVIDENCE>` phía sau nhãn, `EW=0.0`, vứt head lúc suy luận → **0 ms latency thêm**):
- **4-Channel `CleanAspectSpanHead`** (`dim=128`, FP32, PU prior-calibrated BCE `pos_ce + rho * bg_ce` với `rho=0.1` + within-review softmax mass `0.25`, `aspect_weights=None` → trung bình đều theo nhóm `(review, aspect)` có span hợp lệ, tự động theo tỷ lệ dữ liệu, không hardcode hệ số).
- Giữ đồng bộ Main `NoFormat NoSwap`: `LDW=3.0`, `FTW=0.0`, `pw=0.9, p_w=0.5`, `K=1,660`, `Train Swap OFF`, `Lockstep Sym-TTA ON`, `No K5 / No Soup / No SAME Margin`.
- Chia 2 mức cường độ $\lambda_{\mathrm{loc}}$ trên đủ 3 seed (`42 / 123 / 2026`): **Loc03 (`0.3`, tỷ lệ chuẩn tương đương V3.3 `0.1` dưới `LDW=3.0`)** và **Loc08 (`0.8`, áp lực representation mạnh hơn ~2.7×)**.

| # | Notebook | Nhóm | Seed | `lambda_loc` | `K` / `EW` | `pw / p_w` | `OUTPUT_DIR` |
|---:|---|---|---:|---:|---|---|---|
| 1 | [Run62 Loc03 s42](Run62_V39_Sem1Tok_Loc03_NoFormatNoSwap_PW09_PWeight05_17B_s42.ipynb) | **Loc03** | 42 | `0.3` | `1,660` / `0.0` | `0.9 / 0.5` | `/kaggle/working/best_student_w15_r62_loc03_nofmt_noswap_pw09_p05_17b_s42` |
| 2 | [Run63 Loc03 s123](Run63_V39_Sem1Tok_Loc03_NoFormatNoSwap_PW09_PWeight05_17B_s123.ipynb) | **Loc03** | 123 | `0.3` | `1,660` / `0.0` | `0.9 / 0.5` | `/kaggle/working/best_student_w15_r63_loc03_nofmt_noswap_pw09_p05_17b_s123` |
| 3 | [Run64 Loc03 s2026](Run64_V39_Sem1Tok_Loc03_NoFormatNoSwap_PW09_PWeight05_17B_s2026.ipynb) | **Loc03** | 2026 | `0.3` | `1,660` / `0.0` | `0.9 / 0.5` | `/kaggle/working/best_student_w15_r64_loc03_nofmt_noswap_pw09_p05_17b_s2026` |
| 4 | [Run65 Loc08 s42](Run65_V39_Sem1Tok_Loc08_NoFormatNoSwap_PW09_PWeight05_17B_s42.ipynb) | **Loc08** | 42 | `0.8` | `1,660` / `0.0` | `0.9 / 0.5` | `/kaggle/working/best_student_w15_r65_loc08_nofmt_noswap_pw09_p05_17b_s42` |
| 5 | [Run66 Loc08 s123](Run66_V39_Sem1Tok_Loc08_NoFormatNoSwap_PW09_PWeight05_17B_s123.ipynb) | **Loc08** | 123 | `0.8` | `1,660` / `0.0` | `0.9 / 0.5` | `/kaggle/working/best_student_w15_r66_loc08_nofmt_noswap_pw09_p05_17b_s123` |
| 6 | [Run67 Loc08 s2026](Run67_V39_Sem1Tok_Loc08_NoFormatNoSwap_PW09_PWeight05_17B_s2026.ipynb) | **Loc08** | 2026 | `0.8` | `1,660` / `0.0` | `0.9 / 0.5` | `/kaggle/working/best_student_w15_r67_loc08_nofmt_noswap_pw09_p05_17b_s2026` |

## Cách chạy trên Kaggle
Import từng notebook vào Kaggle, bật **GPU T4×2 + Internet**, attach đủ 2 datasets rồi **Run All**:
- Gold: `nhphuoc/data-training`
- Teacher GPT raw: `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`

Builder: [build_wave15_6_loc_runs.py](../../../resources/build_wave15_6_loc_runs.py).
