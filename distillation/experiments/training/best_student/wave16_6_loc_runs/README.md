# Wave 16 — 6 Runs `Qwen3-1.7B` 4-Channel Span Localization (`Loc08 K=1,200` & `Loc15 K=1,660`, `EW=0.0`, `pw=0.9, p_w=0.5, FTW=0.0, NoSwap`)

Bộ 6 notebook `Qwen/Qwen3-1.7B` (`rev 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, 3 epochs, LR `2e-4` LoRA / `5e-4` loc head, effective batch 8 trên 2×T4) dùng **cùng runtime `clean_runtime` đã chạy thành công 6/6 trên Kaggle ở Wave 15** (`EW=0.0`, `drop_trailing_text=True`, 0 hardcode `aspect_weights`, vứt head lúc suy luận → **0 ms latency thêm**):
- **Run 68–70 (`Loc08 K=1,200`):** `λ_loc = 0.8`, `K = 1,200` (`EW = 0.0`) — đối chứng 1 biến sạch với Wave 15 `Loc08 K=1,660` (`r65–67`).
- **Run 71–73 (`Loc15 K=1,660`):** `λ_loc = 1.5`, `K = 1,660` (`EW = 0.0`) — khép đường cong cường độ `λ_loc ∈ {0.3, 0.8, 1.5}` cùng `K = 1,660` với Wave 15 (`r62–67`).

| # | Notebook | Nhóm | Seed | `lambda_loc` | `K` / `EW` | `pw / p_w` | `OUTPUT_DIR` |
|---:|---|---|---:|---:|---|---|---|
| 1 | [Run68 Loc08K1200 s42](Run68_V39_Sem1Tok_Loc08K1200_NoFormatNoSwap_PW09_PWeight05_17B_s42.ipynb) | **Loc08K1200** | 42 | `0.8` | `1,200` / `0.0` | `0.9 / 0.5` | `/kaggle/working/best_student_w16_r68_loc08_k1200_nofmt_noswap_pw09_p05_17b_s42` |
| 2 | [Run69 Loc08K1200 s123](Run69_V39_Sem1Tok_Loc08K1200_NoFormatNoSwap_PW09_PWeight05_17B_s123.ipynb) | **Loc08K1200** | 123 | `0.8` | `1,200` / `0.0` | `0.9 / 0.5` | `/kaggle/working/best_student_w16_r69_loc08_k1200_nofmt_noswap_pw09_p05_17b_s123` |
| 3 | [Run70 Loc08K1200 s2026](Run70_V39_Sem1Tok_Loc08K1200_NoFormatNoSwap_PW09_PWeight05_17B_s2026.ipynb) | **Loc08K1200** | 2026 | `0.8` | `1,200` / `0.0` | `0.9 / 0.5` | `/kaggle/working/best_student_w16_r70_loc08_k1200_nofmt_noswap_pw09_p05_17b_s2026` |
| 4 | [Run71 Loc15 s42](Run71_V39_Sem1Tok_Loc15_NoFormatNoSwap_PW09_PWeight05_17B_s42.ipynb) | **Loc15** | 42 | `1.5` | `1,660` / `0.0` | `0.9 / 0.5` | `/kaggle/working/best_student_w16_r71_loc15_nofmt_noswap_pw09_p05_17b_s42` |
| 5 | [Run72 Loc15 s123](Run72_V39_Sem1Tok_Loc15_NoFormatNoSwap_PW09_PWeight05_17B_s123.ipynb) | **Loc15** | 123 | `1.5` | `1,660` / `0.0` | `0.9 / 0.5` | `/kaggle/working/best_student_w16_r72_loc15_nofmt_noswap_pw09_p05_17b_s123` |
| 6 | [Run73 Loc15 s2026](Run73_V39_Sem1Tok_Loc15_NoFormatNoSwap_PW09_PWeight05_17B_s2026.ipynb) | **Loc15** | 2026 | `1.5` | `1,660` / `0.0` | `0.9 / 0.5` | `/kaggle/working/best_student_w16_r73_loc15_nofmt_noswap_pw09_p05_17b_s2026` |

## Cách chạy trên Kaggle
Import từng notebook vào Kaggle, bật **GPU T4×2 + Internet**, attach đủ 2 datasets rồi **Run All**:
- Gold: `nhphuoc/data-training`
- Teacher GPT raw: `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`

Builder: [build_wave16_6_loc_runs.py](../../../resources/build_wave16_6_loc_runs.py).
