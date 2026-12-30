# Wave 19 — Qwen/Qwen3-1.7B

Revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. So sánh từng run với Main cùng seed trên Test Macro F1. Chọn checkpoint bằng Val. Giữ prompt, nhãn một token, TrainSwap OFF, Sym-TTA ON, EW=FTW=0.

| Notebook | Thí nghiệm | Seed | Main | Dữ liệu Kaggle |
|---|---|---:|---|---|
| [Run86](Run86_V39_Sem1Tok_Loc08Flat4CE_NoFormatNoSwap_PW09_PWeight05_17B_s42.ipynb) | Flat 4-Logit CE | 42 | Run65 | Gold + teacher |
| [Run87](Run87_V39_Sem1Tok_Loc08Flat4CE_NoFormatNoSwap_PW09_PWeight05_17B_s123.ipynb) | Flat 4-Logit CE | 123 | Run66 | Gold + teacher |
| [Run88](Run88_V39_Sem1Tok_Loc08Flat4CE_NoFormatNoSwap_PW09_PWeight05_17B_s2026.ipynb) | Flat 4-Logit CE | 2026 | Run67 | Gold + teacher |
| [Run89](Run89_V39_Sem1Tok_GoldOnlyClean_NoFormatNoSwap_PW09_PWeight05_17B_s42.ipynb) | Gold-Only Clean | 42 | Run65 | Gold |
| [Run90](Run90_V39_Sem1Tok_GoldOnlyClean_NoFormatNoSwap_PW09_PWeight05_17B_s123.ipynb) | Gold-Only Clean | 123 | Run66 | Gold |
| [Run91](Run91_V39_Sem1Tok_GoldOnlyClean_NoFormatNoSwap_PW09_PWeight05_17B_s2026.ipynb) | Gold-Only Clean | 2026 | Run67 | Gold |

- **Flat 4-Logit CE** — CE trên bốn logits nhãn, giữ nguyên Loc08. K=1660, λ_loc=0.8. CE bỏ trọng số pw và p_w.
- **Gold-Only Clean** — Giữ loss phân cấp, bỏ head định vị span và toàn bộ dữ liệu teacher. K=0, λ_loc=0, pw=0.9, p_w=0.5.

Gắn `nhphuoc/data-training` cho cả sáu notebook. Chỉ ba notebook CE cần thêm `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` bản raw. Bật **GPU T4×2 + Internet**, chọn **Run All**. Mỗi notebook tự chạy DDP với thư mục đầu ra riêng.
