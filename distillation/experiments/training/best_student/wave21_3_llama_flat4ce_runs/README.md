# Wave 21 — 6 Notebooks (Llama Flat 4-Logit CE + Qwen3-1.7B Loc08 PW1.0)

> [Khôi phục notebook](../NOTEBOOK_RECOVERY.md) bằng `python3 distillation/experiments/training/best_student/restore_notebook.py all` từ root repo trước khi dùng builder hoặc tải lên Kaggle.

- **Run98–100 (P0.1):** `unsloth/Llama-3.2-1B-Instruct` (rev `5a8abab4a5d6f164389b1079fb721cfab8d7126c`) — `Flat 4-Logit CE` (khép kín bảng Ablation trên Llama, đối chiếu trực tiếp Main `Run83–85` và Vocab CE `Run92–94`).
- **Run101–103 (P1 #2):** `Qwen/Qwen3-1.7B` (rev `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`) — `Loc08 PW1.0` (`presence_pos_weight=1.0`, chỉ còn đúng 1 trọng số `w_pres=0.5`, đối chiếu trực tiếp Main `Run65–67`).

Cả 6 notebook đều giữ nguyên prompt, nhãn đơn token, `K=1660`, `λ_loc=0.8`, TrainSwap OFF, Sym-TTA ON, EW=FTW=0.

| Notebook | Thí nghiệm | Seed | Main | Dữ liệu Kaggle |
|---|---|---:|---|---|
| Run98 | Flat 4-Logit CE | 42 | Run83 | Gold + teacher |
| Run99 | Flat 4-Logit CE | 123 | Run84 | Gold + teacher |
| Run100 | Flat 4-Logit CE | 2026 | Run85 | Gold + teacher |
| Run101 | Qwen3-1.7B · Loc08 PW1.0 (`w_pres=0.5`) | 42 | Run65 | Gold + teacher |
| Run102 | Qwen3-1.7B · Loc08 PW1.0 (`w_pres=0.5`) | 123 | Run66 | Gold + teacher |
| Run103 | Qwen3-1.7B · Loc08 PW1.0 (`w_pres=0.5`) | 2026 | Run67 | Gold + teacher |

Gắn cả 2 dataset `nhphuoc/data-training` và `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` (bản raw) cho cả 6 notebook. Bật **GPU T4×2 + Internet**, chọn **Run All**. Mỗi notebook tự chạy DDP với thư mục đầu ra riêng.
