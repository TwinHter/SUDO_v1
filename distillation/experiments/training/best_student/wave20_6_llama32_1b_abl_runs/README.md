# Wave 20 — unsloth/Llama-3.2-1B-Instruct

> [Khôi phục notebook](../NOTEBOOK_RECOVERY.md) bằng `python3 distillation/experiments/training/best_student/restore_notebook.py all` từ root repo trước khi dùng builder hoặc tải lên Kaggle.

Revision `5a8abab4a5d6f164389b1079fb721cfab8d7126c`. So sánh từng run với Main cùng seed trên Test Macro F1. Chọn checkpoint bằng Val. Giữ prompt, nhãn một token, TrainSwap OFF, Sym-TTA ON, EW=FTW=0.

| Notebook | Thí nghiệm | Seed | Main | Dữ liệu Kaggle |
|---|---|---:|---|---|
| Run92 | Vocab CE | 42 | Run83 | Gold + teacher |
| Run93 | Vocab CE | 123 | Run84 | Gold + teacher |
| Run94 | Vocab CE | 2026 | Run85 | Gold + teacher |
| Run95 | Gold-Only Clean | 42 | Run83 | Gold |
| Run96 | Gold-Only Clean | 123 | Run84 | Gold |
| Run97 | Gold-Only Clean | 2026 | Run85 | Gold |

- **Vocab CE** — CE trên toàn bộ từ vựng tại bốn vị trí nhãn, giữ nguyên Loc08. K=1660, λ_loc=0.8. CE bỏ trọng số pw và p_w.
- **Gold-Only Clean** — Giữ loss phân cấp, bỏ head định vị span và toàn bộ dữ liệu teacher. K=0, λ_loc=0, pw=0.9, p_w=0.5.

Gắn `nhphuoc/data-training` cho cả sáu notebook. Chỉ ba notebook CE cần thêm `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` bản raw. Bật **GPU T4×2 + Internet**, chọn **Run All**. Mỗi notebook tự chạy DDP với thư mục đầu ra riêng.
