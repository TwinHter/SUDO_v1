# Khôi phục notebook Best Student lịch sử

Các notebook dưới đây đã được đối chiếu từng byte với commit `9660a9965e256b802ac3c99e99ea983e18a8ea7a`. Khôi phục từ Git để lấy đúng phiên bản, kể cả khi builder hoặc notebook mẫu đã thay đổi.

Chạy từ thư mục gốc repo sau khi kiểm tra `git status`. Ví dụ khôi phục Run29 khi file chưa tồn tại.

```sh
git restore --source=9660a9965e256b802ac3c99e99ea983e18a8ea7a --worktree -- distillation/experiments/training/best_student/wave6_2_runs/Run29_V39_Sem1Tok_PW05_PWeight05_17B_s123.ipynb
```

Để khôi phục run khác, thay đường dẫn trong lệnh bằng `distillation/experiments/training/best_student/` nối với đường dẫn tương ứng dưới đây. Nếu clone nông, cần lấy lịch sử chứa commit trên trước.

- `wave2_6_runs/Run07_V39_DropFormat_17B_s42.ipynb`
- `wave2_6_runs/Run08_V39_EqualLoss_NoFmt_17B_s42.ipynb`
- `wave2_6_runs/Run09_V39_Ratio21_NoFmt_17B_s42.ipynb`
- `wave2_6_runs/Run10_V39_Ev2800_17B_s42.ipynb`
- `wave3_6_runs/Run13_V39_Sem1Tok_Main_17B_s42.ipynb`
- `wave3_6_runs/Run14_V39_Sem1Tok_Main_17B_s123.ipynb`
- `wave3_6_runs/Run15_V39_Sem1Tok_GoldOnly_17B_s42.ipynb`
- `wave3_6_runs/Run16_V39_Sem1Tok_GoldOnly_17B_s123.ipynb`
- `wave3_6_runs/Run17_V39_Sem1Tok_NoTrainSwap_17B_s42.ipynb`
- `wave3_6_runs/Run18_V39_Sem1Tok_Flat4CE_17B_s42.ipynb`
- `wave4_4_runs/Run19_V39_Sem1Tok_PW07_17B_s42.ipynb`
- `wave4_4_runs/Run20_V39_Sem1Tok_PWeight05_17B_s42.ipynb`
- `wave4_4_runs/Run21_V39_Sem1Tok_PW07_PWeight05_17B_s42.ipynb`
- `wave4_4_runs/Run22_V39_Sem1Tok_NoTrainSwap_17B_s123.ipynb`
- `wave5_6_runs/Run24_V39_Sem1Tok_PW07_PWeight03_17B_s42.ipynb`
- `wave5_6_runs/Run25_V39_Sem1Tok_PW07_PWeight05_17B_s123.ipynb`
- `wave5_6_runs/Run26_V39_Sem1Tok_PW09_PWeight05_17B_s123.ipynb`
- `wave6_2_runs/Run29_V39_Sem1Tok_PW05_PWeight05_17B_s123.ipynb`
- `wave6_2_runs/Run30_V39_Sem1Tok_PW10_PWeight05_17B_s123.ipynb`
- `wave7_2_goldonly_runs/Run32_V39_Sem1Tok_GoldOnly_PW09_PWeight05_17B_s2026.ipynb`
- `wave8_2_matched_runs/Run33_V39_Sem1Tok_GoldOnly_PW09_PWeight05_17B_s42.ipynb`

Các notebook dùng trong paper nằm ở Wave 15–24. Giữ các notebook nguồn cho builder, gồm Run23, Run27, Run28, Run31, Run34 và Run35. Xem [hướng dẫn tiếp quản](../../../../agent_handoff/README.md) để tìm dữ liệu, kết quả và checkpoint.

## Cấu hình của 21 notebook đã dọn

Bảng đọc từ cell Settings của từng file trong commit trên. Cột Nguồn lấy từ `sudo_experiment.parent`. V3.8 là `SUDO_Student_LabelFirst_V3_8_SwapSoup.ipynb`. Các run dùng Qwen3-1.7B. Dấu — nghĩa là cell không khai báo trực tiếp `presence_weight`. Dùng bản Git để khôi phục đúng cả mã và tham số.

`pw` là `presence_pos_weight`, `p_w` là `presence_weight`. K là số cặp có giám sát từ teacher. LDW, FTW, EW lần lượt là `LABEL_DECISION_WEIGHT`, `FORMAT_TOKEN_WEIGHT`, `EVIDENCE_LOSS_WEIGHT`.

| Run | Nguồn | Seed | Loss | pw | p_w | K | LDW | FTW | EW | TrainSwap |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| Run07 | V3.8 | 42 | 4logit | 0.9 | — | 1660 | 3.0 | 0.0 | 0.5 | Bật |
| Run08 | V3.8 | 42 | 4logit | 0.9 | — | 1660 | 1.0 | 0.0 | 1.0 | Bật |
| Run09 | V3.8 | 42 | 4logit | 0.9 | — | 1660 | 2.0 | 0.0 | 1.0 | Bật |
| Run10 | V3.8 | 42 | 4logit | 0.9 | — | 2800 | 3.0 | 0.05 | 0.5 | Bật |
| Run13 | V3.8 | 42 | 4logit | 0.9 | — | 1660 | 3.0 | 0.05 | 0.5 | Bật |
| Run14 | V3.8 | 123 | 4logit | 0.9 | — | 1660 | 3.0 | 0.05 | 0.5 | Bật |
| Run15 | V3.8 | 42 | 4logit | 0.9 | — | 0 | 3.0 | 0.05 | 0.0 | Bật |
| Run16 | V3.8 | 123 | 4logit | 0.9 | — | 0 | 3.0 | 0.05 | 0.0 | Bật |
| Run17 | V3.8 | 42 | 4logit | 0.9 | — | 1660 | 3.0 | 0.05 | 0.5 | Tắt |
| Run18 | V3.8 | 42 | 4logit_flat | 0.9 | — | 1660 | 3.0 | 0.05 | 0.5 | Bật |
| Run19 | V3.8 | 42 | 4logit | 0.7 | 1.0 | 1660 | 3.0 | 0.05 | 0.5 | Bật |
| Run20 | V3.8 | 42 | 4logit | 0.9 | 0.5 | 1660 | 3.0 | 0.05 | 0.5 | Bật |
| Run21 | V3.8 | 42 | 4logit | 0.7 | 0.5 | 1660 | 3.0 | 0.05 | 0.5 | Bật |
| Run22 | V3.8 | 123 | 4logit | 0.9 | 1.0 | 1660 | 3.0 | 0.05 | 0.5 | Tắt |
| Run24 | V3.8 | 42 | 4logit | 0.7 | 0.3 | 1660 | 3.0 | 0.05 | 0.5 | Bật |
| Run25 | V3.8 | 123 | 4logit | 0.7 | 0.5 | 1660 | 3.0 | 0.05 | 0.5 | Bật |
| Run26 | V3.8 | 123 | 4logit | 0.9 | 0.5 | 1660 | 3.0 | 0.05 | 0.5 | Bật |
| Run29 | Run23 | 123 | 4logit | 0.5 | 0.5 | 1660 | 3.0 | 0.05 | 0.5 | Bật |
| Run30 | Run27 | 123 | 4logit | 1.0 | 0.5 | 1660 | 3.0 | 0.05 | 0.5 | Bật |
| Run32 | Run28 | 2026 | 4logit | 0.9 | 0.5 | 0 | 3.0 | 0.05 | 0.0 | Bật |
| Run33 | Run31 | 42 | 4logit | 0.9 | 0.5 | 0 | 3.0 | 0.05 | 0.0 | Bật |

## Run62–130 · Khôi phục từ hai mẫu đã kiểm tra

Hai notebook cần giữ để dựng lại 69 file là [Run65](wave15_6_loc_runs/Run65_V39_Sem1Tok_Loc08_NoFormatNoSwap_PW09_PWeight05_17B_s42.ipynb) và [Run83](wave18_6_17b_abl_runs/Run83_V39_Sem1Tok_Loc08_NoFormatNoSwap_PW09_PWeight05_Llama32_1B_s42.ipynb). Bảng bên dưới phân biệt nguồn ban đầu trong metadata với mẫu dùng để khôi phục. Hai mẫu này đủ cho [script khôi phục](restore_notebook.py). Các builder lịch sử có thể cần thêm notebook nguồn.

[run_recipes.json](run_recipes.json) lưu đường dẫn, SHA-256, cấu hình, phần thay đổi chính xác trên từng dòng của cell Settings, phần giới thiệu và metadata. Cell đánh số từ 0. Run80–82 dùng cell 16 của Run83 với các cell chung của Run65. Khi khôi phục, script kiểm tra SHA-256 của mẫu và file đầu ra, từ chối ghi đè file khác nội dung.

Từ root repo, khôi phục một run về đường dẫn ban đầu hoặc xuất ra một file riêng.

```sh
python3 distillation/experiments/training/best_student/restore_notebook.py 130
python3 distillation/experiments/training/best_student/restore_notebook.py 80 --output /tmp/Run80.ipynb
python3 distillation/experiments/training/best_student/restore_notebook.py all
```

Git giữ Run65 và Run83. Sau khi clone, chạy lệnh `all` để khôi phục 67 notebook còn lại trước khi dùng các builder cần notebook nguồn. Các bản sinh lại được Git bỏ qua.

Đã dựng lại 69/69 notebook trong thư mục tạm chỉ chứa hai mẫu, script và JSON. Tất cả khớp từng byte với bản gốc. Đây là kiểm tra file. Để chạy thí nghiệm cần dữ liệu, đúng revision model và môi trường Kaggle như trong notebook.

Các giá trị chung gồm 3 epoch, LR 0.0002, batch 1/GPU, 2 GPU, tích lũy 4 bước, LoRA r=16, alpha=32, dropout 0.05, NF4 4-bit, selection seed 42, LDW=3, FTW=0, EW=0, TrainSwap tắt, Sym-TTA bật. K=0 đi kèm đường dẫn teacher rỗng và `lambda_loc=0`. Với các đối chứng CE, pw và p_w trong bảng là giá trị khai báo trong Settings. Việc sử dụng chúng phụ thuộc chế độ loss.

| Run | Nguồn ban đầu | Mẫu khôi phục | Model | Seed | Loss | pw | p_w | K | lambda_loc |
|---|---|---|---|---:|---|---:|---:|---:|---:|
| Run62 | Run35 | Run65 | Qwen 1.7B | 42 | 4logit | 0.9 | 0.5 | 1660 | 0.3 |
| Run63 | Run35 | Run65 | Qwen 1.7B | 123 | 4logit | 0.9 | 0.5 | 1660 | 0.3 |
| Run64 | Run35 | Run65 | Qwen 1.7B | 2026 | 4logit | 0.9 | 0.5 | 1660 | 0.3 |
| Run65 | Run35 | Run65 | Qwen 1.7B | 42 | 4logit | 0.9 | 0.5 | 1660 | 0.8 |
| Run66 | Run35 | Run65 | Qwen 1.7B | 123 | 4logit | 0.9 | 0.5 | 1660 | 0.8 |
| Run67 | Run35 | Run65 | Qwen 1.7B | 2026 | 4logit | 0.9 | 0.5 | 1660 | 0.8 |
| Run68 | Run35 | Run65 | Qwen 1.7B | 42 | 4logit | 0.9 | 0.5 | 1200 | 0.8 |
| Run69 | Run35 | Run65 | Qwen 1.7B | 123 | 4logit | 0.9 | 0.5 | 1200 | 0.8 |
| Run70 | Run35 | Run65 | Qwen 1.7B | 2026 | 4logit | 0.9 | 0.5 | 1200 | 0.8 |
| Run71 | Run35 | Run65 | Qwen 1.7B | 42 | 4logit | 0.9 | 0.5 | 1660 | 1.5 |
| Run72 | Run35 | Run65 | Qwen 1.7B | 123 | 4logit | 0.9 | 0.5 | 1660 | 1.5 |
| Run73 | Run35 | Run65 | Qwen 1.7B | 2026 | 4logit | 0.9 | 0.5 | 1660 | 1.5 |
| Run74 | Run35 | Run65 | Qwen 0.6B | 42 | 4logit | 0.9 | 0.5 | 1660 | 0.8 |
| Run75 | Run35 | Run65 | Qwen 0.6B | 123 | 4logit | 0.9 | 0.5 | 1660 | 0.8 |
| Run76 | Run35 | Run65 | Qwen 0.6B | 2026 | 4logit | 0.9 | 0.5 | 1660 | 0.8 |
| Run77 | Run35 | Run65 | Qwen 0.6B | 42 | vocab_ce | 0.9 | 0.5 | 1660 | 0.8 |
| Run78 | Run35 | Run65 | Qwen 0.6B | 123 | vocab_ce | 0.9 | 0.5 | 1660 | 0.8 |
| Run79 | Run35 | Run65 | Qwen 0.6B | 2026 | vocab_ce | 0.9 | 0.5 | 1660 | 0.8 |
| Run80 | Run35 | Run65 + cell 16 của Run83 | Qwen 1.7B | 42 | vocab_ce | 0.9 | 0.5 | 1660 | 0.8 |
| Run81 | Run35 | Run65 + cell 16 của Run83 | Qwen 1.7B | 123 | vocab_ce | 0.9 | 0.5 | 1660 | 0.8 |
| Run82 | Run35 | Run65 + cell 16 của Run83 | Qwen 1.7B | 2026 | vocab_ce | 0.9 | 0.5 | 1660 | 0.8 |
| Run83 | Run35 | Run83 | Llama 1B | 42 | 4logit | 0.9 | 0.5 | 1660 | 0.8 |
| Run84 | Run35 | Run83 | Llama 1B | 123 | 4logit | 0.9 | 0.5 | 1660 | 0.8 |
| Run85 | Run35 | Run83 | Llama 1B | 2026 | 4logit | 0.9 | 0.5 | 1660 | 0.8 |
| Run86 | Run65 | Run65 | Qwen 1.7B | 42 | 4logit_flat | 0.9 | 0.5 | 1660 | 0.8 |
| Run87 | Run66 | Run65 | Qwen 1.7B | 123 | 4logit_flat | 0.9 | 0.5 | 1660 | 0.8 |
| Run88 | Run67 | Run65 | Qwen 1.7B | 2026 | 4logit_flat | 0.9 | 0.5 | 1660 | 0.8 |
| Run89 | Run65 | Run65 | Qwen 1.7B | 42 | 4logit | 0.9 | 0.5 | 0 | 0.0 |
| Run90 | Run66 | Run65 | Qwen 1.7B | 123 | 4logit | 0.9 | 0.5 | 0 | 0.0 |
| Run91 | Run67 | Run65 | Qwen 1.7B | 2026 | 4logit | 0.9 | 0.5 | 0 | 0.0 |
| Run92 | Run83 | Run83 | Llama 1B | 42 | vocab_ce | 0.9 | 0.5 | 1660 | 0.8 |
| Run93 | Run84 | Run83 | Llama 1B | 123 | vocab_ce | 0.9 | 0.5 | 1660 | 0.8 |
| Run94 | Run85 | Run83 | Llama 1B | 2026 | vocab_ce | 0.9 | 0.5 | 1660 | 0.8 |
| Run95 | Run83 | Run83 | Llama 1B | 42 | 4logit | 0.9 | 0.5 | 0 | 0.0 |
| Run96 | Run84 | Run83 | Llama 1B | 123 | 4logit | 0.9 | 0.5 | 0 | 0.0 |
| Run97 | Run85 | Run83 | Llama 1B | 2026 | 4logit | 0.9 | 0.5 | 0 | 0.0 |
| Run98 | Run83 | Run83 | Llama 1B | 42 | 4logit_flat | 0.9 | 0.5 | 1660 | 0.8 |
| Run99 | Run84 | Run83 | Llama 1B | 123 | 4logit_flat | 0.9 | 0.5 | 1660 | 0.8 |
| Run100 | Run85 | Run83 | Llama 1B | 2026 | 4logit_flat | 0.9 | 0.5 | 1660 | 0.8 |
| Run101 | Run65 | Run65 | Qwen 1.7B | 42 | 4logit | 1.0 | 0.5 | 1660 | 0.8 |
| Run102 | Run66 | Run65 | Qwen 1.7B | 123 | 4logit | 1.0 | 0.5 | 1660 | 0.8 |
| Run103 | Run67 | Run65 | Qwen 1.7B | 2026 | 4logit | 1.0 | 0.5 | 1660 | 0.8 |
| Run104 | Run65 | Run65 | Qwen 1.7B | 7 | 4logit | 0.9 | 0.5 | 1660 | 0.8 |
| Run105 | Run65 | Run65 | Qwen 1.7B | 7 | vocab_ce | 0.9 | 0.5 | 1660 | 0.8 |
| Run106 | Run65 | Run65 | Qwen 1.7B | 7 | 4logit_flat | 0.9 | 0.5 | 1660 | 0.8 |
| Run107 | Run65 | Run65 | Qwen 1.7B | 7 | 4logit | 0.9 | 0.5 | 0 | 0.0 |
| Run108 | Run83 | Run83 | Llama 1B | 7 | 4logit | 0.9 | 0.5 | 1660 | 0.8 |
| Run109 | Run83 | Run83 | Llama 1B | 7 | vocab_ce | 0.9 | 0.5 | 1660 | 0.8 |
| Run110 | Run83 | Run83 | Llama 1B | 7 | 4logit_flat | 0.9 | 0.5 | 1660 | 0.8 |
| Run111 | Run83 | Run83 | Llama 1B | 7 | 4logit | 0.9 | 0.5 | 0 | 0.0 |
| Run112 | Run74 | Run65 | Qwen 0.6B | 7 | 4logit | 0.9 | 0.5 | 1660 | 0.8 |
| Run113 | Run74 | Run65 | Qwen 0.6B | 7 | vocab_ce | 0.9 | 0.5 | 1660 | 0.8 |
| Run114 | Run74 | Run65 | Qwen 0.6B | 7 | 4logit | 0.9 | 0.5 | 0 | 0.0 |
| Run115 | Run65 | Run65 | Qwen 1.7B | 999 | 4logit | 0.9 | 0.5 | 1660 | 0.8 |
| Run116 | Run65 | Run65 | Qwen 1.7B | 999 | vocab_ce | 0.9 | 0.5 | 1660 | 0.8 |
| Run117 | Run65 | Run65 | Qwen 1.7B | 999 | 4logit_flat | 0.9 | 0.5 | 1660 | 0.8 |
| Run118 | Run65 | Run65 | Qwen 1.7B | 999 | 4logit | 0.9 | 0.5 | 0 | 0.0 |
| Run119 | Run83 | Run83 | Llama 1B | 999 | 4logit | 0.9 | 0.5 | 1660 | 0.8 |
| Run120 | Run83 | Run83 | Llama 1B | 999 | vocab_ce | 0.9 | 0.5 | 1660 | 0.8 |
| Run121 | Run83 | Run83 | Llama 1B | 999 | 4logit_flat | 0.9 | 0.5 | 1660 | 0.8 |
| Run122 | Run83 | Run83 | Llama 1B | 999 | 4logit | 0.9 | 0.5 | 0 | 0.0 |
| Run123 | Run74 | Run65 | Qwen 0.6B | 999 | 4logit | 0.9 | 0.5 | 1660 | 0.8 |
| Run124 | Run74 | Run65 | Qwen 0.6B | 999 | vocab_ce | 0.9 | 0.5 | 1660 | 0.8 |
| Run125 | Run74 | Run65 | Qwen 0.6B | 999 | 4logit | 0.9 | 0.5 | 0 | 0.0 |
| Run126 | Run74 | Run65 | Qwen 0.6B | 42 | 4logit_flat | 0.9 | 0.5 | 1660 | 0.8 |
| Run127 | Run75 | Run65 | Qwen 0.6B | 123 | 4logit_flat | 0.9 | 0.5 | 1660 | 0.8 |
| Run128 | Run76 | Run65 | Qwen 0.6B | 2026 | 4logit_flat | 0.9 | 0.5 | 1660 | 0.8 |
| Run129 | Run112 | Run65 | Qwen 0.6B | 7 | 4logit_flat | 0.9 | 0.5 | 1660 | 0.8 |
| Run130 | Run123 | Run65 | Qwen 0.6B | 999 | 4logit_flat | 0.9 | 0.5 | 1660 | 0.8 |
