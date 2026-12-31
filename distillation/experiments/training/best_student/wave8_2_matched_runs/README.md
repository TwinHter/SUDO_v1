# Wave 8 — Hoàn tất đối chứng ba seed tại `pw=0.90, p_w=0.5`

> Bản lịch sử. Run33 đã được lưu trong Git. Xem [cách khôi phục](../NOTEBOOK_RECOVERY.md).

Trạng thái: **đã tải đủ hai run hoàn tất ngày 12/12/2026**. Best checkpoint và metrics đã curate; notebook giữ nguyên bản đã chuẩn bị.

| Run | Notebook | Nhóm | Seed | `pw` | `p_w` | `K` | `EW` | Đối chứng cùng seed |
|---|---|---|---:|---:|---:|---:|---:|---|
| 33 | `Run33_V39_Sem1Tok_GoldOnly_PW09_PWeight05_17B_s42.ipynb` | Gold-Only | 42 | 0.90 | 0.5 | 0 | 0.0 | Main Run 20 |
| 34 | [Run34_V39_Sem1Tok_Main_PW09_PWeight05_17B_s2026.ipynb](Run34_V39_Sem1Tok_Main_PW09_PWeight05_17B_s2026.ipynb) | Main | 2026 | 0.90 | 0.5 | 1660 | 0.5 | Gold-Only Run 32 |

Import riêng từng notebook vào Kaggle, bật **GPU T4 ×2** và **Internet**, attach hai dataset rồi **Run All**:

- [nhphuoc/data-training](https://www.kaggle.com/datasets/nhphuoc/data-training)
- [nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126](https://www.kaggle.com/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126), bản raw.

Settings đã điền trực tiếp:

```text
DATASET_PATH = /kaggle/input/datasets/nhphuoc/data-training
TEACHER_FULL_PATH = /kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl
Run33 OUTPUT_DIR = /kaggle/working/best_student_w8_r33_goldonly_pw09_p05_s42
Run34 OUTPUT_DIR = /kaggle/working/best_student_w8_r34_main_pw09_p05_s2026
```

Không cần checkpoint cũ hoặc upload helper: cả hai train mới từ `Qwen/Qwen3-1.7B`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. Gold-Only vẫn đọc Teacher trong preparation/provenance, nhưng K0/EW0 nên không chọn evidence targets và không có evidence loss. Main dùng K1660/EW0.5, selection seed 42 như Run 20/26.

Giữ NF4 QLoRA r16/alpha32/dropout0.05, LR2e-4, 3 epochs, 3.320 Gold pairs/epoch. Hai GPU chạy DDP: batch1 × accumulation4 × 2 ranks = effective batch8, 415 attempted updates/epoch, 1.245 tổng. Semantic 1-token, Presence BCE + hard 3-class CE, LDW3/FTW0.05, Train Swap + Lockstep Sym-TTA; K5/Soup/SAME margin/localization/label smoothing tắt. `SELECTION_SEED=42` độc lập với seed training.

Input/total token limits giữ 2048/2560. Đối chứng đã chạy ghi max input1362; max total1533 ở Main Run 26 và1375 ở Gold-Only Run 31. Đây là số đo từ artifacts đối chứng; notebook mới vẫn thực hiện preparation và kiểm tra lengths khi Run All.

Best checkpoint chọn bằng Val F1, tie-band0.001 rồi Exact/later epoch; `RUN_TEST=True`, `PREPARE_ONLY=False`. Val/Test chỉ nhận reviews. Gold-Only và Main cùng số Gold pairs/updates; Main có thêm evidence tokens nên không có cùng token compute hoặc thời gian training.

Đã thu đủ ba cặp đối chứng:

| Seed | Main | Gold-Only |
|---:|---|---|
| 42 | Run 20 (đã có) | Run 33 (đã có) |
| 123 | Run 26 (đã có) | Run 31 (đã có) |
| 2026 | Run 34 (đã có) | Run 32 (đã có) |

Đã tổng hợp mean/std với đủ ba seed; không gộp Run 28 `pw=0.70` hoặc Gold-Only cũ `p_w=1.0` vào nhóm này. Chuẩn bị các đối chứng này không thay đổi lựa chọn hyperparameters của grid khác.

Builder: [build_wave8_2_matched_runs.py](../../../resources/build_wave8_2_matched_runs.py).

```bash
/opt/anaconda3/bin/python distillation/experiments/resources/build_wave8_2_matched_runs.py
```

Khi chuẩn bị đã kiểm tra tĩnh literal settings, compile từng code cell và exact exported worker, thứ tự capture đủ 8 roles. Outputs Kaggle nay xác nhận cả 8 source hashes khớp notebook đã chuẩn bị; 7 runtime hashes khớp Run 31/26. Đã kiểm tra predictions, checkpoint metadata và checksum bản curated; phiên tải này không chạy lại model/training hoặc unit tests.

## Kết quả đã tải

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 33: V3.9 Sem1Tok GoldOnly, `pw=0.90, p_w=0.5`** | `nguyentwinhter/run33-v39-sem1tok-goldonly-pw09-pweight05-17b-s42` | 42 | 3.0 | 0.6969 *(Ex: 0.3810)* | **0.6903** *(orig: 0.6945; SAME: 0.6386)* | 0.3488 | 0.7190 | 0.7595 | 0.5761 | 0.6817 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r33-sem1tok-goldonly-pw09-p05-3ep-lr2e4-semantic-2026-12-12-seed42` |
| **Run 34: V3.9 Sem1Tok Main, `pw=0.90, p_w=0.5`** | `nguyentwinhter/run34-v39-sem1tok-main-pw09-pweight05-17b-s2026` | 2026 | 3.0 | 0.6986 *(Ex: 0.3976)* | **0.6990** *(orig: 0.6957; SAME: 0.6469)* | 0.3634 | 0.7596 | 0.7414 | 0.6127 | 0.6697 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r34-sem1tok-main-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-12-seed2026` |

| Nhóm | Runs theo seed 42 / 123 / 2026 | Val F1 | Val Exact | Test F1 | Test Exact |
|---|---|---:|---:|---:|---:|
| Main, K1660/EW0.5 | 20 / 26 / 34 | 0.6943 ± 0.0038 | 0.3937 ± 0.0050 | 0.7009 ± 0.0111 | 0.3724 ± 0.0291 |
| Gold-Only, K0/EW0 | 33 / 31 / 32 | 0.6927 ± 0.0045 | 0.3690 ± 0.0133 | 0.6875 ± 0.0049 | 0.3472 ± 0.0075 |

| Seed | Main / Gold-Only runs | Δ Val F1 (điểm %) | Δ Test F1 (điểm %) | Δ Test Exact (điểm %) |
|---:|---|---:|---:|---:|
| 42 | 20 / 33 | -0.55 | +0.05 | +0.00 |
| 123 | 26 / 31 | +0.49 | +3.08 | +5.12 |
| 2026 | 34 / 32 | +0.54 | +0.86 | +2.44 |

Chênh lệch trung bình Main − Gold-Only trên cùng ba seed: Val F1 `+0.16` điểm phần trăm, Test F1 `+1.33` điểm phần trăm, Test Exact `+2.52` điểm phần trăm. Đọc kèm chênh lệch từng seed ở trên; n=3 chưa đủ khẳng định ý nghĩa thống kê. Main thêm evidence targets trên cùng Gold pairs/updates, nhưng có thêm token compute; kết quả đo đóng góp của cấu hình evidence training này, không tách riêng chất lượng nội dung evidence khỏi compute.
