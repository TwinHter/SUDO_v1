# Wave 7 — Gold-Only `pw=0.90, p_w=0.5`, seed 123 và 2026

> Bản lịch sử. Run32 đã được lưu trong Git. Xem [cách khôi phục](../NOTEBOOK_RECOVERY.md).

Hai notebook dùng `pw=0.90` theo yêu cầu mới, giữ seed 123 và 2026. Chưa có Gold-Only s42 cùng `pw=0.90, p_w=0.5`; đã thu đủ hai seed cho cấu hình này ngày 12/12/2026. Không gộp với Run 28 s42 (`pw=0.70, p_w=0.5`) hoặc Gold-Only cũ (`pw=0.90, p_w=1.0`).

| Run | Notebook | Seed | `pw` | `p_w` | `K` | `EW` |
|---|---|---:|---:|---:|---:|---:|
| 31 | [Run31_V39_Sem1Tok_GoldOnly_PW09_PWeight05_17B_s123.ipynb](Run31_V39_Sem1Tok_GoldOnly_PW09_PWeight05_17B_s123.ipynb) | 123 | 0.90 | 0.5 | 0 | 0 |
| 32 | `Run32_V39_Sem1Tok_GoldOnly_PW09_PWeight05_17B_s2026.ipynb` | 2026 | 0.90 | 0.5 | 0 | 0 |

Bật GPU **T4 ×2 (DDP)** và **Internet**, gắn hai dataset như Run 28, rồi Run All; Settings đã điền đường dẫn và output riêng:

- [nhphuoc/data-training](https://www.kaggle.com/datasets/nhphuoc/data-training)
- [nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126](https://www.kaggle.com/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126), bản raw, không dùng K5-gated.

Runtime vẫn đọc file Teacher trong preparation/provenance như đối chứng; `K=0` và `EW=0` bảo đảm không chọn cặp học evidence và không có evidence loss. Không cần checkpoint cũ hoặc upload helper.

Giữ nguyên 3.320 cặp Gold, Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, NF4 QLoRA r16/alpha32/dropout0.05, 3 epochs, LR2e-4, batch1×accum4×2 GPU, 415 attempted updates/epoch, tổng 1.245. Input/total limits 2048/2560, semantic 1-token, Presence BCE + Hard 3-class CE, LDW=3.0, FTW=0.05, Train Swap + Lockstep Sym-TTA; K5/Soup/SAME margin/localization/label smoothing tắt. `SELECTION_SEED=42` giữ nguyên dù quota Teacher bằng 0.

- Run 31 output: `/kaggle/working/best_student_w7_r31_goldonly_pw09_p05_s123`
- Run 32 output: `/kaggle/working/best_student_w7_r32_goldonly_pw09_p05_s2026`

Best checkpoint chọn theo Val F1, tie-band 0.001, sau đó Exact/later epoch; `RUN_TEST=True`, `PREPARE_ONLY=False`. Không chọn lại checkpoint theo Test.

Gold-Only và Main đều học nhãn Gold, cùng dataset, loss quyết định và inference. Main thêm evidence targets của Teacher trên K1660 cặp, EW0.5; Gold-Only không có phần này, K0/EW0.0. Số cặp và updates được giữ, nhưng số token và thời gian train có thể khác. Val/Test của cả hai chỉ nhận reviews, không nhận Teacher evidence hoặc nhãn Gold trong input.

Đối chứng có Teacher cùng `pw=0.90, p_w=0.5`: Run 20 s42 và Run 26 s123 đã có kết quả; Run 31 đối chiếu trực tiếp với Run 26 cùng seed. Main s2026 chưa chạy, nên chưa có đối chứng cùng seed cho Run 32. Gold-Only s2026 cũ (`pw=0.90, p_w=1.0`) không thay thế Run 32.

Builder: [build_wave7_2_goldonly_runs.py](../../../resources/build_wave7_2_goldonly_runs.py), dùng helper tĩnh trong `build_wave6_2_runs.py`:

```bash
/opt/anaconda3/bin/python distillation/experiments/resources/build_wave7_2_goldonly_runs.py
```

Trạng thái: **đã hoàn tất và tải đủ 2/2 runs ngày 12/12/2026**. Cả hai chọn checkpoint epoch 2 bằng Val. Notebook giữ nguyên bản đã chuẩn bị. Kết quả được kiểm tra trực tiếp từ artifacts Kaggle; không chạy lại model hoặc unit tests.

| Run | Seed thực tế | Val F1 | Test F1 | Test Exact |
|---|---:|---:|---:|---:|
| 31 | 123 | 0.6879 | 0.6819 | 0.3537 |
| 32 | 2026 | 0.6933 | 0.6904 | 0.3390 |

Gold-Only cùng `pw=0.90, p_w=0.5`, hai seed `123/2026`: Val F1 **`0.6906 ± 0.0038`**, Val Exact `0.3631 ± 0.0118`, Test F1 **`0.6861 ± 0.0060`**, Test Exact **`0.3463 ± 0.0103`** (mean ± sample std, `ddof=1`, checkpoint chọn bằng Val). Chưa có Gold-Only seed 42 ở cấu hình này; không gộp Run 28 (`pw=0.70`) hoặc bộ Gold-Only cũ (`p_w=1.0`).

Run 31 Gold-Only so với Main Run 26 cùng seed 123, `pw=0.90, p_w=0.5`: Val F1 `0.6879` vs `0.6928` (Main hơn `0.49` điểm phần trăm); Test F1 `0.6819` vs `0.7128` (Main hơn `3.08` điểm phần trăm); Test Exact `0.3537` vs `0.4049` (Main hơn `5.12` điểm phần trăm). Đây là một cặp seed; Main seed 2026 chưa có, nên chưa kết luận lợi ích Teacher ổn định qua seed. Không so mean hai nhóm như đối chứng cùng seed vì Main dùng `42/123`, Gold-Only dùng `123/2026`.

Run 32 nguồn [nguyentwinhter/run32-v39-sem1tok-goldonly-pw09-pweight05-17b-s202](https://www.kaggle.com/code/nguyentwinhter/run32-v39-sem1tok-goldonly-pw09-pweight05-17b-s202); seed trong manifest là 2026. Chi tiết: [báo cáo Wave 7](../../../../results/reports/runs/2026-12_v3_9_best_student_ablations.md).
