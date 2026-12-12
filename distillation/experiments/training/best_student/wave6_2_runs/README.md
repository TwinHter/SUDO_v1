# Wave 6 — Hai run bổ sung seed 123

Hai notebook đã điền sẵn Settings, dùng cho Kaggle GPU T4 ×2 (DDP), Internet ON, Run All.

| Run | Notebook | `pw` | `p_w` | Seed train | Seed chọn Teacher | Đối chứng s42 |
|---|---|---:|---:|---:|---:|---|
| 29 | [Run29_V39_Sem1Tok_PW05_PWeight05_17B_s123.ipynb](Run29_V39_Sem1Tok_PW05_PWeight05_17B_s123.ipynb) | 0.50 | 0.5 | 123 | 42 | Run 23 |
| 30 | [Run30_V39_Sem1Tok_PW10_PWeight05_17B_s123.ipynb](Run30_V39_Sem1Tok_PW10_PWeight05_17B_s123.ipynb) | 1.00 | 0.5 | 123 | 42 | Run 27 |

Gắn đúng hai dataset như Wave 5:

- [nhphuoc/data-training](https://www.kaggle.com/datasets/nhphuoc/data-training)
- [nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126](https://www.kaggle.com/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126) — raw GPT0611, không dùng bản K5-gated.

Settings đã điền đường dẫn Gold và Teacher; có cơ chế dò mount `/kaggle/input` như notebook đối chứng. Không cần upload helper hay checkpoint cũ.

Train mới từ `Qwen/Qwen3-1.7B`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` (khớp manifest Run 23/27). Giữ nguyên các cell runtime của đối chứng: NF4 QLoRA r16/alpha32/dropout0.05, 3 epochs, LR2e-4, batch1×accum4×2 GPU (effective batch 8), K1660 MILP dynamic, LDW/FTW/EW=3.0/0.05/0.5, semantic 1-token, hard 3-class CE, Train Swap + Lockstep Sym-TTA. K5, Soup, SAME margin, label smoothing và localization đều tắt như đối chứng.

Output riêng cho từng run:

- Run 29: `/kaggle/working/best_student_w6_r29_pw05_p05_s123`
- Run 30: `/kaggle/working/best_student_w6_r30_pw10_p05_s123`

`RUN_TEST=True`, `PREPARE_ONLY=False`. Giữ selector validation của Wave 5: F1 cao nhất với tie-band 0.001, sau đó Exact rồi later epoch. Test chạy sau khi chọn checkpoint bằng Val. Khi thu kết quả, đối chiếu Gold/Teacher hashes và selection hash với Run 23/27; không chọn lại checkpoint theo Test.

Builder: [build_wave6_2_runs.py](../../../resources/build_wave6_2_runs.py). Chạy từ repo root:

```bash
/opt/anaconda3/bin/python distillation/experiments/resources/build_wave6_2_runs.py
```

Đã kiểm tra tĩnh: compile từng code cell và worker được ghép từ đủ 8 captured cells; literal settings khớp yêu cầu; toàn bộ cell runtime giữ nguyên so với đối chứng; metadata variant/hash đã cập nhật, không có outputs/execution counts. Chưa chạy unit tests, cài dependencies, GPU preflight hoặc training. **Cập nhật 11/12/2026:** Đã thu và curate cả hai run Kaggle. Run 29: best e2, Val/Test `0.7036/0.6970`; Run 30: best e3, Val/Test `0.6990/0.6980`. Metrics, hashes và checkpoint đã được audit trong [báo cáo kết quả](../../../../results/reports/runs/2026-12_v3_9_best_student_ablations.md). Các kiểm tra tĩnh ở trên mô tả lúc chuẩn bị notebook; không chạy lại training khi thu kết quả.
