# Best Student — cấu hình hiện tại (12/12/2026)

Các mẫu V3.9 ngay thư mục này đã cập nhật recipe mới. Các file trong `wave*/`
giữ nguyên cấu hình từng run lịch sử; sáu run đang chuẩn bị ở
[wave9_6_ablation_runs](wave9_6_ablation_runs/README.md).

## Cấu hình chung

- Qwen3-1.7B, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
- Target dùng ` First / Second / Same / Missing` (có leading space),
  ứng với `R1 / R2 / SAME / MISSING` trong kết quả chấm.
- `pw=0.9`, `p_w=0.5`; Presence BCE + Hard 3-class CE.
- TrainSwap OFF; K5, Soup, Ordinal Soft, SAME Margin, localization, label smoothing OFF.
- Main: Sym-TTA ON, K1660, EW0.5, LDW3, standalone format CE weight0.05,
  3 epochs, LR2e-4, effective batch8. EW1 chỉ là run thử Wave9 Run39.
- Không tự bỏ format CE khỏi Main. Wave9 Run35–37 ablate riêng term này;
  prompt/target và evidence-line CE vẫn giữ cấu trúc.

## Notebook ngoài thư mục wave

| Notebook | Vai trò hiện tại |
|---|---|
| [Full Kaggle](SUDO_V3_9_BestStudent_Full_Kaggle.ipynb) | Main, seed42, Sym-TTA ON |
| [GoldOnly Colab](SUDO_V3_9_Sem1Tok_GoldOnly_Colab_s2026.ipynb) | GoldOnly seed2026, K0/EW0, 1 GPU × accum8, recipe NoSwap mới |

Các mẫu Abl1/Abl2/Abl3 ngoài đã được bỏ vì không còn trong kế hoạch hiện tại;
Abl2 trùng Main, còn Abl3 không còn là ablation encoding sau khi chốt semantic labels.
Hai notebook TestOnly đã hoàn tất được bỏ khỏi source hoạt động; link Drive và
kết quả lịch sử vẫn ở `distillation/docs/DRIVE_COLAB_INDEX.md`.
Các file `SUDO_V3_1_New_Kaggle.ipynb` và `SUDO_V3_1_New_Colab_s42.ipynb`
là baseline V3.1 riêng để tái lập, không dùng train recipe Main mới.

## Target và dữ liệu

Khối nhãn luôn theo thứ tự `appearance → aroma → palate → taste`, ví dụ:

```text
appearance= First aroma= Second palate= Same taste= Missing
```

Với Main, chỉ K1660 train pairs được thêm evidence Teacher grounded sau khối nhãn;
GoldOnly không có evidence target. Giá trị từng nhãn/evidence phụ thuộc dữ liệu.
Train và inference dùng chung semantic prompt. Decoder chấm bốn token nhãn với
aspect prefix cố định; F1/Exact không đo khả năng tự sinh format tự do.

Kaggle: GPU T4×2 + Internet, attach `nhphuoc/data-training` và
`nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126` bản raw rồi Run All.
Colab: mount Drive, tự tải cùng hai datasets. Mỗi mẫu dùng OUTPUT_DIR mới có
`noswap_pw09_p05` để tránh cache/checkpoint của recipe cũ.

Builder: `../../resources/build_best_student.py`. Đã đọc/kiểm tra tĩnh cell code,
worker capture và hash; chưa chạy tests, GPU hoặc training.
