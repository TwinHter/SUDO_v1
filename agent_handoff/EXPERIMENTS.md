# Kết quả và cách so sánh

Nguồn Tier1: `distillation/results/reports/SUMMARY_EXPERIMENT_RESULTS.md`;
Tier2: `distillation/results/reports/runs/2026-12_v3_9_best_student_ablations.md`.
Bảng dưới rút từ manifests/report ngày12/12; số chi tiết máy đọc ở `state.json`.

## Main/GoldOnly lịch sử pw0.9/p_w0.5, TrainSwap ON

| Nhóm | Seed | Run | Best ep | Val F1 | Test F1 | Test Exact |
|---|---:|---:|---:|---:|---:|---:|
| Main | 42 | 20 | 3 | 0.6914 | 0.6908 | 0.3488 |
| Main | 123 | 26 | 2 | 0.6928 | 0.7128 | 0.4049 |
| Main | 2026 | 34 | 3 | 0.6986 | 0.6990 | 0.3634 |
| GoldOnly | 42 | 33 | 3 | 0.6969 | 0.6903 | 0.3488 |
| GoldOnly | 123 | 31 | 2 | 0.6879 | 0.6819 | 0.3537 |
| GoldOnly | 2026 | 32 | 2 | 0.6933 | 0.6904 | 0.3390 |

Mean±sample std (ddof1), cùng seed42/123/2026:

| Nhóm | Val F1 | Test F1 | Test Exact |
|---|---|---|---|
| Main | 0.6943±0.0038 | 0.7009±0.0111 | 0.3724±0.0291 |
| GoldOnly | 0.6927±0.0045 | 0.6875±0.0049 | 0.3472±0.0075 |

Main−GoldOnly Test F1 theo seed: +0.05/+3.08/+0.86 điểm phần trăm;
trung bình +1.33 điểm phần trăm. Không nói evidence hoàn toàn vô ích hoặc lợi ích
ổn định lớn: độ lớn dao động giữa seed, n=3, token compute khác nhau.
Run26 là Test single-seed cao nhất của V3.9 đã ghi nhận; không dùng nó để chọn lại
hyperparams. Các kết quả này không được gán cho recipe NoSwap mới.

## Thí nghiệm cũ chỉ dùng làm lịch sử

- Grid pw0.5/0.7/0.9/1.0, p_w0.5 có hai seed42/123. Val F1 mean lần lượt
  0.7006/0.6928/0.6921/0.6971; pw0.7 Val Exact mean0.4036 tốt hơn trong grid.
  Đây không phải lý do mở lại grid đã chốt hoặc chọn theo Test.
- Run17/22 NoSwap dùng p_w1.0, không thay được đối chứng NoSwap p_w0.5 mới.
- Run28 GoldOnly pw0.7 không gộp với GoldOnly pw0.9 thành mean đa seed.
- Baseline V3.1 New ba seed: Test0.6678±0.0056, Exact0.3268±0.0065;
  Val0.6760±0.0003. Không phải recipe Main.
- Ablation format cũ Run4/7 dùng mã A/B/C/D và recipe cũ, không thay Wave9.
- Các kết quả RAG/aspect-wise/Bridge vẫn là bằng chứng lịch sử, không là hướng Main.

Các đoạn ghi chú “còn thiếu seed” trong một wave cũ mô tả thời điểm đó. Kiểm tra
mục mới nhất và manifest trước khi kết luận thiếu/chưa tải.

## Recipe mới NoSwap

Ở snapshot này Main/GoldOnly/NoFormat NoSwap p_w0.5 chưa có kết quả hoàn tất.
Sáu notebook35–40 chỉ ở trạng thái chuẩn bị/review tĩnh; không điền metric dự đoán.
