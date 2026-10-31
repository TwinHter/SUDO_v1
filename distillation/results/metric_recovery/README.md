# Khôi phục báo cáo test Student

Thư mục này sửa báo cáo của các lần chạy bằng notebook Student cũ, khi `MISSING/null` đã bị tính sai như lớp thứ tư. Script chỉ đọc prediction đã lưu và tính lại metric; không nạp model, không dùng GPU và không chạy inference lại.

## Chạy trong repository này

Repository đã có test CSV đúng 410 pair, nên chỉ cần:

```bash
python distillation/results/metric_recovery/rebuild_test_report.py \
  /path/to/test_predictions.json
```

HTML mặc định được ghi cạnh input:

```text
test_predictions_corrected_baseline_metrics.html
```

Chọn output khác:

```bash
python distillation/results/metric_recovery/rebuild_test_report.py \
  /path/to/test_predictions.json \
  --output /path/to/corrected_test_report.html
```

## Chạy trên Kaggle

```bash
python distillation/results/metric_recovery/rebuild_test_report.py \
  /kaggle/input/student-output/test_predictions.json \
  --dataset /kaggle/input/datasets/nhphuoc/data-training \
  --output /kaggle/working/corrected_test_report.html
```

`--dataset` nhận test CSV, thư mục chứa CSV hoặc đường dẫn đọc được bằng `datasets.load_dataset()`. Nếu JSON có `sample_hashes`, script bắt buộc xác nhận đúng dataset và đúng thứ tự trước khi tính. Không nên dùng `--skip-hash-check` trừ khi đã tự kiểm tra dữ liệu.

Script tự đọc `label_format` trong JSON. Nếu file không có metadata này, có thể chỉ rõ:

```bash
--label-format semantic
# hoặc
--label-format numeric
```

## Nội dung HTML

- Accuracy chính trên gold `R1/R2/SAME` và accuracy chẩn đoán có tính `MISSING`.
- Micro, macro-class, macro-aspect và weighted precision/recall/F1.
- Kết quả Overall và riêng cho appearance, aroma, palate, taste.
- TP, FP, FN, TN và one-vs-rest accuracy của từng lớp.
- Confusion matrix tổng và theo từng aspect.
- Pair exact match, số prediction sai format và tối đa 30 pair sai đầu tiên.

Metric chính dùng đúng quy tắc baseline:

- `MISSING/null` không phải lớp thứ tư.
- Gold thuộc `R1/R2/SAME`, prediction missing: FN.
- Gold missing, prediction thuộc `R1/R2/SAME`: FP.
- Gold và prediction đều missing: không tạo TP cho metric chính.
