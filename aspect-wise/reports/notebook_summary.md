# Tổng hợp 3 notebook aspect-wise

## Phạm vi

Tài liệu này tổng hợp 3 notebook:

- `llm-sudo-aspect-wise-multi-task-run-01.ipynb`
- `llm-sudo-aspect-wise-multi-task-run-02.ipynb`
- `llm-sudo-aspect-wise.ipynb`

Tập trung vào:

- ý tưởng và flow ngắn gọn
- kết quả theo confusion matrix
- ghi chú rõ notebook nào có kết quả hoàn chỉnh, notebook nào chưa

Quy ước nhãn trong confusion matrix:

- `review2_better` = `-1`
- `equal_or_unclear` = `0`
- `review1_better` = `1`
- `null` = không đủ bằng chứng cho ít nhất một review ở aspect đó

Hàng = nhãn thật, cột = nhãn dự đoán.

---

## 1. `llm-sudo-aspect-wise-multi-task-run-01.ipynb`

### Ý tưởng

Đây là notebook aspect-wise theo hướng "multi-task" theo nghĩa model không chỉ dự đoán nhãn `-1/0/1/null`, mà còn trả về thêm các `sentence indices` trong `review1` và `review2` dùng làm bằng chứng cho aspect đang xét.

Input được lấy từ:

- CSV `aspect_reviews` đã tách sẵn theo từng aspect
- `retrieval_context` chứa các retrieved examples

Output mỗi mẫu có dạng:

```json
{"review1_indices": [2, 3], "review2_indices": [1], "label": 1}
```

### Flow

1. Đọc CSV aspect-wise, lọc theo danh sách aspect được chọn.
2. Gắn retrieval context cho từng bản ghi.
3. Tạo prompt cho một aspect duy nhất, có kèm few-shot examples và đánh số câu trong review.
4. Fine-tune `Qwen/Qwen2.5-1.5B-Instruct` bằng QLoRA 4-bit.
5. Sau train, chạy inference trên `val` và `test`.
6. Tổng hợp diagnostics: confusion matrix, error type, parse status, per-aspect accuracy.

### Run đã thấy trong notebook

- Run hoàn chỉnh có kết quả: `aspect = ["palate", "taste"]`, `num_examples = 1`, checkpoint `aspect_wise_multi_task_2560_k1_pt`
- Run khác cho `["appearance", "aroma"]` có log train nhưng không có diagnostics/confusion matrix hoàn chỉnh trong notebook

### Kết quả theo confusion matrix

#### Validation

| True \\ Pred | review2_better | equal_or_unclear | review1_better | null |
|---|---:|---:|---:|---:|
| review2_better | 111 | 44 | 18 | 14 |
| equal_or_unclear | 41 | 60 | 63 | 15 |
| review1_better | 1 | 38 | 123 | 15 |
| null | 4 | 10 | 16 | 267 |

Đọc nhanh:

- Model bắt `null` rất tốt: `267/297` đúng.
- `review1_better` cũng khá ổn: `123/177` đúng.
- Lớp yếu nhất là `equal_or_unclear`: chỉ `60/179` đúng.
- Lỗi lớn nhất: `equal_or_unclear -> review1_better` (`63` mẫu).
- Cặp nhầm tiếp theo: `review2_better -> equal_or_unclear` (`44`) và `equal_or_unclear -> review2_better` (`41`).

#### Test

| True \\ Pred | review2_better | equal_or_unclear | review1_better | null |
|---|---:|---:|---:|---:|
| review2_better | 77 | 58 | 21 | 5 |
| equal_or_unclear | 55 | 76 | 85 | 8 |
| review1_better | 8 | 44 | 108 | 11 |
| null | 5 | 8 | 9 | 242 |

Đọc nhanh:

- `null` vẫn là lớp ổn nhất: `242/264` đúng.
- `review1_better` giữ được mức khá: `108/171` đúng.
- `review2_better` giảm rõ: `77/161` đúng.
- `equal_or_unclear` vẫn là nút thắt lớn nhất: `76/224` đúng.
- Lỗi lớn nhất ở test vẫn là `equal_or_unclear -> review1_better` (`85`).
- Model hay "ép" nhãn trung tính thành nhãn có hướng, đặc biệt về `review1_better`.

### Nhận xét ngắn

Notebook này cho thấy khi dùng `1 retrieved example`, mô hình xử lý tốt nhãn `null`, nhưng còn nhầm mạnh giữa `equal_or_unclear` và hai nhãn có hướng, đặc biệt theo chiều `review1_better`.

---

## 2. `llm-sudo-aspect-wise-multi-task-run-02.ipynb`

### Ý tưởng

Cùng ý tưởng và code nền tảng với notebook `(1)`: dự đoán đồng thời:

- nhãn so sánh cho 1 aspect
- vị trí câu làm bằng chứng trong 2 review

Khác biệt chính nằm ở cấu hình chạy thử nghiệm.

### Flow

1. Đọc dữ liệu CSV aspect-wise.
2. Gắn retrieval context.
3. Dùng prompt cho một aspect, có few-shot examples và output JSON có indices + label.
4. Fine-tune Qwen 2.5 1.5B Instruct bằng QLoRA 4-bit.
5. Inference trên `val` và `test`.
6. Vẽ confusion matrix và thống kê lỗi.

### Run đã thấy trong notebook

- Run hoàn chỉnh có kết quả: `aspect = ["appearance", "aroma"]`, `num_examples = 2`, checkpoint `aspect_wise_multi_task_2560_k2_aa`
- Run khác cho `["palate", "taste"]` mới chạy đến phần train, chưa có diagnostics/confusion matrix hoàn chỉnh

### Kết quả theo confusion matrix

#### Validation

| True \\ Pred | review2_better | equal_or_unclear | review1_better | null |
|---|---:|---:|---:|---:|
| review2_better | 89 | 45 | 16 | 6 |
| equal_or_unclear | 34 | 114 | 65 | 18 |
| review1_better | 1 | 23 | 113 | 8 |
| null | 3 | 13 | 6 | 286 |

Đọc nhanh:

- `null` rất mạnh: `286/308` đúng.
- `review1_better` tốt: `113/145` đúng.
- `equal_or_unclear` cải thiện rõ so với notebook `(1)`: `114/231` đúng.
- Lỗi lớn nhất vẫn là `equal_or_unclear -> review1_better` (`65`).
- Nhóm lỗi quanh `equal_or_unclear` vẫn là cụm lỗi trung tâm.

#### Test

| True \\ Pred | review2_better | equal_or_unclear | review1_better | null |
|---|---:|---:|---:|---:|
| review2_better | 80 | 44 | 7 | 6 |
| equal_or_unclear | 38 | 122 | 46 | 8 |
| review1_better | 4 | 41 | 107 | 3 |
| null | 6 | 18 | 8 | 282 |

Đọc nhanh:

- Đây là confusion matrix đẹp nhất trong 2 notebook multi-task đã có kết quả.
- `null`: `282/314` đúng.
- `equal_or_unclear`: `122/214` đúng, đã tốt hơn rõ so với notebook `(1)`.
- `review1_better`: `107/155` đúng.
- `review2_better`: `80/137` đúng.
- Lỗi lớn nhất vẫn là `equal_or_unclear -> review1_better` (`46`), nhưng mức độ đã giảm nhiều.
- Các lỗi đối hướng trực tiếp `review1_better <-> review2_better` rất ít.

### Nhận xét ngắn

Notebook này cho kết quả ổn định hơn notebook `(1)`. Nhìn theo confusion matrix, việc tăng `num_examples` lên `2` đi cùng với:

- giảm nhầm lẫn ở lớp `equal_or_unclear`
- giữ được sức mạnh ở lớp `null`
- ít nhầm trực tiếp giữa hai nhãn đối hướng `review1_better` và `review2_better`

---

## 3. `llm-sudo-aspect-wise.ipynb`

### Ý tưởng

Đây là phiên bản aspect-wise "cơ bản" hơn:

- Mỗi sample gốc được mở rộng thành các instance riêng cho từng aspect.
- Model chỉ dự đoán `label` cho từng aspect.
- Không yêu cầu trả về `sentence indices` làm bằng chứng.

Dạng bài toán:

`(Review1, Review2, aspect_i) -> y_i`

Notebook tự mô tả nó là phiên bản mới so với cách "predict tất cả aspect trong 1 lần sinh". Ở đây nó predict từng aspect một rồi mới có thể ghép ngược lại.

### Flow

1. Đọc JSON retrieval data gốc.
2. Expand mỗi sample thành nhiều instance theo `aspect`.
3. Tạo prompt cho từng aspect, output JSON chỉ gồm `{"label": ...}`.
4. Fine-tune Qwen với LoRA.
5. Nếu chạy xong mới đến bước inference và diagnostics.

### Trạng thái kết quả trong notebook

Notebook không có confusion matrix hoàn chỉnh.

Run hiện trong notebook:

- chọn `aspect = ["palate"]`
- `num_examples = 0`
- `run_inference = False`

Quá trình còn bị dừng bằng `KeyboardInterrupt` trong lúc tạo PEFT/LoRA adapter, nên:

- không có kết quả validation/test
- không có confusion matrix
- không thể đánh giá theo yêu cầu confusion matrix từ notebook này

### Nhận xét ngắn

Notebook này phù hợp để xem baseline aspect-wise chỉ dự đoán label. Tuy nhiên trong bản notebook hiện có, nó chưa tạo ra kết quả cuối cùng để so sánh bằng confusion matrix.

---

## Tổng kết nhanh

- Hai notebook `multi-task` dùng chung hướng tiếp cận: dự đoán `label` kèm `sentence evidence indices`.
- Notebook `(1)` có kết quả hoàn chỉnh cho nhóm `palate + taste` với `num_examples = 1`.
- Notebook `(2)` có kết quả hoàn chỉnh cho nhóm `appearance + aroma` với `num_examples = 2`.
- Trong hai notebook đã có confusion matrix, điểm chung là:
  - `null` là lớp dự đoán tốt nhất
  - `equal_or_unclear` là lớp khó nhất
  - lỗi phổ biến nhất là đẩy nhãn `equal_or_unclear` thành `review1_better`
- `llm-sudo-aspect-wise.ipynb` chưa có kết quả vì run bị ngắt sớm.

Nếu cần, có thể làm thêm một bản tổng hợp dạng bảng so sánh trực tiếp 3 notebook, hoặc tách riêng một file chỉ gồm confusion matrix + nhận xét cho dễ đưa vào báo cáo.
