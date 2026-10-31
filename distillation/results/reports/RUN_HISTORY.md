# Báo cáo từng lần chạy — lịch sử tháng 09/2026

Gom tài liệu ngày 16/10/2026.

Các snapshot lịch sử được gom nguyên nội dung theo lần chạy. Evaluator và contract khác nhau giữa các snapshot; không so trực tiếp F1 nếu chưa đối chiếu semantics. Bảng kết quả đã chuẩn hóa và tổng hợp nằm trong ../EXPERIMENT_RESULTS_SUMMARY.md.

- [Student snapshot 16/09/2026](#student-2026-09-16)
- [Teacher snapshot 17/09/2026](#teacher-2026-09-17)
- [Hard Student snapshot 25/09/2026](#hard-2026-09-25)
- [Student evidence 29/09/2026](#student-2026-09-29)


---

<a id="student-2026-09-16"></a>

## Student snapshot 16/09/2026

## Tóm tắt output Student Qwen3-1.7B

Nguồn: `distillation/results/student/qwen3-1.7b_nf4_semantic_2026-09-16.ipynb`. Chỉ đọc output được lưu trong notebook; file nguồn giữ nguyên. Không chạy lại inference/train để tổng hợp.

### Trạng thái thực tế trong file

- `rationale`: hoàn tất 2 epochs và inference test trên 410 review pairs.
- `label_first`: log dừng ở 415/830 optimizer steps, chuẩn bị validation cuối epoch 1. Chưa có validation/test của strategy này trong output đã lưu; không kết luận session Kaggle đã lỗi hoặc vẫn đang chạy chỉ từ snapshot.
- `pgkd`: không được chọn.
- Cell comparison cuối chưa có output. Metrics rationale test nằm giữa output dài của cell chạy strategies, trước phần `TRAIN label_first`.

### Cấu hình đã chạy

| Tham số | Giá trị |
|---|---|
| Student | Qwen/Qwen3-1.7B |
| Teacher JSONL | teacher_full_Qwen3-8Bsemantic_150926.jsonl, 3320 mẫu khớp |
| Label format | semantic, chấm cả R1/R2/SAME/MISSING |
| GPU / quantization | T4 ×2, 4-bit NF4, DDP |
| Strategies / epochs | rationale=2, label_first=2 |
| Train / validation / test | 3320 / 420 / 410 pairs |
| Batch/GPU × accumulation × GPU | 1 ×4 ×2 =8 |
| Learning rate | 2e-4 |
| LoRA | r=16, alpha=32, dropout=0.05 |
| Student input / total train tokens | 2048 / 2560 |
| Review cap | 1000 ký tự/review |
| Eval batch / max new tokens | 1 / 250 |
| Loss samples | None: tính CE trên toàn bộ split |
| Seed | 42 |

Đây là output từ bản notebook cũ dùng Teacher JSONL trước khi sửa pipeline v3. Không coi các số dưới đây là kết quả của Teacher/Student mới giữ review đầy đủ.

### Kết quả rationale

| Split | Accuracy ≈ / Micro P=R=F1 | Macro-class P | Macro-class R | Macro-class F1 | Macro-aspect P | Macro-aspect R | Macro-aspect F1 | Gold-label CE | Invalid pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation epoch 1 | 0.6262 | 0.5573 | 0.5983 | 0.5339 | 0.6015 | 0.5770 | 0.5212 | 0.2349 | 0 |
| Validation epoch 2 | 0.6655 | 0.6276 | 0.6245 | 0.6239 | 0.6249 | 0.5980 | 0.6006 | 0.2179 | 0 |
| Test, best adapter | 0.6695 | 0.6293 | 0.6379 | 0.6319 | 0.6312 | 0.6216 | 0.6156 | 0.2056 | 0 |

Accuracy chưa được code cũ in riêng. Vì mỗi aspect là phân loại một nhãn và micro P/R/F1 tính trên toàn bộ bốn lớp, accuracy bằng micro F1 theo cách chấm này; số trong bảng là giá trị suy ra từ log đã làm tròn, không phải số raw được export. Pair exact match (đúng cả bốn nhãn của một pair) không suy ra được từ overall micro F1.

- Validation macro-class F1 tăng từ 0.5339 lên 0.6239, tăng 0.0900; epoch 2 được chọn.
- Test macro-class F1 0.6319, gần best validation 0.6239; không đủ dữ liệu nhiều seeds để kết luận độ ổn định.
- `invalid=0` chỉ nói output parse được, không xác nhận nội dung explanation đúng.

### Runtime và memory

| Giai đoạn | Prediction time (s) | Pairs/s | Gold CE time (s) | Peak allocated, max/device (GB) | Peak reserved, max/device (GB) | RAM worker sum (GB) |
|---|---:|---:|---:|---:|---:|---:|
| Validation epoch 1 | 460.27 | 0.91 | 228.44 | 3.18 | 12.61 | 8.14 |
| Validation epoch 2 | 505.25 | 0.83 | 228.38 | 3.18 | 12.61 | 8.14 |
| Test | 495.00 | 0.83 | 219.98 | 2.56 | 5.21 | 6.15 |

Rationale train: 1660 optimizer steps, runtime **25839.56 s ≈ 7 giờ 10 phút 40 giây**, mean training loss **0.32317**, train samples/s **0.514**, train steps/s **0.064**. Trainer runtime bao gồm callbacks validation, không chỉ thời gian update weights. Test prediction khoảng 8 phút 15 giây, cộng CE khoảng 3 phút 40 giây; tổng wall time còn có load model/worker và chưa được in trong log này.

Memory train được code cũ in GPU 0 allocated/reserved 3.184/12.607 GB, GPU 1 3.165/5.215 GB; code cũ reset peak khi validation nên đây không phải phép đo peak toàn bộ train đáng tin cậy. Notebook mới tích lũy peak từ các giai đoạn train trước mỗi validation, rồi reset khi quay lại train.

VRAM overall là giá trị lớn nhất trên một GPU, không cộng VRAM hai GPU. RAM là RSS tiến trình worker cộng lại, không phải tổng RAM máy hoặc peak RAM toàn session.

### Chưa có đủ số liệu từng aspect

Log cũ chỉ in overall và macro-aspect trung bình, không in precision/recall/F1 riêng appearance/aroma/palate/taste. Các file Student `metrics.json` và `test_predictions.json` chưa có trong thư mục output hiện tại. Hai random predictions không đủ để tái tính metrics cho 410 pairs, nên không suy đoán số từng aspect.

Code cũ đã ghi breakdown vào `/kaggle/working/sudo_student/semantic/rationale/metrics.json`. Nếu output session còn được lưu trên Kaggle, có thể lấy file đó để đọc các PRF riêng từng aspect; muốn tính pair exact match hoặc kiểm tra đầy đủ predictions thì dùng thêm `test_predictions.json` cùng dataset tương ứng. Không cần train lại để đọc metrics đã lưu.

### Notebook gốc đã được sửa để kết quả dễ tìm

`distillation/experiments/training/SUDO_Student_Legacy.ipynb` hiện:

- Hiển thị progress tổng optimizer steps ở notebook; log worker chi tiết vào `train.log` thay vì tràn màn hình.
- Hiển thị bảng overall và từng aspect sau mỗi validation epoch và test: accuracy, micro/macro-class precision/recall/F1, support, invalid labels; thêm pair exact match và weighted PRF tổng.
- Hiển thị bảng inference time, throughput, CE time, VRAM/RAM và chi tiết từng GPU. Không thêm model audit hoặc inference chỉ để dựng bảng.
- Full prompt/prediction/gold vẫn có cho 1–2 mẫu ngẫu nhiên, đặt trong mục mở rộng để không che bảng.
- Lưu JSON/CSV/HTML từng epoch ngay khi validation hoàn tất; test có `test_report.html` và các CSV. Lịch sử validation và best adapter vẫn giữ trong manifest.
- Cell cuối có bảng comparison overall, per-aspect và runtime riêng.

PRF hiện tính trên bốn lớp, có MISSING/null. Notebook tham khảo `wup-wordnet/notebooks/phuoc/28-06-full.ipynb` loại MISSING khỏi tập lớp PRF; vì vậy không so trực tiếp F1 hai notebook nếu chưa thống nhất cách chấm. Bản sửa giữ cách chấm bốn lớp của Student đã chạy, chỉ bổ sung metrics và cách trình bày.


---

<a id="teacher-2026-09-17"></a>

## Teacher snapshot 17/09/2026

## Kiểm tra Teacher v3 và ghép dữ liệu Student

### Kết quả

Nguồn thực tế trong workspace: `distillation/results/archive/teacher/qwen3-8b_nf4_semantic_v3_2026-09-17`.

- Request: **3.320 ID**, mỗi GPU 1.660.
- Accepted: **3.210 ID duy nhất (96,69%)**; không trùng ID; sample_hash và prompt_hash khớp request.
- Quality review: **110 ID duy nhất (3,31%)**: 55 có UNSUPPORTED, 55 lỗi format. Không giao với accepted.
- Hợp accepted + quality review đủ ID 0–3319: **Teacher đã xử lý hết**, nhưng không phải tất cả mẫu được chấp nhận để train.
- Accepted đều có EOS và đủ bốn rationale; input lớn nhất 1.515 token, output lớn nhất 203 token, dưới giới hạn 2.048/384.

**Chất lượng nội dung chưa ổn định.** `quality_status=accepted` và `format_eos_v1` chỉ kiểm tra cấu trúc/kết thúc, không xác nhận rationale đúng. Không dùng model audit, không gọi thêm GPU.

### Đọc thủ công 20 mẫu ngẫu nhiên

Lấy bằng `random.Random(42).sample(accepted_records, 20)` theo thứ tự file nguồn. Cả 20 mẫu có ít nhất một vấn đề về evidence, so sánh hoặc giải thích nhãn. Đây là nhận xét thủ công trên 20 record, **không phải tỷ lệ lỗi đo trên toàn bộ 3.210 mẫu hoặc tất cả aspect**; không nên kết luận tỷ lệ lỗi toàn bộ corpus là 100%.

| ID | Ví dụ vấn đề |
|---|---|
|2105|Gold aroma=R1 nhưng rationale kết luận aroma “equal”; gán carbonation cho cả hai dù R1 không nêu.|
|928|Aroma dùng “aftertaste” làm evidence; palate phủ nhận smoothness dù R2 có “smooth”.|
|206|Taste nói cả hai thiếu dù R1 có “Slightly metallic taste”; chỉ R2 thiếu là đủ để MISSING.|
|2963|Appearance nói cả hai có foam dù R2 không nêu foam.|
|2326|Taste gán “chemical” và “crisp” cho cả hai, thực tế chỉ R2 có; palate bỏ qua “not watery”.|
|2072|Appearance thêm clarity không có; taste nói cả hai thiếu dù R1 có “outstanding almost smoky”.|
|1882|Aroma nói cả hai thiếu dù R1 có “Smell was of yeast, cloves, perhaps a little banana”.|
|1172|Appearance phủ nhận golden color/head của R1; taste bịa quote “bitterness” của R2.|
|2921|Palate phủ nhận “Creamy”/“good body” của R1; taste=R2 nhưng không giải thích vì sao ưu tiên R2.|
|852|Aroma lấy citrus từ taste của R1; appearance ưu tiên vì thêm lacing thay vì sentiment.|
|2413|Appearance nói cả hai thiếu dù R2 có “Copper in color, not a lot of head”.|
|2955|Appearance nói cả hai mô tả head dù R1 không có; palate coi body chưa đủ evidence.|
|1303|Palate phủ nhận “smooth” và “fizzy”; taste ưu tiên mức độ đầy đủ của mô tả.|
|726|Aroma phủ nhận wheat maltiness/bubble gum/clove/banana/coriander của R1; palate bỏ qua “syrupy” của R2.|
|1687|Taste gán fruity notes/sweet malt cho cả hai; palate yêu cầu thêm thuộc tính dù R2 đã có lighter bodied.|
|251|Gold appearance=R2 nhưng rationale lại nói head của R2 “less impressive”.|
|262|Appearance phủ nhận chunky head/deep orange của R1; palate phủ nhận clean mouthfeel của R1.|
|246|Taste gán refreshing/dry aftertaste/finish cho cả hai dù R2 không có.|
|780|Aroma nói R1 thiếu chi tiết dù có sour bouquet/honey/hops; appearance bỏ qua burgundy hue của R2.|
|1840|Palate nói cả hai có mouthfeel dù R2 không nêu; taste phủ nhận chocolate của R1 dù có “choclate come out”.|

Một số gold có thể khó hỗ trợ theo văn bản; kiểm tra này không tự sửa gold. Những vấn đề trên có thể thấy trực tiếp từ rationale và review, không cần suy lại nhãn từ rating.

### Script và file đã ghép

Script: `distillation/tools/merge_teacher_outputs.py` (Python chuẩn, không cần cài thư viện).

```bash
python distillation/tools/merge_teacher_outputs.py \
  distillation/results/archive/teacher/qwen3-8b_nf4_semantic_v3_2026-09-17 \
  --expected-count 3320
```

Hoặc chỉ định file đầu ra:

```bash
python distillation/tools/merge_teacher_outputs.py /path/to/aspect_specific_v3 \
  --output /path/to/export/teacher_full_Qwen3-8Bsemantic_170926.jsonl \
  --expected-count 3320
```

Script đọc Teacher JSONL trong một folder, bỏ requests/quality_review/thư mục merged_teacher_output; kiểm tra cùng experiment, ID/hash khi trùng, và điều kiện accepted/format/EOS/rationale v3. Giữ nguyên toàn bộ metadata cần cho Student; sắp theo ID; ghi JSONL và `.merge_report.json`. Không sửa dữ liệu nguồn, không sửa rationale, không xác minh nội dung bằng model. Chọn output riêng, không ghi đè file nguồn; nếu đã có output trong folder nguồn thì script báo lỗi để tránh nhập lại chính output đó.

File đã tạo:

`distillation/results/archive/teacher/qwen3-8b_nf4_semantic_v3_2026-09-17/merged_teacher_output/teacher_full_Qwen3-8Bsemantic_170926.jsonl`

Có **3.210 record**. Dù nguồn hiện tại đã có một file canonical hợp hai GPU, script vẫn tạo bản xuất riêng và kiểm tra lại. `missing_count=110` trong report nghĩa là thiếu accepted, không phải chưa xử lý; `unprocessed_count=0`.

### Đưa lên Kaggle để train

Upload file JSONL đã ghép thành Kaggle Dataset, attach vào Student, rồi đặt:

```python
LABEL_FORMAT = ["semantic"]
TEACHER_FULL_PATH = "/kaggle/input/datasets/<owner>/<dataset>/teacher_full_Qwen3-8Bsemantic_170926.jsonl"
RUN_STRATEGIES = ["rationale", "label_first"]
```

Giữ DATASET_PATH trỏ đến dữ liệu SUDO gốc và contract `aspect_specific_v3`. Student còn đối chiếu gold/sample_hash với dữ liệu train; với cùng dữ liệu dự kiến import 3.210/3.320 rationale.

- `rationale`: giữ 3.320 mẫu gold-label; chỉ dùng 3.210 mẫu có rationale được chấp nhận cho nhánh rationale.
- `label_first`: dùng 3.210 mẫu đủ bốn rationale; bỏ 110 mẫu không có accepted rationale.
- `pgkd`: file full này không thay thế Teacher hard; cần baseline checkpoint và pipeline hard riêng.

**File tương thích kỹ thuật để train, nhưng chưa thể gọi rationale là sạch.** Có thể chạy thử nghiệm với dữ liệu này; trước khi coi là supervision chất lượng cao cần xử lý các lỗi nội dung nêu trên. File ghép không loại tự động 20 mẫu review: bỏ riêng vài mẫu không giải quyết lỗi có thể có ở phần còn lại.


---

<a id="hard-2026-09-25"></a>

## Hard Student snapshot 25/09/2026

## Phân tích kết quả Student Hard — 2026-09-25

### Kết luận

Run hard learning bị **catastrophic forgetting**. Checkpoint đầu vào và file Teacher đúng. Nguyên nhân chính là target partial-aspect bị lệch mạnh về `SAME` và khác môi trường inference đủ bốn aspect. Kết quả một epoch cũng đã thấp, vì vậy số epoch không phải nguyên nhân gốc; hướng tiếp theo dùng hai epoch nhưng thay đổi cách tạo training examples.

### Kết quả chính

So sánh dùng cách tính metric chuẩn: chỉ chấm ba lớp `R1`, `R2`, `SAME`; `MISSING` không phải class.

| Metric test | Baseline e3 | Sau hard | Thay đổi |
|---|---:|---:|---:|
| Macro-class F1 | 0.6183 | 0.4354 | -0.1829 |
| Micro F1 | 0.6149 | 0.4515 | -0.1634 |
| Accuracy trên gold không missing | 0.6121 | 0.4492 | -0.1629 |
| Pair exact match | 0.3000 | 0.1268 | -0.1732 |
| Gold-label CE | 0.1970 | 0.2881 | +0.0912, xấu hơn |

Tất cả aspect đều giảm macro-class F1:

| Aspect | Baseline e3 | Sau hard | Thay đổi |
|---|---:|---:|---:|
| appearance | 0.6370 | 0.4593 | -0.1777 |
| aroma | 0.6635 | 0.4754 | -0.1881 |
| palate | 0.5659 | 0.3718 | -0.1941 |
| taste | 0.5910 | 0.4199 | -0.1711 |

Đây là suy giảm toàn mô hình, không phải lỗi riêng một aspect.

### Bằng chứng về nguyên nhân

#### 1. Run thực tế không dùng settings đã dự kiến

Worker đã chạy với:

```python
HARD_LABEL_FRACTION = 0.6
TRAIN["epochs"] = 3
TRAIN["learning_rate"] = 1e-4
```

Do đó run dùng 60% partial-label và 40% rationale. Ba epoch làm model tiếp xúc thêm với phân bố lệch, nhưng kết quả epoch 1 đã thấp nên không xem số epoch là nguyên nhân gốc. Thiết kế mới sẽ chạy hai epoch.

#### 2. Tập hard lệch mạnh về `SAME`

Trong 1.661 aspect target được chấp nhận:

| Gold target | Số lượng | Tỷ lệ |
|---|---:|---:|
| SAME | 867 | 52.2% |
| R1 | 381 | 22.9% |
| R2 | 374 | 22.5% |
| MISSING | 39 | 2.3% |

Trong test, gold `SAME` chỉ chiếm 438/1.640 = 26.7%. Tập hard có tỷ lệ `SAME` gần gấp đôi phân bố test.

Dự đoán test thay đổi đúng theo độ lệch này:

| Prediction | Baseline e3 | Sau hard |
|---|---:|---:|
| R1 | 22.4% | 9.3% |
| R2 | 18.9% | 15.8% |
| SAME | 22.9% | 39.2% |
| MISSING | 35.9% | 35.6% |

Model không mất khả năng sinh format; nó học quá mạnh rằng các lỗi khó thường có đáp án `SAME`.

#### 3. Partial-aspect target khác môi trường inference

Toàn bộ 2.098 training examples là hard examples:

- 1.259 partial-label examples;
- 839 partial-evidence examples;
- 0 full-label replay examples từ tập train gốc.

Phần lớn hard record chỉ có một aspect sai (912/1.259 record được chấp nhận). Model chủ yếu học prompt partial-output, trong khi validation và test yêu cầu output cả bốn aspect.

Nếu mỗi hard sample được train lại đủ bốn gold labels, 1.355 samples tạo ra 5.420 label targets với phân bố:

| Full-four target | Số lượng | Tỷ lệ |
|---|---:|---:|
| SAME | 1.777 | 32.8% |
| MISSING | 1.429 | 26.4% |
| R1 | 1.108 | 20.4% |
| R2 | 1.106 | 20.4% |

Phân bố này cân bằng hơn nhiều so với partial targets có 50.6% `SAME`. Trong 5.420 labels, chỉ 1.800 là aspect baseline đã đoán sai; 3.620 labels còn lại (66.8%) là aspect baseline đã đoán đúng. Chúng đóng vai trò replay ngay trong hard samples và giúp giữ hành vi cũ.

Đối chiếu với 3.210 Teacher records đại diện cho full train, phân bố tham chiếu là `R1=19.4%`, `R2=18.2%`, `SAME=24.6%`, `MISSING=37.8%`. Full-four hard target vẫn hơi dư `SAME` và thiếu `MISSING`, nhưng độ lệch nhỏ hơn rất nhiều so với partial target.

#### 4. Objective lệch đã gây giảm ngay từ epoch đầu

Đây là fine-tune tiếp một LoRA adapter đã hội tụ trên dữ liệu chọn theo lỗi. Training loss giảm, còn validation CE tăng:

| Epoch | Validation macro-class F1 | Gold-label CE |
|---|---:|---:|
| 1 | 0.4084 | 0.2783 |
| 2 | 0.4308 | 0.2791 |
| 3 | 0.4505 | 0.3376 |

Epoch 1 đã thấp nên giảm số epoch xuống một không giải quyết được objective sai. Epoch 3 tốt nhất trong ba epoch hard theo F1, nhưng cả ba đều thấp hơn baseline. Callback chỉ so các epoch hard với nhau; nó không đánh giá baseline trước train và không từ chối checkpoint thấp hơn baseline.

#### 5. Độ dài Teacher rationale không phải vấn đề chính

Thống kê toàn bộ 3.210 Teacher records:

| Aspect | Median từ | P95 | Max |
|---|---:|---:|---:|
| appearance | 14 | 23 | 34 |
| aroma | 12 | 22 | 33 |
| palate | 11 | 20 | 34 |
| taste | 15 | 25 | 35 |

Tổng bốn rationale có median 53 từ, p95 84 từ và max 123 từ. Run thực tế ghi nhận target dài nhất 138 tokens và không có target nào bị cắt. Vì vậy rationale hiện tại đủ ngắn để Qwen3-1.7B học; không có bằng chứng model thất bại vì độ dài.

Vấn đề phụ nằm ở nội dung Teacher v3. Trong 1.661 rationale aspect được dùng:

- 68.0% chứa trực tiếp `R1`, `R2`, `SAME` hoặc `MISSING`;
- 27.9% chứa từ kết luận như `better`, `same`, `advantage`, `stronger`;
- độ dài median 16 từ, p95 24 từ, max 35 từ.

Đây là Teacher contract v3 nên bộ lọc hiện tại cho phép. Nó không vi phạm contract v3, nhưng không phù hợp mục tiêu evidence-only đã thống nhất sau đó. Với tỷ lệ 40% evidence examples, tín hiệu phụ này quá lớn cho một adapter nhỏ đang tiếp tục học.

#### 6. Label correction đang phụ thuộc không cần thiết vào Teacher rationale

Mining tìm được 1.355 hard samples, nhưng chỉ 1.259 được dùng. Có 96 sample bị bỏ vì Teacher thiếu record hoặc rationale bị bộ lọc từ chối. Các sample này vẫn có gold label hợp lệ và lẽ ra vẫn được dùng cho partial-label training; chỉ phần evidence của chúng cần bị loại.

### Các phần đã hoạt động đúng

- Baseline checkpoint đúng: hash thực tế và `baseline_key` đều là `b6fe44d2aa63de24`.
- Dataset đúng: `data_hash=6d09d2a4b1fcef2a`.
- Teacher join kiểm tra ID, sample hash, gold và contract.
- Baseline mining không có parse failure.
- Không có input hoặc target nào bị cắt; input max 1.160 < 1.536, tổng max 1.165 < 1.792.
- DDP hai GPU và effective batch size 8 hoạt động đúng.
- Test chỉ có 2 pair invalid, không đủ giải thích mức giảm lớn.
- Mismatch liên quan `MISSING` đã được đưa vào hard samples đúng yêu cầu.

### Thiết kế đã điều chỉnh cho lần chạy tiếp theo

1. Một sample được xem là hard nếu sai ít nhất một trong bốn aspect, bao gồm mismatch `MISSING`.
2. Mỗi hard sample dùng đúng full-label system/user prompt như inference và target đủ bốn gold labels. Không dùng partial-label prompt nữa.
3. Giữ toàn bộ 1.355 hard samples ở thử nghiệm đầu. Đây là 40.8% của 3.320 train pairs và không quá lớn. Với hai epoch, effective batch 8, phần label chỉ cần khoảng 339 optimizer steps.
4. Việc full-four target đã giảm `SAME` từ 50.6% xuống 32.8% và tạo 66.8% correct-aspect replay. Vì vậy không cắt hard set chỉ theo số lượng.
5. Cân bằng mà vẫn giữ đủ samples bằng per-example loss weight. Tính phân bố bốn gold labels trên toàn train làm reference, rồi gán trọng số sample từ trung bình các tỷ lệ `p_train(label) / p_hard(label)` của bốn aspect; chuẩn hóa mean=1 và clip trong `[0.5, 2.0]`. Sample nhiều `SAME` được giảm nhẹ, sample chứa `MISSING` được tăng nhẹ. Log phân bố và tổng trọng số thực tế trước train.
6. Nếu buộc phải cap vì runtime, giữ toàn bộ sample sai từ hai aspect trở lên (384 samples), rồi lấy stratified sample từ 971 sample sai một aspect theo `(wrong aspect, gold label)`. Không chỉ lấy các sample sai nhiều vì nhóm này có thể chứa outlier hoặc label khó/nhiễu.
7. Tách label training khỏi Teacher join: đủ 1.355 hard samples luôn được dùng cho full-label training; Teacher chỉ quyết định rationale example nào hợp lệ.
8. Evidence cũng dùng prompt và target đủ bốn aspect để tránh thêm một task partial-output. Với Teacher v3 hiện tại, khởi đầu bằng 80–90% full-label và 10–20% evidence. Không cần loại vì độ dài; ưu tiên lọc label/kết luận trong nội dung.
9. Train hai epoch. Đánh giá validation sau từng epoch và so với baseline trước hard training; giữ baseline nếu cả hai epoch đều thấp hơn.
10. Learning rate nên thử `2e-5` trước cho continued LoRA fine-tuning; `1e-4` vẫn có rủi ro cập nhật quá mạnh trên tập được chọn theo lỗi.


---

<a id="student-2026-09-29"></a>

## Student evidence 29/09/2026

## Student Qwen3-1.7B — Teacher 8B evidence

Nguồn Kaggle: `nguyentwinhter/student-evidence-1-7b`. Run hoàn tất 3/3 epoch, 1.779 optimizer steps và test đủ 410 pairs. Checkpoint epoch 3 được giữ vì có validation macro-class F1 cao nhất.

### Cấu hình và training

- Student: `Qwen/Qwen3-1.7B`, LoRA r=16/alpha=32/dropout=0.05, NF4 4-bit.
- 2 GPU, batch hiệu dụng 8; 4.743 training examples; learning rate 2e-4.
- Runtime: 6.91 giờ; train loss cuối: 0.4834.
- Peak mỗi GPU: allocated 5.159 GB; reserved 14.074 GB.

| Epoch | Val accuracy | Val micro F1 | Val macro-class F1 | Pair exact | Gold CE |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.5712 | 0.6028 | 0.6064 | 0.3048 | 0.2237 |
| 2 | 0.6419 | 0.6590 | 0.6648 | 0.3476 | 0.1986 |
| 3 | 0.6605 | 0.6752 | 0.6822 | 0.3690 | 0.2406 |

Epoch 3 tốt nhất theo macro-class F1; epoch 2 có Gold CE thấp nhất. Tiêu chí chọn hiện tại là macro-class F1.

### Test

- Accuracy theo evaluator hiện tại: **0.6798**; accuracy tính cả MISSING: **0.7634**.
- Micro precision/recall/F1: **0.6786 / 0.6798 / 0.6792**.
- Macro-class precision/recall/F1: **0.6921 / 0.6797 / 0.6848**.
- Macro-aspect precision/recall/F1: **0.6878 / 0.6755 / 0.6800**.
- Pair exact match: **0.3561**; invalid predictions: **0**.
- MISSING: 530 true matches excluded theo evaluator; 48 false positives.

| Aspect | Accuracy | Micro F1 | Macro-class F1 |
|---|---:|---:|---:|
| Appearance | 0.7138 | 0.7085 | 0.7137 |
| Aroma | 0.7131 | 0.7131 | 0.7153 |
| Palate | 0.6133 | 0.6066 | 0.6124 |
| Taste | 0.6667 | 0.6720 | 0.6786 |

`palate` là aspect yếu nhất. Cả 410 prediction đều parse đúng, có sample hash duy nhất và không có output malformed.

Test prediction mất 456.5s (0.90 pairs/s); tổng wall time gồm load model và Gold CE là 610.8s. Peak inference allocated/reserved là 2.720/4.426 GB mỗi GPU; RAM worker cộng lại 6.080 GB.

### Artifact giữ lại

- `checkpoint-e3/`: checkpoint LoRA đầy đủ cùng trainer state để inference hoặc tiếp tục Hard Stage 2.
- `test_report.html`, `metrics.json`, các CSV và `test_predictions.json`: kết quả test chi tiết.
- `manifest.json`, `validation_history.csv`, `train_metrics.jsonl`: lịch sử training/validation.
- `train_examples.json`: đúng tập supervision đã dùng cho run.
- `SHA256SUMS.txt`: checksum toàn bộ artifact được curate.

Không so trực tiếp với output notebook cũ nếu evaluator MISSING hoặc preprocessing khác nhau.
