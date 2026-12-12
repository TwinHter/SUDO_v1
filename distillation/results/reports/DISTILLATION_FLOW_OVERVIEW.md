# SUDO — ba sơ đồ overview cho mentor

Tài liệu gồm đúng **ba sơ đồ độc lập**: **Teacher inference**, **Student train**, **Student validation/test**. Hai sơ đồ Student dùng chung ở mức tổng quan cho Rationale và Label-First; khác biệt giữa hai cách train được giải thích ngắn bên dưới. Format và ví dụ training record nằm sau ba sơ đồ.

Bốn ảnh PNG — ba sơ đồ riêng và một ảnh ghép — được gom trong thư mục [overview-images](stuffs/overview-images/).

Tiêu đề ở đầu từng ảnh: **Teacher inference**, **Student train**, **Student val/test**. Ảnh ghép giữ ba tiêu đề này, không thêm tiêu đề lặp.

Ba ảnh PNG có **cột trái gồm Input template và Output template**, tách khỏi sơ đồ bên phải. Ảnh Teacher có thêm note ngắn giải thích evidence và một ví dụ đúng format. Dùng từ dễ đọc và chỗ trống như `[review text]`, `[evidence]`, `…`; không gắn template Student chung với riêng Label-First hoặc trình bày như prediction đã đo. Dòng bốn labels giữ trên một dòng; evidence có thể xuống dòng để trình bày. Rationale có hai outputs thuộc hai tasks riêng; Label-First nối labels rồi evidence trong một sequence, như ghi chú bên dưới.

## 1. Teacher inference

```mermaid
flowchart LR
    TEACHER_A["INPUT<br/>Review 1 + Review 2<br/>Gold labels: 4 aspects"]

    TEACHER_P["PROMPT<br/>Task and aspect definitions<br/>Output format and word limit<br/>Few-shot examples"]

    TEACHER_A -->|"Input"| TEACHER_T["TEACHER<br/>Inference"]
    TEACHER_P -->|"Instructs"| TEACHER_T

    TEACHER_T -->|"Generates"| TEACHER_E["TEACHER OUTPUT — 4 aspect lines<br/>&lt;aspect&gt;: Review 1: evidence | Review 2: evidence"]

    TEACHER_E -->|"Validate"| TEACHER_Q["QUALITY CHECK<br/>Format · Length · Grounding"]

    TEACHER_Q -->|"Keep valid"| TEACHER_O["STUDENT TARGET<br/>Four Gold labels + evidence"]

    classDef default fill:none,stroke:#555
```

**Notes:**

- **Evidence:** Words or short phrases from each review that describe the requested aspect. Ví dụ minh hoạ format (không phải prediction đã đo):

  ```text
  Example:
  palate: Review 1: silky ; pleasantly smooth | Review 2: NONE
  ```

- Teacher chỉ sinh evidence; Gold labels được giữ nguyên từ dataset gốc, ghép với evidence hợp lệ thành Student target. Reviews là input của Student.
- Mỗi aspect một dòng. `|` phân cách hai reviews; `;` phân cách nhiều evidence chunks trong cùng một review. Dùng `NONE` cho phía thiếu thông tin.
- Grounding kiểm span/từ theo contract của version, không tự chứng minh evidence đầy đủ hay đúng ngữ nghĩa.

---

## 2. Student train

```mermaid
flowchart TB
    OV_ST_I["INPUT<br/>System prompt<br/>Review 1 + Review 2"]
    OV_ST_S["STUDENT + LoRA"]
    OV_ST_TE["TEACHER INFERENCE — OFFLINE<br/>Two reviews + Gold labels"]

    subgraph OV_ST_C["OUTPUT / TARGET"]
        direction LR
        OV_ST_O["STUDENT OUTPUT<br/>Four labels<br/>&lt;aspect&gt;: Review 1: evidence | Review 2: evidence"]
        OV_ST_T["TARGET DATA<br/>Four Gold labels<br/>Teacher evidence for each aspect"]
        OV_ST_O <-->|"Compare"| OV_ST_T
    end

    OV_ST_L["LOSS<br/>L_label + α × L_evidence"]

    OV_ST_I -->|"Input"| OV_ST_S
    OV_ST_S -->|"Predict"| OV_ST_O
    OV_ST_TE -->|"Supply evidence"| OV_ST_T
    OV_ST_C -->|"Compute loss"| OV_ST_L

    classDef default fill:none,stroke:#555
    style OV_ST_C fill:none,stroke:#888
```

**Rationale:** labels và evidence là hai tasks riêng. **Label-First:** labels đứng trước evidence trong cùng sequence. Gold/evidence là targets để tính loss, không nằm trong input; evidence loss chỉ áp dụng cho selected pairs. Công thức cộng loss minh hoạ nhánh V3.1.

Node Teacher inference biểu diễn bước sinh dữ liệu đã chạy trước, không gọi Teacher lại ở mỗi training step. Teacher chỉ sinh evidence; bốn Gold labels trong target được giữ từ dataset gốc.

## 3. Student val/test

```mermaid
flowchart LR
    OV_SE_I["INPUT<br/>System prompt<br/>Review 1 + Review 2"]
    OV_SE_S["TRAINED STUDENT + LoRA"]
    OV_SE_O["MODEL OUTPUT<br/>Four labels<br/>Evidence, if generated"]
    OV_SE_P["EXTRACT LABEL PART<br/>Four predicted labels"]
    OV_SE_T["TARGET DATA<br/>Four Gold labels"]
    OV_SE_M["METRICS<br/>F1 · Accuracy · Precision · Recall<br/>Overall / per aspect"]

    OV_SE_I -->|"Input"| OV_SE_S
    OV_SE_S -->|"Predict"| OV_SE_O
    OV_SE_O -->|"Keep labels"| OV_SE_P
    OV_SE_P -->|"Evaluate"| OV_SE_M
    OV_SE_T -->|"Reference"| OV_SE_M

    classDef default fill:none,stroke:#555
```

Model output và phần được chấm là hai bước riêng: chỉ lấy bốn labels để so với Gold; evidence sinh thêm không đi vào metrics. **Label-First** có thể tiếp tục sinh evidence sau dòng labels, tuỳ EOS/token budget; code lấy dòng labels đầu tiên. **Rationale** chạy task nhãn ở val/test, không chạy thêm task evidence. Không cấp Teacher evidence hoặc Gold vào prompt. Validation chọn checkpoint, test đánh giá checkpoint đã chọn. Hai sơ đồ Student Overall mô tả flow cơ bản, không đưa nhánh bridge riêng vào hình.

---

## Flow templates — tách riêng khỏi sơ đồ

Các template dưới đây rút gọn để review luồng, không phải bản sao đầy đủ system prompt hoặc schema JSONL. Ví dụ reviews, Gold và evidence dùng chung nằm ở phần tiếp theo.

### Teacher inference

```text
MODEL INPUT
System: {teacher_system_prompt}
Few-shot: {example_inputs_and_outputs}
Review 1: {review_1}
Review 2: {review_2}
Gold labels: {four_gold_labels}

MODEL OUTPUT
appearance: Review 1: {evidence} | Review 2: {evidence}
aroma: Review 1: {evidence} | Review 2: {evidence}
palate: Review 1: {evidence_or_NONE} | Review 2: {evidence_or_NONE}
taste: Review 1: {evidence} | Review 2: {evidence}

AFTER QUALITY CHECK
Student target = original Gold labels + accepted Teacher evidence
```

### Student train

```text
MODEL INPUT
System: {student_system_prompt_for_the_task}
Review 1: {review_1}
Review 2: {review_2}

SUPERVISION FROM TEACHER DATA
Label target: {four_original_gold_labels}
Evidence target: {four_teacher_evidence_lines}, if selected

RATIONALE
Label task: input reviews → label output, compared with label target
Evidence task: input reviews → evidence output, compared with evidence target

LABEL-FIRST
One target sequence:
{four_original_gold_labels}
<EVIDENCE>
{four_teacher_evidence_lines}
```

Rationale dùng system prompt tương ứng từng task. Pair không được chọn evidence chỉ nhận label loss; Label-First khi đó cũng không có marker/evidence target. Gold/evidence nằm ở phía target, không thêm vào Student input. Công thức cộng loss ở hình minh hoạ `L_label + α × L_evidence` của V3.1.

### Student validation/test

```text
MODEL INPUT
System: {student_label_task_system_prompt}
Review 1: {review_1}
Review 2: {review_2}

MODEL RESPONSE
{four_predicted_labels}
{optional_evidence_suffix_if_generated}

EXTRACT LABEL PART
{four_predicted_labels}

EVALUATOR REFERENCE — not model input
{four_gold_labels_from_validation_or_test_dataset}
```

Teacher không tham gia val/test. Rationale chạy task nhãn; Label-First có thể sinh evidence suffix nhưng chỉ dòng labels đầu tiên được chấm. Model response trong ví dụ là minh hoạ format, không phải kết quả inference đã đo.

## Ví dụ dùng chung — dữ liệu sau Teacher chuyển cho Student

**Format logic của một training record** — để giải thích input/target, không phải schema JSONL nguyên bản:

```text
reviews:
  review_1: <Review 1>
  review_2: <Review 2>
gold: appearance=<label> aroma=<label> palate=<label> taste=<label>
evidence:
  appearance: Review 1: <chunks or NONE> | Review 2: <chunks or NONE>
  aroma: Review 1: <chunks or NONE> | Review 2: <chunks or NONE>
  palate: Review 1: <chunks or NONE> | Review 2: <chunks or NONE>
  taste: Review 1: <chunks or NONE> | Review 2: <chunks or NONE>
```

**Một ví dụ tổng hợp** để minh hoạ cả R1, R2, SAME và MISSING; không phải một record được trích từ dataset hoặc một prediction đã chạy:

```yaml
reviews:
  review_1: >-
    It pours a clear amber color with an attractive white head.
    The intense citrus aroma is overpowering and unpleasant.
    On the tongue, it feels silky and pleasantly smooth.
    The taste is mainly roasted coffee and dark chocolate.
  review_2: >-
    It pours a hazy amber color with an unappealing flat head.
    The faint citrus aroma is subtle and delightful.
    The taste is mainly grapefruit and pine, with pronounced bitterness.
gold: appearance=R1 aroma=R2 palate=MISSING taste=SAME
evidence: |
  appearance: Review 1: attractive white head | Review 2: unappealing flat head
  aroma: Review 1: intense citrus aroma ; overpowering and unpleasant | Review 2: faint citrus aroma ; subtle and delightful
  palate: Review 1: silky ; pleasantly smooth | Review 2: NONE
  taste: Review 1: roasted coffee ; dark chocolate | Review 2: grapefruit and pine ; pronounced bitterness
```

Mỗi chunk là cụm từ có trong review tương ứng; mọi phía review/aspect của ví dụ dùng không quá6từ, đạt cap12/14từ của V3/V4. `;` phân cách chunks, `|` phân cách hai reviews. Palate giữ evidence của Review1 dù Gold=MISSING vì Review2 thiếu thông tin. Taste=SAME vì hai bên mô tả vị nhưng không xác lập ưu tiên; không tự coi một profile vị ngon hơn profile còn lại.

**Record trên được dùng như sau:**

| Phần trong record | Vai trò khi train Student |
|---|---|
| `reviews` + system prompt tương ứng task | Input model nhận |
| `gold` | Target bốn labels của mọi pair |
| `evidence` | Auxiliary target trên selected pairs; không nối vào input của flow cơ bản |

Rationale dùng hai targets ở hai tasks riêng; Label-First nối target `gold` → `<EVIDENCE>` → `evidence` trên selected pairs. Khi val/test, chỉ `reviews` đi vào prompt; `gold` được evaluator dùng riêng làm reference.

## Định nghĩa Rationale, Label-First và các bước đánh giá

| Sơ đồ | Định nghĩa ngắn | Mục đích |
|---|---|---|
| **Teacher inference** | Teacher lớn, giữ nguyên weights, nhận reviews + Gold rồi sinh evidence cho bốn aspects. | Tạo auxiliary supervision có kiểm tra chất lượng cho Student. |
| **Rationale train** | Một Student học hai tasks riêng: reviews→labels và reviews→evidence; gộp loss để update LoRA. | Chuyển thông tin từ Teacher sang Student qua task evidence, đồng thời giữ task nhãn chính. |
| **Rationale validation/test** | Student chỉ nhận reviews và dự đoán đủ bốn labels. | Chọn checkpoint bằng validation và đo khả năng dự đoán nhãn trên test khi không có Teacher evidence. |
| **Label-First train** | Student sinh một target có labels trước, evidence sau; tính loss trên từng phần. | Học nhãn và evidence trong cùng sequence, giữ nhãn là phần output đầu tiên. |
| **Label-First validation/test** | Student nhận reviews; evaluator lấy bốn labels ở đầu response. | Đánh giá cùng bài toán nhãn với Rationale, không chấm chất lượng evidence. |

Thứ tự bốn aspects: **appearance, aroma, palate, taste**. R1/R2: Review1/Review2 được ưu tiên; SAME: có evidence ở cả hai nhưng không xác lập ưu tiên; MISSING: ít nhất một bên thiếu evidence đủ cho aspect. Công thức train `L_label + α × L_evidence` ở sơ đồ Student tương ứng nhánh V3.1. Cách tổ chức loss và các sơ đồ Rationale/Label-First chi tiết theo từng version nằm ở `DISTILLATION_FLOW_DETAILED.md`.

---
