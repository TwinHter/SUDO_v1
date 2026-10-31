# SUDO distillation — Input, output và luồng dữ liệu từng implementation

Đối chiếu **code thực tế ngày 23/10/2026**, gồm 22 notebooks trong `distillation/experiments/` và các module được nhúng vào notebooks. Tài liệu trình bày phương pháp, không dùng tên kernel để suy đoán model/source và không xem cấu hình đề xuất là kết quả đã chạy.

Phạm vi: Teacher V1/Legacy, V2, V3, V4; Student Rationale và Label-First V1, V2, V3, V3.1, V4, V5, V6, V6.1; thêm Soft-label KD V2 và Hard V2 để bao quát các thuật toán distillation có trong source. Baseline chỉ dùng làm mốc `reviews → Gold labels`. Kế hoạch aspect-wise dài chưa triển khai không được mô tả như thuật toán đang chạy.


## Cách đọc các sơ đồ chi tiết

- **Mỗi luồng là một sơ đồ độc lập**; không ghép Teacher, train và val/test vào một hình duy nhất. Các nhánh enhancement cũng tách riêng.
- Các box không tô màu; mọi mũi tên có nhãn ngắn. Output và Target đặt trong cùng khung comparison; Teacher/original dataset được ghi là nguồn target.
- **Prompt input ≠ target continuation.** Student label task nhận system/instruction và hai reviews. Gold và Teacher evidence chỉ giám sát target, trừ **bridge train input** được đánh dấu riêng ở mục 10.
- CE dùng logits trên target tokens dưới teacher forcing; F1/accuracy dùng labels đã generate. Hai lượt evaluation được vẽ riêng để không hiểu nhầm CE tính từ predicted strings.
- Công thức `L_label + α × L_evidence` chỉ áp dụng trực tiếp V3.1; weighted-token V2/V3 và section-normalized V4 được trình bày riêng. Khoảng 70% pairs không evidence là ví dụ selection V3.1, không phải quy tắc chung cho append-mix versions.
- Các templates chỉ giữ nội dung phương pháp, không hiển thị role/task tags nội bộ. Source notebooks không thay đổi.

## 1. Dữ liệu, nhãn và ranh giới thông tin

### 1.1 Một sample là gì?

Dataset có **3.320 train pairs, 420 validation pairs, 410 test pairs**. Một pair gồm hai beer reviews của cùng một người và bốn Gold labels, không phải bốn samples độc lập.

```text
Raw row:
reviewText_1 = văn bản Review 1
reviewText_2 = văn bản Review 2
appearance, aroma, palate, taste = bốn nhãn do dataset cung cấp

Prepared row:
id          = index trong split
sample_hash = hash hai reviews và bốn Gold labels
input       = "Review 1:\n...\n\nReview 2:\n..."
gold        = "appearance=... aroma=... palate=... taste=..."
```

`id` không đủ để join khác dataset/split; importer kiểm `sample_hash`, Gold và contract theo nhánh. Hash không phải input ngôn ngữ cho model. Đối với cấu hình đang dùng, giữ review đầy đủ; nếu đặt `max_review_chars` thì input sẽ khác và cần báo rõ trong thí nghiệm.

| Aspect | Nội dung |
|---|---|
| appearance | Màu, độ trong, head/foam, lacing |
| aroma | Mùi, nose và các nốt hương |
| palate | Mouthfeel, body, carbonation, smoothness, texture |
| taste | Vị, sweetness, bitterness, aftertaste, finish |

| Semantic | Numeric | Ý nghĩa |
|---|---|---|
| R1 | 1 | Review 1 được ưu tiên về aspect |
| R2 | -1 | Review 2 được ưu tiên về aspect |
| SAME | 0 | Hai bên có evidence; đánh giá tương tự hoặc văn bản không xác lập ưu tiên |
| MISSING | null | Ít nhất một bên thiếu evidence đủ cho aspect |

Adapter xử lý null/NaN và mã missing `2` của dữ liệu lịch sử. SAME không biểu thị sự thiếu tự tin của model. Descriptor mạnh hơn không mặc nhiên tốt hơn: preference phải được hỗ trợ bởi đánh giá của người viết.

### 1.2 Ký hiệu xuyên suốt

- `x`: hai reviews cùng system/user instruction tương ứng task.
- `y`: chuỗi đủ bốn Gold labels, cùng thứ tự cố định.
- `a`: explanation/evidence do Teacher sinh và được importer chấp nhận.
- `N`: số Gold train pairs; `K`: số pairs/auxiliary slots được chọn, cần phân biệt theo version.
- `CE_y`, `CE_a`: loss trên các target tokens của nhãn và auxiliary; không chấm loss trên prompt/padding.

**Teacher và Student có version độc lập.** Ví dụ Student V6.1 dùng Teacher V4/P6; Student V3.1 có thể chọn validator V3 hoặc V4 bằng `TEACHER_DATA_VERSION`. Teacher V4 revalidation của output V3 không biến nó thành output mới được sinh bằng prompt P6.

## 2. Teacher: một flow inference chung

Sơ đồ chính dưới đây là nhánh **Gold + evidence V2–V4**. Teacher V1/explanation có output và quality checks riêng ở mục 2.1.

```mermaid
flowchart TB
    DT_TEACHER_D["ORIGINAL TRAIN DATA<br/>Review 1 + Review 2<br/>Four Gold labels"]
    DT_TEACHER_P["SYSTEM PROMPT<br/>Task / aspect / label definitions<br/>Evidence format and word limits"]
    DT_TEACHER_F["FEW-SHOT EXAMPLES<br/>Example inputs and expected outputs<br/>One or two examples for evidence, by version"]
    DT_TEACHER_C["CHAT INPUT<br/>System + examples + actual review pair + Gold"]
    DT_TEACHER_V["INPUT PREFLIGHT<br/>Full chat within token cap<br/>Full reviews unless explicitly limited"]
    DT_TEACHER_M["TEACHER INFERENCE<br/>Fixed pretrained weights<br/>Qwen3-8B / 14B; optional NF4"]
    DT_TEACHER_O["TEACHER OUTPUT — FOUR LINES<br/>&lt;aspect&gt;: Review 1: evidence | Review 2: evidence"]
    DT_TEACHER_Q["QUALITY CHECK<br/>Format and aspect order<br/>Word limit per review/aspect<br/>Source grounding by contract<br/>No target-label leakage; presence checks by version"]
    DT_TEACHER_A["ACCEPTED TEACHER DATA<br/>Reviews available through source/prompt<br/>Copied Gold + parsed evidence<br/>ID/hash + model/contract/priority metadata"]
    DT_TEACHER_R["QUALITY-REVIEW DATA<br/>Rejected output + source identity"]
    DT_TEACHER_D -->|"Actual sample"| DT_TEACHER_C
    DT_TEACHER_P -->|"Rules"| DT_TEACHER_C
    DT_TEACHER_F -->|"Examples"| DT_TEACHER_C
    DT_TEACHER_C -->|"Tokenize"| DT_TEACHER_V
    DT_TEACHER_V -->|"Valid input"| DT_TEACHER_M
    DT_TEACHER_M -->|"Generate evidence"| DT_TEACHER_O
    DT_TEACHER_O -->|"Validate"| DT_TEACHER_Q
    DT_TEACHER_Q -->|"Accepted"| DT_TEACHER_A
    DT_TEACHER_Q -->|"Rejected"| DT_TEACHER_R

    classDef default fill:none,stroke:#555
```

Teacher là instruction model, thường Qwen3-8B/14B, load NF4 trên Kaggle nếu `QUANT_4BIT=True`. **Không fine-tune Teacher weights** trong các notebook này. Hai GPU chạy hai replicas và chia requests; không phải DDP training hay ghép một model qua hai GPU.

Với `MODE="full"`, user request hiện tại:

```text
Review 1:
{review_1}

Review 2:
{review_2}

Gold labels:
appearance=R1 aroma=R2 palate=MISSING taste=SAME

Provide evidence relevant to them.
```

Gold thuộc **Teacher input**, nhưng output Teacher không phải prediction bốn labels. Nhãn trong JSONL là Gold metadata được code copy từ dataset. Student vẫn học nhãn từ dataset, không lấy Teacher làm nguồn pseudo-label.

`TEACHER_CONDITION="no_gold"` của V2–V4 bỏ Gold khỏi prompt; output vẫn là auxiliary, không phải predicted label. Tuy nhiên worker vẫn truyền Gold metadata vào validator: một số presence/NONE checks phụ thuộc Gold. Vì vậy đây là ablation về **prompt conditioning**, không phải pipeline hoàn toàn label-blind.

`MODE="hard"` thêm `Student prediction` và `Wrong aspects`; Teacher chỉ output các aspects được request. Full evidence có bốn dòng; hard evidence có số dòng bằng số wrong aspects. Model không được tự thay đổi Gold.

### 2.1 Teacher V1: free-form explanation

Source tham khảo: `SUDO_Teacher_Legacy.ipynb`. Đây là tên **implementation V1** trong báo cáo; chuỗi contract lịch sử `aspect_specific_v3/v4` không tương đương Teacher notebook V3/V4 hiện nay.

Input: reviews + Gold + yêu cầu explanation theo aspect. Output là một câu ngắn mỗi aspect, không chia Review 1/Review 2 bằng schema riêng:

```text
appearance: Attractive amber color contrasts with an unattractive pale pour.
aroma: Citrus smells unpleasant in one review and delightful in the other.
palate: Only the second review describes a silky tongue sensation.
taste: Both describe pleasantly balanced flavors and a clean finish.
```

Đây là ví dụ minh họa format, không phải output test đã đo. Bản Legacy hiện còn trong source có cap 14 từ/aspect và filter verdict/label; một số output lịch sử được sinh trước các thay đổi này. Không được suy từ settings Legacy hiện tại rằng mọi run V1 đã dùng cùng cap/filter. Không có source-span verification cho free-form explanation.

```mermaid
flowchart LR
    DT_V1_TEACHER_I["INPUT<br/>System: aspect explanation rules<br/>Review 1 + Review 2 + four Gold labels"]
    DT_V1_TEACHER_T["TEACHER INFERENCE<br/>Fixed pretrained weights"]
    DT_V1_TEACHER_O["OUTPUT — FOUR EXPLANATIONS<br/>&lt;aspect&gt;: short evidence-based sentence"]
    DT_V1_TEACHER_Q["QUALITY CHECK<br/>Aspect order / format / word limit<br/>Label/verdict restrictions by run contract"]
    DT_V1_TEACHER_D["TEACHER DATA<br/>Copied Gold labels + four explanations<br/>Source reviews / identity metadata"]
    DT_V1_TEACHER_I -->|"Condition on Gold"| DT_V1_TEACHER_T
    DT_V1_TEACHER_T -->|"Generate explanations"| DT_V1_TEACHER_O
    DT_V1_TEACHER_O -->|"Validate text"| DT_V1_TEACHER_Q
    DT_V1_TEACHER_Q -->|"Keep accepted"| DT_V1_TEACHER_D

    classDef default fill:none,stroke:#555
```

Không áp dụng source-span verification cho free-form explanations; các filter/cap lịch sử phụ thuộc run, như ghi chú ở trên.

### 2.2 Teacher V2: structured, một span mỗi bên

Notebook: `SUDO_Teacher_Supervision_V2.ipynb`. Có options explanation/evidence và gold/no_gold; nhánh evidence:

```text
aspect: Review 1: <một span hoặc NONE> | Review 2: <một span hoặc NONE>
```

Một span phải là chuỗi token liên tục có trong **đúng review side**, sau normalize chữ hoa/thường, dấu câu và whitespace; không fuzzy matching. Cap mặc định trong source: **8 từ/review/aspect**. Full/evidence chat dùng một synthetic few-shot.

Validator hiện tại V2 chỉ ràng buộc `NONE | NONE` khi Gold là MISSING/null; nó **chưa có toàn bộ kiểm tra presence hai chiều của V3/V4**. Không nên mô tả V2 đã bảo đảm mọi non-MISSING đều có hai bên evidence, hoặc mọi MISSING đều có một NONE. Explanation option vẫn free-form, không dùng span-grounding.

### 2.3 Teacher V3: multi-chunk strict

Notebook: `SUDO_Teacher_Supervision_V3.ipynb`.

```text
aspect: Review 1: <chunk A> ; <chunk B> | Review 2: <chunk C hoặc NONE>
```

Không bắt buộc hai chunks. Mỗi chunk là một span liên tục riêng trong đúng review, nhưng các chunks có thể lấy từ các vị trí khác nhau. `A;B`, `A; B`, `A ;B`, `A ; B` tương đương; comma có thể thuộc source. **12 từ là tổng các chunks của một review/aspect**, không phải mỗi chunk 12 từ và không phải tổng hai reviews. `NONE` đứng riêng, không trộn với chunks.

Ngoài EOS/format/cap, V3 kiểm presence theo Gold: non-MISSING không được có NONE; MISSING phải có ít nhất một NONE. Prompt yêu cầu giữ phía có thông tin. Validator chưa tự xác định được mọi trường hợp bỏ sót evidence do dùng NONE sai. Full/evidence chat dùng một synthetic few-shot.

### 2.4 Teacher V4/P6: word-grounded evidence và priority

Notebook: `SUDO_Teacher_Supervision_V4.ipynb`. Schema output giữ như V3. Khác biệt là grounding dùng **mọi normalized word của chunk phải có trong đúng review**, không bắt buộc cả chunk là một span liên tục. Không dùng synonyms, stemming hay semantic similarity để hợp thức hóa từ ngoài source.

| Mức | Quy tắc thực tế |
|---|---|
| High | Qua chuẩn strict: chunks liên tục trong source, tối đa 12 từ/bên/aspect, layout strict |
| Low | Qua V4 nhưng cần nới: chunk không liên tục, 13–14 từ, layout repair an toàn hoặc đã được khai báo low; không tự nâng low thành high |
| Reject | Từ không có trong đúng source, quá cap 14, schema/presence sai không sửa an toàn, chưa EOS hoặc target-label leakage |

Word grounding không kiểm thứ tự/tần suất xuất hiện của từ và không chứng minh giữ đúng negation/scope/sentiment. High/low là **độ phù hợp contract**, không phải confidence về nhãn hay bằng chứng human-reviewed.

P6 có tối đa hai synthetic few-shots, chú ý: kiểm từng review độc lập; giữ phía có thông tin khi MISSING; ưu tiên cụm có đánh giá của tác giả; không coi intensity là preference; SAME gồm cả hai đánh giá tương đương và hai mô tả không xác lập ưu tiên. Validator chặn nhãn semantic và numeric relations theo aspect, tránh coi chữ `Review 1/2` là leakage.

#### Sơ đồ riêng — grounding và priority

```mermaid
flowchart TB
    DT_GROUND_I["PARSED EVIDENCE<br/>Aspect → review side → chunks"]
    DT_GROUND_N["NORMALIZE FOR GROUNDING<br/>Case / punctuation / whitespace<br/>Use the corresponding review only"]
    DT_GROUND_V2["V2 CONTRACT<br/>One contiguous normalized span per side"]
    DT_GROUND_V3["V3 CONTRACT<br/>Each semicolon chunk is contiguous<br/>Total side/aspect word cap"]
    DT_GROUND_V4["V4 CONTRACT<br/>Every normalized word occurs in its review<br/>May accept noncontiguous shortening"]
    DT_GROUND_H["V4 HIGH PRIORITY<br/>Passes strict V3 checks<br/>At most 12 words per side/aspect"]
    DT_GROUND_L["V4 LOW PRIORITY<br/>Passes V4 but needs relaxed grounding<br/>or 13–14 words / safe layout repair"]
    DT_GROUND_I -->|"Select source side"| DT_GROUND_N
    DT_GROUND_N -->|"V2 validation"| DT_GROUND_V2
    DT_GROUND_N -->|"V3 validation"| DT_GROUND_V3
    DT_GROUND_N -->|"V4 validation"| DT_GROUND_V4
    DT_GROUND_V4 -->|"Strict checks pass"| DT_GROUND_H
    DT_GROUND_V4 -->|"Only relaxed checks pass"| DT_GROUND_L

    classDef default fill:none,stroke:#555
```

Priority mô tả contract validation, không phải confidence về label hoặc semantic correctness.

### 2.5 Ví dụ đầy đủ và đối chiếu các output contracts

Hai reviews sau là **synthetic few-shot 1 đang có trong Teacher V4/P6**, không phải một sample chất lượng được đo từ train/test. Dùng lại chúng bên dưới để so sánh format; không khẳng định Teacher V1–V3 dùng cùng few-shot.

```text
Review 1:
The beer has an attractive bright amber color and a thick white head.
Its intense citrus aroma is overpowering and unpleasant.
Its pleasantly balanced caramel flavor ends in a clean finish.

Review 2:
The pale gold pour is not attractive, with a thin head that fades quickly.
Its faint citrus aroma is subtle and delightful. It feels silky on the tongue.
A pleasantly balanced toasted malt flavor leads into a clean finish.

Gold:
appearance=R1 aroma=R2 palate=MISSING taste=SAME
```

**V2-compatible output, một span mỗi side:**

```text
appearance: Review 1: attractive bright amber color | Review 2: not attractive
aroma: Review 1: overpowering and unpleasant | Review 2: subtle and delightful
palate: Review 1: NONE | Review 2: feels silky on the tongue
taste: Review 1: pleasantly balanced caramel flavor | Review 2: pleasantly balanced toasted malt flavor
```

**V3-compatible / P6 few-shot assistant output, nhiều chunks:**

```text
appearance: Review 1: attractive bright amber color ; thick white head | Review 2: not attractive ; thin head that fades quickly
aroma: Review 1: intense citrus aroma ; overpowering and unpleasant | Review 2: faint citrus aroma ; subtle and delightful
palate: Review 1: NONE | Review 2: feels silky on the tongue
taste: Review 1: pleasantly balanced caramel flavor ; clean finish | Review 2: pleasantly balanced toasted malt flavor ; clean finish
```

Các sides trên đều dưới cap V3. Ví dụ V4-only: `attractive amber color` rút bỏ `bright`; mọi từ có trong Review 1 nhưng cả cụm không liên tục. Nó đạt word grounding, bị xem low thay vì high. Việc đạt validator không tự chứng minh mọi cách rút gọn đều giữ nghĩa.

### 2.6 Output lưu xuống đĩa và retry

Một accepted record V4 có cấu trúc rút gọn sau; field `gold` được copy, không được Teacher generate:

```json
{
  "id": 123,
  "sample_hash": "<hash source pair và Gold>",
  "teacher_model": "Qwen/Qwen3-8B",
  "teacher_condition": "gold",
  "teacher_supervision": "evidence",
  "label_format": "semantic",
  "gold": "appearance=R1 aroma=R2 palate=MISSING taste=SAME",
  "aspects": ["appearance", "aroma", "palate", "taste"],
  "rationale": {
    "appearance": {"review_1": "...", "review_2": "..."},
    "aroma": {"review_1": "...", "review_2": "..."},
    "palate": {"review_1": "NONE", "review_2": "..."},
    "taste": {"review_1": "...", "review_2": "..."}
  },
  "rationale_contract": "sudo_gold_evidence_v4",
  "prompt_revision": "p6-evaluative-context",
  "quality_status": "accepted",
  "quality_priority": "high",
  "finish_reason": "eos"
}
```

Đây là schema minh họa; record thật còn raw output, prompt, prompt hash, quality policy/reasons, input/output tokens, generation NLL, thời gian và memory. Generation NLL là self-NLL của text đã sinh, không phải accuracy/F1 hoặc classification loss so với Gold.

V4 retry thêm feedback và yêu cầu **generate a new response**, giữ giới hạn từ lấy từ hyperparameters. Regenerate toàn request, không giữ riêng aspects đúng; không model-audit, không partial retry. `range(RETRIES)` nghĩa là `RETRIES` là **tổng attempts**. Hết attempts thì lưu rejected riêng, không âm thầm dùng làm accepted. Full-chat preflight gồm system, few-shots, actual reviews và retry suffix; cap Teacher hiện tại 2560 input, 384 new tokens, không tự truncate.

## 3. Hai cách Student sử dụng cùng auxiliary

### 3.1 Rationale: hai task riêng, một Student

Sơ đồ loss chi tiết này dùng **fixed-pair objective V3.1**. Hình dạng hai task cũng xuất hiện ở các versions khác, nhưng append-mix và loss normalization khác được tách ở mục 4–8.

```mermaid
flowchart TB
    DT_RAT_TRAIN_I["INPUT — LABEL TASK<br/>System prompt + classification instruction<br/>Review 1: {review_1}<br/>Review 2: {review_2}"]
    DT_RAT_TRAIN_A["INPUT — EVIDENCE TASK, SELECTED PAIRS ONLY<br/>System prompt + evidence instruction<br/>Review 1: {review_1}<br/>Review 2: {review_2}"]
    DT_RAT_TRAIN_S["STUDENT + LoRA<br/>Separate task sequences<br/>Grouped by the original pair"]
    DT_RAT_TRAIN_I -->|"Label forward"| DT_RAT_TRAIN_S
    DT_RAT_TRAIN_A -->|"Evidence forward"| DT_RAT_TRAIN_S
    DT_RAT_TRAIN_S -->|"Target-token logits"| DT_RAT_TRAIN_C
    subgraph DT_RAT_TRAIN_C["OUTPUT–TARGET COMPARISON"]
        direction LR
        DT_RAT_TRAIN_O["STUDENT OUTPUTS<br/>① Four label-token outputs<br/>② Four evidence-line outputs<br/>&lt;aspect&gt;: Review 1: evidence | Review 2: evidence"]
        DT_RAT_TRAIN_T["TARGET TOKENS<br/>① Four Gold labels<br/>② Four Teacher evidence lines, if selected"]
        DT_RAT_TRAIN_D["ORIGINAL DATASET<br/>Gold labels for every train pair"]
        DT_RAT_TRAIN_TE["TEACHER OUTPUT DATASET<br/>Validated evidence joined by ID/hash"]
        DT_RAT_TRAIN_O <-->|"Compare tokens"| DT_RAT_TRAIN_T
        DT_RAT_TRAIN_D -->|"Gold target"| DT_RAT_TRAIN_T
        DT_RAT_TRAIN_TE -->|"Evidence target"| DT_RAT_TRAIN_T
    end
    DT_RAT_TRAIN_C -->|"Mask prompt and padding"| DT_RAT_TRAIN_Y["PER-TASK CE<br/>Mean label-token CE<br/>Mean evidence-token CE, or zero"]
    DT_RAT_TRAIN_Y -->|"Group by pair"| DT_RAT_TRAIN_L["L_label + α × L_evidence"]
    DT_RAT_TRAIN_L -->|"Average pairs"| DT_RAT_TRAIN_B["BATCH LOSS"]
    DT_RAT_TRAIN_B -->|"Backprop / accumulate"| DT_RAT_TRAIN_U["OPTIMIZER STEP<br/>After configured accumulation<br/>Update trainable LoRA parameters"]
    DT_RAT_TRAIN_U -->|"Updated adapter"| DT_RAT_TRAIN_S

    classDef default fill:none,stroke:#555
    style DT_RAT_TRAIN_C fill:none,stroke:#888
```

Template input task nhãn (lược bỏ role/task tags trong code):

System prompt: định nghĩa aspects/labels, yêu cầu bốn nhãn.

```text
Review 1:
{review_1}

Review 2:
{review_2}

Classify appearance, aroma, palate, and taste.
```

Main assistant target: `appearance=R1 aroma=R2 palate=MISSING taste=SAME`.

Task evidence dùng system prompt riêng và instruction `Provide auxiliary supervision for these aspects in order: appearance, aroma, palate, taste.` Target là bốn dòng `a` từ Teacher. **Không đưa Gold hoặc Teacher evidence vào user input của hai task này.** Cả hai là causal SFT, chung model, không truyền output của task phụ trở lại main task khi inference.

### 3.2 Label-First: labels và auxiliary trong một continuation

```mermaid
flowchart TB
    DT_LF_TRAIN_I["INPUT — SAME FOR ALL TRAIN PAIRS<br/>System prompt<br/>Review 1: {review_1}<br/>Review 2: {review_2}"]
    DT_LF_TRAIN_S["STUDENT + LoRA<br/>One causal sequence per pair"]
    DT_LF_TRAIN_I -->|"Prompt only"| DT_LF_TRAIN_S
    DT_LF_TRAIN_S -->|"Target-token logits"| DT_LF_TRAIN_C
    subgraph DT_LF_TRAIN_C["OUTPUT–TARGET COMPARISON"]
        direction LR
        DT_LF_TRAIN_O["STUDENT OUTPUT<br/>① appearance=… aroma=… palate=… taste=…<br/>&lt;EVIDENCE&gt;<br/>② &lt;aspect&gt;: Review 1: evidence | Review 2: evidence<br/>Evidence section only on selected targets"]
        DT_LF_TRAIN_T["TARGET TOKENS<br/>① Four Gold labels first<br/>② Marker + Teacher evidence, if selected"]
        DT_LF_TRAIN_D["ORIGINAL DATASET<br/>Gold labels for every pair"]
        DT_LF_TRAIN_TE["TEACHER OUTPUT DATASET"]
        DT_LF_TRAIN_O <-->|"Compare sections"| DT_LF_TRAIN_T
        DT_LF_TRAIN_D -->|"Gold section"| DT_LF_TRAIN_T
        DT_LF_TRAIN_TE -->|"Evidence section"| DT_LF_TRAIN_T
    end
    DT_LF_TRAIN_C -->|"Align full-target offsets"| DT_LF_TRAIN_G["TOKEN GROUPS<br/>Prompt/padding: no loss<br/>Label section: label loss<br/>Marker/evidence: auxiliary loss"]
    DT_LF_TRAIN_G -->|"Mean CE per section"| DT_LF_TRAIN_L["L_label + α × L_evidence"]
    DT_LF_TRAIN_L -->|"Average pairs / backprop"| DT_LF_TRAIN_U["ACCUMULATE GRADIENTS<br/>Optimizer updates LoRA"]
    DT_LF_TRAIN_U -->|"Updated adapter"| DT_LF_TRAIN_S

    classDef default fill:none,stroke:#555
    style DT_LF_TRAIN_C fill:none,stroke:#888
```

Input prompt không có Gold hay evidence; nó gồm hai reviews và `Classify appearance, aroma, palate, and taste.` Combined assistant target:

```text
appearance=R1 aroma=R2 palate=MISSING taste=SAME
<EVIDENCE>
appearance: Review 1: ... | Review 2: ...
aroma: Review 1: ... | Review 2: ...
palate: Review 1: NONE | Review 2: ...
taste: Review 1: ... | Review 2: ...
```

Explanation dùng marker `<WHY>`. Khi label-only, target chỉ có dòng bốn Gold labels. Với causal attention, nhãn phía trước không đọc được evidence phía sau; auxiliary có thể tác động lên biểu diễn của Student nhưng đây **không phải evidence-first reasoning** dẫn đến label ngay trong cùng generation.

Các weighted/section losses xác định token groups từ tokenized full target và offsets; prompt/padding bị mask. Marker và auxiliary text không được gán nhầm vào section bốn nhãn. Trong teacher forcing, target tokens trước đó là ngữ cảnh bình thường của causal LM; Gold không được thêm vào user prompt.

### 3.3 Rationale — validation/test, sơ đồ độc lập

```mermaid
flowchart TB
    DT_RAT_EVAL_I["INPUT — SAME CLASSIFICATION PROMPT AS TRAIN<br/>System prompt<br/>Review 1: {review_1}<br/>Review 2: {review_2}<br/>No Gold or Teacher evidence in prompt"]
    DT_RAT_EVAL_S["TRAINED STUDENT + LoRA<br/>No weight update"]
    DT_RAT_EVAL_I -->|"Generate"| DT_RAT_EVAL_S
    DT_RAT_EVAL_S -->|"Decode label line"| DT_RAT_EVAL_C
    subgraph DT_RAT_EVAL_C["OUTPUT–TARGET COMPARISON"]
        direction LR
        DT_RAT_EVAL_O["STUDENT OUTPUT USED<br/>appearance=… aroma=…<br/>palate=… taste=…"]
        DT_RAT_EVAL_T["TARGET DATA<br/>Four Gold labels"]
        DT_RAT_EVAL_D["VALIDATION / TEST DATASET"]
        DT_RAT_EVAL_O <-->|"Compare parsed labels"| DT_RAT_EVAL_T
        DT_RAT_EVAL_D -->|"Gold reference"| DT_RAT_EVAL_T
    end
    DT_RAT_EVAL_C -->|"Apply existing evaluator"| DT_RAT_EVAL_M["LABEL METRICS ONLY<br/>Overall / per-aspect PRF and accuracy<br/>Pair exact match / invalid count"]
    DT_RAT_EVAL_S -->|"Separate loss pass"| DT_RAT_EVAL_E["GOLD-LABEL CE<br/>Teacher-forced Gold target<br/>No evidence loss"]

    classDef default fill:none,stroke:#555
    style DT_RAT_EVAL_C fill:none,stroke:#888
```

Evidence generation task is not run. Gold-label CE được mô tả bằng một sơ đồ riêng bên dưới; không tính CE trực tiếp từ generated label strings.

### 3.4 Label-First — validation/test, sơ đồ độc lập

```mermaid
flowchart TB
    DT_LF_EVAL_I["INPUT — SAME CLASSIFICATION PROMPT AS TRAIN<br/>System prompt<br/>Review 1: {review_1}<br/>Review 2: {review_2}<br/>No Gold or Teacher evidence in prompt"]
    DT_LF_EVAL_S["TRAINED STUDENT + LoRA<br/>No weight update"]
    DT_LF_EVAL_I -->|"Generate"| DT_LF_EVAL_S
    DT_LF_EVAL_S -->|"Decode label line"| DT_LF_EVAL_C
    subgraph DT_LF_EVAL_C["OUTPUT–TARGET COMPARISON"]
        direction LR
        DT_LF_EVAL_O["STUDENT OUTPUT USED<br/>appearance=… aroma=…<br/>palate=… taste=…"]
        DT_LF_EVAL_T["TARGET DATA<br/>Four Gold labels"]
        DT_LF_EVAL_D["VALIDATION / TEST DATASET"]
        DT_LF_EVAL_O <-->|"Compare parsed labels"| DT_LF_EVAL_T
        DT_LF_EVAL_D -->|"Gold reference"| DT_LF_EVAL_T
    end
    DT_LF_EVAL_C -->|"Apply existing evaluator"| DT_LF_EVAL_M["LABEL METRICS ONLY<br/>Overall / per-aspect PRF and accuracy<br/>Pair exact match / invalid count"]

    classDef default fill:none,stroke:#555
    style DT_LF_EVAL_C fill:none,stroke:#888
```

Ignore any generated evidence after the label line. Gold-label CE được mô tả bằng một sơ đồ riêng bên dưới; không tính CE trực tiếp từ generated label strings.

### 3.5 Gold-label evaluation loss — một lượt teacher forcing riêng

```mermaid
flowchart LR
    DT_EVAL_CE_I["INPUT PROMPT<br/>System + reviews + classification instruction"]
    DT_EVAL_CE_G["GOLD LABEL TARGET<br/>Four labels from val/test dataset"]
    DT_EVAL_CE_T["EVALUATION TOKEN SEQUENCE<br/>Prompt + teacher-forced Gold continuation<br/>Prompt/padding labels masked"]
    DT_EVAL_CE_S["TRAINED STUDENT<br/>No backward / optimizer step"]
    DT_EVAL_CE_L["GOLD-LABEL CE<br/>Only Gold-label target positions<br/>Optional loss_samples subset"]
    DT_EVAL_CE_I -->|"Prompt tokens"| DT_EVAL_CE_T
    DT_EVAL_CE_G -->|"Assistant target tokens"| DT_EVAL_CE_T
    DT_EVAL_CE_T -->|"Teacher-forced forward"| DT_EVAL_CE_S
    DT_EVAL_CE_S -->|"Target-token logits"| DT_EVAL_CE_L

    classDef default fill:none,stroke:#555
```

Gold ở đây là **target tokens trong lượt tính CE**, không được cấp cho lượt generate labels để tính F1. `loss_samples` giới hạn CE nếu được cấu hình; metrics dùng toàn bộ split đã chọn. Không Teacher evidence, không evidence loss ở cả hai lượt evaluation.

### 3.6 Batch loss và thời điểm update LoRA — V3.1

```mermaid
flowchart LR
    DT_UPDATE_P["PAIR RECORDS<br/>Gold task for every pair<br/>Selected auxiliary task or section"]
    DT_UPDATE_T["TOKENIZE / ALIGN<br/>Causal shift by one token<br/>Prompt/padding: ignore_index<br/>Identify label / evidence positions"]
    DT_UPDATE_M["MODEL FORWARD<br/>Trainable LoRA parameters"]
    DT_UPDATE_C["TARGET-TOKEN CE<br/>Compare logits with next target tokens<br/>Mean within each task/section"]
    DT_UPDATE_B["V3.1 PAIR LOSS<br/>L_label + α × L_evidence<br/>Mean over original pairs"]
    DT_UPDATE_A["BACKWARD / ACCUMULATION<br/>Aggregate gradients over configured microbatches<br/>DDP synchronizes across two GPUs"]
    DT_UPDATE_U["OPTIMIZER / SCHEDULER STEP<br/>Update LoRA after accumulation<br/>Zero gradients for the next step"]
    DT_UPDATE_P -->|"Build sequences"| DT_UPDATE_T
    DT_UPDATE_T -->|"Forward inputs"| DT_UPDATE_M
    DT_UPDATE_M -->|"Logits and targets"| DT_UPDATE_C
    DT_UPDATE_C -->|"Group by pair"| DT_UPDATE_B
    DT_UPDATE_B -->|"Backpropagate"| DT_UPDATE_A
    DT_UPDATE_A -->|"Accumulation complete"| DT_UPDATE_U
    DT_UPDATE_U -->|"Updated LoRA"| DT_UPDATE_M

    classDef default fill:none,stroke:#555
```

Với pair không có auxiliary, `L_evidence=0`; không có một bước update riêng cho mỗi task. Rationale chạy hai sequences trên selected pairs rồi gộp theo pair; Label-First chia hai sections trong cùng sequence. Formula này là V3.1; append-mix và section-weighted versions được phân biệt ở các mục sau.

## 4. Student V1: implementation free-form ban đầu

Notebook tham khảo: `SUDO_Student_Legacy.ipynb`; không sửa Legacy.

**Rationale:** N Gold label examples cộng thêm explanation examples được lấy mẫu theo fraction; hai task như mục 3.1. `sample_mix` trong Legacy hiện dùng sampling có replacement, nên số auxiliary slots không bằng số Teacher pairs duy nhất.

**Label-First:** code Legacy tạo combined `Gold + <WHY> + explanation` **chỉ trên pairs có Teacher hợp lệ**, không tạo một Gold-only record cho mọi pair. Loss trong source Legacy hiện là mean target-token CE từng example, chưa có cơ chế 8:1 của V2. Đây là khác biệt quan trọng với mô tả “mọi version đều giữ tất cả Gold pairs”.

Một số run V1 lịch sử dùng settings/length/loss trước các lần sửa code. Báo cáo này xác định flow từ Legacy hiện còn; muốn tái lập đúng run cụ thể phải dùng run manifest/source snapshot của run đó. Không dùng tên contract `aspect_specific_v3` để gọi những run này là Student V3.

## 5. Student V2: structured supervision và Label-First token weights

| Strategy | Notebook | Cách tạo training examples |
|---|---|---|
| Rationale | `SUDO_Student_Distillation_V2.ipynb` | N Gold examples + K auxiliary evidence/explanation examples |
| Label-First weighted | `SUDO_Student_LabelFirst_V2.ipynb` | N label-only examples + K combined labels/evidence examples |

Rationale V2 hỗ trợ explanation/evidence từ Teacher V2, revalidate identity/contract trước dùng. Nó sample auxiliary không replacement khi đủ; nếu thiếu thì lặp qua shuffled cycles. Dedicated Label-First V2 lấy combined examples có replacement. Cần log **slots** và **unique Teacher IDs** riêng.

Với fraction `f`, số appended auxiliary/combined slots:

```text
K = round(N × (1 - f) / f)
N = 3320, f = 0.7 → K = 1423 → 4743 examples/epoch trước DDP padding.
```

Rationale dùng `TRAIN['rationale_label_fraction']`; dedicated Label-First dùng `LABEL_ONLY_FRACTION`. Fraction là tỷ lệ example types trong tập trộn, không phải tỷ lệ pairs có evidence trong dataset gốc và không phải phần trăm gradient.

Rationale: mean CE từng example rồi mean batch. Dedicated Label-First:

```text
L_combined = (w_y × sum(label-token CE) + w_a × sum(aux-token CE))
             / (w_y × n_label_tokens + w_a × n_aux_tokens)
w_y = LABEL_TOKEN_WEIGHT, w_a = AUX_TOKEN_WEIGHT; mặc định 8 và 1.
```

Token groups được align từ full target. Tổng token evidence vẫn ảnh hưởng tỷ trọng section, dù mỗi label token nặng hơn. `Distillation_V2` hiện gọi training Rationale; Label-First weighted nằm trong notebook riêng, không suy từ tên file hay settings lịch sử rằng hai notebook là cùng objective.

### Sơ đồ riêng — append mix V2/V3

```mermaid
flowchart TB
    DT_APPEND_G["N GOLD PAIRS<br/>Every pair has a four-label target"]
    DT_APPEND_T["ACCEPTED TEACHER POOL<br/>Auxiliary text with source identity"]
    DT_APPEND_K["AUXILIARY QUOTA<br/>K = round(N × (1-f) / f)<br/>Seeded sampling policy by version"]
    DT_APPEND_R["RATIONALE TRAIN RECORDS<br/>N label-only sequences<br/>+ K separate auxiliary sequences"]
    DT_APPEND_L["LABEL-FIRST TRAIN RECORDS<br/>N label-only sequences<br/>+ K combined label/evidence sequences"]
    DT_APPEND_U["APPENDED TRAINING SET<br/>N + K records before DDP padding<br/>Loss normalization depends on version"]
    DT_APPEND_G -->|"Quota reference"| DT_APPEND_K
    DT_APPEND_T -->|"Select auxiliary slots"| DT_APPEND_K
    DT_APPEND_K -->|"Rationale"| DT_APPEND_R
    DT_APPEND_K -->|"Label-First"| DT_APPEND_L
    DT_APPEND_G -->|"All Gold targets"| DT_APPEND_R
    DT_APPEND_G -->|"All Gold targets"| DT_APPEND_L
    DT_APPEND_R -->|"Separate task records"| DT_APPEND_U
    DT_APPEND_L -->|"Combined target records"| DT_APPEND_U

    classDef default fill:none,stroke:#555
```

V3 chọn high trước low; V2 và các Legacy routes có sampling policies khác nhau, như phần mô tả. 70% ở append mix là tỷ lệ **record types**, không phải 70% original pairs có auxiliary loss bằng zero. Label-First V1 là ngoại lệ lịch sử: chỉ pairs có Teacher hợp lệ mới có combined targets.

## 6. Student V3: multi-chunk contract và high-then-low

Notebooks: `SUDO_Student_Distillation_V3.ipynb` và `SUDO_Student_LabelFirst_V3.ipynb`. Input/output task giữ như mục 3; dedicated Label-First giữ weighted-token loss V2. Evidence importer V3 revalidate từng chunk theo strict contiguous grounding và presence/Gold consistency.

Selection: shuffle có seed → lấy unique high trước → unique low còn được validator V3 chấp nhận → chỉ repeat khi toàn bộ valid unique pairs đã hết. Low khai báo từ recovery phải có policy phù hợp; gắn low không tự bỏ qua strict validator. Không dùng arbitrary V4 noncontiguous records với importer native V3.

V3 vẫn **append records** theo công thức N+K; 0.7 không có nghĩa chỉ giữ 70% Gold pairs. Trường hợp Teacher pool quá nhỏ, K slots có thể bao gồm pairs lặp. Không có per-aspect distribution constraint như V3.1.

## 7. Student V3.1: fixed pair budget, hai biến điều khiển độc lập

Notebooks: `SUDO_Student_Rationale_V3_1.ipynb`, `SUDO_Student_LabelFirst_V3_1.ipynb`. Đây là nhánh từ V3; **không phải nền của V4–V6.1**. Hai notebooks V3.1 hiện chỉ chạy semantic + structured evidence.

```mermaid
flowchart TB
    DT_SELECT_G["ORIGINAL TRAIN DATA<br/>N unique pairs and four Gold labels each"]
    DT_SELECT_T["TEACHER JSONL<br/>Evidence + ID/hash + source contract"]
    DT_SELECT_J["STUDENT IMPORT / REVALIDATION<br/>ID/hash/Gold/source contract<br/>Evidence format / grounding / presence<br/>Classify high/low; deduplicate IDs"]
    DT_SELECT_B["BALANCED EVIDENCE SELECTION<br/>At most K unique pairs<br/>Match with/without-evidence label marginals<br/>Four aspects × four labels<br/>High preferred within the constraints"]
    DT_SELECT_O["SELECTED EVIDENCE IDS<br/>Seeded selection + audit<br/>Reduce K if allowed and necessary"]
    DT_SELECT_R["RATIONALE RECORD<br/>Gold task for every pair<br/>Evidence task for selected pairs"]
    DT_SELECT_L["LABEL-FIRST RECORD<br/>Gold-only target or Gold + evidence target"]
    DT_SELECT_G -->|"Gold reference"| DT_SELECT_J
    DT_SELECT_T -->|"Auxiliary source"| DT_SELECT_J
    DT_SELECT_J -->|"Valid candidates"| DT_SELECT_B
    DT_SELECT_G -->|"Label distributions"| DT_SELECT_B
    DT_SELECT_B -->|"Select / audit"| DT_SELECT_O
    DT_SELECT_O -->|"Two task sequences"| DT_SELECT_R
    DT_SELECT_O -->|"One combined sequence"| DT_SELECT_L
    DT_SELECT_G -->|"Keep all Gold pairs"| DT_SELECT_R
    DT_SELECT_G -->|"Keep all Gold pairs"| DT_SELECT_L

    classDef default fill:none,stroke:#555
```

`TEACHER_DATA_VERSION=3/4` chọn validator phù hợp. Selection chạy trong code, không sửa Teacher text hay Gold dataset: seeded MILP chọn tối đa `EVIDENCE_PAIRS`, ưu tiên high **trong constraint** và giới hạn chênh lệch tỷ lệ ở 16 cells (4 aspects × 4 labels) giữa nhóm có/không evidence theo `EVIDENCE_BALANCE['max_gap']`. Đây là khớp marginal, không ép nhãn đều nhau và không bảo đảm joint label combinations cân bằng. Có thể giảm quota nếu `allow_smaller_quota=True`; mọi Gold pairs vẫn được giữ.

| Strategy | Records/epoch | Model sequences/epoch | Loss mỗi pair |
|---|---:|---:|---|
| Rationale V3.1 | N | N+K | `CE_y + λ × I_selected × CE_a` với hai task sequences riêng |
| Label-First V3.1 | N | N | `CE_y + λ × I_selected × CE_a` với hai sections cùng sequence |

Mỗi CE là mean trên section/task tokens, sau đó mean trên pairs. Gold loss không bị chia lại thành `(1-λ)`. `EVIDENCE_LOSS_WEIGHT` điều khiển λ; `EVIDENCE_PAIRS` điều khiển coverage. Không dùng fraction để append examples trong V3.1.

Ví dụ cấu hình đã có: N=3320, K=900 → **27,11% pairs có auxiliary**, 2420 không có; selection của các run Teacher8B/P6 gần đây là 857 high + 43 low. Đây là kết quả selection của cấu hình đó, không hard-code con số vào data hay thuật toán. Với 2GPU × batch1 × accumulation4, có **415 updates/epoch**; 3 epochs là 1245. Rationale vẫn xử lý thêm 900 evidence sequences, nên matched records/updates **không đồng nghĩa matched tokens, compute hoặc thời gian** với Gold-only.

V3.1 không curriculum, Token Cleaning, bridge hay swap. Loss λ=0 là no-aux-loss control; mức compute thực tế vẫn cần đối chiếu audit chứ không suy từ λ.

## 8. Student V4: section loss, curriculum và optional swap

Notebooks: `SUDO_Student_Rationale_V4.ipynb`, `SUDO_Student_LabelFirst_V4.ipynb`. Nhánh V4–V6.1 hiện giới hạn **Gold + evidence + semantic**. Nhận Teacher evidence contract V4, gồm native P6 hoặc corpus V3 được revalidate sang V4 có provenance. Giữ append mix N+K và high-then-low quota, không dùng balanced fixed-pair selection của V3.1.

**Rationale:** giữ hai task độc lập và mean CE từng record. **Label-First:** H1 chuẩn hóa hai sections trong combined target:

```text
L_combined = α × mean(label CE) + (1 - α) × mean(aux CE)
```

`SECTION_LOSS=True` bật H1. `SECTION_ALPHA=None` suy α bằng trung bình hệ số `w_y*n_y/(w_y*n_y+w_a*n_a)` trên selected combined targets; không mặc định α=0.7. Label-only record chỉ có nhãn. `LABEL_FRACTION=0.7` vẫn là tỷ lệ label-only/appended auxiliary types, độc lập α.

**H4 curriculum:** frozen Student score lexical auxiliary tokens để có difficulty, rồi đổi thứ tự auxiliary từ dễ sang random; giữ số exposures và các Gold slots. Với 3 epochs/start_strength0.6, strength là 0.6→0.3→0. Không dựa vào val/test để xếp data. `REFERENCE_CHECKPOINT_PATH=None` dùng base Student cho scoring.

**H6 swap:** `SWAP_FRACTION∈[0,1]`, mặc định0. Đảo hai reviews ở một tỷ lệ label-only slots, đổi R1↔R2, giữ SAME/MISSING. Thay thế slots, không append; evidence không bị hoán đổi tùy tiện. Đây là input augmentation train-only.

Default: Qwen3-1.7B, 3epochs, LR2e-4, LoRA16/32/dropout0.05, batch/GPU1, accumulation4, NF4, seed42, input2048/total2560, reviews đầy đủ. Với đủ N=3320/K=1423, 4743 records, pad4744 → 593 updates/epoch, 1779/3epochs.

### Sơ đồ riêng — V4 Label-First section loss

```mermaid
flowchart LR
    DT_SECTION_T["COMBINED TARGET<br/>Four labels first<br/>Marker + Teacher evidence after labels"]
    DT_SECTION_A["FULL-TARGET TOKEN ALIGNMENT<br/>Offsets identify the label boundary<br/>Prompt/padding excluded"]
    DT_SECTION_Y["LABEL SECTION<br/>Mean CE over label tokens"]
    DT_SECTION_E["AUXILIARY SECTION<br/>Mean CE over marker/evidence tokens"]
    DT_SECTION_L["V4 LABEL-FIRST COMBINED LOSS<br/>α × L_label + (1 − α) × L_aux"]
    DT_SECTION_T -->|"Tokenize once"| DT_SECTION_A
    DT_SECTION_A -->|"Label positions"| DT_SECTION_Y
    DT_SECTION_A -->|"Auxiliary positions"| DT_SECTION_E
    DT_SECTION_Y -->|"Label coefficient"| DT_SECTION_L
    DT_SECTION_E -->|"Auxiliary coefficient"| DT_SECTION_L

    classDef default fill:none,stroke:#555
```

`α` của section-normalized V4 khác vai trò hệ số evidence của V3.1. Không áp dụng công thức V3.1 cho mọi version.

### Sơ đồ riêng — curriculum ordering

```mermaid
flowchart LR
    DT_CURRICULUM_A["SELECTED AUXILIARY SEQUENCES"]
    DT_CURRICULUM_R["FROZEN SCORING STUDENT<br/>Base or configured reference"]
    DT_CURRICULUM_D["DIFFICULTY<br/>Mean lexical target-token NLL"]
    DT_CURRICULUM_O["EPOCH AUXILIARY ORDER<br/>Easy-biased toward random<br/>Example: strength 0.6 → 0.3 → 0"]
    DT_CURRICULUM_T["TRAINING SAMPLER<br/>Same auxiliary exposures<br/>Gold slots unchanged<br/>Fixed padding identities"]
    DT_CURRICULUM_A -->|"Score before training"| DT_CURRICULUM_R
    DT_CURRICULUM_R -->|"Compute NLL"| DT_CURRICULUM_D
    DT_CURRICULUM_D -->|"Rank / seed shuffle"| DT_CURRICULUM_O
    DT_CURRICULUM_O -->|"Change ordering only"| DT_CURRICULUM_T

    classDef default fill:none,stroke:#555
```

Scoring model cố định; scoring không update LoRA. Không lấy validation/test difficulty để sắp xếp train.

### Sơ đồ riêng — optional swap

```mermaid
flowchart LR
    DT_SWAP_L["LABEL-ONLY TRAIN SLOTS"]
    DT_SWAP_S["SEEDED SWAP SELECTION<br/>SWAP_FRACTION, default zero"]
    DT_SWAP_X["SWAPPED INPUT / TARGET<br/>Review 1 ↔ Review 2<br/>R1 ↔ R2; SAME/MISSING unchanged"]
    DT_SWAP_O["TRAINING SLOT REPLACEMENT<br/>Same record count<br/>No appended augmentation records"]
    DT_SWAP_L -->|"Choose slots"| DT_SWAP_S
    DT_SWAP_S -->|"Selected fraction"| DT_SWAP_X
    DT_SWAP_X -->|"Replace original slot"| DT_SWAP_O

    classDef default fill:none,stroke:#555
```

## 9. Student V5: V4 + auxiliary Token Cleaning

Notebooks: `SUDO_Student_Rationale_V5.ipynb`, `SUDO_Student_LabelFirst_V5.ipynb`. Input/output text và mix giữ V4. Thêm **best V4 adapter cùng Student model/strategy** làm reference cố định, có metadata xác minh. Reference được chọn theo validation, không theo test.

```mermaid
flowchart TB
    DT_CLEAN_A["AUXILIARY TRAIN SEQUENCES<br/>Reviews as prompt; Teacher evidence as target"]
    DT_CLEAN_B["FROZEN BASE STUDENT<br/>Per-target-token NLL_base"]
    DT_CLEAN_R["FROZEN V4 REFERENCE<br/>Best validation-selected adapter<br/>Same model / strategy / tokenizer"]
    DT_CLEAN_D["LEXICAL TOKEN SCORES<br/>NLL_base − NLL_reference"]
    DT_CLEAN_K["LOSS MASK PER AUXILIARY EXAMPLE<br/>Keep top ceil(retain_fraction × lexical tokens)<br/>Other lexical tokens: zero auxiliary loss"]
    DT_CLEAN_P["PROTECTED TOKENS<br/>Labels / format / NONE / EOS<br/>Never removed by lexical cleaning"]
    DT_CLEAN_S["TRAINABLE STUDENT FROM BASE<br/>Full target remains in causal context"]
    DT_CLEAN_L["MASKED AUXILIARY CE<br/>Mean over retained target tokens<br/>Gold-label supervision retained"]
    DT_CLEAN_A -->|"Score once"| DT_CLEAN_B
    DT_CLEAN_A -->|"Score once"| DT_CLEAN_R
    DT_CLEAN_B -->|"Base NLL"| DT_CLEAN_D
    DT_CLEAN_R -->|"Reference NLL"| DT_CLEAN_D
    DT_CLEAN_D -->|"Rank lexical tokens"| DT_CLEAN_K
    DT_CLEAN_P -->|"Keep loss active"| DT_CLEAN_K
    DT_CLEAN_A -->|"Unchanged token sequence"| DT_CLEAN_S
    DT_CLEAN_S -->|"Token logits"| DT_CLEAN_L
    DT_CLEAN_K -->|"Choose loss positions"| DT_CLEAN_L
    DT_CLEAN_L -->|"Backprop / update LoRA"| DT_CLEAN_S

    classDef default fill:none,stroke:#555
```

Default `CLEANING={'mode':'score','retain_fraction':0.6}`. Chỉ lexical evidence tokens được chọn; labels, format, NONE và EOS được bảo vệ. Token là subword token của tokenizer, không phải word. Tokens bị mask vẫn ở context; không tự rút ngắn input hay giảm forward VRAM. `random` giữ cùng quota ngẫu nhiên; `off` bỏ cleaning.

Trainable Student vẫn khởi tạo từ base, **không tiếp tục train checkpoint reference**. Chấm điểm base/reference diễn ra offline trước DDP, model load tuần tự. `REFERENCE_CHECKPOINT_PATH` còn quyết định nguồn difficulty cho curriculum; do đó V5 dùng trained reference và V4 dùng base reference không cô lập riêng hiệu ứng cleaning.

Score thể hiện khả năng học tương đối của reference, không chứng minh token đúng về semantics; masking có thể bỏ supervision của negation/qualifier quan trọng. Các giới hạn này phải được giữ trong diễn giải paper.

## 10. Student V6 và V6.1: bridge evidence → joint labels

| Nhánh | Notebooks | Kế thừa | Token Cleaning |
|---|---|---|---|
| V6 | `SUDO_Student_Rationale_V6.ipynb`, `SUDO_Student_LabelFirst_V6.ipynb` | V5 + bridge | Có, tùy `CLEANING` |
| V6.1 | `SUDO_Student_Rationale_V6_1.ipynb`, `SUDO_Student_LabelFirst_V6_1.ipynb` | V4 + bridge, độc lập V5 | Cố định off |

Bridge thêm **một task train**, không thay main task:

```mermaid
flowchart TB
    DT_BRIDGE_X["SELECTED AUXILIARY PAIRS<br/>Reviews + validated Teacher evidence"]
    DT_BRIDGE_I["BRIDGE INPUT — TRAIN ONLY<br/>System: evidence-assisted classification<br/>Review 1: {review_1}<br/>Review 2: {review_2}<br/>Teacher evidence: four aspect lines"]
    DT_BRIDGE_S["STUDENT + LoRA"]
    DT_BRIDGE_X -->|"Build evidence input"| DT_BRIDGE_I
    DT_BRIDGE_I -->|"Forward"| DT_BRIDGE_S
    DT_BRIDGE_S -->|"Predict four labels"| DT_BRIDGE_C
    subgraph DT_BRIDGE_C["OUTPUT–TARGET COMPARISON"]
        direction LR
        DT_BRIDGE_O["STUDENT OUTPUT<br/>Four joint label outputs"]
        DT_BRIDGE_T["TARGET DATA<br/>Four Gold labels"]
        DT_BRIDGE_G["ORIGINAL DATASET"]
        DT_BRIDGE_O <-->|"Compare labels"| DT_BRIDGE_T
        DT_BRIDGE_G -->|"Gold supervision"| DT_BRIDGE_T
    end
    DT_BRIDGE_C -->|"Scale CE"| DT_BRIDGE_L["task_scale × L_bridge"]
    DT_BRIDGE_L -->|"Add to training batches"| DT_BRIDGE_U["MAIN + AUXILIARY + BRIDGE RECORDS<br/>Accumulate gradients / update LoRA"]
    DT_BRIDGE_U -->|"Updated adapter"| DT_BRIDGE_S

    classDef default fill:none,stroke:#555
    style DT_BRIDGE_C fill:none,stroke:#888
```

Template input bridge (chỉ train):

```text
Review 1:
{review_1}

Review 2:
{review_2}

Teacher evidence:
appearance: Review 1: ... | Review 2: ...
aroma: Review 1: ... | Review 2: ...
palate: Review 1: ... | Review 2: ...
taste: Review 1: ... | Review 2: ...

Classify appearance, aroma, palate, and taste.
```

Bridge assistant target là `y`, không phải evidence và không phải chỉ các wrong aspects. Đây là nơi duy nhất trong nhánh Rationale/Label-First thường mà evidence được đưa vào **Student user input**; train/inference vẫn có khác biệt vì inference không có evidence.

`BRIDGE={'mode':'evidence','pairs':256,'task_scale':0.1}` là default source. Chọn seeded unique pairs từ auxiliary pool đã chọn, kiểm input/target cap cho cả evidence và replay arms; có thể giảm actual pairs nếu không đủ eligible. Không có confidence hay aspect stratification trong bước này.

- `evidence`: reviews + Teacher evidence → Gold labels.
- `replay`: cùng IDs, reviews → Gold labels, không evidence; cùng scale/count/updates để đối chứng extra-Gold exposure.
- `off`: không append bridge/replay records.

`task_scale` nhân loss mỗi bridge record trước mean batch, không phải phần trăm dataset/loss/gradient. V6.1 không cần checkpoint V4/V5 vì không cleaning; base Student được dùng cho curriculum và khởi tạo train.

| Cấu hình, N=3320/K=1423 | Records trước padding | Updates/epoch | Updates/3epochs |
|---|---:|---:|---:|
| V4/V5, không bridge | 4743 | 593 | 1779 |
| V6/V6.1, 256 bridge | 4999 | 625 | 1875 |
| V6/V6.1, 512 bridge | 5255 | 657 | 1971 |

Bảng giả định đủ eligible bridge pairs, effective batch8. Hai cấu hình `256×0.5` và `512×0.1` đã có output lưu ngày 23/10/2026 (scriptVersionId `361206497`, `361206648`), đều Student1.7B Rationale V6.1/Teacher8B V4-P6, best epoch3; chúng khác cả coverage lẫn scale và số updates. Chỉ so V6.1 với V4 không đủ quy riêng mức tăng F1 cho evidence; replay là control phù hợp cho extra-example exposure, nhưng cũng không tự match token-level compute.

### Sơ đồ riêng — bridge và replay control

```mermaid
flowchart TB
    DT_BRIDGE_CONTROL_P["SHARED ELIGIBLE BRIDGE IDS<br/>Same Teacher pool / seed<br/>Both input variants fit token caps"]
    DT_BRIDGE_CONTROL_E["EVIDENCE ARM<br/>Input: reviews + Teacher evidence<br/>Target: four Gold labels"]
    DT_BRIDGE_CONTROL_R["REPLAY ARM<br/>Input: reviews only<br/>Target: same four Gold labels"]
    DT_BRIDGE_CONTROL_B["MATCHED EXTRA-RECORD BUDGET<br/>Same IDs / scale / count<br/>Same optimizer-step budget"]
    DT_BRIDGE_CONTROL_P -->|"Evidence inputs"| DT_BRIDGE_CONTROL_E
    DT_BRIDGE_CONTROL_P -->|"Control inputs"| DT_BRIDGE_CONTROL_R
    DT_BRIDGE_CONTROL_E -->|"Same Gold exposure"| DT_BRIDGE_CONTROL_B
    DT_BRIDGE_CONTROL_R -->|"Same Gold exposure"| DT_BRIDGE_CONTROL_B

    classDef default fill:none,stroke:#555
```

Hai arms là hai runs riêng. So V4 không bridge với V6.1 bridge vẫn thay đổi số records/updates; matched replay kiểm soát phần này, không bảo đảm matched token/FLOP cost. Validation/test của cả hai arms vẫn dùng reviews-only prompt và chỉ đánh giá labels.

## 11. Soft-label KD V2: truyền phân phối, không sinh rationale

Notebook: `SUDO_SoftLabel_KD_V2.ipynb`. Teacher weights cố định; input không có Gold labels trong candidate-scoring prompt:

```text
Review 1: ...
Review 2: ...
Requested aspect: aroma
Answer: aroma=
```

Cho mỗi aspect, code teacher-force score bốn candidates `R1/R2/SAME/MISSING` (hoặc numeric tương ứng), không lấy trực tiếp một token logit khi candidate có nhiều tokens:

```text
score(c | x, aspect) = sum(log p(candidate tokens | prefix)) / số candidate tokens
q_T = softmax(Teacher scores / T)
q_S = softmax(Student scores / T)
L = CE_gold_joint + λ × T² × mean_aspects KL(q_T || q_S)
```

16 candidate sequences/pair; chỉ candidate tokens được score, prompt và EOS không được cộng tùy tiện. JSONL lưu candidate order, probabilities, normalized scores, token counts, temperature, model và sample hash. Teacher/Student dùng cùng nguyên tắc length normalization; candidate distributions vẫn là scoring-derived distributions, không phải probability calibration được chứng minh.

Gold CE dùng input reviews → **bốn labels jointly**. KD prompt là single-aspect conditional; code xác định `KD_TASK='aspect_level_auxiliary'`, không exact joint-output KD trên 4⁴ tổ hợp. Inference vẫn main joint task, không cần Teacher hoặc bốn calls riêng.

### Sơ đồ riêng — Soft KD Teacher scoring

```mermaid
flowchart LR
    DT_SOFT_TEACHER_I["TEACHER SCORING INPUT<br/>System + Review 1 + Review 2<br/>Requested aspect + label prefix<br/>No Gold label in prompt"]
    DT_SOFT_TEACHER_C["FOUR LABEL CANDIDATES PER ASPECT<br/>R1 / R2 / SAME / MISSING<br/>Sixteen candidate sequences per pair"]
    DT_SOFT_TEACHER_T["FROZEN TEACHER<br/>Score candidate target tokens only"]
    DT_SOFT_TEACHER_N["LENGTH-NORMALIZED SCORES<br/>Sum candidate log-probabilities<br/>divided by candidate token count"]
    DT_SOFT_TEACHER_Q["SOFT TARGET DATA<br/>Softmax(scores / temperature)<br/>Four probabilities per aspect<br/>Candidate counts / source identity"]
    DT_SOFT_TEACHER_I -->|"Conditional prefix"| DT_SOFT_TEACHER_T
    DT_SOFT_TEACHER_C -->|"Candidate continuations"| DT_SOFT_TEACHER_T
    DT_SOFT_TEACHER_T -->|"Token log-probabilities"| DT_SOFT_TEACHER_N
    DT_SOFT_TEACHER_N -->|"Normalize over candidates"| DT_SOFT_TEACHER_Q

    classDef default fill:none,stroke:#555
```

### Sơ đồ riêng — Soft KD Student training

```mermaid
flowchart TB
    DT_SOFT_STUDENT_X["MAIN STUDENT INPUT<br/>System + two reviews<br/>Classify four aspects jointly"]
    DT_SOFT_STUDENT_A["AUXILIARY SCORING INPUT<br/>System + two reviews + one aspect<br/>Same four label candidates"]
    DT_SOFT_STUDENT_S["STUDENT + LoRA"]
    DT_SOFT_STUDENT_X -->|"Joint-label forward"| DT_SOFT_STUDENT_S
    DT_SOFT_STUDENT_A -->|"Candidate forwards"| DT_SOFT_STUDENT_S
    DT_SOFT_STUDENT_S -->|"Output logits / scores"| DT_SOFT_STUDENT_C
    subgraph DT_SOFT_STUDENT_C["OUTPUT–TARGET COMPARISON"]
        direction LR
        DT_SOFT_STUDENT_O["STUDENT OUTPUTS<br/>① Four joint label-token outputs<br/>② Candidate distribution per aspect"]
        DT_SOFT_STUDENT_T["TARGET DATA<br/>① Gold labels from original dataset<br/>② Frozen Teacher candidate distributions"]
        DT_SOFT_STUDENT_O <-->|"CE for ① / KL for ②"| DT_SOFT_STUDENT_T
    end
    DT_SOFT_STUDENT_C -->|"Combine objectives"| DT_SOFT_STUDENT_L["Joint Gold CE<br/>+ λ × temperature² × mean aspect KL"]
    DT_SOFT_STUDENT_L -->|"Backprop / update LoRA"| DT_SOFT_STUDENT_S

    classDef default fill:none,stroke:#555
    style DT_SOFT_STUDENT_C fill:none,stroke:#888
```

Target distribution là auxiliary theo từng aspect, không exact joint-output distribution. Teacher logits không được truyền vào inference; val/test dùng cùng reviews-only joint label task và Gold-label metrics/CE như mục 3.

## 12. Hard distillation: phân biệt Legacy với Hard V2

### 12.1 Legacy/PGKD

`SUDO_Student_Legacy.ipynb` có route PGKD: checkpoint baseline predict train → pair sai ít nhất một aspect → Teacher correction cho wrong aspects → full Gold replay + auxiliary correction → tiếp tục baseline adapter.

`SUDO_Student_Hard_Legacy.ipynb` hiện có flow khác: sai ít nhất một aspect → reuse **Teacher full JSONL** theo ID/hash → train chỉ hard pairs, mỗi pair có full-four Gold target và một phần có full-four auxiliary evidence, với pair-level balance weights. Input nhãn khớp prompt inference; evidence là target task riêng. Nó không có normal replay/matched-control design của Hard V2. Một số output Legacy trước khi code được sửa đã train partial aspects; không gán lỗi partial-aspect đó cho code Legacy hiện còn nếu chưa kiểm snapshot của run. Không sửa hai Legacy notebooks trong tác vụ này.

### 12.2 Hard V2 hiện tại

Notebook: `SUDO_Student_Hard_V2.ipynb`.

```mermaid
flowchart TB
    DT_HARD_MINE_X["TRAIN INPUT<br/>System + two reviews + classification instruction"]
    DT_HARD_MINE_S["STAGE-1 CHECKPOINT<br/>Fixed during mining"]
    DT_HARD_MINE_G["ORIGINAL TRAIN DATA<br/>Four Gold labels"]
    DT_HARD_MINE_P["MINING OUTPUT<br/>Four predicted labels per pair"]
    DT_HARD_MINE_C["COMPARE EACH ASPECT<br/>Include MISSING mismatches and invalid labels<br/>Save wrong_aspects + wrong_aspect_count"]
    DT_HARD_MINE_H["HARD PAIRS<br/>wrong_aspect_count ≥ MIN_WRONG_ASPECTS<br/>Default threshold: two of four"]
    DT_HARD_MINE_R["HARD REQUEST<br/>Reviews + Gold + Stage-1 prediction<br/>Wrong aspects + checkpoint/request identity"]
    DT_HARD_MINE_T["TEACHER HARD INFERENCE<br/>Evidence only for wrong aspects"]
    DT_HARD_MINE_J["VALIDATED HARD EVIDENCE<br/>Join by request_key / source identity"]
    DT_HARD_MINE_X -->|"Reviews only"| DT_HARD_MINE_S
    DT_HARD_MINE_S -->|"Generate labels"| DT_HARD_MINE_P
    DT_HARD_MINE_P -->|"Predictions"| DT_HARD_MINE_C
    DT_HARD_MINE_G -->|"Gold reference"| DT_HARD_MINE_C
    DT_HARD_MINE_C -->|"Apply threshold"| DT_HARD_MINE_H
    DT_HARD_MINE_H -->|"Build request"| DT_HARD_MINE_R
    DT_HARD_MINE_R -->|"Condition on Gold / errors"| DT_HARD_MINE_T
    DT_HARD_MINE_T -->|"Validate / join"| DT_HARD_MINE_J

    classDef default fill:none,stroke:#555
```

1. Stage 1 là checkpoint đã train trước, không được notebook tự coi Teacher JSONL là checkpoint. Mining chỉ dùng train split, parse Gold/prediction từng aspect. Missing mismatch và invalid prediction được tính khi xác định lỗi.
2. Default `MIN_WRONG_ASPECTS=2`; hard iff `len(wrong_aspects) >= MIN_WRONG_ASPECTS`. Manifest lưu wrong aspects/count, parsed labels/predictions, Gold→prediction transitions, checkpoint identity/provenance, seed và mining config. Không invent confidence.
3. Hard requests được gửi Teacher V2 `MODE='hard'`. Input có Gold, prediction và wrong aspects; output evidence đúng các aspects đó. Importer hiện tại yêu cầu **Teacher hard JSONL đúng request_key/contract**, không tự lấy subset từ full Teacher data. Đây là khác biệt với ý tưởng reuse-full từng được thảo luận trước.
4. Normal và hard pools rời nhau. `HARD_LABEL_FRACTION` điều khiển actual hard share của final contributing Gold pool, không tính hard hai lần trong full pool rồi lại append. Nếu thiếu pool capacity, sampling lặp theo chu kỳ có seed và log rõ.
5. Hard-SFT và Hard-KD dùng cùng Stage-1 checkpoint, Gold ID schedule, seed, LR/epochs/batch/accumulation và số training slots/updates. KD thêm evidence targets focus wrong aspects; SFT dùng zero-loss control slots trên cùng auxiliary schedule. Zero-loss slots không phải label replay bổ sung và không có supervised CE, nhưng optimizer vẫn thực hiện update slots; không gọi chúng là hoàn toàn không có tác động optimizer.
6. `HARD_BALANCE` hiện có gán pair-level weights theo label distribution; không đổi mục tiêu joint, không confidence/transition stratification. Stage-2 Gold targets luôn đủ bốn labels, dù chỉ hai aspects sai. Auxiliary evidence mới có subset aspects.

Hard V2 dùng matched-step/control design, chưa đồng nghĩa matched target-token compute. Không dùng kết quả thấp của partial-aspect Legacy để kết luận thiết kế Hard V2 đã thất bại nếu chưa có output tương ứng.

### Sơ đồ riêng — Hard Stage 2 và matched control

```mermaid
flowchart TB
    DT_HARD_STAGE2_H["FIXED MINED HARD IDS<br/>Stage-1 checkpoint identity + seed<br/>Wrong aspects retained as metadata"]
    DT_HARD_STAGE2_G["EXPLICIT GOLD POOLS<br/>Normal IDs and hard IDs disjoint<br/>Configured actual hard-label fraction"]
    DT_HARD_STAGE2_T["VALIDATED TEACHER HARD DATA<br/>Evidence for wrong aspects only"]
    DT_HARD_STAGE2_P["SHARED GOLD SCHEDULE<br/>Normal + hard full-four-label examples<br/>Same IDs / pair weights for both arms"]
    DT_HARD_STAGE2_K["HARD-KD EXTRA SLOTS<br/>Reviews + focused evidence instruction<br/>Target: Teacher evidence for wrong aspects"]
    DT_HARD_STAGE2_C["HARD-SFT CONTROL SLOTS<br/>Same auxiliary ID schedule<br/>Zero supervised-loss weight"]
    DT_HARD_STAGE2_S["STAGE-2 STUDENT + LoRA<br/>Start both runs from same Stage-1 checkpoint<br/>Gold objective always four labels"]
    DT_HARD_STAGE2_O["MATCHED UPDATE BUDGET<br/>Same LR / epochs / batch / accumulation<br/>Compare label-only val/test metrics"]
    DT_HARD_STAGE2_H -->|"Partition train IDs"| DT_HARD_STAGE2_G
    DT_HARD_STAGE2_G -->|"Seeded Gold sampling"| DT_HARD_STAGE2_P
    DT_HARD_STAGE2_H -->|"Focused evidence join"| DT_HARD_STAGE2_T
    DT_HARD_STAGE2_T -->|"KD supervision"| DT_HARD_STAGE2_K
    DT_HARD_STAGE2_H -->|"Control schedule"| DT_HARD_STAGE2_C
    DT_HARD_STAGE2_P -->|"Both arms"| DT_HARD_STAGE2_S
    DT_HARD_STAGE2_K -->|"KD arm only"| DT_HARD_STAGE2_S
    DT_HARD_STAGE2_C -->|"SFT arm only"| DT_HARD_STAGE2_S
    DT_HARD_STAGE2_S -->|"Train two separate arms"| DT_HARD_STAGE2_O

    classDef default fill:none,stroke:#555
```

Gold target của hard pair vẫn đủ bốn labels. Chỉ auxiliary evidence target giới hạn ở wrong aspects; Gold labels/evidence không nằm trong main classification input.

## 13. Model artifacts, evaluation và tính tái hiện

**Đầu ra train Student:** LoRA adapter weights/config, tokenizer, checkpoint metadata; checkpoint mỗi epoch và best checkpoint chọn bằng validation. Các nhánh hiện hành đánh giá mỗi epoch trên validation, rồi test bằng checkpoint được chọn; không chọn best theo test. Run cũ phải kiểm manifest riêng, không suy policy hiện tại ngược về quá khứ.

**Đầu ra inference:** raw predicted text và parsed bốn labels theo pair; report overall/per-aspect precision, recall, F1, accuracy, pair exact match, invalid count, Gold-label CE, thời gian và memory. `loss_samples` chỉ giới hạn số rows để tính teacher-forced Gold CE; prediction/F1 vẫn dùng mọi rows trong split đã chọn. CE này không phải loss trực tiếp trên predicted strings.

**MISSING evaluation giữ nguyên:** PRF ba lớp R1/R2/SAME. MISSING–MISSING không đóng TP/TN vào PRF; Gold có nhãn nhưng prediction MISSING tạo FN; Gold MISSING nhưng prediction có nhãn tạo FP; sai giữa hai nhãn thực tạo FN cho lớp thật và FP cho lớp đoán. Accuracy chuẩn report là tổng TP chia số Gold non-MISSING; chỉ số `accuracy_including_missing` nếu có là một metric riêng. Model vẫn phải sinh MISSING, không phải bỏ aspect.

**Kaggle:** nhánh Student hiện hành train DDP hai GPUs; inference chia rows cho hai replicas. Scoring curriculum/cleaning trước train có thể chỉ dùng GPU0. Seed Python/NumPy/Torch CPU/CUDA và worker environments được thiết lập trong notebooks hiện hành; deterministic flags dùng warning mode nên không hứa bitwise identical giữa hardware/thư viện khác nhau. Legacy cần kiểm source run riêng.

**Giới hạn token:** input cap gồm toàn bộ chat sau template, không chỉ hai reviews; train cap gồm input + assistant target + EOS. Nhánh V3.1/V4–V6.1 mặc định input2048/total2560, full reviews, overflow báo lỗi thay vì tự cắt. Bridge selection có thể bỏ candidate không vừa cả evidence/replay input caps. Không thay preprocessing, split hoặc evaluation trong quá trình soạn tài liệu.

### Sơ đồ riêng — checkpoint, validation và final test

```mermaid
flowchart LR
    DT_CHECKPOINT_E["TRAINING EPOCH COMPLETES"]
    DT_CHECKPOINT_S["SAVE EPOCH CHECKPOINT<br/>LoRA + tokenizer + metadata"]
    DT_CHECKPOINT_V["VALIDATION<br/>Reviews-only generation<br/>Four-label metrics + separate Gold CE"]
    DT_CHECKPOINT_B["BEST CHECKPOINT SELECTION<br/>Highest validation macro-class F1<br/>Earliest epoch on exact ties in current callbacks"]
    DT_CHECKPOINT_T["FINAL TEST<br/>Load validation-selected checkpoint<br/>Reviews-only input; label evaluation only"]
    DT_CHECKPOINT_E -->|"Persist"| DT_CHECKPOINT_S
    DT_CHECKPOINT_S -->|"Evaluate epoch"| DT_CHECKPOINT_V
    DT_CHECKPOINT_V -->|"Compare selection metric"| DT_CHECKPOINT_B
    DT_CHECKPOINT_B -->|"Load selected adapter"| DT_CHECKPOINT_T

    classDef default fill:none,stroke:#555
```

Không chọn epoch bằng test F1. Test Gold chỉ dùng trong evaluator và lượt tính CE riêng.

## 14. Bản đồ source và điều kiện diễn giải cho paper

| Nhóm | Code đã đối chiếu |
|---|---|
| Teacher | `SUDO_Teacher_Legacy.ipynb`; `SUDO_Teacher_Supervision_V2/V3/V4.ipynb` |
| Rationale V1–V3 | `SUDO_Student_Legacy.ipynb`; `SUDO_Student_Distillation_V2/V3.ipynb` |
| Label-First V2–V3 | `SUDO_Student_LabelFirst_V2/V3.ipynb` |
| Fixed-pair V3.1 | `SUDO_Student_Rationale_V3_1.ipynb`; `SUDO_Student_LabelFirst_V3_1.ipynb`; embedded `evidence_balance.py` |
| Enhanced versions | Rationale/LabelFirst `V4`, `V5`, `V6`, `V6_1`; embedded `student_enhancements.py`, generator `build_student_versions.py` |
| Soft / Hard | `SUDO_SoftLabel_KD_V2.ipynb`; `SUDO_Student_Hard_V2.ipynb`; `SUDO_Student_Hard_Legacy.ipynb` chỉ lịch sử |

Đối với paper, có thể mô tả pipeline là **Gold-conditioned auxiliary supervision distillation cho joint multi-aspect prediction**, với Rationale là multi-task SFT và Label-First là joint label/auxiliary continuation SFT. Soft-label KD là nhánh KL riêng; không gọi Rationale/Label-First là logit KD.

Các giới hạn cần nêu: validation contract không bảo đảm semantic correctness; Gold-conditioning không phải Teacher tự predict đúng; V4 high/low không phải confidence; Label-First evidence nằm sau labels; V3.1 match pairs/updates chưa match compute; append auxiliary/bridge tăng exposure; V5 reference cũng ảnh hưởng curriculum; thay Teacher source cùng lúc với Student loss/selection gây confound. Sơ đồ và loss mô tả implementation đã có, không tự chứng minh contribution hoặc superiority nếu thiếu thí nghiệm kiểm soát.
