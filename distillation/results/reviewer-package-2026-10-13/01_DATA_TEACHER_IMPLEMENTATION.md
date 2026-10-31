# 01 — Dữ liệu, Teacher và implementation

Đây là một phần của bộ báo cáo SUDO để AI review, cập nhật 13/10/2026. Toàn bộ bằng chứng cần dùng được viết trực tiếp trong các Markdown đính kèm; không có hyperlink hay yêu cầu mở dataset/notebook/checkpoint. Chỉ dùng các con số và nội dung đã ghi; thông tin thiếu được đánh dấu, không suy đoán. R01–R17 là mã run thống nhất trong cả năm file.


## 3. Input dataset: phân phối, độ dài và tính độc lập

| Split | Pairs | Người | Review text khác nhau | Ký tự/review median/p95/max | Từ/hai review median/p95/max |
|---|---|---|---|---|---|
| train | 3320 | 332 | 1661 | 435 / 1077 / 2377 | 165 / 376 / 729 |
| val | 420 | 42 | 210 | 447 / 1017 / 2479 | 170 / 340 / 713 |
| test | 410 | 41 | 205 | 490 / 1026 / 1873 | 194 / 350 / 491 |

“Review khác nhau” đếm exact text; số từ dùng whitespace, **không phải tokenizer tokens**. Không thấy ordered pair trùng trong mỗi split.

| Split | Aspect | R1 | R2 | SAME | MISSING | % MISSING |
|---|---|---|---|---|---|---|
| train | appearance | 657 | 619 | 941 | 1103 | 33.2% |
| train | aroma | 554 | 499 | 859 | 1408 | 42.4% |
| train | palate | 343 | 356 | 467 | 2154 | 64.9% |
| train | taste | 990 | 941 | 952 | 437 | 13.2% |
| val | appearance | 83 | 83 | 111 | 143 | 34.0% |
| val | aroma | 62 | 73 | 120 | 165 | 39.3% |
| val | palate | 55 | 61 | 62 | 242 | 57.6% |
| val | taste | 122 | 126 | 117 | 55 | 13.1% |
| test | appearance | 83 | 80 | 106 | 141 | 34.4% |
| test | aroma | 72 | 57 | 108 | 173 | 42.2% |
| test | palate | 54 | 51 | 76 | 229 | 55.9% |
| test | taste | 117 | 110 | 148 | 35 | 8.5% |

**Palate test có 229/410 MISSING (55.9%), taste chỉ 35/410 (8.5%).** Vì MISSING match không tạo TP trong main F1, model dự đoán MISSING dễ dàng không đủ để làm tốt palate. Taste có 375 non-MISSING labels, nhiều hơn palate 181; tổng F1 pool aspect chịu cơ cấu này. SAME là class non-MISSING lớn nhất trên test (438), nhưng không thể chỉ kết luận lỗi do SAME imbalance nếu không xem confusion.

| Hai split | Review text trùng exact / normalized | Pair trùng dù đảo thứ tự | Người trùng |
|---|---|---|---|
| train-val | 0 / 0 | 0 | 0 |
| train-test | 0 / 0 | 0 | 0 |
| val-test | 0 / 0 | 0 | 0 |

**Không tìm thấy overlap exact/normalized review, unordered pair hoặc profile giữa các split.** Đây là kiểm tra overlap dữ liệu cụ thể, không khẳng định đã loại mọi dạng near-duplicate hoặc mọi leakage khác.

**Test gồm 41 profiles, mỗi profile đúng 5 review và 10 pair.** Các pair chia sẻ review/person nên không có 410 quan sát độc lập. Khi so sánh model, báo cáo này thêm **user-cluster bootstrap**: resample 41 profiles, giữ nguyên các pair/aspect trong profile, 3,000 lần, seed 42. Không điều chỉnh multiple comparisons; CI không bao gồm training-seed variation. Các CI trong phần 8 thay thế việc chỉ diễn giải pair-bootstrap ở báo cáo trước.

### 3.1. Prompt token lengths — tái tạo từ code hiện tại

Dùng tokenizer và Jinja chat template đã lưu trong best checkpoint Qwen3-0.6B, `enable_thinking=False`, review đầy đủ, `add_generation_prompt=True`. Đây là **audit prompt hiện tại**, không khẳng định exact historical prompts có cùng token count. Chỉ chuyển representation merges array→string trong bộ nhớ để tương thích local tokenizers; không sửa tokenizer files.

| Prompt | Split | Median | P95 | Max | Vượt1536 /2048 |
|---|---|---|---|---|---|
| V2-rationale | train | 466 | 738 | 1287 | 0 / 0 |
| V2-rationale | val | 476 | 703 | 1218 | 0 / 0 |
| V2-rationale | test | 510 | 712 | 954 | 0 / 0 |
| V2-label-first | train | 495 | 767 | 1316 | 0 / 0 |
| V2-label-first | val | 505 | 732 | 1247 | 0 / 0 |
| V2-label-first | test | 539 | 741 | 983 | 0 / 0 |
| V3-rationale | train | 466 | 738 | 1287 | 0 / 0 |
| V3-rationale | val | 476 | 703 | 1218 | 0 / 0 |
| V3-rationale | test | 510 | 712 | 954 | 0 / 0 |
| V3-label-first | train | 580 | 852 | 1401 | 0 / 0 |
| V3-label-first | val | 590 | 817 | 1332 | 0 / 0 |
| V3-label-first | test | 624 | 826 | 1068 | 0 / 0 |

**Không thấy giới hạn input 1536 gây cắt review trong các prompt được audit.** Code báo lỗi khi vượt giới hạn, không tự truncate. V3 Label-First có train median 580 và max 1401 tokens; V2 tương ứng 495 và 1316. Rationale label prompt V2/V3 giống nhau trong code hiện tại. Đây không phải số đo của mọi auxiliary prompt hay mọi historical run.

## 4. Output Teacher: coverage và chất lượng có thể kiểm tra

| Teacher pool | Pairs /3320 | Coverage | High / low đã khai báo | Evidence words median/p95/max | Evidence target tokens median/p95/max |
|---|---|---|---|---|---|
| V2-8B | 2563/3320 | 77.2% | Không khai báo trên 2.563 records | 3 / 7 / 10 | 77 / 97 / 121 |
| V2-14B | 1272/3320 | 38.3% | {'low': 1035, 'high': 237} | 5 / 9 / 10 | 79 / 112 / 152 |
| V3-8B | 1683/3320 | 50.7% | {'high': 1683} | 6 / 11 / 12 | 95 / 134 / 168 |
| V3-14B | 1423/3320 | 42.9% | {'high': 1313, 'low': 110} | 6 / 11 / 12 | 95 / 133 / 173 |

Số từ được tính trên tổng semicolon chunks của **một review/aspect**, không tính delimiter `;`. Số tokens được đo khi serialize bốn evidence lines + EOS. Median 95 tokens ở V3 chưa chứng minh target quá dài khiến model không học được. V2 corpus quan sát có max 10 words dù metadata generation có thể ghi 8. Priority/recovery labels V2 không tương đương chuẩn high/low V3; Student V2 không sử dụng high-then-low như V3.

| Teacher | Aspect | R1/R2/SAME/MISSING (%) | Words median/p95/max | NONE / 2×pairs | Non-MISSING có NONE | MISSING không NONE |
|---|---|---|---|---|---|---|
| V2-8B | appearance | 18.9 / 17.4 / 27.1 / 36.6 | 3 / 7 / 10 | 1459 | 20 | 22 |
| V2-8B | aroma | 15.1 / 13.3 / 25.1 / 46.4 | 3 / 7 / 10 | 2076 | 106 | 20 |
| V2-8B | palate | 9.5 / 10.1 / 12.7 / 67.7 | 3 / 7 / 10 | 3099 | 171 | 35 |
| V2-8B | taste | 29.3 / 27.5 / 27.9 / 15.3 | 4 / 8 / 10 | 753 | 174 | 34 |
| V2-14B | appearance | 15.5 / 11.5 / 21.9 / 51.2 | 4 / 9 / 10 | 1181 | 74 | 6 |
| V2-14B | aroma | 13.2 / 9.4 / 16.6 / 60.8 | 5 / 9 / 10 | 1552 | 83 | 1 |
| V2-14B | palate | 8.7 / 7.3 / 10.5 / 73.4 | 4 / 9 / 10 | 1827 | 47 | 6 |
| V2-14B | taste | 29.3 / 22.2 / 23.2 / 25.3 | 5 / 10 / 10 | 717 | 202 | 32 |
| V3-8B | appearance | 17.6 / 17.5 / 28.6 / 36.2 | 6 / 11 / 12 | 1011 | 0 | 0 |
| V3-8B | aroma | 13.3 / 14.6 / 25.4 / 46.8 | 5 / 9 / 12 | 1375 | 0 | 0 |
| V3-8B | palate | 6.8 / 8.9 / 13.7 / 70.6 | 5 / 9 / 12 | 2033 | 0 | 0 |
| V3-8B | taste | 25.3 / 25.4 / 29.6 / 19.6 | 6 / 11 / 12 | 577 | 0 | 0 |
| V3-14B | appearance | 18.1 / 18.4 / 29.1 / 34.4 | 5 / 10 / 12 | 820 | 0 | 0 |
| V3-14B | aroma | 13.8 / 14.5 / 23.8 / 47.9 | 5 / 9 / 12 | 1259 | 0 | 0 |
| V3-14B | palate | 5.1 / 7.2 / 12.5 / 75.3 | 5 / 9 / 12 | 1938 | 0 | 0 |
| V3-14B | taste | 26.3 / 25.6 / 30.8 / 17.4 | 7 / 12 / 12 | 380 | 0 | 0 |

### 4.1. Điều đã chứng minh và điều validator chưa chứng minh

- V2 accepted của 8B/14B có **0 chunk ungrounded** trong kiểm tra nguồn đã normalize. Nhưng 8B có 471 aspect non-MISSING chứa NONE và 111 aspect MISSING không chứa NONE; 14B tương ứng 406 và 45. “Accepted” V2 chưa bảo đảm nhất quán giữa gold và presence của evidence.
- V3 strict 8B không có chunk ungrounded. V3 priority 14B có **110 chunk không liên tục**, nhưng mọi từ đều thuộc đúng source review và không chunk nào có từ mới trong phép kiểm tra này. Các trường hợp low này được contract cho phép, không tự động gọi là hallucination. Hai pool V3 không còn các dạng NONE/gold inconsistency nêu trên.
- Source grounding không xác nhận aspect relevance, sentiment hay comparative sufficiency. Không dùng whitelist từ làm “semantic accuracy” vì các từ như dry/finish/alcohol phụ thuộc context. Không có model-audit claim trong báo cáo.

### 4.2. Ví dụ lỗi thật từ Teacher

**V2-14B, train ID 13, taste, gold = R2.** Gold R2 nhưng Review 1 bị ghi NONE dù source có “decent flavor”.

```text
Review 1 evidence: NONE
Review 2 evidence: "Easily the most complex flavor I've tasted in a beer."
```

8B trên cùng pair: `Review 1: decent flavor | Review 2: spicy, nutty, fruity, and of course, ultra-alcoholic`. Đây là đối chiếu output, chưa chứng minh causal effect của một pair lên F1.

Source trích đúng nguyên văn: Review 1 `it's got a decent flavor and a robust yet refreshing mouthfeel`; Review 2 `Spicy, nutty, fruity, and of course, ultra-alcoholic.`

**V2-14B, train ID 11, appearance, gold = SAME.** Gold SAME nhưng Review 2 bị ghi NONE dù có “Manly head”.

```text
Review 1 evidence: Perfect color
Review 2 evidence: NONE
```

8B trên cùng pair: `Review 1: Perfect color | Review 2: Manly head and thick mouthfeel`. Đây là đối chiếu output, chưa chứng minh causal effect của một pair lên F1.

**V2-8B, train ID 2511, palate, gold = R2.** Evidence “good amount of head” thuộc head/foam của appearance theo aspect definitions; được đặt dưới palate.

```text
Review 1 evidence: NONE
Review 2 evidence: good amount of head
```

**V3-8B, train ID 2089, palate, gold = MISSING.** Evidence gồm “nice” và “9.5% alcohol”; các chuỗi có trong source, nhưng generic praise và ABV không tự xác định body/carbonation/texture.

```text
Review 1 evidence: nice ; heavy feel ; 9.5% alcohol
Review 2 evidence: NONE
```

### 4.3. Coverage và population khác nhau

- V2: **1.121 IDs chung**, 1.442 chỉ có trong 8B, 151 chỉ có trong 14B.
- V3: **932 IDs chung**, 751 chỉ có trong 8B, 491 chỉ có trong 14B.

Cùng số auxiliary examples không có nghĩa cùng tập IDs. Tập accepted V2 của 14B có 52,7% gold MISSING, so với 41,5% ở 8B; V3 gần nhau hơn: 43,7% so với 43,3%. Đây là lệch phân phối supervision đo được. Chưa thể quy nó cho xu hướng generation của Teacher khi chưa tách ảnh hưởng của rejection/selection.

## 5. Code Student và objective thực tế

| Implementation | Input train | Target train | Input/target inference | Loss/sampling |
|---|---|---|---|---|
| Rationale V2/V3 | [LABEL] + reviews hoặc [RATIONALE] + reviews, hai task/prompt | Label-only hoặc evidence-only | [LABEL] + reviews → đủ 4 labels | Per-example mean CE; label_fraction là tỷ lệ examples, không là hệ số token |
| Label-First V2 | Cùng review/context cho label-only và combined | Đủ4 labels; combined thêm <EVIDENCE> sau đó | Cùng prompt → dòng đầu đủ4 labels | Weights riêng cho label/AUX section; normalize từng example; combined sampled với replacement |
| Label-First V3 | Cùng review/context, thêm evidence rules | Đủ4 labels + optional structured semicolon evidence | Cùng prompt → dòng đầu đủ4 labels | Aligned weighted spans; high → low unique trước khi repeat nếu hết pool |

**Rationale thường dùng hai task/examples riêng: label-only và evidence-only.** Label-First dùng target kết hợp: nhãn trước, evidence sau. Rationale là tên strategy; supervision hiện tại là evidence trích từ review, không phải free-form reasoning. Fraction 0,7 không có nghĩa mỗi pair đều học cả hai target, hoặc mọi Teacher record đều được dùng mỗi epoch.

Code `PerExampleMeanTrainer` chuẩn hóa theo token count của từng example. Vì vậy, không có bằng chứng rằng rationale dài tự động chiếm loss nhiều hơn chỉ do số token trong Rationale V2/V3. Hiệu quả của tỷ lệ auxiliary 30% so với 10% hoặc 20% phải được kiểm chứng bằng ablation. Label-First cũng normalize theo example nhưng có token weighting bên trong.

```python
# Rationale
per_example = masked_token_loss.sum(1) / target_token_count
loss = per_example.mean()

# Label-First
per_example = (token_loss * token_weights).sum(1) / token_weights.sum(1)
loss = per_example.mean()
```

Nếu label token weight = 8 và AUX weight = 1, tỷ trọng **hệ số loss** của label section trong combined example là `8L/(8L+E)`. Đây không phải phép đo gradient share. Metadata xác nhận weighted loss policy nhưng nhiều checkpoints lịch sử không lưu đủ ba biến LABEL_TOKEN_WEIGHT, AUX_TOKEN_WEIGHT và LABEL_ONLY_FRACTION. Không lấy default notebook để điền vào run thiếu metadata.

### 5.1. Sampling, số slot và số Teacher pair khác nhau

| Nhóm run | Gold slots | Auxiliary/combined slots | Total | Fraction thực tế | Điều đã biết |
|---|---|---|---|---|---|
| Teacher 8B V2/V3; Teacher 14B V3 | 3320 | 1423 | 4743 | 0.699979 | V3 selection manifests có IDs; V2 không có trong nhiều curated runs |
| Teacher 14B V2 | 3320 | 1272 | 4592 | 0.722997 | 0.723 phù hợp count; LF V2 replacement có thể repeat |

Code Label-First V2 dùng `combined[rng.randrange(len(combined))]`, tức sampling có replacement. Số unique kỳ vọng theo uniform sampling là `N × (1−(1−1/N)^K)`: pool 2.563, quota 1.423 → khoảng 1.092; pool 1.272, quota 1.272 → khoảng 804. **Đây là kỳ vọng toán học, không phải actual selected-ID count.** Rationale V2 hiện tại đã sample không replacement khi đủ pool; không áp vấn đề LF V2 sang tất cả notebook.

Selection manifests của Label-First V3 1.7B xác nhận: 8B dùng 1.423 high unique; 14B dùng 1.313 high + 110 low unique; không có repeats. Khi tải hai run 0.6B mới, toàn bộ 1.423 auxiliary targets của mỗi run đã được đối chiếu với đúng Teacher dataset. Training examples tạm đã được xóa để tránh duplicate data; metadata tải về chưa chứa đủ selected IDs, nên không tự tạo manifest giả định.

### 5.2. Token budget và format output

Evidence target bốn lines có max 121 / 152 / 168 / 173 tokens cho V2-8B / V2-14B / V3-8B / V3-14B; Label-First thêm label line và marker. Không được cộng input max của một pair với target max của pair khác để kết luận có truncation. Code hiện tại báo lỗi nếu input + target + EOS vượt giới hạn.

Inference Label-First generate đến EOS hoặc token budget, rồi giữ `text.splitlines()[0].strip()`. Code đã inspect không có tiêu chí dừng ngay khi đủ label line. **Invalid = 0 chỉ chứng minh dòng nhãn lưu lại parse được.** Không thể xác minh EOS, evidence thừa hoặc label/evidence agreement của toàn bộ raw output từ predictions đã strip. Đây là thiếu hụt logging; chưa đo được số token generation thừa.

## Prompt Student đầy đủ từ code hiện tại

### Current Student rationale V2: system prompt

Đây là code snapshot hiện tại, không mặc nhiên là exact prompt snapshot của mọi historical run. Semantic, gold/evidence; V3 max evidence words=12.

```text
You are an expert beer-review analyst comparing two reviews written by the same person.
### ASPECTS
appearance: color, clarity, head/foam, lacing
aroma: smell, nose, and aroma notes
palate: mouthfeel, body, carbonation, smoothness, texture
taste: flavor, sweetness, bitterness, aftertaste, finish
### LABELS
R1 = Review 1 is preferred for the aspect.
R2 = Review 2 is preferred for the aspect.
SAME = both reviews contain evidence without clear preference.
MISSING = at least one review lacks sufficient evidence.
### RULES
Use only explicit, aspect-specific evidence. If either review lacks sufficient evidence, choose the missing label. Do not infer details or use external beer knowledge.
### OUTPUT FORMAT
Return exactly one line, without explanation:
appearance=<R1|R2|SAME|MISSING> aroma=<R1|R2|SAME|MISSING> palate=<R1|R2|SAME|MISSING> taste=<R1|R2|SAME|MISSING>
```

Auxiliary evidence task system:

```text
You are an expert beer-review analyst learning auxiliary aspect evidence.
### ASPECTS
appearance: color, clarity, head/foam, lacing
aroma: smell, nose, and aroma notes
palate: mouthfeel, body, carbonation, smoothness, texture
taste: flavor, sweetness, bitterness, aftertaste, finish
Use only explicit text. Do not output target labels or add/paraphrase verdicts; exact source wording is allowed inside a grounded evidence span. Return exactly one line per requested aspect, in requested order, with no heading or commentary: aspect: Review 1: <phrase or NONE> | Review 2: <phrase or NONE>.
```

Label user template:

```text
[LABEL]
Review 1:
{review_1}

Review 2:
{review_2}

Classify appearance, aroma, palate, and taste.
```

Auxiliary user template:

```text
[RATIONALE]
Review 1:
{review_1}

Review 2:
{review_2}

Provide auxiliary supervision for these aspects in order: appearance, aroma, palate, taste.
```

### Current Student label-first V2: system prompt

Đây là code snapshot hiện tại, không mặc nhiên là exact prompt snapshot của mọi historical run. Semantic, gold/evidence; V3 max evidence words=12.

```text
You are an expert beer-review analyst comparing two reviews written by the same person.
### ASPECTS
appearance: color, clarity, head/foam, lacing
aroma: smell, nose, and aroma notes
palate: mouthfeel, body, carbonation, smoothness, texture
taste: flavor, sweetness, bitterness, aftertaste, finish
### LABELS
R1 = Review 1 is preferred for the aspect.
R2 = Review 2 is preferred for the aspect.
SAME = both reviews contain evidence but show no clear preference.
MISSING = at least one review lacks sufficient evidence.
### RULES
Use only explicit, aspect-specific evidence. If either review lacks sufficient aspect evidence, choose the missing label. Do not infer details or use external beer knowledge.
### OUTPUT FORMAT
Return the four labels as the first line, exactly in this order:
appearance=<R1|R2|SAME|MISSING> aroma=<R1|R2|SAME|MISSING> palate=<R1|R2|SAME|MISSING> taste=<R1|R2|SAME|MISSING>
Auxiliary supervision may follow during training. The first line is always the complete answer.
```

Label user template:

```text
Review 1:
{review_1}

Review 2:
{review_2}

Classify appearance, aroma, palate, and taste. Return the label line first.
```

### Current Student rationale V3: system prompt

Đây là code snapshot hiện tại, không mặc nhiên là exact prompt snapshot của mọi historical run. Semantic, gold/evidence; V3 max evidence words=12.

```text
You are an expert beer-review analyst comparing two reviews written by the same person.
### ASPECTS
appearance: color, clarity, head/foam, lacing
aroma: smell, nose, and aroma notes
palate: mouthfeel, body, carbonation, smoothness, texture
taste: flavor, sweetness, bitterness, aftertaste, finish
### LABELS
R1 = Review 1 is preferred for the aspect.
R2 = Review 2 is preferred for the aspect.
SAME = both reviews contain evidence without clear preference.
MISSING = at least one review lacks sufficient evidence.
### RULES
Use only explicit, aspect-specific evidence. If either review lacks sufficient evidence, choose the missing label. Do not infer details or use external beer knowledge.
### OUTPUT FORMAT
Return exactly one line, without explanation:
appearance=<R1|R2|SAME|MISSING> aroma=<R1|R2|SAME|MISSING> palate=<R1|R2|SAME|MISSING> taste=<R1|R2|SAME|MISSING>
```

Auxiliary evidence task system:

```text
You are an expert beer-review analyst learning auxiliary aspect evidence.
### ASPECTS
appearance: color, clarity, head/foam, lacing
aroma: smell, nose, and aroma notes
palate: mouthfeel, body, carbonation, smoothness, texture
taste: flavor, sweetness, bitterness, aftertaste, finish
Use only explicit text. Use explicit source text only. A side may contain one or more copied chunks from different locations. Separate chunks with semicolons; spaces around semicolons are optional, and commas may remain inside a chunk. Use only as many chunks as needed. Do not paraphrase, combine non-adjacent words into one chunk, output target labels, or add a verdict. Use at most 12 total evidence words per review/aspect. Use NONE only when that review lacks sufficient evidence. Return exactly one line per requested aspect, in requested order, with no heading or commentary: aspect: Review 1: <semicolon-separated copied chunks or NONE> | Review 2: <semicolon-separated copied chunks or NONE>.
```

Label user template:

```text
[LABEL]
Review 1:
{review_1}

Review 2:
{review_2}

Classify appearance, aroma, palate, and taste.
```

Auxiliary user template:

```text
[RATIONALE]
Review 1:
{review_1}

Review 2:
{review_2}

Provide auxiliary supervision for these aspects in order: appearance, aroma, palate, taste.
```

### Current Student label-first V3: system prompt

Đây là code snapshot hiện tại, không mặc nhiên là exact prompt snapshot của mọi historical run. Semantic, gold/evidence; V3 max evidence words=12.

```text
You are an expert beer-review analyst comparing two reviews written by the same person.
### ASPECTS
appearance: color, clarity, head/foam, lacing
aroma: smell, nose, and aroma notes
palate: mouthfeel, body, carbonation, smoothness, texture
taste: flavor, sweetness, bitterness, aftertaste, finish
### LABELS
R1 = Review 1 is preferred for the aspect.
R2 = Review 2 is preferred for the aspect.
SAME = both reviews contain evidence without clear preference.
MISSING = at least one review lacks sufficient evidence.
### RULES
Use only explicit, aspect-specific evidence. If either review lacks sufficient aspect evidence, choose the missing label. Do not infer details or use external beer knowledge.
### OUTPUT FORMAT
Return the four labels as the first line, exactly in this order:
appearance=<R1|R2|SAME|MISSING> aroma=<R1|R2|SAME|MISSING> palate=<R1|R2|SAME|MISSING> taste=<R1|R2|SAME|MISSING>
When auxiliary evidence follows, write <EVIDENCE> on its own line, then exactly four aspect lines. For each review, copy one or more source chunks; separate chunks with semicolons and use NONE only when that review lacks sufficient aspect evidence. Do not paraphrase, output a verdict, or repeat labels. Use at most 12 total evidence words per review/aspect.
Evidence line format: aspect: Review 1: <chunks or NONE> | Review 2: <chunks or NONE>
```

Label user template:

```text
Review 1:
{review_1}

Review 2:
{review_2}

Classify appearance, aroma, palate, and taste. Return the complete label line first.
```


## Dẫn chứng Teacher: đầy đủ review, prompt và output

### Actual Teacher 8B V2: train ID 13

Gold và reviews dưới đây là nguồn thực tế, không phải ví dụ tự tạo. Priority=`không khai báo`, contract=`sudo_gold_evidence_v2`.

System prompt được lưu trên record:

```text
You are an expert beer-review analyst preparing auxiliary supervision.
Compare two beer reviews written by the same person on four aspects.

### ASPECTS
appearance: color, clarity, head/foam, lacing
aroma: smell, nose, and aroma notes
palate: mouthfeel, body, carbonation, smoothness, texture
taste: flavor, sweetness, bitterness, aftertaste, finish

### LABEL MEANINGS
R1 = Review 1 is preferred for the aspect.
R2 = Review 2 is preferred for the aspect.
SAME = both reviews contain evidence but show no clear preference.
MISSING = at least one review lacks sufficient evidence.

### RULES
- The supplied gold labels are authoritative. Use them only to locate relevant evidence; never predict, repeat, or change them.
- Use only explicit, aspect-specific text from the reviews.
- Do not infer missing properties or use external beer knowledge.
- Never state which review is preferred or output a target relation.
- Do not add or paraphrase a verdict between the reviews; exact source wording is allowed inside a grounded evidence span.
- General praise is not evidence unless it explicitly describes the requested aspect.
- If a requested aspect cannot be supported, use NONE rather than inventing evidence.
Extract short phrases copied from the corresponding review. Each side has at most 10 words. Use NONE when absent.
### OUTPUT FORMAT
Return exactly one line per requested aspect, in canonical order:
aspect: Review 1: <phrase or NONE> | Review 2: <phrase or NONE>
```

Hai review đầy đủ để tự kiểm tra evidence:

```text
Review 1:
I'm giving this beer a second chance because I think the first review I wrote for it was unfair. I will stand by my belief that Guinness is entirely overrated, but that's just because John Q. Beer Drinker gets tickled pink at the sight of an opaque brew. The fact is, Guinness is not a bad beer. I've come to expect more from a stout but it's got a decent flavor and a robust yet refreshing mouthfeel. HOWEVER, the only reason it should be so famous is because the brewery has such an interesting history.

Review 2:
Easily the most complex flavor I've tasted in a beer. Spicy, nutty, fruity, and of course, ultra-alcoholic. I'm not sure how to rate it's drinkability; while it is one of the tastiest brews I've had, the alcohol content deters you quite a bit. I just couldn't get into that "wine drinking" state of mind. A perfect after dinner drink, or perhaps it should be had as the main course. Either way, it is a truly amazing drink. It belongs in the Louvre.

Gold labels:
appearance=MISSING aroma=MISSING palate=MISSING taste=R2
```

Structured supervision thực sự nằm trong Teacher dataset:

```json
{
  "appearance": {
    "review_1": "NONE",
    "review_2": "NONE"
  },
  "aroma": {
    "review_1": "NONE",
    "review_2": "NONE"
  },
  "palate": {
    "review_1": "robust yet refreshing mouthfeel",
    "review_2": "NONE"
  },
  "taste": {
    "review_1": "decent flavor",
    "review_2": "spicy, nutty, fruity, and of course, ultra-alcoholic"
  }
}
```

Raw output field đã được lưu (có thể thuộc generation trước normalization/recovery):

```text
appearance: Review 1: NONE | Review 2: NONE  
aroma: Review 1: NONE | Review 2: NONE  
palate: Review 1: robust yet refreshing mouthfeel | Review 2: NONE  
taste: Review 1: decent flavor | Review 2: spicy, nutty, fruity, and of course, ultra-alcoholic
```

### Actual Teacher 14B V2: train ID 13

Gold và reviews dưới đây là nguồn thực tế, không phải ví dụ tự tạo. Priority=`low`, contract=`sudo_gold_evidence_v2`.

System prompt được lưu trên record:

```text
You are an expert beer-review analyst preparing auxiliary supervision.
Compare two beer reviews written by the same person on four aspects.

### ASPECTS
appearance: color, clarity, head/foam, lacing
aroma: smell, nose, and aroma notes
palate: mouthfeel, body, carbonation, smoothness, texture
taste: flavor, sweetness, bitterness, aftertaste, finish

### LABEL MEANINGS
R1 = Review 1 is preferred for the aspect.
R2 = Review 2 is preferred for the aspect.
SAME = both reviews contain evidence but show no clear preference.
MISSING = at least one review lacks sufficient evidence.

### RULES
- The supplied gold labels are authoritative. Use them only to locate relevant evidence; never predict, repeat, or change them.
- Use only explicit, aspect-specific text from the reviews.
- Do not infer missing properties or use external beer knowledge.
- Never state which review is preferred or output a target relation.
- Never use verdict words: better, worse, preferred, winner, superior, inferior, equal, same.
- General praise is not evidence unless it explicitly describes the requested aspect.
- If a requested aspect cannot be supported, use NONE rather than inventing evidence.
Extract short phrases copied from the corresponding review. Each side has at most 8 words. Use NONE when absent.
### OUTPUT FORMAT
Return exactly one line per requested aspect, in canonical order:
aspect: Review 1: <phrase or NONE> | Review 2: <phrase or NONE>
```

Hai review đầy đủ để tự kiểm tra evidence:

```text
Review 1:
I'm giving this beer a second chance because I think the first review I wrote for it was unfair. I will stand by my belief that Guinness is entirely overrated, but that's just because John Q. Beer Drinker gets tickled pink at the sight of an opaque brew. The fact is, Guinness is not a bad beer. I've come to expect more from a stout but it's got a decent flavor and a robust yet refreshing mouthfeel. HOWEVER, the only reason it should be so famous is because the brewery has such an interesting history.

Review 2:
Easily the most complex flavor I've tasted in a beer. Spicy, nutty, fruity, and of course, ultra-alcoholic. I'm not sure how to rate it's drinkability; while it is one of the tastiest brews I've had, the alcohol content deters you quite a bit. I just couldn't get into that "wine drinking" state of mind. A perfect after dinner drink, or perhaps it should be had as the main course. Either way, it is a truly amazing drink. It belongs in the Louvre.

Gold labels:
appearance=MISSING aroma=MISSING palate=MISSING taste=R2
```

Structured supervision thực sự nằm trong Teacher dataset:

```json
{
  "appearance": {
    "review_1": "NONE",
    "review_2": "NONE"
  },
  "aroma": {
    "review_1": "NONE",
    "review_2": "NONE"
  },
  "palate": {
    "review_1": "NONE",
    "review_2": "NONE"
  },
  "taste": {
    "review_1": "NONE",
    "review_2": "\"Easily the most complex flavor I've tasted in a beer.\""
  }
}
```

Raw output field đã được lưu (có thể thuộc generation trước normalization/recovery):

```text
appearance: Review 1: NONE | Review 2: NONE  
aroma: Review 1: NONE | Review 2: NONE  
palate: Review 1: NONE | Review 2: NONE  
taste: Review 1: NONE | Review 2: "Easily the most complex flavor I've tasted in a beer."
```

Mẫu low này được chấp nhận theo rule token-grounded/noncontiguous, không theo exact contiguous-span rule. Dùng source reviews ở trên để đánh giá nghĩa/aspect; metadata accepted không tự chứng minh semantic correctness.

### Actual Teacher 8B V3: train ID 2089

Gold và reviews dưới đây là nguồn thực tế, không phải ví dụ tự tạo. Priority=`high`, contract=`sudo_gold_evidence_v3`.

System prompt được lưu trên record:

```text
You are an expert beer-review analyst preparing concise evidence supervision.

Compare two beer reviews written by the same person on four aspects.

### ASPECTS
appearance: color, clarity, head/foam, lacing
aroma: smell, nose, and aroma notes
palate: mouthfeel, body, carbonation, smoothness, texture
taste: flavor, sweetness, bitterness, aftertaste, finish

### LABELS
R1 = Review 1 is preferred for the aspect.
R2 = Review 2 is preferred for the aspect.
SAME = both reviews contain evidence but show no clear preference.
MISSING = at least one review lacks sufficient evidence.

### RULES
- The supplied gold labels are authoritative. Use them only to locate relevant evidence.
- Do not predict, repeat, or change the gold labels.
- Use only explicit, aspect-specific evidence from the corresponding review.
- Do not infer missing information or use external beer knowledge.
- Never state which review is preferred or output a target relation.
- A review may contain one or more useful evidence chunks at different locations.
- Separate multiple evidence chunks with semicolons.
- Commas may remain inside a copied chunk when they occur in the source text.
- Use only as many chunks as needed. There is no required number of chunks.
- Each chunk must copy a contiguous sequence of words from its corresponding review.
- Different chunks do not need to be adjacent to each other in the review.
- Do not paraphrase, reorder words inside a chunk, or combine non-adjacent words into one chunk.
- Across all chunks for one review and one aspect, use at most 12 words.
- Prefer short informative phrases over isolated generic words.
- Inspect Review 1 and Review 2 independently before deciding whether to use NONE.
- Use NONE only when that specific review lacks sufficient explicit evidence for the aspect.
- Do not output NONE for a review that contains sufficient explicit aspect evidence.
- For R1, R2, or SAME, provide at least one evidence chunk from each review.
- For MISSING, at least one review must be NONE; preserve evidence for the other review when it exists.
- Use NONE for both reviews only when neither review contains sufficient explicit evidence.
- Do not add a comparison conclusion. Exact copied source wording remains allowed.
- Do not output labels, numeric relations, explanations, headings, or commentary.
### OUTPUT FORMAT
Return exactly one line per requested aspect, in canonical order:
aspect: Review 1: <semicolon-separated copied chunks or NONE> | Review 2: <semicolon-separated copied chunks or NONE>
```

Hai review đầy đủ để tự kiểm tra evidence:

```text
Review 1:
This ale has a great head and a beautiful golden-orange color. Spicy and hints of fruit. I really sense a strong smell of what can only be described as prune. The flavor is complex, with the fruity smell carrying over and combining with a bready flavor. It has a nice, heavy feel but the 9.5% alcohol doesn't slap you in the face.

Review 2:
After years of meaning to try this stout I finally got around to it recently and am left wonder what all the fuss is about. It may be a better than average stout, but plenty of less expensive stouts are better. Considering expecations, I found the taste to be rather bland and lacking in subtlety.

Gold labels:
appearance=MISSING aroma=MISSING palate=MISSING taste=R1
```

Structured supervision thực sự nằm trong Teacher dataset:

```json
{
  "appearance": {
    "review_1": "great head ; beautiful golden-orange color",
    "review_2": "NONE"
  },
  "aroma": {
    "review_1": "Spicy ; hints of fruit ; strong smell ; prune",
    "review_2": "NONE"
  },
  "palate": {
    "review_1": "nice ; heavy feel ; 9.5% alcohol",
    "review_2": "NONE"
  },
  "taste": {
    "review_1": "complex ; fruity smell ; bready flavor",
    "review_2": "taste ; bland ; lacking in subtlety"
  }
}
```

Raw output field đã được lưu (có thể thuộc generation trước normalization/recovery):

```text
appearance: Review 1: great head ; beautiful golden-orange color | Review 2: NONE
aroma: Review 1: Spicy ; hints of fruit ; strong smell ; prune | Review 2: NONE
palate: Review 1: nice ; heavy feel ; 9.5% alcohol | Review 2: NONE
taste: Review 1: complex ; fruity smell ; bready flavor | Review 2: taste ; bland ; lacking in subtlety
```

### Actual Teacher 14B V3: train ID 7

Gold và reviews dưới đây là nguồn thực tế, không phải ví dụ tự tạo. Priority=`low`, contract=`sudo_gold_evidence_v3`.

System prompt được lưu trên record:

```text
You are an expert beer-review analyst preparing concise evidence supervision.

Compare two beer reviews written by the same person on four aspects.

### ASPECTS
appearance: color, clarity, head/foam, lacing
aroma: smell, nose, and aroma notes
palate: mouthfeel, body, carbonation, smoothness, texture
taste: flavor, sweetness, bitterness, aftertaste, finish

### LABELS
R1 = Review 1 is preferred for the aspect.
R2 = Review 2 is preferred for the aspect.
SAME = both reviews contain evidence but show no clear preference.
MISSING = at least one review lacks sufficient evidence.

### RULES
- The supplied gold labels are authoritative. Use them only to locate relevant evidence.
- Do not predict, repeat, or change the gold labels.
- Use only explicit, aspect-specific evidence from the corresponding review.
- Do not infer missing information or use external beer knowledge.
- Never state which review is preferred or output a target relation.
- A review may contain one or more useful evidence chunks at different locations.
- Separate multiple evidence chunks with semicolons.
- Commas may remain inside a copied chunk when they occur in the source text.
- Use only as many chunks as needed. There is no required number of chunks.
- Each chunk must copy a contiguous sequence of words from its corresponding review.
- Different chunks do not need to be adjacent to each other in the review.
- Do not paraphrase, reorder words inside a chunk, or combine non-adjacent words into one chunk.
- Across all chunks for one review and one aspect, use at most 12 words.
- Prefer short informative phrases over isolated generic words.
- Inspect Review 1 and Review 2 independently before deciding whether to use NONE.
- Use NONE only when that specific review lacks sufficient explicit evidence for the aspect.
- Do not output NONE for a review that contains sufficient explicit aspect evidence.
- For R1, R2, or SAME, provide at least one evidence chunk from each review.
- For MISSING, at least one review must be NONE; preserve evidence for the other review when it exists.
- Use NONE for both reviews only when neither review contains sufficient explicit evidence.
- Do not add a comparison conclusion. Exact copied source wording remains allowed.
- Do not output labels, numeric relations, explanations, headings, or commentary.
### OUTPUT FORMAT
Return exactly one line per requested aspect, in canonical order:
aspect: Review 1: <semicolon-separated copied chunks or NONE> | Review 2: <semicolon-separated copied chunks or NONE>
```

Hai review đầy đủ để tự kiểm tra evidence:

```text
Review 1:
An exceptional dark amber ale fully of character and a striking amount of hops. "This is an aggressive" beer says the label, and I'll vouch that it doesn't lie. I had this beer on tap several weeks back and really enjoyed it but found that it was surprinsingly close to Mac & Jacks African Amber Ale. Being able to sit back and relax with a bottle in hand and the time and place to actually take some better notes to review it, I'm guessing my notes were wrong, or I was poured the wrong beer. (As such, I've resubmitted my review for this beer). From the bottle, Arrogant Bastard doesn't look, smell or taste like Mac & Jacks, it's far superior. AB pours a deep reddish hue with a big white rocky head. Glass lacing is extensive. Aroma wise, this one carries a very enjoyable hoppy kick, hints of fruit, and complex malts. It doesn't carry the pine hit that the Ruination IPA offers, which helps to make this a much more rounded ale which can be savored in more than one serving per sitting. On the palette, the hops and malts are creatively balanced, providing hints of fruit, toasted malts and a slight peppery smokiness to it. Despite its edgy hoppiness, the malt factor kicks in to really make this an exceptionally well rounded ale that can be enjoyed again and again. Great balance worth a closer look for those who have yet to venture into the grip of the Arrogant Bastard. (ADDENDUM: 12/27/02 I had the opportunity to visit a place called Fogg & Suds on the outskirts of Vancouver, BC the other day, and to my astonishment this place is "trying" to fetch $30.00cdn for a bottle of this stuff. Buyer beware. Arrogant Bastard is great stuff, but it should be obtainable for less than 1/3 the price being asked for here.) &lt;sigh&gt;

Review 2:
A very enjoyable Belgian styled ale in the strength of a triple. Among the more enjoyable non-Belgian brewed triple styled ales available, but pales in comparison to Unibroue's own "La Fin du Monde." Pours clean with a bright golden hue colour and a might head that gives way quickly to a thin broken head. Aroma is very enjoyable with hints of fruit such as pear, orange and apple must, but not enough to confuse it with the "Ephemere" (also by Unibroue). Although it has warming characteristics, its 7.7%abv is lower than that of many "triples" but that alcohol content can sneak up on ya when not looking. Its a very drinkable ale that went well with a series of pre-Xmas dinner appetizers.

Gold labels:
appearance=R1 aroma=SAME palate=MISSING taste=MISSING
```

Structured supervision thực sự nằm trong Teacher dataset:

```json
{
  "appearance": {
    "review_1": "deep reddish hue ; big white rocky head ; extensive glass lacing",
    "review_2": "bright golden hue ; might head ; thin broken head"
  },
  "aroma": {
    "review_1": "very enjoyable hoppy kick ; hints of fruit ; complex malts",
    "review_2": "hints of fruit ; pear ; orange ; apple must"
  },
  "palate": {
    "review_1": "NONE",
    "review_2": "NONE"
  },
  "taste": {
    "review_1": "NONE",
    "review_2": "NONE"
  }
}
```

Raw output field đã được lưu (có thể thuộc generation trước normalization/recovery):

```text
appearance: Review 1: deep reddish hue ; big white rocky head ; extensive glass lacing | Review 2: bright golden hue ; might head ; thin broken head
aroma: Review 1: very enjoyable hoppy kick ; hints of fruit ; complex malts | Review 2: hints of fruit ; pear ; orange ; apple must
palate: Review 1: NONE | Review 2: NONE
taste: Review 1: NONE | Review 2: NONE
```

Mẫu low này được chấp nhận theo rule token-grounded/noncontiguous, không theo exact contiguous-span rule. Dùng source reviews ở trên để đánh giá nghĩa/aspect; metadata accepted không tự chứng minh semantic correctness.
