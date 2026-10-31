# 04 — Bài toán, dataset và notebook implementations

Snapshot: 13/10/2026. Tài liệu bổ sung cho model AI review; mọi mô tả cần thiết nằm trực tiếp trong nội dung, không có hyperlink.

Mô tả dataset được kiểm từ CSV. Mô tả sáu notebook chính được inspect từ code và đối chiếu checksum: các bản notebook trong review package giống bản hiện tại trong experiments. Đây là **snapshot code hiện tại**, không mặc nhiên là snapshot của mọi historical run. Settings hay logic thiếu trong metadata cũ không được điền bằng suy đoán.

Các report 00–03 đã chứa kết quả, ví dụ đầy đủ, confusion và hướng cải thiện. File này cung cấp định nghĩa bài toán, cấu trúc dữ liệu, vai trò notebook và cơ chế training để tránh diễn giải sai những kết quả đó.

## 1. Bài toán chính

Một sample là hai review bia do **cùng một người** viết, có thể về hai loại bia khác nhau. Model đọc toàn bộ hai review và so sánh preference trên **bốn aspect cùng lúc**. Đây là pairwise comparison với bốn categorical targets, không phải overall rating hoặc single-target classification.

| Aspect | Định nghĩa trong prompt |
|---|---|
| appearance | Màu, độ trong, head/foam, lacing: lớp bọt và vệt bọt bám ly. |
| aroma | Smell, nose và các aroma notes: mô tả mùi/hương thơm. |
| palate | Mouthfeel, body, carbonation, smoothness, texture: cảm giác trong miệng. |
| taste | Flavor, sweetness, bitterness, aftertaste, finish: vị và hậu vị. |

Prompt yêu cầu explicit, aspect-specific evidence; không suy từ kiến thức bia bên ngoài hoặc lời khen chung. Từ như dry/hoppy/finish phải được đọc trong ngữ cảnh. Có một từ trong source không chứng minh nó thuộc aspect đang xét hay thể hiện preference.

| Semantic label | Numeric label | Ý nghĩa |
|---|---|---|
| R1 | 1 | Review 1 được ưu tiên ở aspect này. |
| R2 | −1 | Review 2 được ưu tiên ở aspect này. |
| SAME | 0 | Cả hai có aspect evidence nhưng không thể hiện ưu thế rõ ràng. |
| MISSING | null / None | Ít nhất một review không đủ aspect evidence. |

SAME khác MISSING. MISSING không có nghĩa phải thiếu cả hai review hoặc review text rỗng. Numeric và semantic là hai cách render cùng labels; không phải hai datasets khác.

Output inference chính có thứ tự cố định:

```text
appearance=R1 aroma=MISSING palate=SAME taste=R2
```

Dòng này chỉ minh họa schema, không phải gold của một sample được trích. Main target luôn đủ bốn labels. Evidence là auxiliary supervision; F1 đang báo cáo đo classification labels, không trực tiếp đo evidence Student sinh.

## 2. Dataset thực tế

### 2.1. Split, đơn vị và tính phụ thuộc

| Split | Pairs | Profiles | Distinct review texts (exact) | Aspect decisions |
|---|---|---|---|---|
| train | 3320 | 332 | 1661 | 13280 |
| validation | 420 | 42 | 210 | 1680 |
| test | 410 | 41 | 205 | 1640 |

Tổng ba splits là 4.150 pair rows và 16.600 aspect decisions. Số aspect decisions không bằng số samples độc lập: train 13.280 = 3.320 pairs × 4 targets.

Mỗi profile tạo đúng 10 pair rows trong cả ba splits. Test và validation có năm review texts khác nhau trên mỗi profile. Test có 41 profiles × 10 pairs; nhiều pairs chia sẻ cùng review/person. Vì vậy không nên xem 410 test pairs là 410 quan sát độc lập khi tính uncertainty. Report phân tích đã bổ sung user-cluster bootstrap.

Train có 1.661 distinct exact review strings. Không thay số này bằng 1.660 chỉ vì 332 × 5 = 1.660; exact-text distinct count và reviewer/review identity không phải cùng phép đếm.

Audit dữ liệu trong các report trước xác nhận không có profile overlap, exact/normalized review overlap hoặc unordered pair overlap giữa ba splits. Điều này không khẳng định đã kiểm mọi near-duplicate theo semantic similarity.

CSV không có sample ID cố định. Notebook tạo ID 0-based theo row index trong mỗi split; train ID 13 khác test ID 13. Teacher–Student match dùng train ID và sample_hash của hai review cộng bốn gold labels, không chỉ dựa vào tên file.

### 2.2. Schema: 23 cột

| Nhóm | Tên cột | Vai trò trong pipeline chính |
|---|---|---|
| Reviewer | profileName | Grouping/audit; không đưa vào prompt Student. |
| Beer metadata, hai phía | beerName_1/2, beerId_1/2, beerABV_1/2, beerStyle_1/2 | Có trong CSV; không đưa vào prompt Student. |
| Input text | reviewText_1, reviewText_2 | Hai reviews model thực sự đọc. |
| Ratings, hai phía | appearanceRate_1/2, aromaRate_1/2, palateRate_1/2, tasteRate_1/2 | Có trong CSV; không được code dùng để tạo gold comparison. |
| Gold comparison | appearance, aroma, palate, taste | Bốn target labels được lấy trực tiếp. |

Notebook load dataset đã chuẩn bị và map split `validation` thành `val`. Review-pair pipeline không mặc nhiên lowercase hoặc bỏ punctuation. `max_review_chars=None` giữ toàn review; setting số nguyên có thể rút gọn đầu/cuối bằng helper. Input token limit báo lỗi khi vượt, không tự truncate.

Student chat input gồm system prompt, hai reviews, instruction và chat-template/generation prefix. Không chứa các gold labels hoặc rating columns. Target được tokenize riêng và thêm EOS; labels của input tokens bị mask −100 để tính loss trên target.

### 2.3. Labels lưu trong CSV

| Split | Non-MISSING raw values | MISSING | Số pairs có review text rỗng |
|---|---|---|---|
| train | -1.0, 0.0, 1.0 | Ô trống | 0 |
| validation | -1.0, 0.0, 1.0 | Ô trống | 0 |
| test | -1, 0, 1 | Ô trống | 0 |

Train/validation dùng float strings như 1.0, test dùng integer strings như 1. Chúng được normalize về cùng numeric labels trước khi render. Code còn hỗ trợ missing sentinel 2 hoặc NaN/None; **raw gold CSV đang audit chỉ có −1/0/1/ô trống, không có giá trị 2**.

### 2.4. Phân phối labels đầy đủ

| Split | Aspect | R1 | R2 | SAME | MISSING | % MISSING |
|---|---|---|---|---|---|---|
| train | appearance | 657 | 619 | 941 | 1103 | 33.2% |
| train | aroma | 554 | 499 | 859 | 1408 | 42.4% |
| train | palate | 343 | 356 | 467 | 2154 | 64.9% |
| train | taste | 990 | 941 | 952 | 437 | 13.2% |
| validation | appearance | 83 | 83 | 111 | 143 | 34.0% |
| validation | aroma | 62 | 73 | 120 | 165 | 39.3% |
| validation | palate | 55 | 61 | 62 | 242 | 57.6% |
| validation | taste | 122 | 126 | 117 | 55 | 13.1% |
| test | appearance | 83 | 80 | 106 | 141 | 34.4% |
| test | aroma | 72 | 57 | 108 | 173 | 42.2% |
| test | palate | 54 | 51 | 76 | 229 | 55.9% |
| test | taste | 117 | 110 | 148 | 35 | 8.5% |

Palate có MISSING cao nhất: 64,9% train và 55,9% test. Taste ít hơn: 13,2% train và 8,5% test. Test non-MISSING support: appearance 269, aroma 237, palate 181, taste 375. Pool tổng bốn aspects không đồng nghĩa mỗi aspect có cùng support; Macro-class tổng khác Macro-aspect.

### 2.5. Rating columns không thay gold comparison

Các rating columns quan sát có thang 1–5, bước 0,5. Notebook không dùng `sign(rate_1 − rate_2)` để tạo gold. Kiểm tra trực tiếp trên test, chỉ những trường hợp có gold non-MISSING và numeric ratings:

| Aspect | Gold non-MISSING có ratings numeric | Gold khác sign(rating difference) | Tỷ lệ không khớp |
|---|---|---|---|
| appearance | 269 | 153 | 56.9% |
| aroma | 237 | 127 | 53.6% |
| palate | 181 | 94 | 51.9% |
| taste | 375 | 186 | 49.6% |

**Không gọi đây là annotation error rate hoặc bằng chứng gold sai.** Kết quả chỉ cho thấy không được tự suy gold bằng rating difference. Quy trình annotation, nguồn thu thập chính xác, timestamp và inter-annotator agreement chưa được xác minh trong audit này; không invent các thông tin đó. Workspace có guideline files, nhưng report không giả định nội dung của chúng đã được xác thực.

### 2.6. Các dataset variants khác

Có sentence-level và aspect-wise preparation trong workspace. Theo code preparation, sentence data được join bằng profile/beerId/beerName/beerStyle; chọn câu có aspect flag, ghép lại, giữ comparison label gốc từ review-pair. Output aspect-wise có bốn rows/pair: 13.280 train, 1.680 validation, 1.640 test.

Text sentence-level đã được normalize trước. Đây là variant riêng, **không phải input full-review của các Rationale/Label-First V2/V3 đang tổng hợp**. Không áp kết quả/đặc điểm một variant sang variant khác.

BeerABV metadata có một số values dạng datetime thay vì numeric; main notebooks không dùng nó làm feature. Không suy rằng review text hoặc gold bị lỗi chỉ từ metadata ABV.

## 3. Notebook roles — mô tả ngắn

| Notebook | Vai trò chính | Lưu ý |
|---|---|---|
| SUDO_Teacher_Supervision_V2.ipynb | Offline generation: evidence source phrase/review/aspect hoặc explanation; gold/no_gold, full/hard. | Nguồn contract Evidence V2; không fine-tune Teacher. |
| SUDO_Teacher_Supervision_V3.ipynb | Offline generation: nhiều copied chunks, semicolon delimiter, stricter NONE/gold; resume/rejected-ID retry. | Strict V3 generation; low recovery/export là bước riêng. |
| SUDO_Student_Distillation_V2.ipynb | Rationale: joint four-label task + separate Teacher auxiliary evidence task. | Active driver hiện tại chạy rationale. |
| SUDO_Student_Distillation_V3.ipynb | Rationale với content revalidation V3 và high→low unique sampling. | Lưu selection manifest; active driver chạy rationale. |
| SUDO_Student_LabelFirst_V2.ipynb | Label-only replay + combined labels-first/evidence; weighted token loss. | Combined sampling hiện có replacement. |
| SUDO_Student_LabelFirst_V3.ipynb | Label-First với multi-span format, revalidation và high→low unique sampling. | Notebook riêng, không chạy qua Distillation V3 driver. |

Các notebook khác tồn tại nhưng không thuộc ma trận 17 Evidence V2/V3 runs:

- `SUDO_Student_Hard_V2.ipynb`: Stage-1 checkpoint → train hard mining, mặc định sai ít nhất 2/4 aspects → Stage 2. Main target vẫn đủ bốn labels. Có matched Hard-SFT/Hard-KD Gold pool/budget; chưa có completed Hard V2 result trong ma trận này.
- `SUDO_SoftLabel_KD_V2.ipynb`: Teacher offline chấm candidates bằng length-normalized sequence scores; Student có aspect-level auxiliary KL và Gold CE joint four labels. Không phải exact joint-output KD; chưa có result trong ma trận.
- Teacher/Student V4: token-grounded evidence với contract/policy riêng; không đồng nhất V4 với V3 chỉ vì V3 có allowed low records. Chưa có completed Student V4 result trong ma trận.
- Các notebook có Legacy trong tên là implementation lịch sử; không dùng title/comment Legacy để mô tả code V2/V3.

**Điểm cần tránh:** Distillation V2/V3 settings/comments vẫn nhắc RUN_STRATEGIES/Label-First/PGKD, nhưng `run_student_format()` hiện chỉ train/evaluate `rationale`. Label-First có driver riêng. Helpers hoặc settings còn tồn tại không chứng minh một strategy được active driver gọi. Không khẳng định notebook Distillation V3 chạy được cả ba strategies chỉ từ comments.

## 4. Teacher pipeline và data contract

### 4.1. Generation, không phải Teacher training

Teacher pretrained nhận system prompt, hai reviews và gold labels khi condition=`gold`, rồi generate supervision. Không update Teacher weights. `no_gold` và `explanation` có code nhưng không phải condition/supervision của các Evidence runs chính đang so sánh.

Full mode xử lý train pairs. Hard mode nhận Student prediction và requested/wrong aspects để sinh focused evidence. Teacher có thể output subset aspects ở hard mode; main Student objective không vì vậy đổi thành single-aspect.

### 4.2. Format V2/V3

V2 Teacher full output có bốn lines:

```text
appearance: Review 1: <phrase or NONE> | Review 2: <phrase or NONE>
aroma: Review 1: <phrase or NONE> | Review 2: <phrase or NONE>
palate: Review 1: <phrase or NONE> | Review 2: <phrase or NONE>
taste: Review 1: <phrase or NONE> | Review 2: <phrase or NONE>
```

V3 mỗi side có một hoặc nhiều chunks lấy ở các vị trí khác nhau; không ép phải tìm đủ hai items. Vẫn có bốn aspect lines trong full mode:

```text
appearance: Review 1: <chunk; optional next chunk> | Review 2: <chunks or NONE>
```

`A;B`, `A; B`, `A ;B`, `A ; B` được parser coi tương đương. Comma có thể thuộc source chunk; semicolon là delimiter chunks. Các placeholders ở đây minh họa schema, không phải literal text model cần sinh.

Teacher không được output target labels R1/R2/SAME/MISSING hoặc aspect-bound numeric relation như aroma=−1. Current evidence flow cho phép verdict words nếu chúng được trích từ source và grounded; không nhầm mọi từ “better/same” xuất hiện trong review thành target leakage. Explanation free-form có validator riêng, không áp copied-span grounding rule.

### 4.3. Validation và priority

| Behavior | Teacher V2 hiện tại | Teacher V3 hiện tại | Student V3 import hiện tại |
|---|---|---|---|
| Grounding | Một phrase phải thuộc đúng review source. | Check mỗi semicolon chunk, normalize case/punctuation/whitespace. | Check strict chunks; explicit low policy cho phép token-grounded noncontiguous. |
| Word limit | MAX_EVIDENCE_WORDS trên phrase/side. | Tổng words mọi chunks trên mỗi review/aspect. | Tổng words; current MAX_EVIDENCE_WORDS=12. |
| Presence | NONE/NONE chỉ allowed cho gold MISSING; một NONE với non-MISSING vẫn có thể qua. | MISSING cần ít nhất một NONE; non-MISSING cần cả hai non-NONE. | Cùng presence constraints V3. |
| Format | Line count/order và Review1/2 delimiter. | Line count/order và chunk structure. | Record metadata, contract, EOS, structure và content checks. |
| Retry | Invalid generation đi qua retry flow. | Retry nhắc grounding/limit/format; có rejected-ID selection. | Không gọi thêm model audit trong ordinary Student training. |

V2 accepted data có NONE/gold inconsistencies phù hợp với giới hạn validator V2; không mâu thuẫn với việc các record đã accepted. High V3 nghĩa là passing deterministic strict policy, **không phải confidence cao hoặc semantic correctness được chứng minh**.

Teacher JSONL cần ID/hash, gold, Teacher model, label format, condition, supervision, contract, quality status/check, finish reason và rationale dictionary. Rationale có bốn aspect keys, mỗi aspect có review_1/review_2 strings. Không dùng rejected/quality-review file trực tiếp làm Student input.

Evidence contracts: `sudo_gold_evidence_v2`, `sudo_gold_evidence_v3`. Student V2 đòi policy `format_eos_evidence_grounded_v3`; Student V3 đòi `format_eos_multispan_grounded_v4`. Hậu tố policy v3/v4 không phải notebook version. Match contract/condition/format/sample hash/gold; không rename file để ép tương thích.

V3 low chỉ được chấp nhận khi có `quality_priority=low`, `low_priority_validation_policy=token_grounded_noncontiguous_balanced_v1` và reason token_grounded_noncontiguous. Student vẫn kiểm words thuộc đúng review, word limit và NONE/gold. Không chấp nhận bất kỳ recovered record nào chỉ vì được đánh nhãn low. Strict Teacher generation và recovery/export priority là hai bước riêng.

## 5. Rationale V2/V3: cơ chế thực tế

### 5.1. Hai task riêng, shared Student weights

Mỗi train pair có một gold-label example. Pair có Teacher supervision hợp lệ có thể được chọn thêm auxiliary example. Label task target đủ bốn labels; auxiliary target chỉ evidence bốn aspect lines. Student không nhận gold trong auxiliary user input. Đây là multi-task textual supervision, không phải logit KD hoặc cùng target labels+reasoning.

```text
LABEL EXAMPLE
Input: classification system + [LABEL] + Review1/2 + instruction
Target: appearance=... aroma=... palate=... taste=...

AUXILIARY EXAMPLE
Input: evidence system + [RATIONALE] + Review1/2 + requested aspects
Target: four evidence lines, without comparison labels
```

`rationale_label_fraction=p` đặt auxiliary quota:

```text
K = round(N_gold * (1-p) / p)
N_gold=3320, p=0.7   → K=1423, total=4743
N_gold=3320, p=0.723 → K=1272, total=4592
```

Gold pairs không bị loại chỉ vì Teacher rejected. Một pair có label example và auxiliary example là hai objectives theo thiết kế; repeats của cùng auxiliary ID là vấn đề khác. Quota slots không mặc nhiên bằng số unique Teacher pairs.

### 5.2. Loss và sampling

```text
loss(example) = mean CE over non-masked target tokens
loss(batch) = mean loss(example)
```

Input tokens bị mask; target được supervise. Normalize từng example giúp rationale dài không tự chiếm loss nhiều hơn chỉ do token count. Fraction là tỷ lệ examples, không là exact gradient share. Rationale không áp label-token weight8:1 bên trong một combined target như Label-First.

- V2 Rationale hiện tại: sample không replacement khi quota≤pool; nếu cần nhiều hơn thì đi qua shuffled cycles sau khi dùng hết unique.
- V3 Rationale: shuffle high/low theo seed; chọn high unique trước, thêm low khi high không đủ; chỉ repeat sau khi cả hai pools đã hết unique. Lưu selected IDs/counts/repeats trong selection manifest.
- Snapshot hiện tại không chứng minh mọi historical run đã dùng sampling được fix nếu actual source snapshot không được lưu.

Validation và inference luôn chạy label task đủ bốn labels. F1 không phải accuracy của evidence task. Current Rationale label prompt V2/V3 giống nhau; auxiliary prompt khác single/multi-span evidence.

## 6. Label-First V2/V3: cơ chế thực tế

### 6.1. Cùng prompt, hai loại target

Label-only và combined dùng cùng classification context, reviews và instruction. Gold chỉ nằm trong target. Combined bắt đầu đủ bốn labels, rồi marker `<EVIDENCE>` và auxiliary text.

```text
LABEL-ONLY TARGET
appearance=... aroma=... palate=... taste=...

COMBINED TARGET
appearance=... aroma=... palate=... taste=...
<EVIDENCE>
<serialized Teacher evidence>
```

`LABEL_ONLY_FRACTION=p` là tỷ lệ label-only targets trong mixed examples. **Combined cũng supervise đủ bốn labels.** Do đó 3.320 label-only + 1.423 combined = 4.743 labeled examples, trong đó 1.423 có evidence. Không diễn giải p=0.7 thành chỉ 70% gold pairs được học labels. `rationale_label_fraction` không điều khiển Label-First active driver.

### 6.2. Label-token span và weighted loss

Fast tokenizer tokenize **full target + EOS** với offset_mapping. Boundary là character position trước newline + marker + newline. Token crossing label/aux boundary gây lỗi; không tokenize label text riêng để suy boundary. Có decoded-span sanity check trước training.

Label section nhận LABEL_TOKEN_WEIGHT; marker/evidence/EOS nhận AUX_TOKEN_WEIGHT theo current offsets implementation.

```text
loss(example) = Σ CE(token)*weight(token) / Σ weight(token)
loss(batch) = mean loss(example)
```

Current defaults: label 8.0, AUX 1.0. Đây không tự động là exact settings của mọi historical run. Với weights 8:1, coefficient share của labels trong combined là `8L/(8L+E)`; gradient share chưa được đo.

### 6.3. Serialization và sampling

| Yếu tố | Label-First V2 | Label-First V3 |
|---|---|---|
| Student auxiliary target | Bốn aspect segments join thành một line bằng \|; Review1/2 trong một aspect ngăn bằng ;. | Bốn aspect lines; Review1/2 ngăn bằng \|; chunks trong side ngăn bằng ;. |
| Teacher vs Student format | Reformat từ Teacher structured data. | Giữ V3 four-line multi-span representation. |
| Prompt | Auxiliary có thể theo sau; first label line là answer. | Thêm explicit evidence rules, word limit và format. |
| Sampling | Combined có replacement ngay cả khi pool đủ. | High unique → low unique → repeat sau khi mọi valid row đã được dùng. |
| Revalidation | Metadata, contract, quality flags/EOS, structure. | Kiểm lại grounding, word limit, presence và priority policy. |
| Selection logging | Actual unique IDs thiếu ở nhiều run artifacts. | Có high/low IDs và quota/repeated counts. |

Delimiter có ý nghĩa khác theo version: semicolon trong Student LF V2 ngăn Review1/2, còn trong V3 ngăn chunks thuộc cùng review. Không dùng parser V3 để diễn giải serialization V2.

### 6.4. Inference

Generate greedy (`do_sample=False`), rồi giữ dòng đầu bằng `splitlines()[0]` để parse đủ bốn labels. Code hiện tại không dừng ngay sau newline đầu. Raw output/EOS/auxiliary thừa chưa được lưu đầy đủ trong curated predictions. Invalid=0 chỉ xác nhận saved label line parse được, không chứng minh toàn bộ generation không có nội dung thừa.

## 7. V2 vs V3: pipeline version, không phải model size

| Nhóm | V2 | V3 |
|---|---|---|
| Teacher evidence | Một source span/review/aspect. | Một hoặc nhiều chunks từ các vị trí khác nhau. |
| Presence consistency | Chưa enforce đầy đủ NONE/gold. | Non-MISSING cần cả hai evidence; MISSING cần ít nhất một NONE. |
| Student import | Kiểm metadata/shape, tin quality-policy flags. | Content revalidation và explicit priority policy. |
| Priority | Không áp high-first của V3. | High trước; low chỉ khi high không đủ quota. |
| Rationale | Joint labels + separate evidence auxiliary. | Vẫn joint labels + separate multi-span auxiliary. |
| Label-First | Labels + combined auxiliary, weighted loss. | Cùng loại objective; đổi format/prompt/sampling/revalidation. |
| Evaluation | Baseline three-class policy với special MISSING. | Giữ cùng evaluation. |
| Model choice | Teacher 8B/14B và Student 0.6B/1.7B là config. | Model size không định nghĩa version. |

V3 không đồng nghĩa toàn bộ evidence đúng nghĩa. Nó kiểm nguồn/format/presence tốt hơn và dùng high→low sampling. V3 allowed low có explicit relaxed grounding policy; khác V4 với contract riêng. Vì V2→V3 đổi nhiều yếu tố, không quy mọi F1 delta cho riêng multi-span hoặc priority.

## 8. Training, checkpoint và evaluation

- Ordinary Student load pretrained Qwen và train LoRA adapter trên mixed examples. Teacher data được đọc offline; không load Teacher lớn vào ordinary Student train loop hoặc chạy model audit.
- NF4 quantize base weights; LoRA adapter parameters được train. T4 dùng FP16 compute khi BF16 không supported. Không hiểu QUANT_4BIT=True là mọi tensor/optimizer đều 4-bit.
- NUM_GPUS=2: Student DDP hai ranks, mỗi GPU một model copy; data sharded theo rank. Effective batch = batch/GPU × gradient accumulation ×2. Không gộp VRAM.
- Teacher 2 GPU là hai inference workers shard requests; không phải Teacher fine-tuning DDP. Student parallel inference cũng shard pairs qua hai workers.
- Checkpoint lưu mỗi epoch. Validation predict labels trên split; chọn best theo validation Macro-class F1, không theo test. Best checkpoint có thể khác epoch cuối.
- Test gồm 410 pairs, tương ứng 1.640 aspect decisions. Gold CE có thể chỉ tính trên loss_samples; F1 vẫn tính trên toàn bộ prediction split.
- Settings và system prompts nằm phía trên notebook. Có một parameter trong settings không chứng minh active driver dùng nó; phải kiểm call path.

### 8.1. Evaluation formulas

Class c chỉ thuộc {R1,R2,SAME}: TP=gold=c/pred=c; FP=pred=c/gold≠c(kể cả MISSING); FN=gold=c/pred≠c(kể cả MISSING). Gold MISSING/pred MISSING không tạo TP/FP/FN trong main score.

```text
precision_c = TP_c / (TP_c + FP_c)
recall_c = TP_c / (TP_c + FN_c)
F1_c = 2*TP_c / (2*TP_c + FP_c + FN_c)
macro_class_F1 = mean(F1_R1, F1_R2, F1_SAME)
micro_F1 = 2*ΣTP / (2*ΣTP + ΣFP + ΣFN)
main_accuracy = ΣTP / count(gold_non_MISSING)
all_label_accuracy = matches including MISSING / 1640
pair_exact_accuracy = pairs with all four labels correct / 410
```

Denominator 0 được implementation trả 0. Macro-class tổng pool cả bốn aspects trước; Macro-aspect trung bình bốn aspect F1s. Main accuracy bằng micro recall theo policy này, không phải standard four-class accuracy. Confusion matrices bốn states dùng để audit, không redesign main MISSING semantics.

## 9. Phạm vi chắc chắn và thông tin thiếu

Thông tin đã kiểm: CSV counts/schema/raw labels, code drivers/loss/sampling/format/validator của sáu notebooks hiện tại, và checksum đồng nhất với notebook copies trong review package. Các report khác có kết quả 17 runs và dẫn chứng đã embed; không cần mở dataset hoặc dựa vào hyperlinks.

Thông tin chưa được xác minh: annotation procedure chi tiết, inter-annotator agreement, nguồn thu thập/timestamp chính xác, causal effect của Teacher size, Teacher confidence, Student evidence-generation correctness, hoặc exact historical hyperparameters thiếu metadata. Không suy gold từ ratings, không suy semantic accuracy từ high-priority, không suy strategy support từ comments cũ.

File này bổ sung bối cảnh, không thay thế các report kết quả. Khi review, gửi cùng các file 00–03; prompt điều khiển được dán riêng trong chat và không nằm trong review package. Bản đóng gói hiện tại gồm năm report và sáu notebook chính; prompt điều khiển nằm riêng ngoài package.

