# Tham chiếu implementation Teacher và Student

> Trạng thái 14/11/2026: notebook Student V5 đã được xoá theo yêu cầu; các đoạn mô tả chúng bên dưới chỉ là lịch sử, không phải hướng dẫn chạy hiện tại. Kết quả/checkpoint lịch sử được giữ.

Gom tài liệu ngày **22/10/2026** để giảm số file Markdown. Các phần dưới giữ nguyên nội dung và mốc thời gian của tài liệu nguồn; thông tin trạng thái/config lịch sử không tự trở thành trạng thái hiện tại.

- Luồng input/output chung cho reviewer: [báo cáo tổng quan](../results/reports/DISTILLATION_FLOW_OVERVIEW.md). Đối chiếu mọi Teacher/Student version, loss và giới hạn: [báo cáo chi tiết](../results/reports/DISTILLATION_FLOW_DETAILED.md). Hai báo cáo được kiểm tra theo code ngày 23/10/2026, thay cho bản DATA_FLOW chỉ bao quát V4/P6 và Student V3.1 trước đây.
- Cách chạy và settings: [GUIDE_TRAINING.md](GUIDE_TRAINING.md).
- Phần Teacher: [flow và prompts](#flow-and-prompts), [priority](#validity-priority).
- Phần Student: [implementation V4–V6.1](#implementation), [review decisions](#review-decisions), [thiết kế H1–H6](#design-notes).

<details>
<summary>Teacher: prompt, validation, priority và các snapshot lịch sử</summary>

# Teacher — flow, prompts và validation

Gom tài liệu ngày 16/10/2026.

Prompt đang dùng là V4/P6 (`p6-evaluative-context`). Snapshot P4/P5 chỉ để đối chiếu lịch sử, không dùng thay cho prompt hiện tại. `high/low` biểu thị strict/relaxed validation, không chứng nhận semantic correctness. Cách chạy nằm trong GUIDE_TRAINING.md.

- [Teacher V4/P6: flow, full prompt và giới hạn](#flow-and-prompts)
- [Các enhancement Teacher đã chốt](#enhancements)
- [Quy tắc hợp lệ và priority V3/V4](#validity-priority)
- [Snapshot đối chiếu prompt P4/P5](#prompt-history)


---

<a id="flow-and-prompts"></a>

## Teacher V4/P6: flow, full prompt và giới hạn

## Teacher V4 P6 — Flow, full prompt và phạm vi dùng cho publication

Ngày cập nhật: 16/10/2026. Nguồn code: `teacher/SUDO_Teacher_Supervision_V4.ipynb` trong folder `teacher/`. **P6 áp dụng enhancements1/2/3/5: evaluative few-shot, SAME, context và retry wording; giữ nguyên hai few-shot và guards về validation, retry, recovery. Chưa chạy Teacher generation hoặc Student training.** Các snapshot dưới được render trực tiếp từ prompt cell, không viết lại bằng tay.

### 1. Đã sửa và phần giữ nguyên

Cập nhật hiện tại16/10 — **`p6-evaluative-context`** (notebook vẫn V4): áp dụng đúng enhancements1/2/3/5. Few-shot1 dùng writer evaluation: appearance attractive/not attractive; aroma intense nhưng unpleasant so với faint nhưng delightful; palate có contextual expression `feels silky on the tongue`; taste vẫn SAME do đánh giá tương đương. Few-shot2 giữ nguyên. SAME/0 nêu cả similar evaluations và text không xác lập preference; Gold vẫn authoritative. Thay `do not infer` trong evidence prompt bằng nhận diện aspect từ context và cấm bịa missing information/sentiment/preference. Retry nói `Generate a new response` vì chat không chứa output lỗi. Không sửa phần4: hai rule về compact fragments, negation/intensity/scope và copied/keyword chunks giữ nguyên từng ký tự; không thêm source-order/contrast checks. System hiện309từ, so với291từ P5 và515từ P4; đây không phải token counts. Không thêm detailed feedback, semantic verifier hay partial retry. Contract, validator, settings, Student và evaluation giữ nguyên. P6 tách prompt/hash/output khỏi P5; cần rerun từ settings và dùng preflight trước khi load model.

Lịch sử16/10 — P5: **`p5-compact-evidence`** (notebook vẫn V4): gộp rule evidence trùng ý; system mặc định giảm từ515 xuống291từ (whitespace count, không phải tokenizer tokens). Giữ nguyên hai few-shot P4, aspect/label definitions, gold authority, independent-side/NONE constraints, source-word grounding, negation/intensity/scope, cap lấy từ hyperparameter và format. Thêm lời làm rõ: nếu nguồn chỉ mô tả thì không tự thêm sentiment/preference. Retry suffix gọi lại system constraints thay vì lặp cả bộ rule. Explanation prompts, validator, Student, settings và evaluation giữ nguyên. Chưa đo token Teacher/full corpus hoặc semantic quality sau rút gọn; vẫn cần Kaggle preflight và audit output. P5 tách output/cache khỏi P4; không merge chúng như cùng prompt package.

Lịch sử16/10 — P4: revision **`p4-same-examples`**, notebook vẫn là V4. Chỉ bổ sung few-shot thứ hai và đưa toàn bộ examples vào chat/cache signature; system prompt và validator giữ như bản P3 đã sửa correctness15/10. P3 trong các mục lý thuyết bên dưới chỉ các enhancements đã kế thừa. P4 có thêm prompt tokens; cần pass preflight gồm cả retry trước khi load model. Chạy output mới, không merge P3/P4 như cùng một prompt package.

- Evidence revision hiện tại: **`p6-evaluative-context`**. Nhánh explanation giữ revision `p2-grounding-presence` và system prompt hiện có.
- Instruction kiểm evidence của từng review độc lập. MISSING không suy ra cả hai sides NONE; giữ evidence phía có thông tin. Đây là instruction, không phải hai model calls hoặc một verifier mới.
- Ưu tiên fragments ngắn nhất giữ đánh giá, negation, intensity và scope; dùng cùng tiêu chí ở hai phía. Descriptors bổ sung đứng sau thông tin này. Không yêu cầu câu hoàn chỉnh hoặc số chunks cố định.
- Vai trò của evidence prompt là analyst tổng quát; task-specific aspect/label definitions vẫn là adapter. Không thêm beer keyword rules, hardcoded sample exceptions hoặc sentiment-to-label heuristic.
- Few-shot mới là **ví dụ tổng hợp**, không phải row của dataset: đủ R1/R2/SAME/MISSING, có negation/intensity, taste đánh giá tương đương và palate chỉ Review 2 có evidence. Mỗi side tối đa8words, pass strict V3/high ở cap8/12/14.
- Cap V4 mặc định14words/review/aspect; high cap12. Giữ token-grounding, safe layout normalization, presence/gold và EOS. Evidence cho phép từ nguồn thông thường `same`/`missing` bên trong phrase; vẫn cấm nhãn đứng riêng, R1/R2 và quan hệ gắn với aspect. Free-form explanation giữ validator riêng.
- Không thêm detailed validator reasons, partial retry, semantic model audit hoặc Teacher fine-tuning. Retry vẫn regenerate toàn request và trả feedback tổng quát; hard mode có thể chỉ gồm requested wrong aspects nhưng không phải partial retry của full request.

Default settings liên quan: MODE=full, condition=gold, supervision=evidence, Qwen3-8B, semantic,2GPU,NF4, input2560,new384, evidence14/high12,RETRIES=2,fullreviews. Đây là defaults đang có, không phải benchmark cấu hình P6.

### 2. Flow thực tế sau sửa

#### Kiểm tra input thực tế — 16/10/2026

Teacher V4 P6 mặc định `MAX_INPUT_TOKENS=2560`, `MAX_REVIEW_CHARS=None`, `MAX_NEW_TOKENS=384`. Đã đo đầy đủ3320train pairs bằng tokenizer chính thức Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`, Transformers4.56.2/tokenizers0.22.1; cùng chat template và enable_thinking=False như notebook. Có cả hai few-shot, actual reviews/gold, generation prefix và cả hai suffix retry có thể xuất hiện; không tải weights/generate output.

| Label format | Max input ban đầu | Max kể cả retry | Vượt2560 |
|---|---:|---:|---:|
| semantic | 1874 | 1938 | 0/3320 |
| numeric | 1862 | 1926 | 0/3320 |

Cap2560 còn622tokens so với maximum đo được; không cần tăng thêm. Row dài nhất là791 (0-based). Dataset gốc local có3320pairs;1683sample hashes có trong Teacher8B V3 strict history đều khớp, không mismatch. Chi tiết/checksums trong `TEACHER_V4_INPUT_LENGTH_AUDIT.json`. Kết quả áp dụng cho full/gold/evidence/P6/Qwen3-8B và dữ liệu đã đo; đổi model/prompt/dataset/hard requests cần chạy lại preflight. Không cắt reviews, không đổi evaluation hoặc data split.

```mermaid
flowchart TD
    A[Settings và prompt adapter] --> B[Train pairs, labels, stable IDs/hashes]
    B --> C[Chọn full/hard, anchor hoặc retry IDs]
    C --> D[Render system + few-shot + actual user]
    D --> E[Preflight full-chat input, không cắt token]
    E --> F[Cache theo revision/prompt hash, chỉ lấy pending requests]
    F --> P[Preflight retry suffix cho pending requests]
    P --> G[Chia requests cho GPU0 và GPU1]
    G --> H[Pretrained Teacher greedy generation]
    H --> I[CPU format, grounding, word cap, presence và EOS checks]
    I -->|Invalid, còn attempts| J[Feedback chung, generate lại toàn request]
    J --> H
    I -->|Invalid hết attempts| K[quality-review JSONL]
    I -->|Accepted| L[Classify strict high hoặc relaxed low]
    L --> M[Flush shard JSONL + raw output + provenance + metrics]
    M --> N[Merge shards cùng request/revision, export JSONL]
    N --> O[Student revalidation và high-then-low selection]
```

#### Bước 1 — Data adapter

Dataset cung cấp hai review và4Gold labels. `make_row` tạo review input, serialized gold và sample_hash. Main Teacher full dùng train; validation/test không được sinh làm training corpus trong flow này.

ASPECTS, reviewText columns và serializer còn là SUDO-specific code. Định nghĩa/mapping nhãn được đưa vào prompt; semantic và numeric là hai runs riêng, loop chạy tuần tự.

#### Bước 2 — Request selection

`requests_for_mode` chọn đủ4aspects khi MODE=full; hard mode nhận wrong_aspects và Student prediction. START_FROM/EXTRA_IDS chọn anchor/IDs; RETRY_IDS_PATH chọn rejected/missing IDs cho một run riêng. Retry-ID selection này đã tồn tại trước P3, không phải enhancement mới.

#### Bước 3 — Chat content và preflight

Full evidence có thứ tự system → example 1 user/assistant → example 2 user/assistant → actual user. Có assert tối đa hai few-shot cho cả Qwen/Gemma; hard/explanation không chèn few-shot. Hard mode không chèn few-shot, dùng system có focus instruction. Chat template do tokenizer/processor tạo, Qwen dùng `enable_thinking=False` theo code hiện tại.

Preflight render toàn chat, bao gồm example, reviews, gold/request và generation prefix. Với evidence và RETRIES>1, kiểm thêm hai suffix feedback thực tế có thể được dùng cho pending requests, sau cache lookup và trước khi load model. Cached requests không cần kiểm suffix retry. Vượt MAX_INPUT_TOKENS thì fail sớm, không truncate. Trong worker, TeacherInputTooLong chỉ loại request đó và ghi quality-review rồi tiếp tục; các lỗi khác, như CUDA OOM, vẫn báo lỗi thay vì bị che giấu. Không thêm partial retry.

#### Bước 4 — Cache và sharding

PROMPT_REVISION, system, example, model/contract và generation settings liên quan đi vào prompt_hash. Filename có revision, nên P6 không tự reuse output filename P2/P3/P4/P5. Rerun P6 giữ config/date tương ứng mới là resume; đổi prompt là experiment mới.

Cache record được nhận diện bằng `(id, prompt_hash, sample_hash, request_key)`. Trước reuse, kiểm lại contract/policy/gold/EOS và parse raw output bằng validator hiện tại. Priority được tính lại theo high cap hiện tại và ghi lại vào JSONL, không cần gọi Teacher. Record không đạt được chuyển sang `_cache-rejected.jsonl` và request được chạy lại. `validation_revision="v4-guards-20261015"` cùng high cap được lưu trong record; generation prompt/hash P3 giữ nguyên.

Pending requests chia `pending[gpu::NUM_GPUS]`. Hai T4 chạy hai independent Teacher replicas, mỗi worker load model một lần và xử lý shard; không dùng Teacher DDP hoặc gộp VRAM. Shards round-robin không bảo đảm wall time cân bằng tuyệt đối nếu review lengths/retries khác nhau.

#### Bước 5 — Generation và checks

`generate_one`: pretrained inference, greedy `do_sample=False`, max_new_tokens, không cập nhật Teacher weights. Self-NLL tính trên tokens chính Teacher sinh; **không phải gold-label loss, evidence correctness hay confidence semantic**.

CPU validator hiện kiểm:

1. Requested aspect keys/lines và Review1/Review2 format, cho phép layout repairs đã có.
2. NONE hoặc nonempty chunks; semicolon separators; không mix NONE với chunks.
3. Tổng `len(chunk.split())` mỗi review/aspect≤MAX_EVIDENCE_WORDS. Đây là whitespace word count, không phải tokenizer tokens.
4. Mọi evidence word thuộc normalized token set của đúng source. V4 cho phép noncontiguous/reordered words; không kiểm semantic equivalence/negation scope bằng model.
5. Không nhãn đứng riêng, R1/R2 hoặc target relation gắn với aspect. Từ thông thường `same`/`missing` bên trong evidence phrase được phép nếu vẫn grounded; nhánh explanation không nới rule này.
6. Nếu gold MISSING thì ít nhất một NONE; non-MISSING thì cả hai non-NONE.
7. Generation phải kết thúc EOS.

Các checks này không chứng minh evidence đúng aspect/đủ comparative information hoặc NONE đúng về semantic. P3 chỉ hướng dẫn Teacher tốt hơn, không nâng quality_status thành semantic certification.

#### Bước 6 — Retry và outputs

RETRIES=2 nghĩa là **tối đa2attempts tổng cộng**, không phải2retries sau lần đầu. Response invalid hoặc không EOS thì feedback chung được thêm vào user request, rồi generate lại toàn requested set. Không lưu/freeze từng aspect hợp lệ để partial retry.

Accepted được phân high/low:

- High: vẫn pass strict layout/contiguous grounding với high cap12.
- Low: cần token-grounded noncontiguous,13–14words hoặc layout repair.

Priority là phân loại strict/relaxed theo contract, không phải measured semantic confidence. Mẫu13–14words hữu ích có thể vẫn không được Student chọn nếu high đã đủ quota; giữ policy cũ để không đổi nhiều biến cùng P3.

Accepted shard được flush từng record; failures vào quality-review JSONL. Parent merge theo ID/prompt_hash/sample_hash/request_key. Toàn bộ record hoàn chỉnh trong shard được giữ, kể cả ngoài selection hiện tại, trước khi xoá shard. Recovery chỉ cách ly một fragment cuối chưa kết thúc dòng vào `.truncated-<hash>.bin`; dòng JSON hỏng ở giữa hoặc dòng hỏng đã có newline vẫn báo lỗi. Record JSON hợp lệ cuối file không có newline được thêm separator trước khi append. Priority cập nhật được persist bằng rewrite qua file tạm rồi replace; file tạm được dọn sau thao tác. Lưu raw_output, rationale, Gold, system/prompt, prompt_revision/hash, model, policy, priority reasons, EOS/token counts, self-NLL và timing/memory.

Sau run, in mẫu+prompt và metrics. Không thêm GPU verification pass. Student Distillation V4 tiếp tục import cùng V4 contract; Student V3 vẫn không nhận trực tiếp V4 records do contract khác. Student V4 đã đồng bộ nhận diện từ nguồn `same`/`missing` và kiểm giá trị gold hợp lệ; không đổi objective, sampling hoặc evaluation. Teacher và Student V4 từ chối boolean, nhãn thập phân ngoài miền và infinity trước khi chuyển kiểu; giữ mapping -1/0/1 và 2/None/NaN→MISSING cho dữ liệu hợp lệ.

#### Phạm vi và kiểm chứng bản guards 15/10

Đây là sửa tính đúng đắn của implementation, không phải contribution mới hoặc semantic verifier. Không đổi system prompt/few-shot P3, data split, label mapping hợp lệ, Student loss/mix hoặc evaluation. Không thêm model call/GPU pass. Preflight/revalidation dùng CPU; revalidation chỉ áp dụng cache của requests được chọn. Run cần rerun từ settings để worker source cập nhật.

15 regression tests V4 và 5 priority smoke tests đã pass trên CPU. Có kiểm cache-only run không sinh thêm token, recovery với selection nhỏ, ghi dở, priority cap, nhận diện label, nhãn đầu vào và worker tiếp tục sau input overflow. Static compile toàn bộ code cells pass. Không có full training hoặc model/tokenizer inference trên Kaggle trong kiểm tra này.

Các giới hạn semantic đã xác nhận vẫn còn: bỏ phủ định, sai aspect, bỏ evidence phía có thông tin và lặp từ có thể qua validator. High là đạt strict structural/grounding checks, không phải semantic confidence. Nhánh `no_gold` vẫn dùng gold trong acceptance/retry; không gọi đó là ablation gold-free, và chưa chỉnh vì mục tiêu hiện tại là `gold + evidence`.

### 3. Full system prompt — default gold/semantic/evidence

Snapshot hiện tại với MAX_EVIDENCE_WORDS=14:

```text
You extract compact, source-grounded aspect evidence from two reviews written by the same person.

### ASPECTS
appearance: color, clarity, head/foam, lacing
aroma: smell, nose, and aroma notes
palate: mouthfeel, body, carbonation, smoothness, texture
taste: flavor, sweetness, bitterness, aftertaste, finish

### LABELS
R1 = Review 1 is preferred for the aspect.
R2 = Review 2 is preferred for the aspect.
SAME = both reviews contain aspect evidence, but their evaluations are similar or the text does not establish a preference.
MISSING = at least one review lacks sufficient evidence.

### RULES
- Gold labels are authoritative; use them to extract evidence, not to predict or change labels.
- Identify aspects from context, but extract only source-supported evidence from the corresponding review. Do not invent missing information, sentiment or preference, or use external knowledge.
- Inspect each review independently for each aspect, using the same selection criteria.
- For R1/R2/SAME, both sides must be non-NONE. For MISSING, at least one side must be NONE. Retain evidence on the informative side; both NONE only when neither has sufficient evidence.
- Use compact fragments preserving negation, intensity, qualifiers and scope. Prefer evaluative wording when present; otherwise retain descriptions without inventing sentiment or preference. Remove redundant descriptors first.
- Prefer copied contiguous phrases; split non-adjacent evidence with semicolons. Keyword shortening is allowed only if meaning is preserved and every word occurs in its review, ignoring case/punctuation; no synonyms or new inflections.
- At most 14 total words across chunks per review/aspect; no required chunk count. Source commas may remain within chunks.
- No labels, numeric relations, verdicts or commentary; original evaluative wording is allowed.
- Return one line per requested aspect in appearance, aroma, palate, taste order, with both review sides on the same line.
### OUTPUT FORMAT
aspect: Review 1: <semicolon-separated evidence chunks or NONE> | Review 2: <semicolon-separated evidence chunks or NONE>
```

### 4. Few-shot trong full evidence chat

Đúng **hai synthetic few-shot examples**, tối đa hai. Ví dụ1 gắn gold preference với writer evaluation thay vì cường độ/descriptors; có negation ở appearance, contextual palate và taste SAME do đánh giá tương đương. Ví dụ2 giữ SAME do các thuộc tính taste khác nhau mà không thể hiện ưu tiên. Đây là minh hoạ, không phải benchmark evidence hoặc chứng minh semantic quality.

#### Ví dụ 1 — user

```text
Review 1:
The beer has an attractive bright amber color and a thick white head. Its intense citrus aroma is overpowering and unpleasant. Its pleasantly balanced caramel flavor ends in a clean finish.

Review 2:
The pale gold pour is not attractive, with a thin head that fades quickly. Its faint citrus aroma is subtle and delightful. It feels silky on the tongue. A pleasantly balanced toasted malt flavor leads into a clean finish.

Gold labels:
appearance=R1 aroma=R2 palate=MISSING taste=SAME

Provide evidence relevant to them.
```

#### Ví dụ 1 — assistant

```text
appearance: Review 1: attractive bright amber color ; thick white head | Review 2: not attractive ; thin head that fades quickly
aroma: Review 1: intense citrus aroma ; overpowering and unpleasant | Review 2: faint citrus aroma ; subtle and delightful
palate: Review 1: NONE | Review 2: feels silky on the tongue
taste: Review 1: pleasantly balanced caramel flavor ; clean finish | Review 2: pleasantly balanced toasted malt flavor ; clean finish
```

#### Ví dụ 2 — user

```text
Review 1:
The taste is mainly roasted coffee and dark chocolate.

Review 2:
The taste is mainly grapefruit and pine, with pronounced bitterness.

Gold labels:
appearance=MISSING aroma=MISSING palate=MISSING taste=SAME

Provide evidence relevant to them.
```

#### Ví dụ 2 — assistant

```text
appearance: Review 1: NONE | Review 2: NONE
aroma: Review 1: NONE | Review 2: NONE
palate: Review 1: NONE | Review 2: NONE
taste: Review 1: roasted coffee ; dark chocolate | Review 2: grapefruit and pine ; pronounced bitterness
```

Ví dụ1 tối đa7words/review/aspect, ví dụ2 tối đa5; pass current format/grounding/NONE/priority checks ở caps8/12/14. Gold numeric render cùng ý nghĩa1/−1/0/null; no_gold bỏ gold khỏi messages nhưng acceptance vẫn dùng dataset gold như limitation đã nêu. Hai ví dụ luôn output đủ bốn aspects; hard/explanation không thêm few-shot.

### 5. Actual user template và các options

```text
Review 1:
{review_1}

Review 2:
{review_2}

Gold labels:
appearance={gold_appearance} aroma={gold_aroma} palate={gold_palate} taste={gold_taste}

Provide evidence relevant to them.
```

- **numeric:** mappings thành1/−1/0/null; core extraction rules/format giữ nguyên. Gold và example gold được render theo active format.
- **no_gold:** bỏ label definitions/gold-conditioning/presence-rules block trong system và bỏ Gold labels trong user/example. Teacher vẫn sinh evidence, không predict labels. Tuy nhiên **worker hiện vẫn truyền dataset gold vào parser để kiểm presence**: đây là no-gold-input generation với gold-aware acceptance, không phải hoàn toàn gold-free pipeline. Chưa sửa vì mục tiêu hiện tại là gold + evidence; phải mô tả đúng hoặc sửa bằng experiment riêng trước claim ablation.
- **hard:** user thêm Student prediction, Wrong aspects và focused request; system thêm focus instruction. Chỉ return requested aspects, không có full few-shot. Aspect-subset hard generation đã có, không phải partial retry mới.
- **explanation:** system/revision cũ; không thuộc P3 enhancement và không dùng evidence few-shot.

Retry suffix evidence hiện tại (P6); feedback vẫn là lý do format/EOS tổng quát, không phải aspect/side diagnosis:

```text
Previous evidence response failed validation: {feedback}
Generate a new response following all system rules. Return only requested aspect lines, with both review sides on each line and at most 14 words per review/aspect.
```

Suffix nối vào actual user; model sinh lại toàn requested set, không nhìn thấy response lỗi cũ. MAX_EVIDENCE_WORDS vẫn lấy từ hyperparameter. Không có partial retry hoặc feedback chi tiết mới.

### 6. Diễn đạt phương pháp cho paper

#### Cơ chế tổng quát có thể mô tả

Cho input pair x=(x1,x2), aspect set A và labels y, Teacher sinh compact per-source evidence e theo `T(e | x, y, A, prompt)`. Output mỗi aspect gồm hai source sides. Prompt ưu tiên:

1. per-source evidence assessment;
2. preservation of negation/intensity/scope trong compact fragments;
3. deterministic source/format/presence validation với bounded full-request retries;
4. strict/relaxed artifact tagging để downstream sampling có provenance.

Đây là **label-conditioned offline evidence supervision**, không phải Teacher classification, soft-label KD hay Teacher fine-tuning. “Independent review assessment” là instruction, không chứng minh factorization/independence của model distribution; Teacher vẫn nhận joint pair/gold trong một call.

Task adapter định nghĩa domain/aspects, review columns, label semantics, presence constraints, output serializer và example. Có task-specific definitions/example trong paper là phù hợp để mô tả application; không đồng nghĩa mọi mechanism bị hardcode theo beer. Nhưng code hiện chưa là framework task-agnostic: CSV fields,4aspect names/regex, label set và model allowlist vẫn hardcoded. Muốn reuse domain mới phải thay adapter và kiểm validator tương ứng.

#### Claim được phép sau patch này

- Đã implement prompt/few-shot revision P3 và tách provenance/cache khỏi P2.
- Đã kiểm syntactic/parser/grounding/priority compatibility trên synthetic example ở semantic/numeric, gold/no_gold prompt modes và caps8/12/14.
- Không thêm verifier GPU call; Teacher/student protocol và budgets mặc định chưa đổi.

#### Claim chưa có bằng chứng

- P3 tăng accepted coverage, semantic relevance, F1 hoặc generalization.
- Gold-conditioned evidence là unbiased explanation hoặc chứng minh faithfulness.
- Token grounding bảo đảm đúng nghĩa, correct NONE hoặc đủ comparative signal.
- high/low là calibrated confidence; no_gold là gold-free acceptance.
- Pipeline đã generalize ngoài SUDO hoặc method mới hơn literature chỉ vì đổi prompt.

#### Thí nghiệm cần trước contribution claim

- P2 vs P3 trên cùng Teacher/model precision/train IDs, caps/attempt budget và decode settings; lưu versions/config/seed/source hashes đầy đủ. P3 đồng thời đổi wording và few-shot, nên so đó là một prompt package; muốn tách independent-side/context effect phải ablate từng phần/example.
- Report acceptance và error types theo aspect/source side, word/token distributions, retry cost, strict/relaxed counts. Format acceptance không thay semantic quality.
- Fixed stratified train/validation audit blind Teacher identity cho relevance, scope, negation/intensity và side absence; không mine test IDs. Chưa thêm audit vào production flow.
- Downstream Student control matched Gold/aux IDs/counts/updates/initialization; nếu accepted pools khác, tách common-ID comparison với end-to-end coverage comparison. Student vẫn reviews-only→4labels ở validation/test.
- Theo dõi Macro-class/Macro-aspect/per-class/per-aspect F1, pair-exact và runtime, xác nhận multi-seed nếu budget cho phép. Muốn task-general claim cần task/domain độc lập hoặc đánh giá transfer; đổi role title không đủ.

Không thực hiện refactor dataset adapter, validator semantic, no_gold acceptance hoặc partial retry trong patch này. Flow/prompt đủ để viết Methods minh bạch, **chưa đủ một mình để kết luận scientific contribution hoặc publication readiness**.

### 7. Trade-offs và limitations giữ lại

- Ưu tiên evaluative modifiers có thể bỏ bớt descriptors. Chọn compact fragments thay complete sentences để tránh target dài; cap14 vẫn có thể không giữ mọi trade-off trong review phức tạp.
- Prompt P3 ưu tiên giữ meaning nhưng validator V4 vẫn token-membership; vẫn có accepted evidence mất scope/order. Không nới thêm cap hoặc thêm model audit để xử lý bằng budget lớn.
- Independent-side instruction/few-shot có thể giảm NONE shortcut nhưng không enforce semantic completeness. Gold-presence authority vẫn có thể thúc chọn evidence yếu nếu gold/text khó khớp; không sửa gold từ trực giác.
- Có thêm/đổi prompt tokens và example content nên CPU/GPU sequence cost có thể đổi, dù model calls/weights không đổi. Đã đo toàn train bằng tokenizer Qwen3-8B cho P6 và cả retry (xem bảng audit); chưa đo tokenizer14B/Gemma. Kaggle preflight vẫn cần pass trước weights load khi đổi config/data/model.
- Evidence retry suffix được preflight trước model load; kiểm runtime vẫn giữ để tránh dừng worker vì request vượt cap. Feedback vẫn chung nên không xác định chính xác lỗi từng aspect/side; chi phí retry toàn request giữ như cũ.
- Cache records lưu prompt_revision/hash, validation_revision, high-priority cap và source text. Đổi high cap không làm generation hash đổi: cache priority được tính lại và persist, không cần GPU generation. Installed package/model/tokenizer revisions chưa được pin và lưu đầy đủ mỗi record; cần chốt environment/config cùng artifact trước các comparison dùng cho paper.

### 8. Chạy và kiểm tra

1. Upload notebook V4 đã sửa, đặt settings ở đầu và chạy từ trên xuống. P6 evidence mặc định; không copy prompt vào cell cuối hoặc chạy driver thiếu các cell capture.
2. Dùng OUTPUT_DIR/date riêng cho experiment P6; dù filename/hash đã tách revision, không manual-merge P2/P3/P4/P5/P6 rồi coi là một homogeneous teacher dataset.
3. Preflight full input gồm system/hai examples/reviews/template; không silent truncate. Không tăng caps nếu chưa thấy overflow.
4. Output pattern:

```text
{OUTPUT_DIR}/sudo_gold_evidence_v4/
 teacher_full_gold_evidence_Qwen3-8B_semantic_{DDMMYY}_p6-evaluative-context{anchor_suffix}.jsonl
```

5. Contract và quality policy vẫn `sudo_gold_evidence_v4` / `format_eos_multispan_token_grounded_v5`; Student V4 có thể import cùng schema. Không thay Student cap/priority tự động vì P3.

CPU checks cho prompt P3 trước đây:12 prompt/parser cases, negative grounding, full/hard message flow và explanation prompt/revision. Bản hiện tại:15 regression tests V4 +5existing priority tests pass; code cells compile. Parser/retry/runtime đã sửa theo mô tả ở trên; không full training/generation và không đo accuracy/acceptance/F1 mới.


---

<a id="enhancements"></a>

## Các enhancement Teacher đã chốt

## Teacher V4 — Tóm tắt các enhancement đã chốt

Cập nhật: 16/10/2026. Đã đối chiếu với code thực tế.

- Notebook: `teacher/SUDO_Teacher_Supervision_V4.ipynb`.
- Prompt evidence hiện tại: `p6-evaluative-context`. P3/P4/P5/P6 là **prompt revisions của cùng notebook V4**, không phải bốn notebook versions.
- Luồng ưu tiên: `full + gold + evidence`. Teacher chạy inference trên train để tạo auxiliary supervision; **không fine-tune weights Teacher**.

### 1. Mục tiêu và output

Teacher nhận hai review của cùng người viết và gold labels của bốn aspect: appearance, aroma, palate, taste. Teacher chỉ trích evidence phù hợp với gold; không tự dự đoán, đổi hoặc xuất lại nhãn.

Full mode luôn trả đúng bốn dòng, mỗi dòng gồm evidence riêng cho hai review:

```text
aspect: Review 1: <chunk ; chunk hoặc NONE> | Review 2: <chunk ; chunk hoặc NONE>
```

Evidence dùng để Student học task auxiliary; main task của Student vẫn là dự đoán đủ bốn nhãn từ hai review.

### 2. Các enhancement prompt đã áp dụng

| Phần | Quyết định hiện tại | Mục đích |
|---|---|---|
| Kiểm từng review độc lập | Với mỗi aspect, xét từng phía riêng; giữ evidence ở phía có thông tin. MISSING không đồng nghĩa cả hai phía NONE. | Hạn chế bỏ mất thông tin một phía. |
| Chọn evidence | Giữ fragments ngắn và aspect-specific. Giữ negation, intensity, qualifier và scope theo rule đã có; ưu tiên evaluative wording nếu nguồn có, nếu không thì giữ mô tả. | Giữ tín hiệu đánh giá mà không ép Teacher viết explanation dài hoặc tự thêm sentiment. |
| Few-shot 1 — **đề xuất 1 đã áp dụng** | Appearance có `attractive`/`not attractive`. Aroma mạnh nhưng `overpowering and unpleasant` đối lập với aroma nhẹ nhưng `subtle and delightful`. | Gold preference được hỗ trợ bởi đánh giá của người viết, không dựa vào giả định mạnh hơn/lâu tan hơn mặc nhiên tốt hơn. |
| SAME/0 — **đề xuất 2 đã áp dụng** | Cả hai có aspect evidence; đánh giá tương tự **hoặc văn bản không xác lập ưu tiên**. | Bao quát cả tương đương và khó so sánh giữa các thuộc tính khác nhau. SAME không biểu thị sự thiếu chắc chắn của model; gold vẫn authoritative. |
| Hiểu context — **đề xuất 3 đã áp dụng** | Nhận diện aspect từ ngữ cảnh, nhưng chỉ lấy source-supported evidence. Không bịa missing information, sentiment hoặc preference; không dùng kiến thức ngoài. | Ví dụ `feels silky on the tongue` vẫn được nhận diện là palate dù không có từ palate/mouthfeel. |
| Giới hạn few-shot | Giữ đúng **hai ví dụ**, có assert tối đa hai trong cấu hình và chat builder. | Minh hoạ đủ các tình huống mà không làm context tăng không kiểm soát. |
| Prompt gọn | P4 system: 515 từ → P5: 291 từ → P6 hiện tại: **309 từ**. Gộp các rule trùng ý; giữ aspect definitions, gold authority, grounding, NONE và format. | Giảm instruction overhead. Đây là whitespace word counts, không phải token counts. |
| Retry — **đề xuất 5 đã áp dụng** | Dùng `Generate a new response following all system rules`, không dùng `Correct it`. Word cap lấy từ hyperparameter. | Mô tả đúng việc sinh lại vì chat không chứa response lỗi trước đó. |

Hai few-shot hiện tại:

1. **Preference có đánh giá rõ:** appearance=R1, aroma=R2; palate=MISSING nhưng giữ evidence Review 2; taste=SAME do hai đánh giá tích cực tương đương. Mỗi review/aspect tối đa 7 từ.
2. **Không thể hiện ưu tiên:** taste của Review 1 mô tả roasted coffee/dark chocolate, Review 2 mô tả grapefruit/pine/bitterness; gold taste=SAME. Ba aspect khác MISSING. Ví dụ này giữ nguyên từ P4.

### 3. Contract và validation được giữ

- Contract: `sudo_gold_evidence_v4`; quality policy: `format_eos_multispan_token_grounded_v5`.
- Có thể lấy evidence ở nhiều vị trí. Chunks phân cách bằng `;`, không yêu cầu số chunks cố định. `A;B`, `A; B`, `A ; B` đều hợp lệ; comma có thể nằm trong chunk.
- Mỗi từ evidence phải xuất hiện trong **đúng review**, sau chuẩn hoá hoa thường/dấu câu/whitespace. V4 chấp nhận keyword/noncontiguous evidence; không bắt toàn chunk phải là một substring liên tục để được accepted.
- `MAX_EVIDENCE_WORDS=14`: tổng số từ trên **mỗi review/aspect**, cộng qua mọi chunk, tính bằng whitespace splitting. Không phải 14 từ cho cả pair hoặc 14 từ riêng từng chunk.
- Không xuất nhãn, target relations hay verdict được thêm vào. Từ đánh giá có trong nguồn được phép; từ thông thường `same`/`missing` trong phrase không tự bị coi là label leakage.
- R1/R2/SAME: cả hai phía non-NONE. MISSING: ít nhất một phía NONE; cả hai NONE chỉ phù hợp khi cả hai thiếu evidence. Validator kiểm quan hệ NONE/gold nhưng chưa xác minh semantic absence.
- Bắt buộc kết thúc EOS. `RETRIES=2` là tối đa **hai attempts tổng cộng**; retry sinh lại toàn requested set. Feedback hiện còn tổng quát.
- High/low giữ chính sách hiện có: high đạt strict layout, contiguous grounding và cap 12; low có thể cần noncontiguous token grounding, 13–14 từ hoặc safe layout repair. Đây là mức strictness, **không phải semantic confidence**. Student dùng high trước low theo quota.

### 4. Settings và độ dài input đã kiểm

```python
MODE = "full"
TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
TEACHER_MODEL = "Qwen/Qwen3-8B"
NUM_GPUS = 2
QUANT_4BIT = True
MAX_INPUT_TOKENS = 2560
MAX_NEW_TOKENS = 384
MAX_REVIEW_CHARS = None
MAX_EVIDENCE_WORDS = 14
HIGH_PRIORITY_MAX_EVIDENCE_WORDS = 12
RETRIES = 2
```

Đã đo đủ **3.320 train pairs** bằng tokenizer chính thức Qwen3-8B, gồm system, hai few-shot, reviews/gold thực tế, chat template/generation prefix và cả hai loại suffix retry có thể xuất hiện:

| Format | Max input ban đầu | Max kể cả retry | Mẫu vượt 2.560 |
|---|---:|---:|---:|
| semantic | 1.874 | 1.938 | 0/3.320 |
| numeric | 1.862 | 1.926 | 0/3.320 |

Cap còn ít nhất **622 token headroom** trên tập đã đo. Giữ review đầy đủ, không silent truncation. Cap là ngưỡng kiểm tra, không padding mọi input lên 2.560. Hai GPU chạy hai Teacher replicas xử lý các request khác nhau; không gộp VRAM.

Kết quả chỉ áp dụng cho P6/full/gold/evidence/Qwen3-8B và dữ liệu đã đo. Đổi model, prompt, dataset hoặc hard requests cần preflight lại. Chi tiết revision tokenizer, dataset checksums và phân phối nằm trong `TEACHER_V4_INPUT_LENGTH_AUDIT.json`.

### 5. Sửa correctness đi kèm, không phải contribution nghiên cứu

- Cache kiểm sample hash/request key và validate lại trước reuse; tính lại priority khi cần.
- Recovery giữ records hoàn thành ngoài selection; cách ly fragment cuối JSONL ghi dở.
- Preflight retry trước model load; runtime input overflow chỉ loại request liên quan thay vì dừng worker.
- Teacher/Student V4 đồng bộ phân biệt từ nguồn với target labels và từ chối nhãn gold đầu vào sai miền/boolean trước khi chuyển kiểu; giữ mapping hợp lệ.
- Prompt revision nằm trong tên output/cache để phân biệt P6 với P5 và các revisions trước. Không merge các revisions rồi coi như cùng một prompt package.

Các cơ chế này phục vụ chạy ổn định và tái lập, không tự làm phương pháp có tính mới hoặc tăng chất lượng evidence.

### 6. Chưa áp dụng và giới hạn cần giữ rõ

- **Đề xuất 4 mới chưa áp dụng:** không thêm rule bắt source word order trong từng chunk, rule xử lý contrast/cherry-picking mới hoặc semantic checks tương ứng. Rule negation/intensity/scope đã có trước đó vẫn giữ nguyên.
- Chưa thêm feedback riêng theo aspect/review/chunk; chưa có partial retry hoặc model audit.
- Không đổi Student objective, loss, sampling hoặc evaluation trong các lần chỉnh Teacher prompt. Các đề xuất đồng bộ thêm Student SAME/context mới ở mức review, chưa implement.
- `no_gold` hiện chỉ bỏ gold khỏi generation prompt; acceptance/retry vẫn có gold dependency. Chưa dùng nó để claim một pipeline gold-free.
- Token/contiguous grounding chưa bảo đảm đúng aspect, giữ đủ phủ định/scope, đúng NONE hoặc đủ comparative information. Ví dụ `good taste` vẫn có thể được trích từ `Not good taste` và qua strict grounding.
- **20 test CPU pass**, source cells/worker compile và token audit pass. Chưa có generation/training mới để chứng minh P6 tăng semantic quality, accepted coverage hoặc Student F1.

Full system, hai few-shot và retry hiện tại được render trong `SPEC_IMPLEMENTATION_REFERENCE.md#flow-and-prompts`. Khi dùng cho paper, mô tả đây là **gold-conditioned offline evidence supervision**; hiệu quả và khả năng generalize cần chứng minh bằng thí nghiệm có controls phù hợp.


---

<a id="validity-priority"></a>

## Quy tắc hợp lệ và priority V3/V4

## Xác định Teacher evidence hợp lệ và mức ưu tiên

Tài liệu này áp dụng cho Teacher/Student Distillation V3 và V4. Mục tiêu là giữ dữ liệu được phục hồi nhưng không để dữ liệu theo rule nới lỏng thay thế dữ liệu V3 nghiêm ngặt khi train Student.

Từ revision `p3-independent-context`, Teacher V4 đã đổi prompt/few-shot để kiểm từng review độc lập và giữ negation/intensity/scope trong fragments ngắn. Validator, cap 14/high cap 12 và priority policy dưới đây giữ nguyên. `high/low` biểu thị strict/relaxed contract, không phải đo semantic correctness hoặc confidence. Flow và full prompt: [`SPEC_IMPLEMENTATION_REFERENCE.md#flow-and-prompts`](SPEC_IMPLEMENTATION_REFERENCE.md#flow-and-prompts).

### 1. Mẫu hợp lệ theo chuẩn V3 nghiêm ngặt (`high`)

Một record chỉ được coi là hợp lệ khi đáp ứng toàn bộ điều kiện chung sau:

- `id`, `sample_hash`, label format, gold label, Teacher condition và supervision contract khớp dataset/run.
- Generation kết thúc bằng EOS.
- Có đúng các aspect được yêu cầu, đúng thứ tự và đúng format `Review 1: ... | Review 2: ...`.
- Mỗi phía là `NONE` hoặc một hay nhiều chunk không rỗng; dấu `;` phân cách chunk.
- Tổng số từ trên mỗi review/aspect không vượt 12.
- Từng chunk xuất hiện liên tiếp trong đúng review sau khi chuẩn hóa hoa thường, dấu câu và khoảng trắng.
- Không chứa semantic label hoặc quan hệ số gắn với aspect như `aroma=-1`.
- Với `MISSING/null`, ít nhất một review phải là `NONE`; với nhãn còn lại, cả hai review phải có evidence.

Record đạt toàn bộ điều kiện trên được ghi:

```json
{
  "quality_status": "accepted",
  "quality_priority": "high",
  "priority_policy": "v3_strict_first_v1",
  "priority_reasons": ["passes_v3_strict"]
}
```

Các từ như `better` chỉ được phép khi chúng thực sự được copy từ review. Semantic label (`R1`, `R2`, `SAME`, `MISSING`) và numeric target relation vẫn luôn bị loại.

### 2. Mẫu hợp lệ nhờ rule V4 nới lỏng (`low`)

V4 vẫn yêu cầu format có thể chuẩn hóa an toàn, EOS, đúng quan hệ `NONE`/gold, không leakage và mọi evidence word phải có trong đúng review. Record được giữ nhưng gắn `low` nếu cần ít nhất một rule sau:

- `token_grounded_noncontiguous`: mọi từ đều có trong review nhưng chunk không phải một span liên tiếp nguyên văn;
- `evidence_words_over_v3_limit`: có 13–14 từ trên một review/aspect;
- `safe_layout_repair`: sửa được lỗi layout an toàn như thứ tự dòng, code fence hoặc Review 2 bị tách dòng;
- `recovered_from_quality_review`: record được phục hồi từ file quality-review thay vì được validator V3 chấp nhận trực tiếp.

`low` không có nghĩa là record sai. Nó chỉ có độ tin cậy thấp hơn record đạt chuẩn V3 nghiêm ngặt. Evidence có từ không xuất hiện trong review, sai `NONE`, leakage, thiếu EOS hoặc format không sửa chắc chắn được vẫn bị loại.

Riêng priority mix 14B V3 dùng policy `token_grounded_noncontiguous_balanced_v1`. Mỗi mẫu low trong file này phải thỏa thêm các điều kiện hẹp:

- chỉ có đúng một evidence chunk không liên tục;
- chunk đó dài tối đa 3 từ;
- từng từ đều xuất hiện trong đúng review;
- không cần sửa layout, không vượt 12 từ, không sai `NONE`, không leakage;
- selection deterministic với seed 42 và tối ưu phân phối bốn nhãn theo từng aspect trong candidate pool.

File mix giữ toàn bộ 1.313 high và thêm đúng 110 low, đạt 1.423 auxiliary records. Dataset strict gốc vẫn được giữ nguyên.

Ví dụ metadata:

```json
{
  "quality_status": "accepted",
  "quality_priority": "low",
  "priority_policy": "v3_strict_first_v1",
  "priority_reasons": ["token_grounded_noncontiguous"]
}
```

### 3. Cách Student chọn Teacher evidence

Student vẫn tính số auxiliary examples cần dùng từ `TRAIN["rationale_label_fraction"]`. Sau đó notebook áp dụng `high_then_low_v1`:

1. Chọn ngẫu nhiên có seed từ pool `high`.
2. Chỉ khi quota lớn hơn toàn bộ pool `high` mới lấy thêm pool `low`.
3. Chỉ lặp example nếu cả hai pool duy nhất đã dùng hết mà quota vẫn chưa đủ.
4. Nếu cùng một ID xuất hiện nhiều lần, record `high` thay thế record `low`.

Student V3 chỉ cho phép evidence không liên tục khi record khai báo đồng thời `quality_priority=low`, reason `token_grounded_noncontiguous` và đúng `low_priority_validation_policy`. High vẫn phải vượt validator contiguous V3 như trước.

Notebook ghi `teacher_priority_selection.json` gồm số lượng high/low có sẵn, số đã chọn, ID đã chọn và số slot bị lặp. Với file cũ chưa có metadata priority:

- Student V3 coi record V3 strict chưa phục hồi là `high`; record có recovery metadata là `low`.
- Student V4 tự kiểm tra lại chuẩn V3 để suy ra `high/low`; khai báo `high` sai sẽ tự bị hạ xuống `low`.

Priority chỉ quyết định thứ tự lấy auxiliary evidence. Gold-label examples vẫn luôn được giữ đầy đủ và evaluation không thay đổi.


---

<a id="prompt-history"></a>

## Snapshot đối chiếu prompt P4/P5

> Historical snapshot: file này giữ nguyên đối chiếu P4/P5 trước enhancements1/2/3/5. Notebook hiện dùng `p6-evaluative-context`; full prompt/examples/retry hiện tại nằm trong `SPEC_IMPLEMENTATION_REFERENCE.md#flow-and-prompts`. Các đoạn P5 dưới đây không tự cập nhật theo notebook.

## Teacher V4 — full prompts trước và sau rút gọn

Ngày: 16/10/2026. Phạm vi: MODE=full, TEACHER_CONDITION=gold, TEACHER_SUPERVISION=evidence, LABEL_FORMAT=["semantic"], MAX_EVIDENCE_WORDS=14. Đây là hai prompt revisions của cùng notebook V4, không phải Teacher V2/V3. Nội dung system và hai few-shot bản trước lấy từ snapshot trước chỉnh sửa; bản hiện tại render trực tiếp từ notebook. Đây là nội dung messages; special tokens và generation prefix do tokenizer chat template chèn, Qwen dùng enable_thinking=False.

| Thành phần | P4 trước rút gọn | P5 hiện tại |
|---|---|---|
| Revision | p4-same-examples | p5-compact-evidence |
| System — whitespace words, không phải tokens | 515 | 291 |
| Few-shot | 2 | 2, giữ nguyên |
| Review thật | Đầy đủ khi MAX_REVIEW_CHARS=None | Đầy đủ khi MAX_REVIEW_CHARS=None |
| Contract/validator | V4 | Không thay đổi |

P5 gộp các rules trùng nhau, giữ điều kiện nguồn, gold/NONE, negation/intensity/scope, cap động và output format. Có thêm diễn đạt rõ: nguồn chỉ mô tả thì không tự thêm sentiment/preference. Đây là thay đổi prompt package; chưa có bằng chứng chất lượng evidence hoặc F1 không đổi. Không merge P4/P5 như một prompt revision.

### A. Prompt trước rút gọn — p4-same-examples

#### Message 1 — system

```text
You are an analyst extracting compact, source-grounded evidence for aspect-wise comparison.
Extract evidence from two reviews written by the same person.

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
- Check each review independently for each aspect before selecting its evidence; do not let the other review determine whether this side has evidence.
- A missing relation does not mean both reviews lack evidence. Retain evidence on every side where it exists.
- R1, R2, and SAME are non-missing relations: both reviews must contain explicit aspect evidence.
- For R1, R2, and SAME, NEVER use NONE on either side; provide at least one evidence chunk from each review.
- For MISSING, at least one review must be NONE; preserve evidence for the other review when it exists.
- Use NONE for both reviews only when neither review contains sufficient explicit evidence.
- Gold presence is authoritative: do not replace a required non-NONE side with your own missing judgment.
- Select the shortest useful phrases that preserve the aspect-specific evaluation. Prioritize these over extra descriptive keywords.
- Keep negation, intensity, and qualifiers with the words they modify; do not reverse polarity or detach them from their scope when shortening.
- Apply the same selection criteria to both reviews; retain their relevant evaluative wording without forcing equal lengths or chunk counts.
- Use fragments, not complete sentences or explanations. Overall praise is evidence only when it explicitly describes the requested aspect.
- Prefer contiguous phrases copied directly from the corresponding review. For non-adjacent evidence, prefer separate semicolon chunks.
- Shortened keyword-style evidence is allowed when it preserves the source meaning. Every output word must occur in its corresponding review, ignoring case and punctuation.
- Do not introduce synonyms, new inflections, or grammar words absent from that review; preserve source word order when practical.
- Separate chunks with semicolons; source commas may remain within chunks. Use only as many chunks as needed, with no required count.
- Across all chunks for one review/aspect, use at most 14 words. Remove redundant descriptors before words needed to preserve evaluation.
- Do not add verdicts, labels, numeric relations, headings, or commentary. Exact source evaluative wording is allowed.
- Return every requested aspect exactly once, in canonical order; keep both review sides on the same physical line.
### OUTPUT FORMAT
aspect: Review 1: <semicolon-separated evidence chunks or NONE> | Review 2: <semicolon-separated evidence chunks or NONE>
```

#### Message 2 — user, few-shot 1

```text
Review 1:
This ale pours bright amber under a thick white head that lasts. The nose is not very fragrant, with only faint citrus notes. Its pleasantly balanced caramel flavor ends in a clean finish.

Review 2:
The beer pours pale gold with a thin head that disappears quickly. Its intensely fragrant citrus aroma rises clearly from the glass. It has a smooth medium body. A pleasantly balanced toasted malt flavor leads into a clean finish.

Gold labels:
appearance=R1 aroma=R2 palate=MISSING taste=SAME

Provide evidence relevant to them.
```

#### Message 3 — assistant, few-shot 1

```text
appearance: Review 1: thick white head that lasts ; bright amber | Review 2: thin head that disappears quickly ; pale gold
aroma: Review 1: nose is not very fragrant ; faint citrus notes | Review 2: intensely fragrant citrus aroma
palate: Review 1: NONE | Review 2: smooth medium body
taste: Review 1: pleasantly balanced caramel flavor ; clean finish | Review 2: pleasantly balanced toasted malt flavor ; clean finish
```

#### Message 4 — user, few-shot 2

```text
Review 1:
The taste is mainly roasted coffee and dark chocolate.

Review 2:
The taste is mainly grapefruit and pine, with pronounced bitterness.

Gold labels:
appearance=MISSING aroma=MISSING palate=MISSING taste=SAME

Provide evidence relevant to them.
```

#### Message 5 — assistant, few-shot 2

```text
appearance: Review 1: NONE | Review 2: NONE
aroma: Review 1: NONE | Review 2: NONE
palate: Review 1: NONE | Review 2: NONE
taste: Review 1: roasted coffee ; dark chocolate | Review 2: grapefruit and pine ; pronounced bitterness
```

#### Message 6 — user, mẫu thực tế

```text
Review 1:
{review_1}

Review 2:
{review_2}

Gold labels:
appearance={gold_appearance} aroma={gold_aroma} palate={gold_palate} taste={gold_taste}

Provide evidence relevant to them.
```

#### Suffix chỉ thêm khi retry

Đoạn này nối vào cuối Message 6, không tạo message mới và không chèn response lỗi vào chat. System và hai few-shot vẫn có mặt.

```text
Previous evidence response failed validation: {feedback}
Return every requested aspect exactly once, with both reviews on the same line. For every non-missing gold relation, BOTH reviews must be non-NONE. Prefer exact contiguous source phrases and split non-adjacent evidence into semicolon chunks. Every output word must occur in its corresponding review. Use at most 14 total words per review/aspect. Use NONE only on a side allowed to be missing by the gold relation.
```

### B. Prompt sau rút gọn — p5-compact-evidence (snapshot)

#### Message 1 — system

```text
You extract compact, source-grounded aspect evidence from two reviews written by the same person.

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
- Gold labels are authoritative; use them to extract evidence, not to predict or change labels.
- Use only explicit, aspect-specific evidence from the corresponding review; do not infer or use external knowledge.
- Inspect each review independently for each aspect, using the same selection criteria.
- For R1/R2/SAME, both sides must be non-NONE. For MISSING, at least one side must be NONE. Retain evidence on the informative side; both NONE only when neither has sufficient evidence.
- Use compact fragments preserving negation, intensity, qualifiers and scope. Prefer evaluative wording when present; otherwise retain descriptions without inventing sentiment or preference. Remove redundant descriptors first.
- Prefer copied contiguous phrases; split non-adjacent evidence with semicolons. Keyword shortening is allowed only if meaning is preserved and every word occurs in its review, ignoring case/punctuation; no synonyms or new inflections.
- At most 14 total words across chunks per review/aspect; no required chunk count. Source commas may remain within chunks.
- No labels, numeric relations, verdicts or commentary; original evaluative wording is allowed.
- Return one line per requested aspect in appearance, aroma, palate, taste order, with both review sides on the same line.
### OUTPUT FORMAT
aspect: Review 1: <semicolon-separated evidence chunks or NONE> | Review 2: <semicolon-separated evidence chunks or NONE>
```

#### Message 2 — user, few-shot 1

```text
Review 1:
This ale pours bright amber under a thick white head that lasts. The nose is not very fragrant, with only faint citrus notes. Its pleasantly balanced caramel flavor ends in a clean finish.

Review 2:
The beer pours pale gold with a thin head that disappears quickly. Its intensely fragrant citrus aroma rises clearly from the glass. It has a smooth medium body. A pleasantly balanced toasted malt flavor leads into a clean finish.

Gold labels:
appearance=R1 aroma=R2 palate=MISSING taste=SAME

Provide evidence relevant to them.
```

#### Message 3 — assistant, few-shot 1

```text
appearance: Review 1: thick white head that lasts ; bright amber | Review 2: thin head that disappears quickly ; pale gold
aroma: Review 1: nose is not very fragrant ; faint citrus notes | Review 2: intensely fragrant citrus aroma
palate: Review 1: NONE | Review 2: smooth medium body
taste: Review 1: pleasantly balanced caramel flavor ; clean finish | Review 2: pleasantly balanced toasted malt flavor ; clean finish
```

#### Message 4 — user, few-shot 2

```text
Review 1:
The taste is mainly roasted coffee and dark chocolate.

Review 2:
The taste is mainly grapefruit and pine, with pronounced bitterness.

Gold labels:
appearance=MISSING aroma=MISSING palate=MISSING taste=SAME

Provide evidence relevant to them.
```

#### Message 5 — assistant, few-shot 2

```text
appearance: Review 1: NONE | Review 2: NONE
aroma: Review 1: NONE | Review 2: NONE
palate: Review 1: NONE | Review 2: NONE
taste: Review 1: roasted coffee ; dark chocolate | Review 2: grapefruit and pine ; pronounced bitterness
```

#### Message 6 — user, mẫu thực tế

```text
Review 1:
{review_1}

Review 2:
{review_2}

Gold labels:
appearance={gold_appearance} aroma={gold_aroma} palate={gold_palate} taste={gold_taste}

Provide evidence relevant to them.
```

#### Suffix chỉ thêm khi retry

Đoạn này nối vào cuối Message 6, không tạo message mới và không chèn response lỗi vào chat. System và hai few-shot vẫn có mặt.

```text
Previous evidence response failed validation: {feedback}
Correct it under all system rules. Return only requested aspect lines, both review sides per line, at most 14 words per review/aspect.
```

### C. Nếu dùng prompt P4: giới hạn review và input

Khuyến nghị giữ `MAX_REVIEW_CHARS=None` để không làm mất evidence giữa review. Một số ký tự cố định không bảo đảm số token cố định. Khi đặt MAX_REVIEW_CHARS thành số nguyên, code rút gọn từng review bằng cách giữ đầu/cuối và bỏ giữa; việc này có thể mất negation hoặc thông tin aspect trong khi gold vẫn giữ nguyên.

```python
MAX_REVIEW_CHARS = None
MAX_INPUT_TOKENS = 2560  # Mức thử nếu log hiện tại báo 2110 > 2048; phải pass preflight.
MAX_NEW_TOKENS = 384
```

Nếu 2110 là maximum đã đo của mọi base/retry prompt, cap2560 có450tokens headroom. Nếu 2110 chỉ là request đầu tiên vượt cap, chưa biết maximum thực tế của corpus; cần chạy preflight lại. Không khẳng định cap2560 đủ cho mọi mẫu. Chọn cap cuối theo maximum của cả chat ban đầu/retry + margin, không theo số ký tự review. Preflight kiểm trước model load và không cắt token.

MAX_INPUT_TOKENS chỉ là ngưỡng kiểm tra trong code, không padding mỗi mẫu tới2560. MAX_NEW_TOKENS là budget output, không nằm trong input cap; input+output vẫn phải vừa model context và VRAM. Tài liệu này không thay đổi settings/notebook hoặc đo VRAM/token Teacher mới.

Tại thời điểm snapshot, notebook dùng P5; chỉ đổi MAX_INPUT_TOKENS không khôi phục P4. Nếu quay về P4, cần dùng cả system và retry P4, giữ hai examples, đúng prompt_revision/cache provenance và chạy từ settings. Không đổi notebook về P4 trong tác vụ này.

SHA256 notebook tại thời điểm snapshot P5: `d43133efe377da57f07336fd704443169f40e729330e181abf381c186c472fff`.


</details>

<details>
<summary>Student: implementation, quyết định review và thiết kế các nhánh</summary>

# Student — implementation, enhancement và kết quả đã chạy

Gom tài liệu ngày 16/10/2026.

Phần implementation và quyết định review mô tả code V4–V6. Phần thiết kế giữ phương án ban đầu, không phải API/config hiện tại; H2 chưa implement. Bảng kết quả cuối là snapshot V1–V3, không phải kết quả V4–V6. Cách chạy và cấu hình nằm trong GUIDE_TRAINING.md.

- [Implementation hiện tại](#implementation)
- [Các quyết định sau review 16/10/2026](#review-decisions)
- [Thiết kế H1–H6 và research rationale](#design-notes)
- [Kết quả Student V1–V3 đã xác nhận ngày 13/10/2026](#training-status)


---

<a id="implementation"></a>

## Implementation hiện tại

## Student — Các enhancement đã implement

Cập nhật 17/10/2026. Tám notebook độc lập V4/V5/V6/V6.1, chỉ gold/evidence/semantic. Cấu hình và controls trong `GUIDE_TRAINING.md#student-v4-v6` cùng folder. Các phần quyết định review và thiết kế phía sau giữ mốc thời gian lịch sử.

| Version | Hai notebook | Enhancement |
|---|---|---|
| V4 | `SUDO_Student_Rationale_V4.ipynb`, `SUDO_Student_LabelFirst_V4.ipynb` | H1 riêng Label-First, H4 curriculum, H6 swap ratio0–1/default0 |
| V5 | `SUDO_Student_Rationale_V5.ipynb`, `SUDO_Student_LabelFirst_V5.ipynb` | Kế thừa V4 + H3 Token Cleaning |
| V6 | `SUDO_Student_Rationale_V6.ipynb`, `SUDO_Student_LabelFirst_V6.ipynb` | Kế thừa V5 + H5 bridge/replay controls |
| V6.1 | `SUDO_Student_Rationale_V6_1.ipynb`, `SUDO_Student_LabelFirst_V6_1.ipynb` | Nhánh độc lập V4 + H5; không H3, không cần V5 hoặc reference adapter |

V6.1 giữ H1 riêng Label-First, H4 curriculum, H6 swap mặc định tắt và thêm cùng bridge/replay như V6. `CLEANING` được cố định `off` trong setup; mọi target token evidence vẫn nhận loss. `REFERENCE_CHECKPOINT_PATH=None` dùng frozen base cho curriculum như V4, không yêu cầu best V4 và không warm-start. Default 1.7B/3 epochs/input2048/total2560/2GPU giữ nguyên. Validation/test chỉ có reviews, dự đoán đủ bốn labels. V6 cộng dồn V5 vẫn giữ nguyên để làm nhánh so sánh riêng.

Để đo H5, dùng V6.1 `evidence` vs V6.1 `replay`, giữ cùng Teacher/data/model/seed/config và kiểm `paired_control.fingerprint`. So V6.1 trực tiếp với V4 chưa tách được hiệu ứng thêm Gold/steps. So V6.1 với V6 mặc định còn khác nguồn difficulty (base vs reference V4), nên không quy mọi chênh lệch cho H3; muốn cô lập H3 phải giữ cùng nguồn difficulty/reference và các điều kiện chung.

- **H1:** offsets full target xác định label/aux groups; combined loss normalize hai sections riêng. α mặc định bằng mean hệ số label của weighted-token control trên selected train targets; label-only giữ convention cũ. Debug decode groups trước train.
- **H3:** frozen base/reference Student cùng model/tokenizer score NLL_base−NLL_reference. Chỉ mask lexical auxiliary loss theo quota; labels/format/NONE/EOS được bảo vệ, context giữ nguyên. Reference là best adapter V4 cùng strategy, không warm-start training. Có random-mask/off controls.
- **H4:** mean lexical NLL làm difficulty; chỉ đổi ordering auxiliary, không đổi selection/exposure. Strength decay đến random ở epoch cuối; global sampler rồi Accelerate shard một lần. Fixed padding IDs và per-epoch manifest.
- **H5:** reviews+Teacher evidence→joint4Gold ở train; inference reviews-only. Evidence/replay cùng IDs/Gold/count/scale/optimizer budget. Scale0.1 không phải tỷ lệ dataset. Chưa presence-only/lexical-shuffle controls hoặc semantic audit bridge candidates.
- **H6:** thay tỷ lệ label-only slots bằng pair đảo chiều; R1↔R2, SAME/MISSING giữ nguyên. Không append data hoặc swap evidence targets; default0. Chưa position-bias diagnostic riêng.

Rationale giữ hai tasks label-only/evidence-only. Label-First dùng label-only và label+evidence targets. `LABEL_FRACTION=0.7` là tỷ lệ examples, không phải token weights; combined cũng chứa Gold. Giữ high-before-low, unique-before-repeat, Teacher revalidation, preprocessing/splits/Gold mapping/evaluator. Prompt Student cập nhật SAME và aspect recognition theo context cho khớp Teacher P6.

Defaults: Qwen3-1.7B,3epochs,input2048,total2560,NF4,2GPU DDP,LR2e-4,batch/GPU1,accum4,LoRAr16/alpha32/dropout0.05. Prompts ngay sau settings. Preflight actual targets, không silent truncation. Scoring GPU0 trước train; training/inference hai GPU.

Teacher V4 không đổi. V2/V3/Legacy và historical results giữ nguyên. H2 context overlay, hard mining, confidence/stratification, exact-resume và các hướng khó ngoài scope. Static/CPU checks không thay thế pilot Kaggle; chưa claim F1 gain hoặc reproduce nguyên bản paper.

Cập nhật sau review16/10: kiểm đủ scoring-cache phases trước reuse; best/epoch adapter provenance đầy đủ, reference scoring từ chối strategy chưa xác minh; diagnostics cộng dồn microbatches và reduce ranks, tách bridge/replay. Manifest bổ sung actual supervision exposure dự kiến có padding, difficulty fingerprint và paired evidence/replay spec. Không đổi loss backward, H1/H3/H4/H5/H6 semantics hoặc thêm baseline/max-steps/chunk-cleaning. Quyết định từng nhận xét nằm trong `SPEC_IMPLEMENTATION_REFERENCE.md#review-decisions`.


---

<a id="review-decisions"></a>

## Các quyết định sau review 16/10/2026

## V4–V6 — Quyết định sau đối chiếu review

Ngày16/10/2026. Đã đối chiếu checklist review V4–V6 với sáu notebooks, runtime nhúng, builder và tests. Kết quả từng nhận xét được giữ đầy đủ trong các bảng dưới; checklist trước sửa đã được xoá khi dọn tài liệu ngày31/10/2026 để tránh nhầm với lỗi còn tồn tại. Review được coi là danh sách giả thuyết cần xác minh, không phải đặc tả phải implement toàn bộ.

### 1. Lỗi đúng và đã sửa

| Nhận xét | Kết luận | Bằng chứng và cách sửa |
|---|---|---|
| Cache cleaning `off→score` có thể thiếu base | **FIXED — bug tái hiện được** | Trước sửa: cùng key cache chỉ có `reference`, `cache_hit=True`, rồi `apply_scores` báo `KeyError('base')`. `score_records` giờ kiểm từng slot/phase, độ dài target và finite/nonnegative NLL; reuse phần hợp lệ, chỉ tính bổ sung phần thiếu/hỏng. Không đổi NLL/cleaning formula. Superset cache dùng cho mode off trả đúng required phases. |
| Best adapter thiếu provenance/strategy bị mặc định là khớp | **FIXED** | `ValidationCallback` trước đây chỉ save adapter weights; tokenizer được save cuối run, không ghi best metadata. Giờ best adapter save tokenizer+metadata ngay khi được chọn; lưu model/strategy/semantic, dataset/Teacher hash, initialization, seed, epoch/step, experiment signature và validation selection. Epoch checkpoint dùng cùng helper. Reference scoring yêu cầu metadata xác nhận model/strategy/format hoặc parent run manifest, không lấy strategy hiện tại làm default. |
| Loss diagnostics chỉ là một microbatch local | **FIXED** | Trước sửa, `compute_loss` lấy một microbatch quanh mốc logging; đây không phải mean của toàn khoảng logging. Giờ cộng numerator/count từ mọi microbatches, all-reduce sums trên ranks ở `Trainer.log`, rồi chia global counts. Bridge/replay có diagnostics riêng. Flush cả tail window cuối run; không cộng evaluation vào train diagnostics. Loss backward giữ nguyên. |

Các sửa này được nhúng vào **cả sáu notebooks** qua `../resources/build_student_versions.py`; không cần upload runtime riêng lên Kaggle. Settings model/epochs/LR/fraction/caps không đổi.

Best metadata luôn thuộc epoch thật sự được chọn. Ví dụ synthetic regression: epoch1 F1=0.7, epoch2 F1=0.6 → metadata best vẫn epoch1/step10, không biến thành epoch2/step20.

Reference thiếu thông tin được báo **unverified**. Có thể kiểm identity ở chế độ đọc với warning, nhưng không dùng reference chưa xác minh để scoring H3/H4. Metadata không chứng minh checkpoint đã được chọn đúng bằng validation nếu artifact lịch sử không ghi thông tin đó; không tự dựng provenance.

### 2. Nhận xét chỉ đúng có điều kiện hoặc là mở rộng nghiên cứu

| Đề xuất review | Quyết định | Lý do |
|---|---|---|
| Tách nguồn difficulty thành config mới | **SKIPPED phần thêm config; bổ sung kiểm chứng/provenance** | Assumption rằng đổi cleaning mode tự đổi nguồn H4 không đúng khi giữ cùng `REFERENCE_CHECKPOINT_PATH`: difficulty luôn lấy mean lexical NLL của cùng reference. `off` dùng reference phase; `score/random` thêm base phase nhưng không thay reference difficulty. Đã test các transitions cho difficulty bằng nhau; manifest thêm `curriculum_source.fingerprint`. Đổi path/reference thì đổi điều kiện thí nghiệm và phải báo rõ. |
| Optional `max_steps`, validation/checkpoint theo step | **SKIPPED trong lần sửa này** | Là chức năng thí nghiệm mới, không phải lỗi ở epoch-mode hiện tại. V6 evidence/replay đã cùng count, padding, steps, LR schedule. So trực tiếp V5 với V6 không đủ tách extra training; dùng V6 replay control. Chưa thêm step callbacks/filenames hoặc tuyên bố match token/FLOP budget. |
| Gold-only baseline mode | **SKIPPED** | Có giá trị nếu cần một baseline mới được match sạch, nhưng không phải lỗi của distillation notebooks. User đã có baseline và yêu cầu không thêm baseline option. Giữ nguyên fraction<1/Teacher input yêu cầu; không tự biến các notebooks thành baseline runner. Baseline lịch sử chỉ là control nghiên cứu nếu settings/data/budget thực sự so được. |
| Exposure summary tính cả combined/bridge/padding | **FIXED thiếu thông tin audit** | `enhancement_manifest.json → exposure` nay có Gold/aux examples, Gold aspect targets, source counts, orientation, label/aux/lexical tokens trước/sau cleaning, nominal/per-epoch-padded/planned-run totals. Không bỏ Gold của combined để ép hai strategies bằng exposure. |
| Paired-control spec evidence/replay | **FIXED phần provenance; PASS cơ chế replay có sẵn** | Không viết lại sampling. `paired_control` trong manifest có fingerprint chung cho main examples/tensors, IDs/Gold extra slots, Teacher/data identity, fresh-base init, reference difficulty, α, settings và steps. Hai arms hợp lệ cần fingerprint bằng nhau. Đây là phép kiểm sau khi có hai manifests; notebook không tự tìm run khác hoặc giả định đã match. |
| Chunk-level cleaning | **SKIPPED — hypothesis chưa có audit** | Có thể đáng thử nếu token cleaning làm mất modifier/scope, nhưng chưa có lỗi dữ liệu được audit để chứng minh. Không thêm phương pháp/loss/control mới chỉ vì review đề xuất. Không tự bảo vệ sentiment keyword bằng rule domain. |
| Thay cơ chế H1 boundaries/causal shift hoặc H6 mapping | **PASS — giữ nguyên** | Các tests hiện có xác nhận full-target offsets/groups, EOS, causal loss và swap mapping. Review cũng không xác định bug cụ thể ở đây. Không coi CPU tests là bằng chứng training GPU hoặc F1 sẽ tốt hơn. |
| One-epoch curriculum | **PASS + làm rõ docs** | Code hiện tại giữ `start_strength` nếu chỉ1epoch. Giữ convention đó, không tự đổi thuật toán; guide/comment settings nêu rõ. Default3epochs vẫn schedule0.6→0.3→0. |

### 3. Audit/logging: giữ gọn, không tạo framework mới

| Đề xuất file riêng | Xử lý |
|---|---|
| `exposure_budget.json` | Không tạo thêm file: dùng `enhancement_manifest.json.exposure` và `.budget`; train `manifest.json` đã lưu actual Trainer steps/runtime/loss/throughput. Exposure token counts là planned, không đo wall-clock FLOPs hoặc gradient mass. |
| `learning_curves.jsonl` | Không tạo logger song song: mở rộng `train_metrics.jsonl` hiện có bằng global-window diagnostics/sums/counts; validation history thêm global step và vẫn giữ metrics class/aspect. |
| `selection_audit.jsonl` | Chưa tạo một tầng audit/stratification mới. Encoded payload và scoring cache vẫn chứa targets/masks/NLL để audit sau khi có corpus thật. Chưa claim kiểm được semantic modifier retention hoặc informativeness. |
| `prediction_errors.jsonl` cho mọi validation | Chưa thêm một bản prediction store mới trong bugfix này. Confusion/metrics/samples hiện có vẫn giữ; có thể bổ sung nếu phân tích lỗi thực tế cần full validation predictions. Không coi việc chưa lưu mọi prediction là lỗi evaluation. |

`main_label_ce` và `aux_ce` là **mean các per-example section means** trên examples có section tương ứng. Bridge/replay có `*_loss_unscaled` riêng. Các `*_contribution` đã gồm coefficients/task scale và chia tổng examples; tổng contributions khớp objective trong test. LF label-only có EOS thuộc auxiliary group theo convention cũ, nhưng toàn bộ objective của example đó tính vào main-label contribution. Không gọi fraction0.7/scale0.1/α là phần trăm gradient.

Chỉ thêm all-reduce một tensor nhỏ ở khoảng logging; không thêm model forward, Teacher generation hoặc semantic model audit. Không đổi grouping, NLL score, cleaning mask algorithm, curriculum order hoặc bridge/swap builders.

### 4. Kiểm chứng và giới hạn

- Student suite:18 CPU/static tests pass; Gloo integration mặc định opt-in, đã chạy riêng và pass với **hai CPU processes**. Kiểm sums/counts unequal-rank và all-reduce thực, không chỉ mock.
- Teacher priority5tests và V4 guards15tests pass. Tổng39test cases được xác nhận pass qua các lần chạy liên quan.
- Có Qwen BPE alignment từ tokenizer artifact local; các scoring-cache regression dùng frozen synthetic logits, không tải weights.
- Kiểm cache `off→score`, `score→off`, `random→score`, invalid phase repair và so với fresh scoring; kiểm best selection không bị epoch cuối ghi đè; checkpoint epoch giữ trainer files/path; kiểm paired fingerprints và exposure.
- Runtime được nhúng khớp nguồn chung; cells/assembled worker compile. Hashes12notebooks Teacher/V2/V3/Legacy giữ nguyên; preprocessing/evaluator/prompt của sáu Student không được thay đổi bởi đợt sửa này.
- CPU tests dùng Torch2.0.1; môi trường tạm pin Transformers4.56.2, Accelerate1.10.1, datasets3.6.0, tokenizers0.22.1. Trainer integration theo hook source chính thức, CPU stub cho phần Trainer/model; **chưa QLoRA training/full Trainer train/GPU NCCL trên T4**.

Việc đưa diagnostics vào `Trainer.log(logs,start_time)` đã đối chiếu với [source Transformers4.56.2](https://raw.githubusercontent.com/huggingface/transformers/v4.56.2/src/transformers/trainer.py): `_maybe_log_save_evaluate` gọi log ở optimizer-step boundary. Sampler/sharding giữ cơ chế [Accelerate1.10.1](https://raw.githubusercontent.com/huggingface/accelerate/v1.10.1/src/accelerate/data_loader.py). Không suy từ các tests này ra VRAM, thời gian GPU hoặc F1 gain.

### 5. Trước khi training

1. Chạy lại từ settings để workers dùng đúng code mới; không cần đổi hyperparams đã chốt.
2. V4 có thể bắt đầu với Teacher V4/P6 đúng contract; V5/V6 cần reference adapter tương thích và có provenance, ưu tiên best V4 cùng strategy/model.
3. So cleaning modes: giữ cùng reference và kiểm `curriculum_source.fingerprint`. So V6 bridge/replay: dùng cùng corpus/config và kiểm `paired_control.fingerprint` bằng nhau.
4. Chạy pilot Kaggle để kiểm QLoRA/DDP/VRAM trước full run. Code blockers đã xác nhận trong review đã sửa; chất lượng evidence, H3 semantic retention, H5 transfer và lợi ích F1 vẫn là câu hỏi thực nghiệm.


---

<a id="design-notes"></a>

## Thiết kế H1–H6 và research rationale

## SUDO — Kế hoạch enhance dễ–trung bình và cách tích hợp code

Ngày thiết kế: 14/10/2026. Cập nhật trạng thái 16/10: **đã implement H1/H4/H6 trong Student V4, H3 trong V5 và H5 trong V6; mỗi version có Rationale và Label-First. H2 chưa implement. Chưa chạy full training.** Cấu hình thực tế và controls nằm trong `GUIDE_TRAINING.md#student-v4-v6`. Các đoạn dưới lưu thiết kế ban đầu tham chiếu V3; yêu cầu mới chọn versions cộng dồn thay vì selector đơn hướng ban đầu.

Thiết kế ban đầu chọn V3 làm reference vì có parent revalidation và unique high→low selection. Implementation được chốt sau đó dùng Teacher/Student V4 gold/evidence/semantic làm nền; V2/V3/Legacy giữ nguyên. Không dùng cell indices hoặc selectors dưới đây như API của sáu notebooks mới.

### 1. Shortlist và giới hạn

Giữ sáu hướng có thể triển khai ở mức dễ–trung bình với artifacts hiện tại. “Dễ–trung bình” xét cả code và train trên Kaggle 2×T4. Các số settings dưới là điểm khởi đầu cho pilot, không phải cấu hình đã chứng minh tăng F1.

| Hướng | Áp dụng | Code / train | Thêm Teacher generation? | Điều kiện trước full train |
|---|---|---|---|---|
| **H1. Section-normalized label/evidence loss** | Label-First V3 | Trung bình / dễ | Không | Masks, causal shift và matched-loss control đúng |
| **H2. Context-preserving evidence** | Rationale và Label-First V3 | Trung bình / dễ–trung bình | Không trong bản này | Source/context audit và token caps pass |
| **H3. Token Cleaning trên auxiliary** | Rationale và Label-First V3 | Trung bình / dễ–trung bình | Không | Có reference Student phù hợp; score/masks không làm mất signal hữu ích |
| **H4. Curriculum ordering-only** | Rationale và Label-First V3 | Trung bình / dễ–trung bình | Không | Custom sampler/DDP/resume checks pass; difficulty không bị dùng như quality label |
| **H5. Train-only evidence→joint-label bridge** | Rationale và Label-First V3 | Trung bình / dễ–trung bình | Không | Evidence informative; extra-Gold/presence controls |
| **H6. Swap augmentation có kiểm chứng** | Label task của cả hai notebook | Trung bình / dễ–trung bình | Không | Position-bias diagnostic, label transform và matched exposure |

**Skip trong vòng này:** LESS/gradient utility, label/logit/distribution KD, Sparse Logit Sampling, TAID, AdaKD, skew-KL, QCRD, MI coupling, episodic feedback, hidden-state/latent/on-policy/Teacher assistant và các full frameworks. Đây là các hướng khó hoặc trung bình–khó khi tính đầy đủ backend/precompute/controls. Không đổi tên thành “trung bình” chỉ vì phần loss ngắn. Hard Stage 2 cũng ngoài phạm vi tài liệu này.

Local-step scoring ở mức trung bình nhưng nhắm reasoning dài, không phù hợp evidence chunks hiện có, nên không giữ. Regenerate Teacher toàn corpus không giữ vì chi phí generation lớn. **Không xoá các review/phân tích lịch sử; skip là không đưa vào kế hoạch implementation này.**

Giữ main task/inference `reviews → appearance + aroma + palate + taste`, source/split/gold mapping và evaluator MISSING. Validation/test input chính không chứa gold hoặc Teacher evidence. Không sửa Legacy. Distillation là trọng tâm; curriculum/bridge/swap được gọi đúng là adaptation/phương pháp hỗ trợ, không giả mọi gain là gain riêng Teacher KD.

### 2. Code thực tế và điểm tích hợp

Cell index dưới là index **0-based trong JSON notebook**, không phải execution count trong Kaggle.

| File / cell | Active code hiện tại | Điểm enhance |
|---|---|---|
| `SUDO_Student_LabelFirst_V3.ipynb`, cell 12 | `aligned_target_weights`, `tokenized_example`, `ResponseCollator`, `LabelFirstWeightedTrainer`, `train_run` | Explicit groups/masks, section loss, cleaning mask, sampler hook, seed/cache/resume |
| Cùng file, cell 16 | `select_combined_examples`, `build_label_first_examples`, `run_student_format`, `run_training`, worker entry | Freeze selection, metadata sidecar, context overlay, bridge/swap builders, worker spec |
| `SUDO_Student_Distillation_V3.ipynb`, cell 12 | `rationale_example`, `sample_mix`, `PerExampleMeanTrainer`, `train_run` | Cleaning trên evidence examples, task metadata/scales, sampler; không thêm H1 như fix thiếu normalization |
| Cùng file, cell 14 | `validated_supervision`, `teacher_priority`, `import_full_rationales` | Giữ parent revalidation trước mọi enhancement; thêm overlay validation riêng |
| Cùng file, cell 16 | `run_student_format`, `run_training`, `make_student_worker_script` | Truyền metadata/artifact/config cho DDP workers và giữ driver hiện tại |
| Hai Student, cell 4 | `configure_student_prompts` | Prompt riêng cho bridge/context, nằm sau settings; giữ direct-label prompt khi enhancement không yêu cầu đổi |
| `teacher/SUDO_Teacher_Supervision_V3.ipynb`, cells 4/10 | Prompt + chunk/presence validator | **Không cần sửa cho shortlist này**. Reuse outputs; không fine-tune hoặc regenerate Teacher |

Hiện tại Label-First tạo 3.320 label-only examples và thêm combined examples. Rationale tạo 3.320 label examples và thêm evidence-only examples. Với fraction 0,7, quota phụ xấp xỉ 1.423; hai fractions không có cùng ý nghĩa về Gold-bearing exposure.

V3 đã dùng unique high trước low, repeat chỉ sau khi hết unique. Không triển khai lại tính năng này như enhancement mới. Các tuple `(system, user, target)` bị shuffle và worker chỉ đọc `train_examples.json`; cần thêm source/task metadata để masks/scores/order gắn đúng example.

### 3. Phần nền cần làm trước

#### 3.1. Settings tối giản

Giữ settings TRAIN/EVAL đang có. Thêm một selector và options cho **hướng đang chọn**, không đưa mọi nhánh vào một config phức tạp. Mỗi experiment bật đúng một hướng; control chạy code cùng version với selector `off`.

```python
ENHANCEMENT = "off"  # off / section_loss / context / token_cleaning / curriculum / bridge / swap
ENHANCE = {}         # Chỉ điền settings của hướng active ở phần tương ứng bên dưới
RESUME_TRAINER_PATH = None
```

`off` là control cho experiment, không phải thêm một strategy baseline mới vào RUN_STRATEGIES. Fraction và LR/LoRA/batch giữ giống control. Pilot có thể dùng 0.6B; nếu mục tiêu là 1.7B thì treatment/control chính phải cùng 1.7B.

#### 3.2. Example metadata và worker

Giữ tuple ba phần để giảm thay đổi ở `print_examples`, `tokenized_example` và evaluation. Thêm **metadata list song song**, cùng length/order với examples:

```json
{
  "slot_id": "train:2089:combined:0",
  "source_id": 2089,
  "sample_hash": "parent-row-hash",
  "task": "combined",
  "priority": "high",
  "orientation": "original",
  "task_scale": 1.0,
  "target_hash": "hash-of-serialized-target"
}
```

Tasks dự kiến: `label_only`, `combined`, `evidence_only`, `bridge`, `replay_control`, `presence_control`. ID lặp qua quota phải có slot_id riêng; không dùng source_id làm unique key cho mọi occurrence.

- `sample_mix`/`build_label_first_examples` shuffle **record gồm tuple+metadata**, rồi mới tách hai lists. Không shuffle riêng từng list.
- `run_training` lưu metadata JSON và đưa `metadata_path`/enhancement artifact path vào `train_worker_spec.json`.
- Worker entry đọc sidecar, verify hashes/counts rồi truyền vào `train_run`; không phụ thuộc biến chỉ có ở parent notebook.
- Các helpers mới cần nằm trong cell đã capture `WORKER_CELLS`, hoặc thêm cell `enhancement_functions` vào `make_student_worker_script()` ở cả hai notebook. Định nghĩa phải có trước worker entry sử dụng; không để undefined global.
- Precompute hoàn tất trước torchrun; mỗi rank train không tự chạy lại scoring/context transform. Rank 0 ghi manifests, ranks còn lại đọc sau synchronization.

#### 3.3. Mask schema độc lập weights

LF đã tokenize full target bằng fast tokenizer offsets; giữ cách này. Thêm `target_group_ids`/masks từ offsets:

```text
0 = prompt/padding, labels=-100
1 = đủ bốn labels
2 = auxiliary formatting + evidence + EOS theo convention hiện tại
```

Thêm `lexical_aux_mask` cho **nội dung evidence chunks**, phân biệt với aspect keys, Review prefixes, delimiters, NONE, marker và EOS. Dùng character spans của serializer rồi map vào full target offsets; không tokenize riêng mỗi field để suy boundary.

Không nhận diện groups bằng `weight == LABEL_TOKEN_WEIGHT`, vì control 1:1 làm hai groups không phân biệt được. `debug_label_weight_spans` phải decode theo group IDs. `label_token_count` cũng tính theo groups. Token crossing boundary phải xử lý nhất quán/fail fast, không tự đoán.

Collator pad groups=0, token loss mask=0, labels=-100. Trong `compute_loss`, pop metadata trước model forward; shift groups/masks cùng `labels[...,1:]` và `logits[...,:-1,:]`. Giữ toàn bộ target token IDs; cleaning không xoá tokens khỏi context.

#### 3.4. Correctness/provenance

Đã thấy ở code hiện tại, cần fix trước ablation:

- `TrainingArguments` chưa truyền `seed=SEED, data_seed=SEED`, dù settings đã có seed.
- LF `train_run` key chứa TRAIN/examples nhưng chưa chứa hai token weights ngoài TRAIN. Thêm resolved weights, group/mask policy, ENHANCEMENT/ENHANCE, source/tokenizer/prompt hashes, selected IDs, sidecar hashes và artifact hash vào key.
- `trainer.train()` chưa nhận resume path. Chỉ exact-resume khi optimizer/scheduler/RNG/Trainer state và data/order/config phù hợp. Adapter-only load là warm start. Không resume optimizer state của một objective/data khác để so như cùng fresh training.
- Lưu raw inference trước `splitlines()[0]`, token count/stop reason; giữ parser/metrics chính hiện tại.

Control phải bật các correctness fixes giống treatment. Lưu effective installed versions; không mặc định mọi version `transformers>=4.56,<5` có cùng private sampler API. Nguồn đối chiếu: [Trainer v4.56.2](https://raw.githubusercontent.com/huggingface/transformers/v4.56.2/src/transformers/trainer.py).

### 4. H1 — Section-normalized loss cho Label-First

**Mục tiêu:** kiểm ảnh hưởng của label/evidence coefficient phụ thuộc target length. Không khẳng định evidence đã lấn át gradient hoặc loss cũ sai.

Hiện `LabelFirstWeightedTrainer` dùng weighted token CE chia tổng weights từng example. Với combined target, gọi L là số label tokens, E là số auxiliary tokens:

```text
alpha_i = LABEL_TOKEN_WEIGHT*L / (LABEL_TOKEN_WEIGHT*L + AUX_TOKEN_WEIGHT*E)
old_loss_i = alpha_i*mean_label_CE + (1-alpha_i)*mean_aux_CE
```

#### Cách sửa

1. `aligned_target_weights` trả explicit group IDs ngoài weights; full target/EOS convention giữ nguyên.
2. Từ **selected combined targets train**, tính `alpha_bar = mean(alpha_i)` một lần, lưu manifest. Không lấy val/test để tính. Như vậy thí nghiệm đầu đổi độ biến thiên coefficient, không đồng thời sweep λ.
3. Thêm trainer mode `section_loss`: với combined example, normalize label/aux riêng rồi dùng alpha_bar; label-only giữ **loss convention cũ**, kể cả EOS.

```python
# Pseudocode: per-example tensors, masks đã causal-shift
Ly = masked_mean(ce, label_mask)
Le = masked_mean(ce, aux_mask)
combined_loss = alpha_bar * Ly + (1 - alpha_bar) * Le
per_example = torch.where(is_combined, combined_loss, original_weighted_loss)
loss = per_example.mean()
```

`is_combined` lấy từ metadata, không từ numeric weights. Empty group ở combined là data error; không silently chia clamp rồi dùng zero như target hợp lệ.

#### Config / controls / checks

```python
ENHANCEMENT = "section_loss"
ENHANCE = {"alpha_mode": "train_mean"}
```

- Original weighted objective vs section objective: same examples, IDs/order, prompt/targets, initialization, steps và validation milestones.
- Nếu muốn đo contribution riêng evidence: thêm combined loss `alpha_bar*Ly` trên same slots, không dùng Gold coefficient=1 rồi gọi matched.
- Sanity: label-only, combined, EOS, prompt/padding, weights 8:1 và 1:1; decode groups đúng; loss hữu hạn. Khi alpha_bar=alpha_i của một example, loss hai công thức phải khớp.
- Log Ly/Le, alpha distribution, token counts và task counts. Gradient diagnostics chỉ fixed minibatch định kỳ nếu cần, không mỗi step.
- Không Teacher stage; một Student forward như cũ. Peak CE/masks phải đo nhưng không thêm architecture hoặc paired forwards.

Cơ sở: multi-task supervision đã có trong [Distilling Step-by-Step, Findings ACL 2023](https://aclanthology.org/2023.findings-acl.507/); **fixed-section adaptation này cần được kiểm riêng trên SUDO**, không phải tái hiện paper.

### 5. H2 — Evidence giữ ngữ cảnh từ review gốc

**Mục tiêu:** giữ intensity, negation và scope bị mất khi chunks chỉ giữ descriptors. Ví dụ nguồn `a nice, heavy feel` không nên mất quan hệ của modifier vì serializer tách `nice ; heavy feel`. Đây là một sample minh họa weakness, không phải error rate toàn corpus.

#### Cách sửa

1. `import_full_rationales()` vẫn validate Teacher parent bằng V3 contract/policy hiện có. Không nới validator gốc hoặc ghi đè corpus.
2. Thêm CPU helper `build_context_overlay(prepared_train, supervision, config)` **sau parent import, trước quota selection**. Output mapping theo source_id/sample_hash; parent priority giữ nguyên.
3. Với mỗi side/aspect không NONE, match chunks strict vào source. Normalize case/punctuation/space kèm mapping về raw character offsets; không dùng substring trên normalized text rồi lấy index đó cắt raw source. Ambiguous match, noncontiguous low hoặc anchor không tìm được: fallback original và log.
4. Lấy clause chứa anchor, ưu tiên đoạn ngắn giữ modifier/negation; deduplicate các đoạn chồng nhau. Giữ source text, không paraphrase hoặc keyword-infer aspect. Nếu clause có nhiều aspect/không rõ scope, flag audit và fallback thay vì tự chữa bằng domain wordlist.
5. Mỗi side mới phải copy được từ đúng review; giữ NONE của parent. Không tự biến NONE thành text hoặc suy gold từ context. Giữ đủ bốn aspect keys.
6. Tokenize prompt+target+EOS **cho từng selected example** trước weights load. Nếu target mới quá cap, fallback original; giữ Gold pair. Không silent truncate.

#### Contract/prompt phải khớp

V3 hiện prompt và validator dùng MAX_EVIDENCE_WORDS=12. Không âm thầm đưa target 20–32 words vào rồi vẫn gọi strict V3-12.

- Overlay là artifact riêng, ví dụ policy `context_overlay_v1`, chứa parent hash, old/new text, offsets, fallback reasons, quality audit và word counts.
- Parent vẫn V3; thêm `AUX_TARGET_WORD_LIMIT` riêng cho derivative. Source/presence/gold mapping không đổi; overlay validator riêng kiểm policy mới.
- `configure_student_prompts` dùng effective auxiliary limit khi context mode active; control tương ứng dùng **cùng prompt limit** nếu muốn chỉ so target representation. Nếu đổi cả prompt, ghi rõ đó là representation package hoặc thêm prompt-only control.
- Với LF, `format_aux` dùng normalized overlay; với Rationale, `rationale_example` dùng overlay. Không sửa Teacher notebook cho bản CPU-only này.

```python
ENHANCEMENT = "context"
ENHANCE = {"max_words_per_side": 24, "ambiguous_policy": "fallback"}
```

24 là cap pilot, không yêu cầu sinh đủ 24 words và không phải chuẩn đã chứng minh. Có thể giữ cap12 nếu đủ để giữ scope; quyết định bằng train audit/validation, không test.

#### Controls / checks / resources

- Freeze same selected IDs/counts/Gold exposure/steps; original vs contextual targets. Giữ original fallback trong selected pool, không lọc thêm pairs rồi so khác population.
- Blind audit subset train trước full training: source, aspect relevance, modifier/negation, comparative sufficiency, NONE consistency. Tỷ lệ/gate cần chốt trước run; không tự khẳng định expanded tốt hơn.
- Checks: repeated phrase, punctuation, Unicode, semicolon trong source, chunks nhiều nơi, low noncontiguous, NONE, max length. Nếu source chứa delimiter làm serializer ambiguous, fallback/flag; không rewrite source rồi gọi grounded.
- Tạo `context_overlay.jsonl` và manifest trong OUTPUT_DIR, giữ parent JSONL nguyên bản. Nguồn reviewer parent contract vẫn có thể import độc lập.
- CPU precompute, không Teacher GPU; training target dài hơn nên time/VRAM có thể tăng. Không nâng caps toàn bộ trước khi đo actual examples.

Quality/dependence được thảo luận trong [QCRD](https://aclanthology.org/2025.emnlp-main.724/) và [SCOTT](https://aclanthology.org/2023.acl-long.304/); CPU context overlay ở đây là adaptation, không có paper chứng minh thuật toán này tăng F1 trên SUDO.

### 6. H3 — Token Cleaning chỉ cho auxiliary

**Mục tiêu:** giảm supervision trên auxiliary tokens có learnability thấp theo base/reference Student. Không coi score là semantic correctness, gradient utility hoặc Teacher confidence.

#### Artifact scoring

```python
ENHANCEMENT = "token_cleaning"
ENHANCE = {"reference_path": "/kaggle/input/.../adapter",
           "retain_fraction": 0.60}
```

Reference phải cùng Student base/tokenizer/model size/label format; adapter đã chọn bằng validation. Không dùng 1.7B reference cho 0.6B dưới nhãn cùng-model score. Nếu reference học toàn train, ghi memorization bias. Warm-up mới phải tính cost và dùng cùng treatment/control initialization; không để treatment hưởng thêm training.

1. Thêm `score_auxiliary_tokens()` ở stage precompute ngoài DDP train. Load base, `eval()`/no_grad, score; unload/gc/empty_cache; rồi load reference và score cùng prompts/prefixes. Không load hai models đồng thời.
2. Dùng exact `tokenized_example` serialization, labels shift và tokenizer hash. LF reference thấy gold prefix của combined target; đó là evidence-conditional score, không phải no-gold label posterior.
3. Với lexical evidence tokens: `s_t = NLL_base(t) - NLL_reference(t)`. Rank trong mỗi example và giữ quota khoảng60%; deterministic tie-break bằng vị trí/seed. Per-example quota là adaptation của kế hoạch này, không khẳng định exact paper threshold.
4. Formatting, NONE, labels và EOS không bị cleaning. Chỉ mask auxiliary lexical-loss contribution; token vẫn có trong input_ids/target/prefix. Audit score/masks cho modifier và negation; không thêm semantic keyword heuristic để tuyên bố correctness.
5. Cache `slot_id, target_hash, prompt_hash, target_token_ids, lexical_mask, cleaning_mask`, base/reference identities và scoring config. Hash mismatch thì rescore, không pad/trim masks để ép khớp.

#### Tích hợp loss

- **Rationale:** label examples giữ original loss. Evidence example CE tính theo retained tokens + protected structure. Giữ task scale như control; không mask full target hoặc chuyển sang chỉ predict một aspect.
- **LF:** để giữ Gold coefficient, tính alpha_i từ **original uncleaned groups/weights**. Label mean giữ nguyên; aux mean tính trên cleaning mask + protected structure; dùng alpha_i cũ. Uncleaned control dùng cùng grouped implementation, phải khớp numeric với weighted objective hiện tại.
- Không renormalize chung chỉ các weights được giữ vì sẽ tăng relative label coefficient như một confound. Cũng không âm thầm giảm auxiliary scale theo retained count rồi gọi đó là token-selection-only.
- EOS grouping/label-only behavior giữ như mục3/H1. Token Cleaning và fixed alpha H1 không bật cùng lần chạy đầu.

#### Controls / checks

Full auxiliary vs random lexical mask cùng quota vs cleaning mask. Same selected pairs/steps/Gold exposures. NONE-only side không có lexical tokens: giữ protected targets, log riêng; không rank NONE bằng score như evidence thông tin.

Verify masks cùng tokenization, không mask labels/prompt sai, same reference scoring dropout-off, số retained tokens và numeric equivalence khi retain=1. Score stage chạy một lần; train chỉ đọc masks. Mask không tự giảm transformer forward time hoặc VRAM.

Cơ sở: [Token Cleaning, ICML 2025](https://proceedings.mlr.press/v267/pang25a.html). Paper là SFT; auxiliary-only cleaning cho evidence SUDO là adaptation. Nếu reference/scoring/mask pilot không đáng tin, skip H3, không ép chạy chỉ vì mức train dễ.

### 7. H4 — Curriculum: đổi ordering, không đổi exposure

**Mục tiêu:** kiểm Student học evidence theo trình tự dễ→khó có tốt hơn random không. Giữ pool, IDs và số lần mỗi slot xuất hiện; không thêm hard mining hoặc confidence stratification.

```python
ENHANCEMENT = "curriculum"
ENHANCE = {"reference_path": "/kaggle/input/.../adapter",
           "ordering_strength": [0.60, 0.30, 0.0]}
```

Strength theo epoch là pilot schedule, không yêu cầu run đúng3epochs; validate length theo planned epochs. Epoch cuối random nhằm tránh cuối training chỉ gặp hard/noisy targets.

#### Cách sửa

1. Offline score mean token NLL trên lexical evidence của selected slots bằng frozen Student reference. NONE-only examples không có lexical score: đưa vào random neutral group, không tự coi là easiest/useful.
2. Freeze difficulty cache. NLL normalize theo active token count; difficulty không bằng quality. Không dùng val/test examples để xếp train.
3. Thêm epoch-aware sampler trong trainer subclass. Chỉ sort/shuffle list examples ở builder **không đủ** vì Trainer mặc định dùng RandomSampler.
4. Tạo **global permutation**: giữ Gold slot locations/order giống random control; auxiliary indices điền bằng permutation có priority `strength*normalized_difficulty_rank + (1-strength)*uniform_noise`. Sort priority; dùng mỗi auxiliary slot đúng một lần trong epoch. Control strength=0, same seed stream và pools.
5. Per epoch sampler trả đủ same slots; không lấy easy repeats thay hard hoặc drop hard cuối epoch. Selection high→low/unique quota đã freeze trước curriculum; không đổi policy đó.
6. DDP dùng cùng global ordering trên hai ranks rồi để **một** tầng sharding chia batches. Không dùng rank-sharded sampler rồi để Accelerator shard lại.

Nguồn đối chiếu: Trainer v4.56.2 `_get_train_sampler(train_dataset=None)` trả RandomSampler; `_get_dataloader` gọi Accelerator.prepare. Dataloader sharding/padding theo [Accelerate documentation](https://huggingface.co/docs/accelerate/main/en/package_reference/torch_wrappers). API private phải kiểm theo installed version khi implementation.

#### Resume / controls / checks

- Persist difficulty hash, epoch ordering seed/hash và actual sampled slot IDs. Reconstruct order khi resume; verify skip batch không restart curriculum từ đầu.
- Override sampler hook đúng installed Trainer API, `set_epoch` phải được gọi; test order thay giữa epochs. Không chỉ thêm callback nhưng default shuffle vẫn hoạt động.
- Toy2GPU checks: union ranks khớp global order, equal step count, chỉ padding duplicates dự kiến; ghi duplicated exposure do DDP separately. Khác ordering có thể khác slot bị padding, cần report hoặc thiết kế common padding slots.
- Random vs curriculum cùng total dataset/epochs/updates, Gold/aux exposure. Không mở thêm weighted sampling trong cùng experiment.
- Một Student scoring stage, train không thêm forward. Reference đã có giúp rẻ; nếu warm-up mới thì cost thuộc budget.

Cơ sở: [TAPIR, Findings EMNLP 2024](https://aclanthology.org/2024.findings-emnlp.350/). Ordering-only theo NLL là inspired adaptation, không tái hiện judge/task expansion của TAPIR.

### 8. H5 — Train-only bridge nối evidence với joint labels

**Mục tiêu:** kiểm liệu training mapping evidence→labels giúp shared Student parameters làm main reviews-only task tốt hơn không. Không đổi inference thành evidence-first.

#### Chốt implementation đầu

Dùng **reviews + Teacher evidence → full four Gold labels** cho branch phụ đầu tiên. Evidence-only là ablation sau nếu đủ informative, không bật thêm thành một branch đồng thời. Lựa chọn này giữ context để tránh buộc model suy preference từ màu sắc/keyword chưa đủ; nó có nguy cơ bỏ qua evidence nên cần control.

```python
ENHANCEMENT = "bridge"
ENHANCE = {"pairs": 256, "task_scale": 0.10,
           "input_mode": "reviews_plus_evidence"}
```

#### Cách sửa

- `configure_student_prompts` thêm `BRIDGE_SYSTEM` và instruction ngắn, nằm sau settings; các aspect/label definitions dùng lại. Yêu cầu evidence chỉ là context, classify đủ4labels; không đọc labels từ evidence.
- Thêm `bridge_example(row, supervision)`: system riêng, user gồm row input + four Teacher evidence lines; target là `row['gold']`, không output evidence. Không đưa gold vào user.
- Chọn256unique train IDs từ **selected accepted Teacher pool đã freeze**, có audit informative evidence; không dùng test errors và không chỉ coi high priority là đủ. Nếu thiếu, giảm exact quota và match controls.
- Main label examples và auxiliary/combined examples giữ nguyên. Thêm bridge slots với `task_scale=0.1`; collator đưa scale vào trainer rồi pop trước forward.
- Rationale/Label-First loss existing per-example tính trước, nhân scale theo task rồi mean trên batch. Không chia theo sum scales nếu control khác composition; giữ cùng normalization convention và log tác động diluted base exposure.
- Bridge target luôn đủ4labels. LF bridge label-only dùng convention label-only; không thêm evidence target sau labels cho bridge.

Ví dụ **minh họa schema, không phải sample thật**:

```text
[BRIDGE]
Review 1:
... full review ...
Review 2:
... full review ...
Teacher evidence:
appearance: Review 1: ... | Review 2: ...
aroma: Review 1: ... | Review 2: ...
palate: Review 1: NONE | Review 2: ...
taste: Review 1: ... | Review 2: ...
Classify appearance, aroma, palate, and taste from the reviews and relevant evidence.

Target: appearance=R1 aroma=SAME palate=MISSING taste=R2
```

Không suy các labels minh họa từ dấu `...`; implementation dùng exact Gold và content thực của row.

#### Controls / diagnostics / resources

- `C_extraGold`: thêm256same IDs reviews→Gold replay, cùng task_scale/count/steps.
- `Bridge`: thêm256same IDs reviews+evidence→Gold.
- Nếu có signal: presence-only evidence control hoặc lexical shuffle giữ same NONE-pattern để xem model học nội dung hay absence shortcut. Control để chẩn đoán, không giả shuffle là evidence đúng.
- Main validation vẫn reviews-only. Bridge tốt mà main không tăng chưa có transfer; content shuffle không đổi hiệu quả thì chưa có evidence Student sử dụng evidence hữu ích.
- Check input tokens vì bridge dài hơn main prompt; fail fast/fallback quota **cho cả treatment/control cùng IDs**, không bỏ Gold pair. Không tự nâng caps treatment mà không đối chiếu control.
- Số examples tăng từ4743 lên4999 nếu base quota1423 và bridge256; effective updates phải tính từ actual DDP dataloader. So Cbase với bridge riêng không tách thêm training khỏi method; C_extraGold là control chính.
- Không Teacher/GPU scoring mới; một Student forward mỗi example. Tổng experiment cần2arms tối thiểu và thêm diagnostic control nếu claim lexical transfer.

Cơ sở: [CasCoD, EMNLP 2024](https://aclanthology.org/2024.emnlp-main.875/) tách `x→r` và `(x,r)→y`; bridge **train-only kết hợp direct joint predictor** ở đây khác inference cascaded nguyên bản. Không gọi adaptation đã reproduce CasCoD hoặc đã tăng faithfulness.

### 9. H6 — Swap augmentation giữ full-label task

**Mục tiêu:** kiểm giảm phụ thuộc vị trí Review1/2 có giúp joint prediction không. Ít lỗi đảo R1↔R2 trong report không tự chứng minh không có position bias. Hướng này không cần thêm Teacher và không hardcode beer keywords.

#### Diagnostic trước training

Từ fixed validation subset, predict original và swapped reviews. Map swapped prediction về original orientation rồi so consistency theo aspect/pair; labels expected là transform của Gold, không tạo annotation mới. Diagnostic chỉ đo symmetry/position bias, không chỉnh evaluator chính hoặc dùng test để chọn IDs.

Nếu symmetry đã tốt và không có signal rõ, **skip full swap training** để tiết kiệm quota.

#### Cách sửa

```python
ENHANCEMENT = "swap"
ENHANCE = {"label_slot_fraction": 0.25}
```

- Thêm `swap_label_row(row)` từ prepared train row: đảo hai review texts, serialize lại input bằng cùng `shorten_review`/template; transform target **R1↔R2**, **SAME/MISSING giữ nguyên**. Numeric:1↔−1,0/null giữ nguyên.
- Chọn deterministic25% **label-only slots** để thay bằng swapped view. Không thêm examples ở experiment đầu; tổng Gold-bearing counts/steps giữ như control.
- Rationale evidence-only và LF combined slots vẫn original ở lần đầu. Không swap Teacher data hoặc import bằng sample_hash giả; parent source_id/hash được giữ và thêm orientation/variant hash trong metadata.
- Không đảo appearance/aroma/palate/taste order. Mọi target vẫn đủ4labels.
- Nếu mở combined/evidence swaps về sau phải đồng thời đảo review_1/review_2 evidence sides và target labels; đó là ablation riêng, ngoài bản đầu.

#### Checks / controls / limits

- Double swap phục hồi raw reviews/gold; semantic/numeric mappings; null/NaN chuẩn hóa; original prepared row không bị mutate.
- Original control vs replaced-swap same number slots, seeds/updates/token caps. Log coverage: source IDs không mất, orientations đã học và class counts sau transform; label class exposure thay là một phần intervention, không khẳng định identical class distribution.
- Teacher priority selection giữ như trước; main input không có gold/evidence thêm. Review swap có thể thay token length nhẹ, check actual length.
- CPU transform; train compute gần control nhưng cần đo. Không implement consistency KL/paired forwards trong scope dễ–trung bình này.

Đây là symmetry augmentation từ cấu trúc bài toán, không phải implementation distillation mới hoặc adaptation của paper đã được xác minh trong review. Không gắn citation của reasoning/counterfactual method để nhận claim không có.

### 10. Controls, ngân sách và thứ tự implementation

#### 10.1. Freeze một experiment family

Khởi đầu Teacher8B V3 strict đã có, Student0.6B hoặc1.7B, semantic, **một strategy** và exact selected-ID manifest. Không đồng thời đổi Teacher/Student/strategy/fraction/epochs khi kiểm enhancement.

Giữ LR/LoRA/batch/accumulation/Gold coverage và checkpoint selection bằng validation. Ví dụ effective batch hiện tại1×4×2GPU=8. Giữ nominal3epochs cho screening nếu dùng code defaults, nhưng so actual steps/exposures; không tự tăng epochs treatment để có gain.

Chưa có pilot của code mới nên không cam kết thời gian. Student-only treatment thường tránh một Teacher stage, nhưng reference scoring, longer targets và controls vẫn tốn quota. Báo precompute/train/validation/cache separately; training callbacks đã tính trong train runtime thì không cộng validation lần nữa.

#### 10.2. Thứ tự tối thiểu

1. Correctness/provenance + metadata/group masks; `off` phải khớp behavior hiện tại và evaluator.
2. H2 CPU quality pilot. Không cần full Teacher generation.
3. LF: control vs H1; Rationale: control vs H2 hoặc H5 nếu audit đủ. Chỉ chọn một treatment trước.
4. H3/H4 nếu reference và scoring pilot tốt; H6 chỉ nếu symmetry diagnostic cho lý do thử.
5. H5 nếu câu hỏi auxiliary–main coupling chưa được giải quyết; không cần chạy mọi hướng.
6. Chỉ sau single-change có validation signal mới thử phối hợp, ví dụ H1+H2. Cần control factorial nếu muốn quy contribution từng component.

Không giữ logits-KD/TAID/LESS như prerequisite ngầm; sáu hướng trên phải chạy được bằng text/Student artifacts, không sinh backend khó để “mở khoá” một hướng dễ.

#### 10.3. Acceptance checks trước full training

- Notebook code parse; worker imports đủ helpers/settings; source capture trước execution đúng.
- `off` numerical parity trên examples toy và real subset; masks/shift/EOS/groups rõ ở1–2decoded targets.
- Same source/Gold hashes/splits/evaluator; overlay/caches versioned, original artifacts không bị ghi đè.
- Teacher accepted/high/low/quota counts không đổi ngoài intervention khai báo; source/task/slot metadata align sau shuffle.
- Scoring precompute không chạy trong mỗi worker; Student GPU được release trước torchrun;2ranks train active, no duplicate sharding.
- Curriculum2GPU exposure/order/padding và interrupted resume checked. Other modes vẫn default sampler.
- No silent token truncation; main/aux/bridge actual input+target+EOS caps checked.
- Validation metrics đầy đủ: overall/per-aspect P/R/F1/accuracy, SAME P/R, pair-exact, MISSING diagnostics, invalid/raw format và runtime/VRAM mỗi GPU. Diagnostics không đổi evaluation semantics.
- Treatment/control logs task scales, token counts, Gold exposure, optimizer steps, raw generations, artifact/config hashes và best-validation checkpoint provenance.

Success gates cần được chốt trên validation trước full run. Không gọi auxiliary NLL giảm là main task tăng; không dùng test để chọn mask, schedule, bridge IDs hay swap fraction. Confirmation nhiều seeds cho một candidate sau screening nếu quota cho phép.

### 11. Deliverables khi implementation được yêu cầu

- Enhance active Student notebooks hoặc tạo phiên bản experiment được đặt tên rõ; không sửa Legacy. Kiểm exact scope lúc thực thi, không copy toàn bộ V2/V3/V4 thành hàng loạt notebooks.
- Settings active enhancement ở đầu; system prompts ngay sau settings; không thêm Teacher generation workflow cho sáu hướng.
- Trong OUTPUT_DIR dùng cùng cấu trúc hiện tại, thêm artifacts/manifests cần thiết theo mode; không lồng folder mới cho mỗi file. Parent Teacher corpus, source/hash và selected IDs được lưu metadata.
- Một smoke suite có ý nghĩa: group/shift parity, score-mask alignment, overlay source mapping, swap involution, DDP sampler/resume. Không full train trong bước sửa code trừ khi người dùng yêu cầu.
- Sau checks, xoá intermediates tạo trong task; giữ curated inputs/results/checkpoints/reviewer artifacts.

**Tài liệu này đủ để lên patch plan cho sáu hướng; không khẳng định chúng đã được implement hoặc có gain. Các hướng khó được skip theo yêu cầu và không cần thiết để triển khai shortlist này.**


---

<a id="training-status"></a>

## Kết quả Student V1–V3 đã xác nhận ngày 13/10/2026

## Student training status — 13/10/2026

Đã hoàn tất 16/16 cấu hình Evidence V2–V3; 17 runs (Rationale V3 0.6B ← Teacher14B có hai lần chạy). F1 trên test; checkpoint chọn bằng validation Macro-class F1. Ngày dưới đây theo metadata UTC.

| Version | Teacher | Student | Strategy | Macro F1 | Micro F1 | Epoch max / best | Ngày |
|---|---|---|---|---:|---:|---|---|
| V2 | 14B | 0.6B | label-first | 0.6663 | 0.6598 | 5 / 4 | 2026-10-11 |
| V2 | 14B | 0.6B | rationale | 0.6536 | 0.6472 | 5 / 5 | 2026-10-11 |
| V2 | 14B | 1.7B | label-first | 0.6547 | 0.6487 | 3 / 3 | 2026-10-12 |
| V2 | 14B | 1.7B | rationale | 0.6735 | 0.6670 | 3 / 3 | 2026-10-11 |
| V2 | 8B | 0.6B | label-first | 0.6839 | 0.6801 | 5 / 3 | 2026-10-12 |
| V2 | 8B | 0.6B | rationale | 0.6509 | 0.6478 | 5 / 4 | 2026-10-12 |
| V2 | 8B | 1.7B | label-first | 0.6840 | 0.6772 | 3 / 2 | 2026-10-03 |
| V2 | 8B | 1.7B | rationale | 0.6848 | 0.6792 | 3 / 3 | 2026-09-29 |
| V3 | 14B | 0.6B | label-first | 0.6645 | 0.6592 | 5 / 4 | 2026-10-12 |
| V3 | 14B | 0.6B | rationale | 0.6515 | 0.6463 | 3 / 3 | 2026-10-09 |
| V3 | 14B | 0.6B | rationale | 0.6588 | 0.6533 | 5 / 5 | 2026-10-10 |
| V3 | 14B | 1.7B | label-first | 0.6884 | 0.6827 | 3 / 3 | 2026-10-09 |
| V3 | 14B | 1.7B | rationale | 0.7053 | 0.6987 | 3 / 3 | 2026-10-09 |
| V3 | 8B | 0.6B | label-first | 0.6683 | 0.6632 | 5 / 3 | 2026-10-12 |
| V3 | 8B | 0.6B | rationale | 0.6406 | 0.6355 | 3 / 3 | 2026-10-03 |
| V3 | 8B | 1.7B | label-first | 0.6928 | 0.6871 | 3 / 2 | 2026-10-03 |
| V3 | 8B | 1.7B | rationale | 0.6775 | 0.6704 | 3 / 2 | 2026-10-03 |

### Còn chưa có kết quả hoàn tất

- Hard V2: mining, hard evidence, Hard-SFT control và Hard-KD với matched budget. Có result Hard V1; không coi là hoàn tất Hard V2.
- Soft-label KD V2: Teacher soft-label generation và Student KD.
- Student V4 với Teacher recovered evidence.
- Teacher 14B V3 P2: nhánh prompt riêng, không bắt buộc cho ma trận Student V2/V3.

### V1 đã có

| Teacher | Student | Strategy | Test Macro F1 | Ngày |
|---|---|---|---:|---|
| Không ghi rõ | Qwen/Qwen3-1.7B | hard-distillation | 0.4354 | 2026-09-25 |
| Qwen/Qwen3-8B | Qwen/Qwen3-1.7B | label-first | 0.5148 | 2026-09-19 |
| Qwen/Qwen3-8B | Qwen/Qwen3-1.7B | rationale | 0.6183 | 2026-09-19 |

V1 dùng explanation/code Legacy, không gộp với ma trận Evidence V2/V3. Một số prediction-only/report lịch sử không có đầy đủ training metadata: xem `distillation/results/reports/SUMMARY_EXPERIMENT_RESULTS.md`.

### Artifacts

Các result, epoch history và checkpoint nằm trong `distillation/results/student/`; tra `artifact.json` hoặc `distillation/results/RESULT_INDEX.json`.


</details>
