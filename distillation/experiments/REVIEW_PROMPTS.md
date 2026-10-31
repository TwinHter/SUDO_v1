# Prompts nhờ agent review code

Gom tài liệu ngày 16/10/2026.

Chọn riêng phần Teacher hoặc Student để gửi agent. Các yêu cầu trong prompt là checklist review, không mặc định tất cả issue đều tồn tại. Prompt phân tích toàn bộ kết quả nghiên cứu cũng nằm ở phần cuối file này, mục `results-review`.

- [Prompt review Student V4–V6](#student-review)
- [Prompt review Teacher V4](#teacher-review)
- [Prompt phân tích kết quả và đề xuất enhancement](#results-review)


---

<a id="student-review"></a>

## Prompt review Student V4–V6

## Prompt review Student V4–V6

Copy phần bên dưới vào chat của AI Agent có quyền đọc workspace SUDO. Nếu agent không truy cập workspace, đính kèm sáu notebook và guide; yêu cầu agent ghi rõ những phần không thể kiểm chứng thay vì giả định đã đọc các file còn lại.

---

Bạn là reviewer nghiên cứu và kỹ thuật cho thí nghiệm fine-tuning/distillation language model. Hãy review độc lập sáu notebook Student mới của tôi: kiểm tra code thực tế, đánh giá cơ sở phương pháp, ưu/nhược điểm, trade-off và tính hợp lệ của các phép so sánh. Tôi cần biết implementation nào đáng chạy trước, implementation nào cần sửa, và kết luận nghiên cứu nào hiện có thể hoặc chưa thể đưa ra.

**Không sửa notebook, Teacher pipeline, dataset hoặc kết quả lịch sử.** Chỉ viết báo cáo và chạy static/CPU smoke tests cần thiết. Không full training, tải model weights, cài dependency toàn hệ thống hoặc tự triển khai enhancement mới. Nếu cần dependency để kiểm tra, dùng môi trường tạm riêng và dọn file tạm do bạn tạo sau khi xong.

### 1. Files cần inspect

Workspace root là folder `SUDO`. Các đường dẫn dưới tính từ root.

Sáu notebook chính trong `distillation/experiments/`:

1. `SUDO_Student_Rationale_V4.ipynb`
2. `SUDO_Student_LabelFirst_V4.ipynb`
3. `SUDO_Student_Rationale_V5.ipynb`
4. `SUDO_Student_LabelFirst_V5.ipynb`
5. `SUDO_Student_Rationale_V6.ipynb`
6. `SUDO_Student_LabelFirst_V6.ipynb`

Đối chiếu với:

- `distillation/experiments/TRAINING_GUIDE.md#student-v4-v6`
- `distillation/experiments/IMPLEMENTATION_REFERENCE.md#implementation`
- `distillation/experiments/IMPLEMENTATION_REFERENCE.md#design-notes`: thiết kế ban đầu, không phải đặc tả tuyệt đối của code hiện tại.
- `distillation/experiments/resources/student_enhancements.py`
- `distillation/experiments/resources/build_student_versions.py`
- `distillation/tests/test_student_enhancements.py`
- `distillation/tests/test_teacher_priority.py`
- `distillation/tests/test_teacher_v4_guards.py`

Có thể đọc `SUDO_Teacher_Supervision_V4.ipynb` và Student V3 để xác minh contract hoặc đối chiếu hành vi, nhưng không sửa. File có `Legacy` chỉ dùng tham khảo. Kiểm tra cả source được nhúng trong notebook và worker được tạo ra; không chỉ review module trong `resources/`. Notebook được thiết kế để chạy độc lập trên Kaggle.

**Code là bằng chứng chính.** Docs và danh sách kỳ vọng bên dưới có thể sai hoặc chưa đầy đủ. Nếu assumption không đúng với code hiện tại, ghi rõ và không ép kết luận theo assumption. Không coi tên feature hoặc test đã pass là bằng chứng feature đúng về mặt nghiên cứu.

### 2. Bài toán và tài nguyên

- Input là hai beer reviews của cùng một người; output chính là **đủ bốn labels cùng lúc**: `appearance`, `aroma`, `palate`, `taste`.
- Semantic labels: `R1`, `R2`, `SAME`, `MISSING`. SAME gồm đánh giá tương tự hoặc text không xác lập preference, không phải model không chắc. MISSING khi ít nhất một review thiếu evidence cho aspect.
- Teacher nhận gold để sinh evidence supervision; đây là inference bằng Teacher, không fine-tune Teacher. Teacher không phải nguồn pseudo-label thay thế Gold.
- Structured evidence có riêng Review 1/Review 2 cho mỗi aspect, chunks ngăn bằng `;`, có thể dùng `NONE`. Contract V4 cho phép noncontiguous/token-grounded evidence; grounding không chứng minh đúng nghĩa, đúng scope hoặc đủ thông tin so sánh.
- Các run trước có khoảng 3.320 train pairs, 420 validation, 410 test; xác minh lại nếu dùng để tính toán. Teacher accepted pool có thể nhỏ hơn tổng train.
- Chỉ evidence + semantic trong sáu notebook mới. Main validation/test dùng reviews-only, predict đủ bốn labels; không đưa Gold hoặc Teacher evidence vào input chính khi test.
- Kaggle **2×T4, khoảng 15–16GB VRAM/GPU**, quota hạn chế. Defaults dự kiến: Qwen3-1.7B, 3 epochs, 4-bit QLoRA, batch/GPU1, grad accumulation4, input2048, total input+target+EOS2560. Xác minh từ settings thực tế; không suy ra chắc chắn vừa VRAM/token cap khi chưa đo.
- Không redesign preprocessing, splits, label mapping hoặc evaluator/MISSING semantics. Nếu thấy lỗi triển khai cụ thể, phân biệt lỗi đó với việc không đồng ý định nghĩa evaluation của bài toán.

### 3. Implementation cần xác minh

Các version được chủ đích thiết kế **cộng dồn**, mỗi version có Rationale và Label-First:

| Version | Kỳ vọng |
|---|---|
| V4 | H1 section-normalized loss riêng Label-First; H4 curriculum; H6 swap, default0 |
| V5 | V4 + H3 auxiliary Token Cleaning |
| V6 | V5 + H5 train-only evidence→joint-label bridge, có replay control |

H2 context overlay chưa thuộc implementation đợt này. Kiểm tra các feature thực sự chạy, feature chỉ tồn tại trong config và nhánh default đang tắt.

Phân biệt rõ: Rationale học label-only và evidence-only tasks; Label-First học label-only và combined label+evidence targets. `LABEL_FRACTION` là tỷ lệ examples, không phải tỷ lệ tokens/loss/gradient. Combined cũng chứa Gold labels nên cùng fraction không làm hai strategies có Gold exposure tương đương.

#### H1 — Section-normalized loss

Kiểm tra full-target offsets, label/aux boundaries, causal shift, prompt/padding masking, EOS convention và combined/label-only handling. Chỉ label section được tính vào label group; formatting/marker thuộc auxiliary.

Xác minh cách tính α từ selected train targets khi `SECTION_ALPHA=None`, công thức loss, và control `SECTION_LOSS=False`. Khi nào α cố định tương đương weighted-token loss cũ? Khi nào khác? Có thực sự kiểm soát ảnh hưởng độ dài không? Không đồng nhất loss coefficient với tỷ lệ gradient.

#### H3 — Auxiliary Token Cleaning

Xác minh hướng score `NLL_base − NLL_reference`, ranking, quota/tie-break và teacher-forced token alignment. Reference cần cùng model/tokenizer/strategy, được chọn theo validation; nó chỉ dùng scoring hay còn warm-start training?

Kiểm tra token nào được mask/protect, mask có giữ nguyên context không, và denominator/α có bị thay đổi ngoài thiết kế không. Xem reference memorization, lexical rarity, mất supervision negation/intensity/scope, gold-prefix conditioning của Label-First và quan hệ giữa score với learnability. Không gọi score là semantic correctness/confidence nếu không có bằng chứng. So `score`, `random`, `off` thế nào để công bằng?

#### H4 — Curriculum ordering-only

Xác minh difficulty, schedule, NONE-only cases, global sampler, Trainer hook, epoch propagation và Accelerate sharding theo phiên bản thư viện được pin. Có giữ cùng pools, Gold slot positions, auxiliary exposure, số steps và padding IDs không? Kiểm tra cả NUM_GPUS=1/2 và thay đổi epochs.

Difficulty có thể phản ánh độ hiếm/độ dài/noise thay vì chất lượng; phân tích giới hạn đó. Phân biệt GPU1 rảnh ở offline scoring với GPU1 không tham gia training. Không gọi sampler mô phỏng CPU là đã xác nhận DDP GPU thực tế. Không yêu cầu exact-resume nếu notebook không hỗ trợ và không quảng cáo tính năng đó.

#### H5 — Train-only evidence→joint-label bridge

Xác minh input reviews+evidence, target joint4Gold, main inference reviews-only; Gold không được chèn vào input. Bridge/replay có cùng selected IDs, eligibility, Gold exposure, scales, counts và optimizer budget không?

Phân tích nguy cơ model bỏ qua evidence, reliance vào pattern NONE/presence, transfer không xảy ra và tác động thêm Gold examples. `task_scale=0.1` nghĩa chính xác gì? Có làm thay đổi normalization của examples còn lại không? So V6 với V5 có đủ tách hiệu ứng Teacher evidence khỏi extra training không? Replay control cho phép và chưa cho phép kết luận điều gì? Không coi high priority là semantic informativeness.

#### H6 — Swap

Xác minh swap reviews và đủ bốn labels, R1↔R2, SAME/MISSING bất biến; sample hash/source ID/orientation có đúng không. Default0 có thật sự tắt? Tỷ lệ1 có chạy đúng? Đây là replacement hay append augmentation? Combined/evidence được xử lý ra sao?

Đánh giá position bias và trade-off giữa exposure hướng gốc/hướng đảo. Không khẳng định có position bias hoặc swap có lợi khi chưa có diagnostic. Đề xuất diagnostic nhỏ nếu cần.

### 4. Kiểm tra chung và interaction

- Revalidation Teacher contract, ID/hash/Gold, high-before-low, unique-before-repeat; repeated source phải có slot identity/masks/scores đúng. Selected Teacher pool có đổi qua epochs không?
- Rationale per-example loss và Label-First section loss; chính xác label/aux/combined/bridge exposure. Tính lại actual counts, coefficients, padding, batches và optimizer steps từ code, không chỉ copy guide.
- Full chat/target/EOS token caps và overflow; bridge/swapped inputs có được kiểm không? Độ dài prompt hiện tại có đủ headroom không, và thông tin nào còn thiếu để xác nhận?
- Runtime globals, cell capture với hai kiểu quotes, standalone worker, DDP init/device mapping, collator, gradient accumulation/scaling, rank-safe writes, validation/best checkpoint/test flow.
- Scoring/cache identity, base/reference tokenizer alignment, protected masks, finite scores và cache mismatch. Phân biệt bảo vệ tái lập cần thiết với framework quá phức tạp cho proof-of-concept.
- Tương tác **H1×H3**, **H3×H4**, **H5×fraction/loss**, **H6×hai strategies**. Feature tốt riêng lẻ không tự bảo đảm package cộng dồn tốt hơn.
- Cumulative V4→V5→V6 không tự tạo ablation sạch. Reference, init, data IDs, prompts, seed, validation selection và budget nào cần match? Training budget và precompute cost phải báo riêng.
- Preserve evaluation hiện tại; không suy gain mới từ kết quả V1–V3 hoặc so teacher/model/data khác nhau rồi quy nguyên nhân cho enhancement mới.

Mỗi issue phải có bằng chứng cụ thể: notebook, cell index hoặc `sudo_role`, function, snippet ngắn, trigger và ảnh hưởng. Phân biệt **confirmed bug / methodological limitation / hypothesis cần thí nghiệm / chưa kiểm chứng**. Đừng tạo issue nếu code đã xử lý đúng; ghi PASS hoặc SKIPPED kèm lý do.

### 5. Phân tích ưu/nhược điểm và hướng cải thiện

Với **từng H1/H3/H4/H5/H6**, đánh giá: vấn đề nó nhắm tới; cơ chế có thể giúp; ưu điểm; failure modes; giả định; chi phí precompute/train/VRAM; sự phù hợp với dataset nhỏ và joint4targets; control tối thiểu; quyết định **giữ / sửa trước khi train / chạy ablation / tạm hoãn**.

Đánh giá cả Rationale so với Label-First và package từng version, không chỉ từng feature độc lập. Không ước lượng gain F1 hoặc GPU hours bằng số cụ thể khi không có đo đạc; có thể nêu số forward passes/optimizer steps hoặc phạm vi có điều kiện.

Nếu viện dẫn paper để đánh giá hoặc đề xuất sửa, **verify bằng nguồn gốc**: paper/proceedings/arXiv hoặc official implementation. Nêu tên, năm, ý tưởng liên quan, khác biệt giữa paper và adaptation hiện tại, và giới hạn khi chuyển sang data/tài nguyên này. Ưu tiên nghiên cứu nổi bật gần đây nhưng không suy uy tín paper thành bằng chứng implementation này hiệu quả. Nếu không browse được, ghi nguồn chưa verify thay vì dựng citation.

Đề xuất cải thiện tập trung khắc phục yếu điểm thật của distillation/pipeline này; có thể là supervision, loss hoặc adaptation hỗ trợ. Không giới hạn vào đổi hyperparameters, cũng không bắt buộc phát minh phương pháp distill mới. Không mở rộng thành dự án/architecture hoàn toàn khác. Xếp đề xuất theo **tính khả thi trên Kaggle**, tính riêng độ khó code, chi phí train, thời gian và phụ thuộc artifacts; ưu tiên dễ–trung bình.

### 6. Output mong muốn

Viết **một báo cáo Markdown tự đủ thông tin** tại:

`distillation/results/AGENT_REVIEW_STUDENT_V4_V5_V6/REVIEW.md`

Không ghi đè báo cáo có sẵn; nếu trùng, thêm datetime vào folder. Không yêu cầu người đọc mở hàng loạt hyperlinks để hiểu kết luận; đưa snippets, ví dụ và số liệu cần thiết ngay trong report. Ví dụ synthetic phải ghi rõ synthetic, không giả là sample corpus thật.

Báo cáo gồm:

1. **Verdict ngắn:** notebook nào ready có điều kiện, notebook nào blocker, phần nào chưa thể kiểm chứng.
2. **Bảng issue:** PASS/ISSUE/SKIPPED, mức độ, bằng chứng, tác động và minimal fix đề xuất. Ưu tiên correctness trước methodology/optimization.
3. **Bảng ưu/nhược điểm** từng enhancement và từng version/strategy; phân biệt facts với hypotheses.
4. **Fairness và ablation:** kế hoạch nhỏ nhất đủ kiểm từng claim; settings nào cần cố định, số runs và thứ tự ưu tiên. Không bắt buộc chạy toàn bộ combinations.
5. **Đề xuất sửa/enhance có thứ tự ưu tiên:** cụ thể vị trí code, trade-off, độ khó và cách kiểm chứng; research verified khi viện dẫn.
6. **Validation đã thực hiện và giới hạn:** tests nào thực sự chạy, kết quả, dependency versions; chưa có GPU/full-corpus evidence nào.
7. **Kết luận hành động:** tôi nên chạy notebook/control nào tiếp theo, cần input gì và cần sửa gì trước.

Cuối cùng trả lời trong chat thật ngắn: blockers quan trọng, 3–5 nhận xét đáng chú ý nhất, thứ tự runs đề xuất và path report. Không sửa code khi chưa được tôi yêu cầu.


---

<a id="teacher-review"></a>

## Prompt review Teacher V4

## Prompt nhờ AI Agent review Teacher V4: correctness và khả năng dùng cho paper

Đính kèm **SUDO_Teacher_Supervision_V4.ipynb** và **IMPLEMENTATION_REFERENCE.md#flow-and-prompts** cùng folder. Copy khối prompt dưới vào chat riêng. Không dùng Teacher V3 trong reviewer ZIP trước đó thay cho V4 P6.

Snapshot đối chiếu ngày 16/10/2026: evidence revision `p6-evaluative-context`, validation revision `v4-guards-20261015`; SHA256 notebook `c05389da4d1958e11a9a96f4e0e011ea3ce33c34b73aa378b611ada381cf03ce`. Nếu file đã thay đổi, hãy ghi hash/revision thực đang review; không coi hash cũ khác là lỗi implementation.

```text
Bạn là researcher/reviewer về NLP, knowledge distillation và thiết kế thí nghiệm, đồng thời có khả năng inspect Python/Transformers code. Hãy review độc lập Teacher V4 tôi đính kèm về:
1. Tính đúng đắn của implementation và flow thực sự được chạy.
2. Chất lượng/độ nhất quán của prompt và evidence contract.
3. Khả năng mô tả phương pháp minh bạch, có thể tái lập và có cơ sở khoa học trong paper.
4. Ranh giới giữa mechanism tổng quát, task adapter và các claim chưa có bằng chứng.

Tôi cần đánh giá có dẫn chứng, không chỉ góp ý cách viết prompt. Chưa sửa code, chưa chạy full generation/training. Không force refactor thành framework task-agnostic nếu không cần; phân biệt minimal fixes với redesign lớn. Không hứa paper sẽ được nhận hoặc F1 sẽ tăng.

TÀI LIỆU

- SUDO_Teacher_Supervision_V4.ipynb: source chính, inspect active call path trước khi kết luận.
- IMPLEMENTATION_REFERENCE.md#flow-and-prompts: flow, rendered prompt/few-shot/options, limitations và kiểm tra đã làm; đây là tài liệu để đối chiếu, không phải ground truth.
- Nếu có thêm TRAINING_GUIDE.md hoặc Student V4: chỉ dùng để kiểm giao diện; không suy downstream behavior nếu không thực sự đọc được code đó.

Đọc toàn notebook, không chỉ system prompt. Không dựa vào title/comment/helper không được gọi để khẳng định behavior. Nếu tài liệu và active code mâu thuẫn thì report khác biệt bằng evidence. Nếu không đọc được một file, nói rõ và vẫn review phần có đủ thông tin.

Nếu có terminal, bắt đầu bằng JSON/AST inspection; không Execute All vì setup có thể pip-install/load dataset/load model/start GPU workers. Chỉ chạy CPU/static/mock smoke tests có mục tiêu khi cần; không gọi remote models, download weights, ghi đè datasets hoặc sửa notebooks.

BỐI CẢNH

- Task hiện tại: hai beer reviews của cùng một người, target gồm appearance, aroma, palate, taste.
- Labels: R1/R2/SAME/MISSING hoặc1/−1/0/null. MISSING nghĩa ít nhất một phía thiếu sufficient aspect evidence.
- Teacher Qwen3-8B/14B chạy offline generation, không fine-tune weights. Default gold-conditioned evidence: gold có trong prompt để hướng dẫn extraction, Teacher không sinh classification labels.
- Student0.6B/1.7B sẽ học evidence auxiliary và Gold joint labels. Main inference vẫn reviews→đủ4labels, không có gold/Teacher evidence trong input.
- 3.320 train,420validation,410test pairs; resource Kaggle2×T4 khoảng15–16GiB/GPU. Hai VRAM không tự gộp. Model fit/runtime mới phải có đo đạc, không suy từ tổng VRAM.
- Full evidence có hai few-shot (tối đa hai): đánh giá tương đương và thuộc tính taste khác nhau không có ưu tiên. Hard/explanation không chèn example. V4 default: NF4; full reviews; input2560tokens, generation384tokens; max14words/review/aspect, high cap12; RETRIES=2 là total attempts.
- V4 token-grounding chấp nhận keywords/noncontiguous khi mọi từ thuộc đúng review. Semicolon phân cách chunks. Không bắt contiguous evidence là tiêu chí accepted chung của V4; strict contiguous vẫn dùng phân loại high.
- P3 enhancement chỉ đổi evidence prompt/few-shot: kiểm từng review độc lập, giữ evidence phía có thông tin khi relation MISSING, ưu tiên compact fragments giữ negation/intensity/scope. Không complete-sentence requirement, không semantic model audit, không partial retry.
- Preserve split/gold mapping/evaluation semantics. Không sửa Gold từ rating, keyword hoặc trực giác đọc ví dụ. Không dùng test để sửa prompt/chọn data.

PHẦN A — IMPLEMENTATION CORRECTNESS

Trace và review ít nhất:

1. Settings → configure prompts/data → request selection → chat rendering → preflight → cache/pending selection → two-GPU sharding → generation → parse/validation → retry → priority → merge/export.
2. Worker source capture: definitions/globals/settings có thực trong subprocess không; format loop và revision có được resolve đúng không; không undefined globals hoặc history-marker assumptions sai.
3. Model/tokenizer/processor/chat template: Qwen path, Gemma path nếu đang được advertise; role ordering/few-shot, enable_thinking, pad/EOS, dtype/quantization và device placement. Model path chưa kiểm được thì UNVERIFIED, không gọi supported chỉ vì allowlist có tên.
4. Full input length gồm system+example+reviews+labels/template prefix; no silent truncation. Retry suffix có thể overflow không; exception có làm mất cả worker không; có đường recover partial records không?
5. Parser/normalizer: requested aspects/order, side delimiter, chunk delimiter/spacing, empty/NONE, duplicate/missing lines và safe layout repair. Repair có thay semantic content hoặc giấu ambiguity không?
6. Grounding: case/punctuation/whitespace normalization, word membership, order/multiplicity/context. Code thực thi đúng contract đến đâu? Không gọi token-membership là semantic equivalence.
7. Leakage: phân biệt target relation với ordinary source wording và Review1/Review2 references. Xem có false rejection đối với copied words trùng label strings hoặc false acceptance numeric leakage không; nêu policy trade-off, không tự đổi tiêu chí.
8. Presence/gold: MISSING có thể pass NONE/NONE dù một phía có evidence không? Non-MISSING authority có thể thúc model chọn evidence yếu không? Điều gì detect được bằng code, điều gì chỉ là semantic hypothesis?
9. Gold/no_gold: kiểm đúng actual call arguments. No gold trong input có đồng nghĩa gold-free validation/selection không? Chỉ ra conditioning/selection ở từng stage và hệ quả cho ablation claim.
10. Retry count, EOS vs length, greedy decoding và feedback thực tế. Retry đang regenerate full request hay subset? Phân biệt hard-mode subset với partial retry. Không yêu cầu thêm partial retry trong scope lần này.
11. Cache/provenance: model/precision, prompt/few-shot/revision, data/source IDs/hashes, word cap/high cap/validator policy/seed/generation options. Đổi config nào có thể reuse stale artifact? Filename khác có đủ ngăn manual merge sai không?
12. Shard/recovery: no dropped/duplicated IDs, request identity khi resume/retry-only, interrupted/truncated JSONL, progress counters/metrics và raw_output. Tính self-NLL, runtime/throughput có bị diễn giải sai không?

Chỉ gọi ISSUE khi có code path/counterexample cụ thể. Tách observed bug khỏi risk/chưa đo; không mặc định mọi review trước còn đúng hoặc historical outputs đã sai. Giữ behavior đúng, không force implementation theo danh sách.

PHẦN B — PROMPT/FEW-SHOT VÀ THÔNG TIN EVIDENCE

- System/user/few-shot/retry có nhất quán về requested aspects, source sides, word budget và labels không?
- Few-shot có đúng grounding, word counts và four-label semantics dự định không? Đây là synthetic illustration, không phải annotation benchmark. Kiểm negation/intensity và MISSING side cụ thể.
- Prompt mới có thực sự khuyến khích compact useful phrases thay vì complete sentences hoặc bag-of-keywords không? Có wording mâu thuẫn giữa preserve scope và allowed omission/reordering không?
- Có ép symmetry sai, bắt hai phía cùng length/chunk count hoặc phải đủ số items không?
- Gold-conditioned extraction có nguy cơ cherry-pick evidence hoặc NONE shortcut như thế nào? Không suy rằng gold conditioning mặc định là sai; phân biệt privileged supervision với leakage vào main Student inference.
- Nhấn mạnh independent-side assessment có phải model được thực hiện hai bước độc lập thật hay chỉ instruction? Không tự nhận factorized distribution hoặc verified algorithm.
- Có chỗ nào khiến domain knowledge thay cho explicit source không? Có thể giảm domain wording mà vẫn giữ task definitions cần thiết không?
- Nếu đề xuất sửa, đưa text before/after ngắn, nêu token/coverage/semantic trade-off. Không thay toàn prompt hoặc thêm model calls mà không có justification.

PHẦN C — GENERALITY VÀ PAPER READINESS

Phân loại tách biệt:
1. General mechanism: offline evidence supervision, per-source assessment, compact-context preservation, deterministic contract validation, bounded retry và provenance.
2. Task-family assumptions: paired reviews, same author, aspect comparison, missing-evidence relation.
3. SUDO adapter: beer/aspect definitions,4aspects, label semantics/presence policy, CSV schema, example, serializer/regex.
4. Implementation hyperparameters: caps, retries, model whitelist, quantization/GPUs; không nhầm những số này là luật dataset.

Không yêu cầu mọi prompt phải bỏ domain/aspect definitions để được dùng trong paper. Đánh giá liệu mechanism có domain heuristics/sample exceptions khó chuyển hay chỉ được instantiate bằng task adapter hợp lý. Mặt khác, không gọi implementation task-agnostic chỉ vì đổi role thành analyst.

Đánh giá riêng bốn câu hỏi:
- Correctness: pipeline có thực thi đúng protocol đã tuyên bố không?
- Reproducibility: metadata/source/config/artifacts hiện có đủ tái lập đến đâu?
- Scientific validity: claims, controls và ablations có tách được contribution không?
- Contribution/generalization: đâu là standard engineering/prompt adaptation, đâu có thể là contribution cần chứng minh? Cần dữ liệu/domain/thí nghiệm nào trước claim vượt SUDO?

Nếu tham chiếu research để đánh giá novelty hoặc đề xuất protocol: dùng paper/official code/primary sources, ưu tiên research liên quan gần đây nhưng không chỉ vì mới. Có browsing thì phải mở kiểm tra nguồn; không có thì ghi chưa verify. Không bịa citations hoặc gọi có repo là đã reproduce. Đừng biến review này thành survey dài hoặc đề xuất các frameworks nặng vượt Kaggle.

PHẦN D — CẦN SỬA GÌ VÀ KIỂM CHỨNG THẾ NÀO

- Phân loại P0 blocker trước generation/publication claim; P1 minimal improvements; P2 redesign/experiments để sau. Phân biệt blocker của default gold run với blocker chỉ của no_gold ablation hoặc generalization claim.
- Mỗi finding cần: code/cell/function cụ thể; counterexample hoặc điều kiện trigger; consequence; minimal fix; behavior cần giữ; trade-off CPU/GPU/time/acceptance; smoke test tối thiểu.
- Các vấn đề semantic không thể verify deterministic phải ghi rõ. Không chữa bằng keyword blacklist, thêm hidden gold cues hoặc lọc test.
- Gợi ý protocol P2 vs P3: matched Teacher/precision/IDs/caps/attempts/decode; prompt wording và few-shot đang đổi cùng nhau nên cần package comparison hoặc component ablations.
- Báo acceptance/strict-low mix/word-token lengths/retry cost và blind semantic audit tách biệt; self-NLL không thay correctness.
- Downstream controls cần cùng Gold exposure/aux counts/updates/initialization; common-ID comparison khác end-to-end coverage comparison. Chọn bằng validation, test chỉ đánh giá cuối.
- Không khẳng định tăng F1 khi chỉ pass smoke tests. Không bắt triển khai mọi enhancement hoặc sinh lại toàn corpus.

OUTPUT

Trong chat:5–8 điểm quyết định, gồm trạng thái correctness của default run, blockers, mức generality thực và các sửa tối thiểu nên làm trước.

Tạo một file TEACHER_V4_CORRECTNESS_GENERALITY_REVIEW.md, gồm:
A. Files/revision/hash đã inspect; tests/nguồn thực sự kiểm và phần chưa kiểm.
B. Flow thực tế, khác biệt với documentation nếu có.
C. Bảng findings: PASS / ISSUE / UNVERIFIED / SKIPPED, severity và lý do. SKIPPED cho mục không áp dụng; PASS chỉ khi đã có evidence.
D. Prompt/few-shot critique với quotes và before/after đề xuất; rõ trade-offs.
E. Bảng general mechanism / task-family assumption / SUDO adapter / hyperparameter.
F. Minimal fixes, deferred redesign và tests. Không sửa code trong review này.
G. Một đoạn Methods mô tả đúng implementation hiện tại; một danh sách claims được phép/chưa được phép cùng thí nghiệm còn thiếu. Không viết câu “đã cải thiện” khi chưa có results.
H. Kết luận riêng: ready to pilot generation? ready for reproducible experiments? đủ evidence cho publication claims nào? Nêu blocker cho từng mức, không trả lời paper-ready chỉ bằng một chữ có/không.

Tài liệu phải tự chứa lập luận và code quotes/counterexamples ngắn; local filenames là định danh, không thay cho evidence. Nếu hỗ trợ tạo file, cung cấp downloadable Markdown; nếu không, trả toàn bộ nội dung trong chat với tên file để tôi lưu, không giả vờ đã tạo link.

Review bằng tiếng Việt rõ ràng. Phản biện assumptions của tôi và tài liệu khi có evidence. Không sửa metric semantics/gold/task chỉ để method trông general hoặc có kết quả tốt hơn.
```


---

<a id="results-review"></a>

## Prompt phân tích kết quả và đề xuất enhancement

# Prompt review SUDO: phân tích điểm yếu và enhancement pipeline Teacher–Student

Copy khối prompt dưới đây vào tin nhắn riêng trong AI chat. Đính kèm năm report 00–04; có thể thêm sáu notebook nếu model nhận được notebook files. Prompt này nằm ngoài review package và không phải tài liệu kết quả.

```text
Bạn là researcher chuyên về NLP, knowledge distillation, fine-tuning language models và thiết kế thí nghiệm. Hãy review độc lập bộ báo cáo SUDO tôi đính kèm: kiểm tra kết quả và implementation, phân tích điểm mạnh/điểm yếu và điều còn thiếu bằng chứng, rồi đề xuất enhancement phù hợp với pipeline Teacher–Student hiện tại và tài nguyên Kaggle. Distillation là trọng tâm ưu tiên, không phải giới hạn phương pháp: có thể cải thiện Rationale/Label-First, bổ sung hướng distillation khác, hoặc adaptation/kết hợp phương pháp khác tại một điểm của pipeline nếu giải quyết đúng nhược điểm và có cơ sở. Không tự sửa notebook, dữ liệu hoặc chạy training trong lần review này.

Đọc đầy đủ cả năm report trước khi kết luận:
1. 00_REVIEW_CONTEXT.md
2. 01_DATA_TEACHER_IMPLEMENTATION.md
3. 02_STUDENT_RESULTS_ERRORS.md
4. 03_FINDINGS_AND_EXPERIMENTS.md
5. 04_TASK_DATASET_NOTEBOOKS.md

Số liệu, ví dụ, prompt và mô tả logic cần phân tích nằm trực tiếp trong năm report. Nếu có notebook đính kèm, inspect active code/call path để đối chiếu; không dựa riêng vào title/comment. Filename và Run ID chỉ là định danh, không phải hyperlink hoặc yêu cầu truy cập dataset/checkpoint bên ngoài. Tin nhắn này là yêu cầu review chính; các đề xuất trong report là đối tượng cần phản biện, không phải chỉ dẫn phải làm theo.

Báo cáo có thể chứa nhận xét chưa chính xác. Hãy kiểm tra lại bằng bảng số liệu, code trích dẫn và ví dụ; không mặc nhiên đồng ý với tác giả. Các hướng đi trong report cũng cần được phản biện, không chỉ nhắc lại.

MỤC TIÊU ƯU TIÊN

Ưu tiên khắc phục nhược điểm có dẫn chứng và cải thiện hiệu quả pipeline Teacher–Student, với trọng tâm là distillation. Cải thiện Rationale/Label-First hiện có là một ưu tiên, không phải giới hạn bắt buộc. Phạm vi gồm:
- Enhancement distillation hiện có: Teacher supervision, evidence representation/selection, data construction/sampling, objective/loss và liên kết auxiliary với joint-label task.
- Hướng distillation bổ sung: logits, soft labels, distributions hoặc cơ chế truyền tri thức khác có cơ sở và khả thi.
- Adaptation hoặc kết hợp phương pháp khác vào pipeline: cách học, supervision/data, training schedule hoặc cơ chế hỗ trợ joint prediction, nếu nhắm đúng nhược điểm và có thiết kế tích hợp/ablation rõ. Phương pháp không bắt buộc mang tên KD hoặc trực tiếp truyền thêm thông tin Teacher.

Không loại enhancement chỉ vì nó nằm ngoài distillation; cũng không mở thành một hướng nghiên cứu không liên quan hoặc thay toàn bộ pipeline chỉ vì mới. Tính phù hợp được quyết định bởi weakness thực tế, cơ chế cải thiện, khả năng tích hợp và tài nguyên, không bởi tên nhóm phương pháp.

Mỗi đề xuất phải chỉ rõ component cần sửa/kết hợp, cơ chế học, nhược điểm được nhắm tới và lợi ích cần kiểm chứng. Với KD, giải thích thông tin Teacher → Student và cách truyền; với phương pháp hỗ trợ khác, giải thích nó cải thiện data/supervision/optimization/joint prediction hoặc efficiency tại đâu. Không bắt mọi đề xuất phải trực tiếp truyền tri thức mới từ Teacher. Phân biệt tích hợp hiện có với branch riêng và nêu phần pipeline được giữ lại. Fix/logging/control là prerequisite khi cần, không thay thế toàn bộ đề xuất cải thiện có cơ chế học rõ.

Đi từ: điểm yếu có dẫn chứng → cơ chế hoặc giả thuyết → enhancement phù hợp nhắm đúng cơ chế → thí nghiệm kiểm chứng → chi phí Kaggle. Không bắt đầu từ danh sách paper rồi cố gán vấn đề vào đó. Nếu tài liệu cũ giới hạn chỉ method mới, chỉ Rationale/Label-First hoặc chỉ KD, áp dụng phạm vi của tin nhắn này: distillation là trọng tâm ưu tiên, nhưng adaptation và phương pháp hỗ trợ/kết hợp phù hợp với pipeline vẫn được xét.

Ưu tiên nghiên cứu nổi bật đã xác minh, có bằng chứng thực nghiệm/ablation, từ 2023 đến thời điểm review, đặc biệt 2024–2026. Không viện dẫn công trình tương lai/chưa công bố. Paper nền tảng trước 2023 vẫn dùng được khi phù hợp rõ ràng. Sự mới lạ không thay thế relevance hoặc bằng chứng.

Các enhancement phải xếp theo tính khả thi trên Kaggle và độ khó TRAIN: tài nguyên/VRAM, thời gian generation + training + validation, số stages/lượt chạy và khả năng hoàn tất. Công sửa code là một chiều riêng, không phải định nghĩa duy nhất của “dễ/khó”. Độ khó thấp không tự động có nghĩa nên chạy trước; giải thích ưu tiên theo evidence, ảnh hưởng của điểm yếu và tổng chi phí thí nghiệm.

Không coi thay learning rate, epochs, batch size, LoRA rank hoặc fraction đơn thuần là nội dung cải thiện chính. Có thể điều chỉnh để triển khai enhancement hoặc xây control, nhưng phải giải thích cơ chế. Fix code, supervision quality hoặc pipeline enhancement vẫn có giá trị dù không tạo ra một method mới; phân loại rõ, không xếp chúng ra ngoài review.

BỐI CẢNH VÀ GIỚI HẠN

- Input: hai review bia của cùng một người.
- Student phải predict đồng thời đủ bốn labels: appearance, aroma, palate, taste.
- Label format đang dùng: R1/R2/SAME/MISSING.
- Dataset: 3.320 train pairs, 420 validation pairs, 410 test pairs.
- Teacher: Qwen3-8B/14B, nhận gold labels để chạy generation sinh evidence supervision. Teacher không được fine-tune trong pipeline này.
- Student: Qwen3-0.6B/1.7B, QLoRA 4-bit, train trên Kaggle 2×T4, khoảng 15–16 GiB VRAM mỗi GPU.
- Hai GPU DDP không tự động gộp VRAM thành một GPU lớn.
- Tôi chỉ có GPU Kaggle để generation/training. Không giả định A100/H100, cluster ngoài Kaggle hoặc ngân sách API trả phí. Quota/session budget chính xác chưa được cung cấp: ghi assumptions, không invent giới hạn hoặc thời gian chạy.
- Đã có Teacher evidence datasets và Student checkpoints; ưu tiên tái sử dụng.
- Có Rationale và Label-First V2/V3. Hãy phân biệt evidence-only auxiliary task với combined label-first target theo report.
- Giữ data split, gold mapping và evaluation/MISSING semantics hiện tại. Preprocessing hiện tại là mặc định cho control; nếu enhancement cần đổi representation hoặc augmentation train thì mô tả riêng, giữ nguồn/split/gold và kiểm chứng bằng ablation. Không thay dữ liệu/metric chỉ để làm kết quả đẹp hơn.
- Main objective và inference vẫn phải predict đủ bốn labels. Auxiliary task có thể khác nhưng phải giải thích cách hỗ trợ main objective.
- Chọn hyperparameters/checkpoint bằng validation; test chỉ đánh giá cuối.

PHẦN 1 — KIỂM TRA KẾT QUẢ VÀ THIẾT KẾ THÍ NGHIỆM

- Kiểm tra có số liệu, định nghĩa hoặc kết luận nào mâu thuẫn không.
- Phân biệt effect của Teacher size, Student size, strategy và version.
- Xác định confounds: sample IDs, coverage, priority, sampling, fraction, token weights, epochs, context caps, checkpoint selection, optimizer-step budget và seed.
- Số examples không đồng nghĩa số unique Teacher pairs hoặc lượng supervision hữu ích.
- Xem tính phụ thuộc giữa pairs cùng reviewer, confidence intervals và single-seed limitations.
- Phân biệt kết quả quan sát với nguyên nhân đã được chứng minh; không suy ra causal effect từ một bảng F1.
- Xem multiple comparisons và giới hạn khi đã theo dõi nhiều kết quả test; không dùng historical baseline khác architecture/budget thay cho matched gold-only control.

PHẦN 2 — INPUT VÀ TEACHER SUPERVISION

- Đánh giá phân phối labels theo aspect, MISSING, độ dài và coverage.
- Phân tích source grounding, aspect relevance, NONE/gold consistency, format, độ dài, high/low priority và recovery policy.
- Phân biệt exact contiguous spans với token-grounded noncontiguous evidence; grounding chưa bảo đảm đúng nghĩa hoặc đúng aspect.
- Evidence hiện tại có chứa thông tin hữu ích để học comparative preference không? Trả lời bằng ví dụ trong report, không chỉ nhận xét chung.
- Review prompt/contract/validator/retry/recovery theo active code và output thật. Phân biệt format, grounding, aspect relevance, sentiment/context và comparative informativeness; không coi keyword có trong review là đủ để evidence hữu ích.
- Chỉ ra vấn đề đã được đo, vấn đề mới có ví dụ minh họa và vấn đề chưa có dữ liệu kiểm chứng.

PHẦN 3 — STUDENT, LOSS VÀ TRAIN–INFERENCE RELATIONSHIP

- Review Rationale/Label-First: prompt, target, sampling, normalization và token weighting.
- Phân biệt tỷ lệ examples, hệ số token loss và gradient contribution.
- Kiểm tra target construction/label-token alignment, auxiliary contribution và tính nhất quán với inference.
- Chỉ ra bug hoặc observability gap nếu có bằng chứng. Không force kết luận bug dựa trên assumption.
- Invalid=0 không chứng minh full raw generation đúng format/EOS. Label F1 tăng không tự chứng minh Student đã học evidence/reasoning đúng.
- Teacher được condition trên gold nhưng Student không nhận gold trong input: thông tin Teacher truyền cho Student thực sự là gì, ở đâu, và phần nào có thể chỉ là học format? Phân biệt giả thuyết với điều đã đo.
- Evidence nhiều token không tự động lấn át labels khi loss đã normalize theo example; kiểm tra code trước khi khẳng định gradient domination.

PHẦN 4 — KẾT QUẢ THEO ASPECT, CLASS VÀ JOINT OUTPUT

- Phân tích riêng appearance, aroma, palate, taste.
- Phân tích R1/R2/SAME, confusion, lỗi liên quan MISSING và direction reversal.
- Phân tích pair-exact và số aspect sai trên mỗi pair, không chỉ headline Macro F1.
- Kiểm tra nhận định “Teacher14B thấp hơn8B”: đúng ở những cấu hình/aspect nào, có ngoại lệ nào và còn confound gì?
- Kiểm tra nhận định “0.6B Label-First V2/8B tốt nhất”: có thực sự tốt hơn hay gần hòa, xét validation, per-class trade-off và uncertainty?
- Xem validation curves, runtime/memory và giới hạn thông tin được log.
- Đối chiếu V2 → V3: nhược điểm nào đã xử lý trong code/data, kết quả nào cải thiện/chưa cải thiện và điều gì chưa có ablation để quy nguyên nhân.
- Nêu cả điểm mạnh cần giữ. Với mỗi weakness, dẫn chứng Run ID/bảng/sample/code, giải thích cơ chế và các giả thuyết cạnh tranh, phạm vi kết luận, unknown, phép kiểm chứng nhỏ nhất và mức ưu tiên. Ví dụ định tính không thay cho error rate toàn corpus; không invent causal effect.

PHẦN 5 — NGHIÊN CỨU VÀ ENHANCEMENT NHẮM ĐÚNG NHƯỢC ĐIỂM

Tìm và xác minh nghiên cứu về distillation, rationale/evidence supervision, logits/soft labels/distributions và phương pháp khác có thể adaptation/kết hợp hiệu quả với pipeline. Distillation được ưu tiên, nhưng paper/đề xuất không bắt buộc trực tiếp phục vụ Teacher → Student: có thể hỗ trợ chất lượng supervision, optimization, consistency hoặc joint prediction nếu liên hệ với weakness rõ. Không mặc định mọi hướng đều phù hợp. Ưu tiên 2023–hiện tại, đặc biệt 2024–2026, tại ACL, EMNLP, ICLR, ICML, NeurIPS hoặc nguồn uy tín. “Nổi bật” phải được giải thích qua relevance và bằng chứng đánh giá/ablation, không chỉ citation count, venue, sự mới lạ hay benchmark cao.

Yêu cầu xác minh:
- Nếu có browsing, phải tìm và kiểm tra nguồn gốc cho các phương pháp được khuyến nghị: paper, proceedings/publisher và repository của tác giả khi có. Không dùng blog hoặc kết quả tìm kiếm tóm tắt làm bằng chứng chính. Không chỉ tái sử dụng hai paper đã nêu trong report; chủ động tìm các phương pháp bổ sung liên quan.
- Ghi tên paper, tác giả, năm, venue, URL/DOI và trạng thái peer-reviewed hay preprint.
- Phân biệt đã xác minh thông tin/nội dung paper với đã reproduce kết quả. Không gọi một phương pháp là reproducible chỉ vì repository tồn tại.
- Nếu không có browsing hoặc không truy cập được paper, ghi rõ giới hạn; không gọi nghiên cứu là “đã verify”. Có thể nêu candidate chưa xác minh nhưng không xếp ngang đề xuất đã xác minh.
- Không bịa citation, benchmark, compute requirement hoặc ablation.
- Phân biệt cơ chế paper gốc với adaptation do bạn đề xuất cho SUDO.
- Không gọi adaptation cho SUDO là đã được kiểm chứng chỉ vì method gốc có paper. Bug fix/logging không bắt buộc có paper; không gắn citation khiên cưỡng. Enhancement về học/supervision nên có cơ sở nghiên cứu và cơ chế rõ.

Kiểm tra tính phù hợp:
- Dataset/model scale và compute của paper có tương đồng với 3.320 pairs, Student0.6B/1.7B và 2×T4 không?
- Phương pháp cần generated text, logits, hidden states, Teacher online hay Student-generated trajectories?
- Các artifact đó đã có chưa? Nếu chưa có, phải sinh thêm gì và chi phí bao nhiêu?
- Phương pháp có tích hợp phù hợp với Teacher đang sinh evidence từ gold và inference joint bốn labels không? Nó hỗ trợ/bổ sung/thay một component nào, có xung đột objective hoặc cần đổi behavior inference không? Không bắt buộc mọi hướng đều dùng thêm Teacher output, nhưng phải chứng minh vai trò trong pipeline.
- Có yêu cầu dữ liệu lớn, retrain Teacher, annotation mới, sửa architecture hoặc thay inference không?
- Ablation nào trong paper hỗ trợ thành phần muốn áp dụng? Bằng chứng đó có đủ để kỳ vọng transfer sang SUDO không?
- Không chọn phương pháp chỉ vì paper mới, được trích dẫn nhiều hoặc đạt benchmark cao. Nêu rõ khoảng cách với điều kiện SUDO.

Riêng logits/soft-label/distribution KD, nếu được cân nhắc:
- Không giả định Teacher text JSONL chứa logits hoặc khôi phục được phân phối gốc. Kiểm tra artifact thực có; chỉ rõ cần scoring/precompute gì thêm, dung lượng và chi phí trên Kaggle.
- Xác định phân phối được distill là label candidates, next-token hay sequence; Teacher/Student có cùng conditional context hay không. Không dùng gold-conditioned evidence logits rồi gọi đó là phân phối dự đoán labels khi không có gold. Giải thích gold được dùng ở đâu, tránh target leakage.
- Nếu score R1/R2/SAME/MISSING, kiểm tra multi-token labels, tokenization/alignment và length bias; mô tả scoring/normalization có cơ sở thay vì mặc định một token mỗi label.
- Main Gold CE và inference vẫn joint đủ bốn labels. Nếu chỉ score riêng từng aspect thì gọi đúng là aspect-level auxiliary KD, không phải exact joint-output KD; giải thích task mismatch và cách kiểm chứng.
- Nêu cách fit tài nguyên: offline Teacher scoring rồi train Student, hoặc phương án khác có chứng cứ khả thi. Không mặc định Teacher và Student cùng fit trên hai T4 chỉ vì tổng VRAM có vẻ đủ.

Với mỗi enhancement khả thi, gồm cải thiện hiện có, hướng distillation khác hoặc phương pháp hỗ trợ/adaptation/kết hợp, trình bày:
1. Research đã xác minh và cơ chế cốt lõi.
2. Điểm yếu SUDO cần xử lý, dẫn chứng bằng Run ID/bảng/sample cụ thể.
3. Loại thay đổi: fix / enhancement hiện có / nhánh distillation bổ sung / phương pháp hỗ trợ hoặc kết hợp. Điểm sửa/branch cần thêm, phần giữ nguyên và cơ chế cải thiện. Với KD mô tả thông tin Teacher truyền cho Student; với hướng khác mô tả vai trò hỗ trợ pipeline, không ép gọi là distillation. Nếu behavior đã có trong active code thì không gọi là bổ sung; nếu mới chỉ có notebook chưa chạy thì phân biệt implementation đã có với experiment chưa kiểm chứng.
4. Adaptation cho joint đủ bốn targets, đặc biệt khi method gốc chỉ có một target.
5. Pipeline, training examples/input–target và loss/objective cụ thể.
6. Dataset/checkpoint tái sử dụng; artifact nào phải tạo thêm.
7. Yêu cầu tài nguyên, chi phí và độ khó triển khai theo rubric dưới đây; tách GPU hours, peak VRAM, công sửa code và công tạo artifact. Nếu thiếu dữ liệu, ghi khoảng ước lượng/assumptions hoặc chưa thể ước lượng, không bịa số chính xác.
8. Control/ablation, cách giữ Gold supervision và training budget phù hợp để tách contribution của phương pháp. Với phương pháp kết hợp, cần so pipeline gốc, thay đổi riêng và kết hợp khi khả thi; không gọi gain của thành phần hỗ trợ là gain riêng của KD khi chưa tách được.
9. Metrics và tiêu chí thành công/dừng trên validation trước khi đánh giá test; rủi ro về coverage, selection bias, label–evidence conflict, aspect/MISSING trade-off, inference cost và stability. Ví dụ đề xuất phải ghi là minh họa, không giả thành sample thật.

Ưu tiên phương pháp tận dụng dữ liệu hiện tại, dễ triển khai và có ablation rõ. Không đề xuất chạy lại Teacher toàn bộ nếu chưa chứng minh cần thiết.

RUBRIC ĐỘ KHÓ TRAIN VÀ KHẢ THI TRÊN KAGGLE

Đánh giá riêng: peak VRAM mỗi T4 và placement/quantization; wall-clock/GPU-hours của generation, training và validation; số stages/runs; tổng controls/seeds; resume/storage/session feasibility; inference overhead; công sửa code và kiểm chứng. Không bịa GPU utilization/throughput không được log.

- DỄ: train fit cấu hình hiện tại; chủ yếu reuse artifacts; overhead thấp so với run đã có; ít stages và dễ resume/kiểm chứng.
- TRUNG BÌNH: fit Kaggle nhưng cần precompute có giới hạn, objective hoặc stage bổ sung; phải budget overhead và controls rõ.
- KHÓ: generation/training lâu, nhiều vòng hoặc áp lực VRAM; chỉ vào shortlist khi có đường fit và hoàn thành thực tế trên Kaggle.
- CHƯA KHẢ THI: chưa có cách fit/hoàn thành với tài nguyên đang biết; loại khỏi kế hoạch chạy dù paper hấp dẫn.

Ghi code difficulty và training difficulty riêng nếu khác nhau. Cơ chế phức tạp nhưng offline rẻ có thể khả thi hơn một sửa code đơn giản phải generation Teacher toàn bộ. Không gán mức từ tên method. Paper dùng hàng triệu mẫu hoặc GPU lớn không tự phù hợp SUDO; adaptation xuống quy mô này là giả thuyết cần thử nếu chưa được paper kiểm chứng.

Bảng enhancement xếp theo: nên thử ngay → cần pilot/prerequisite → chưa nên làm; trong mỗi nhóm DỄ → TRUNG BÌNH → KHÓ. Nêu ưu tiên và lý do theo evidence, weakness impact và tổng experiment cost. Không bắt buộc đề xuất ở mọi mức.

THIẾT KẾ THÍ NGHIỆM

- Tách prerequisite/fix nền tảng khỏi enhancement cần đo contribution; bắt đầu bằng pilot nhỏ để xác nhận fit, target/loss, format và runtime, không dùng pilot khẳng định F1 improvement.
- Giữ full joint four-label Gold objective. Kiểm soát Teacher IDs, Gold exposure, auxiliary count/type, seed và optimizer steps theo câu hỏi thí nghiệm. Cùng epochs chưa đủ để gọi comparison công bằng.
- Nếu không thể match đồng thời mọi yếu tố, nêu trade-off và confound còn lại. Control phải tách contribution được nhắm tới: Teacher supervision, thành phần hỗ trợ hoặc interaction của chúng, so với thêm updates/data replay. Không bắt mọi thí nghiệm đều phải đo Teacher contribution nếu câu hỏi là enhancement component khác.
- Theo dõi validation Macro-class/Macro-aspect F1, từng aspect/class, pair-exact, MISSING diagnostics hiện tại, runtime/VRAM; thêm evidence quality khi cơ chế cần. Định trước success/go-no-go trước test.
- Estimate chi phí mỗi candidate và tổng shortlist gồm controls/confirmation; dùng ranges/assumptions hoặc unknown + cách đo pilot khi thiếu log. Multi-seed confirmation nếu budget cho phép, không mở vô hạn thí nghiệm.
- Nếu enhancement không tăng F1, giải thích thí nghiệm vẫn kiểm chứng được điều gì và bước tối thiểu tiếp theo.


NGUYÊN TẮC CHUNG

- Mọi nhận xét quan trọng phải có dẫn chứng trực tiếp từ report, active code hoặc paper đã xác minh. Không dùng hyperlink/filename thay cho mô tả bằng chứng.
- Không invent exact settings, probabilities/confidence hoặc unique IDs khi metadata không cung cấp.
- Khi thiếu bằng chứng, ghi “chưa đủ dữ liệu để kết luận”, rồi nêu phép kiểm chứng tối thiểu.
- Không sử dụng lỗi test để chọn Teacher, lọc training data, mine hard samples hoặc tuning.
- Không tự động coi lọc thêm dữ liệu, tăng epochs/model size hay tăng context cap sẽ cải thiện F1.
- Có thể phản biện proposal hiện có nếu control không công bằng hoặc không phù hợp tài nguyên.
- Hướng hyperparameter tuning chỉ là phần phụ phục vụ implementation, không thay enhancement có cơ chế rõ. Phân biệt lợi ích prediction, efficiency, experimental validity và interpretability.

FORMAT TRẢ LỜI

A. Kết luận chính
5–8 điểm, mỗi điểm có dẫn chứng; ghi mức chắc chắn.

B. Những điểm cần sửa trong report
Số liệu/cách diễn giải/kết luận nào sai hoặc thiếu bằng chứng? Giải thích ngắn và chỉ nguồn cụ thể.

C. Phân tích kết quả và điểm yếu
Theo Teacher–Student–strategy/version, từng aspect/class, joint output, input/supervision/objective và chi phí.
Bảng: Vấn đề | Bằng chứng | Điều có thể kết luận | Cơ chế/giả thuyết cạnh tranh | Điều chưa biết | Check tối thiểu | Mức ảnh hưởng/ưu tiên.

D. Đánh giá nghiên cứu và enhancement
Bảng theo feasibility rồi DỄ → TRUNG BÌNH → KHÓ:
Enhancement/type | Paper/năm/venue và trạng thái verify | Cơ chế/thành phần thay đổi | Điểm yếu SUDO và evidence | Artifacts reuse/create | Training time/VRAM/stages | Code difficulty | Training difficulty | Feasibility/ưu tiên | Hạn chế.

Không bắt buộc phải có phương pháp ở mọi mức độ khó. Loại khỏi shortlist những phương pháp chưa verify hoặc không đáp ứng tài nguyên.
Nêu cả phương pháp không phù hợp và lý do nếu cần, để tránh đề xuất quá tài nguyên.

E. Kế hoạch thí nghiệm cụ thể
Theo thứ tự khả thi/độ khó, với mỗi enhancement được chọn: paper và adaptation cho SUDO, hypothesis có thể bác bỏ, implementation/pseudocode tối thiểu, objective, input–target example, matched control, các yếu tố giữ nguyên, artifact reuse/create, hyperparameters triển khai, pilot, budget, metrics và tiêu chí dừng. Nêu phần lấy từ paper và phần đề xuất cần kiểm chứng. Phân loại fix/enhancement hiện có/nhánh KD bổ sung/phương pháp hỗ trợ hoặc kết hợp; thể hiện rõ tích hợp hiện có hay chạy branch riêng.

F. Ưu tiên hành động
Chọn tối đa ba enhancement phù hợp với pipeline. Distillation và cải thiện Rationale/Label-First là trọng tâm ưu tiên, không phải điều kiện bắt buộc cho mọi mục shortlist. Các hướng KD khác và phương pháp hỗ trợ/adaptation/kết hợp được chọn nếu có lý do thuyết phục theo evidence, weakness thực tế, khả năng tích hợp, joint bốn targets và chi phí Kaggle. Không bắt buộc đủ nhóm, không ép novelty và không loại phương pháp chỉ vì không trực tiếp distill. Đề xuất lộ trình từ dễ đến khó và prerequisite. Nếu chỉ một hoặc hai enhancement đủ bằng chứng/khả thi, không cố điền đủ ba.
Đề xuất trình tự chạy nhỏ nhất để kiểm chứng và có kết quả có thể review.

ĐẦU RA: CHAT VÀ TÀI LIỆU

Trong chat: tóm tắt khoảng 8–12 bullets về findings có evidence, weaknesses ưu tiên, enhancement shortlist, feasibility Kaggle, blockers/unknowns và việc nên làm tiếp. Chat không thay cho phân tích chi tiết.

Tạo hai tài liệu Markdown:
1. SUDO_REVIEW_ANALYSIS.md: phần A–C ở trên, gồm kiểm tra report/code, phân tích đầy đủ kết quả, strengths/weaknesses, giả thuyết cạnh tranh, uncertainty, evidence thật và kết luận điều đã biết/chưa biết.
2. SUDO_ENHANCEMENT_PLAN.md: phần D–F, gồm bảng ranking, mechanism/adaptation, input–target/objective, tối đa ba experiment cards, controls/budget/pilot/go-no-go, hướng chưa nên làm và bibliography đầy đủ trạng thái verify/ablation liên quan.

Tài liệu phải tự chứa đủ lập luận/dẫn chứng để đọc; Run IDs/section names chỉ để xác định nguồn, không yêu cầu mở local hyperlink/dataset. External paper links được phép nhưng luôn mô tả evidence/ablation ngay trong nội dung. Không cần chép mọi bảng nếu không giúp lập luận.

Nếu giao diện hỗ trợ tạo downloadable files, cung cấp hai file trên. Nếu không, viết đầy đủ nội dung thành hai phần riêng trong chat với đúng tên để tôi lưu; không giả vờ đã tạo file/link. Prompt được dán riêng trong chat; không sửa reviewer package và không tự tạo ZIP. Nếu cần nhiều câu trả lời vì độ dài, đánh dấu phần đã hoàn thành/còn thiếu và tiếp tục, không âm thầm bỏ phân tích hoặc enhancement.

Phân tích kỹ, dùng tiếng Việt rõ ràng. Không chỉ chép lại các bảng kết quả hoặc nhắc lại đề xuất có sẵn. Không hứa chắc chắn cải thiện F1 khi chưa có thí nghiệm.
```

