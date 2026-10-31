# Kết luận từ các kết quả Student đã train

Ngày tổng hợp: 14/10/2026. Phạm vi: R01–R17 trong reviewer package cập nhật 13/10/2026. Tài liệu này là **file 1: nhận xét và điều rút ra từ kết quả đã chạy**. Không có thí nghiệm mới hoặc gain mới được tuyên bố.

## 1. Kết luận chính

1. **SAME là điểm yếu nhất quán của các cấu hình đã chạy:** pooled F1 của SAME thấp hơn cả R1 và R2 trong **17/17 runs**. Đây là observation từ confusion counts, chưa phải kết luận về nguyên nhân.
2. **Khó khăn lớn nằm ở ranh giới SAME–ưu tiên, không chủ yếu ở đảo chiều ưu tiên.** R17 có 258 lỗi SAME↔R1/R2, chiếm 69,0% của 374 aspect errors; chỉ 14 lỗi đảo R1↔R2.
3. **SAME không thiếu mẫu xét toàn bộ Gold pool:** train có 3.219 SAME, cao hơn R1=2.544 và R2=2.415; test có 438 SAME, cao hơn R1=326 và R2=298. Không có căn cứ quy lỗi cho việc SAME là lớp hiếm. Effective auxiliary exposure theo lớp vẫn cần audit riêng.
4. **R17 đạt pooled Macro-class F1 cao nhất quan sát được, nhưng không thắng mọi tiêu chí.** R09 có pair-exact cao nhất; R01 có pooled SAME F1 cao hơn R17 một chút. Tăng overall F1 không đồng nghĩa đã giải quyết SAME.
5. **Chưa chứng minh Student capacity là nguyên nhân chính.** Teacher size, Student size, strategy và version còn confounds; không có matched gold-only/replay control để quy phần gain riêng cho distillation.
6. **Evidence phải giữ được thông tin đánh giá và liên hệ so sánh.** Các sample train cho thấy evidence đôi khi giữ descriptor nhưng mất intensity, scope hoặc evidence một phía. Đây là cơ chế có thể gây nhầm SAME, chưa có semantic error rate toàn corpus.
7. **V3 cải thiện logical contract, không cải thiện kết quả đồng đều.** Presence validation đúng hơn chưa bảo đảm evidence đủ cho việc suy ưu tiên.
8. **Pipeline đã có normalization; chưa biết utility thực tế của auxiliary.** Không thể kết luận evidence dài tự động lấn át labels, hoặc hệ số 8:1 bằng tỷ lệ gradient 8:1.

## 2. Bằng chứng từ 17 runs

LF = Label-First; RAT = Rationale auxiliary. Các F1 là tỷ lệ [0,1]. Pooled Macro-class F1 là metric chính của report; khác với trung bình F1 của bốn aspects.

| Run | Version / Teacher→Student / strategy | Test Macro-class F1 | Pooled SAME F1 | Pair-exact |
|---|---|---:|---:|---:|
| R01 | V2 / 8B→0.6B / LF | 0.6839 | **0.6596** | 0.3512 |
| R02 | V2 / 8B→0.6B / RAT | 0.6509 | 0.6314 | 0.3171 |
| R03 | V2 / 8B→1.7B / LF | 0.6840 | 0.6216 | 0.3537 |
| R04 | V2 / 8B→1.7B / RAT | 0.6848 | 0.6435 | 0.3561 |
| R05 | V2 / 14B→0.6B / LF | 0.6663 | 0.6159 | 0.3317 |
| R06 | V2 / 14B→0.6B / RAT | 0.6536 | 0.6089 | 0.3195 |
| R07 | V2 / 14B→1.7B / LF | 0.6547 | 0.6146 | 0.3244 |
| R08 | V2 / 14B→1.7B / RAT | 0.6735 | 0.6196 | 0.3415 |
| R09 | V3 / 8B→0.6B / LF | 0.6683 | 0.6242 | **0.3732** |
| R10 | V3 / 8B→0.6B / RAT | 0.6406 | 0.6059 | 0.3049 |
| R11 | V3 / 8B→1.7B / LF | 0.6928 | 0.6439 | 0.3512 |
| R12 | V3 / 8B→1.7B / RAT | 0.6775 | 0.6190 | 0.3293 |
| R13 | V3 / 14B→0.6B / LF | 0.6645 | 0.6238 | 0.3268 |
| R14 | V3 / 14B→0.6B / RAT / 3 epochs | 0.6515 | 0.6170 | 0.3171 |
| R15 | V3 / 14B→0.6B / RAT / 5 epochs | 0.6588 | 0.6267 | 0.3098 |
| R16 | V3 / 14B→1.7B / LF | 0.6884 | 0.6409 | 0.3390 |
| R17 | V3 / 14B→1.7B / RAT | **0.7053** | 0.6571 | 0.3463 |

Nguồn: 02_STUDENT_RESULTS_ERRORS, §6–7 và TP/FP/FN cuối report; audit_results.json là phép tính độc lập từ các bảng. Headline và SAME F1 khớp confusion counts đến độ làm tròn. R01 SAME F1=0.659619, R17=0.657111; chênh nhỏ này chưa có paired uncertainty riêng để gọi là khác biệt ổn định.

**Điều rút ra:** cần theo dõi overall F1, SAME precision/recall và pair-exact đồng thời. “Model tốt nhất” phải đi kèm metric và điều kiện so sánh. Đây là tổng kết lịch sử, không dùng test ranking để chọn hyperparameters cho thí nghiệm tiếp theo.

## 3. SAME đang khó ở đâu?

### 3.1. Các lỗi không chỉ đi một chiều

Pooled confusion matrix của R17, cộng bốn aspect matrices. Hàng là Gold, cột là prediction.

| Gold / Pred | R1 | R2 | SAME | MISSING | Gold support |
|---|---:|---:|---:|---:|---:|
| R1 | 232 | 8 | 76 | 10 | 326 |
| R2 | 6 | 219 | 66 | 7 | 298 |
| SAME | 62 | 54 | 298 | 24 | 438 |
| MISSING | 16 | 16 | 29 | 517 | 578 |

Từ matrix:

- **142 direction→SAME:** 76 R1 và 66 R2 bị model làm phẳng thành không có ưu tiên rõ.
- **116 SAME→direction:** model suy ưu tiên trên 62+54 trường hợp Gold SAME.
- **24 SAME→MISSING**, và **29 MISSING→SAME:** ranh giới có đủ evidence để so sánh cũng gây lỗi.
- SAME TP=298, FP=171, FN=140; **precision=0.6354, recall=0.6804, F1=0.6571**.
- Model dự đoán 469 SAME so với 438 Gold SAME. Tổng đếm này có xu hướng dư SAME, nhưng đồng thời bỏ lỡ 140 Gold SAME. Không thể gọi đơn giản là chỉ underpredict SAME.

Nguồn: 02 §7.7; phép cộng và metric tính lại. 258 tie errors là 142+116; không phải chỉ số đếm tất cả lỗi có SAME vì còn crossing với MISSING.

**Điều rút ra:** tăng bias/weight cho SAME có thể giúp một phía nhưng làm hại phía khác. Không có bằng chứng để ưu tiên class weighting hay một threshold SAME riêng như giải pháp chính.

### 3.2. SAME không phải lớp hiếm trong Gold data

| Split | R1 | R2 | SAME | MISSING | Tổng aspect decisions |
|---|---:|---:|---:|---:|---:|
| Train | 2.544 | 2.415 | **3.219** | 5.102 | 13.280 |
| Validation | 322 | 343 | 410 | 605 | 1.680 |
| Test | 326 | 298 | **438** | 578 | 1.640 |

Nguồn: 01_DATA_TEACHER_IMPLEMENTATION, §3, cộng bốn aspects. Đây là Gold support, không phải số evidence Teacher được chấp nhận hoặc số auxiliary tokens thực sự học.

Imbalance vẫn có thể ảnh hưởng theo aspect hoặc accepted Teacher pool. Ví dụ palate có nhiều MISSING và ít non-M supervision. Nhưng cần kiểm tra exposure/coverage cụ thể trước khi quy lỗi SAME cho imbalance.

### 3.3. Khác nhau giữa các aspect

| Aspect | SAME precision | SAME recall | SAME F1 | Tie errors / tổng aspect errors |
|---|---:|---:|---:|---:|
| Appearance | 0.6124 | 0.7453 | 0.6723 | 74 / 81 |
| Aroma | 0.6842 | 0.7222 | 0.7027 | 46 / 84 |
| Palate | 0.5422 | 0.5921 | **0.5660** | 43 / 96 |
| Taste | 0.6713 | 0.6486 | 0.6598 | **95 / 113** |

Nguồn: R17 counts, 02 §7.7 và bảng TP/FP/FN cuối report.

- Appearance chủ yếu gặp ranh giới ưu tiên–SAME; MISSING gate tốt hơn ở test này.
- Palate có SAME F1 thấp nhất, nhưng lỗi MISSING crossing cũng lớn: 51/96. Không thể giải thích mọi lỗi palate bằng tie learning.
- Taste có nhiều tie errors nhất vì support lớn. SAME recall 96/148=0.6486; 49 Gold SAME→direction và 46 direction→SAME, gần cân hai chiều.
- Aroma vẫn có vấn đề aspect scope và presence bên cạnh equality/intensity.

Các khác biệt này dùng để đánh giá và chẩn đoán. Chúng không phải lý do hardcode trọng số hoặc luật riêng theo aspect.

## 4. Vì sao SAME khó? Tách giả thuyết khỏi sự thật đã đo

### 4.1. SAME cần suy quan hệ, không chỉ nhận ra sentiment

Theo prompt của pipeline, SAME yêu cầu hai review có evidence nhưng không có ưu tiên rõ. Hai câu cùng tích cực không tự dẫn tới SAME: mức độ, phạm vi, negation hoặc điểm đánh đổi có thể khác. Hai descriptor khác nhau cũng không tự chứng minh R1/R2.

**Giả thuyết:** Student học nhận diện sentiment/descriptor tốt hơn việc so mức đánh giá giữa hai văn bản. Matrix có rất ít reversals nhưng nhiều tie errors phù hợp với giả thuyết này; chưa chứng minh chính xác representation hoặc reasoning nào bị thiếu.

Ví dụ minh họa tự tạo, không phải Gold samples: “good” so với “exceptionally good” có thể gợi ưu tiên; “red” so với “amber” chỉ khác đặc tính, chưa xác lập ưu tiên. Cần đọc context và quy tắc annotation, không dùng từ khóa để gán nhãn.

### 4.2. SAME có thể chứa nhiều dạng “không có ưu tiên rõ”

Đối chiếu bổ sung với [SUDO preprint, arXiv:2601.13575](https://arxiv.org/pdf/2601.13575), §3.1: nhãn 0 được mô tả là “similar or non-comparable”; Null dùng khi một hoặc hai review thiếu aspect. Đây là mô tả công khai của dataset, không phải xác nhận từng row trong local CSV.

**Suy luận:** SAME có thể gom cả đánh giá tương đương và trường hợp evidence có mặt nhưng không thiết lập được thứ tự rõ. Nếu vậy, lớp này đa dạng hơn ý nghĩa hẹp “hai điểm số bằng nhau”. Chưa có subtype audit cho Gold SAME của split đang dùng nên chưa đo được mức đóng góp của khả năng này.

Không suy Gold labels từ rating columns. Notebook dùng comparison labels có sẵn. Có rating trong dataset không có nghĩa SAME được tạo bằng phép kiểm rating equality.

### 4.3. Evidence có thể làm mất chính tín hiệu phân biệt SAME và direction

Các sample train đã có trong package:

| Sample | Observation | Điều có thể ảnh hưởng |
|---|---|---|
| ID 13, taste, Gold R2 | Review 1 có “decent flavor”; Review 2 có “Easily the most complex flavor I've tasted in a beer”. Evidence 8B thiên về danh sách spicy/nutty/fruity phía 2. | Có thể mất intensity giúp nhận ra ưu tiên phía 2 |
| ID 7, V3-14B low, aroma SAME | “very enjoyable” được giữ phía 1 nhưng bỏ phía 2 | Có thể tạo bất đối xứng trong auxiliary signal cho nhãn SAME |
| ID 11, V2-14B, appearance SAME | Evidence phía 2 là NONE dù review có “Manly head” | Presence conflict làm auxiliary target không hỗ trợ Gold SAME nhất quán |

Nguồn: 01 samples đầy đủ và SUDO_REVIEW_ANALYSIS §C4. Đây là lỗi/giới hạn quan sát ở sample, **không phải semantic error rate toàn pool** và không chứng minh một Teacher kém hơn tổng thể.

V3 kiểm tra presence/grounding giúp tránh một số mâu thuẫn logic. Nó chưa đo việc evidence giữ modifier, đúng scope và đủ thông tin để phân biệt SAME–direction.

### 4.4. Auxiliary task có thể chưa hỗ trợ main task đủ mạnh

Rationale học evidence ở task riêng và labels ở main task. Label-First đặt evidence sau Gold label prefix; dưới causal attention, evidence đó không được dùng để tính các label tokens đứng trước trong cùng forward. Transfer vẫn có thể xảy ra qua shared parameters và gradients.

**Giả thuyết:** việc bắt Student tái tạo Teacher evidence không tự buộc Student dùng evidence để suy quan hệ ưu tiên. Đây là lý do cần đo auxiliary utility và main-task gain; chưa có ablation đủ để xác lập task decoupling là nguyên nhân của SAME errors.

### 4.5. Độ khó annotation có tồn tại, nhưng chưa thể gọi Gold SAME bị noise

SUDO preprint báo agreement 0.97 ở sentence–aspect và 0.85 ở review–comparative (§3.1). Các số này cho bối cảnh về việc so sánh ý kiến khó hơn aspect mention; paper không cung cấp trong phần đã đối chiếu một SAME-specific noise rate cho split này.

Không biến disagreement thành tỷ lệ nhãn sai, không relabel Gold từ trực giác đọc một sample. Cần guideline đầy đủ và đánh giá độc lập nếu muốn kết luận annotation ambiguity tác động bao nhiêu.

**Kết luận về SAME:** hiện có bằng chứng mạnh về nơi model sai, nhưng chưa xác lập nguyên nhân. Giả thuyết đáng ưu tiên là boundary learning, comparative sufficiency của evidence và auxiliary–main coupling. “Student quá nhỏ”, “SAME quá ít”, “Teacher lớn làm hại” chưa được chứng minh.

## 5. Teacher, Student, strategy và version: điều học được

| Câu hỏi | Observation từ runs | Kết luận được phép |
|---|---|---|
| Teacher 14B có luôn hơn 8B? | Headline thấp hơn ở 4/4 LF comparisons, cao hơn ở 3/4 RAT; accepted pools khác | Không có thứ tự Teacher size nhất quán; chưa biết causal size effect |
| Student 1.7B có luôn hơn 0.6B? | V2/8B LF R01=0.683906 và R03=0.684029 gần nhau; nhiều V3 comparisons favor 1.7B | 0.6B có cấu hình cạnh tranh, chưa chứng minh equivalence hoặc capacity ceiling |
| LF có tốt hơn RAT? | 0.6B thường favor LF; R17 RAT hơn R16 LF ở V3/14B/1.7B | Hiệu quả phụ thuộc setting; Gold exposure, epochs, prompts và loss khác |
| V3 có tốt hơn V2? | Một số cấu hình tăng, một số giảm; presence contract rõ hơn | Logical validation tốt hơn không bảo đảm downstream F1 tăng |
| Overall F1 tăng thì SAME tốt hơn? | R17 overall cao nhất; R01 SAME cao hơn một chút | Phải đo SAME riêng, không suy từ overall metric |
| Pair-exact phản ánh cùng điều với pooled F1? | R09 pair-exact 153/410; R17 142/410, dù R17 ít aspect errors hơn | Hai metric ghi nhận cấu trúc lỗi khác nhau |

Common Teacher IDs chỉ 1.121 ở V2 và 932 ở V3. Khác pool/priority, epoch budgets và đôi lúc caps/microbatch khiến comparisons chưa cô lập một biến. Confidence intervals không loại bỏ những confounds này.

Nguồn: 01 §4; 02 §6–10; 03 findings và SUDO_REVIEW_ANALYSIS §C2. Không dùng historical V0/V1 như matched gold-only control cho R01–R17.

## 6. Joint prediction và evaluator

R17 có 142/410 pairs đúng đủ bốn labels, 181 pairs sai một aspect, 87 pairs sai ít nhất hai. Trong 268 non-perfect pairs, 67,5% chỉ sai một aspect. Không có lý do tự động đặt hard mining threshold ở ≥2 lỗi.

R09 có 153 perfect pairs nhưng 402 aspect errors; R17 có 142 perfect pairs và 374 aspect errors. Lỗi có thể tập trung khác nhau giữa pairs. Pair-exact cao hơn chưa chứng minh model học dependency tốt hơn.

Metric chính pool aspects trước khi tính Macro-class F1 trên R1/R2/SAME; MISSING đúng không tạo TP cho metric đó. Vì taste có nhiều non-M support hơn palate, headline không cân bốn aspects như nhau. Cần giữ semantics evaluator và báo per-aspect diagnostics khi đọc kết quả.

Test pairs chia sẻ reviewer/review text. Reviewer-cluster uncertainty phù hợp hơn chỉ bootstrap từng pair; package chưa có raw predictions để review tái tính paired uncertainty hoặc phân tích sample overlap giữa models.

## 7. Implementation và giới hạn bằng chứng

**Điểm mạnh đã xác minh:** số học từ confusion counts nhất quán; có split theo reviewer được report; structured joint targets; Student QLoRA đã chạy trên cấu hình 2 T4; có per-example loss normalization; V3 presence validation chặt hơn.

**Prerequisites cho lần chạy tiếp theo:** cache key LF cần chứa token-loss weights; wire seed/data_seed vào TrainingArguments; log token groups độc lập với giá trị weights; resume path phải được truyền nếu muốn resume. Các vấn đề active code này chưa chứng minh historical F1 sai.

Không có căn cứ ưu tiên tăng context: prompt audit hiện tại không vượt cap 1536 cho label prompts đã kiểm; code báo lỗi khi vượt cap thay vì silent truncation. Audit này không bao phủ mọi historical/auxiliary prompt.

Teacher text JSONL và generation_nll không chứa Teacher posterior nhãn hay full logits. Soft KD cần scoring riêng dưới prompt/prefix phù hợp; không diễn giải likelihood của evidence sinh khi biết Gold thành p(label | input).

Không có raw CSV, toàn bộ Teacher JSONL, raw predictions, checkpoints hoặc đủ historical source/settings trong reviewer package. Review xác minh bảng và code snapshot, không reproduce training hoặc kiểm tất cả Teacher outputs. Không có matched control để định lượng gain riêng của distillation.

## 8. Điều nên giữ làm kết luận nghiên cứu

- **Đã xác minh:** SAME F1 thấp nhất trong 17/17 runs; ở R17, 69,0% aspect errors là SAME↔direction. Đây là bottleneck định lượng rõ nhất cho việc suy ưu tiên.
- **Đã xác minh:** Teacher size, Student size và strategy không có thứ tự thắng nhất quán ở mọi metric/setting; evidence logical validity và task quality là hai khái niệm khác nhau.
- **Có bằng chứng định tính:** một số Teacher evidence mất intensity/scope/presence nên không đủ comparative information. Chưa có rate toàn pool.
- **Giả thuyết cần kiểm chứng:** Student có thể học descriptor imitation tốt hơn relational decision; auxiliary có thể chưa transfer đủ sang main task; độ khó target có thể chưa phù hợp năng lực Student.
- **Chưa thể kết luận:** Student capacity là thủ phạm chính; SAME bị thiếu mẫu; Gold labels sai; Teacher14B kém; distillation chắc chắn giúp hoặc chắc chắn gây hại.

Đánh giá improvement tiếp theo cần đồng thời kiểm tra SAME precision/recall, lỗi hai chiều SAME↔direction, main pooled F1 và pair-exact. Thành công là tăng chất lượng dự đoán trên held-out input, không chỉ giảm evidence NLL hoặc tăng số prediction SAME.

## 9. Nguồn và phạm vi đối chiếu

**Nguồn kết quả:** reviewer package gốc: 01_DATA_TEACHER_IMPLEMENTATION.md, 02_STUDENT_RESULTS_ERRORS.md, 03_FINDINGS_AND_EXPERIMENTS.md, 04_TASK_DATASET_NOTEBOOKS.md; SUDO_REVIEW_ANALYSIS.md và phép tính audit_results.json. Các count mới trong tài liệu này là tổng của bảng gốc, không phải predictions mới.

**Nguồn công khai bổ sung:** [Nguyen và cộng sự, Comparing Without Saying: A Dataset and Benchmark for Implicit Comparative Opinion Mining from Same-User Reviews, arXiv:2601.13575, 2026](https://arxiv.org/pdf/2601.13575), §3.1. Dùng để làm rõ mô tả label 0/Null và reported agreement; không dùng benchmark hoặc rating columns của paper để thay kết quả/Gold labels local. Venue chính thức không được suy từ template trên preprint.

Danh sách phương pháp enhance và xếp hạng đang được trình bày riêng trong chat để người dùng kiểm tra trước khi tạo file 2.
