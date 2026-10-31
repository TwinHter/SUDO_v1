# SUDO_REVIEW_ANALYSIS — Review độc lập kết quả và implementation

Ngày review: **14/10/2026**. Tài liệu này chứa phần **A–C**. Phạm vi: năm report 00–04 và active code của sáu notebook trong reviewer package ngày 13/10/2026. Không sửa notebook/dataset, không chạy Teacher generation hoặc Student training. Shortlist tối đa **năm** enhancement và phần D–F nằm trong SUDO_ENHANCEMENT_PLAN.md.

## Phạm vi xác minh

- Đã đọc năm report: 00_REVIEW_CONTEXT, 01_DATA_TEACHER_IMPLEMENTATION, 02_STUDENT_RESULTS_ERRORS, 03_FINDINGS_AND_EXPERIMENTS và 04_TASK_DATASET_NOTEBOOKS.
- Đã tính lại headline metrics từ **68 confusion matrices**, kiểm tra **204 dòng TP/FP/FN/TN và P/R/F1**, đối chiếu histogram số aspect sai trên mỗi pair. Không thấy sai lệch vượt độ làm tròn.
- Đã inspect hàm đang được driver gọi trong sáu notebook; phân biệt chúng với helper không dùng, title và comment.
- Raw CSV, toàn bộ Teacher JSONL, raw predictions, checkpoints và đầy đủ recovery/export code **không có trong package**. Audit split/hash và bootstrap là kết quả tác giả cung cấp; review này không tái chạy chúng và không reproduce training.
- Snapshot notebook hiện tại không chứng minh mọi historical run dùng cùng source/settings. Không điền settings thiếu bằng default hiện tại.
- Mức chắc chắn: **cao** cho phép tính và behavior code trực tiếp; **vừa** cho observation từ report có confounds; **chưa đủ dữ liệu** cho nguyên nhân hoặc khả năng enhancement tăng F1.

Run ID, sample ID, section và tên hàm là định danh nguồn. Mọi lập luận quan trọng được mô tả ngay trong tài liệu; không cần mở dataset/checkpoint bên ngoài.

## A. Kết luận chính

1. **Số học nhất quán, nhưng gain riêng của distillation chưa được chứng minh.** R01–R17 khớp confusion counts và histogram. Chưa có matched gold-only/replay control cùng Student, Gold exposure, IDs và optimizer steps. V0/V1 chỉ là lịch sử. **Chắc chắn: cao về số học; chưa đủ dữ liệu về nhân quả.** Nguồn: 02 §6, §7.6–7.7 và hai bảng counts cuối report; 03 §8.3, §14.1.

2. **Teacher 14B không thấp hơn 8B trên toàn pipeline.** Headline F1 thấp hơn ở 4/4 Label-First comparisons, nhưng cao hơn ở 3/4 Rationale. R17, V3/14B→1.7B Rationale, đạt F1 cao nhất: **0,705329**. Pool V2 chỉ có 1.121 IDs chung; V3 chỉ 932; còn khác coverage, priority và đôi khi epochs/caps. **Chắc chắn: cao về observation; chưa xác định Teacher-size effect.** Nguồn: 01 §4.3; 02 §6; 03 §8.1.

3. **0.6B Label-First V2/8B là ứng viên tiết kiệm, không phải model tốt nhất hoặc đã chứng minh tương đương 1.7B.** R01=0,683906, R03=0,684029, R04=0,684801. R01−R03 chỉ −0,0123 điểm phần trăm; cluster CI do report cung cấp [−2,13; +2,34]. Validation R01=0,6546 thấp hơn R03=0,6949. SAME tốt hơn bù cho R1 thấp hơn. **Chắc chắn: cao cho near-tie; vừa cho efficiency cấu hình đã chạy.** Nguồn: 02 §6, §7.5, §10; 03 §9.

4. **Nhóm lỗi lớn nhất là SAME↔R1/R2, sau đó là MISSING; reversal chỉ chiếm phần nhỏ.** R17 có 374 aspect errors: **258 (69,0%)** nhầm SAME với direction; **102 (27,3%)** crossing MISSING; **14 (3,7%)** đảo R1↔R2. Palate có 51 crossing-M errors trong 96 lỗi; taste có 95 tie errors trong 113 lỗi. **Chắc chắn: cao.** Các ví dụ reversal trong 02 §11 được chọn có chủ đích, không phải mẫu để ước lượng prevalence.

5. **V3 sửa presence contract, nhưng chưa bảo đảm evidence đúng nghĩa.** V2-8B/14B có 582/451 aspect decisions NONE/gold không nhất quán; V3 không còn hai dạng đó trong audit. ID 2089 vẫn tách palate thành “nice ; heavy feel ; 9.5% alcohol”; ID 7 có taste NONE/NONE dù phía Review 1 chứa flavor information. Cũng có signal hữu ích: ID 2089 taste “complex” đối lập “bland/lacking in subtlety”. **Chắc chắn: cao cho logical fix; vừa cho định tính; chưa có semantic error rate toàn corpus.** Nguồn: 01 §4, các sample đầy đủ cuối report; 04 §4.

6. **Evidence dài không tự động lấn át labels.** Rationale chuẩn hóa CE theo từng example. Label-First dùng weighted CE chia tổng weights của từng example. Với weights 8:1, label coefficient là 8 L/(8 L+E), không phải gradient share. LF combined có thêm đầy đủ Gold label targets; evidence đứng sau gold prefix nên không được causal attention dùng để tính những labels đứng trước. **Chắc chắn: cao về code; chưa biết semantic/gradient contribution.** Nguồn: PerExampleMeanTrainer, LabelFirstWeightedTrainer, build_label_first_examples; 04 §5–6.

7. **Có rủi ro implementation cần xử lý trước ablation mới; chưa có bằng chứng historical F1 sai.** LF cache key bỏ token-loss weights; TrainingArguments không nhận SEED; debug nhóm tokens bằng giá trị weight nên control 1:1 có thể báo nhầm; trainer.train() chưa nhận resume path. **Chắc chắn: cao về active code.** Đây là prerequisite cho thí nghiệm tiếp theo, không phải chứng minh R01–R17 bị corruption.

8. **Nên reuse artifacts và ưu tiên chất lượng/liên kết auxiliary; KD phân phối nhãn cần no-gold scoring riêng.** Teacher text JSONL và generation_nll không chứa posterior labels. Không được gọi scores của gold-conditioned evidence là p(labels|reviews). Student hiện tại đã fit từng T4; các enhancement offline có thể tránh load Teacher đồng thời Student. **Chắc chắn: cao về artifact/code; vừa về feasibility; chưa có gain được kiểm chứng.**

## B. Những điểm cần sửa hoặc làm rõ trong report

Report 03 đã tự bác bỏ nhiều kết luận mạnh. Không nên gán cho tác giả những khẳng định mà report đã phủ định.

| Nội dung | Correct i on / bổ sung cần thiết | Bằng chứng cụ thể |
|---|---|---|
| “So sánh có kiểm soát ở mức kết quả” | Nên gọi là comparisons ghép theo tên cấu hình. CI xử lý sampling uncertainty, không loại confounds. | 03 §8; common IDs 1.121/932; total examples 4.743/4.592; khác caps/microbatch. |
| V3 Rationale 14B−8B ở 0.6B = +1,81 điểm | Đúng khi dùng R15−R10, nhưng là 5 vs 3 epochs. Thêm R14−R10=+1,09 điểm cho cùng nominal 3 epochs; vẫn chưa matched pool/caps. | 02 §6, §10; R10 input/train cap 1792/2048, R14 1536/1792. |
| Đề xuất đổi SEED thành 43/44 | Cần wire seed/data_seed vào TrainingArguments trước. Metadata seed 42 không xác nhận mọi RNG/data-order source. | Bốn Student train_run bỏ hai args này. Transformers v 4.56.2 có default seed 42 và Trainer reseed theo args. |
| “Loss label/evidence tách rõ” | Rationale đã normalize riêng từng example. Enhancement mới phải mô tả explicit task coefficient, LF section normalization hoặc gradient diagnostics; không nó i normalization chưa có. | PerExampleMeanTrainer và LabelFirstWeightedTrainer. |
| “Evidence ngắn hơn” | Phải nhắm context/scope và relevance, không cắt ngắn mù hoặc coi median 95 là quá dài. | ID 2089 có useful heavy feel nhưng mất scope “nice”/alcohol; toàn bộ audited label prompts fit 1536. |
| Unique-first sampling | LF V2 cần sửa; LF V3 và Rationale V3 đã có active unique high→low. Không gọi behavior đó là enhancement mới ở V3. | select_combined_examples được build_label_first_examples gọi. |
| V3 đã giải quyết chất lượng evidence | Chỉ kết luận deterministic presence/grounding theo contract tốt hơn. Semantic relevance, side-level absence và comparative sufficiency chưa được đo toàn corpus. | V3 logical inconsistencies=0, nhưng ID 7/2089 còn vấn đề nội dung. |
| Invalid=0 | Chỉ xác nhận saved line parse được. Không chứng minh full raw output/EOS, không có extra evidence hoặc label–evidence agreement. | LF splitlines()[0]; parser không strict full match; raw generation chưa lưu đầy đủ. |
| Chạy nhiều seed cho hai historical winners ngay | Đây là experiment tốn đáng kể; trước hết sửa provenance/seed/cache và chốt comparison question. Không để “stability only” thay thế enhancement có cơ chế học. | Hai extra seeds cho R01/R17 theo runtime cũ ≈27,12 wall-hours, ≈54,24 allocated GPU-hours trên 2 T4. |
| “Capacity gap giải thích 14B” | Chỉ là hypothesis; cần common-ID evidence comparison và chất lượng supervision. Không suy causal capacity gap từ point estimates. | LF/Rationale đổi chiều; 14B có palate/aroma exceptions; populations khác. |
| Tăng context hoặc mine hard≥2 | Context thiếu chưa được chứng minh; ≥2 không mặc nhiên là threshold phù hợp. Không dùng test IDs để mine. | Prompt audit max 1401; R17 có 181 one-error pairs và 87 multi-error pairs. |
| V3 low có 110 chunk noncontiguous | Phân biệt 110 low records với audit 110 chunks noncontiguous. Không suy chúng là 110 semantic errors hoặc gây giảm F1. | 01 §4.1 và pool metadata; low policy cho phép token-grounded noncontiguous. |

Official seed reference: [TrainingArguments v 4.56.2](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/training_args.py), [Trainer v 4.56.2](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/Trainer.py). Behavior ở version cụ thể đã đối chiếu; exact installed historical version vẫn cần log.

## C. Phân tích kết quả và điểm yếu

### C1. Dataset, input và evaluation

| Split | Pairs / reviewers | Appearance non-M | Aroma non-M | Palate non-M | Taste non-M |
|---|---:|---:|---:|---:|---:|
| Train | 3.320 /332 | 2.217 (66,8%) | 1.912 (57,6%) | 1.166 (35,1%) | 2.883 (86,8%) |
| Validation | 420 /42 | 277 (66,0%) | 255 (60,7%) | 178 (42,4%) | 365 (86,9%) |
| Test | 410 /41 | 269 (65,6%) | 237 (57,8%) | 181 (44,1%) | 375 (91,5%) |

Nguồn: 01 §3; 04 §2.4. Palate non-M ít hơn ở train so với validation/test; taste test ít M hơn train/validation. Đây là distribution shift quan sát được, chưa phải nguyên nhân của một run thua.

Test có gold R1/R2/SAME/MISSING tổng **326/298/438/578**. Trong 1.062 non-M decisions, taste chiếm 35,3%, palate 17,0%. Headline Macro-class pool cả bốn aspects trước khi lấy trung bình ba class; **không cân mỗi aspect như nhau**. Macro-aspect là diagnostic bổ sung, không thay metric chính.

Giữ semantics:

- Gold non-M→class khác tạo FN gold và FP predicted; non-M→M tạo FN.
- Gold M→non-M tạo FP; M→M không tạo TP/FP/FN chính.
- Main accuracy = correct non-M / gold non-M, bằng micro recall.
- All-label accuracy và pair-exact tính cả MISSING; pair-exact yêu cầu đúng đủ bốn labels.

Report ghi không có overlap reviewer, exact/normalized reviews hoặc unordered pairs giữa splits. Đây là điểm mạnh; package không có CSV để review tái kiểm tra và chưa có semantic near-duplicate audit. Mỗi test reviewer có 5 reviews tạo 10 pairs, nên 410 pairs chia sẻ text/person. Reviewer-cluster bootstrap hợp lý hơn pair-only;41 clusters vẫn hạn chế.

Không suy gold từ rating columns: notebook lấy bốn comparison labels trực tiếp, không dùng aspect ratings để tạo gold. Train exact-text distinct count 1.661 cũng không được sửa thành 1.660 chỉ từ 332 × 5.

Review length theo whitespace: train hai-review median 165/p 95376/max 729 words; test 194/350/491. Prompt audit dùng tokenizer/chat template checkpoint 0.6B hiện tại, enable_thinking=False: LF V3 train max 1401, LF V2 max 1316, Rationale label max 1287; không vượt 1536. Code ra is e khi input hoặc input+target vượt cap, không silent truncate. Audit này không bao phủ mọi historical/auxiliary prompt. Không có căn cứ ưu tiên tăng context.

### C2. Ma trận observation và comparisons

LF = Label-First; RAT = Rationale evidence-only auxiliary. F1 là tỷ lệ [0,1]; delta “điểm” là điểm phần trăm.

| Run | V / Teacher→Student / strategy | Val best | Test Macro-class | Appearance | Aroma | Palate | Taste | Pair-exact |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| R01 | V2 /8→0.6 /LF | .6546 | .6839 | .7082 | .7227 | .5992 | .6822 | .3512 |
| R02 | V2 /8→0.6 /RAT | .6700 | .6509 | .6531 | .7034 | .6207 | .6306 | .3171 |
| R03 | V2 /8→1.7 /LF | .6949 | .6840 | .7205 | .7197 | .5953 | .6749 | .3537 |
| R04 | V2 /8→1.7 /RAT | .6822 | .6848 | .7137 | .7153 | .6124 | .6786 | .3561 |
| R05 | V2 /14→0.6 /LF | .6525 | .6663 | .6704 | .7092 | .6397 | .6462 | .3317 |
| R06 | V2 /14→0.6 /RAT | .6666 | .6536 | .6490 | .7165 | .5731 | .6552 | .3195 |
| R07 | V2 /14→1.7 /LF | .6659 | .6547 | .6790 | .6960 | .5697 | .6514 | .3244 |
| R08 | V2 /14→1.7 /RAT | .6901 | .6735 | .6748 | .6867 | .6211 | .6865 | .3415 |
| R09 | V3 /8→0.6 /LF | .6528 | .6683 | .7123 | .7223 | .5618 | .6520 | .3732 |
| R10 | V3 /8→0.6 /RAT | .6434 | .6406 | .6523 | .7287 | .5981 | .5986 | .3049 |
| R11 | V3 /8→1.7 /LF | .6800 | .6928 | .7133 | .7319 | .6229 | .6849 | .3512 |
| R12 | V3 /8→1.7 /RAT | .6903 | .6775 | .6930 | .7138 | .6441 | .6572 | .3293 |
| R13 | V3 /14→0.6 /LF | .6580 | .6645 | .6592 | .7429 | .6288 | .6351 | .3268 |
| R14 | V3 /14→0.6 /RAT | .6414 | .6515 | .6650 | .7065 | .6049 | .6306 | .3171 |
| R15 | V3 /14→0.6 /RAT | .6649 | .6588 | .6875 | .7049 | .6161 | .6282 | .3098 |
| R16 | V3 /14→1.7 /LF | .6801 | .6884 | .7209 | .7231 | .6279 | .6726 | .3390 |
| R17 | V3 /14→1.7 /RAT | .6808 | .7053 | .7165 | .7290 | .6312 | .7197 | .3463 |

Nguồn: 02 §6–7.4. Macro-aspect tính lại: R01=.678070; R03=.677599; R09=.662123; R11=.688269; R17=.699118. Không tráo hai loại macro khi ranking.

**Teacher size:** LF 14B−8B headline ở V2/0.6, V2/1.7, V3/0.6, V3/1.7 lần lượt −1,76/−2,94/−0,37/−0,44 điểm. Nhưng LF 14B palate tốt hơn 8B ở V2/0.6 (.6397>.5992), V3/0.6 (.6288>.5618), V3/1.7 (.6279>.6229); aroma V3/0.6 và appearance V3/1.7 cũng tốt hơn. “Thấp hơn ở mọi aspect” sai.

RAT 14B−8B lần lượt +0,27/−1,13/+1,81/+2,79 điểm, với V3/0.6 dùng R15 vs R10 khác epochs. R17 hơn R12 ở appearance/aroma/taste nhưng palate .6312<.6441. Không có monotonic Teacher ranking.

Cluster CI trong 03: V2 LF 1.7 delta−2,94 điểm [−5,16;−0,65] không chứa 0, nhưng còn confounds/multiple comparisons. R17−R12 pair-CI[+0,37;+5,34] khác cluster-CI[−0,07;+6,02]; không chọn CI thuận lợi để tuyên bố ổn định. Review không tái tính CI vì thiếu paired raw predictions.

**Student size:** R01−R03 near-tie, nhưng pooled R1 F1 .7049 vs .7461; R2 .6872 vs .6844; SAME .6596 vs .6216. R03 có 80 C→M so với 33 ở R01, nhưng ít M→C38 vs 50 và reversal 12 vs 19. Validation, class trade-off và 5 vs 3 epochs không hỗ trợ “cùng reasoning/generalization”. V3/8B LF 1.7 hơn 0.6 khoảng 2,45 điểm; V3/14B RAT 1.7 hơn 0.6 khoảng 4,66 điểm, vẫn khác epoch budget.

**Strategy:** LF−RAT V2/0.6/8B +3,30 điểm, cluster-CI[+0,20;+6,32]; V3/0.6/8B +2,76, CI[+0,02;+5,49], nhưng V3 có 5 vs 3 epochs, khác caps/microbatch. V2/1.7/8B gần hòa −0,08; V3/1.7/14B LF thấp hơn RAT 1,70. LF/RAT khác Gold exposure, prompt và loss, không chỉ thứ tự rationale.

**Version:** LF 8B/0.6 R01→R09 Macro−1,56 điểm nhưng pair-exact+2,20; LF 8B/1.7 R03→R11 Macro+0,88, pair−0,25. LF 14B/0.6 Macro−0,17; LF 14B/1.7 +3,37. RAT 8B/0.6 −1,02; RAT 8B/1.7 −0,73; RAT 14B/1.7 +3,18; RAT 14B/0.6 R06→R15 +0,52. V3 không cải thiện đồng đều. Presence fix, prompt, multi-span, import revalidation, priority, IDs và sampling chưa được tách ablation.

### C3. Aspect/class và joint output

Các loại lỗi dưới không chồng lặp: tie=SAME↔R1/R2; reversal=R1↔R2; M-crossing=MISSING↔non-MISSING.

| Aspect | R17 class F1 R1 /R2 /SAME | Tie / reversal /M-crossing | Tổng lỗi | Ưu tiên |
|---|---|---:|---:|---|
| Appearance | .7451 /.7320 /.6723 | 74 /2 /5 | 81 | Comparative equality/intensity; missing gate khá tốt ở test này. |
| Aroma | .7067 /.7778 /.7027 | 46 /4 /34 | 84 | Vừa tie vừa absence/aspect scope. |
| Palate | .6731 /.6545 /.5660 | 43 /2 /51 | 96 | Side absence và mouthfeel relevance; ít useful non-M supervision. |
| Taste | .7404 /.7589 /.6598 | 95 /6 /12 | 113 | Giữ evaluative context; tác động lớn lên pooled F1. |
| Tổng | .7227 /.7361 /.6571 | 258 /14 /102 | 374 | SAME và MISSING chiếm 96,3% lỗi. |

Nguồn: 02 matrices §7.7; phép cộng độc lập.

**Appearance:** R17 gold-direction→SAME=48; SAME→direction=26; chỉ 2 reversals. Gold M 141 có 137 dự đoán đúng. SAME khó hơn không chứng minh imbalance gây lỗi; descriptive color/head không tự biểu đạt subjective preference.

**Aroma:** R17 M→C=20/173=11,6%; C→M=14/237=5,9%. Hoppy/fruity xuất hiện ở nhiều aspects; cần smell/nose scope. R13 aroma .7429 cao nhất dù headline thấp hơnR 09, nên enhancement phải giữ per-aspect guardrails.

**Palate:** R17 M→C=31/229=13,5%; C→M=20/181=11,0%. Trong 76 gold SAME,45 đúng,20→direction,11→M. Accepted V3 Teacher palate M 70,6%/75,3% cao hơn train 64,9%: supervision useful non-M tương đối khan hiếm. Chưa biết nguyên nhân là generation, rejection hay selection vì thiếu denominators theo class.

**Taste:** R17 direction→SAME=46; SAME→direction=49;6 reversals;12 M-crossing. SAME recall 96/148=.6486. Taste 113 lỗi nhiều hơn palate 96 dù F1 tốt hơn do support lớn. ID 13 minh họa “decent flavor” vs “most complex flavor” chứa evaluative intensity mà descriptor list có thể bỏ.

**Joint:** R17 đúng 142/410; sai 1=181; sai≥2=87. R09 đúng 153, sai 1=142, sai≥2=115. R09 hơn 11 perfect pairs nhưng tổng 402 aspect errors cao hơn 374 củaR 17. Lỗi có thể tập trung vào ít pairs; pair-exact cao hơn không chứng minh joint dependency learning tốt hơn.

Trong 268 non-perfect R17 pairs,181 (67,5%) chỉ sai 1 aspect. Vì vậy hard threshold≥2 không tự có ưu tiên cao nhất. Các aggregate matrices/histograms không cho biết pair overlap giữa models, không đủ dựng McNemar, or acl e ensemble hoặc attribution. Không nhân bốn aspect accuracies để ước pair-exact.

Test indices 308/27/167/199 trong 02 §11 được chọn để minh họa reversal. Ví dụ palate 167 có goldR 2 dù text “Very smooth” ở Review 1; không được relabel gold từ lexical intuition. Thiếu annotation guidelines/inter-annotator agreement để kết luận nhãn sai. Các IDs test tuyệt đối không được dùng chọn Teacher, lọc train hoặc mine hard samples.

### C4. Teacher supervision: contract và nội dung

| Pool | Accepted /coverage | Priority theo metadata | Evidence tokens median/p 95/max | Common IDs |
|---|---:|---|---:|---:|
| V2-8B | 2.563 /77,2% | Không cùng hệ high/low V3 | 77/97/121 | 1.121 |
| V2-14B | 1.272 /38,3% | 237 high+1.035 low, policy V2 | 79/112/152 | 1.121 |
| V3-8B | 1.683 /50,7% | 1.683 high | 95/134/168 | 932 |
| V3-14B | 1.423 /42,9% | 1.313 high+110 low | 95/133/173 | 932 |

Nguồn 01 §4. Tokens ở đây là four-line evidence+EOS, không gồm LF labels/marker. Side-word median 3/5 ởV 2,6/6 ởV 3. Dài hơn có thể thêm context hoặc noise; chưa biết net effect.

V2-8B có 471 non-M aspects chứa NONE +111 M không NONE =582/10.252=5,68% aspect decisions. V2-14B tương ứng 406+45=451/5.088=8,86%. Đây là **logical inconsistency rate**, không phải semantic error rate. V2 Teacher 14B pool có 52,7% MISSING vs 41,5% ở 8B; V3 tương ứng 43,7%/43,3%. Accepted pool phân phối khác, chưa chứng minh Teacher generation thiên lệch khi chưa tách rejection/selection.

**Grounding:** strict kiểm contiguous normalized token sequence sau NFKC/case/punctuation normalization; không nhất thiết byte-for-byte sub string. V3 low cho phép words thuộc source theo token membership, không liên tục. Nó không tự là hallucination, cũng không bảo đảm order, multiplicity, negation/scope hoặc đúng aspect.

**Presence:** V2 chặn NONE/NONE cho non-M nhưng một NONE vẫn qua; goldM có thể hai phía non-NONE. V3 yêu cầu non-M hai phía có evidence, M ít nhất một NONE. Validator không xác minh phía NONE thực sự không có evidence. Gold-conditioned selection có thể encode absence quyết định bởi gold hơn là đọc độc lập mỗi review.

**Prompt/validator/retry:** prompt yêu cầu aspect-specific/source-grounded; deterministic validator không đánh giá nghĩa/sentiment/comparative sufficiency. Retry đưa feedback format/grounding/limit/presence, chưa có semantic audit. Greedy retry với feedback giống nhau có nguy cơ lặp; không có trace để đo prevalence/yield. Teacher full driver có few-shot messages ngoài system/user, cần hash cả template/example. Strict generation và recovery/export tạo low records là các bước riêng; package không chứa đủ recovery path để audit end-to-end.

| Sample thật, train | Evidence /context | Kết luận giới hạn ở sample |
|---|---|---|
| ID 13, V2; tasteR 2 | Review 1 “decent flavor”; Review 2 “Easily the most complex flavor I've tasted in a beer”. 8B: decent flavor vs spicy/nutty/fruity list;14B: NONE vs most-complex phrase. | 8B giữ hai phía nhưng bỏ strongest intensity phía 2;14B giữ phrase hữu ích nhưng sai absence phía 1. Không suy Teacher 14B kém toàn corpus. |
| ID 11, V2; appearance SAME |14B Perfect color vs NONE, dù Review 2 có Manly head.8B giữ Manly head and thick mouthfeel. |14B logical conflict;8B có appearance nhưng lẫn mouthfeel. |
| ID 2511, V2-8B; palateR 2 |NONE vs good amount of head. |Head/foam thuộc appearance theo định nghĩa; wrong-aspect và presence conflict. |
| ID 2089, V3-8B; M/M/M/R1 |R1 “nice, heavy feel but the 9.5% alcohol doesn't slap you in the face”; palate nice; heavy feel;9.5% alcohol. Taste complex/fruity smell/bready flavor vs bland/lacking in subtlety. |Heavy feel đúng palate; generic nice/ABV bị mất scope. Taste có preference signal hữu ích. Fruity smell nằm trong câu flavor carrying over, không loại chỉ vì chữ smell. |
| ID 7, V3-14B low; R1/SAME/M/M |Aroma giữ very enjoyable phía 1 nhưng bỏ very enjoyable phía 2. Taste NONE/NONE dù Review 1 có hops/malts balanced, toasted malts, peppery smokiness. |Contract M đúng nhưng bỏ one-side taste evidence; aroma equality có thể mất evaluative signal. Không chứng minh 110 low gây giảmF 1. |

**Minimum semantic audit:** fixed stratified train/validation sample, blind Teacher identity; tách format, source/order, relevance, modifier/negation scope, side absence và comparative informativeness. Không dùng keyword whitelist làm quality score; không sửa gold. Cần ghi denominator, reviewer clustering và acceptance strata trước khi gọi corpus error rate.

### C5. Student: thông tin được truyền và loss

**Rationale active driver:** reviews→joint labels với [LABEL]; reviews→four evidence lines với [RATIONALE]. Auxiliary input không có gold; target không có labels. Teacher→Student truyền lựa chọn source spans theo aspect/side qua textual CE, không phải logits hoặc hidden states. Không gọi hard/PGKD branch là đang chạy chỉ vì helper/comment tồn tại.

**LF active driver:** cùng reviews/instruction→label-only hoặc labels+<Evidence>+evidence. Gold chỉ nằm trong target, nhưng teacher forcing evidence nhận gold prefix. Evidence sau labels không nhìn ngược causal mask; benefit có thể đi qua shared parameters/regularization. F1 không đo reasoning fidelity.

Với 3.320 Gold slots+1.423 auxiliary slots:

- RAT:3.320 labeled examples,1.423 evidence-only; tổng 4.743.
- LF:4.743 labeled examples;1.423 trong đó thêm evidence.
- LF có 42,9% labeled-example exposure nhiều hơn RAT dù cùng total examples. Fraction≈.7 không có nghĩa chỉ 70% gold pairs được học hoặc 30% gradient thuộc Teacher.

**Sampling:** LF V2 replacement ngay từ đầu. Uniform expectation unique=N[1−(1−1/N)^K]: N 2563/K1423≈1092; N 1272/K1272≈804. Đây không phải actual historical unique IDs. RAT V2 hiện tại không replacement khi đủ pool; V3 unique high→low→repeat chỉ khi hết pool. Selection tạo một lần trước training, không tự resample mỗi epoch. LF V3 1.7 manifests:8B 1423 high unique;14B 1313 high+110 low unique, không repeats. Không áp defect LF V2 sang V3 từ dead helper.

**Loss:** RAT mean token CE từng example→mean batch. LF sum(weight×CE)/sum(weights) từng example→mean batch. Causal shift đúng logits[:-1] vs labels[1:], input labels−100. Với default 8:1:

L_LF,i = α_i meanCE_label,i + (1−α_i) meanCE_aux,i, với α_i=8L_i/(8L_i+E_i).

L includes aspect names/punctuation, không chỉ label-value tokens; E gồm marker/evidence/EOS theo offset behavior. Đây là coefficient, không gradient norm/share. Constant label weighting không tự làm label-only examples có 8 ×batch weight vì normalization. Evidence length đổi α và composition, không tự tăng total example weight.

Fast tokenizer tokenize full target+EOS; offset boundary kiểm token crossing. Không thấy off-by-one bug ở default. Debug dựa numeric weights có defect khi two weights bằng nhau; token grouping phải có masks riêng. Muốn claim auxiliary interference cần đo label/evidence losses và periodic gradient norms/cosine trên train, không chỉ token counts.

**Inference:** greedy rồi LF giữ first line; current token budget 40 và không stop ngay newline. Parser không full match. Giữ main evaluator cũ cho comparisons, thêm raw strict-format/EOS/stopreason/generated tokens diagnostics. Auxiliary evidence generation chưa được đánh giá; loss giảm có thể phản ánh format copy, source selection hoặc semantic learning.

**Scores:** Teacher generate(output_scores=True) chỉ lưu mean selected-token NLL/generation_nll và output metadata; full vocabulary posterior không được persist. Text+scalar NLL không reconstruct logits; p(evidence|reviews, gold) khác p(labels|reviews). KD labels cần new no-gold scoring branch.

### C6. Implementation/provenance checks

| Finding từ active code | Phạm vi kết luận | Minimum check cho lần chạy tiếp |
|---|---|---|
| LF train_run key bỏ LABEL_TOKEN_WEIGHT/AUX_TOKEN_WEIGHT | Đổi weights có thể trả completed adapter cũ nếu key khác không đổi. Historical impact chưa chứng minh. | Key thay khi đổi weights, serializer/mask/objective/seed/evaluation policy; persist resolvedconfig/sourcehash. |
| SEED không truyền TrainingArguments | Global set_seed không kiểm soát toàn bộ Trainer reseeding. Historical 42→default 42 chưa cho thấy mismatch;43/44 cần sửa. | Pass seed/data_seed; log effective args/sampler/RNG và data-order hashes. |
| Debug group by numeric weights | 1:1 control có thể đếm hai nhóm giống nhau hoặc marker assert fail. | Offset-derived boolean groups; toy label-only/combined/EOS/boundary với 8:1 và 1:1. |
| trainer.train() không truyền resume_from_checkpoint | Saved optimizer/RNG state tồn tại nhưng chưa wired resume. Adapter init là warm start. | Short interrupted pilot; restore optimizer step/LR/RNG/callback validation state đúng checkpoint. |
| Evaluation settings chưa đủ trong key/provenance | Cached prediction/selection có thể stale khi policy đổi. | Hash metric/decode/selection; log loss_samples/tokenizer/version/prompt/IDs/actual steps. |
| Recovery/export không đủ code | Không thể xác minh end-to-end low construction hoặc retry success rates. | Existing trace nếu có; per-reason accept/reject/retry/recovery and source offsets. |

Những check này là đề xuất; không tự sửa notebook hoặc chạy pilot trong review này.

### C7. Uncertainty và chi phí

R01 validation .5765→.6337→.6546→.6490→.6480; R09 .5911→.6481→.6528→.6414→.6395. Chọn epoch 3 theo validation hợp lý; decrease cuối có thể do overfitting, schedule, task interference hoặc noise, chưa chứng minh cơ chế. R03 best 2, R04/R17 best 3. Epoch cuối không luôn là test checkpoint.

Gold CE teacher-forced không là generated-label confidence/calibration hoặc evidencequality. Thiếu EVAL/loss_samples ở nhiều historical runs khiến không nên rank crossrunCE tùy tiện.

17 runs và V0/V1 đã xem test: best-test selection có optimism. Bootstrap không bao gồm model selection, multiple comparisons hoặc training seed variance. Ghi test đã được inspect historically; các experiments mới chọn/checkpoint/go-no-go trên validation. Không đổi split để làm kết quả đẹp hơn. CI chứa 0 không chứng minh equivalence; CI không chứa 0 không loại confounding.

| Hạng mục đã log | Observation | Giới hạn |
|---|---|---|
|0.6B training |3 epoch RAT≈3,19–3,22 h;5 epochs các strategies 4,86–6,20 h | Không suy mọi 3 epoch LF cùng runtime hoặc extrapolate như guarantee. |
|1.7B training |3 epochs 6,61–8,86 h; R17=7,99 h | Models/caps/targets/validation khác. |
|Prediction 410 pairs |213,928–494,194 s≈3,6–8,2 min | Không là Teacher generation/scoring throughput hoặc full coldstart time. |
|Student peak allocated |0.6B thường 3,58–3,79 GiB; R10 microbatch 2=5,94 GiB;1.7B 5,16–5,38 GiB | Cần CUDA context/fragmentation/free VRAM, không chỉ tensor peak. |
|Peak reserved |13,84–14,30 GiB | Reserved không đồng nghĩa tensor đang dùng, cũng không được bỏ qua khi fit. |
|Teacher scoring/generation |Không đủ runtime/peak log | Không bịa GPU hours hoặc giả Teacher+Student đồng thời fit. |

Student NF4 QLoRA DDP: mỗi T4 có một replica; hai GPU không gộp VRAM. Teacher current workers cũng mỗi GPU load whole Teacher, shard requests; không tensorparallel. Teacher 8B/14B đã có generation artifacts nhưng memory for new scoring path vẫn cần pilot.

Training runtime từ trainer.train() gồm callbacks validation/checkpointing; nếu dùng làm estimate không cộng validation lần nữa. Allocated GPU hours=2 × wall time khi reserve 2 T4, không là GPUbusy utilization. Kaggle quota/session/storage budget chưa cung cấp; không hứa shortlist hoàn tất một session.

### C8. Bảng weakness và kiểm chứng tối thiểu

| Vấn đề | Bằng chứng | Điều có thể kết luận | Cơ chế /giả thuyết cạnh tranh | Điều chưa biết | Check tối thiểu | Ảnh hưởng /ưu tiên |
|---|---|---|---|---|---|---|
|V2 presence conflict |582/451;ID 13/11/2511 |Logical contract có lỗ hổng; V3 đã sửa dạng này |Validator lỏng, selection/recovery, goldconditioning |Causal F1 impact |Aspect-level auxiliary mask trên same IDs/steps, giữ Gold |Supervision validity cao; P0/P1 |
|Semantic scope/relevance |ID 2089 generic/ABV; ID 7 one-side NONE |Grounding bỏ lọt qualitative failures |Compression, descriptor selection, annotation ambiguity |Prevalence và repair benefit |Blind train/val audit+context pilot |Learning cao; P1 |
|SAME↔direction |R17 258/374;R01 282/384 |Dominant aggregate error |Thiếu intensity, subjective ambiguity, decoder bias, classshift |Train/val prevalence, Teacher posterior quality |Train/val confusion+qualitystrata |Prediction cao; P1 |
|Palate gate/scarcity |181 test non-M;51 R17 crossing errors; TeacherM 70,6/75,3% |Gate và useful coverage hạn chế |Aspect scope, accepted selection, trainshift |Accept/reject quality theo class |Conditional M→C/C→M rates và audit |Prediction cao; P1 |
|Joint task |R17 142 perfect/181 one-error; R09 153 perfect nhưng 402 errors |F1 và pair-exact trade-off thật |Lỗi tập trung, aspectdependency, hard pairs |Paired model overlap/co-errors |Validation co-error/histogram |Main objective cao; P1 |
|Teacher contribution chưa tách |LF 4743 labeled vs RAT 3320;historicalV 0 |Chưa chứng minh riêng KD gain |Gold replay, extraupdates, prompt/loss |Gain from Teacher text |Matched replay/task-slot control |Validity cao; P0 |
|Teacher pool khác |Common 1121/932;V2 M 52,7 vs 41,5% |Size comparison confounded |Coverage/priority/quality/capacity |Causal Teacher effect |Common ID component comparison |Validity cao; P1 nếu hỏi Teacher |
|LFV 2 repetition |rng.randrange; expected 1092/804 unique |Risk diversity loss |Repetition regularization vs wastedcoverage |Actual IDs |Unique-only matched control |Data efficiency vừa; P0/P1 |
|Auxiliary relation chưa đo |LF gold prefix; RAT separate task; no evidence eval |F1 không chứng minh evidence học đúng |Format copy, regularization, semantic transfer, interference |Actual utility/gradient conflict |Loss/group diagnostics; train-onlybridgecontrol |Learning cao; P1/P2 |
|Cache/seed/resume |ActivecodeC 6 |Future ablation córisk |Stale cache/default seed/unwiredresume |Historicalimpact |Staticchecks+short pilot |Validity cao; P0 |
|Raw format/EOS |First line only; Invalid 0 |Full generation chưa quan sát |Extra evidence, in complete EOS, parserleniency |Rate/latency |Raw log+strict diagnostic, main parser unchanged |Efficiency vừa; P0 |
|Single seed/manytests |Near-tieCI;17 runs;41 clusters |Rank claims yếu |Trainingvariance, clusters, selectionoptimism |Seedvariance |Confirm few candidates nếu budget |Validity cao; P0 planning |

### C9. Điểm mạnh cần giữ và giới hạn kết luận

Giữ full joint Gold objective, label mapping/MISSING semantics, sources/splits, validation checkpoint selection, response-only loss mask, full-target offsetalignment, fail-fast no-silent-truncation, V3 unique priority sampling, hash-based matching và artifacts đã có. Confusion/histogram phong phú và report phân biệt historical unknown/current code là điểm mạnh.

Đã biết: arithmetic nhất quán; SAME/MISSING chiếm phần lớn lỗi; V2 logicalconflict; V3 presence fix; semantic failure examples có thật; LF/RAT khác Goldexposure; normalization/order; activerisksC 6.

**Chưa đủ dữ liệu để kết luận:** gain riêng Teacher knowledge;14B evidence kém toàn corpus; capacity gap là nguyên nhân;110 low gây hại; Student learned reasoning; long evidence dominatesgradient; gold sai từ lexicalintuition; input truncation; multi seed stability; Teacher calibration; new scoring throughput/peak fit; complete historical provenance/resume.

Bước tối thiểu có giá trị là freeze config/IDs/budget, audit train/validation auxiliary, kiểm loss/seed/cache/fit, rồi một matched comparison. Không cần regenerate Teacher toàn bộ để bắt đầu.

