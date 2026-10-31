# SUDO_ENHANCEMENT_PLAN — Kế hoạch distillation và thí nghiệm

Ngày review: **14/10/2026**. Tài liệu chứa phần **D–F**, với tối đa **năm enhancement** theo yêu cầu cập nhật. Đây là thiết kế thí nghiệm, **chưa triển khai/chạy training và chưa chứng minh tăng F1**. Report/code findings chi tiết nằm trong SUDO_REVIEW_ANALYSIS.md; các bằng chứng cần để hiểu kế hoạch được nhắc lại ở đây.

## Phạm vi và quyết định chính

Giữ nguyên 3.320 train/420 validation/410 test pairs, nguồn/split/gold mapping, MISSING semantics và full joint four-label Gold objective. Teacher Qwen3-8B/14B chỉ generation/scoring, không fine-tune. Student Qwen3-0.6B/1.7B QLoRA 4-bit; tài nguyên duy nhất Kaggle 2 ×T4, khoảng 15–16 GiB mỗi GPU. Inference chính tiếp tục reviews→đủ appearance/aroma/palate/taste labels, không cần Teacher hoặc evidence được cung cấp lúc test.

**Nên thử trước E1 và E2.** E4, E5 và E3 là các candidate có điều kiện sau pilot, không phải yêu cầu chạy cả năm. Thứ tự ưu tiên dựa trên bằng chứng và tổng chi phí; mức độ dễ train không tự quyết định relevance. Prerequisite/fix không được tính thành một trong năm enhancement.

Lý do chọn:

- R17 có 258/374 lỗi SAME↔direction,102 liên quan MISSING,14 reversal. Palate có 51/96 crossing-M errors, taste 95/113 tie errors.
- V2 có 582/451 aspect-level NONE/gold conflicts. V3 đã sửa deterministic presence consistency, nhưng ID 2089 mất modifier/scope và ID 7 bỏ one-side taste evidence. Không có semantic quality rate toàn corpus.
- LF chuẩn hóa weighted loss từng example; α_label=8 L/(8 L+E), chưa đo gradient contribution. RAT đã có separate evidence-only auxiliary.
- LF có 4.743 labeled examples so với 3.320 ở RAT; historical gold-only baseline không matched.
- JSONL chỉ có text và scalar generation_nll, không có posterior labels.
- Student fit trên T4 đã có bằng chứng; Teacher scoring throughput/new-objective peak chưa có log.

Nguồn: reports 01 §4–5;02 §6–7,§10–11;03 §8–9;04 §4–8; active PerExampleMeanTrainer, LabelFirstWeightedTrainer và Student/Teacher drivers.

## D. Research, ranking và feasibility

### D1. Cách hiểu trạng thái xác minh

“Đã xác minh” ở đây nghĩa là đã mở nguồn gốc/proceedings và PDF, đọc cơ chế và phần thực nghiệm/ablation liên quan; kiểm repository tác giả khi có thể truy cập. **Không có paper nào được reproduce trong review này.** Repo tồn tại không chứng minh runnable/reproducible trên Kaggle.

Đã tìm thêm nghiên cứu ngoài hai paper nêu trong package, gồm 2024–2025. Tìm kiếm được giới hạn bởi relevance và nguồn truy cập; không phải systematic review toàn bộ literature đến 2026. Không khẳng định phương pháp được chọn là mới nhất hoặc SOTA cho SUDO.

| Ref | Nghiên cứu, cơ chế và bằng chứng đã kiểm | Khoảng cách với SUDO |
|---|---|---|
|P1 |**Distilling Step-by-Step**, Findings ACL 2023: multi-task label/rationale objectives. Table 2: T5-base multi-task hơn concatenated rationale→label ở 4 datasets; ANLI 49,58 vs 43,50. |RAT hiện tại đã cùng ý tưởng. Không dùng paper để tuyên bố “thêm multi-task” là mới; LF label-first khác ordering/model/objective của comparison gốc. |
|P2 |**QCRD**, EMNLP 2025: positive rationale denoising, negative rationales và quality-weighted contrastive learning. Table 4 SVAMP là cumulative ablation:65,5→67,0→68,5→69,0 khi thêm ED/NK/QJ. |Ủng hộ xem quality như thành phần học; không chứng minh deterministic context expansion của E2. T5-small/base, nhiều rationale/câu hỏi; full pipeline tốn hơn artifacts SUDO. Repo tác giả không truy cập được trong lượt kiểm này. |
|P3 |**Distilling the Knowledge in a Neural Network**, preprint 2015/workshop 2014: soft-target temperature KD kết hợp hard labels; có experiments MNIST/acoustic models. |Nền tảng cho E3, không có bằng chứng Qwen/SUDO/joint 4 labels. Dùng vì đúng loại thông tin cần truyền, không vì mới. |
|P4 |**LESS**, ICML 2024: LoRA gradient features, cosine/influence và optimizer-aware selection. Table 13 cho thấy raw inner-product gây thiên lệch sequence ngắn và chất lượng kém hơn cosine. |E4 chỉ single-checkpoint cosine approximation, không đầy đủ Adam-aware trajectory LESS. Original instruction pools lớn và target few-shot, không chứng minh auxiliary→joint transfer ở 3.320 pairs. |
|P5 |**SCOTT**, ACL 2023: contrastive gold-conditioned rationale generation và counterfactual reasoning để Student dùng rationale. §4.5–4.7 đo faithfulness/intervention; comparable accuracy không đồng nghĩa faithfulness giống nhau. |Ủng hộ dependence diagnostics cho E5. Không áp counterfactual wrong-answer supervision sang SUDO; không đổi inference thành rationale-first. |
|P6 |**Learning to Maximize Mutual Information for CoT Distillation**, Findings ACL 2024: coupling rationale/label representations. Table 5 so MI-style module với KL trên T5-base; ANLI 51,2 vs 42,0. |Lý do xem xét liên kết auxiliary/main. E5 không reproduce MI objective; representation estimator/architecture transfer cần thêm validation nên không đưa nguyên method vào shortlist. |
|P7 |**MCC-KD**, Findings EMNLP 2023: nhiều rationale và KL-consistency giữa answer distributions. Table 3 ablate consistency/diversity filtering, kết quả averaged 3 seeds. |Cơ sở bổ sung cho dependence/consistency question, không chứng minh evidence→labels train-only. Original 3B–13B và nhiều rationale, không mặc định fit Kaggle. |

Các hàng trên tóm tắt kết quả của paper gốc, **không phải improvement kỳ vọng cho SUDO**. Thông tin thư mục/URL và trạng thái chi tiết ở cuối tài liệu.

### D2. Ranking theo tính khả thi và độ khó train

| Nhóm / enhancement | Loại và cơ sở | Component thay đổi / weakness | Artifacts | GPU stages và chi phí | Code / train | Ưu tiên và hạn chế |
|---|---|---|---|---|---|---|
| Nên thử ngay: **E1 — Tách normalization label/evidence** | Cải thiện LF; P1 đã verify | Hệ số task cố định thay α phụ thuộc độ dài; chưa có bằng chứng gradient domination | Reuse V3 evidence; thêm masks và loss logs | Không Teacher; một training stage/arm; gần B | Trung bình / **DỄ** | P1: control rõ, ít overhead; chưa biết có tăng F1 |
| Nên thử ngay: **E2 — Evidence giữ ngữ cảnh** | Cải thiện supervision; P2/P5, adaptation riêng | Giữ modifier/negation/scope; ID2089/13/7 cho thấy mất thông tin | Derivative evidence, offsets, audit manifest | CPU transform rồi train; optional repair tối đa64 records cần thêm generation stage | Trung bình / **DỄ**, hoặc **TRUNG BÌNH** nếu repair | P1: nhắm weakness trực tiếp; cần quality/cap pilot |
| Cần pilot: **E4 — Chọn auxiliary theo joint-task utility** | Hỗ trợ distillation; P4 | Gradient cosine thay priority-only; useful coverage chưa được đo | Proxy adapter, projected gradients, selected IDs | Feature backward pass rồi train; G_sel+2B512 cho hai controls | Khó / **TRUNG BÌNH** | P2: không cần Teacher mới; gradient proxy có thể sai |
| Cần pilot: **E5 — Evidence→joint labels lúc train** | Hỗ trợ/kết hợp; P5/P6/P7 | Thêm mapping evidence→labels, giữ direct classifier | Audited evidence, bridge examples và presence control | Student-only;2–3 arms để tách extra Gold và NONE shortcut | Trung bình / **TRUNG BÌNH** | P3: không đổi inference; transfer chưa được chứng minh |
| Cần pilot: **E3 — Offline label-distribution KD** | Nhánh KD mới; P3 | No-gold Teacher scores theo aspect, nhắm SAME/MISSING ambiguity |16 candidate scores/pair và provenance | Teacher scoring rồi Student candidate training; P_T+2(B+D_S) chưa đo | Khó / **KHÓ** | P2 nếu Teacher signal và budget tốt; không phải exact joint KD |

Trong mỗi nhóm, bảng đi từ dễ đến khó train. E3 có thể được ưu tiên sớm hơn nếu pilot cho thấy signal mạnh và scoring rẻ; tên “KD” không tự quyết định thứ tự.

B là budget giả định cho một run0.6B; định nghĩa chi tiết ở E0. Không đưa phương pháp chưa có đường fit vào lịch full training. Teacher và Student chạy ở các stages riêng; hai T4 không gộp VRAM.

## E. Protocol chung và năm experiment cards

### E0. Protocol chung: prerequisite, controls và ngân sách

**Prerequisite trước thí nghiệm mới:**

1. Truyền SEED vào TrainingArguments.seed/data_seed; lưu effective settings, source/version hashes, Teacher/tokenizer/chat-template hashes, selected IDs, priority và repeats.
2. LF cache key phải chứa objective, token weights, masks, selection và evaluation policy. Token groups phải dựa trên offsets, không so sánh numeric weights.
3. Lưu raw generation trước khi strip: token count, EOS/stop reason và strict-format diagnostics; giữ main parser/metric hiện tại.
4. Thêm explicit resume path và kiểm interrupted pilot với optimizer/scheduler/RNG/callback state. Adapter-only initialization phải được gọi là warm start.
5. Nếu dùng V2, xử lý NONE/gold conflict bằng auxiliary aspect mask như một fix riêng; giữ toàn bộ Gold pairs. V3 đã có presence contract này, không gọi là enhancement mới.
6. Giữ source/split/gold hashes và fail-fast length checks. Review này không tự sửa hoặc chạy notebook.

**Cbase đề xuất:** V3 LF, Teacher8B→Student0.6B, K=1423 high unique auxiliary IDs được freeze. Chọn vì reuse artifacts, contract/unique sampling rõ và chi phí thấp, không vì test winner. Mỗi arm dùng cùng pretrained base và LoRA initialization; historical R09 thiếu settings nên không thay matched control mới. Adapter R09 có thể làm proxy cho static/fit/feature pilot, phải ghi rõ.

Giữ control settings: LR2e-4; LoRA r16/alpha32/dropout0,05; NF4/FP16; microbatch1/GPU×accumulation4×2GPU=effective8; input/total caps1536/1792. Đây là implementation settings, không phải enhancement. Nếu đổi cap để fit target mới, cần control tương ứng hoặc công khai confound.

**Steps và Gold exposure:**4743 examples/effective8/3epochs cho khoảng1780 updates, nhưng phải lấy actual count từ DDP dataloader vì padding/partial accumulation. Freeze maxsteps và validation milestones, không chỉ epochs. Cùng total examples không đồng nghĩa cùng Gold exposure: LF combined cũng có labels; RAT auxiliary không có.

**Gold-only controls:**

- C_replay:3.320 Gold pairs+sameK pair slots replay đủ4labels, cùng sampler/steps. Với LF, match Gold-bearing example count và ghi effective Gold coefficient.
- Để đo contribution auxiliary của E1, dùng cùng label coefficient trong combined slots rồi bật/tắt evidence loss. Gold-only weight1 không tự là coefficient-matched control cho αLy.
- Với RAT, Gold replay tăng labeled exposure so evidence-only slots. Có thể dùng zero-loss auxiliary slots làm update-slot diagnostic, nhưng không gọi effective gradient updates hoàn toàn matched.
- Target-token compute có thể khác. Masked tails giúp gần compute hơn nhưng không tạo thêm supervision; report trade-off, không giả “mọi yếu tố giống hệt”.
- Teacher-size experiment riêng dùng common V3 IDs932 và exact quota; không thay Teacher lẫn population.

**Metrics:** validation Macro-class/Macro-aspect F1; từng aspect/class P/R/F1; M→C/C→M counts và conditional rates; pair-exact; histogram0–4 wrong; invalid/raw-format/EOS; runtime/VRAM. Thêm evidence quality hoặc candidate NLL khi mechanism yêu cầu. Giữ main MISSING semantics.

**Screening rule đề xuất:** Δvalidation Macro-class≥0,005; Macro-aspect không giảm quá0,005; pair-exact không giảm quá0,01; không aspect F1 giảm quá0,02 mà chưa công khai trade-off. Đây là practical gates, không phải power analysis. Freeze trước khi chạy;0,005=0,5 điểm phần trăm. Nếu ưu tiên pair-exact khác, chốt rule trước khi xem kết quả.

Seed42 để screening; chỉ một winner/control được confirm43/44 nếu quota cho phép. Báo mean/std qua seeds và paired reviewer-cluster CI. Không pool seeds thành samples độc lập. Test đã được xem historically; shortlist/checkpoints chọn bằng validation rồi test cuối, không tuning test.

**Pilot:** static masks/tokenization;32–64 train examples và16–32 validation pairs;20–50 optimizer steps để kiểm finite loss/gradient, format, memory ở median/p95/max input và runtime. Pilot không chứng minh gain F1.

**Budget notation:** B=3–4,5 wall-hours cho planned3epoch0.6B run, **chỉ là assumption cần pilot**. Anchors: RAT3epochs≈3,2h; LF5epochs5,57–6,20h. Reserve2T4 thì allocated GPU-hours=2×wall-hours, không phải GPU utilization. Anchor training đã gồm epoch validation/checkpoint callbacks; không cộng validation lặp. Teacher scoring/new objectives chưa có measured runtime hoặc peak VRAM.1.7B3epochs historically6,61–8,86h.

### E1. Fixed section-normalized label/evidence objective

**Loại:** enhancement LF hiện có, tích hợp tại compute_loss. Giữ prompts, targets, IDs và inference. RAT đã per-example normalize; không đề xuất lại tính năng có sẵn. P1 là research basis; fixed-section adaptation dưới đây chưa được kiểm trên SUDO.

**Hypothesis:** α phụ thuộc target length làm auxiliary strength khác nhau giữa pairs; cố định task coefficient giúp learning ổn định hơn. Rival hypotheses là supervision nhiễu, thêm Gold scale hoặc không có auxiliary utility. Không khẳng định long evidence đã dominate gradient.

Với offset masks M_y cho label section và M_e cho marker/evidence/EOS theo control:

- Ly=mean CE trên M_y; Le=mean CE trên M_e.
- Combined loss=α_bar Ly+(1−α_bar)Le.
- α_bar là mean của α_i=8L_i/(8L_i+E_i) trên fixed train combined targets, dùng resolved control weights; không lấy test.
- Label-only giữ convention cũ, kể cả EOS group. Aspect-normalized Le là ablation sau, không thêm đồng thời lần đầu.

```python
ce = causal_token_ce(logits, target_ids, ignore_prompt=True)
Ly = masked_mean(ce, label_mask)
Le = masked_mean(ce, aux_mask)
fixed = alpha_bar * Ly + (1 - alpha_bar) * Le
loss = mean(where(is_combined, fixed, original_label_only_loss))
```

Full-target tokenization và causal shift phải đúng; masks độc lập numeric weights. CE vẫn supervise đầy đủ4labels; không thêm head.

**Input–target minh họa schema:** existing LF prompt+Review1/2→appearance=R1 aroma=SAME palate=MISSING taste=R2; combined target thêm <EVIDENCE> và four Teacher lines. Đây không phải sample thật; nội dung không đổi trong E1.

**Control:** original weighted loss vs fixed-section loss, cùng IDs/order/counts/seed/updates. α_i→α_bar là thay đổi được kiểm; Gold scale từng example khác nên không nói gradients identical. Thêm α_bar Ly-only trên same combined IDs khi muốn đo increment của Le; C_replay weight1 chưa tự match coefficient đó.

**Artifacts:** reuse V3 text; tạo masks, α/length histograms, separate Ly/Le logs và config. Không cần Teacher generation.

**Pilot/go-no-go:** toy label-only/combined/EOS/boundary, weights8:1 và1:1; finite gradients đúng groups. Periodic gradient norms/cosine trên fixed train minibatch, không cần mỗi step. Dùng validation gates E0. Nếu gain chỉ đến từ Gold scale, xác minh replay trước; nếu F1 không tăng, chỉ báo objective/gradient findings.

**Kaggle:** một Student forward như control; memory dự kiến gần control nhưng FP32 CE/masks vẫn phải đo. Hai arms≈2B=6–9wallh/12–18allocatedGPUh; C_replay thêmB. Code trung bình, train dễ; inference overhead0.

### E2. Context-preserving evidence targets

**Loại:** cải thiện supervision/representation, thay target builder; giữ full-review main input, sources/splits/gold và4targets. P2/P5 motivates quality/dependence; thuật toán bên dưới là adaptation riêng, không phải full QCRD.

**Hypothesis:** giữ modifier/negation/aspect scope làm text hữu ích hơn cho SAME/direction và MISSING. ID2089/13/7 là dẫn chứng định tính; chưa có prevalence. Rival: context dài thêm noise, gold-conditioned shortcut hoặc Student chỉ học format.

**CPU precompute, versioned:**

1. Match strict chunks vào đúng source và lưu offsets. Ambiguous/noncontiguous low chunks giữ nguyên và flag; không giả reconstruct exact span.
2. Lấy clause/sentence chứa anchor, giữ modifier và negation. Cap mới32words/side là config định trước; nếu không fit hoặc không xác định được, fallback original và ghi lý do. Không cắt ngang scope để đủ cap.
3. Không biến NONE thành text bằng keyword lookup. Side bị bỏ như ID7 cần semantic audit/repair riêng.
4. Giữ4aspect keys/order. Derivative artifact lưu parent hash/ID, gold, old/new text, offsets và transform version; không ghi đè corpus gốc hoặc gọi contract không đổi.
5. Kiểm input+target trên từng pair với total cap1792. Vi phạm thì fallback original, không xóa Gold pair. Nếu cần đổi cap phổ biến, tách cap ablation; không silent truncate.

**Ví dụ:** source thật ID2089 có “a nice, heavy feel”. Candidate target **minh họa đề xuất, chưa có trong dataset** giữ cụm này thay “nice ; heavy feel”; không tự gán ABV thành mouthfeel, không đổi GoldMISSING hoặc NONE phía2.

**Quality pilot:** blind audit64train pairs, stratify aspect/M/length/priority/reviewer;32validation pairs chỉ làm diagnostic, không selection training IDs. Rubric tách source, relevance, modifier/negation, side absence và comparative sufficiency. Đây là review work mới, không giả có annotations toàn corpus. Practical gate định trước:≥80% transformed cases giữ hoặc bổ sung scope,≤5% new wrong-aspect/ungrounded, coverage không giảm>5pp. Các tỷ lệ này là target gate, chưa đo.

**Optional bounded repair:** chỉ khi audit cho thấy NONE/context misses đáng kể, regenerate tối đa64train records bằng8B, gold-conditioned như pipeline hiện có nhưng yêu cầu source context. Chọn bằng train audit, không test errors. Đo32records trước để estimate generation cost theo worker placement; không tự chạy14B/fulltrain. Tách CPU-only transform và additional Teacher repair trong ablation.

**Control:** same IDs/counts/Gold exposure/steps/objective, original vs contextual targets. Khi E1/E2 đủ signal, factorial4arms: original,E1,E2,E1+E2. Reuse original/E1 arms nếu config khớp; không gán combined gain riêng cho E2. Target length là component cost cần báo.

**Artifacts:** reuse reviews/Teacher JSONL; tạo derivative JSONL, offsets, audit manifest. Cả RAT evidence-only và LF combined có thể dùng schema mới nhưng không đổi cả strategy cùng experiment.

**Kaggle:** CPU transform không cần GPU generation. Train planning1–1,35B/arm do targets dài hơn, chưa đo. Hai arms thêm để hoàn thành factorial≈2–2,7B; optionalG64 unknown. Peak/caps cần pilot theo paired input+target, không cộng maxima của hai pairs khác nhau. Train dễ nếu giữ cap; trung bình nếu thêm repair. Inference overhead0.

Nếu evidence quality tăng mà main F1 không tăng, báo supervision-quality finding và kiểm Student auxiliary generation/per-aspect trade-offs; không tiếp tục regenerate toàn Teacher vô điều kiện.

### E3. Offline aspect-label distribution KD

**Loại:** nhánh distillation bổ sung. Teacher không fine-tune; thêm offline scoring rồi giải phóng Teacher trước Student training. Main Gold CE và direct joint inference giữ nguyên. P3 là nền tảng soft-target KD; không gọi adaptation này là MiniLLM/GKD.

**Hypothesis:** Teacher no-gold có phân phối thể hiện ambiguity giữa SAME, direction và MISSING hữu ích hơn hard auxiliary labels hoặc generic smoothing. Bằng chứng thúc đẩy là R17 có 258 tie errors và 102 crossing-M errors; **chưa có bằng chứng Teacher phân phối tốt**, nên pilot có quyền loại hướng này.

**Phân phối được truyền:** bốn candidate completions R1/R2/SAME/MISSING cho **mỗi aspect**. Teacher và Student dùng cùng nội dung prompt auxiliary: hai reviews, định nghĩa cả bốn aspects/labels, yêu cầu trả một label cho aspect a; không chứa gold của sample, gold-conditioned evidence hoặc gold labels của aspects khác. Đây là **aspect-level auxiliary KD**, không phải exact joint-output KD. Main input vẫn yêu cầu đủ bốn labels; task mismatch đi qua shared adapter và phải được kiểm chứng.

Với candidate c có các token t 1…tm và terminator EOS, score:

s_T(c|x, a) = Σ_j log p_T(t_j | auxiliary_prompt(x, a), t_<j).

q_T(c|x, a;τ) = softmax_c(s_T/τ).

Dùng tương tự cho Student. Tokenize full prompt+candidate bằng đúng tokenizer/chat template và kiểm boundary; candidate có thể gồm nhiều token. Không lấy một vị trí token đơn để coi là xác suất cả label.

**Length bias:** sum-logprob+EOS định nghĩa probability của completion trong candidate set; đó không phải calibrated class posterior mặc định. Labels có độ dài/tokenization khác nhau nên kiểm label-length và empty/neutral-context prior. Không mặc định chia length: mean-logprob thay đổi đối tượng thành heuristic score. Nếu sum-score bị lexical bias nghiêm trọng, dừng pilot hoặc thiết kế scoring calibration riêng trên train/validation; không gọi calibrated heuristic là posterior gốc. τ=1 là cấu hình khởi đầu; τ=2 chỉ là một option đã định trước nếu distribution quá sắc, không sweep test.

**Artifacts thực có:** text evidence và scalar generation_nll. Chúng **không** khôi phục được q_T. Phải tạo mới 16 candidate scores/pair, hashes của prompt/tokenizer/Teacher/quantization, token IDs/length, EOS policy, raw scores và normalized distributions. Gold chỉ dùng cho main CE, stratification/control và đánh giá chất lượng Teacher; không đưa vào scoring prompt.

**Objective:**

L = L_base_jointGold_and_existingEvidence + β τ² mean_(i, a in KD schedule) KL(q_T || p_S).

Khởi đầu β=0,1 như implementation setting, không phải nội dung enhancement. KL dùng cả 4 states, kể cả MISSING; metric chính vẫn loại M→M khỏi TP. Không loại khó hoặc Teacher-disagree samples theo test. Để hạn chế overhead, pilot KD trên 64 train pairs unique, stratified bằng train metadata; mỗi KD occurrence xét đủ 4 aspects. Schedule cố định một occurrence sau mỗi 16 Gold updates, tuần tự qua manifest trước khi repeat. Tất cả arms giữ cùng Gold sampler/updates; ghi actual KD occurrences và coverage.

**Input–target minh họa, không phải sample thật:**

- Main: Review 1/2→appearance=R1 aroma=SAME palate=MISSING taste=R2.
- Auxiliary prompt: Review 1/2, aspect=palate, “Return one of R1/R2/SAME/MISSING.”
- Auxiliary target: vector q_T bốn phần tử, được tính offline; **không invent probabilities** trong ví dụ.

**Implementation tối thiểu:**

```python
# Stage A: Teacher only; no instance gold in prompt
for pair_id, aspect in fixed_scoring_manifest:
    scores = score_full_candidates_with_eos(teacher, prompt(pair_id, aspect))
    persist(pair_id, aspect, scores, tokenizer_hash, prompt_hash)
unload_teacher()

# Stage B: Student only
loss_main = existing_full_joint_gold_and_evidence_loss(batch)
if scheduled_kd_event(step):
    s = score_candidates(student, kd_pair, all_four_aspects)
    loss_kd = mean_kl(softmax(teacher_scores / tau), softmax(s / tau))
    loss = loss_main + beta * tau**2 * loss_kd
else:
    loss = loss_main
```

Đây là pseudocode, không phải patch notebook. Exact multi-token candidate gradients có thể cần nhiều forwards. Nếu giữ 16 graphs gây OOM, có thể dùng deterministic recomputation từng candidate: score Student dưới no-grad, tính detached coefficients τ(p_S−q_T), rồi replay log-likelihood với gradient. Đây cho cùng **local gradient** của τ²KL khi scoring/replay dùng cùng θ và dropout-off; cần toy finite-difference check và normalization/DDP/gradient-accumulation check. Nó giảm peak graph memory nhưng tăng compute. Không hứa prefix caching hoặc cache gradient luôn tương thích QLoRA/checkpointing.

**Teacher pilot:**32 train+64 validation pairs, batch 1, no-grad, Qwen 8B quantized, một whole-model worker/T4. Hai workers chỉ shard requests nếu mỗi worker fit; không DDP gộp VRAM. Kiểm cả max-length input, scorer/EOS/tokenization, memory và seconds/pair. So Teacher auxiliary argmax/soft NLL với uniform và same-prompt Student; main Student greedy là task khác, không dùng trực tiếp làm matched calibration control.

Nếu Teacher rõ ràng kém cả F1 lẫn NLL ở các aspects mục tiêu, hoặc distributions chủ yếu phản ánh lexical prior, **không tiến hành full KD**. Pilot 64 validation chưa đủ khẳng định stable Teacher quality; nếu có tín hiệu và scoring rẻ, đánh giá toàn 420 validation trước khi quyết định train. Không chuyển sang 14B chỉ vì 8B không đạt;14B là pilot branch riêng nếu có justification.

**Controls:** same main pipeline và schedule, so:

1. Auxiliary hard-Gold candidate loss trên same IDs, cùng candidate compute/số occurrences.
2. Teacher soft distributions.
3. Optional entropy-matched smoothing hard-Gold control nếu soft KD có gain, để phân biệt Teacher instance-specific information với regularization.

Cbase không có branch giúp báo total added cost nhưng không tách contribution của extra auxiliary updates. Control 1/2 mới trả lời câu hỏi soft Teacher information; các arms vẫn có full joint Gold CE. Report mọi Gold exposure thêm ở hard control; soft target không được coi là exact same hard-Gold gradient.

**Storage:** float32 scores tối thiểu N× 4 aspects× 4 candidates× 4 bytes. Full 3.320 train là 212.480 bytes≈0,203 MiB cho **một array scores**, không gồm metadata/probability copies;64 pairs là 4.096 bytes. Không lưu full vocabulary × every token logits. Full joint candidate enumeration có 4^4=256 completions/pair, chưa shortlist vì chi phí/implementation khác; độc lập aspect marginals không reconstruct exact joint.

**Kaggle budget:** offline Teacher time P_T đo từ pilot, cộng load và validation scoring; Student KD compute D_S đo riêng từ 20 events. Tổng mỗi arm≈B+D_S, không có số hour đáng tin trước pilot. Peak Teacher scoring phải đo, có thể lớn hơn generation do logits tensors; Student replay batch 1 giới hạn graph nhưng nhiều candidate passes. Giới hạn go: không OOM, budget projection có thể resume/hoàn tất với quota thực, overhead≤2 ×B như một ceiling đề xuất. Nếu vượt, giảm **KD coverage có control tương ứng** hoặc loại hướng này; không âm thầm tăng epochs/GPU budget.

**Dừng/diễn giải:** giảm KL/NLL mà main validation không cải thiện chỉ chứng minh Student mimic auxiliary distribution, chưa hỗ trợ joint task. Check prompt mismatch, per-aspect M/SAME trade-off và Teacher wrong-label transfer trước khi mở rộng 64→256→full train. Inference overhead bằng 0 vì chỉ main joint prompt được dùng.

### E4. Auxiliary selection theo mức hỗ trợ joint-label task

**Loại:** hỗ trợ/kết hợp tại data selection; cải thiện hiệu quả dùng distillation artifacts mà không cần Teacher sinh thông tin mới. P4 là cơ sở; đây là LESS-inspired approximation, không reproduce full LESS.

**Hypothesis:** contract high/low không đo auxiliary usefulness. Chọn theo gradient alignment với full-joint Gold task tốt hơn random/priority-only khi count/steps cố định. Weakness thực tế là accepted coverage lệch, palate MISSING70,6%/75,3% trong V3 Teacher pools và semantic failures vẫn pass validator. Gradient interference là giả thuyết, chưa được đo.

**Offline selection:**

- Fixed0.6B proxy adapter chọn bằng validation trước selection, có thể reuse Cbase/R09, ghi hash; không chọn bằng test.
- Reference64train pairs, cân reviewer và strata M/SAME; loss reference luôn joint đủ4labels. Không lấy gradient từ validation/test.
- Candidate g_E,i=∇LoRA evidence-only loss. Với LF, mask label CE khỏi feature để tránh rank chủ yếu theo Gold replay; evidence vẫn condition trên gold prefix, phải ghi rõ.
- g_Y=mean gradient joint Gold trên reference. Fixed random projection d1024 rồi cosine, không raw inner product.
- Chọn Kunique theo utility, ghi strata/priority/length. Utility không phải Teacher confidence hoặc causal influence toàn training.

```python
g_joint = mean(project(grad(joint_gold_ce, pair)) for pair in train_refs)
for pair in eligible_teacher_pool:
    g_aux = project(grad(evidence_only_loss, pair))
    utility[pair.id] = cosine(g_aux, g_joint)
selected = stratified_unique_topk(utility, exact_quota=512)
```

Single-checkpoint cosine chưa tích hợp Adam moments/trajectory như LESS. Proxy có thể stale hoặc không transfer sang fresh-adapter training; đó là khoảng cách phải báo.

**Joint adaptation:** reference chứa4labels. Không biến main objective thành palate-only. Strata/weights được freeze theo train audit; theo dõi trade-off đủ4aspects.

**Control/counts:** V3-8B pool1683 vs quota1423 chỉ có260ID headroom. Pilot selection dùng K512 cho cả random và utility:3.320Gold pairs+512combined slots, same initialization/steps/seed. Cbase1423 chỉ là context, không matched quantity control. Match coarse M-count/palate-presence/length strata; không hứa match mọi aspect-class margin trong pool nhỏ. Công khai margins còn lệch.

**Artifacts:** reuse Teacher text/reviews/proxy adapter; tạo reference IDs, projected features, feature hashes và selected-ID manifest.1683×1024float32≈6,57MiB chỉ cho features. Không persist raw gradients; tránh dense projection matrix d×parameters bằng chunked/fixed sketch, kiểm projected vs exact cosine trên subset.

**Pilot:**64candidate pairs+64references, batch1. Kiểm finite features, rank stability theo projection seed/checkpoint, length/NONE bias và memory. One-step Gold-loss diagnostic trên train reference có thể kiểm local utility, không chứng minh full-run F1.

**Kaggle:** feature backward stage rồi hai training arms; không Teacher generation. G_sel unknown, đo seconds/example+reference+projection trước fullpool. Sequential per-example gradients giữ memory gần Student train scale nhưng feature buffers cần đo. Hai T4 có thể shard feature jobs nếu mỗi replica fit. Total≈G_sel+2B512; B512 phải đo, không suy throughput tuyến tính từ counts.

**Go/no-go:** theo E0 và so với random512. Nếu F1 không tăng hoặc precompute quá đắt, dừng; có thể báo finding về selection/efficiency. Code khó, train trung bình do thêm stage/controls/resume; inference overhead0.

### E5. Train-only evidence→joint-label bridge

**Loại:** hỗ trợ/kết hợp với textual distillation. Thêm auxiliary task đọc evidence→joint labels; giữ original LF/RAT training và direct reviews→labels. P5/P6/P7 cung cấp động lực về task relation/dependence; CE bridge này là adaptation mới cho SUDO, chưa có bằng chứng transfer.

**Hypothesis:** extraction/copy chưa buộc học mapping selected text→preference. Bridge giúp shared adapter học mapping đó và hỗ trợ main task. Rival: NONE pattern do Teacher condition gold trở thành shortcut, evidence thiếu preference signal hoặc task-prefix shift ngăn transfer.

**Data:** Kb256fixed train pairs từ audited informative Teacher evidence. Không mine test. Nếu không đủ256, giảm exactKb và match controls; không repeat để giả coverage. Giữ3.320Gold pairs và existing LF/RAT examples.

**Bridge input:** aspect definitions+four evidence lines; không gold labels, ratings hoặc full reviews. Việc bỏ full reviews chỉ áp dụng auxiliary branch để buộc nó đọc evidence; main branch vẫn đọc toàn text. Target luôn đủ4Gold labels.

**Ví dụ minh họa, không phải sample thật:**

```text
[EVIDENCE_TO_LABEL]
appearance: Review 1: clear golden color | Review 2: cloudy amber color
aroma: Review 1: pleasant citrus nose | Review 2: harsh solvent smell
palate: Review 1: NONE | Review 2: smooth mouthfeel
taste: Review 1: rich balanced flavor | Review 2: bland watery taste
Target:
appearance=SAME aroma=R1 palate=MISSING taste=R1
```

Các labels chỉ minh họa training schema; không suy appearance luôn SAME từ color descriptors. Teacher evidence đã condition gold nên đây là privileged supervision, không phải no-gold Teacher classification posterior.

**Objective:** L=L_base+γL_bridge, γ0,1 khởi đầu; bridge CE trung bình trên full4label target. Log task counts/normalization; γ không bằng gradient share. Proposal mixed examples: base4743+256=4999. So:

- C_extraGold:256same IDs, main reviews→Gold replay.
- E5:256same IDs, evidence→joint Gold.
- C_presence:256same IDs, chỉ NONE/present structure→joint Gold.

Cả ba dùng cùng extra-task coefficientγ, total steps, sampler và Gold target count. Cbase4743 giúp báo tổng chi phí thêm nhưng không thay C_extraGold matched control.

```python
examples = unchanged_base_examples()
for pair_id in bridge_ids:
    examples.append(make_example(
        input=evidence_only_input(teacher_evidence[pair_id]),
        target=full_four_gold_labels[pair_id],
        task="bridge",
        task_scale=gamma,
    ))
# Same counts/scales/steps as the extra-Gold comparator.
# Validation/inference use only direct reviews -> four labels.
```

C_presence tách lexical signal khỏi absence shortcut; input ngắn hơn nên không phải equal-length compute control. Bridge labels do Gold supervise; Teacher truyền selected text, không truyền nhãn mới.

**Artifacts:** reuse audited evidence; tạo eligibility/bridge IDs, task examples/prefix hashes và presence control. Không cần Teacher online, logits hoặc hidden states. Không assume mọi high record đủ informative; pilot32audited cases trước.

**Diagnostics:** trên train/validation, so bridge với original evidence và lexical shuffle trong same-M-pattern strata; đánh giá direct main riêng. Shuffle chỉ là diagnostic intervention, không làm counterfactual training truth. Có thể kiểm Student evidence sinh no-gold trên fixed validation diagnostic set; inference chính không phải sinh evidence. CE bridge không bảo đảm faithfulness.

**Kaggle:** một Student training stage/arm, không thêm Teacher.256slots≈5,4%example count nhưng không phải5,4%walltime. PlanningBbridge≈1–1,2B, đo peak/runtime thực. Hai arms tối thiểu; cần C_presence trước claim lexical transfer. Train trung bình xét quality work/controls, code trung bình, inference overhead0.

**Dừng:** bridge tốt nhưng main không tăng thì chưa có transfer. C_presence≈E5 thì signal chủ yếu M-pattern, không gọi comparative reasoning gain. Không đủ informative evidence thì không chạy full bridge, quay về E2 quality work.

## F. Ưu tiên hành động và ngân sách toàn kế hoạch

### F1. Trình tự nhỏ nhất có kết quả review được

1. **P0:** kiểm cache, seed, masks, resume và raw-output logging; freeze manifests và validation rules. Một fit pilot nhỏ, không full training hoặc regenerate Teacher.
2. **Cbase + E1:** chạy control có provenance đầy đủ và objective tách sections; nếu muốn tuyên bố contribution của Teacher, thêm C_replay đúng Gold coefficient. Không dùng historical R09 thay matched control.
3. **E2 quality pilot trên artifacts:** CPU context transform và blind audit trước training. Nếu pass, hoàn thành original/E1/E2/E1+E2 factorial bằng hai arms thêm; nếu không pass, dừng representation change.
4. **Chỉ chọn một hướng bổ sung** dựa trên blocker và budget thực: E4 nếu auxiliary quality đủ nhưng usefulness/coverage yếu; E3 nếu Teacher no-gold distributions hữu ích và scoring fit; E5 nếu có đủ informative evidence và cần kiểm mapping evidence→labels. Không khởi động cả ba cùng lúc.
5. **Confirmation:** tối đa một winner so matched control ở seed 43/44, nếu quota cho phép. Freeze rồi đánh giá test cuối; báo test đã được xem historically và số comparisons.

E1 có thể được thử trước vì rẻ và kiểm một component rõ. E2 nhắm qualitative supervision failures trực tiếp, nên có thể ưu tiên hơn E1 nếu audit cho thấy vấn đề phổ biến; không bắt buộc chạy loss change khi quality quá yếu. E3 là KD branch đáng nghiên cứu, nhưng không vào full training trước Teacher/task-mismatch/resource pilot. E4/E5 là supporting adaptations, không giả gọi gain của chúng là gain riêng Teacher KD.

### F2. Ngân sách có controls và confirmation

B là planning baseline 3 epoch 0.6B run, **3–4,5 wall-hours chưa đo lại**. B512/Bbridge, P_T, G_sel và D_S phải lấy từ pilot. Số stages dưới không tính static/CPU checks thành GPU training stage.

| Phạm vi | Runs / stages | Planning wall-hours | Allocated GPU-hours nếu dùng2T4 | Ghi chú |
|---|---|---|---|---|
| E1 tối thiểu | Cbase+E1:2runs |2B≈6–9h |12–18h | C_replay thêmB nếu cần đo Teacher contribution. |
| E1/E2 factorial | Original,E1,E2,E1+E2:4runs |4–4,7B≈12–21,2h |24–42,4h | Reuse hai E1 arms; chưa gồm C_replay. |
| E4 | Feature stage+random512/utility512 |G_sel+2B512, unknown |Theo placement thực | Cbase1423 không thay random512 control. |
| E5 | ExtraGold/bridge; thêm presence control |2–3Bbridge |2×walltime khi reserve2GPU | Bbridge giả định1–1,2B; phải pilot. |
| E3 | Teacher scoring+hard/soft KD arms |P_T+2(B+D_S), unknown |Tính riêng từng stage | Smoothing control thêm một arm nếu có signal. |
| Confirm một winner | Candidate/control×2extra seeds |4–4,7B≈12–21,2h |24–42,4h | Cho baseline/context-target winner; KD dùng actual cost. |
| **Preferred plan đủ controls** |4factorial+C_replay+4confirmation runs |**9–10,4B≈27–46,8h** |**54–93,6h** | Chưa gồm pilots, Teacher repair hoặc E3/E4/E5. |


Các ranges là **budget assumptions**, không runtime được quan sát của experiments mới. Nếu quota thấp, screening Cbase/E1 rồi quality pilot E2 là điểm dừng hợp lý; không tuyên bố stable gain hoặc KD causal effect khi chưa có control/confirmation. Không yêu cầu user cung cấp quota để hoàn thành review; cần quota thực trước khi cam kết lịch chạy.

Student peak anchors:0.6B thường 3,58–3,79 GiB allocated;1.7B 5,16–5,38 GiB; reserved 13,84–14,30 GiB. New paths phải đo free/allocated/reserved và external CUDA overhead trên **từng T4**. Teacher và Student chạy ở các stages riêng. Không cộng 2 × 16 GiB thành một GPU 32 GiB.

**Resume/storage/session:** artifact stages lưu theo shard/sample_hash; scoring/feature pass resume từ completed-ID manifest. Full train checkpoint cần adapter, optimizer, scheduler, RNG và Trainer/callback state; đo checkpoint byte size ở pilot. Storage cần tính số checkpoints giữ ×size cùng scores/JSONL/features; không invent Kaggle disk/session limits. Có thể giữ best+latest sau khi kiểm exact-resume, nhưng không xóa checkpoints hiện có trong review. Inference của năm adaptation vẫn direct joint labels; overhead training phải báo độc lập.

Validation time trong anchor trainer.train() đã bao gồm callbacks; final prediction 410 pairs historically≈3,6–8,2 min chưa bao gồm mọi cold-load/Gold diagnostic. Mọi estimate full run phải cộng setup/scoring/feature stages theo actual timing, tránh double-count validation.

### F3. Hướng chưa nên làm và lý do

| Hướng | Đánh giá / lý do chưa shortlist |
|---|---|
| Full QCRD | Cần nhiều positive/negative rationales và quality judge; artifacts hiện tại chưa có. Paper ablation hữu ích cho quality question, nhưng adaptation nhỏ E2 chưa được chứng minh tương đương full QCRD. Repo được paper nêu nhưng không truy cập được trong lượt kiểm; không gọi reproducible. |
| Full SCOTT counterfactual answers | Sinh rationale cho wrong answer rồi train answer tương ứng có thể xung đột với “chỉ dùng explicit source/gold SUDO”. Không tự tạo false comparative labels hoặc đổi inference sang rationale-first. E5 chỉ lấy dependence question, không reproduce counterfactual mechanism. |
| Full MCC-KD | Nhiều rationale/câu hỏi, answer-distribution consistency và lớn hơn Student hiện tại. Chưa có artifact/budget phù hợp; không giả swap hai chunks bất kỳ thành valid alternative rationale. |
| Full MI representation module | Code/paper có cơ sở coupling; adaptation T5→decoder QLoRA joint 4 labels và estimator behavior chưa được kiểm. Không nên vừa thêm hidden modules vừa đổi data/objective để có “novel method”. |
| MiniLLM reverse-KL RL /on-policy GKD | Cần Student trajectories, Teacher feedback/distributions, iterative schedule và ổn định optimization. Chưa có path resource/session được pilot trên 2 T4. E3 offline label-candidate KD không được gọi là đã triển khai các methods này. |
| DistiLLM-2 nguyên bản | Metadata/proceedings đã kiểm; chưa audit PDF/ablation/code đầy đủ, không xếp ngang recommendation verified. Teacher/student-generated data và contrastive likelihood không mặc định liên quan weakness SUDO hoặc fit current budget. |
| Hidden-state Teacher→Student KD | Text artifacts không có hidden states; cần precompute, layer/token alignment và storage. Không chọn trước khi textual supervision validity/utility được xác nhận. |
| Teacher ensemble 8B/14B toàn corpus | Pool IDs/quality khác; thêm generation/scoring trước khi common-ID control có evidence là chi phí khó biện minh. Mix 50:50 không tự xử lý conflict. |
| Exact 256-candidate joint KD ngay | Main output joint 4 labels là yêu cầu, nhưng offline 256 candidates/pair cần path khác aspect KD và chi phí cao. Independent aspect KD không được mô tả như exact joint distribution. |
| Regenerate Teacher toàn train, nâng context/model/epochs đơn thuần | Chưa chứng minh necessity; current label prompts fit 1536. Đây không là learning mechanism ưu tiên. |
| Hard mining từ test hoặc relabel gold từ ví dụ | Không được dùng. Train-only hard mining vẫn cần matched replay/steps và threshold audit; ≥2 errors không có chứng cứ ưu tiên hơn one-error group. |
| Swap consistency/counterfactual augmentation | Có thể xem sau train-only position-bias diagnostic;14/374 R17 reversal không đủ lý do ưu tiên reversal-only. Đảo thứ tự input không đồng nghĩa lỗi R1↔R2 gốc; symmetry violation chưa được đo. |

Các hướng trên không bị loại chỉ vì ngoài KD, cũ hoặc phức tạp. Chúng chưa vượt qua relevance/artifact/fit/budget gate cho mục tiêu hiện tại.

## Bibliography và trạng thái verification

Các mô tả ablation đã có trong D1 để tài liệu tự chứa lập luận. Danh sách này cung cấp authors, year, venue, URL/DOI và repository; không phải claim reproduce.

**P1 — Hsieh et al.,2023.** Cheng-Yu Hsieh, Chun-Liang Li, Chih-Kuan Yeh, Hootan Nakhost, Yasuhisa Fujii, Alexander Ratner, Ranjay Krishna, Chen-Yu Lee, Tomas Pfister. *Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes*. Findings of ACL 2023,pp 8003–8017. **Peer-reviewed; proceedings/PDF và author repo đã mở.**
[Proceedings/DOI 10.18653/v1/2023.findings-acl.507](https://aclanthology.org/2023.findings-acl.507/);
[PDF](https://aclanthology.org/2023.findings-acl.507.pdf);
[Author code](https://github.com/google-research/distilling-step-by-step).
Relevant: §3.2 explicit multi-task loss; §4.4/Table 2 vs single concatenated task. Không chứng minh LF của SUDO thua RAT.

**P2 — Wang et al.,2025 (preprint 2024).** Wei Wang, Zhaowei Li, Qi Xu, Yiqing Cai, Hang Song, Qi Qi, Ran Zhou, Zhida Huang, Tao Wang, Li Xiao. *QCRD: Quality-guided Contrastive Rationale Distillation for Large Language Models*. EMNLP 2025,pp 14334–14345. **Peer-reviewed; proceedings/PDF/ablation đã mở; author repo chưa truy cập được.**
[Proceedings/DOI 10.18653/v1/2025.emnlp-main.724](https://aclanthology.org/2025.emnlp-main.724/);
[PDF](https://aclanthology.org/2025.emnlp-main.724.pdf);
[Repo nêu trong paper](https://github.com/wwangweii/QCRD_example).
Relevant: Table 4 cumulative ED/NK/QJ; không tách riêng CPU context repair và không cung cấp Kaggle throughput.

**P3 — Hinton, Vinyals, Dean,2015.** Geoffrey Hinton, Oriol Vinyals, Jeff Dean. *Distilling the Knowledge in a Neural Network*. arXiv 1503.02531; metadata ghi NIPS 2014 Deep Learning Workshop. **Preprint/workshop reference; không gọi là main-conference peer-reviewed paper. PDF đã đọc.**
[arXiv/DOI 10.48550/arXiv.1503.02531](https://arxiv.org/abs/1503.02531);
[PDF](https://arxiv.org/pdf/1503.02531).
Relevant: temperature soft targets+hard-label objective; experiments MNIST/acoustic model. Không có author repository được xác minh trong review này.

**P4 — Xia et al.,2024.** Mengzhou Xia, Sadhika Malladi, Suchin Gururangan, Sanjeev Arora, Danqi Chen. *LESS: Selecting Influential Data for Targeted Instruction Tuning*. ICML 2024,PMLR 235,pp 54104–54132. **Peer-reviewed; proceedings, author paper PDF và repo đã mở.** Proceedings-linked raw PDF lỗi truy cập; dùng arXiv v3 ghi ICML 2024 để đọc nội dung.
[Proceedings](https://proceedings.mlr.press/v235/xia24c.html);
[PDF](https://arxiv.org/pdf/2402.04333);
[Author code](https://github.com/princeton-nlp/LESS).
Relevant: §3 variable-length/Adam-aware gradients, Appendix H/Table 13 cosine vs raw inner product. E4 là approximation, không full LESS.

**P5 — Wang et al.,2023.** Peifeng Wang, Zhengyang Wang, Zheng Li, Yifan Gao, Bing Yin, Xiang Ren. *SCOTT: Self-Consistent Chain-of-Thought Distillation*. ACL 2023 Long Papers, pp 5546–5558. **Peer-reviewed; proceedings/PDF và author repo đã mở.**
[Proceedings/DOI 10.18653/v1/2023.acl-long.304](https://aclanthology.org/2023.acl-long.304/);
[PDF](https://aclanthology.org/2023.acl-long.304.pdf);
[Author code](https://github.com/wangpf3/consistent-CoT-distillation).
Relevant: §3 counterfactual objective, §4.5–4.7 faithfulness/model size/interventions. Prediction quality và faithfulness là hai mục tiêu riêng.

**P6 — Chen et al.,2024.** Xin Chen, Hanxian Huang, Yanjun Gao, Yi Wang, Jishen Zhao, Ke Ding. *Learning to Maximize Mutual Information for Chain-of-Thought Distillation*. Findings ACL 2024,pp 6857–6868. **Peer-reviewed; proceedings/PDF và linked author repo đã mở.**
[Proceedings/DOI 10.18653/v1/2024.findings-acl.409](https://aclanthology.org/2024.findings-acl.409/);
[PDF](https://aclanthology.org/2024.findings-acl.409.pdf);
[Author code](https://github.com/xinchen9/cot_distillation_ACL2024).
Relevant: §3 coupling objective; Tables 4–5 pooling/KL comparisons. Không reproduce theoretical MI claim hoặc map nó sang E5 CE bridge.

**P7 — Chen et al.,2023.** Hongzhan Chen, Siyue Wu, Xiaojun Quan, Rui Wang, Ming Yan, Ji Zhang. *MCC-KD: Multi-CoT Consistent Knowledge Distillation*. Findings EMNLP 2023,pp 6805–6820. **Peer-reviewed; proceedings/PDF và author repo đã mở.**
[Proceedings/DOI 10.18653/v1/2023.findings-emnlp.454](https://aclanthology.org/2023.findings-emnlp.454/);
[PDF](https://aclanthology.org/2023.findings-emnlp.454.pdf);
[Author code](https://github.com/homzer/MCC-KD).
Relevant: Table 3 development-set ablations,3 seed averages; không khẳng định portability cho 0.6B/1.7B 2 T4.

**P8 — Gu et al.,2024.** Yuxian Gu, Li Dong, Furu Wei, Minlie Huang. *MiniLLM: Knowledge Distillation of Large Language Models*. ICLR 2024. **Peer-reviewed; official proceedings PDF và publication/code pointer đã đối chiếu; không chạy repo.**
[Official PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/8ac015d409635f196f9e3e9dcfb9a94e-Paper-Conference.pdf);
[Author code pointer](https://github.com/microsoft/LMOps/tree/main/minillm).
Relevant: §3.4/Table 4 ablate length normalization/Teacher-mix/single-step; optimization stability quan trọng. Không khuyến nghị nguyên method trước Kaggle fit.

**P9 — Agarwal et al.,2024.** Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, Piotr Stanczyk, Sabela Ramos, Matthieu Geist, Olivier Bachem. *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes*. ICLR 2024. **Peer-reviewed status xác nhận trong PDF; PDF đã đọc; OpenReview page bị challenge, repo không được verify.**
[Paper PDF](https://arxiv.org/pdf/2306.13649);
[OpenReview record](https://openreview.net/forum?id=3zKtaqxLhW).
Relevant: self-generated trajectories và Teacher distribution feedback; không đồng nghĩa offline aspect candidate KD.

**P10 — Zhang et al.,2025.** Chen Zhang, Qiuchi Li, Dawei Song, Zheyu Ye, Yan Gao, **Yan Hu theoPDF**. *Towards the Law of Capacity Gap in Distilling Language Models*. ACL 2025 Long Papers, pp 22504–22528. **Peer-reviewed; proceedings/PDF đã mở.** ACL metadata hiện ghi tác giả cuối “Yao Hu”; PDF ghi “Yan Hu”, nên giữ discrepancy rõ.
[Proceedings/DOI 10.18653/v1/2025.acl-long.1097](https://aclanthology.org/2025.acl-long.1097/);
[PDF](https://aclanthology.org/2025.acl-long.1097.pdf);
[Repo nêu trong PDF, chưa audit](https://github.com/GeneZC/MiniMA).
Relevant: scaling study trên nhiều model/data scales; không chứng minh Teacher-size effect trong gold-conditioned SUDO text supervision với IDs khác nhau.

**P11 — Ko et al.,2025.** Jongwoo Ko, Tianyi Chen, Sungnyun Kim, Tianyu Ding, Luming Liang, I ly a Zharkov, Se-Young Yun. *DistiLLM-2: A Contrastive Approach Boosts the Distillation of LLMs*. ICML 2025,PMLR 267,pp 31044–31062.
[Proceedings](https://proceedings.mlr.press/v267/ko25a.html).
**Chỉ metadata/proceedings abstract đã verify; chưa đủPDF/ablation/codeverification để recommend.** Ghi để phân biệt candidate hiện đại với methods đã review đầy đủ, không xếp ngang shortlist.

### Điều kiện thành công chung

Một experiment có giá trị nếu tách được component contribution hoặc bác bỏ hypothesis với control hợp lệ. GainF 1 không được hứa trước. Quality tốt hơn, KL thấp hơn, format đúng hơn hoặc bridgeaccurate hơn đều chưa đủ tự chứng minh main joint prediction tốt hơn. Nếu validation không tăng, ghi điều đã kiểm và dừng ở bước tối thiểu; không mở unlimitedsweeps hoặc dùng test để cứu hypothesis.

