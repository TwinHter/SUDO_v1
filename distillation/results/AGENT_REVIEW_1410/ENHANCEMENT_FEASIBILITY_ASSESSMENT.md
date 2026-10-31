# Đánh giá enhancement cho pipeline SUDO hiện tại

Ngày: 14/10/2026. Đánh giá độc lập dựa trên bốn tài liệu trong AGENT_REVIEW_1410, reviewer package và nguồn công bố gốc đối chiếu bên dưới. Không sửa notebook/dataset, không chạy generation/training.

## 1. Phạm vi và cách đọc

Distillation là trọng tâm, nhưng adaptation/phương pháp hỗ trợ pipeline vẫn được xét. Các hướng trùng nhau được gộp: LESS với E4; bridge trong E5 với CasCoD-inspired. **Label-distribution KD E3 và soft-token KD không gộp** vì khác loại phân phối, artifact và chi phí. Bảng chính gồm 14 nhóm; bảng dự phòng bao phủ các hướng còn lại được review nhắc tới.

Điều kiện hiện tại:

- 3.320 train pairs; 420 validation; 410 test. Main task luôn đủ bốn labels, giữ split/gold/evaluation MISSING.
- Teacher evidence text và Student checkpoints đã có. JSONL/generation_nll không chứa posterior labels hoặc full logits.
- Student Qwen3-0.6B/1.7B QLoRA; Kaggle 2×T4. Hai GPU DDP không cộng VRAM; phải xét peak trên từng GPU.
- Có runtime lịch sử nhưng chưa có benchmark của enhancement mới. Không khẳng định thời gian hoặc VRAM chính xác trước pilot.
- R17 có 258/374 lỗi SAME↔direction; SAME không hiếm trong Gold. Evidence mất intensity/scope là observation định tính, chưa có prevalence toàn corpus.
- Gain riêng của Teacher supervision chưa được tách khỏi Gold replay/extra updates. Control là một phần chi phí thực của enhancement.

**Độ khó code**: sửa data builder/loss đơn giản hay phải thay trainer/scorer/alignment. **Độ khó train**: precompute/generation, VRAM, lượt forward/backward, stages, resume và tổng số arms. Không đồng nhất hai loại này.

**Mức phù hợp**:

- **Cao**: nhắm đúng một weakness hoặc hypothesis hiện có, có đường tích hợp và kiểm chứng với artifacts/resources hiện tại.
- **Có điều kiện**: cơ chế có lý do nhưng thiếu artifact, signal, chất lượng hoặc feasibility measurement quan trọng.
- **Thấp lúc này**: overhead lớn, lệch loại supervision/task, hoặc chưa có evidence cho bottleneck nhắm tới.

Đây là mức phù hợp triển khai, **không phải dự đoán mức tăng F1**. Trừ các prerequisite correctness, chưa có enhancement nào được chứng minh cải thiện SUDO.

## 2. Đánh giá 14 nhóm enhancement chính

| ID / hướng | Code | Train trên Kaggle | Phù hợp hiện tại | Cần thêm gì / blocker | Quyết định |
|---|---|---|---|---|---|
| **A1. E1: section-normalized label/evidence loss** | Trung bình | **Dễ**; không thêm Teacher stage, gần số forwards cũ | **Cao cho Label-First**, không tự là improvement cho Rationale | Masks đúng causal shift; CE và hệ số từng section; coefficient-matched control. Rationale đã per-example normalize | Nên thử sớm nếu câu hỏi là auxiliary strength; không coi code cũ chưa normalize hoặc đã chứng minh evidence dominate |
| **A2. E2: context-preserving evidence** | Trung bình | **Dễ–trung bình**; CPU transform trước, target dài hơn; repair cần Teacher stage | **Cao, có quality gate** | Source offsets, xử lý chunk không liên tục, audit modifier/negation/aspect scope và token cap | Audit nhỏ trước; nếu transform giữ thêm thông tin hữu ích thì train. Không mở clause mù hoặc regenerate cả corpus |
| **A3. Token Cleaning** | Trung bình | **Dễ–trung bình**; base/reference scoring tuần tự; warm-up nếu cần | **Có điều kiện**, đáng pilot | Reference hợp lệ, token-score masks, random-mask control; reference đã thuộc train có thể làm score thiên lệch ghi nhớ | Không đặt mặc định #1. Pilot xem mask có bỏ modifier/negation/rare useful tokens không; Gold CE không bị mask |
| **A4. Curriculum theo difficulty, TAPIR-inspired** | Dễ–trung bình | **Dễ–trung bình**; scoring Student rồi schedule, không cần Teacher mới | **Có điều kiện** | Difficulty proxy; lịch trộn; cùng IDs và tổng exposure. NLL cao có thể do noise, không phải knowledge hữu ích | Ưu tiên sau khi supervision đủ tốt; thử ordering-only trước. Không triển khai full TAPIR judge/task expansion |
| **A5. E5 / CasCoD-inspired train-only bridge** | Trung bình | **Dễ–trung bình** cho branch nhỏ; tăng examples hoặc forwards | **Cao về câu hỏi auxiliary–main coupling; có điều kiện về evidence** | Chốt evidence-only hay reviews+evidence; informative evidence; extra-Gold/presence controls; đo main x-only performance | Nhánh đáng thử nếu evidence đủ để suy labels. Không thay main joint task/inference |
| **A6. E4 / LESS-inspired utility selection** | **Khó** | **Trung bình–khó**; per-example backward/sketch stage | **Có điều kiện** | Proxy checkpoint, joint-Gold train anchors, gradient sketches; stability qua checkpoint/projection; random selection control | Để sau hướng nhẹ. Pool 8B V3 1.683/quota 1.423 chỉ còn 260 ID headroom; pilot quota nhỏ có control cùng quota |
| **A7. E3: offline label-distribution KD** | **Khó** | **Trung bình–khó**; Teacher candidate scoring + Student differentiable scoring | **Có điều kiện**, là nhánh soft KD hợp lý | No-gold Teacher label signal chưa đo; multi-token/EOS scoring, length bias, schedule; Student nhiều passes | Pilot Teacher signal và cost trước. Aspect-level auxiliary KD, không exact joint distribution |
| **A8. Sparse Logit Sampling / soft-token KD offline** | **Khó** | **Trung bình–khó**; Teacher token scoring + cache + Student KD | **Có điều kiện** | Same prompt/prefix/token alignment, valid proposal/weights, cache; làm rõ KD trên label positions hay evidence positions | Nhánh mới đáng xét sau pilot. Labels joint serialized là một lựa chọn; không cần enumerate 256 outputs |
| **A9. TAID** | Khó | **Khó hiện tại**; trung bình–khó khi có backend phù hợp | **Có điều kiện, chưa ưu tiên ngay** | Teacher logits đủ support, Student-current target interpolation, scheduler; capacity/difficulty gap chưa được chứng minh ở SUDO | So với fixed KD trước. Sparse forward-KD cache không tự đủ exact TAID |
| **A10. AdaKD** | Khó | **Khó hiện tại**; trung bình–khó sau backend KD | **Có điều kiện** | Token difficulty/temperature/focusing state; logits đủ để tính phân phối nhiệt độ mới | Có thể thử IDTS riêng sau fixed KD. Không gọi scalar generation_nll là tín hiệu đủ |
| **A11. DistiLLM skew-divergence, loss-only** | Trung bình–khó | **Khó hiện tại**; trung bình khi backend đã ổn | **Có điều kiện** | Teacher probabilities, mixture-support computation; control cùng cache/prefix/CE | Đáng so divergence sau khi soft targets đã có signal. Không gọi loss-only là full DistiLLM hoặc thừa hưởng speedup paper |
| **A12. QCRD-inspired offline contrastive evidence** | Khó | **Trung bình–khó**; tạo/verify negatives rồi train | **Có điều kiện** | Positive đủ tốt; negatives thật sự sai nội dung; validator/judge chưa được xác nhận; ranking/contrastive loss | Để sau. Student-generated không tự là negative; khác phrasing không tự là sai |
| **A13. MI-CoT-inspired task coupling** | **Khó** | **Trung bình–khó**; paired views/forwards, alignment và activation overhead | **Có điều kiện** | Decoder-only adaptation, pooling/projection, paired batching; coupling có thể collapse hoặc ép tasks giống nhau | Bridge đơn giản là phép thử trước hợp lý. Không coi hidden projection là exact paper MI objective |
| **A14. DistiLLM-2-inspired episodic Student feedback** | **Khó** | **Khó**; generate Student → Teacher score/verify → continue | **Có điều kiện nhưng chưa phù hợp để bắt đầu** | Feedback artifacts, scoring/verification đáng tin, schedule, controls; static cache không exact on-policy | Xem vòng sau khi một soft/contrastive branch có signal. Bắt đầu một batch nhỏ thay online liên tục |

Độ khó trên là của adaptation được review đề xuất, không phải kết luận method nguyên bản chạy được trên Kaggle. Full TAPIR/CasCoD/LESS/QCRD/MI/TAID/on-policy systems có thể đắt hoặc thay behavior nhiều hơn.

## 3. Những điều cần sửa trong cách xếp hạng của review

### 3.1. Token Cleaning không mặc định là lựa chọn phù hợp nhất

Nó thuận lợi vì reuse text/checkpoint và có thể score tuần tự. Nhưng score mức cải thiện NLL đo learnability, không trực tiếp đo evidence correctness hoặc support cho SAME/R1/R2. Evidence SUDO ngắn; bỏ một từ negation/intensity có thể bỏ chính thông tin cần học. Token vẫn nằm trong context nên việc mask loss không tự giảm forward time. Nếu chỉ labels/keywords dễ được reference ghi nhớ, mask có thể thiên lệch.

Vì vậy nên kiểm score/mask trên một subset trước, rồi so full auxiliary và random mask cùng retention. Không cần phủ nhận hướng này; cũng không nên xếp #1 chỉ vì paper mới hoặc code loss-mask nhẹ.

### 3.2. E1 là phép thử sạch, không phải kết luận loss cũ sai

LF hiện đã normalize weighted CE theo example. Hệ số label thực thay theo số label/evidence tokens; E1 thay nó bằng hệ số section cố định. Điều này kiểm một hypothesis về coupling/scaling. Rationale đã normalize từng task example nên không tự hưởng cùng patch. Phải giữ/ghi Gold coefficient để tránh quy gain do Gold scale thành evidence improvement.

### 3.3. E2 nhắm đúng vấn đề, nhưng có thể làm target tệ hơn

Evidence dài thêm không chắc tốt hơn. Clause expansion có thể đem keyword của aspect khác, generic praise hoặc thông tin không cần vào target. Source grounding không đủ cho aspect relevance. Low-priority noncontiguous chunks khó map về một đoạn duy nhất. Cần quality/length gate và fallback; không đổi gold hoặc bỏ main Gold pair.

### 3.4. Bridge trong hai file chưa là cùng implementation

E5 ở plan dùng evidence-only → labels; research extended đề xuất (reviews,evidence) → labels. Bản đầu buộc đọc evidence nhưng có thể không đủ thông tin hoặc học NONE shortcut; bản sau giữ ngữ cảnh nhưng có thể bỏ qua evidence. Cả hai chỉ được gọi thành công nếu task chính reviews-only cải thiện. Không dùng Teacher gold-conditioned evidence ở test input chính.

### 3.5. Label KD và token KD là hai lựa chọn khác nhau

E3 cache số candidate scores nhỏ nhưng scoring/training candidate có thể tốn nhiều passes; conditional task là từng aspect. Soft-token KD cần xử lý vocabulary/cache phức tạp hơn, nhưng có thể score dưới joint serialized label prefixes. Token-level teacher forcing không đồng nghĩa full joint distribution đã được distill. Không có thứ tự chi phí chắc chắn giữa hai nhánh trước pilot.

### 3.6. TAID/AdaKD/skew-KL chưa chỉ là “thêm một loss”

Backend logits/probabilities là prerequisite lớn nhất. Importance samples dành cho forward KD không tự tính chính xác nonlinear mixture losses hoặc nhiệt độ tùy ý. Full logits có thể tốn storage; Top-K/tail là approximation cần đặt tên và kiểm riêng. Khi backend tồn tại, sửa objective có thể vừa phải; hiện tại tổng dự án vẫn khó.

## 4. Các hướng dự phòng/nguyên bản còn được nhắc tới

| Hướng | Code / train | Phù hợp hiện tại | Đánh giá |
|---|---|---|---|
| **SelecTKD-inspired token gate** | Trung bình–khó / trung bình–khó | Có điều kiện | Cần Teacher verify/score tokens và đánh giá ảnh hưởng gate. Gold CE phải giữ; không coi confidence là semantic correctness. Preprint không tự có mức chứng cứ như đã reproduce |
| **Local Naturalness / local-step scoring** | Trung bình / trung bình | **Thấp** | Paper nhắm reasoning dài có step transitions; evidence SUDO là short chunks, ít cấu trúc step để khai thác |
| **Offline Top-K + fused chunked KL** | Khó / phụ thuộc backend | **Thấp lúc này**, có thể cao sau profiling | Optimization hệ thống, không chữa semantic supervision. Xác nhận KD backend là bottleneck và compatibility T4/QLoRA trước |
| **Full SCOTT** | Khó / khó | Thấp ở dạng nguyên bản | Counterfactual rationale/answer và rationale-dependent prediction khác contract hiện tại. Dependence diagnostic hoặc bridge nhỏ phù hợp hơn; không giả wrong answer thành correct Gold |
| **Full MCC-KD** | Khó / khó | Thấp lúc này | Cần nhiều rationale hợp lệ và answer-distribution consistency. Hiện không có alternative evidence pool/soft targets phù hợp |
| **Full CasCoD với rationale trước answer ở inference** | Trung bình–khó / trung bình–khó | Có điều kiện, thấp hơn bridge train-only lúc này | Thay latency và behavior inference. Chỉ xét nếu chủ động chấp nhận pipeline hai bước, không so như cùng direct-label inference |
| **Full TAPIR** | Khó / khó | Thấp lúc này | Judge/task expansion/multiple rounds khác ordering-only adaptation; thêm data và nhiều stages khó tách effect |
| **Full LESS** | Khó / khó | Thấp lúc này | Gradient/optimizer-aware trajectories/precompute lớn hơn cosine proxy. Không cần để làm pilot utility selection |
| **Full QCRD / full MI module** | Khó / khó | Thấp lúc này | Tạo nhiều rationales/negatives/judge hoặc architecture-specific coupling; artifacts và portability chưa xác nhận |
| **Full DistiLLM / DistiLLM-2** | Khó / khó–rất khó | Thấp lúc này | Generation buffers/feedback/objectives/rounds nhiều hơn adaptation loss-only/episodic; chi phí và fit chưa đo |
| **MiniLLM / on-policy GKD** | Khó / rất khó | Thấp lúc này | Rollouts, Teacher feedback, training stabilization và session/resume phức tạp; short-label task chưa có evidence cần cơ chế đắt này |
| **Hidden-state/layer matching KD** | Khó / khó | Thấp lúc này | Phải tạo hidden-state artifact hoặc Teacher online, chọn layers/token alignment và projections; text JSONL không đủ |
| **Latent reasoning** | Khó / khó–rất khó | Thấp lúc này | Thêm representation/decoding/training mechanism; short structured evidence không tự là latent reasoning supervision |
| **Teacher assistant trung gian** | Khó / khó | Có lý do lý thuyết nhưng thấp lúc này | Thêm model/stage; chưa có causal capacity-gap evidence và budget/control tương ứng |
| **Fine-tune Teacher** | Khó / khó | Thấp lúc này | Teacher hiện chỉ generation/scoring; thêm training lớn trước khi semantic/prompt/task utility được đo là đổi nhiều biến |
| **Teacher ensemble / nhiều judge online / expansion nhiều vòng** | Khó / khó–rất khó | Thấp lúc này | Tăng scoring/generation và conflict resolution. Có thể thí nghiệm mix text trên common IDs rẻ hơn, nhưng không chứng minh full ensemble đáng làm |
| **Exact 256-candidate joint KD** | Khó / khó–rất khó | Task alignment cao, feasibility thấp | 4^4 completions/pair; cần scoring/gradients/batching khác aspect KD. Không bắt buộc enumerate để giữ main joint Gold task |
| **Train-only Hard distillation** | Trung bình–khó / trung bình–khó | Có điều kiện | Reuse checkpoint/Teacher, mine trên train; same Gold exposure/budget controls; giữ joint 4 labels. Review chưa chứng minh hard set là bottleneck chính, không thay threshold đã có chỉ từ test histogram |
| **Swap consistency / counterfactual augmentation** | Trung bình / dễ–trung bình | Có điều kiện | Swap giữ R1↔R2, SAME/MISSING bất biến nếu input đảo thật và serializer đúng. Đo position-bias/consistency trên train/val trước; ít reversal không tự chứng minh không có position bias |
| **Regenerate Teacher toàn corpus** | Dễ–trung bình / **đắt về generation** | Chưa có đủ justification | Chỉ làm khi audit cho thấy lỗi phổ biến và prompt mới sửa được. Targeted repair rẻ hơn; giữ dữ liệu gốc để so |
| **Tăng context/model/epochs đơn thuần** | Dễ / có thể đắt | Không phải enhancement chính có cơ chế rõ | Label-prompt audit fit 1536; cần kiểm auxiliary targets trước kết luận cap thiếu. Không mặc định tăng budget sẽ chữa SAME boundary |
| **Mine hard từ test / relabel Gold từ cảm nhận ví dụ** | Không xếp độ khó | **Không dùng** | Data leakage/đổi mục tiêu; không phải enhancement hợp lệ |

Các paper hỗ trợ mechanisms, không chứng minh nguyên bản hoặc adaptation chạy được trên Kaggle SUDO. Phần “full method” được liệt kê riêng để không nhầm bản nhẹ với bản tái hiện đầy đủ.

## 5. Thứ tự tôi đề xuất

1. **Prerequisite:** seed/cache/masks/raw outputs/resume theo review cần được inspect và sửa nếu issue còn tồn tại. Đây không phải enhancement học mới, nhưng cần trước ablation. Không kết luận historical metrics sai từ các finding này.
2. **Pilot E2 trên artifacts:** kiểm một subset có giữ intensity/negation/scope tốt hơn mà không làm sai aspect hoặc quá dài không. Đây là gate ít tốn GPU; chưa phải full training.
3. **Control + một treatment text-only:**
   - LF: E1 là phép thử loss có chi phí thấp và control rõ; E2 là lựa chọn nếu audit cho thấy context loss đáng kể.
   - Rationale: không áp E1 như một fix thiếu normalization; ưu tiên E2 hoặc bridge có informative evidence.
   - Token Cleaning là candidate cạnh tranh khi reference/mask pilot tốt, không tự đứng đầu.
4. **Bridge hoặc curriculum:** chọn theo hypothesis. Bridge kiểm auxiliary–main coupling; curriculum kiểm ordering/learnability. Không bật cả hai đồng thời lần đầu.
5. **Một soft-KD branch:** E3 label distribution hoặc sparse soft-token KD, pilot Teacher no-gold signal, alignment và cost. Teacher gold-conditioned evidence quality không dự đoán classification-distribution quality.
6. **Sau fixed KD có signal:** so TAID, AdaKD hoặc skew loss trên cùng backend; chọn một trước.
7. **Utility selection/contrastive/feedback/coupling sâu:** chỉ thêm nếu quality/likelihood tốt nhưng main task còn yếu và budget/precompute phù hợp.

Không bắt buộc chạy mọi mục hoặc cùng thứ tự nếu pilot bác bỏ hypothesis. Tôi ưu tiên **E2 quality pilot + E1 hoặc bridge treatment**, không mặc định curriculum/cleaning/soft KD sẽ thắng. Một treatment phải đi kèm control đủ để phân biệt gain từ method với extra Gold/updates.

## 6. Pilot và tiêu chí dùng chung

- Static/smoke checks rồi 64–128 train examples để đo scoring/training peak mỗi T4, runtime, cache bytes và finite gradients; không dùng pilot nhỏ để dự đoán gain F1.
- So Student0.6B trước khi mở 1.7B nếu câu hỏi method transfer cho phép; kết quả 0.6B không tự chứng minh 1.7B cũng hưởng lợi.
- Log selected unique IDs, repeated slots, Gold exposure, effective optimizer steps và task/token groups. Ratio hoặc loss weight không bằng gradient share.
- Validation vẫn reviews→joint labels không có gold/Teacher evidence làm input chính. Theo dõi Macro-class/Macro-aspect F1, SAME P/R, per-aspect MISSING diagnostics, pair-exact và runtime.
- Chốt practical gates trước training; confirmation nhiều seeds khi feasible. Không dùng test errors để chọn masks/negatives/selection/schedule.
- Tổng cost gồm scoring/warm-up/generation, treatment, controls và confirmation. Review giả định một run0.6B3epochs khoảng3–4,5h nhưng chưa đo enhancement mới; không dùng số đó cam kết session/quota. Khi dùng cả hai T4, allocated GPU-hours là 2×wall-hours, khác utilization.

## 7. Nguồn đối chiếu

Đã mở các trang nguồn công bố/abstract sau để đối chiếu tên và mechanism chính. Không audit toàn bộ official code/PDF hoặc reproduce các paper trong lần đánh giá này. Chấm feasibility là suy luận triển khai trên pipeline/artifacts SUDO, không phải benchmark của các nguồn.

- Token scoring/selection và reference: [Token Cleaning, ICML 2025](https://proceedings.mlr.press/v267/pang25a.html).
- Rationale→answer decomposition: [CasCoD, EMNLP 2024](https://aclanthology.org/2024.emnlp-main.875/).
- Task-aware curriculum nguyên bản: [TAPIR, Findings EMNLP 2024](https://aclanthology.org/2024.findings-emnlp.350/).
- Gradient-based data selection: [LESS, ICML 2024](https://proceedings.mlr.press/v235/xia24c.html).
- Sparse vocabulary KD: [Sparse Logit Sampling, ACL 2025](https://aclanthology.org/2025.acl-long.885/).
- Distribution interpolation: [TAID, ICLR 2025](https://arxiv.org/abs/2501.16937).
- Adaptive difficulty/temperature: [AdaKD, AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/view/40701).
- Divergence và off-policy sampling: [DistiLLM, ICML 2024](https://proceedings.mlr.press/v235/ko24c.html).
- Contrastive Teacher/Student-generated data: [DistiLLM-2, ICML 2025](https://proceedings.mlr.press/v267/ko25a.html).
- Contrastive rationale/quality: [QCRD, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.724/).
- Rationale/label coupling: [MI-CoT, Findings ACL 2024](https://aclanthology.org/2024.findings-acl.409/).
- Teacher token verification: [SelecTKD, preprint](https://arxiv.org/abs/2510.24021).
- Long reasoning step selection: [Local Scoring, preprint](https://arxiv.org/abs/2510.03988).
- KD system optimization: [Offline Top-K/Fused KL, preprint](https://arxiv.org/abs/2608.03796).
- Counterfactual reasoning dependence: [SCOTT, ACL 2023](https://aclanthology.org/2023.acl-long.304/).
- Multiple-rationale consistency: [MCC-KD, Findings EMNLP 2023](https://aclanthology.org/2023.findings-emnlp.454/).
- On-policy distillation: [MiniLLM](https://arxiv.org/abs/2306.08543), [GKD](https://arxiv.org/abs/2306.13649).

Full TAID/AdaKD/contrastive systems cần kiểm official implementation và pilot cụ thể trước khi gọi runnable/reproducible trên Kaggle.
