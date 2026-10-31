# Research mở rộng: giúp Student học từ Teacher tốt hơn

Ngày đối chiếu: 14/10/2026. Phạm vi: các cơ chế tổng quát có thể bổ sung vào pipeline distillation; ưu tiên adaptation dễ hoặc trung bình cho Student QLoRA trên Kaggle 2 × T4. Đây là đề xuất nghiên cứu, chưa phải kết quả thí nghiệm mới.

## 1. Kết luận cần giữ đúng

Review trước **chưa xác lập Student là nguyên nhân chính**. Kết quả còn khác pool, exposure và cấu hình; chưa có matched gold-only control. Teacher 14B và 8B đổi thứ tự giữa Rationale và Label-First. Giả thuyết thích hợp hơn là **Student chưa tận dụng hiệu quả một phần tín hiệu Teacher**, với ba nguyên nhân có thể cùng tồn tại: tín hiệu chưa đủ tốt, mục tiêu auxiliary chưa nối hiệu quả với dự đoán chính, hoặc phân phối Teacher khó học đối với Student.

Các phương pháp dưới đây kiểm tra ba khả năng đó. Không dùng keyword về beer, trọng số riêng cho palate/taste, luật chữa nhãn của SUDO hay danh sách test IDs. Adapter của dataset chỉ cung cấp input, gold target, auxiliary target và token masks; cơ chế học dùng lại được cho dataset khác.

Evidence hiện tại là văn bản Teacher sinh khi biết gold. Scalar generation_nll **không thay thế logits hoặc posterior nhãn**. Vì vậy, nghiên cứu được chia theo khả năng triển khai: dùng text/checkpoint sẵn có; cần score Teacher offline; hoặc cần thêm phản hồi từ Student.

## 2. Xếp hạng ưu tiên triển khai

Thứ hạng xét chi phí, mức tương thích với pipeline và khả năng kiểm tra giả thuyết. **Không phải xếp hạng mức tăng F1 dự đoán**, cũng không phải xếp hạng chất lượng học thuật. Độ khó là của adaptation đề xuất, không mặc định là độ khó tái hiện toàn bộ paper.

| Hạng | Hướng và nghiên cứu nền | Độ khó | Artifact cần thêm | Lý do ưu tiên / điều kiện |
|---:|---|---|---|---|
| 1 | Token Cleaning — ICML 2025 | Dễ nếu có checkpoint reference; trung bình nếu phải warm-up | Điểm token từ base/reference Student | Thay đổi supervision trực tiếp, reuse Teacher text, không thêm inference |
| 2 | Curriculum theo năng lực Student — TAPIR, Findings EMNLP 2024 | Dễ cho scheduling; bản gốc khó hơn | Điểm difficulty train và lịch exposure | Kiểm tra trình tự học; cần control cùng tổng exposure |
| 3 | Evidence→answer bridge — CasCoD, EMNLP 2024 | Dễ–trung bình | Task phụ mới từ text hiện có | Nối auxiliary với nhãn; train-only bridge là adaptation, gain chưa được bảo đảm |
| 4 | Offline soft-token KD — Sparse Logit Sampling, ACL 2025 | Trung bình, phụ thuộc Teacher scoring | Cache phân phối hoặc sampled vocab targets | Thêm tín hiệu mềm mà text imitation không có |
| 5 | Gradient utility selection — LESS, ICML 2024 | Trung bình | Gradient sketch LoRA và gold anchor | Chọn evidence theo utility với tác vụ chính, không chỉ likelihood |
| 6 | TAID — ICLR 2025 | Trung bình nếu backend logits phù hợp; nếu không thì khó | Teacher logits đủ support cho nội suy | Trực tiếp xử lý độ khó chuyển từ Student sang Teacher |
| 7 | AdaKD — AAAI 2026 | Trung bình nếu có logits phù hợp | Difficulty token, temperature và state | Điều chỉnh KD theo trạng thái Student; không phải mọi loss đều hưởng lợi lớn |
| 8 | Skew-KL loss — DistiLLM, ICML 2024 | Trung bình sau backend logits | Teacher probabilities và loss mới | Thử objective trước khi thêm vòng rollout |
| 9 | Contrastive rationale — QCRD, EMNLP 2025 | Trung bình cho bản offline | Positive/negative evidence có chất lượng được kiểm tra | Học phân biệt evidence hữu ích và sai; khâu tạo negative quyết định |
| 10 | Coupling giữa hai task — MI-CoT, Findings ACL 2024 | Trung bình | Paired task outputs và alignment loss | Có căn cứ cho việc nối hai task; chuyển sang decoder QLoRA cần kiểm chứng |
| 11 | Phản hồi Student theo đợt — DistiLLM-2, ICML 2025 | Trung bình–khó | Một đợt Student responses, Teacher scoring/verification | Xử lý mismatch giữa dữ liệu Teacher và hành vi Student; giữ cho vòng sau |

**Khuyến nghị đầu tiên:** thử riêng hạng 1–3 trên cùng baseline. Hạng 4 là một nhánh độc lập để mở soft KD. Sau khi có backend logits, TAID là lựa chọn tiếp theo đáng chú ý. Không ghép toàn bộ phương pháp ngay từ lần chạy đầu.

## 3. Từng hướng: bằng chứng, adaptation và phép kiểm tra

### 3.1. Token Cleaning: chọn token auxiliary có ích

**Nghiên cứu:** Pang và cộng sự, *Token Cleaning: Fine-Grained Data Selection for LLM Supervised Fine-Tuning*, ICML 2025. Điểm token là loss base trừ loss reference; chọn token có điểm cao. Table 1, LLaMA-3.2-3B: full-token AVG 49.87, fixed cleaning 51.98, self-evolving 53.00. Đây là SFT, không phải thử nghiệm SUDO. [Paper](https://proceedings.mlr.press/v267/pang25a.html) · [PDF](https://arxiv.org/pdf/2502.01968) · [Code](https://github.com/UCSC-REAL/TokenCleaning).

**Adaptation đề xuất:** score evidence target bằng base Student và một reference Student đã warm-up; load hai checkpoint tuần tự. Dùng điểm `s_t = NLL_base(t) − NLL_reference(t)` để tạo mask loss cho auxiliary. Giữ nguyên văn bản trong context, chỉ thay token đóng góp loss. Gold target đầy đủ vẫn được học trên mọi example.

Tái sử dụng checkpoint cũ giúp giảm chi phí nhưng checkpoint đó đã thấy toàn bộ train có thể tạo bias ghi nhớ. Thử nghiêm túc nên dùng một warm-up train subset hoặc reference được tạo theo quy trình cố định. Nếu dùng checkpoint cũ để pilot, ghi rõ giới hạn này. Cả control và treatment phải bắt đầu từ cùng initialization hoặc cùng checkpoint continuation; không cho treatment nhận thêm warm-up mà control không có.

**Control:** full auxiliary; random token mask cùng lượng token được giữ; cleaning mask. Bắt đầu một retention ratio cố định, chẳng hạn 60% theo thiết lập paper, rồi chọn bằng validation nếu cần. Ratio là hyperparameter tổng quát, không phải tỷ lệ noise đã biết. Không mask gold label CE.

**Rủi ro:** điểm cải thiện likelihood không chứng minh token đúng nghĩa hay hỗ trợ nhãn. Filtering loss không tự giảm transformer forward cost vì sequence vẫn giữ nguyên. Nếu chỉ auxiliary NLL tốt hơn mà label F1 không tăng, chưa đạt mục tiêu distillation.

### 3.2. Curriculum theo năng lực: điều chỉnh khi nào Student học tín hiệu

**Nghiên cứu:** Yue và cộng sự, TAPIR, *Distilling Instruction-following Abilities of Large Language Models with Task-aware Curriculum Planning*, Findings EMNLP 2024. Bản gốc dùng judge đánh giá chênh chất lượng Student–Teacher và mở rộng instruction theo task. Table 5: multi-round 70K đạt AlpacaEval 7.80; single-round 70K là 7.05. [Paper/PDF](https://aclanthology.org/2024.findings-emnlp.350/) · [Code](https://github.com/alibaba/EasyNLP/tree/master/examples/tapir/).

**Adaptation nhẹ:** chỉ thay scheduler trên auxiliary pool hiện có. Dùng response NLL của Student sau warm-up làm difficulty proxy; normalize theo token để tránh chọn theo độ dài. Chia quantile difficulty và tăng dần mức tiếp xúc với nhóm khó, đồng thời vẫn trộn một phần các nhóm khác. Gold task có mặt ở mọi giai đoạn.

Đây là **competence scheduling lấy cảm hứng từ TAPIR**, không tái hiện judge, task expansion hay toàn bộ TAPIR. Bản gốc không phải quy tắc giản đơn “sắp NLL từ thấp đến cao”. Hard target có thể khó vì noise, không vì chứa kiến thức tốt hơn.

**Control:** random order và curriculum phải dùng cùng IDs, cùng số lần mỗi target xuất hiện, cùng optimizer steps và tổng Gold exposure. Hoán vị thứ tự với exposure cố định là thí nghiệm đầu rõ nhất. Nếu thêm sampling trọng số, đó là một nhánh khác cần control cùng ngân sách, không gộp vào kết luận về ordering.

**Rủi ro:** toàn bộ easy→hard không có mixing có thể gây quên; lịch tốt nhất chưa biết. Paper dùng instruction-following quy mô khác, không cho phép dự đoán mức gain ở short evidence.

### 3.3. Evidence→answer bridge: buộc evidence tham gia việc dự đoán

**Nghiên cứu:** Dai và cộng sự, CasCoD, *Improve Student’s Reasoning Generalizability through Cascading Decomposed CoTs Distillation*, EMNLP 2024. Bản gốc học `x→r` và `(x,r)→y`, rồi cũng sinh rationale trước answer lúc inference. §5.2 cho thấy bản hai forward tốt hơn bản single-forward trên các dataset thử. [Paper/PDF](https://aclanthology.org/2024.emnlp-main.875/) · [Code](https://github.com/C-W-D/CasCoD).

**Adaptation phù hợp pipeline hiện tại:** giữ tác vụ chính `x→y_joint`; bổ sung tác vụ train-only `(x,r_teacher)→y_joint`. Dùng một task prefix tổng quát để phân biệt bridge, giữ toàn bộ gold target và không thay task chính bằng prediction từng aspect. Nếu dùng Rationale pipeline, đã có `x→r`; bridge bổ sung đường nối từ evidence tới nhãn. Nếu dùng Label-First, bridge giúp kiểm tra một quan hệ mà evidence đứng sau labels không cung cấp trong cùng forward.

**Hai lựa chọn cần phân biệt:** train-only bridge giữ inference trực tiếp nhưng phụ thuộc khả năng transfer qua shared parameters; đầy đủ CasCoD thay inference thành hai bước và tăng latency. Không gọi train-only bridge là tái hiện CasCoD. Thử train-only trước vì phù hợp mục tiêu gắn thêm module.

**Control:** thêm lượng gold replay tương đương thay vì bridge; giữ optimizer budget và Gold exposure. Có thể thêm bridge với evidence bị shuffle giữa example làm negative control cho việc Student thực sự sử dụng nội dung. Đây chỉ là control chẩn đoán, không phải evidence negative dùng để huấn luyện chính.

**Rủi ro:** Teacher evidence biết gold có thể chứa dấu vết nhãn. Bridge có thể học shortcut hoặc train–inference mismatch; cần kiểm tra held-out input không có Teacher evidence. Không dùng gold-conditioned evidence của validation/test làm đầu vào inference chính rồi so với baseline x-only.

### 3.4. Sparse Logit Sampling: bổ sung soft-token KD offline

**Nghiên cứu:** Anshumann và cộng sự, *Sparse Logit Sampling: Accelerating Knowledge Distillation in LLMs*, ACL 2025. Paper chỉ ra Top-K truncation gây bias và đề xuất importance sampling vocabulary. Đây là cơ chế học KD với gradient estimator, không chỉ nén cache. [Paper/PDF](https://aclanthology.org/2025.acl-long.885/).

**Adaptation:** Teacher score response positions offline, rồi unload Teacher trước khi train Student. Teacher và Student phải nhận **cùng prompt và cùng target prefix** ở positions so sánh. Với nhãn, dùng full serialized joint target; không đổi sang bốn câu hỏi aspect riêng. Không cho Teacher biết gold trong user prompt rồi diễn giải kết quả thành khả năng dự đoán nhãn từ input.

Teacher forcing các gold label tokens đã đứng trước vị trí hiện tại là bối cảnh train hợp lệ; điều đó khác đưa cả gold answer vào prompt trước vị trí cần dự đoán. Nếu score evidence trong Label-First, cả hai bên cùng thấy label prefix, nhưng KD đó vẫn là evidence-conditional learning, không phải posterior nhãn.

Cho `v_k ~ q`, có thể ước lượng forward-KD cross-entropy bằng:

`L_KD ≈ −(1/K) Σ_k [p_T(v_k)/q(v_k)] log p_S(v_k)`.

Khi `q=p_T`, trọng số bằng 1. Full-support proposal và đúng trọng số rất quan trọng; lấy Top-K rồi chuẩn hóa lại không tương đương. Giữ count của token được sampling nhiều lần. Student vẫn cần normalization trên vocabulary; cache sparse không tự loại chi phí LM head.

**Control:** hard CE; CE + sampled forward KD; random/naive truncated cache nếu cần chẩn đoán estimator. Trước hết kiểm tra trên một subset nhỏ so với full Teacher probabilities. K và temperature chọn trên validation. Đây là KD autoregressive token dưới các prefix đã score, **không phải đầy đủ joint distribution trên mọi tổ hợp nhãn**.

**Rủi ro / chi phí:** Teacher 8B/14B scoring là stage GPU mới, chưa có timing cho trường hợp này. Quantized Teacher cho phân phối xấp xỉ Teacher gốc; phải ghi rõ precision. Cache sample cố định có thể tăng variance hoặc overfit; refresh chỉ khi có lý do, không mặc định cần Teacher online.

### 3.5. LESS-inspired utility: chọn evidence theo lợi ích cho Gold task

**Nghiên cứu:** Xia và cộng sự, *LESS: Selecting Influential Data for Targeted Instruction Tuning*, ICML 2024. LESS dùng low-rank gradient similarity, xét Adam và độ dài instruction để chọn dữ liệu cho năng lực mục tiêu. [Paper](https://proceedings.mlr.press/v235/xia24c.html) · [Code](https://github.com/princeton-nlp/LESS).

**Adaptation:** lấy gradient sketch trên LoRA parameters của auxiliary example và gold anchor examples từ train. Score mức alignment của auxiliary gradient với gradient tác vụ chính; dùng selection hoặc bounded weight cho auxiliary. Cơ chế tổng quát chỉ cần định nghĩa main loss và auxiliary loss; không dùng luật riêng cho SUDO.

Để giữ lựa chọn trung bình, bắt đầu offline tại một hoặc vài checkpoints; không tính per-example gradients mọi update. Anchor chỉ từ train; validation dành cho chọn hyperparameters, test không tham gia mining. Nếu chỉ dùng cosine gradients một checkpoint mà bỏ Adam-aware trajectory, gọi là LESS-inspired, không gọi exact LESS.

**Control:** random subset cùng số target và độ dài/token budget; NLL-based selection; gradient selection. Giữ mọi gold examples. Điểm này trả lời câu hỏi trực tiếp hơn likelihood: evidence có hướng update phù hợp tác vụ chính hay không.

**Rủi ro:** thêm backward để tạo sketches, memory/runtime chưa đo trên T4; utility cục bộ thay đổi khi Student học. Negative cosine là xung đột tại checkpoint đó, không phải chứng minh Teacher evidence sai.

### 3.6. TAID: đưa mục tiêu từ Student tới Teacher dần dần

**Nghiên cứu:** Shing và cộng sự, *TAID: Temporally Adaptive Interpolated Distillation for Efficient Knowledge Transfer in Language Models*, ICLR 2025. Mục tiêu trung gian `p_t=softmax((1−t)stopgrad(z_S)+t z_T)`, loss `KL(p_t || p_S)`; t được cập nhật theo tiến độ. [Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e664650506f1cf2b4696df892147c06e-Abstract-Conference.html) · [PDF](https://arxiv.org/pdf/2501.16937) · [Code](https://github.com/SakanaAI/TAID).

**Adaptation:** bảo vệ Gold CE, thêm TAID ở một nhóm response positions có Teacher logits. Đây là lựa chọn đáng thử nếu kiểm tra cho thấy Student khó khớp Teacher distribution. Ban đầu chọn một schedule t có kiểm soát; so với fixed Teacher-target KD trước khi áp dụng adaptive update đầy đủ.

**Điều kiện quan trọng:** exact softmax nội suy cần Teacher logits đủ vocabulary support. Cache importance samples dành cho forward KD ở 3.4 **không tự triển khai exact TAID**. Full-logit subset pilot, Teacher score online tuần tự, hoặc coarse Top-K + tail approximation là những backend khác nhau. Approximation phải được đặt tên và kiểm tra riêng.

**Control:** cùng cache, cùng response positions, CE + fixed forward KD so với CE + TAID. Thay backend và loss cùng lúc sẽ làm mất khả năng quy kết gain. Stop-gradient trên Student side của target phải đúng.

**Rủi ro:** tại t=0 hai phân phối giống nhau nên KD gradient bằng 0; không để scheduler đứng mãi ở đó. Nội suy không chữa Teacher supervision sai. Vì resource chưa xác nhận, hạng “trung bình” có điều kiện, không phải cam kết fit 2 T4.

### 3.7. AdaKD: token difficulty, temperature và focusing

**Nghiên cứu:** Xie và cộng sự, *LLM-Oriented Token-Adaptive Knowledge Distillation*, AAAI 2026. IDTS dùng temperature thấp cho token khó, cao cho token dễ; LATF điều chỉnh focusing. Ablation Qwen2-7B→1.5B/RKD: baseline 37.03, IDTS 38.55, LATF 37.07, kết hợp 39.01. Một so sánh FKD chỉ tăng 26.56→26.63. [Paper](https://ojs.aaai.org/index.php/AAAI/article/view/40701) · [PDF](https://arxiv.org/pdf/2510.11615) · [Code](https://github.com/SassyRong/AdaKD).

**Adaptation:** sau khi có backend probabilities, thử IDTS riêng trước, rồi mới LATF. Difficulty theo Student–Teacher distributions được cập nhật lúc Student học; giữ Gold CE không bị gate. Architecture/scale Qwen 1.5B gần hướng Student hiện tại là dấu hiệu tương thích, chưa chứng minh kết quả cho QLoRA SUDO.

**Điều kiện:** temperature khác nhau cần logits hoặc phân phối đủ để tính lại; một Top-K cache đã normalized tại temperature cố định không đủ tái hiện chính xác. Có thể pilot full logits ở response subset; nếu dùng vài temperature cache hoặc coarse distribution, đó là adaptation cần đo sai số.

**Control:** fixed-temperature KD; IDTS; IDTS + LATF, cùng cache và budget. Không mặc định “hard token thì tăng temperature”: paper này đề xuất chiều ngược lại. LATF-only có gain rất nhỏ trong ablation nêu trên nên không xếp token dropping thành lựa chọn mặc nhiên tốt nhất.

**Rủi ro:** token khó có thể do Teacher sai; focusing quá mạnh làm học noise. Zero loss weight không mặc định tiết kiệm forward compute.

### 3.8. DistiLLM: thử skew divergence trước rollout

**Nghiên cứu:** Ko và cộng sự, *DistiLLM: Towards Streamlined Distillation for Large Language Models*, ICML 2024. Paper kết hợp skew divergence với adaptive off-policy Student outputs. Một loss là `SKL = KL(p_T || αp_T + (1−α)p_S)`. [Paper](https://proceedings.mlr.press/v235/ko24c.html) · [PDF](https://arxiv.org/pdf/2402.03898) · [Code](https://github.com/jongwooko/distillm).

**Adaptation:** lấy phần loss trước, so với forward KD trên cùng response-prefix cache. Giữ Gold CE và chưa thêm Student generation buffer. Đây là loss-only adaptation, không phải toàn bộ DistiLLM; cũng không thừa hưởng speedup của rollout system trong paper.

**Điều kiện:** hỗn hợp probabilities trong denominator là phi tuyến. Không thay exact SKL/SRKL bằng công thức cho sampled forward CE ở 3.4 rồi giữ nguyên tên phương pháp. Dùng full probabilities ở pilot hoặc xác định rõ coarse-support loss approximation.

**Control:** cùng Student, cache, positions và CE coefficient; chỉ đổi divergence. α là hyperparameter, không suy α tốt ở paper sẽ tốt ở đây. Không cần thử hàng loạt divergences trước khi xác nhận soft-target backend đáng tin.

### 3.9. QCRD: evidence tốt và evidence sai có kiểm chứng

**Nghiên cứu:** Wang và cộng sự, *QCRD: Quality-guided Contrastive Rationale Distillation for Large Language Models*, EMNLP 2025. Positive denoising, Student-generated negatives và quality judge được kết hợp. Table 4/SVAMP: baseline 65.5; thêm positive extension 67.0; thêm negative 68.5; thêm judge 69.0. [Paper/PDF](https://aclanthology.org/2025.emnlp-main.724/).

**Adaptation vừa sức:** tạo một batch Student evidence offline; xác minh bằng Teacher hoặc một validator có khả năng đánh giá nội dung. Chỉ dùng negative có lỗi nội dung được xác nhận. Giữ positive Teacher evidence đã kiểm tra; thêm pairwise ranking/contrastive auxiliary objective bên cạnh Gold CE. Nếu dùng fixed judge scores và một lần generation, gọi là QCRD-inspired offline adaptation; pairwise margin loss cũng là lựa chọn của adaptation, không phải exact loss paper.

Negative không đồng nghĩa với “khác văn phong Teacher” hoặc “Student sinh”. Một cách diễn đạt khác nhưng đúng phải được chấp nhận. Không dùng mọi Teacher8B/14B disagreement làm cặp đúng–sai khi chưa xác minh. Pure shuffle là control dễ, không thay thế semantic negatives.

**Control:** thêm positive-only cùng budget trước; sau đó thêm validated negatives. Cần tách hiệu quả thêm dữ liệu khỏi hiệu quả contrastive objective. Báo cáo chất lượng validator và số negatives được chấp nhận.

**Rủi ro:** đôi khi một câu đúng cần nhiều evidence hợp lệ; tiêu chuẩn judge sai gây triệt tiêu tín hiệu tốt. Phải thêm generation/verification stage nên đứng sau các hướng dùng artifacts sẵn có.

### 3.10. Coupling hai tác vụ: nối representation/output thay vì chỉ cộng CE

**Nghiên cứu:** Chen và cộng sự, *Learning to Maximize Mutual Information for Chain-of-Thought Distillation*, Findings ACL 2024. Bản gốc nối output distributions của label và rationale qua softmax/max reduction. T5-base: SVAMP DSS 65.50, phương pháp 68.00; e-SNLI 89.51→89.50. [Paper/PDF](https://aclanthology.org/2024.findings-acl.409/).

**Adaptation:** tạo paired main/auxiliary views cho cùng train example, thêm alignment objective nhỏ và bảo vệ main CE. Có thể thử output-level pooling gần paper, hoặc projection của Student hidden representations để tránh giữ logits toàn sequence. Hidden projection là adaptation khác, không gọi exact MI loss của paper.

**Control:** paired đúng so với paired shuffle; CE hai task không coupling so với có coupling. Paired batching cùng model sẽ thêm activation/forward cost; thử subset trước. Gradient cosine trên LoRA có thể dùng chẩn đoán để biết alignment có giúp main task hay chỉ làm hai task giống nhau.

**Rủi ro:** decoder-only QLoRA khác T5 encoder–decoder. Alignment có thể ép hai nhiệm vụ mất thông tin riêng hoặc gây collapse. Không suy objective thực nghiệm này là bảo đảm Student reasoning, hay là phép đo MI chính xác.

### 3.11. DistiLLM-2: phản hồi từ chính hành vi Student

**Nghiên cứu:** Ko và cộng sự, *DistiLLM-2: A Contrastive Approach Boosts the Distillation of LLMs*, ICML 2025. Bản gốc kết hợp Teacher/Student generated data, contrastive objectives và curriculum; có ablations cho các thành phần. [Paper](https://proceedings.mlr.press/v267/ko25a.html) · [Full text](https://arxiv.org/html/2503.07067v2) · [Code](https://github.com/jongwooko/distillm-2).

**Adaptation tiết kiệm:** sau một checkpoint, sinh một batch Student responses trên train, Teacher verify/score offline, rồi tiếp tục distill. Teacher và Student không cần resident đồng thời trong stage train. Một đợt feedback tránh hệ thống online liên tục nhưng vẫn cho supervision gần hành vi Student hơn Teacher-only text.

**Control:** 2 × 2 giữa data source và objective nếu muốn quy kết: static data + baseline loss; feedback data + baseline loss; static data + contrastive loss; feedback data + contrastive loss. Nếu ngân sách chỉ đủ hai arms, giữ loss cố định và kiểm tra giá trị feedback trước.

**Rủi ro:** Student responses không mặc nhiên là negatives; Teacher gold-conditioned regeneration không phải no-gold scoring. Một batch cache cố định không phải exact on-policy KD suốt training. Stage generation và verification làm hướng này trung bình–khó, chưa phải lựa chọn mở đầu trên Kaggle.

## 4. Các hướng đã xem nhưng để dự phòng

| Hướng | Tình trạng đối chiếu | Quyết định |
|---|---|---|
| SelecTKD, arXiv:2510.24021 | Đọc preprint 2025; chưa xác nhận venue qua nguồn hội nghị truy cập được | Teacher Top-K gate có thể làm offline; thử downweight auxiliary trước hard-drop. Không gọi là publication hội nghị đã xác minh |
| Local Naturalness / The Signal is in the Steps, arXiv:2510.03988 | Preprint; local-step scoring cho reasoning dài | Evidence ngắn có thể không có nhiều locality để khai thác; không ưu tiên trước Token Cleaning |
| Offline Top-K + fused chunked KL, arXiv:2608.03796 | Preprint 2026; optimization hệ thống | Chỉ xem khi profiling xác nhận bottleneck. Không chuyển benchmark H200 thành kỳ vọng T4 |
| Latent reasoning, hidden-layer Teacher matching, Teacher assistant | Có thể giảm mismatch nhưng cần thêm module/model/alignment | Khó hơn phạm vi ưu tiên; chưa có lý do vượt các baseline nhẹ |
| Teacher fine-tuning, nhiều Teacher/judge online, multi-round expansion lớn | Tăng budget và thay nhiều biến | Để sau; không cần để thử các adaptation ở hạng 1–5 |

Tham khảo dự phòng: [SelecTKD](https://arxiv.org/abs/2510.24021), [Local Naturalness](https://arxiv.org/abs/2510.03988), [offline/fused KL](https://arxiv.org/abs/2608.03796). Việc mới hơn không tự làm một preprint phù hợp hơn paper đã được kiểm chứng.

## 5. Thiết kế module tổng quát để gắn vào distillation

Một interface dùng lại được:

```text
Example: input x, full gold target y, optional teacher auxiliary r
Adapter: render main/auxiliary/bridge prompts, return target-group masks
Signal scorer: token quality, sample difficulty, utility sketch, optional soft targets
Scheduler: select/order auxiliary examples within an explicit exposure budget
Objective: Gold CE + auxiliary objective + optional KD/coupling
Evaluator: task metric + auxiliary diagnostics + resource measurements
```

Dataset adapter mô tả schema và serializer. Scorer, scheduler và objective không chứa tên aspect, từ khóa domain hoặc exceptions theo IDs. Hướng joint-label hiện tại là một cấu hình của serializer, không bị thay bằng independent heads chỉ vì tiện cho scoring.

Một objective nền để diễn đạt các nhánh:

`L = L_gold_joint + λ L_aux + β L_KD + γ L_bridge_or_coupling`.

Lần chạy đầu chỉ bật **một** thay đổi so với baseline. Normalize từng group theo active target tokens, log số token/target và hệ số. Đây là cấu trúc adaptation đề xuất, không phải khẳng định notebook hiện tại thiếu per-example normalization. Không dùng hệ số token-loss làm ước lượng gradient contribution.

**Tương thích cache:**

| Cache / artifact | Dùng được cho | Không tự đủ cho |
|---|---|---|
| Teacher evidence text | Cleaning, curriculum, bridge, utility selection | Exact logit KD |
| Teacher generation_nll scalar | Một diagnostic của response đã sinh | Posterior nhãn / distribution vocabulary |
| Importance-sampled vocab targets | Estimator forward KD đúng proposal/weight | Exact TAID, skew-KL, temperature tùy ý |
| Full response-position Teacher logits | TAID, AdaKD, divergence comparisons nếu tokenizer/prefix tương thích | Mọi Student rollout prefix chưa score |
| Top-K + tail mass | Coarse-distribution approximations được đặt tên rõ | Full-vocabulary exact equivalence |

## 6. Feasibility Kaggle: phần nào thật sự nhẹ

Pipeline lịch sử đã chạy Student QLoRA trên 2 T4. Điều đó hỗ trợ feasibility của các nhánh Student-only; **không chứng minh Teacher scoring mới, full-logit cache hay paired forwards fit cùng cấu hình**. DDP không cộng hai VRAM thành một vùng nhớ chung.

- **Cleaning/curriculum:** score Student offline, load base/reference tuần tự. Cache chủ yếu điểm/masks, không cần Teacher mới. Warm-up mới phải tính vào budget.
- **Bridge/MI/QCRD:** tăng target views hoặc forward passes. Sequence/activation budget cần pilot; không suy loss đơn giản là runtime bằng baseline.
- **Soft KD:** Teacher offline một stage, Student stage sau. Kiểm tra tokenizer IDs, prompt rendering, causal shift và logit positions trước khi score toàn pool.
- **TAID/AdaKD/skew-KL:** ngoài loss, backend distribution quyết định memory/storage. Có thể pilot full logits chỉ tại response positions cần thiết rồi quyết định có scale được không.

Ví dụ **minh họa**, không phải số lượng token/vocabulary đã đo của SUDO: 100.000 scored positions, vocabulary 150.000, fp16 full logits cần khoảng **30 GB** raw. Sampled cache K=64, mỗi token ID int32 và weight fp32 cần khoảng **51,2 MB** raw, chưa tính metadata. Sparse giảm Teacher cache mạnh nhưng không khiến mọi loss nonlinear tính được chính xác.

Pilot dùng 64–128 train examples và một số training updates ngắn để đo peak VRAM, wall time, cache bytes, numerical agreement và cache-key correctness. Pilot này đánh giá feasibility, không đủ để dự đoán F1 gain. Không extrapolate throughput của A100/H200 trong papers sang T4.

## 7. Lộ trình thí nghiệm có thể trả lời câu hỏi

**Trước khi thử phương pháp:** sửa seed/cache provenance theo review cũ; giữ evaluator hiện tại và full Gold targets. Chốt một Student/Teacher/pool và một câu hỏi so sánh. Không dùng test để chọn thresholds, negatives hoặc curriculum.

**Vòng text-only:**

1. Baseline hiện tại có budget/exposure được ghi rõ; thêm matched gold-only/replay control để xác định gain distillation.
2. Token Cleaning so với full auxiliary và random mask cùng retention.
3. Curriculum so với random order cùng IDs và exposure.
4. Bridge so với gold replay cùng lượng supervision/budget.

Ba treatment không ghép nhau ở vòng đầu. Nếu hạn chế quota, chạy baseline và Token Cleaning trước; reference quality yếu thì bridge hoặc curriculum là nhánh dự phòng hợp lý. LESS tiếp theo nếu evidence likelihood tốt hơn nhưng task metric không cải thiện.

**Vòng soft KD:** thử offline sampled forward KD sau khi xác minh Teacher prefix và tokenizer. Nếu cho gain ổn, dựng backend đủ support và so TAID với fixed KD trên cùng cache/positions. AdaKD IDTS hoặc skew-KL là các lựa chọn thay thế ở vòng sau, không mở cả ba đồng thời.

**Vòng feedback:** QCRD/episodic DistiLLM-2 chỉ khi có validator/Teacher scoring đáng tin và budget tạo artifacts. Ưu tiên một batch trước hệ thống cập nhật online.

**Đánh giá:** dùng primary metric đã chốt, đồng thời báo joint pair-exact để phát hiện gain lệch một phần nhãn. So paired predictions, cluster uncertainty theo reviewer nếu giữ split hiện tại. Auxiliary NLL/KL, gradient alignment và quality checks là diagnostics, không thay label metrics. Chọn hyperparameters bằng validation; test dành cho cấu hình đã chốt. Lặp seeds cho shortlist sau pilot; một seed chỉ là screening.

Claim “module tổng quát” đến từ thiết kế không hardcode domain. Claim “đã cải thiện generalization ngoài SUDO” cần một dataset/task độc lập; chưa có thí nghiệm đó thì chưa đưa ra claim.

## 8. Quyết định đề xuất

**Làm trước Token Cleaning, curriculum và train-only evidence bridge; mở soft-token KD offline như nhánh tiếp theo.** Đây là các phép thử tách biệt cho signal selection, learning order, auxiliary–main coupling và soft knowledge transfer. **TAID là hướng đáng chú ý nhất khi muốn kiểm tra capacity/difficulty gap**, nhưng chỉ sau khi backend logits đủ và chi phí đã được đo. AdaKD có tính thích ứng tốt nhưng ablation cho thấy gain phụ thuộc base loss; không nên coi đó là phương án chắc chắn thắng.

Không có số gain SUDO mới trong báo cáo này. Các số trong papers là bằng chứng cho cơ chế ở setting gốc; thứ hạng là đánh giá triển khai của người review, không phải kết quả benchmark chung giữa các phương pháp.

## 9. Bibliography chính

| Nghiên cứu | Tác giả | Venue đã xác nhận |
|---|---|---|
| Token Cleaning | Jinlong Pang, Na Di, Zhaowei Zhu, Jiaheng Wei, Hao Cheng, Chen Qian, Yang Liu | ICML 2025; PMLR 267 |
| TAPIR | Yuanhao Yue, Chengyu Wang, Jun Huang, Peng Wang | Findings EMNLP 2024; DOI 10.18653/v1/2024.findings-emnlp.350 |
| CasCoD | Chengwei Dai, Kun Li, Wei Zhou, Songlin Hu | EMNLP 2024; DOI 10.18653/v1/2024.emnlp-main.875 |
| Sparse Logit Sampling | Anshumann, Mohd Abbas Zaidi, Akhil Kedia, Jinwoo Ahn, Taehwak Kwon, Kangwook Lee, Haejun Lee, Joohyung Lee | ACL 2025; DOI 10.18653/v1/2025.acl-long.885 |
| LESS | Mengzhou Xia, Sadhika Malladi, Suchin Gururangan, Sanjeev Arora, Danqi Chen | ICML 2024; PMLR 235 |
| TAID | Makoto Shing, Kou Misaki, Han Bao, Sho Yokoi, Takuya Akiba | ICLR 2025 |
| AdaKD | Xurong Xie, Zhucun Xue, Jiafu Wu, Jian Li, Yabiao Wang, Xiaobin Hu, Yong Liu, Jiangning Zhang | AAAI 2026; DOI 10.1609/aaai.v40i40.40701 |
| DistiLLM | Jongwoo Ko, Sungnyun Kim, Tianyi Chen, Se-Young Yun | ICML 2024; PMLR 235 |
| QCRD | Wei Wang, Zhaowei Li, Qi Xu, YiQing Cai, Hang Song, Qi Qi, Ran Zhou, Zhida Huang, Tao Wang, Li Xiao | EMNLP 2025; DOI 10.18653/v1/2025.emnlp-main.724 |
| MI-CoT | Xin Chen, Hanxian Huang, Yanjun Gao, Yi Wang, Jishen Zhao, Ke Ding | Findings ACL 2024; DOI 10.18653/v1/2024.findings-acl.409 |
| DistiLLM-2 | Jongwoo Ko, Tianyi Chen, Sungnyun Kim, Tianyu Ding, Luming Liang, Ilya Zharkov, Se-Young Yun | ICML 2025; PMLR 267 |

Nguồn nội bộ cho bối cảnh, chưa thay đổi: SUDO_REVIEW_ANALYSIS.md và SUDO_ENHANCEMENT_PLAN.md cùng reviewer package gốc. Nguồn công khai cho từng cơ chế được liên kết ở từng mục; adaptation và thứ hạng là đề xuất của báo cáo này.
