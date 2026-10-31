> Dọn bản trùng ngày 16/10/2026: sáu notebook từng đính kèm đã được đối chiếu SHA-256 với bản tại `../../experiments/` và xoá bản trùng theo xác nhận. Tài liệu review bên dưới là snapshot ngày 13/10; ZIP reviewer gốc vẫn được giữ.

# 00 — Bối cảnh và yêu cầu AI review

## Cách dùng bộ báo cáo

Prompt điều khiển được người dùng dán riêng vào AI chat, không nằm trong review package. Đính kèm năm report 00–04; nếu có notebook files thì dùng chúng để đối chiếu active code. Ưu tiên phương pháp distillation bổ sung từ nghiên cứu gần đây đã xác minh, phù hợp dữ liệu/tài nguyên và phân loại theo độ khó; tuning hyperparameters là phần phụ.

Gửi đồng thời cả năm file Markdown cho model AI:

1. 00_REVIEW_CONTEXT.md: bài toán, cách đánh giá, định danh runs và câu hỏi review.
2. 01_DATA_TEACHER_IMPLEMENTATION.md: đặc trưng input, Teacher supervision, prompt/output thật và logic code.
3. 02_STUDENT_RESULTS_ERRORS.md: đầy đủ số liệu 17 runs, từng aspect/class, confusion, epoch, input/output diagnostics, chi phí và ví dụ prediction.
4. 03_FINDINGS_AND_EXPERIMENTS.md: kết luận có bằng chứng, điểm yếu, confounds và thí nghiệm cải thiện.
5. 04_TASK_DATASET_NOTEBOOKS.md: định nghĩa bài toán, dataset chi tiết, notebook roles và cơ chế Rationale/Label-First V2/V3 đã đối chiếu code.

## Notebook code đi kèm và phạm vi review

Folder còn chứa sáu notebook để AI inspect code trực tiếp sau khi đọc các report:

| Notebook | Vai trò |
|---|---|
| SUDO_Teacher_Supervision_V2.ipynb | Teacher generation/validator của contract Evidence V2. |
| SUDO_Teacher_Supervision_V3.ipynb | Teacher multi-span evidence V3, validator và retry/resume. |
| SUDO_Student_Distillation_V2.ipynb | Student Rationale V2: label task + separate evidence task. |
| SUDO_Student_Distillation_V3.ipynb | Student Rationale V3 với revalidation và priority sampling. |
| SUDO_Student_LabelFirst_V2.ipynb | Label-First V2: combined target, token weights và sampling. |
| SUDO_Student_LabelFirst_V3.ipynb | Label-First V3: multi-span format và high/low unique sampling. |

Đọc năm report trước để có task/data/metrics context, sau đó đối chiếu active function/call path trong notebooks. Các bản code trong package đã được kiểm tra giống bản hiện tại của workspace; chúng không tự chứng minh mọi historical run dùng cùng source snapshot. Những settings hoặc provenance thiếu đã được đánh dấu trong report.

Bộ này đủ để review kết quả, code hiện tại, điểm yếu và kế hoạch thí nghiệm. Nó không phải bundle để tái chạy training: không chứa full raw dataset/model weights/checkpoints. Các sample và thống kê cần phân tích đã nằm trực tiếp trong report; notebook input paths là config, không phải yêu cầu AI tải dữ liệu bên ngoài.

Prompt điều khiển được người dùng dán riêng trong chat, không nằm trong archive. Giữ evaluation/MISSING semantics; không tự sửa notebook chỉ để phù hợp với suy đoán trong report.

Các filename chỉ để xác định phần tài liệu đã đính kèm, không phải yêu cầu truy cập file ngoài. Bản này không chứa checkpoint hoặc raw dataset. Các mẫu review cần thiết đã được trích đầy đủ trong nội dung.

## Yêu cầu dành cho AI phân tích

- Phân biệt observation, implementation đã inspect, giả thuyết và kết luận nhân quả. Mỗi nhận xét phải chỉ ra run/bảng/mẫu cụ thể trong các file đính kèm.
- Phân tích riêng appearance, aroma, palate, taste; R1/R2/SAME; và lỗi liên quan MISSING theo semantics đã mô tả. Không thay metric semantics để làm F1 tốt hơn.
- Bài toán chính luôn predict đủ bốn targets. Không đề xuất đổi sang chỉ predict một aspect mà bỏ objective chính.
- Teacher nhận gold để sinh evidence; không nhầm Teacher generation với Teacher fine-tuning hoặc Teacher classification accuracy.
- Không kết luận model lớn/nhỏ hơn tốt hơn nếu còn khác dataset IDs, coverage, fraction, weights, epochs hoặc budget. Số examples không tự động bằng unique pair coverage.
- Không coi Invalid=0 là bằng chứng toàn bộ raw generation đúng format/EOS. Không coi source grounding là semantic correctness.
- Không invent probability/confidence, exact hyperparameters thiếu metadata hoặc actual unique IDs chưa được lưu.
- Tuning/chọn checkpoint bằng validation; không dùng các ví dụ lỗi test làm training hard samples hoặc làm tiêu chí chọn Teacher.
- Cuối cùng đề xuất một số ít thí nghiệm ưu tiên, mỗi thí nghiệm thay một yếu tố, có control/budget rõ và tiêu chí thành công trước khi chạy.

## Các câu hỏi cần trả lời

1. Vì sao Teacher 14B không cải thiện đồng đều so với 8B? Có bằng chứng nào ở mỗi aspect, data population hoặc loss/sampling?
2. Vì sao 0.6B Label-First V2/8B gần ngang 1.7B? Có thật sự tốt hơn không, xét class trade-off, validation và uncertainty?
3. Output contract V2/V3 thay đổi điều gì về supervision, token length và quan hệ với inference?
4. Joint 4-label accuracy đang hạn chế ở đâu? Aspect/class nào cần ưu tiên và vì sao?
5. Điểm yếu nào đã chứng minh, điểm nào thiếu dữ liệu? Cần log thêm gì?
6. Những thí nghiệm nào có giá trị cao nhất để cải thiện distillation mà không gây comparison confounds?

Đây là một phần của bộ báo cáo SUDO để AI review, cập nhật 13/10/2026. Toàn bộ bằng chứng cần dùng được viết trực tiếp trong các Markdown đính kèm; không có hyperlink hay yêu cầu mở dataset/notebook/checkpoint. Chỉ dùng các con số và nội dung đã ghi; thông tin thiếu được đánh dấu, không suy đoán. R01–R17 là mã run thống nhất trong cả năm file.

## 1. Phương pháp và mức độ chắc chắn

- **Đã đo:** số liệu tính trực tiếp từ CSV, Teacher JSONL, predictions, manifest/checkpoint metadata. 17 runs được tính lại độc lập bằng evaluator baseline; mọi test sample hash khớp 410/410, Macro F1/Micro F1/accuracy khớp metrics gốc đến sai số <1e-12.
- **Đã inspect:** behavior trong notebook hiện tại. Code hiện tại không tự động chứng minh mọi historical run dùng đúng cùng snapshot; chỉ dùng loss policy/settings được lưu để đối chiếu lịch sử.
- **Dẫn chứng nội dung:** trích nguyên evidence/review, ghi ID, split và nguồn. Nhận xét sai aspect chỉ áp dụng ví dụ cụ thể; không tự động gọi toàn bộ corpus lỗi semantic.
- **Chưa xác định:** quan hệ nhân quả Teacher size → F1, effect riêng của 110 low samples, actual unique auxiliary IDs của V2 khi không lưu selection manifest, biến thiên giữa nhiều seed, correctness của explanation/evidence Student sinh. Không invent confidence hoặc probability.

Các số **F1 là tỷ lệ [0,1]**. Chênh lệch “điểm” là **điểm phần trăm**: 0.01 F1 = 1 điểm. Các bảng kết quả dùng run gần nhất cho cùng cấu hình, trừ bảng lịch sử ghi đầy đủ 17 runs.

### Kết luận có bằng chứng để định hướng đọc

- Teacher 14B **không kém đồng loạt**: point estimate thấp hơn ở 4/4 Label-First, cao hơn ở 3/4 Rationale. Phần 8 có CI và các confound.
- 0.6B Label-First V2/8B **gần hòa 1.7B**, không cao nhất tuyệt đối V2; per-class cho thấy SAME bù lại R1 thấp hơn.
- V2 có evidence NONE/gold không nhất quán và khác coverage/population; V3 giải quyết presence consistency nhưng grounding chưa bảo đảm đúng aspect.
- Macro F1 tốt nhất và pair-exact tốt nhất thuộc **hai cấu hình khác nhau**. Phần 7.6/7.7 phân tích mục tiêu đủ bốn targets.
- Input 1536 **không thiếu cho các label prompts hiện tại được audit**. Tăng context cap không phải hướng cải thiện có bằng chứng ở đây.
- Evidence Student sinh **chưa được đánh giá trực tiếp**; chất lượng extraction và contribution của Teacher phải có thí nghiệm riêng.

### 1.1. Dữ liệu và tài liệu được đối chiếu

Báo cáo sử dụng ba split SUDO (train/validation/test), bốn bộ Teacher Evidence V2/V3, kết quả predictions của 17 runs Student, metadata checkpoints và code hiện tại của bốn notebook Rationale/Label-First V2/V3. Tất cả số liệu và ví dụ cần đọc đã được đưa trực tiếp vào báo cáo; reviewer không cần tải dataset hoặc mở notebook để theo dõi nội dung.

Đặc trưng dataset: mỗi input là hai review bia của cùng một người; target gồm bốn aspect appearance, aroma, palate, taste. Các split lần lượt có 3.320 / 420 / 410 pairs. Chi tiết phân phối và độ dài ở phần 3.

| Teacher data | Loại output | Số records dùng được trong pool | Đặc trưng |
|---|---|---|---|
| Qwen3-8B V2 | Evidence một phrase/review/aspect | 2.563 | Source-grounded; còn NONE/gold inconsistency |
| Qwen3-14B V2 | Evidence một phrase/review/aspect | 1.272 | Coverage thấp hơn, lệch MISSING hơn; có recovery records |
| Qwen3-8B V3 | Evidence nhiều chunks, phân cách bằng semicolon | 1.683 | Strict, high-priority; không có presence inconsistency trong audit |
| Qwen3-14B V3 | Evidence nhiều chunks, phân cách bằng semicolon | 1.423 | 1.313 high + 110 low token-grounded/noncontiguous |

Số records của pool không đồng nghĩa số unique samples thực sự được Student học. Phần 5 mô tả sampling và phần 6–10 liệt kê kết quả từng run.

## 2. Bản chất bài toán và evaluation

**Input Student:** system prompt + hai review của cùng một người + instruction + chat-template/generation prefix. Notebook chỉ lấy `reviewText_1`, `reviewText_2`; beer name/style/ABV/profileName/aspect rating trong CSV không được đưa vào prompt Student. Gold không nằm trong user input Student.

**Output chính:** đúng một dòng đủ `appearance=... aroma=... palate=... taste=...`. R1/1 = Review 1 được ưu tiên, R2/−1 = Review 2 được ưu tiên, SAME/0 = không có ưu thế rõ ràng khi có evidence, MISSING/null = ít nhất một review không đủ evidence. Các runs chính ở đây là semantic; chưa có căn cứ kết luận semantic tốt hơn numeric vì chưa có comparison tương ứng.

**Teacher hiện tại không được fine-tune:** Teacher chạy generation với review + gold để sinh evidence auxiliary. Vì gold có sẵn, tăng Teacher size không đồng nghĩa nhãn target tốt hơn. Việc cần đo là evidence đúng nguồn/đúng aspect/đủ thông tin và coverage, không phải chỉ accuracy Teacher predict labels.

### 2.1. Giữ nguyên cách chấm baseline

| Gold / prediction | Contribution |
|---|---|
| Cùng R1/R2/SAME | TP của class đó |
| Gold non-MISSING → class khác | FN của gold + FP của predicted class |
| Gold non-MISSING → MISSING | FN của gold |
| Gold MISSING → R1/R2/SAME | FP của predicted class |
| Gold MISSING → MISSING | Loại khỏi TP/FP/FN chính; vẫn đúng khi tính pair-exact/all-label accuracy |

Macro-class F1 tổng = trung bình F1 của 3 class sau khi **pool tất cả 4 aspect**; Macro-aspect = trung bình 4 Macro-class F1 của từng aspect. Hai chỉ số không đồng nhất. Main accuracy = TP / số gold non-MISSING, nên bằng micro recall theo policy này. `accuracy_including_missing` và pair-exact dùng cả bốn trạng thái; chúng là diagnostics khác.

Reported gold CE là teacher-forced loss trên nhãn gold của `loss_samples`, không phải loss của prediction được generate và không phải evidence quality score. Khác loss policy/evaluation sample count giữa run khiến train loss hoặc CE không nên dùng để xếp hạng tùy tiện. Metadata epoch không lưu đầy đủ EVAL settings của mọi run.

## 13. Định danh thí nghiệm và tài liệu tham khảo

Run ID R01–R17 thống nhất với mọi bảng trong báo cáo. Đây là định danh từ metadata đã lưu; dấu “—” nghĩa là thiếu thông tin, không điền bằng suy đoán.

| Run | Implementation | Teacher → Student | Ngày UTC | Epoch max / best | Kaggle scriptVersionId |
|---|---|---|---|---|---|
| R01 | V2 label-first | 8B → 0.6B | 2026-10-12 | 5/3 | 357734826 |
| R02 | V2 rationale | 8B → 0.6B | 2026-10-12 | 5/4 | 357733781 |
| R03 | V2 label-first | 8B → 1.7B | 2026-10-03 | 3/2 | — |
| R04 | V2 rationale | 8B → 1.7B | 2026-09-29 | 3/3 | — |
| R05 | V2 label-first | 14B → 0.6B | 2026-10-11 | 5/4 | — |
| R06 | V2 rationale | 14B → 0.6B | 2026-10-11 | 5/5 | — |
| R07 | V2 label-first | 14B → 1.7B | 2026-10-12 | 3/3 | 357736270 |
| R08 | V2 rationale | 14B → 1.7B | 2026-10-11 | 3/3 | — |
| R09 | V3 label-first | 8B → 0.6B | 2026-10-12 | 5/3 | 357738313 |
| R10 | V3 rationale | 8B → 0.6B | 2026-10-03 | 3/3 | — |
| R11 | V3 label-first | 8B → 1.7B | 2026-10-03 | 3/2 | — |
| R12 | V3 rationale | 8B → 1.7B | 2026-10-03 | 3/2 | — |
| R13 | V3 label-first | 14B → 0.6B | 2026-10-12 | 5/4 | 357738463 |
| R14 | V3 rationale | 14B → 0.6B | 2026-10-09 | 3/3 | — |
| R15 | V3 rationale | 14B → 0.6B | 2026-10-10 | 5/5 | — |
| R16 | V3 label-first | 14B → 1.7B | 2026-10-09 | 3/3 | — |
| R17 | V3 rationale | 14B → 1.7B | 2026-10-09 | 3/3 | — |

Tài liệu nghiên cứu bổ trợ:

- Hsieh và cộng sự, **Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes**, Findings of ACL, 2023. Rationale được dùng làm auxiliary supervision cho small models.
- Zhang và cộng sự, **Towards the Law of Capacity Gap in Distilling Language Models**, ACL, 2025. Teacher lớn nhất không luôn là Teacher tối ưu cho Student.

Hai paper cung cấp bối cảnh nghiên cứu; không thay cho bằng chứng thực nghiệm hoặc chứng minh nguyên nhân của kết quả SUDO.
