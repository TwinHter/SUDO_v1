# Hướng enhance distillation SUDO từ paper 2024–2026

Cập nhật kết quả đến: **29/10/2026**. Đây là các hướng nghiên cứu; trạng thái implementation được ghi riêng bên dưới. Thứ tự ưu tiên dựa trên mức phù hợp với SUDO và khả năng chạy Kaggle **2×T4**, không phải xếp hạng citation của paper.

**Trạng thái:** `SUDO_Student_EvidenceFirst_V7.ipynb` kế thừa V3 (append examples, fraction và token weights); `SUDO_Student_EvidenceFirst_V7_1.ipynb` kế thừa V3.1 (fixed-pair, balanced quota và additive section loss). Cả hai triển khai biến thể **một sequence: evidence → bốn labels** của hướng4, không phải CasCoD hai lượt. V7 đã train3epochs, valF1=0.6531, thiếu test. V7.1 K900/weight1 đạt test0.6729, weight0.4 đạt0.6588; cả hai chưa vượt Label-FirstV3.1 cùng weight và inference tốn hơn. Run K1200/weight1 (363219602,29/10) đã hoàn tất: val0.6583/test0.6936, best epoch3; đây là tín hiệu cạnh tranh hơn K900, nên không kết luận cả nhánh không hiệu quả. Inference vẫn gần60phút; chưa có matched Label-FirstK1200 hoặc nhiều seeds. Các phương pháp mới bên dưới vẫn là đề xuất, không phải đã được chứng minh trên SUDO. Phân tích có số liệu và thứ tự thử hiện tại nằm ở phần đầu `../results/SUMMARY_EXPERIMENT_RESULTS.md`.

## 1. Điểm xuất phát và phạm vi

Ký hiệu: `x` = hai reviews; `y` = đủ bốn Gold labels; `e` = evidence theo appearance, aroma, palate, taste.

- **Rationale V3.1:** học `x → y` và `x → e` bằng hai task. Đã giữ một record/pair và đủ 3.320 Gold pairs; có thêm evidence sequences nên compute vẫn tăng.
- **Label-First:** sinh labels trước evidence. Trong causal LM, labels không nhìn thấy evidence ở phía sau cùng sequence; auxiliary loss vẫn có thể giúp qua weights chung, nhưng không bảo đảm model dùng evidence để quyết định.
- **V6.1:** thêm `x + e → y` khi train; inference cơ bản vẫn chỉ dùng `x`. Đây là adaptation train-only, chưa phải inference hai bước.
- Teacher 8B V4/P6 hiện có **1.802 accepted = 1.153 high + 649 low**, từ 3.320 requests đã xử lý. Có thể dùng lại cho phần lớn hướng dưới đây.
- High/low phản ánh contract và grounding hiện tại; chưa chứng nhận evidence đúng aspect, giữ đủ ngữ cảnh hoặc giải thích đúng preference.

Giữ semantic labels, preprocessing, split và evaluator hiện tại. Mọi main target và prediction cuối vẫn gồm **đủ bốn labels**, kể cả MISSING. Gold/evidence không được đưa vào input val/test; nhánh cascaded chỉ dùng evidence **do Student tự sinh**.

Các paper dùng CoT/free-form rationale trên bài toán khác. Chuyển sang evidence ngắn, có grounding, bốn aspect của SUDO là **adaptation**, không gọi là reproduce nguyên bản hoặc bảo đảm tăng F1.

## 2. Shortlist ưu tiên

| Ưu tiên | Hướng | Cơ sở nghiên cứu | Dữ liệu cần thêm | Chi phí dự kiến trên pipeline hiện tại |
|---|---|---|---|---|
| 1 | Chọn evidence theo lợi ích đối với Student | MoRSD, 2025; selective reasoning distillation, 2025 | Có thể dùng Teacher hiện có | Dễ–trung bình: thêm scoring offline, training/inference giữ cấu trúc |
| 2 | Coupling giữa label task và evidence task | MI-based CoT distillation, 2024 | Dùng Teacher hiện có | Trung bình: thêm loss/masks; inference có thể giữ label-only |
| 3 | Contrastive evidence distillation | QCRD, 2025; tham khảo TSD-KD, 2026 | Cặp evidence phù hợp/lỗi đã xác minh | Trung bình: thêm negative pool và forward/loss phụ |
| 4 | Evidence-first / cascaded prediction | CasCoD, 2024 | Dùng Teacher hiện có | Trung bình; train và đặc biệt inference tốn hơn |
| 5 | Distill phân phối trên các lựa chọn nhãn | BOLT, 2026 — hướng khảo sát | Cần Teacher scoring mới, không cần fine-tune Teacher | Trung bình về code, compute cần pilot; không ưu tiên trước ba hướng đầu |

Mức độ khó bao gồm cả engineering, VRAM, số forward và thời gian chạy. Các đánh giá này là ước lượng cho adaptation; chưa có benchmark runtime trên 2×T4.

## 3. Hướng 1 — Student-aware evidence selection

**Paper:** [MoRSD, Findings EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.413/), mục 3.3–3.4. Paper chọn rationale theo correctness, diversity và Rationale Difficulty: tỷ lệ perplexity của Gold answer khi có/không có rationale; tỷ lệ thấp được ưu tiên.

**Adaptation đề xuất:** dùng frozen Student score từng train pair:

```text
log_RD = CE(y | x, e) − CE(y | x)
```

Giữ cùng quota evidence và constraint cân bằng nhãn hiện có; dùng score để chọn IDs, high được ưu tiên trong constraint. Không sửa Teacher JSONL. Gold pairs ngoài selection vẫn học labels. Score chỉ tính target labels, không tính độ dễ copy evidence.

**Khác V4:** H4 hiện đổi thứ tự theo NLL evidence; hướng này đổi selection theo lợi ích đối với dự đoán Gold.

**Chi phí/giới hạn:** hai scoring contexts offline, tái dùng cache đúng fingerprint; inference không đổi. Score thấp không chứng minh evidence đúng nghĩa và có thể thiên vị mẫu dễ. Freeze scorer, quota và quy tắc trước khi đánh giá; không dùng test để chọn IDs.

## 4. Hướng 2 — Coupling hai task

**Paper:** [MI-based CoT distillation, Findings ACL 2024](https://aclanthology.org/2024.findings-acl.409/), mục 3. Paper thêm auxiliary loss liên kết thông tin giữa task nhãn và task rationale, thử nghiệm với T5.

**Adaptation đề xuất:** bắt đầu từ Rationale V3.1. Gom outputs cùng pair/aspect, thêm coupling chỉ ở selected evidence pairs:

```text
L_pair = L_label + α × L_evidence + β × L_coupling
```

Giữ hệ số Gold và normalization theo pair. Collator cần giữ liên kết pair/aspect và token masks; không align format markers hoặc padding. Bắt đầu bằng một coupling objective được định nghĩa rõ, không ép phân phối vocabulary của labels giống vocabulary của evidence.

**Chi phí/giới hạn:** không cần Teacher mới; inference giữ label-only. Có thêm activation/loss computation. Bản gốc T5 không chuyển thẳng sang Qwen: phải chốt representation, causal positions và estimator. Alignment loss tự thiết kế không được gọi là tối đa mutual information chính xác. Đây là thiết kế cần pilot, không chỉ thêm một hệ số vào loss hiện tại.

## 5. Hướng 3 — Contrastive evidence distillation

**Paper:** [QCRD, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.724/). Bản gốc dùng positive/negative rationales, contrastive loss và discriminator cập nhật để đánh giá chất lượng.

**Adaptation nhẹ:** giữ Gold CE; thêm ranking loss trên evidence:

```text
cùng reviews: evidence phù hợp được ưu tiên hơn evidence lỗi
main target: vẫn đủ bốn Gold labels
```

Negative nên có format hợp lệ nhưng lỗi nội dung đã xác minh, như sai aspect. Chỉ áp contrastive mask cho aspect bị can thiệp; không đổi Gold của reviews gốc. Chuẩn bị pool offline, không cần discriminator online trong bản thử đầu.

**Chi phí/giới hạn:** tăng forward/token compute dù giữ số pair records/updates. Low-priority không đồng nghĩa negative; Student-generated không mặc nhiên sai. Negative chỉ khác độ dài/format dễ tạo shortcut; các mô tả giao nhau giữa aroma/taste có thể vẫn đúng. Cần kiểm một mẫu nhỏ trước khi train.

Đây là contrastive/ranking adaptation, không phải toàn bộ QCRD.

## 6. Hướng 4 — Nối evidence vào prediction cả lúc inference

**Paper:** [CasCoD, EMNLP 2024](https://aclanthology.org/2024.emnlp-main.875/), mục 3.3. Paper tách rationale generation và answer prediction, sử dụng cùng pipeline cascaded lúc inference.

**Adaptation đề xuất:**

```text
Train:    x → e_teacher;  (x, e_teacher) → y_gold
Val/test: x → e_student;  (x, e_student) → y_pred
```

Tái dùng Teacher evidence; labels cuối luôn đủ bốn aspect. Giữ supervision nhãn cho các Gold pairs thiếu evidence. Phải quy định rõ hai task/modes và cách phối trộn; không giả rằng toàn bộ 3.320 pairs đều có evidence.

**Khác V6.1:** inference dùng evidence do Student sinh; Teacher và Gold không tham gia. Biến thể một sequence `evidence → labels` cũng đáng thử nhưng không phải CasCoD nguyên bản.

**V7/V7.1 đã triển khai biến thể một sequence:** combined target là Teacher evidence + `<LABELS>` + bốn Gold labels; val/test Student tự sinh evidence rồi labels trong một lượt generation. V7 theo V3: mọi pair có Gold label-only example, append combined examples theo fraction0.7 và dùng token weights8:1. V7.1 theo V3.1: mỗi pair một record, selected pairs dùng combined target, phần còn lại label-only; balanced quota900 và loss label mean CE + λ×evidence mean CE. Đây là hai nhánh có exposure/updates khác nhau; không xem chúng là hai tên của cùng implementation. Hai run V7.1 đã có test chưa cho thấy cải thiện; V7 thiếu test, không được kết luận đã thất bại trên test.

**Chi phí/giới hạn:** generation dài hơn, bản cascaded có hai lượt; lỗi evidence có thể lan sang nhãn. Cần đổi parser/token budget phù hợp, chỉ chấm labels. Giữ grounding; không cấp Teacher evidence cho test để báo cáo như kết quả triển khai thực tế.

## 7. Hướng 5 — Decision-level soft-label KD

**Paper:** [BOLT, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/054a9c9f6249eee0093a85ccee5b3313-Abstract-Conference.html). Abstract mô tả option-level decision distillation cho multimodal QA và routing theo budget.

**Adaptation khảo sát:** distill soft scores của `R1/R2/SAME/MISSING`, kết hợp Gold CE. Cần một pass Teacher scoring train mới, **không đưa Gold của aspect đang score vào prompt**. JSONL evidence hiện có không chứa các phân phối này.

Workspace đã có `SUDO_SoftLabel_KD_V2.ipynb`: score single-aspect auxiliary, normalize theo độ dài candidate. Điểm cần phát triển là scoring dưới joint prediction context. Bốn phân phối marginal/single-aspect không tự trở thành exact joint-output KD; multi-token candidates cần alignment rõ ràng.

**Chi phí/giới hạn:** cache Teacher trước, rồi train Student để tránh giữ hai model cùng lúc. Candidate scoring có thể tăng nhiều forward; pilot trước khi chạy đủ train. Không thêm routing/retrieval của bài robot.

**Mức xác minh:** đã xác nhận proceedings và abstract; chưa audit toàn văn/implementation. Pseudodistribution từ normalized sequence scores phải được gọi đúng tên, không nhận là posterior đã calibration.

## 8. Hai paper bổ sung đáng chú ý

### Selective reasoning distillation — Findings ACL 2025

[Does Rationale Quality Matter?](https://aclanthology.org/2025.findings-acl.1119/) nghiên cứu classification và chọn rationale theo relevance với tiêu chí chuyên môn, dùng LLM evaluator. Điều đáng tham khảo cho SUDO là phân biệt **đúng grounding** với **đúng aspect và có ích cho nhãn**. Không cần sao chép evaluator y khoa hoặc thêm model audit mặc định; bản đầu chỉ nên dùng tiêu chí nội dung và kiểm tra mẫu nhỏ. Đây là cơ sở bổ sung cho hướng 1, không phải chứng cứ đã tăng F1 trên SUDO.

### Token-Selective Dual KD — ICLR 2026

[TSD-KD](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a89331e2ecbbd9d9618bc94717a91155-Abstract-Conference.html) kết hợp preference feedback cho candidates do Student sinh và token-selective distribution matching theo độ bất định Teacher/Student. Bài gốc báo dùng **8×A100 80GB**. Vì vậy chưa ưu tiên reproduce đầy đủ trên Kaggle; chỉ mượn ý tưởng feedback có chọn lọc cho hướng 3. Token-selective KD khác H3 Token Cleaning đã có. Cho Student tự diễn đạt không có nghĩa bỏ contract source-grounding của evidence SUDO. Offline sequence ranking là adaptation, khác token-level/on-policy feedback nguyên bản.

## 9. Thứ tự thử và điều kiện so sánh

1. **Thử hướng 1 trước:** giữ K của run đối chứng đã chốt (900 hoặc 1.200), chỉ thay selector; không đồng thời đổi quota, weight và số epoch.
2. **Hướng 2 là nhánh riêng:** dùng Rationale V3.1 và cùng selected IDs để kiểm hiệu quả coupling; chưa ghép ngay với selector mới.
3. **Hướng 3 sau khi có negative pool đáng tin:** giữ cùng positive IDs và kiểm soát số updates; ghi rõ extra sequences/forwards.
4. **Hướng 4 khi chấp nhận inference dài hơn.** Hướng 5 để sau pilot và đọc kỹ implementation gốc; không triển khai chỉ từ abstract.

Điểm xuất phát phù hợp: Qwen3-1.7B, NF4, 2×T4, seed42, 3 epochs và cùng Teacher 8B V4/P6. Đây là điều kiện so với các run hiện có, không phải hyperparams do paper chứng minh tối ưu. Không cần sinh lại toàn bộ Teacher cho hướng 1–4 nếu contract hiện có phù hợp.

Giữ đủ 3.320 Gold pairs; log IDs, phân phối 16 nhóm aspect/label, high/low, sequences/tokens, actual optimizer updates, GPU peak memory và runtime. Cùng số records/updates chưa đồng nghĩa cùng compute. Chọn bằng validation, giữ test cho báo cáo; dùng nguyên evaluator MISSING hiện tại. Không dùng mức tăng trên benchmark của paper để dự đoán phần trăm F1 SUDO.

## 10. Tài liệu tham khảo đã xác minh

| Mã | Công bố | Thông tin đọc/đối chiếu |
|---|---|---|
| R1 | Xin Chen et al. **Learning to Maximize Mutual Information for Chain-of-Thought Distillation.** Findings ACL 2024. DOI: 10.18653/v1/2024.findings-acl.409 | Method §3; objective và bối cảnh T5 |
| R2 | Chengwei Dai et al. **Improve Student’s Reasoning Generalizability through Cascading Decomposed CoTs Distillation.** EMNLP 2024. DOI: 10.18653/v1/2024.emnlp-main.875 | Method §3.3; phân biệt train/inference cascaded |
| R3 | Wei Wang et al. **QCRD: Quality-guided Contrastive Rationale Distillation for Large Language Models.** EMNLP 2025. DOI: 10.18653/v1/2025.emnlp-main.724 | Positive/negative supervision, discriminator và contrastive objective |
| R4 | Jianzhi Yan et al. **Towards Efficient CoT Distillation: Self-Guided Rationale Selector for Better Performance with Fewer Rationales.** Findings EMNLP 2025. DOI: 10.18653/v1/2025.findings-emnlp.413 | RD, selection; giới hạn của score và importance của Gold |
| R5 | Hoyun Song et al. **Does Rationale Quality Matter? Enhancing Mental Disorder Detection via Selective Reasoning Distillation.** Findings ACL 2025. DOI: 10.18653/v1/2025.findings-acl.1119 | Relevance, rationale selection; không chuyển kết quả y khoa sang SUDO |
| R6 | Minsang Kim và Seung Jun Baek. **Explain in Your Own Words: Improving Reasoning via Token-Selective Dual Knowledge Distillation.** ICLR 2026 | Method/feedback selectivity; tài nguyên tại reproducibility statement |
| R7 | Tengjun Ni et al. **BOLT: Decision-Aligned Distillation and Budget-Aware Routing for Constrained Multimodal QA on Robots.** ICLR 2026 | Proceedings và abstract; chưa xem là implementation đã audit |

Các link primary source nằm ngay ở phần tương ứng. Không gán kết quả của T5, reasoning benchmark hay multimodal robot QA thành bằng chứng trực tiếp cho SUDO. Các hướng trên bổ sung supervision/loss/pipeline distillation; không yêu cầu mở một bài toán hoặc hệ thống agent mới.
