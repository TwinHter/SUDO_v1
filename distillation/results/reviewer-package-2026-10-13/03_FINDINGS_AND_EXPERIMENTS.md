# 03 — Nhận xét có bằng chứng và thí nghiệm tiếp theo

Đây là một phần của bộ báo cáo SUDO để AI review, cập nhật 13/10/2026. Toàn bộ bằng chứng cần dùng được viết trực tiếp trong các Markdown đính kèm; không có hyperlink hay yêu cầu mở dataset/notebook/checkpoint. Chỉ dùng các con số và nội dung đã ghi; thông tin thiếu được đánh dấu, không suy đoán. R01–R17 là mã run thống nhất trong cả năm file.


## 8. So sánh có kiểm soát ở mức kết quả, và giới hạn nhân quả

### 8.1. Teacher 14B−8B trên cùng Student/strategy

| Version | Student | Strategy | Delta MacroF1 điểm | 95%CI pair-bootstrap | 95%CI user-cluster |
|---|---|---|---|---|---|
| V2 | 0.6B | rationale | +0.27 | [-2.24, +2.74] | [-2.29, +2.94] |
| V2 | 0.6B | label-first | -1.76 | [-4.03, +0.58] | [-4.15, +0.57] |
| V2 | 1.7B | rationale | -1.13 | [-3.43, +1.14] | [-3.86, +1.56] |
| V2 | 1.7B | label-first | -2.94 | [-5.44, -0.50] | [-5.16, -0.65] |
| V3 | 0.6B | rationale | +1.81 | [-0.52, +4.09] | [-0.50, +4.17] |
| V3 | 0.6B | label-first | -0.37 | [-3.03, +2.11] | [-3.45, +2.86] |
| V3 | 1.7B | rationale | +2.79 | [+0.37, +5.34] | [-0.07, +6.02] |
| V3 | 1.7B | label-first | -0.44 | [-2.70, +1.76] | [-2.79, +1.74] |

Teacher 14B thấp hơn ở 4/4 cấu hình Label-First, cao hơn ở 3/4 Rationale. Phần lớn CI chứa 0. V3 Rationale 1.7B có pair-bootstrap CI không chứa 0, nhưng **user-cluster CI [−0,07; +6,02] chứa 0**; chưa kết luận lợi ích ổn định. V2 Label-First 1.7B giảm 2,94 điểm, cluster CI không chứa 0, nhưng comparison vẫn còn confounds và chưa điều chỉnh multiple testing.

### 8.2. Label-First−Rationale

| Version | Student | Teacher | Delta MacroF1 điểm | 95%CI user-cluster |
|---|---|---|---|---|
| V2 | 0.6B | 8B | +3.30 | [+0.20, +6.32] |
| V2 | 0.6B | 14B | +1.27 | [-0.91, +3.51] |
| V2 | 1.7B | 8B | -0.08 | [-2.73, +2.38] |
| V2 | 1.7B | 14B | -1.89 | [-4.14, +0.46] |
| V3 | 0.6B | 8B | +2.76 | [+0.02, +5.49] |
| V3 | 0.6B | 14B | +0.58 | [-2.16, +3.33] |
| V3 | 1.7B | 8B | +1.53 | [-1.43, +4.65] |
| V3 | 1.7B | 14B | -1.70 | [-4.04, +0.64] |

Không strategy nào luôn tốt hơn. Label-First có mức tăng lớn trên Student 0.6B/8B, còn Rationale có point estimate cao hơn với 1.7B/14B ở V2/V3. Đây là interaction quan sát được; chưa được tách bằng factorial experiment với IDs, weights và budget matched.

### 8.3. Các confound đã có bằng chứng

| Khác biệt | Dẫn chứng | Giới hạn diễn giải |
|---|---|---|
| Teacher populations | V2: 1.121 IDs chung; V3: 932 | Không đổi duy nhất model Teacher |
| Quantity / fraction | 4.743 vs 4.592 examples ở Teacher 14B V2 | Khác optimizer-step budget nếu cùng epochs và batch |
| Sampling LF V2 | Có replacement; nhiều run thiếu selected IDs | Slots không bằng unique pair coverage |
| Priority V3 | 8B high-only; 14B high + 110 low | Chưa biết effect riêng của low |
| Epoch / context budget | 0.6B thường 5 epochs, 1.7B 3; input caps 1.536/1.792 | Không matched toàn bộ hyperparameters |
| Prompt V2 → V3 | Multi-chunk rules; auxiliary format và lengths thay đổi | Cùng lúc đổi nhiều yếu tố |
| Checkpoint | Best epoch chọn validation và khác nhau | Epoch cuối không mặc nhiên là test checkpoint |
| Seed | Các checkpoint dùng seed 42 | Chưa có variation giữa seeds |
| Metadata | Thiếu exact weights/EVAL/selection ở nhiều run | Không điền bằng current defaults |
| Test dependence | 41 profiles, 10 pairs/profile | Pair-only bootstrap chưa giữ reviewer clusters |

## 9. Vì sao 0.6B Label-First V2/8B cao: kết luận giới hạn ở bằng chứng

**0.6B Label-First V2/8B gần ngang 1.7B, không cao nhất tuyệt đối trong V2.** Manifest và adapter_config xác nhận model 0.6B; scriptVersionId = 357734826; test Macro F1 = 0,6839056568. 1.7B Label-First V2/8B đạt 0,6840289424; 1.7B Rationale V2/8B đạt 0,6848008653.

Chênh lệch 0.6B − 1.7B trong Label-First V2/8B là **−0,0123 điểm**, với user-cluster 95% CI **[−2,13; +2,34]**. Chưa có bằng chứng model nhỏ tốt hơn.

Các đặc điểm đã xác minh: target bắt đầu đủ bốn labels, có label-only replay, weighted token loss; Teacher 8B có pool rộng và evidence median 3 words/side. Chúng tồn tại thật trong pipeline nhưng chưa có ablation chứng minh mỗi đặc điểm đóng góp bao nhiêu F1. Capacity gap chưa phải nguyên nhân đã được xác nhận cho các run này.

Per-class F1 cho thấy SAME tốt hơn bù cho R1 thấp hơn ở 0.6B. Validation best của 0.6B là 0,6546, thấp hơn 1.7B là 0,6949; test gold CE tương ứng 0,2283 và 0,1935. Test F1 gần ngang không đồng nghĩa loss hoặc mọi khía cạnh generalization đều ngang. Chưa có probability/calibration metric để kết luận về calibration.

## 12. Những điểm yếu hiện tại đã có bằng chứng

| Điểm yếu | Dẫn chứng | Kết luận được phép | Giới hạn |
|---|---|---|---|
| Joint accuracy còn thấp | Bảng 7.6: pair-exact 0,30–0,37 | Theo dõi đúng đủ bốn targets ngoài F1 | Không giả định các aspect độc lập |
| Palate ít support / nhiều lỗi | 181 non-MISSING; F1 thấp trong phần lớn run | Audit mouthfeel evidence và coverage | Không redesign MISSING evaluation |
| V2 NONE/gold không nhất quán | 582 / 451 aspect inconsistencies | Accepted format/source chưa đủ | Chưa chứng minh mức tác động causal |
| Grounded nhưng sai aspect | ID 2511/2513: head dưới palate; ID 2089: generic/ABV | Cần đánh giá relevance theo ngữ cảnh | Không suy ra semantic error rate toàn corpus |
| Teacher pool lệch | V2 MISSING 52,7% vs 41,5%; IDs khác | Comparison chưa matched data | Không kết luận 14B luôn kém |
| Sampling LF V2 | Code sample có replacement | Có nguy cơ lặp auxiliary trước khi dùng hết pool | Actual unique count chưa lưu |
| Prompt/format thay đổi | V2 target evidence join một dòng; V3 bốn lines + rules | Cần tách effect format/prompt | Chưa xác định cause của F1 |
| Raw output bị bỏ | LF chỉ giữ dòng đầu | Invalid 0 không xác nhận EOS/full format | Không đo được tokens/evidence thừa |
| Chưa đánh giá evidence Student | Metrics/predictions tập trung labels | Chưa đo chất lượng auxiliary task đã học | F1 tăng không tự chứng minh reasoning transfer |
| Thiếu stability estimate | Một seed, 41 test profiles | Cần nhiều seed và cluster CI | Không rank dựa trên chênh 0,0001 |
| Provenance thiếu | Weights/prompt hash/EVAL/selected IDs chưa đủ | Khó reproduce exact historical run | Không invent dữ liệu thiếu |
| Baseline chưa matched | V0/V1 khác architecture/pipeline/budget | Chỉ dùng làm bối cảnh lịch sử | Không quy toàn bộ gain cho distillation |

Chưa có bằng chứng trong audit này cho các nhận định: “Teacher 14B luôn yếu”, “0.6B reasoning tốt hơn 1.7B”, “rationale quá dài là nguyên nhân chính”, “low samples làm hỏng F1”, “input bị truncate”, “có review/profile leakage giữa split”, hoặc “tăng epoch sẽ giải quyết”.

## 14. Đề xuất hướng cải thiện distillation — có ưu tiên và cách kiểm chứng

Đây là các **thí nghiệm đề xuất**, không khẳng định chắc chắn tăng F1. Giữ đủ 3.320 gold pairs, mục tiêu joint đủ bốn labels, split và MISSING semantics hiện tại. Chọn settings/checkpoint trên validation; chỉ báo cáo test cuối.

| Ưu tiên | Hướng đi | Dẫn chứng thúc đẩy | Thiết kế kiểm chứng |
|---|---|---|---|
| P0 | Lưu provenance đầy đủ và raw generation | Metadata/observability gaps ở phần 5 và 12 | Persist Teacher hash/path/prompt, selected IDs, unique/repeats, weights, EVAL và library versions; lưu raw output/EOS/token count trước khi parse |
| P0 | Sampling LF V2 không replacement khi đủ pool | Code `rng.randrange` và Teacher pools có kích thước khác nhau | Giữ quota/budget/seed; chỉ đổi sampling; log unique/repeated IDs |
| P1 | So Teacher trên cùng pair IDs | V2 có 1.121 IDs chung, V3 có 932 | Giữ cùng Student, auxiliary IDs/count, gold coverage, LR, seed và optimizer steps; chỉ thay evidence Teacher |
| P1 | Xử lý NONE/gold inconsistency theo aspect | V2 có 582/451 inconsistencies | Giữ gold full-label pair; chỉ mask auxiliary aspect không hợp lệ; ablate với dataset nguyên bản và cùng steps |
| P1 | Đánh giá semantic evidence | Grounded “head” dưới palate; generic/ABV không đủ mouthfeel | Dùng rubric và fixed train/validation subset; review blind model identity; đo đúng nguồn, đúng aspect và đủ comparative evidence |
| P1 | Chạy nhiều seed | Một seed và các kết quả gần hòa | Seed 42/43/44; báo mean/std, user-cluster CI, Macro F1, Macro-aspect F1 và pair-exact |
| P2 | Loss label/evidence tách rõ | Tỷ lệ examples và token weights chưa đo contribution riêng | Normalize Gold CE và Evidence CE riêng; thử λ = 0,1 / 0,2 / 0,3; giữ IDs/count/steps và so với policy hiện tại |
| P2 | Evidence ngắn hơn, giữ nghĩa | Median V3 target 95 tokens vs V2 khoảng 77–79; chưa có causal ablation | Thử 6/8/12 words mỗi review/aspect trên cùng IDs; không cắt mù chunk; đo coverage, target length, validation F1 và runtime |
| P2 | Tỷ lệ replay khác | Chủ yếu mới có 0,7 hoặc 0,723, không có sweep matched | Thử 0,7 / 0,8 / 0,9; kiểm soát optimizer steps và gold coverage; lưu auxiliary quota/IDs |
| P2 | Palate có supervision phù hợp hơn | Non-MISSING support ít, evidence sai aspect có ví dụ thật | Audit mouthfeel/context; có thể ablate aspect loss weights; main target vẫn đủ bốn labels và phải đo trade-off ở ba aspect còn lại |
| P2 | Xác nhận hai ứng viên theo mục tiêu | 0.6B LF V2/8B gần ngang 1.7B; 1.7B Rationale V3/14B có Macro F1 cao nhất | Matched seeds/budget; không chọn chỉ theo một test score; theo dõi runtime và pair-exact |
| P3 | Mix Teacher 8B/14B | Các Teacher có trade-off theo aspect | Mix 50:50 trên fixed IDs/quota/budget; chọn Teacher không dựa vào test errors; so với hai Teacher riêng |
| P3 | Hard V2 từ Stage-1 đã chọn bằng validation | Joint pair accuracy còn thấp | Mine chỉ trên train, threshold ≥2 wrong aspects; Stage 2 luôn đủ bốn labels; reuse Teacher phù hợp; Hard-SFT vs Hard-KD matched budget |

### 14.1. Nhóm thí nghiệm nhỏ nên chạy trước

1. **Xác nhận stability:** chạy thêm seed 43 và 44 cho 0.6B Label-First V2/8B và 1.7B Rationale V3/14B. Giữ run seed 42 để tổng hợp ba seed. Không đồng thời sửa nhiều yếu tố trong thí nghiệm này.
2. **Tách effect của Teacher:** cùng Student và V3 common 932 IDs; cùng 3.320 gold pairs, auxiliary count và optimizer steps. So evidence 8B với 14B. Nếu dùng fraction để đặt đúng 932 auxiliary slots thì `3320 / (3320 + 932) = 0.7808090310`; nên set exact quota thay vì chỉ làm tròn fraction.
3. **Tách effect của replacement:** cùng Teacher 8B V2, quota và seed; chỉ đổi LF sampling thành unique trước. Giữ nguyên prompt/token weights để còn diễn giải được effect của sampling.
4. **Đo contribution của auxiliary:** so distillation với gold-only control trên cùng budget. Nếu tắt auxiliary đồng thời giảm số steps, phép so sánh không tách được effect Teacher với effect training amount. Historical baseline V0 không thay cho control này.
5. Sau đó mới chọn loss/length/fraction hoặc Hard branch. Định trước tiêu chí thành công bằng **validation Macro F1 + Macro-aspect F1 + pair-exact + runtime**; giữ evaluation MISSING hiện tại và báo cáo các trade-off.
