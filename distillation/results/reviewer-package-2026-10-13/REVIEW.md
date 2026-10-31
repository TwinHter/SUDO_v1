# Student V4–V6: các phần cần sửa trong notebook

**Phạm vi:** danh sách thay đổi để implementation đúng hơn và hỗ trợ nghiên cứu; chưa sửa notebook. Giữ Rationale/Label-First và loss chính hiện tại. Các code cells ngoài settings giống nhau giữa sáu notebook; sửa phần chung phải đồng bộ cả sáu. Cell index dưới đây tính từ 0.

## 1. Sửa bắt buộc trước các run liên quan

| Mức | Notebook / vị trí | Vấn đề hiện tại | Thay đổi cần làm | Kiểm tra sau sửa |
|---|---|---|---|---|
| **P0 — bug đã tái hiện** | V5/V6; cell 16 `score_records`, `apply_scores` | Cache từ cleaning `off` có thể chỉ chứa reference scores; đổi sang `score/random` vẫn hit và gây `KeyError: 'base'`. | Xác định required phases cho cleaning/curriculum; kiểm đủ phase, token alignment và finite values trước reuse. Thiếu thì tính bổ sung hoặc invalidate. Không đổi công thức score. | Cùng cache: `off→score`, `score→off`, `random→score`; kết quả phải khớp khi tính mới. |
| **P1 — guard chưa đầy đủ** | V4 save → V5/V6 load; cell 12 `train_run`/`ValidationCallback`, cell 16 `reference_identity` | Best adapter không luôn có metadata; check strategy có thể bị bỏ qua hoặc dùng strategy hiện tại làm default. | Lưu model/strategy/data/Teacher identity, epoch/step và tiêu chí chọn best cùng adapter. Khi load, đọc metadata hoặc manifest tương ứng; thiếu field thì báo chưa xác minh, không mặc định coi là khớp. | Đúng model nhưng sai strategy phải bị phát hiện; best adapter và epoch checkpoint phải truy được nguồn run. |
| **P1 — diagnostics chưa đại diện** | Cả sáu; cell 16 `enhanced_loss`, `EnhancementTrainer.compute_loss` | `label_ce/aux_ce` hiện log một microbatch local ở mốc logging, chưa phải trung bình toàn accumulation window/mọi ranks; chưa tách bridge/replay. | Trả thêm numerator/count và task ID để cộng dồn diagnostics rồi reduce mọi ranks. Log theo đúng quy ước per-example mean hiện tại; token mean, nếu có, ghi field riêng. Không đổi loss dùng backward. | So log với trung bình tính offline từ một window CPU; thay batch/accumulation/ranks không làm sai denominator. |

## 2. Enhance notebook để nghiên cứu và so sánh đúng hơn

| Ưu tiên | Vị trí cần bổ sung | Thay đổi cụ thể | Giá trị nghiên cứu / giới hạn |
|---|---|---|---|
| **P1** | Cell 16 `score_records`, `apply_scores`, `prepare_enhancement_payload` | **Tách nguồn curriculum difficulty khỏi cleaning scorer** bằng config riêng; freeze difficulty cùng source/slot IDs và fingerprint trong một comparison. | So cleaning `off/random/score` không vô tình đổi cả H4. Giữ nguyên hai công thức; đây là tách biến thực nghiệm. |
| **P1** | Cell 2 settings; cell 12 `train_run`/validation/checkpoint callbacks; cell 16 budget manifest | **Thêm chế độ đối chứng theo optimizer steps**: optional `max_steps`, cùng effective batch và LR schedule; điều chỉnh expected-step assertion. Validation/checkpoint theo cùng global-step intervals, filenames chứa step để tránh đè khi dừng giữa epoch. Giữ epoch mode hiện tại. | Hỗ trợ budget-matched comparison V5/V6. Match updates không đồng nghĩa match Gold exposure hoặc token cost, nên vẫn cần replay và logs. |
| **P1** | Cell 2/6 setup; cell 18 `run_student_format`; cell 16 record builder/payload | **Thêm Gold-only baseline mode rõ ràng**: chỉ tạo label examples, bỏ yêu cầu Teacher và auxiliary scoring, tắt cleaning/bridge khi mode này bật. Cho phép fraction=1 ở đúng mode. | Đo evidence supervision có giúp hơn Gold training. Giữ main prompt/evaluator của strategy tương ứng; dùng budget mode hoặc báo khác biệt exposure. Không thay baseline bằng kết quả lịch sử không cùng settings. |
| **P1** | Cell 16 `build_training_records`, `prepare_enhancement_payload` | **Xuất exposure summary thực tế**: Gold targets tính cả combined/bridge; selected/repeated IDs, orientation, padding; label/aux token counts và coefficients trước/sau cleaning. Dùng cùng selection artifact trong các arms cần match. | Rationale và Label-First khác Gold exposure do thiết kế. Báo rõ để diễn giải so sánh hai phương pháp; **không bỏ Gold loss của combined để ép bằng nhau**. |
| **P1** | Cell 16 record builder/manifest; cấu hình V6 | **Xuất paired-control spec cho evidence/replay**: lưu eligible IDs, main-data hash, bridge counts/scale, init/reference/alpha/difficulty và budget; kiểm chúng khớp giữa hai runs. Replay hiện có, không viết lại cơ chế bridge. | Cô lập supplied evidence so với thêm Gold replay. Giữ nguyên loss normalization ở cả hai arms; scale 0.1 vẫn là example weight, không phải 10% tổng gradient. |
| **P2 — sau audit** | Cell 16 `encode_record`, `cleaning_mask`, `apply_scores` | **Variant cleaning theo chunk, để tắt mặc định** nếu audit xác nhận token selection thường bỏ modifier/scope. Định nghĩa chunk score rõ; có token baseline và random-chunk control; ghi actual retained-token ratio. | Giả thuyết: chọn đơn vị có ngữ nghĩa giúp giữ comparative cues. Đây là enhancement nghiên cứu cần ablation, chưa phải bugfix hay bảo đảm tăng F1; không thêm beer-keyword exceptions. |

**Phần hiện chưa cần sửa cơ chế:** H1 boundaries/causal shift và H6 label mapping đã qua CPU checks. Không tự đổi loss H1/H5, tự bảo vệ một danh sách sentiment words hoặc thay evaluator để có kết quả đẹp hơn. One-epoch curriculum cần quy ước rõ: hiện một epoch vẫn giữ start strength, không tự về random.

## 3. Audit logs bổ sung ngay tại các bước hiện có

| Log | Ghi ở đâu / ghi gì | Dùng phân tích |
|---|---|---|
| **`exposure_budget.json`** | Trong `prepare_enhancement_payload`: task/Gold/aux counts, source repeats, orientation/padding, coefficients, planned steps; cuối `train_run` thêm actual steps và token/time cost. | So sánh có bị lệch exposure/budget không? |
| **`selection_audit.jsonl`** | Sau `apply_scores`: một sample train cố định, phân tầng label/aspect/priority; evidence/source side, base/ref NLL, difficulty, keep/drop positions, chunk và modifier retention. | Cleaning giữ tín hiệu hữu ích hay chỉ dễ copy? Manual relevance/scope/absence judgments là audit riêng, không sửa gold. |
| **`learning_curves.jsonl`** | `compute_loss` + validation callback: label/aux/bridge/replay loss trước/sau weighting, denominators; validation F1 theo class/aspect, LR và step. Aggregate theo mục 1. | Task chính cải thiện hay chỉ auxiliary loss giảm? Có overfit không? |
| **`prediction_errors.jsonl`** | Validation callback: source hash, Gold, bốn predictions, raw/invalid; confusion SAME↔R1/R2/MISSING. | Loại lỗi nào giảm/tăng? Có thể audit hai dạng SAME trên sample, không thay evaluator. |

Mở rộng manifest/logs đang có, không tạo pipeline logging riêng. Ghi aggregate cho toàn run; token-level chỉ sample cố định. Không đưa Teacher evidence vào main validation/test input.

**Ưu tiên triển khai:** cache + reference metadata + loss diagnostics → tách difficulty + budget/exposure controls + Gold-only mode → paired replay/evidence và audit → chỉ thử variant cleaning khi có motivation từ lỗi quan sát. Các đề xuất mới cần kiểm chứng; CPU checks hiện tại chưa xác nhận QLoRA/DDP trên T4.
