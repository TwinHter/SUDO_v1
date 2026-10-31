# Tổng hợp kết quả SUDO — cập nhật 31/10/2026

> **Ràng buộc cho các run mới (29/10/2026):** chỉ dùng Teacher output từ inference; không dùng evidence sửa tay hoặc corpus repaired/recovered làm đầu vào mới. Các corpus recovered phía dưới đã xoá theo yêu cầu ngày30/10/2026; metrics và provenance của các run lịch sử được giữ nguyên. Hai cấu hình tăng coverage hiện chuyển về Teacher8B V4/P6 sinh từ run, không dùng file V3 recovered đã đề xuất. Kiểm P6 với raw_output:1.786record khớp nguyên trường,16chỉ khác whitespace quanh`;`,0khác biệt nội dung; JSONL giữ nguyên.

## V6.1 fraction0.65 / bridge512×0.1 — tải 31/10/2026, run hoàn tất 30/10/2026

Nguồn `twinhter/notebookafa7cb0d3d`, version1/scriptVersionId363565632. Source + enhancement manifest xác nhận **RationaleV6.1**, StudentQwen3-1.7B, Teacher8B V4/P6 inference, semantic, seed42,3epochs, LABEL_FRACTION0.65, curriculum0.6, swap0 và bridge evidence512×0.1; Token Cleaning off. Không phân loại theo tên kernel.

| Evidence-only pairs | High / low selected | Epoch tổng / best | Best val Macro F1 | Test Macro F1 | Test Micro F1 | Accuracy | Invalid |
|---:|---|---|---:|---:|---:|---:|---:|
| 1.788 | 1.153 / 635 | 3 / **2** | 0.6866 | **0.6776** | 0.6711 | 0.6657 | 0 |

1.788unique evidence source pairs tương ứng53,86%/3.320Gold pairs và35%examples trước bridge; không phải65%pairs có evidence. Nominal pool:3.320Gold-label +1.788evidence-only +512bridge =5.620examples;4padding slots→5.624/epoch,703updates/epoch,2.109updates tổng. Padding kế hoạch gồm3label +1evidence slots. Không repeat auxiliary để đủ quota, nhưng DDP padding vẫn lặp4slots có chủ đích. Cả haiGPU có runtime/memory metrics. V6.1 hiện chỉ có exposure metadata kế hoạch, không có runtime audit từng epoch như V3.1; không gọi các planned counts là measured exposures.

Validation history qua3epochs:0.6276 / **0.6866** /0.6850; bestepoch2. Checkpoint epoch2 SHA256 khớp exported best adapter. Source `completed_epochs=null` giữ nguyên; completion xác minh từ3history/checkpoints,actual optimizer steps và test. Đủ410test hashes khớpCSV; overall/per-aspect PRF vàaccuracy tính lại bằng evaluator baseline đều khớp;0invalid.

| Aspect test Macro F1 | Fraction0.70 / bridge512×0.1 | Fraction0.65 / bridge512×0.1 | Chênh lệch |
|---|---:|---:|---:|
| appearance | 0.7103 | 0.6739 | -0.0364 |
| aroma | 0.7599 | 0.7298 | -0.0301 |
| palate | 0.6337 | 0.6133 | -0.0203 |
| taste | 0.6671 | 0.6756 | +0.0085 |

So run P6 `361206648`: val0.6747→0.6866 (+1,19điểm %), nhưng test0.6931→0.6776 (−1,55điểm %). Giữ đủ1.423auxiliary IDs cũ, thêm365low-priority pairs; tất cả1.153high đã được dùng trước đó. Selected low share270/1423→635/1788. Bridge chỉ trùng134/512IDs; số updates1.971→2.109 và bestcheckpoint3→2 cũng thay đổi. Vì vậy đây không phải comparison chỉ đổi fraction với bridge IDs/compute/checkpoint cố định; không kết luận low priority là nguyên nhân giảm.

SAME F1 giảm0.6488→0.6148: TP290→261,FN148→177; precision gần như giữ0.6360→0.6350,recall0.6621→0.5959. R2 F1 giảm0.7263→0.7084 doFP72→94; R1 F1 tăng0.7043→0.7097. Chỉtaste tăng, baaspect còn lại giảm. Hai lượt tăngcoverage đã có đủ: RationaleV3.1K1328test0.6851 soK9000.6911; V6.1fraction0.65test0.6776 so0.70=0.6931. Chưa có lợi ích test nhất quán từ tăngcoverage trên các run này; không suy rộng từ một seed hoặc dùng test làm tiêu chí chọn tiếp.

Train runtime8.65h; frozen-base reference scoring26.83min; test generation9.26min. Train GPU peak allocated5.249/5.111GB và reserved10.223/14.123GB. Chỉ giữ `checkpoint-best-e2/`,24files≈82.59MiB, results/metadata nguồn giữ nguyên; không giữ các checkpoint khác,optimizer,logs,training tensors hoặc caches. HTML/state đã tick cả hai lượt tăngcoverage; không tự chạy lại/sửa notebook.

Artifact: `distillation/results/student/student-qwen3-1.7b-v6.1-rationale-teacher8b-v4-p6-evidence-semantic-2026-10-30-complete-f65-bridge512-s0p1-sv363565632`.

---

## Rationale V3.1 K1328/weight1 — 30/10/2026: đã hoàn tất

Nguồn `nguyentwinhter/3010-v3-1`, version2/scriptVersionId363571381. Source, checkpoint và manifest xác nhận Student Qwen3-1.7B, semantic, Teacher8B V4/P6 inference, seed42,3epochs; đúng cấu hình tăng coverage đã chốt. Teacher SHA256 khớp corpus P6, không dùng recovered data.

| Evidence quota | High / low selected | Epoch tổng / best | Best val Macro F1 | Test Macro F1 | Test Micro F1 | Accuracy | Invalid |
|---:|---|---|---:|---:|---:|---:|---:|
| 1.328 (40%) | 1.078 / 250 | 3 / 3 | 0.6737 | **0.6851** | 0.6785 | 0.6817 | 0 |

Đủ3.320unique Gold pairs/epoch, thêm evidence task trên1.328pairs:4.648task sequences nhưng vẫn3.320pair records,415updates/epoch và1.245updates tổng. Cả3epoch budget/token audits PASS,0missing/repeated pairs,0DDPpadding; mỗi GPU xử lý1.660pairs/epoch. Đối chiếu410test sample hashes vớiCSV và tính lại overall/per-aspect P/R/F1/accuracy theo evaluator baseline: khớp. Manifest gốc `completed_epochs=null` được giữ nguyên; completion xác minh từ audits/history/checkpoints/steps và test.

| Aspect test Macro F1 | K900/weight1 | K1328/weight1 | Chênh lệch |
|---|---:|---:|---:|
| appearance | 0.7007 | 0.6719 | -0.0288 |
| aroma | 0.7404 | 0.7286 | -0.0117 |
| palate | 0.5985 | 0.6474 | +0.0489 |
| taste | 0.6954 | 0.6848 | -0.0106 |

So run RationaleV3.1 K900/weight1 (`360865721`), val0.6933→0.6737 (−1,96điểm %), test0.6911→0.6851 (−0,60điểm %). K1328 giữ đủ900IDs trước, thêm428pairs (221high+207low). Cùng base/model/Teacher/seed/3epochs/weight1/balance0.05 và1.245updates; coverage và token/compute budget tăng. Teacher low share trong selected pool tăng43/900→250/1328; đây là validator priority, không chứng minh low là nguyên nhân giảm F1.

Palate tăng4,89điểm %, nhưng ba aspect còn lại giảm. SAME F1 giảm0.6526→0.6234 (TP294→269,FN144→169); R1/R2 F1 tăng nhẹ. Chưa có bằng chứng tăng evidence coverage cải thiện tổng thể hoặc giải quyết SAME; một seed không đủ kết luận nhân quả về chất lượng evidence. Không chọn quota theo test đã xem nhiều lần.

Train runtime7.49h; test generation9.26min. GPU peak allocated7.444/7.301GB, reserved14.180/14.271GB. Chỉ giữ `checkpoint-best-e3/` adapter/tokenizer; SHA256 khớp exported best adapter. Lưu24files≈82.3MiB, bỏ các checkpoint khác/optimizer/logs/workers và metadata trùng; không sửa kết quả nguồn.

Artifact: `distillation/results/student/student-qwen3-1.7b-v3.1-rationale-teacher8b-v4-p6-evidence-semantic-2026-10-30-complete-k1328-w1p0-sv363571381`. HTML/state đã tick lượt K1328 hoàn tất; lượt V6.1fraction0.65 vẫn chưa có artifact được xác nhận. RationaleV3.1K1200/weight1 vẫn là đối chiếu tùy chọn, K1328 không được tính là đã chạy đúng K1200.

---

## V7.1 K1200/weight1 — 29/10/2026: đã hoàn tất

`twinhter/v7-1-2710`, latest version2/scriptVersionId363219602. Source và manifest xác nhận StudentQwen3-1.7B, Evidence-FirstV7.1, Teacher8B V4/P6, semantic, K1200, evidence weight1.0, seed42,3epochs. Không suy cấu hình từ tên kernel.

| Evidence quota | High / low selected | Epoch tổng / best | Best val Macro F1 | Test Macro F1 | Test Micro F1 | Accuracy | Invalid |
|---:|---|---|---:|---:|---:|---:|---:|
| 1.200 | 1.057 / 143 | 3 / 3 | 0.6583 | **0.6936** | 0.6879 | 0.6817 | 0 |

Đủ3.320unique Gold pairs/epoch:1.200combined evidence-first targets +2.120label-only; không lặp pair, không DDP padding.415updates/epoch,1.245updates tổng; cả3epoch runtime budget/token audits PASS, cả haiGPU có metrics. Đã đối chiếu410test hashes vớiCSV, parse raw generations thành saved labels và tính lại overall/per-aspect baseline metrics: khớp.410responses có final labels/evidence layout hợp lệ,0generation-cap hits; không coi đây là chứng nhận semantic correctness của evidence.

Test F1 appearance/aroma/palate/taste: **0.7307 / 0.6983 / 0.6063 / 0.7017**. Train runtime8.84h; test generation59.73min. GPU max peak allocated5.493GB/device; reserved13.711GB/device. Chỉ giữ `checkpoint-best-e3/` adapter/tokenizer cùng kết quả/metadata; SHA256 khớp exported best adapter. Source manifest completed_epochs=null được giữ nguyên; completion xác minh từ3epoch audit,history,steps và test.

So V7.1 K900/weight1: val **0.6513→0.6583** (+0,70điểm %), test **0.6729→0.6936** (+2,07điểm %). Số updates cùng1.245. Đối chiếu selection: K1200 giữ đủ900IDs trước, thêm300pairs (200high+100low). Coverage tăng27,11%→36,14%; tổng sequence tokens/epoch tăng1.899.738→2.002.652 (+5,42%). Checkpoint K900best2/K1200best3 và nhiều label targets được conditioned trên Teacher evidence hơn, nên không gọi đây là chứng minh nguyên nhân chỉ do quantity hoặc cùng compute. K1200 tốt hơn trên cả hai split trong phép so này. Run hiện có test F1 cao thứ2 trong ordinary Student artifacts local, sau RationaleV3/Teacher14B0.7053; hơn V6.1/P6 bridge512×0.1 (0.6931) chỉ0.0005, không khẳng định superiority hay chọn hyperparameters theo test.

### Phân tích bổ sung K1200 so với K900/weight1

| Metric | K900 | K1200 | Thay đổi |
|---|---:|---:|---:|
| Test R1 F1 | 0.7116 | 0.7102 | −0.0014 |
| Test R2 F1 | 0.6516 | 0.7182 | +0.0666 |
| Test SAME precision | 0.5736 | 0.6389 | +0.0653 |
| Test SAME recall | 0.7648 | 0.6667 | −0.0982 |
| Test SAME F1 | 0.6556 | 0.6525 | −0.0031 |
| Appearance F1 | 0.6794 | 0.7307 | +0.0512 |
| Aroma F1 | 0.7116 | 0.6983 | −0.0133 |
| Palate F1 | 0.5888 | 0.6063 | +0.0175 |
| Taste F1 | 0.6832 | 0.7017 | +0.0185 |

R2 TP tăng173→209; R1 TP211→223; SAME TP335→292 và FP249→165. Tổng predicted SAME giảm584→457 so với438Gold SAME. Gold MISSING đoán thành class giảm65→37. Tổng TP non-MISSING chỉ tăng719→724 (accuracy0.6770→0.6817), trong khi Macro F1 tăng2,07điểm %: lợi ích chủ yếu là cân bằng lại lỗi và R2, không phải tăng mạnh số nhãn đúng hoặc cải thiện SAME F1. Không kết luận SAME đã được giải quyết.

Auxiliary share của objective log qua3epochs tăng từ17,73%/17,67%/18,88% lên22,49%/22,89%/25,07%; đây là tỷ phần giá trị loss, không phải gradient. Thêm evidence targets đã thay đổi supervision thực sự, nhưng còn thay conditional context và chọn checkpoint. Chưa có semantic audit toàn bộ Student evidence.

So mốc cùng TeacherP6: RationaleV3.1 K900/weight1 có val0.6933/test0.6911, generation9.65min; V6.1 bridge512×0.1 có val0.6747/test0.6931, generation9.46min. V7.1K1200 test cao hơn lần lượt0,25/0,05điểm %, nhưng val thấp hơn và generation59.73min. Kết quả mới cạnh tranh về test, chưa đủ chứng minh tốt hơn hoặc đáng trả thêm inference cost. Gap val-test của run mới là3,53điểm %; không tự diễn giải đó là leakage hay overfitting.

**Chạy tiếp có mục tiêu:** (1) hoàn tất RationaleV3.1 K1200/weight1 (run#6 chưa có artifact), giữ TeacherP6/base init/seed42/3epochs/balance0.05; đối chiếu selected IDs với run này để tách coverage khỏi inference order. (2) Nếu có thêm một quota, Label-FirstV3.1 K1200/weight1 trên cùng1200IDs là phép so gần hơn về thứ tự output; đổi prompt/order vẫn phải công khai. (3) Utility selection đã bàn nên thành nhánh riêng, thử trên RationaleV3.1 với quota/weight cố định và giữ balance; không ghép ngay với thayK/epochs/bridge. V7 chỉ cần lấy nốt test từ checkpoint có sẵn. Chưa cần tăngK>1200, weight>1, epochs hoặc sinh Teacher mới chỉ để đuổi theo test0.6936. Khi chốt claim, chọn cấu hình bằng validation và kiểm seed bổ sung; không gọi test đã xem nhiều lần là holdout chưa dùng.

**Cập nhật nhận xét Evidence-First:** không còn đúng khi gom toàn nhánh thành “chưa có run cạnh tranh”. K1200 đã đạt mốc cạnh tranh về test F1, nhưng val0.6583 còn thấp hơn các mốc RationaleV3.1/P6 và inference vẫn gần1giờ. Phân tích hạ ưu tiên bên dưới được viết trên hai run K900 trước khi có K1200; giữ nó như snapshot, không dùng làm kết luận cho run mới.

Trong kế hoạch6run: **#1/#3/#4/#5 hoàn tất**; #2 V7 train xong nhưng thiếu test; #6 RationaleV3.1 K1200/weight1 chưa có artifact local. Chưa đổi notebook hoặc Teacher data.

---

## Phân tích điểm yếu và hướng cải thiện — tổng hợp đến 28/10/2026

**Kết luận:** các run hiện tại ủng hộ việc cải thiện tính hữu ích và coverage của evidence trên nhánh Rationale/Label-First, trước khi làm pipeline generation phức tạp hơn. Chưa có enhancement nào vượt mốc Rationale V3 + Teacher14B V3 (test0.7053). Với Teacher8B P6, các mốc đáng giữ là RationaleV3.1 K900/weight1 (val0.6933, test0.6911), Label-FirstV3.1 K900/weight0.4 (val0.6702, test0.6882), V6.1 bridge512×0.1 (val0.6747, test0.6931). Đây là mốc mô tả kết quả đã xem, không phải chọn hyperparameter bằng test.

Phạm vi: ordinary distillation, tập test410pairs, evaluator baseline hiện tại; F1 dưới đây là **Macro-class F1**, dạng0.x. Không thay MISSING semantics, Gold labels hoặc split. Chưa chạy thêm training/inference và chưa sửa notebook khi viết phần này. Các snapshot dưới đây giữ lịch sử; trạng thái mới nhất nằm ở phần tổng hợp này.

### A. Các điểm yếu có bằng chứng

**1. Curriculum V4 chưa chứng minh hữu ích với quyết định nhãn.** Giữ Student1.7B/Rationale và nguồn Teacher8B V3, V3 đạt val0.6903/test0.6775; V4 đạt val0.6816/test0.6663. Auxiliary dùng đúng cùng1.423IDs và evidence. Palate giảm0.6441→0.6034, aroma0.7138→0.6932; taste tăng0.6572→0.6646. H4 xếp độ khó theo NLL từ evidence của frozen base Student: score này đo độ dễ sinh evidence, không trực tiếp đo evidence giúp dự đoán Gold thế nào. **Quan sát:** V4 không cải thiện. **Chưa xác định:** curriculum là nguyên nhân, vì prompt, runtime/custom-loss handling và checkpoint được chọn cũng khác; không suy từ bảng này rằng mọi curriculum đều có hại.

**2. Evidence grounded vẫn có thể thiếu thông tin quyết định.** Teacher8B P6 train ID81 có source `mouthfeel to be a little watery`, nhưng target palate là `Review 1: NONE | Review 2: NONE`. ID195 có `Mouthfeel is smooth as silk` ở Review1, target palate vẫn NONE cả hai phía. Gold palate=MISSING không có nghĩa cả hai review đều không có evidence; chỉ cần một phía thiếu là đủ. Trên cùng841auxiliary IDs giữa TeacherV3/P6, số dòng palate NONE cả hai review tăng491→620; aroma345→431. Các counts không chứng minh mọi thay đổi đều sai, nhưng hai source examples xác nhận lỗi bỏ sót thực sự. **Hệ quả có thể có:** Student được giám sát chép NONE trong một số trường hợp có evidence. Chưa đo tỷ lệ lỗi semantic toàn corpus hoặc chứng minh nó giải thích bao nhiêu F1 giảm. High/low hiện là tín hiệu validator, không phải chứng nhận semantic quality.

**3. Auxiliary selection dễ lệch khỏi các quyết định khó.** Trong1.423auxiliary pairs, Teacher8B V3 có2.463/5.692Gold aspect labels là MISSING; P6 có2.709/5.692. Riêng palate R2 giảm127→69, palate non-MISSING418→333. Gold-label task vẫn giữ đủ3.320pairs. V3.1 đã cải thiện điểm này bằng balanced selection: K900=857high+43low, max_gap0.05; không được mô tả V3.1 như vẫn chưa có cân bằng. Tuy nhiên, cân bằng nhãn của pairs không đảm bảo evidence đúng/đủ ở mỗi aspect; marginal balance cũng không đảm bảo cùng phân phối tổ hợp bốn labels, độ dài hoặc độ khó.

**4. Học evidence chưa chắc giúp quyết định; Evidence-First hiện có đánh đổi bất lợi.** So gần nhất giữ Student1.7B, TeacherP6, K900,3epochs và additive section loss; hai nhánh vẫn khác prompt/output order và vị trí evidence trong context dự đoán labels:

| Strategy | Weight | Best val F1 | Test F1 | Test generation |
|---|---:|---:|---:|---:|
| Label-First V3.1 | 0.4 | 0.6702 | 0.6882 | 10.14min |
| Evidence-First V7.1 | 0.4 | 0.6616 | 0.6588 | 64.56min |
| Label-First V3.1 | 1.0 | 0.6761 | 0.6779 | 10.48min |
| Evidence-First V7.1 | 1.0 | 0.6513 | 0.6729 | 58.90min |

Generation time là measurement của từng session, không phải throughput benchmark phần cứng được kiểm soát. Tuy vậy, V7.1 cần sinh evidence trước labels và đều tốn hơn rõ rệt trong hai lượt đã chạy. Cả410test outputs/run parse hợp lệ, evidence layout hợp lệ và không hit generation cap: chưa có bằng chứng lỗi parser/truncation là nguyên nhân F1 thấp. Nội dung evidence do Student sinh chưa có semantic audit toàn tập; không kết luận đã chứng minh lỗi evidence lan sang labels. Train cung cấp Teacher prefix chuẩn còn test dùng Student prefix tự sinh là một mismatch có thật của thiết kế, nhưng mức ảnh hưởng cần đo.

Ở weight1, V7.1 so với Label-FirstV3.1: TP R2 giảm207→173, TP R1 giảm228→211, TP SAME tăng280→335; Gold MISSING bị đoán thành class tăng45→65. Test Macro F1 giảm dù tổng TP ba lớp tăng715→719. Vấn đề là phân bố lỗi/precision-recall, không đơn thuần số labels đúng hoặc format. Chưa có test V7; không gộp V7 vào kết luận thất bại đã xác nhận trên test.

**5. Tăng auxiliary strength không giải quyết đồng đều bốn aspects.** Với RationaleV3.1/1.7B, weight0.4→1 tăng test0.6837→0.6911 nhưng palate giảm0.6389→0.5985. Label-FirstV3.1/1.7B cùng thay đổi weight làm test giảm0.6882→0.6779 dù val tăng0.6702→0.6761. V6.1 bridge512×0.1→512×0.5 làm val tăng0.6747→0.6866 nhưng test giảm0.6931→0.6832; appearance giảm0.7103→0.6569 trong khi taste tăng0.6671→0.6967. Không có quan hệ đơn điệu “evidence loss lớn hơn là tốt hơn”; không lấy riêng palate thấp để khẳng định cứ tăng trọng số palate sẽ giúp.

**6. Bridge có tín hiệu tốt nhưng contribution chưa tách khỏi training exposure.** V4/P6 test0.6722, V6.1/P6 các cấu hình đạt0.6810–0.6931. Bridge reviews+Teacher evidence→labels chỉ dùng khi train; lúc test chỉ có reviews. Đây là transfer qua weights chung, không phải model dùng Teacher evidence trực tiếp ở deployment. Budget V4=1.779updates; bridge256=1.875; bridge512=1.971. Chưa có matched replay artifact để biết tăng F1 đến từ evidence hay thêm Gold-label updates/schedule. Task_scale cũng không đồng nghĩa phần trăm loss hoặc gradient.

**7. Giới hạn của bằng chứng hiện có.** Phần lớn chỉ seed42, val420/test410pairs. Palate test chỉ181Gold non-MISSING so với taste375; nên báo counts cùng F1 để hiểu độ nhạy, không redesign evaluator. Có nhiều lần xem test khi phát triển nên nguy cơ thích nghi vào test tăng; không gọi test đã dùng nhiều lần là holdout chưa từng xem. Chênh V6.1/P6 best0.6931 với Label-FirstV3/8B0.6928 chỉ0.0003, chưa chứng minh superiority. So V3.1 với V3 còn thay Teacher corpus, selection, loss và update budget; cùng số Gold pairs/records cũng không đồng nghĩa cùng token compute.

### B. Các hướng cải thiện phù hợp với hiện tại

Không ưu tiên soft-label/logit KD, Token Cleaning V5, model mới hoặc pipeline inference nhiều bước ở vòng này. Giữ Student1.7B, main objective đủ bốn labels,2×T4,3epochs, nguồn Teacher8B đang có. Các hướng dưới là đề xuất có điều kiện, chưa triển khai hoặc có kết quả mới.

| Ưu tiên | Hướng | Thay đổi cụ thể | Chi phí/đánh đổi |
|---|---|---|---|
| 1 | Tách contribution của curriculum | Chạy V4 cùng TeacherV3/1.423IDs, cùng prompt hiện tại/runtime/budget, chỉ tắt curriculum. So với V4 curriculum-on đã có. Không gọi đây là reproduce V3. | Dễ; một run. Bỏ scoring trước train, inference vẫn labels-only. Đây là kiểm chứng cơ chế trước khi enhance tiếp. |
| 2 | Cải thiện coverage bằng nhánh đang có tín hiệu | Hoàn tất RationaleV3.1 K1200/weight1 so với K900/weight1. Giữ balanced selector,max_gap0.05,Gold coefficient,seed,3epochs và init base. Log quota thực tế,IDs,16aspect/label gaps. | Dễ; một run dự kiến đã có trong plan. Giữ1.245updates nhưng thêm evidence sequences; compute không match. K1200 có thể bị giảm nếu solver không đủ quota. Chưa có bằng chứng chắc sẽ tăng F1. |
| 3 | Student-aware evidence selection | Trên train, frozen Student dùng cùng bridge/scoring prompt để đo mean Gold-label CE với/không có evidence: Δ=CE(y\|x,e)−CE(y\|x). Ưu tiên evidence làm Δ giảm trong quota/balance đã chốt; inference labels-only. So selector balanced cũ ở cùng K, không đồng thời đổi weight. | Trung bình; thêm hai scoring contexts offline, không cần Teacher mới/online Teacher. Score phụ thuộc scorer/prompt và có thể thiên vị shortcut do Teacher đã thấy Gold; không phải semantic validator hoặc proof of causal usefulness. |
| 4 | Giám sát evidence theo độ tin cậy từng aspect | Audit nhỏ trên train, gồm cả MISSING/non-MISSING và hai phía review, để xác định lỗi NONE/thiếu evaluation/negation. Với lỗi đã xác minh, chỉ repair/regenerate các ID/aspect đó; lưu corpus revision riêng. Trong Student, mask loss auxiliary của aspect chưa đáng tin, giữ đủ bốn Gold-label targets. Không mask toàn bộ MISSING hoặc coi low là sai. | Dễ cho audit, trung bình cho builder/masks và regenerate. Có thể dùng ít auxiliary tokens hơn; phải log active aspects/tokens và chuẩn hóa loss rõ. Grounding bằng từ khóa đơn thuần không đủ để tự động sửa NONE. |
| 5 | Kiểm tra bridge rồi mới tăng strength | Replay control dùng đúng512IDs/scale0.1/budget của evidence bridge, chỉ bỏ Teacher evidence khỏi extra input. Sau khi biết evidence giúp hơn replay mới cân nhắc bridge robustness. | Dễ bằng option đã có, một run. Đây là phép đo contribution, không phải enhancement bảo đảm tăng F1. Chưa cần thêm sweep count/scale hoặc thêm generation khi test. |

**Cơ sở nghiên cứu cho hướng3:** MoRSD, Findings EMNLP2025, dùng độ hữu ích của rationale đối với việc Student sinh answer để hỗ trợ selection. Với SUDO, dùng mean CE của joint bốn Gold labels là adaptation, không phải exact joint posterior hoặc reproduce nguyên paper. Nguồn: [Towards Efficient CoT Distillation](https://aclanthology.org/2025.findings-emnlp.413/). Hướng4 phù hợp với bài học cần xét relevance/nội dung rationale, ngoài validity, từ [Does Rationale Quality Matter?, Findings ACL2025](https://aclanthology.org/2025.findings-acl.1119/); paper dùng miền khác và LLM evaluator, không chứng minh các masks SUDO đề xuất sẽ tăng F1. Không cần mặc định thêm model audit.

**Evidence-First không phải phép kiểm phủ định toàn bộ cascaded distillation.** V7.1 là một sequence evidence→labels; CasCoD tách hai bước. [CasCoD, EMNLP2024](https://aclanthology.org/2024.emnlp-main.875/) là căn cứ phân biệt thiết kế, không phải lý do bắt buộc chạy thêm phiên bản đắt hơn sau khi V7.1 chưa cho lợi ích. Tạm hạ ưu tiên V7.1 K1200; V7 đã train thì có thể lấy nốt test bằng adapter có sẵn, không cần train lại.

### C. Thứ tự thực hiện gọn và tiêu chí quyết định

1. Nếu chỉ ưu tiên tìm mức tăng F1 ngay: **RationaleV3.1 K1200/weight1** trước, vì gần run có val tốt nhất trong nhánh P6 và không thêm task hoặc inference. Nếu ưu tiên biết vì sao V4 giảm: làm **curriculum-off** trước.
2. Sau đó thử **student-aware selection ở K cố định**, dùng balanced constraints hiện có. Pilot scoring50train pairs để đo thời gian và kiểm score không chủ yếu thưởng cho missing/marker; không suy tốc độ toàn tập từ chi phí model load.
3. Song song audit nội dung50train pairs chọn trước, gồm cả các trường hợp MISSING; báo riêng hai ID81/195 là diagnostic examples đã biết, không gộp chúng thành prevalence sample ngẫu nhiên. Chỉ quyết định regenerate/mask từ kết quả audit, không sinh lại toàn Teacher corpus vì vài ví dụ.
4. Khi đã chọn một treatment khả thi theo validation, chạy replay control/seed bổ sung để chốt claim. Không mở toàn bộ ablation cùng lúc, không đổi nhiều biến để đuổi theo test.

Log tối thiểu: val overall và4aspect F1, per-class TP/FP/FN và MISSING transitions, selected IDs/high-low, active auxiliary aspects/tokens, actual updates, token compute, runtime và GPU memory. Với EF nếu phân tích tiếp, thêm missing-evidence/negation audit trên Student outputs; layout validity hiện có chưa phải metric semantic quality. Không yêu cầu mọi aspect phải cùng tăng để công nhận run, nhưng phải công khai trade-off và không chọn hyperparams theo test aspect.

**Điều nên giữ / tạm dừng:** giữ các mốc V3, RationaleV3.1 và bridge V6.1 để so sánh; tạm dừng mở rộng Evidence-First hoặc tăng loss/bridge vô hướng. Chưa có bằng chứng model Teacher lớn hơn luôn tốt hơn, evidence dài hơn luôn hữu ích hơn, hoặc auxiliary phải dùng hết mọi accepted pair. Điểm cần cải thiện trước là evidence hỗ trợ quyết định nào, ở aspect nào và với chi phí bao nhiêu.

---

## V7 Evidence-First — 28/10/2026: train xong, chưa có test

`twinhter/v7-27-10-1-7b`, version2/scriptVersionId362900747. Metadata xác nhận StudentQwen3-1.7B, Teacher8B V4/P6, semantic, seed42, label-only fraction0.70, token weights label8/aux1. Đã đủ3epochs/1.779updates, cả haiGPU,3epoch budget/token audit PASS. Mix3.320Gold-only +1.423combined (1.153high+270low),4.744slots gồm1DDP padding/epoch.

Validation Macro-class F1 epoch1/2/3: **0.6127 / 0.6450 / 0.6531**; best epoch3. Train11.00h. Chỉ giữ best epoch3 adapter/tokenizer (SHA khớp exported best), validation best report, lịch sử, audit và metadata.

**Chưa có test metrics/predictions trong ZIP**, hai inference worker status199. Không suy ra đã có398predictions lưu được; không đủ bằng chứng kết luận nguyên nhân dừng. Run #2 chỉ hoàn tất training, chưa tick hoàn tất end-to-end. Cần test evaluation bằng adapter đã lưu; không cần train lại để lấy test. Trong6run: #1/#3/#5 hoàn tất; #2 thiếu test; #4/#6 chưa có artifact local. Các snapshot bên dưới giữ lịch sử tại thời điểm tải.

---

## V6.1 Rationale bridge512×0.5 — 28/10/2026

Run #5 đã hoàn tất. Notebook `nguynnguynhung/student-1-7-env-v6-1-1710`, latest version4, scriptVersionId362904047. Metadata/source xác nhận V6.1 Rationale, StudentQwen3-1.7B, Teacher8B V4/P6, evidence bridge512pairs/task_scale0.5, curriculum bật, Token Cleaning off; không suy từ tên notebook.

| Epoch tổng / best | Best val Macro F1 | Test Macro F1 | Test Micro F1 | Accuracy | Invalid |
|---|---:|---:|---:|---:|---:|
| 3 / 3 | 0.6866 | 0.6832 | 0.6767 | 0.6780 | 0 |

Đã kiểm410test hashes với CSV local, tính lại overall/per-aspect metrics bằng evaluator baseline: khớp source metrics. Budget5.255examples/epoch =3.320Gold +1.423evidence +512bridge;657updates/epoch,1.971updates hoàn tất, cả haiGPU có metrics. Source không lưu actual slot-exposure epoch audit riêng; không tuyên bố đã kiểm từng slot bằng audit runtime.

Chỉ giữ `checkpoint-best-e3/` (adapter/tokenizer, SHA khớp exported best adapter), kết quả, lịch sử và metadata; source manifests giữ nguyên. Train runtime8.59h; scoring reference22.26min; test generate7.80min. Test Macro F1 theo appearance/aroma/palate/taste: 0.6569, 0.7296, 0.6282, 0.6967.

Trong kế hoạch6run: #1/#3 V7.1 K900 đã hoàn tất; #5 này hoàn tất. Còn #2 V7, #4 V7.1 K1200/weight1, #6 RationaleV3.1 K1200/weight1 chưa có artifact local. Các đề xuất “chạy tiếp” trong snapshot24/10 phía dưới là thông tin lịch sử.

---

## V7.1 Evidence-First — 28/10/2026

Đã tải và xác minh đúng hai version của `nguyentwinhter/v7-1-23-07`: version1 = scriptVersionId362896208; version2 =362896393. Cả hai là StudentQwen3-1.7B, Teacher8B V4/P6, semantic, seed42, 3epochs/1.245updates, 3.320Gold pairs với900combined evidence-first targets (857high +43low). Selected IDs và balance config khớp giữa hai run; không suy cấu hình từ tên kernel.

| Run kế hoạch | scriptVersionId | Evidence weight | Epoch tổng / best | Best val Macro F1 | Test Macro F1 | Test Micro F1 | Accuracy |
|---|---|---:|---|---:|---:|---:|---:|
| #1 | 362896208 | 1.0 | 3 / 2 | 0.6513 | 0.6729 | 0.6701 | 0.6770 |
| #3 | 362896393 | 0.4 | 3 / 2 | 0.6616 | 0.6588 | 0.6533 | 0.6573 |

Đã tính lại overall/per-aspect metrics bằng evaluator baseline: khớp source metrics;410/410test hashes khớp CSV local. Raw generations parse đúng thành predictions đã lưu; cả410responses có final labels hợp lệ,0generation cap hits. Evidence content không được chấm bằng F1; layout hợp lệ không chứng minh ngữ nghĩa evidence đúng.

Chỉ giữ best validation LoRA adapter + tokenizer ở `checkpoint-best-e2/` của từng run; SHA256 khớp exported best adapter. Source manifests giữ nguyên (completed_epochs=null); hoàn tất3epochs được xác minh từ training audit, validation history và actual steps. Không giữ các checkpoint khác, optimizer/scheduler/RNG, worker/status hoặc duplicate reports theo epoch.

| Weight | Appearance F1 | Aroma F1 | Palate F1 | Taste F1 | Train runtime | Test generate |
|---|---:|---:|---:|---:|---:|---:|
| 1.0 | 0.6794 | 0.7116 | 0.5888 | 0.6832 | 8.64h | 58.90min |
| 0.4 | 0.6910 | 0.6913 | 0.5468 | 0.6642 | 8.40h | 64.56min |

Weight1.0 có test F1 cao hơn0.4, nhưng validation thấp hơn; không chọn hyperparameter từ test. Chưa có bằng chứng V7.1 vượt Label-FirstV3.1 từ các lượt này. Đây là hai run #1/#3 đã hoàn tất trong kế hoạch6run; chưa có artifact local cho #2 V7, #4 V7.1 K1200, #5 V6.1 bridge512×0.5, #6 RationaleV3.1 K1200/weight1.

---

## Cập nhật gần đây: V3.1 và bridge V6.1

Đọc trực tiếp artifact, manifest, metrics, selection và audit đang có local; không suy model/version từ tên kernel. Các bảng cập nhật dưới đây gồm **12 run/comparison hoàn tất**, cùng **410 test pairs**, không có prediction invalid. Teacher đều là **Qwen3-8B V4/P6 evidence**, SHA256 `2f30434980a40a2abe6b2696fa8247d9a6dd6cb383b09054347f27cdb88263e1`. F1 là **Macro-class F1**, trình bày dạng 0.x; checkpoint được chọn bằng validation. Đây là tổng hợp artifact đã tải, không kiểm tra có run Kaggle mới hơn chưa tải.

### V3.1 — cùng 900 evidence pairs, so hệ số loss

Cả tám run dùng cùng selected IDs: **857 high + 43 low**, chiếm **27,11%** của 3.320 Gold pairs; balance tolerance 0,05. Loss là `L_label + weight × L_evidence`; mọi Gold pair vẫn học labels. Seed42, LR2e-4, effective batch8. Student1.7B chạy3epochs/1.245updates; Student0.6B chạy5epochs/2.075updates. Best epoch đều là epoch cuối trong tám run này.

| Ngày artifact | Student | Strategy | Evidence weight | Epochs | Best val F1 | Test F1 |
|---|---|---|---:|---:|---:|---:|
| 21/10 | 1.7B | Rationale | 0.4 | 3 | 0.6866 | 0.6837 |
| 22/10 | 1.7B | Rationale | 1.0 | 3 | 0.6933 | 0.6911 |
| 21/10 | 1.7B | Label-First | 0.4 | 3 | 0.6702 | 0.6882 |
| 22/10 | 1.7B | Label-First | 1.0 | 3 | 0.6761 | 0.6779 |
| 22/10 | 0.6B | Rationale | 0.4 | 5 | 0.6575 | 0.6307 |
| 23/10 | 0.6B | Rationale | 1.0 | 5 | 0.6623 | 0.6573 |
| 22/10 | 0.6B | Label-First | 0.4 | 5 | 0.6625 | 0.6469 |
| 23/10 | 0.6B | Label-First | 1.0 | 5 | 0.6587 | 0.6555 |

**Đã quan sát:** tăng weight0.4→1.0 tăng test F1 Rationale1.7B **0,74 điểm %**, Rationale0.6B **2,66 điểm %**, Label-First0.6B **0,86 điểm %**; Label-First1.7B giảm **1,03 điểm %**. Validation không đi cùng chiều test ở hai phép so Label-First. Không có một weight tốt nhất chung cho mọi strategy/model, và không chọn hyperparameter chỉ dựa vào test đã quan sát.

### Rationale1.7B — V4 và bridge V6.1

Cùng TeacherP6,3epochs,seed42,LR2e-4,label fraction0.7; auxiliary pool1.423pairs gồm1.153high+270low. `task_scale` nhân loss mỗi bridge example, không phải fraction của dataset hoặc gradient.

| Version | Bridge pairs × scale | Best val F1 | Test F1 | Optimizer updates | Train runtime |
|---|---|---:|---:|---:|---:|
| V4 | off | 0.6795 | 0.6722 | 1.779 | 7,06h |
| V6.1 | 256 × 0.1 | 0.6833 | 0.6810 | 1.875 | 7,54h |
| V6.1 | 256 × 0.5 | 0.6727 | 0.6898 | 1.875 | 8,15h |
| V6.1 | 512 × 0.1 | 0.6747 | 0.6931 | 1.971 | 8,49h |

Hai run ngày23/10 có script IDs **361206497** và **361206648**. Dù kernel tên `student-v5-2210`, metadata xác nhận **V6.1, Token Cleaning off**; không tính thành kết quả V5. Best epoch của cả bốn run trong bảng là3.

**Đã quan sát:** cùng256pairs, tăng scale0.1→0.5 tăng test F1 **0,89 điểm %** nhưng giảm validation **1,06 điểm %**; cùngscale0.1, tăng256→512pairs tăng test **1,22 điểm %** nhưng giảm validation **0,86 điểm %**, đồng thời thêm96updates/3epochs. Bridge đóng góp lần lượt **0,384% / 1,612% / 0,799%** giá trị loss đã log ở ba run V6.1, không phải tỷ lệ gradient. Chưa có matched replay control để tách lợi ích evidence khỏi Gold replay/training exposure.

### Đối chiếu các mốc đã chạy

| Mốc | Teacher | Test Macro F1 |
|---|---|---:|
| Rationale V3 / Student1.7B | 14B V3 | 0.7053 |
| Label-First V3 / Student1.7B | 8B V3 | 0.6928 |
| Label-First V2 / Student0.6B | 8B V2 | 0.6839 |
| Label-First V3 / Student0.6B | 8B V3 | 0.6683 |

V6.1/P6 mới nhất0.6931 chỉ hơn mốc Label-FirstV3/8B0.6928 khoảng **0,03 điểm %**: không gọi đây là thắng có ý nghĩa. RationaleV3.1/1.7B0.6911 gần mốc này, nhưng vẫn thấp hơn RationaleV3/14B0.7053. Với0.6B, RationaleV3.1/weight1 hơn RationaleV3/8B0.6406; Label-FirstV3.1/weight1 chưa vượt Label-FirstV2/V3. Teacher/corpus và training budget khác nhau nên đây là mốc tham chiếu, không phải phép đo riêng hiệu ứng version.

### Điểm yếu còn lại, có dẫn chứng

1. **Evidence weight không cải thiện đồng đều.** Rationale1.7B tăng F1 tổng khi weight lên1, nhưng palate giảm **0.6389→0.5985**. Label-First1.7B giảm appearance **0.6853→0.6509**, trong khi val F1 tổng vẫn tăng. Vì vậy không đủ cơ sở giải thích mọi gap bằng “evidence còn quá yếu”; cần đọc từng aspect và khác biệt giữa splits.
2. **Coverage hiện chỉ900pairs.** Dù TeacherP6 có1.802accepted, V3.1 chỉ giám sát evidence trên27,11%pairs. Đây là giới hạn có thật; chưa chứng minh tăng coverage sẽ tăng F1. So V3.1 với V3 lịch sử còn đổi Teacher source, sampling, loss và update budget:1.245updates/3epochs thay vì1.779 ở mix4.743records. Không gán toàn bộ chênh lệch cho chất lượng evidence.
3. **Tối ưu train loss chưa đồng nghĩa generalization.** Ví dụ Rationale0.6B/weight1: main train CE giảm **0.2420→0.0226** qua5epochs, Gold-label validation CE tăng **0.2479→0.4307**, dù val F1 vẫn tăng. Đây là dấu hiệu generalization/calibration cần theo dõi; không đủ để kết luận thêm epoch sẽ giúp.
4. **Bridge chưa khắc phục đều cả bốn aspects.** Run512×0.1 đạt appearance/aroma/palate/taste **0.7103 / 0.7599 / 0.6337 / 0.6671**; run256×0.5 có taste0.6950. F1 tổng tăng có đánh đổi giữa aspects, và cả hai run mới có val thấp hơn256×0.1.
5. **Evidence chỉ là supervision phụ hoặc train-only input.** Rationale tách hai tasks; Label-First sinh labels trước evidence; bridge được cấp Teacher evidence khi train nhưng inference không có. Những thiết kế này không bảo đảm Student thực sự dùng evidence để quyết định labels khi test. Grounding validator cũng không chứng minh evidence giữ đúng sentiment/scope hoặc đủ thông tin. Đây là giới hạn phương pháp, không phải lỗi đã được xác nhận từ F1 đơn lẻ.
6. **Chưa định lượng độ ổn định theo seed.** Các run này đều seed42; khoảng cách nhỏ không đủ chứng minh superiority. Controls/multiple seeds cần khi chốt claim paper; không cần mở toàn bộ ablation trước giai đoạn tìm cấu hình khả thi.

### Thứ tự chạy tiếp đề xuất

**Ưu tiên1 — RationaleV3.1, Student1.7B, tăng coverage thay vì tăng weight tiếp.** Notebook `SUDO_Student_Rationale_V3_1.ipynb`; dùng lại Teacher8B V4/P6. Đặt `EVIDENCE_PAIRS=1200`, `EVIDENCE_LOSS_WEIGHT=1.0`, `EVIDENCE_BALANCE={"max_gap":0.05,"allow_smaller_quota":True}`. Giữ3epochs/LR2e-4/batch1/accum4/2GPU/seed42/input2048/total2560, khởi tạo từbase, OUTPUT_DIRriêng. CPU feasibility check với chính code selection và SciPy1.13.1 chọn đủ **1.200=1.057high+143low**, max gap **4,9701điểm %**, coverage36,14%. Không sửa Teacher JSONL. Giữ415updates/epoch nhưng Rationale có thêm300evidence sequences/epoch; compute không cố định. Đây là giả thuyết cần kiểm bằng validation.

**Ưu tiên2 — hoàn tất cấu hình bridge512×0.5.** Notebook `SUDO_Student_Rationale_V6_1.ipynb`, `BRIDGE={"mode":"evidence","pairs":512,"task_scale":0.5}`; giữ TeacherP6, Student1.7B,3epochs và các settings khác giống hai run23/10. Cấu hình này chưa có trong artifact; đổi scale so với512×0.1 hoặc đổi count so với256×0.5. Không cần checkpointStudent cũ. Đây là thử nghiệm tiếp, không bảo đảm tăng F1; nếu validation vẫn kém thì dừng tăng strength. Cả evidence/replay về sau phải match512IDs/scale/1.971updates để đo đóng góp riêng củaTeacher.

Teacher path Kaggle dùng chung:

```text
/kaggle/input/datasets/nguyentwinhter/teacher-evd-8b-v4-1710/teacher-qwen3-8b-v4-p6-evidence-semantic-2026-10-16-complete.jsonl
```

Chưa cần sinh Teacher mới. **V5 Token Cleaning thật sự chưa có kết quả local**, cũng chưa có Label-FirstV4/V6.1; để sau hai run ưu tiên trên. V5 cần upload bestV4 adapter cùng Student/strategy làm frozen scoring reference; training vẫn từbase. Không sửa notebook hoặc hyperparameter mặc định khi viết tổng hợp này.

---

## Snapshot lịch sử — đối chiếu ngày17/10/2026

Phần dưới giữ phân tích21run đã có tại thời điểm17/10; số lượng run, “chưa chạy” và thứ tự ưu tiên trong snapshot này là thông tin lịch sử. Dùng phần cập nhật24/10 phía trên cho tình trạng hiện tại.

Báo cáo dùng artifact thực tế trong workspace. Đã tính lại **21 run Student evidence** từ prediction trên cùng **410 test pairs**: overall/per-aspect F1, accuracy, pair exact và số prediction invalid đều khớp metrics đã lưu; các sample hash có trong prediction đều khớp test CSV. Không chạy lại training hoặc inference. Các run Explanation V1 và baseline được tách riêng vì nguồn audit khác.

**Kết quả chính:** V6.1 cải thiện so với V4 ở cả hai nguồn Teacher 8B, nhưng chưa vượt các mốc V2/V3 mạnh nhất. Best test Macro-class F1 trong các run evidence hiện có vẫn là **70,53%: Student 1.7B Rationale V3 + Teacher 14B V3**.

## 1. Quy ước để so sánh đúng

- F1 trong báo cáo là **test Macro-class F1**, trừ khi ghi rõ Micro F1 hoặc F1 theo aspect. Macro-class F1 tổng gộp confusion counts trên tất cả aspect rồi trung bình ba lớp; không phải trung bình bốn F1 aspect.
- Giữ evaluator baseline: `R1/R2/SAME` là ba lớp PRF; `MISSING/MISSING` không tạo TP, gold MISSING/pred class tạo FP, gold class/pred MISSING tạo FN. Accuracy chính tính trên 1.062 gold non-MISSING; pair exact yêu cầu đúng cả bốn nhãn, kể cả MISSING.
- Các giá trị trong bảng là **%**. Chênh lệch ghi bằng **điểm phần trăm (đpt)**. Epoch ghi `đã train / checkpoint được chọn bằng validation`, không chọn checkpoint bằng test.
- Teacher V3 của bốn run ngày 17/10 là nguồn V3 được revalidate sang contract V4, không phải Teacher sinh lại bằng prompt V4. Teacher V4/P6 là một lượt sinh evidence mới. Model Teacher của cả bốn run đều là Qwen3-8B.
- Ngày ở bảng lịch sử lấy từ metadata artifact; bốn run mới dùng ngày checkpoint theo Asia/Ho_Chi_Minh. Tên kernel hoặc output folder không quyết định model/version.

## 2. Bốn run V4/V6.1

Các run này đều là **Rationale, Student Qwen3-1.7B**, semantic/gold/evidence, seed 42, NF4, DDP hai GPU, LR `2e-4`, batch/GPU 1, gradient accumulation 4, LoRA r16/alpha32/dropout0.05, input 2048 và tổng train 2560 tokens, review đầy đủ. Tất cả hoàn tất 3 epochs; test invalid = 0.

| Student + nguồn Teacher | Kaggle scriptVersionId | Epoch train/best | Best val F1 | Test Macro F1 | Test Micro F1 | Accuracy | Pair exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| V4 + Teacher 8B V3 | 359080352 | 3/3 | 68,16 | 66,63 | 66,07 | 66,29 | 33,17 |
| V4 + Teacher 8B V4/P6 | 359113898 | 3/3 | 67,95 | 67,22 | 66,57 | 66,76 | 34,63 |
| V6.1 + Teacher 8B V3 | 359109774 | 3/2 | 67,01 | 67,83 | 67,40 | 66,76 | 35,61 |
| V6.1 + Teacher 8B V4/P6 | 359114697 | 3/3 | 68,33 | 68,10 | 67,45 | 67,51 | 35,12 |

| Phép so | Δ test Macro F1 |
|---|---:|
| V6.1 − V4, cùng Teacher V3 | +1,20 đpt |
| V6.1 − V4, cùng Teacher V4/P6 | +0,88 đpt |
| Teacher V4/P6 − Teacher V3, cùng Student V4 | +0,59 đpt |
| Teacher V4/P6 − Teacher V3, cùng Student V6.1 | +0,26 đpt |

### Khác biệt implementation thực sự được bật

| Thành phần | V4 Rationale | V6.1 Rationale |
|---|---|---|
| Main task | Reviews → đủ 4 gold labels | Giữ nguyên |
| Auxiliary task | Reviews → evidence của 4 aspects | Giữ nguyên |
| Curriculum H4 | Frozen base Student score; strength 0.6 → 0.3 → 0 | Giữ nguyên |
| Bridge H5 | Tắt | 256 train pairs: reviews + Teacher evidence → đủ 4 gold labels; scale 0.1 |
| Token Cleaning H3 | Tắt | Tắt; V6.1 kế thừa V4, tách biệt V5 |
| Swap H6 | 0 | 0 |
| Section loss H1 của Label-First | Không áp dụng vì strategy=rationale | Không áp dụng |
| Examples/epoch trước padding | 3.320 label + 1.423 evidence = 4.743 | Thêm 256 bridge = 4.999 |
| Examples/epoch sau DDP padding | 4.744 | 5.000 |
| Optimizer steps/epoch; toàn run | 593; 1.779 | 625; 1.875 |

Inference của cả hai vẫn **reviews → đủ 4 labels**, không nhận Teacher evidence. Bridge là nhánh phụ chỉ dùng khi training. Fraction 0.7 tạo mix 3.320 label + 1.423 auxiliary trước khi thêm bridge; không phải 70% gradient. Hai bản Student chọn đúng cùng 1.423 auxiliary IDs khi dùng cùng nguồn Teacher.

### F1 theo aspect

Các cột dưới đây đều là **Macro-class F1 trong từng aspect**.

| Run | Appearance | Aroma | Palate | Taste |
|---|---:|---:|---:|---:|
| V4 + Teacher 8B V3 | 68,15 | 69,32 | 60,34 | 66,46 |
| V4 + Teacher 8B V4/P6 | 68,15 | 71,79 | 60,15 | 66,78 |
| V6.1 + Teacher 8B V3 | 70,34 | 74,68 | 57,78 | 65,61 |
| V6.1 + Teacher 8B V4/P6 | 68,97 | 71,54 | 62,76 | 67,79 |

- **Cùng Teacher V3:** V6.1 tăng appearance **+2,19** và aroma **+5,36 đpt**, nhưng giảm palate **−2,56** và taste **−0,85 đpt**. Tổng F1 tăng chủ yếu ở hai aspect đầu, không phải cải thiện toàn diện.
- **Cùng Teacher V4/P6:** V6.1 tăng appearance **+0,81**, palate **+2,62**, taste **+1,01 đpt**, aroma giảm **−0,25 đpt**. Đây là phân bố cải thiện đều hơn.
- **Đổi Teacher V3 → V4/P6 trong V6.1:** palate tăng **+4,99**, taste **+2,18**, nhưng appearance giảm **−1,37**, aroma giảm **−3,14 đpt**. F1 tổng chỉ tăng 0,26 đpt vì có đánh đổi giữa aspects.

### Theo nhãn và lỗi thực tế

| Run | F1 R1 | F1 R2 | F1 SAME | Recall SAME | Gold non-MISSING đúng / 1.062 | Gold MISSING bị đoán thành class |
|---|---:|---:|---:|---:|---:|---:|
| V4 + Teacher 8B V3 | 68,22 | 69,45 | 62,23 | 63,01 | 704 | 50 |
| V4 + Teacher 8B V4/P6 | 68,99 | 69,41 | 63,26 | 67,81 | 709 | 49 |
| V6.1 + Teacher 8B V3 | 71,51 | 72,12 | 59,87 | 52,97 | 709 | 43 |
| V6.1 + Teacher 8B V4/P6 | 71,25 | 69,49 | 63,55 | 66,67 | 717 | 49 |

V6.1 + Teacher V3 tăng F1 R1/R2 nhưng recall SAME giảm từ **63,01% xuống 52,97%**; số gold SAME đoán đúng giảm **276 → 232**. Đổi sang Teacher V4/P6 tăng số SAME đúng lên **292**, nhưng FP SAME tăng **105 → 189** so với V6.1 + Teacher V3. Đây là thay đổi cân bằng precision/recall, không thể mô tả bằng một câu “Teacher V4 tốt hơn trên mọi mặt”.

Đối chiếu prediction cùng test pairs: V6.1 so với V4 trên Teacher V3 có **275/1.640 aspect predictions thay đổi** nhưng chỉ thêm **5 gold non-MISSING đúng** (704 → 709); trên Teacher V4/P6 có **170/1.640 thay đổi**, thêm **8 gold non-MISSING đúng** (709 → 717). F1 còn chịu tác động của FP và phân bố ba lớp, vì vậy tăng F1 không đồng nghĩa tăng tương ứng số nhãn đúng.

### Loss, thời gian và GPU

Tỷ phần dưới đây tính bằng tổng `*_contribution_sum / objective_sum` trên các cửa sổ diagnostic không chồng lặp, phủ đủ cả 3 epochs và cả hai ranks. Đây là tỷ phần **giá trị loss**, không phải độ lớn gradient.

| Run | Main label / auxiliary / bridge loss | Train runtime | Scoring trước train | Test generate | Peak GPU allocated / reserved, max/device |
|---|---|---:|---:|---:|---|
| V4 + Teacher 8B V3 | 75,69% / 24,31% / 0,00% | 7h24 | 22.7 phút | 7.81 phút | 5.20 / 14.00 GB |
| V4 + Teacher 8B V4/P6 | 75,50% / 24,50% / 0,00% | 7h03 | 20.3 phút | 7.66 phút | 5.20 / 14.25 GB |
| V6.1 + Teacher 8B V3 | 74,92% / 24,64% / 0,43% | 7h40 | 22.2 phút | 7.70 phút | 5.20 / 13.88 GB |
| V6.1 + Teacher 8B V4/P6 | 74,82% / 24,80% / 0,38% | 7h32 | 19.1 phút | 7.85 phút | 5.20 / 12.52 GB |

- Auxiliary evidence đóng góp khoảng **24–25% loss được log**, chưa có bằng chứng ở bốn run này rằng nó lấn át main label loss. Điều này không chứng minh gradient hai task cân bằng.
- Bridge chỉ đóng góp **0,38–0,43%** tổng loss đã log với scale 0.1. Không diễn giải scale này thành “10% objective”. Scale nhỏ có thể giới hạn tác động của bridge, nhưng chưa có ablation để xác nhận tăng scale giúp hơn.
- GPU metrics của mỗi run có cả device 0 và 1. Train runtime gồm các bước validation/callback của Trainer; scoring và inference test là phần riêng. Reserved gồm bộ nhớ allocator giữ lại, không phải toàn bộ tensor đang dùng. Không dùng chênh lệch runtime một lượt chạy để khẳng định throughput cải thiện.

## 3. Vì sao tăng/giảm: bằng chứng và giới hạn

### V6.1 so với V4

Giải thích có cơ sở về thiết kế: V4 tách reviews→labels và reviews→evidence; V6.1 thêm nhánh reviews+evidence→labels để tạo liên hệ trực tiếp giữa evidence và quyết định. Kết quả test tăng ở cả hai nguồn Teacher **phù hợp với giả thuyết** bridge giúp transfer, nhưng **chưa xác nhận quan hệ nhân quả**:

1. Tổng budget tăng từ 1.779 lên 1.875 optimizer updates (**+96; +5,40%**); thêm bridge cũng thay đổi thứ tự trộn và lịch LR theo total steps. Chưa có artifact control `BRIDGE["mode"]="replay"` khớp IDs/budget trong workspace.
2. Với Teacher V3, best validation **giảm 68,16% → 67,01%**, dù test tăng 66,63% → 67,83%. Với Teacher V4/P6, cả validation **67,95% → 68,33%** và test **67,22% → 68,10%** tăng. Tín hiệu trên nguồn P6 nhất quán hơn giữa hai split, vẫn chỉ có một seed.
3. Checkpoint V6.1 + Teacher V3 được chọn ở **epoch 2 / 1.250 steps**, còn V4 ở epoch 3 / 1.779 steps. Vì vậy không quy toàn bộ lợi ích cho “checkpoint được train nhiều hơn”; cũng không bỏ qua khác biệt schedule và training pool.

### Teacher V4/P6 so với Teacher V3

| Nguồn Teacher 8B | Accepted trong file | High/low có sẵn | Auxiliary thực sự dùng |
|---|---:|---:|---:|
| V3 revalidated sang contract V4 | 1.933 | 1.683 / 250 | 1.423 high + 0 low |
| V4/P6 sinh mới | 1.802 | 1.153 / 649 | 1.153 high + 270 low |

- Hai pool auxiliary cùng cỡ 1.423 nhưng chỉ chung **841 IDs**; mỗi bên có **582 IDs riêng**. Đổi Teacher đồng thời đổi nội dung evidence, sample selection, high/low composition và phân bố nhãn của selected examples. Không phải ablation chỉ thay một câu prompt.
- Trong V4, auxiliary target trung bình **95,09 → 89,99 tokens/example** khi đổi V3 sang P6, giảm khoảng **5,37%**; lexical evidence tokens giảm **50.061 → 42.665**. P6 ngắn hơn trong các mẫu được chọn, nhưng độ ngắn không tự chứng minh evidence đúng hoặc là nguyên nhân tăng F1.
- Prompt P6 được thiết kế giữ thông tin từng review, evaluative wording và ngữ cảnh đánh giá. Các metrics hiện tại hỗ trợ nhận xét “có tăng nhẹ F1 tổng trong hai phép so”; chưa đo riêng semantic completeness/negation preservation trên toàn Teacher data.
- Low priority nói về tiêu chí validator/grounding và word cap; không phải nhãn “sai ngữ nghĩa”. Không có ablation đủ để quy kết 270 low samples gây tăng hoặc giảm F1.

### V4/V6.1 so với Student V3 đã chạy

Đã kiểm tra **1.423 IDs được chọn trùng hoàn toàn** giữa Rationale V3 + Teacher 8B V3 và V4/V6.1 + Teacher V3. Trên đúng các IDs đó, **rationale và gold giữ nguyên** sau revalidate. Do đó, việc chuyển metadata/contract không sửa evidence trong tập train này và không giải thích trực tiếp mức giảm của V4.

Student V4 thay ordering bằng curriculum và thay prompt main/auxiliary; H1 không bật trong các run Rationale. V3 trước đó đạt **67,75%**, V4 cùng nguồn còn **66,63%** (−1,11 đpt). Vì prompt và sampler thay cùng lúc, chưa thể kết luận riêng curriculum có hại. Cần control curriculum off với cùng prompt/pool/budget nếu muốn kiểm chứng.

### So trực tiếp với các implementation đã chạy

Cần phân biệt hai kết luận: V4/V6.1 vẫn hơn Rationale V1 đã phục hồi (**61,83%**) và baseline V0 (**63,63%**), nhưng chưa vượt các mốc evidence V2/V3. Bảng dưới giữ Student **1.7B**; Teacher và strategy được ghi riêng để tránh gán mọi thay đổi cho version Student.

| Student 1.7B / Teacher | Best val F1 | Test Macro F1 | Appearance | Aroma | Palate | Taste |
|---|---:|---:|---:|---:|---:|---:|
| Rationale V2 / Teacher 8B V2 | 68,22 | 68,48 | 71,37 | 71,53 | 61,24 | 67,86 |
| Rationale V3 / Teacher 8B V3 | 69,03 | 67,75 | 69,30 | 71,38 | 64,41 | 65,72 |
| Label-First V3 / Teacher 8B V3 | 68,00 | 69,28 | 71,33 | 73,19 | 62,29 | 68,49 |
| Rationale V3 / Teacher 14B V3 | 68,08 | 70,53 | 71,65 | 72,90 | 63,12 | 71,97 |
| Rationale V4 / Teacher 8B V3 | 68,16 | 66,63 | 68,15 | 69,32 | 60,34 | 66,46 |
| Rationale V4 / Teacher 8B V4/P6 | 67,95 | 67,22 | 68,15 | 71,79 | 60,15 | 66,78 |
| Rationale V6.1 / Teacher 8B V3 | 67,01 | 67,83 | 70,34 | 74,68 | 57,78 | 65,61 |
| Rationale V6.1 / Teacher 8B V4/P6 | 68,33 | 68,10 | 68,97 | 71,54 | 62,76 | 67,79 |

- So với **Rationale V2 + Teacher 8B**, V6.1 + Teacher P6 thiếu **0,38 đpt**. Số gold non-MISSING đúng là **717 so với 722**: chỉ kém 5 nhãn trên 1.062 nhãn được tính accuracy. Đây là khoảng cách nhỏ.
- So với **Label-First V3 + Teacher 8B**, V6.1 + Teacher P6 thiếu **1,18 đpt**, số nhãn đúng **717 so với 730**. Hai strategy khác nhau: combined Label-First có label supervision trong cả label-only lẫn combined examples; Rationale có 1.423 auxiliary examples không chứa label target. Không coi đây là phép so H1 đã thất bại: H1 chưa được chạy ở bốn run Rationale.
- So với **Rationale V3 + Teacher 14B**, V6.1 + Teacher P6 thiếu **2,44 đpt**, số nhãn đúng **717 so với 749**. Trong 32 nhãn đúng bị hụt ròng, **17 ở taste**, 7 appearance, 6 aroma và 2 palate. Khoảng cách lớn nhất về F1 aspect là **taste: 67,79% so với 71,97%**. Theo class, TP R2 giảm **219 → 197**, còn TP R1 giảm 232 → 228 và SAME giảm 298 → 292.
- Run V6.1 + Teacher P6 có best validation **68,33%**, cao hơn run Rationale V3 + Teacher 14B **68,08%**, nhưng test thấp hơn. Vì vậy không được kết luận version mới học kém trên mọi split hoặc chọn checkpoint bằng test để lấy lại mốc 70,53%.

### Nguyên nhân 1: tăng độ hợp lệ chưa đồng nghĩa tăng thông tin hữu ích

Có bằng chứng trực tiếp rằng evidence P6 còn bỏ thông tin ở review có mô tả. Ví dụ **train ID 81**, nằm trong tập 841 IDs được chọn ở cả hai nguồn:

- Gold palate là **MISSING**. Review 1 chứa: `I found the mouthfeel to be a little watery for a beer of such strong flavour.`
- Teacher V3: `Review 1: mouthfeel to be a little watery | Review 2: NONE`.
- Teacher V4/P6: `Review 1: NONE | Review 2: NONE`, vẫn **high-priority**.

Gold MISSING vẫn có thể đúng khi Review 2 thiếu palate; lỗi ở đây là **bỏ evidence phía Review 1**, không phải yêu cầu đổi gold. Một ví dụ khác, **train ID 195**, Review 1 có `Mouthfeel is smooth as silk`: V3 giữ câu này, P6 trả cả hai phía NONE và vẫn high-priority. Hai IDs này có trong cả hai auxiliary pools, không chỉ là rejected records hoặc ví dụ ngoài train.

Đếm output trên **cùng 841 IDs**, không đổi selection:

| Aspect | V3: số dòng NONE ở cả hai review | P6: số dòng NONE ở cả hai review |
|---|---:|---:|
| Appearance | 255 | 328 |
| Aroma | 345 | 431 |
| Palate | 491 | 620 |
| Taste | 175 | 157 |

Trên palate, P6 chuyển **146 review-side có evidence của V3 thành NONE**, chiều ngược lại là 17. Chỉ việc tăng NONE không chứng minh từng thay đổi là sai; hai ví dụ trên chứng minh có lỗi bỏ sót thực sự. Grounding kiểm từ có nằm trong source, word cap và format **không chứng minh review trả NONE thật sự thiếu thông tin**.

**Ý nghĩa:** prompt/validator P6 chưa biến “high-priority” thành bảo đảm semantic completeness. Tối ưu copy/format có thể cho target sạch hơn nhưng nghèo thông tin; vì vậy chưa đủ để kỳ vọng Student vượt V2/V3. Vấn đề này không giải thích riêng mức giảm của V4 dùng Teacher V3, vì Teacher data trong phép so đó giữ nguyên.

### Nguyên nhân 2: selection thay đổi lượng supervision về các trường hợp khó

Tất cả Student vẫn có đủ **3.320 main Gold pairs**. Bảng sau chỉ đếm gold labels **gắn với 1.423 auxiliary pairs được chọn**, không phải label targets bên trong evidence task:

| Nguồn auxiliary | R1 | R2 | SAME | MISSING | Palate R2 | Palate có gold non-MISSING |
|---|---:|---:|---:|---:|---:|---:|
| Teacher 8B V3 | 896 | 925 | 1.408 | 2.463 | 127 | 418 |
| Teacher 14B V3 | 899 | 934 | 1.369 | 2.490 | 102 | 352 |
| Teacher 8B V4/P6 | 893 | 781 | 1.309 | 2.709 | 69 | 333 |

Mỗi hàng có 5.692 aspect labels. So với Teacher 8B V3, auxiliary của P6 có ít hơn **144 trường hợp R2**, nhiều hơn **246 MISSING**; palate R2 giảm **127 → 69**. Bridge 256 pairs cũng có **522/1.024 gold labels là MISSING** trên P6, so với 444/1.024 trên nguồn V3.

Đây là bằng chứng về **coverage bị lệch sau filtering/selection**, không phải bằng chứng model chỉ học trên MISSING hoặc bị mất Gold pairs. Nó có thể giới hạn cơ hội học evidence cho R2/palate; chưa có control cân bằng IDs nên không quy toàn bộ F1 giảm cho phân phối này. Đặc biệt, kết quả P6 vẫn cao hơn nguồn V3 trong V4/V6.1, nên không thể kết luận P6 tệ hơn chỉ từ các counts.

### Nguyên nhân 3: curriculum tối ưu thứ tự chép evidence, chưa đo độ khó dự đoán nhãn

H4 dùng **mean lexical-evidence NLL của frozen base Student**, không phải lỗi phân loại bốn nhãn, Teacher correctness hoặc độ hữu ích của evidence. Vì vậy “dễ” ở đây là dễ dự đoán các từ của đoạn evidence trong context; không bảo đảm dễ/hữu ích cho so sánh preference. Gold-label example slots không được xếp theo độ khó classification.

Cùng Teacher V3 và đúng 1.423 evidence IDs, Student V3 đạt **67,75%**, V4 còn **66,63%**. Palate giảm **64,41% → 60,34%**. Đây là dấu hiệu phải kiểm tra ordering và prompt Student, thay vì tiếp tục sửa Teacher cho phép so này. **Chưa có ablation để khẳng định curriculum là nguyên nhân**, vì prompt, sampler và runtime cũng thay đổi. Việc thêm curriculum mặc định trước khi có control là hạn chế của thiết kế experiment hiện tại.

### Nguyên nhân 4: bridge có phạm vi và ảnh hưởng nhỏ

Rationale V4 chưa có đường học trực tiếp evidence→labels; V6.1 bổ sung đường đó trên **256/3.320 train pairs, khoảng 7,71%**, dùng Teacher evidence chuẩn ở input. Khi test, evidence này không có. Đây là transfer giữa hai nhánh dùng chung weights, không phải Teacher evidence được dùng trực tiếp lúc inference.

Với scale 0.1, bridge chỉ chiếm **0,38–0,43% giá trị objective đã log**. Nhánh này chưa tạo một thay đổi lớn về supervision cho toàn train set. Nó có thể giúp một phần nhưng chưa đủ bù toàn bộ điểm mất do các thay đổi của V4; đây là giả thuyết phù hợp với mức tăng 0,88–1,20 đpt, không phải cơ chế đã được chứng minh.

Khoảng **63% target tokens auxiliary ở nguồn V3** và **67% ở P6** không được lexical mask hiện tại đánh dấu là source-content; chúng gồm format, markers, NONE, punctuation và EOS. Đây là thống kê mask của implementation, không phải tỉ lệ gradient lãng phí. Nó cho thấy auxiliary đang học cả cấu trúc lặp lại; sinh đúng format/giảm auxiliary CE không tự bảo đảm Student học so sánh preference tốt hơn.

### Nguyên nhân 5: chưa giữ mọi biến triển khai cố định khi nâng version

Ngoài prompt/curriculum, runtime V4/V6.1 pin `transformers==4.56.2`, `accelerate==1.10.1`; setup V3 cho phép khoảng versions rộng hơn. `EnhancementTrainer` đặt `model_accepts_loss_kwargs=False`; `PerExampleMeanTrainer` của V3 không đặt tường minh cờ này dù tự tính loss và không dùng `num_items_in_batch`. Hugging Face có quy định cờ này ảnh hưởng normalization khi gradient accumulation trong custom loss. [Nguồn mã Trainer v4.56.2](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/trainer.py#L3714-L3735).

Đây là **khác biệt cần kiểm chứng khi reproduce V3**, chưa xác nhận là lỗi đã ảnh hưởng historical run vì artifact V3 không lưu đầy đủ runtime versions/cờ runtime. Không suy ra LR thực tế gấp bốn, không quy F1 giảm cho điểm này. V4 đang theo contract custom loss rõ ràng hơn; không nên bỏ normalization để cố khớp điểm V3. Cũng không dùng chênh train loss khoảng 0.53 và 0.13 làm bằng chứng version mới tốt hơn: ngoài task/prompt, normalization và logging phải khớp.

### Chênh lệch nào đủ lớn để cần quan tâm?

Đã tính **paired cluster bootstrap 5.000 lần, seed 42**: resample **41 reviewer clusters** theo `profileName`, mỗi cluster giữ nguyên 10 test pairs và đủ bốn targets của từng pair. Hai methods dùng cùng reviewer weights trong mỗi replicate, cùng evaluator và các checkpoint đã chọn bằng validation. Cách này giữ phụ thuộc trong bốn targets và trong các pairs cùng reviewer:

| Phép so: run sau − mốc trước | Δ Macro F1, đpt | Khoảng bootstrap 95%, đpt |
|---|---:|---:|
| V4/Teacher V3 − Rationale V3/Teacher 8B | −1,11 | [−3,88; +1,67] |
| V6.1/Teacher V3 − Rationale V3/Teacher 8B | +0,09 | [−2,42; +2,51] |
| V6.1/P6 − Rationale V2/Teacher 8B | −0,38 | [−2,78; +1,86] |
| V6.1/P6 − Label-First V3/Teacher 8B | −1,18 | [−3,78; +1,32] |
| V6.1/P6 − Rationale V3/Teacher 14B | −2,44 | [−4,80; −0,40] |
| V6.1/P6 − V4/P6 | +0,88 | [−1,36; +3,13] |

Các khoảng này chỉ đo bất định do **test reviewers với checkpoints cố định**; không bao gồm training seeds, checkpoint-selection uncertainty hoặc điều chỉnh multiple comparisons. Khoảng chứa 0 không chứng minh hai methods tương đương. Khoảng cách với Rationale V2 nhỏ hơn nhiều so với khoảng cách với run Teacher 14B V3; không nên gom hai vấn đề thành cùng một thất bại của enhancement.

### Kết luận chẩn đoán và cách kiểm chứng tiếp

**Điều đã xác định:** V6.1/P6 chưa giữ được hiệu quả ở taste/R2 của run 14B V3; P6 có bỏ sót evidence thực sự dù high-priority; selected auxiliary chuyển nhiều sang MISSING; H4 không trực tiếp score độ khó của label task; H5 có contribution nhỏ và chưa có matched replay control. Bốn run Rationale chưa đánh giá H1 Label-First.

**Điều chưa xác định:** phần F1 giảm do prompt, curriculum, optimizer/runtime, selection hay noise của một seed là bao nhiêu. Hiện không đủ dữ liệu để đưa ra một nguyên nhân nhân quả duy nhất hoặc kết luận thêm enhancement luôn làm model kém đi.

Ưu tiên hai phép kiểm gọn với corpus đã có: (1) V4 + Teacher V3, curriculum off, giữ cùng prompt/pool/budget để đo H4; (2) V6.1/P6 replay control, cùng 256 IDs/scale/budget để đo Teacher evidence trong bridge. Muốn giải thích riêng prompt thì thêm control prompt V3 trên runtime chuẩn hóa; không đổi mọi biến cùng lúc. Lỗi bỏ evidence phía có thông tin cần được giải quyết trước khi gọi một corpus mới là semantic improvement. **Báo cáo này chỉ phân tích, không sửa notebook, Teacher data hoặc tiêu chí selection.**

## 4. Toàn bộ Student evidence đã có kết quả

Có **21 run**, gồm 8 V2, 9 V3, 2 V4 và 2 V6.1. Các hàng V2/V3 dùng Teacher cùng version của Student; V4/V6.1 ghi rõ nguồn Teacher ở cột riêng. Cột epoch là `train/best`.

| Run | Student | Teacher | Strategy | Ngày | Epoch | Macro F1 | Micro F1 | Accuracy | Pair exact |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| R01 | 1.7B V2 | 8B V2 | rationale | 2026-09-29 | 3/3 | 68,48 | 67,92 | 67,98 | 35,61 |
| R02 | 1.7B V2 | 8B V2 | label-first | 2026-10-03 | 3/2 | 68,40 | 67,72 | 66,38 | 35,37 |
| R03 | 1.7B V2 | 14B V2 | rationale | 2026-10-11 | 3/3 | 67,35 | 66,70 | 66,67 | 34,15 |
| R04 | 1.7B V2 | 14B V2 | label-first | 2026-10-12 | 3/3 | 65,47 | 64,87 | 65,63 | 32,44 |
| R05 | 0.6B V2 | 8B V2 | rationale | 2026-10-12 | 5/4 | 65,09 | 64,78 | 65,73 | 31,71 |
| R06 | 0.6B V2 | 8B V2 | label-first | 2026-10-12 | 5/3 | 68,39 | 68,01 | 68,55 | 35,12 |
| R07 | 0.6B V2 | 14B V2 | rationale | 2026-10-11 | 5/5 | 65,36 | 64,72 | 64,69 | 31,95 |
| R08 | 0.6B V2 | 14B V2 | label-first | 2026-10-11 | 5/4 | 66,63 | 65,98 | 66,48 | 33,17 |
| R09 | 1.7B V3 | 8B V3 | rationale | 2026-10-03 | 3/2 | 67,75 | 67,04 | 67,23 | 32,93 |
| R10 | 1.7B V3 | 8B V3 | label-first | 2026-10-03 | 3/2 | 69,28 | 68,71 | 68,74 | 35,12 |
| R11 | 1.7B V3 | 14B V3 | rationale | 2026-10-09 | 3/3 | 70,53 | 69,87 | 70,53 | 34,63 |
| R12 | 1.7B V3 | 14B V3 | label-first | 2026-10-09 | 3/3 | 68,84 | 68,27 | 68,36 | 33,90 |
| R13 | 0.6B V3 | 8B V3 | rationale | 2026-10-03 | 3/3 | 64,06 | 63,55 | 63,37 | 30,49 |
| R14 | 0.6B V3 | 8B V3 | label-first | 2026-10-12 | 5/3 | 66,83 | 66,32 | 66,01 | 37,32 |
| R15 | 0.6B V3 | 14B V3 | rationale | 2026-10-09 | 3/3 | 65,15 | 64,63 | 64,78 | 31,71 |
| R16 | 0.6B V3 | 14B V3 | rationale | 2026-10-10 | 5/5 | 65,88 | 65,33 | 66,20 | 30,98 |
| R17 | 0.6B V3 | 14B V3 | label-first | 2026-10-12 | 5/4 | 66,45 | 65,92 | 66,38 | 32,68 |
| R18 | 1.7B V4 | 8B V3 (revalidated) | rationale | 2026-10-17 | 3/3 | 66,63 | 66,07 | 66,29 | 33,17 |
| R19 | 1.7B V4 | 8B V4-P6 | rationale | 2026-10-17 | 3/3 | 67,22 | 66,57 | 66,76 | 34,63 |
| R20 | 1.7B V6.1 | 8B V3 (revalidated) | rationale | 2026-10-17 | 3/2 | 67,83 | 67,40 | 66,76 | 35,61 |
| R21 | 1.7B V6.1 | 8B V4-P6 | rationale | 2026-10-17 | 3/3 | 68,10 | 67,45 | 67,51 | 35,12 |

### Nhận xét với các mốc V2/V3

- **Rationale 1.7B + Teacher 8B:** V2 **68,48%** → V3 **67,75%** → V4/V3 **66,63%** → V6.1/V3 **67,83%**. V6.1 khôi phục phần lớn mức giảm của V4, chưa vượt V2.
- **Rationale 1.7B + Teacher V4/P6:** V6.1 **68,10%**, còn thấp hơn Rationale V2 + Teacher 8B **0,38 đpt**, Label-First V3 + Teacher 8B **1,18 đpt**, và Rationale V3 + Teacher 14B **2,44 đpt**.
- **Teacher 14B không luôn kém 8B.** Rationale 1.7B V2: 14B **67,35%** < 8B **68,48%**; V3: 14B **70,53%** > 8B **67,75%**. Teacher size, contract và selection phải được phân biệt; không suy ra quan hệ đơn điệu theo kích thước Teacher.
- **Label-First 0.6B V2 + Teacher 8B** đạt **68,39%**, gần ngang 1.7B Label-First cùng nguồn **68,40%**; không cao nhất toàn bộ lịch sử. Run 0.6B train 5 epochs, run 1.7B train 3; chưa phải comparison cùng budget. So với Rationale 0.6B V2 + Teacher 8B **65,09%**, Label-First hơn **3,30 đpt**.
- **Không có kết quả Label-First V4/V6.1 trong artifact hiện tại**, nên bốn run Rationale không chứng minh H1 section loss đã giúp hoặc không giúp Label-First. Chưa có run V5/V6 Token Cleaning hoặc control V6.1 replay trong bảng kết quả.
- Tất cả 21 run parse được cả 410 test pairs. Điểm yếu hiện tại chủ yếu là chọn sai nhãn và trade-off theo aspect/class; không có bằng chứng lỗi format inference là nguyên nhân giảm F1 trong bảng này.

## 5. Teacher data đã dùng và baseline/V1 để đối chiếu

Teacher chạy inference để sinh supervision, không fine-tune weights. Bảng là các corpus chính gắn với kết quả Student, không tính các export trung gian như experiment độc lập.

| Teacher / supervision | Đã xử lý requests | Records hợp lệ trong corpus | Cách dùng |
|---|---:|---:|---|
| 8B Explanation V1 | 3.320 | 3.320 | Student Rationale V1 |
| 8B Explanation V3 | 3.320 | 3.210 | Student Label-First V1 |
| 14B Explanation V3 | 3.320 | 3.168 | Student Rationale V1 |
| 8B Evidence V2 | 3.320 | 2.563 | Student V2: chọn 1.423 auxiliary |
| 14B Evidence V2 | 3.320 | 1.272 | Student V2: dùng 1.272 auxiliary; fraction thực tế ≈0.723 |
| 8B Evidence V3 strict | 3.320 | 1.683 high | Student V3: chọn 1.423 high |
| 14B Evidence V3 priority mix | 3.320 | 1.423 = 1.313 high + 110 low | Student V3: dùng đủ 1.423 |
| 8B Evidence V3 revalidated sang V4 | 3.320 | 1.933 = 1.683 high + 250 low | V4/V6.1: chọn 1.423 high |
| 8B Evidence V4/P6 sinh mới | 3.320 | 1.802 = 1.153 high + 649 low | V4/V6.1: chọn 1.153 high + 270 low |

Các contract/validators khác nhau, nên acceptance rate không phải thước đo chất lượng ngữ nghĩa trực tiếp. 14B V2 có ít auxiliary hơn các run 8B; điều này là confound khi so Teacher size.

### Student Explanation V1

| Run | Micro F1 | Macro F1 | Trạng thái metric |
|---|---:|---:|---|
| 1.7B Rationale, Teacher 8B, 18–19/09 | 61,49 | 61,83 | Đã phục hồi theo evaluator baseline |
| 1.7B Label-First, Teacher 8B, 19/09 | 51,71 | 51,48 | Đã phục hồi theo evaluator baseline |
| 1.7B Rationale, Teacher 14B | 56,43 | 56,74 | Đã phục hồi theo evaluator baseline |
| 1.7B Rationale, 16/09, 2 epochs | ≈66,95 | ≈63,19 | Evaluator bốn lớp; không xếp hạng trực tiếp |

Nhóm V1 phục hồi không nằm trong audit 21 run evidence của báo cáo này. Hard V1 được lưu để truy vết, không trộn vào bảng ordinary distillation.

### Baseline và các hướng trước evidence distillation

| Run | Micro F1 | Macro-class F1 |
|---|---:|---:|
| FastText + XGBoost | 46,83 | 46,43 |
| FastText + SVM | 50,80 | 51,05 |
| BART-large — Final Test Results | 54,97 | 55,72 |
| T5-large — Final Test Results | 56,79 | 57,33 |
| Baseline V0 no-enrichment 25/06 | 62,98 | 63,63 |
| WUP 26–27/06 full | 61,06 | 61,81 |
| WUP 26/06 no-QA | 52,79 | 53,14 |
| WUP 28/06 full | 62,29 | 62,87 |

Các mốc baseline/WUP kế thừa từ output notebook đã tổng hợp trước; không thuộc audit 21 prediction artifacts lần này và không matched model/training budget với Student. V6.1 + Teacher V4/P6 cao hơn mốc baseline V0 **4,47 đpt**, nhưng không quy toàn bộ khoảng cách này cho bridge.

## 6. Việc nên chạy tiếp

1. **Ưu tiên control V6.1 `BRIDGE["mode"]="replay"`**, giữ cùng Teacher, seed, IDs, 256 pairs, task scale và 1.875 total steps. Đối chiếu `paired_control.fingerprint` với evidence arm. Đây là phép kiểm cần thiết để biết evidence giúp hơn Gold replay đơn thuần hay không.
2. **Control V4 curriculum off**, giữ cùng prompt, Teacher V3 high IDs và 1.779 steps. Không đổi cùng lúc prompt/fraction/swap để tìm nguyên nhân V4 thấp hơn V3.
3. Chọn treatment/control bằng validation rồi xác nhận trên thêm seed nếu quota cho phép. Không dùng các test F1 đã xem để chọn bridge scale, curriculum strength hay số epochs.

Chưa cần sinh lại Teacher chỉ vì chênh lệch dưới 1 đpt. Hiện đã có hai corpus 8B đủ quota; vấn đề cần kiểm chứng trước là contribution của ordering/bridge và sự đánh đổi ở palate, taste, SAME.

## 7. Truy vết artifact

Bảng chính được trích từ `artifact.json`, `manifest.json`, `metrics.json` trong từng folder Student; epoch tốt nhất chọn theo `validation_history`. Audit dùng `distillation/results/metric_recovery/rebuild_test_report.py` với test CSV truyền tường minh, không sửa evaluator hay predictions. Code implementation được đối chiếu tại `distillation/experiments/resources/student_enhancements.py` và prompt cells của các notebook tương ứng.

Bốn folder mới dưới `distillation/results/student/`:

- **V4 + Teacher 8B V3**, script `359080352`: `student-qwen3-1.7b-v4-rationale-teacher8b-v3-evidence-semantic-2026-10-17-complete-sv359080352`; giữ `checkpoint-best-e3`.
- **V4 + Teacher 8B V4/P6**, script `359113898`: `student-qwen3-1.7b-v4-rationale-teacher8b-v4-p6-evidence-semantic-2026-10-17-complete-sv359113898`; giữ `checkpoint-best-e3`.
- **V6.1 + Teacher 8B V3**, script `359109774`: `student-qwen3-1.7b-v6.1-rationale-teacher8b-v3-evidence-semantic-2026-10-17-complete-sv359109774`; giữ `checkpoint-best-e2`.
- **V6.1 + Teacher 8B V4/P6**, script `359114697`: `student-qwen3-1.7b-v6.1-rationale-teacher8b-v4-p6-evidence-semantic-2026-10-17-complete-sv359114697`; giữ `checkpoint-best-e3`.

Tên R01–R21 là mã hàng trong báo cáo này, không phải mã Rxx của reviewer package ngày 13/10. Để tra các run trước đó, dùng model/version/Teacher/strategy/ngày trong `RESULT_INDEX.json`; không đối chiếu hai báo cáo chỉ bằng mã Rxx.
