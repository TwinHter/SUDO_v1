# SUDO — Mô tả implementation các version V3, V6, V8, V9 và Siamese

Cập nhật **26/11/2026**, đối chiếu notebook/source hiện có và kết quả hoàn tất đến 24/11. Tài liệu dùng làm ngữ cảnh để tiếp tục enhancement; không mặc định các thiết kế đã đúng hoặc đã chứng minh hiệu quả. Không bao gồm V10.

**Phạm vi đầy đủ của tài liệu:** 31 notebook hiện có trong bốn họ được yêu cầu: V3/V3.0.0/V3.1/V3.1.0/V3.2/V3.3/V3.4/V3.5/V3.7/V3.8, V6/V6.1/V6.2, V8/V8.1/V8.2, V9/V9.1/V9.2; gồm cả Rationale, Label-First, Ordinal, controls và các preset seed/epoch. Thêm implementation Siamese BERT trong notebook baseline. Không có notebook V3.6 trong source hiện tại; không tự đặt thêm version. V4/V5 Token Cleaning chỉ được mô tả như thành phần tổ tiên của V6. Các họ khác ngoài yêu cầu này không phải phạm vi của tài liệu.

Mỗi phần dưới mô tả input/target, thành phần được học, loss và normalization, cách lấy Teacher supervision, luồng train/val/test, knobs chính và giới hạn. Đây là mô tả implementation đang có, không phải toàn bộ source code hoặc chứng nhận các implementation không có bug. Preset trong file có thể khác cấu hình của một run lịch sử; kết quả phải gắn với manifest của run đó.

## 1. Bài toán và khác biệt cốt lõi

Input là hai beer reviews của cùng người viết. Output là bốn nhãn cho **appearance, aroma, palate, taste**: `R1`, `R2`, `SAME`, `MISSING`. `SAME` gồm cả đánh giá tương đương và có thông tin nhưng chưa xác lập ưu tiên; vì vậy không luôn tương ứng với hai điểm chất lượng bằng nhau. `MISSING` khi ít nhất một review thiếu thông tin aspect theo nhãn bài toán.

Các lượt Student gần đây dùng Qwen3-1.7B, QLoRA NF4, LoRA16/32/dropout0.05, hai T4. Có 3.320 train pairs, 410 test pairs; selected evidence IDs thường là 1.660 trong các run mới. Gold labels của query không nằm trong prompt Student. Evidence do Teacher thấy train Gold rồi sinh, sau đó được import/validate và chọn để học.

| Họ | Teacher được dùng như thế nào? | Student trả nhãn bằng gì? | Evidence lúc Student val/test? |
|---|---|---|---|
| V3 | Evidence là target sinh văn bản; một số bản thêm localization | Pretrained LM head sinh chuỗi bốn nhãn | Không cung cấp evidence của query |
| V6 | Thêm Bridge: evidence còn là input của một task train | Pretrained LM head sinh chuỗi bốn nhãn | Không cung cấp evidence của query |
| V8 | Evidence được align thành token masks để hướng dẫn pooling | Classification head trên biểu diễn aspect/pair | Không cung cấp Teacher masks/evidence |
| V9 | Evidence là input của Reader; Reader truyền features/logits sang Student | Classification head trên query states | Chỉ Student reviews-only |
| Siamese BERT đã có | Không dùng Teacher hoặc evidence loss | Hai điểm độc lập, lấy hiệu rồi áp margin | Không sinh evidence; MISSING có hạn chế đánh giá riêng |

Evaluator Student hiện tại giữ Macro-Class F1 trên `R1/R2/SAME`: `MISSING/MISSING` loại khỏi F1; nhầm giữa MISSING và lớp thực vẫn tính FP/FN. Pair Exact tính đủ bốn nhãn. Không được thay evaluator để làm tăng kết quả.

Ký hiệu: `N` là số original train pairs; `S` là tập IDs được chọn auxiliary; `K=|S|`; `CE_y` là mean CE trên target label tokens; `CE_e` là mean CE trên evidence tokens. Prompt, padding và demonstration tokens được mask khỏi generation loss. `CE_y` còn bao gồm format của dòng labels theo group/weights từng version, không mặc định chỉ bốn token quyết định. Teacher evidence giữ format bốn dòng `aspect: Review 1: <chunks hoặc NONE> | Review 2: <chunks hoặc NONE>`; dấu `;` phân cách chunks.

Teacher importer kiểm record có khớp review/Gold/contract và các rule hiện hành trước selection. High/low là kết quả policy/validation, **không phải semantic confidence hoặc mức độ khó**. Các bản chọn cân bằng dùng marginal nhãn từng aspect; không bảo đảm cân bằng toàn bộ tổ hợp bốn nhãn hoặc độ dài review.

## 2. V3 — distillation qua generation và các mở rộng

### Rationale và Label-First

**Rationale** học hai task có instruction khác nhau, dùng chung Qwen/LoRA:

```text
System label task + R1 + R2    → appearance=... aroma=... palate=... taste=...
System evidence task + R1 + R2 → bốn dòng evidence từ Teacher
```

**Label-First** học target kết hợp trên selected pairs:

```text
System + R1 + R2 → appearance=... aroma=... palate=... taste=...
                  <EVIDENCE>
                  appearance: Review 1: ... | Review 2: ...
                  aroma: Review 1: ... | Review 2: ...
                  palate: Review 1: ... | Review 2: ...
                  taste: Review 1: ... | Review 2: ...
```

Non-selected pairs vẫn học đủ bốn labels. Evidence là **target**, không phải Teacher evidence chèn vào query input. Teacher forcing đưa target trước đó vào causal context: trong Label-First, evidence có thể nhìn Gold-label prefix, nhưng labels không nhìn evidence phía sau.

Val/test dùng reviews để sinh labels, parser lấy phần labels để tính metrics; evidence không được chấm vào F1. Output có thể tiếp tục sinh evidence theo prompt/cap, nhưng không cần evidence để quyết định labels ở Label-First.

### Các version trong họ V3

| Version | Implementation và điều cần phân biệt |
|---|---|
| **V3.0 / V3** | Append auxiliary examples vào Gold pool. Rationale append evidence-task sequences; Label-First append combined sequences có cả labels. Với N Gold pairs và label fraction f, quota phụ khoảng `N×(1−f)/f`. Fraction là tỷ lệ examples, không phải tỷ lệ gradient. Label-First dùng token weighting, ví dụ label8/aux1. |
| **V3.1** | Một record/original pair, giữ 3.320 records và 415 attempted optimizer updates/epoch ở effective batch8. Rationale có thêm evidence sequence trong cùng pair; Label-First dùng combined target cho selected pairs. Objective tách sections/tasks: `L_label + λ_e L_evidence`, evidence loss bằng0 ở non-selected pairs. Không tăng original records/updates nhưng vẫn tăng tokens/compute. |
| **V3.0.0 / V3.1.0** | Các bản bổ sung supervision audit tương ứng: importer decisions, exposure, token/component CE, trajectories và predictions. Không coi audit là phương pháp distillation mới. Quota/settings từng run phải đọc manifest. |
| **V3.2** | Gold generation + auxiliary localization head; không có task sinh evidence. Teacher chunks được align vào source tokens; học chọn token liên quan aspect. Head bỏ ở inference. Có control `λ_loc=0`. |
| **V3.3** | V3.1 Rationale + localization: `L_label + λ_e L_evidence + λ_loc L_loc`. Bản cập nhật có bốn kênh aspect, prior calibration và evidence-mass term. Có control không localization. |
| **V3.4** | Thêm retrieval few-shot; chỉ mục BGE được tính trước, mặc định lấy hai demonstrations từ train. Label task dùng demo labels; evidence task dùng demo evidence. Không đưa Gold/evidence của query vào input; tốn thêm context ở cả train và inference. |
| **V3.5** | RAG với selection/orientation CSLS + localization bốn kênh. Đây là tổ hợp nhiều thay đổi, không phải đối chứng riêng cho RAG. |
| **V3.1 / V3.3 Ordinal** | Thêm auxiliary CORAL preference head lúc train; cuối cùng vẫn dùng LM sinh nhãn. Không phải hai scorer độc lập cho hai reviews. |
| **V3.7** | Rationale + localization bốn kênh + K5-gated Teacher + swap 50/50 + label smoothing0.05 + intra-run LoRA/head parameter soup. Run E2:4epochs,LR1.5e-4,K1660,λ_e1,λ_loc0.1. |
| **V3.8** | Label-First với fixed-pair objective, K5 gating, swap, smoothing và soup; run đã chạy dùng K1660,λ_e1,4epochs, **λ_loc=0**. Không gọi đây là Label-First có localization đang hoạt động. |

**Điểm yếu chung:** Rationale có thể giỏi chép evidence nhưng chưa sử dụng nó để so sánh; Label-First không dùng evidence sinh phía sau để quyết định labels. Localization đo agreement với Teacher spans trên train, không tự chứng minh evidence có ích cho task. RAG chỉ cung cấp demonstrations, không bảo đảm phù hợp về preference; prompt dài hơn. Soup hiện trung bình các tham số trainable LoRA/head, không phải ensemble dự đoán hoặc trung bình chính xác các merged LoRA weight updates.

### 2.1 V3 Rationale — appended multitask examples

File: `SUDO_Student_Distillation_V3.ipynb`.

1. Tạo `N` label examples từ toàn bộ train Gold. Mỗi accepted Teacher pair có thể tạo thêm một evidence-task example; cả hai input đều chỉ chứa reviews và instruction tương ứng.
2. `TRAIN['rationale_label_fraction']=f` xác định auxiliary quota khoảng `round(N×(1−f)/f)`. Selection shuffle có seed, high trước low, ưu tiên unique trước khi repeat khi pool không đủ. Manifest ghi actual IDs và exposure; không đồng nhất quota slots với số Teacher pairs duy nhất.
3. Qwen causal LM + LoRA train bằng `PerExampleMeanTrainer`: CE causal-shift, mean theo response tokens **trong mỗi sequence**, rồi mean sequences. Không cộng hai task loss theo original pair.
4. Với hai target có độ dài khác nhau, mỗi sequence có tổng trọng số như nhau; label fraction vẫn không phải tỷ lệ gradient thực tế. Append examples làm tăng số updates nếu giữ nguyên epochs/batch.
5. Validation/test chạy label-task prompt; không cần tạo evidence trước labels. Student LoRA và pretrained LM head dùng để sinh chuỗi nhãn; không có classification head phụ.

### 2.2 V3 Label-First — appended combined examples

File: `SUDO_Student_LabelFirst_V3.ipynb`.

Giữ `N` label-only examples rồi append `K` combined examples `Gold label line → <EVIDENCE> → Teacher evidence`. Combined pair vì vậy có Gold supervision thêm một lần. `LABEL_ONLY_FRACTION` là tỷ lệ label-only sequences trong tổng pool, không phải tỷ lệ original pairs chưa bao giờ học evidence.

`aligned_target_weights()` tokenize toàn target và dùng offsets tách label section khỏi auxiliary marker/text; không suy boundary từ tokenize label text riêng. Objective mỗi sequence:

```text
L_seq = Σ_t w_t CE_t / Σ_t w_t
w_t = LABEL_TOKEN_WEIGHT ở label section, AUX_TOKEN_WEIGHT ở auxiliary
L_batch = mean_sequences(L_seq)
```

Với combined target có `n_y,n_e` tokens, hệ số tương đương của label mean là `w_y n_y/(w_y n_y+w_e n_e)`: target evidence dài hơn vẫn thay đổi tỷ trọng. Các offset/EOS theo code quyết định group; không dùng EOS đơn lẻ để kết luận pair có evidence trong audit. Preset hiện tại f0.60,label8/aux1,3epochs; đây là settings, không phải định nghĩa cố định của V3.

### 2.3 V3.0.0 — audit của Label-First appended baseline

File: `SUDO_Student_LabelFirst_V3_0_0.ipynb`. Giữ appended pool và weighted-token objective của Label-First V3; thêm importer decisions, catalog pair/sequence, loss events và prediction audit. Không thay thành fixed-pair objective chỉ vì tên có thêm `.0.0`.

Audit phân biệt pair được chọn evidence với sequence label-only; có thể tổng hợp label/auxiliary trajectories theo ID/aspect và đối chiếu saved predictions. Comparison là hậu xử lý, không phải training hyperparameter. Audit loss trên train là teacher-forced fit, không chứng minh đóng góp nhân quả của evidence. Minimum quota là guard trước train; không phải cơ chế tự tạo thêm Teacher data.

### 2.4 V3.1 Rationale — fixed original pairs, hai task

File: `SUDO_Student_Rationale_V3_1.ipynb`.

`build_paired_examples()` tạo đúng một record cho mỗi original pair: `{label: ..., evidence: ... hoặc None}`. Collator flatten thành `N+K` task sequences nhưng lưu `owner_index` để trả loss về original pair:

```text
L_i = CE_y(i) + 1[i∈S] × EVIDENCE_LOSS_WEIGHT × CE_e(i)
L = mean_original_pairs(L_i)
```

Mean tokens tính riêng từng task; non-selected pair không có evidence forward/CE. Khi batch/GPU1,accum4,2GPU, một update đại diện8original pairs, dù số task sequences trong update khác nhau. `λ_e=0` tắt auxiliary CE, không thay Gold supervision.

Selection dùng `balanced_evidence_ids()`/MILP: chọn unique Teacher IDs, ưu tiên high trong các ràng buộc phân phối; kiểm các marginal `aspect×{R1,R2,SAME,MISSING}` giữa nhóm selected và complement theo `max_gap`. Có thể giảm quota nếu `allow_smaller_quota=True`; không lặp pair để bù. Preset hiện tại K1660/λ1/max_gap0.05; không phải mọi run V3.1 đều dùng K1660.

### 2.5 V3.1 Label-First — fixed original pairs, hai sections

File: `SUDO_Student_LabelFirst_V3_1.ipynb`.

Vẫn đúng `N` records/sequences: selected pair có combined target labels rồi evidence, non-selected chỉ có labels. Selection/constraints như Rationale V3.1; preset hiện tại K900/λ1. Loss mean label section và auxiliary section riêng, sau đó cộng `CE_y + λ_e CE_e`, rồi mean original pairs. Không có cơ chế giảm trọng số Gold do evidence dài như weighted-token V3.

Đây khác Rationale V3.1 về **causal context**: evidence tokens nhìn thấy Gold-label prefix; labels vẫn chưa thấy evidence ở phía sau. Val/test chỉ có reviews, parser chấm labels. Không phải Evidence-First hoặc Bridge.

### 2.6 V3.1.0 — audit của fixed-pair Rationale và Label-First

Files: `SUDO_Student_Rationale_V3_1_0.ipynb`, `SUDO_Student_LabelFirst_V3_1_0.ipynb`. Giữ hai objectives ở2.4/2.5, thêm audit chi tiết. Presets hiện tại lần lượt K1660 và K1200,λ1; khác quota không chứng minh audit thay thuật toán.

Artifacts ghi effective importer priority/rejection, selected/not-selected và lý do, sequence-task lẫn pair-level selection, token counts, exposure, CE theo ID/aspect/epoch, label–auxiliary paired trajectories, held-out raw/parsed predictions. Metadata lấy từ importer/selection thực tế, không đơn giản đọc record cuối raw JSONL. Audit summary đọc events đã lưu; không tạo Teacher labels mới hoặc forward Teacher trên val/test.

### 2.7 V3.2 và V3.3 — source localization đầy đủ

Files: `SUDO_Student_Rationale_V3_2.ipynb`, `SUDO_Student_Rationale_V3_3.ipynb`; controls có hậu tố `_GoldOnly_Control` và `_NoLocalization_Control`.

Trước model load, align từng Teacher chunk vào đúng review, giữ character spans rồi map bằng offsets của full chat tokenization. Normalize case/Unicode/punctuation/whitespace theo alignment policy, không fuzzy-match rộng. Chunk ambiguous hoặc không align được làm side đó không đủ lexical guidance; Gold pair vẫn được giữ. `NONE` không tự tạo source-positive span; một side không có valid Teacher span không bị coi là toàn bộ review đều negative.

Current head: token hidden `h_t` và hidden cuối input-prefix được project128d, cộng aspect embedding, GELU và bốn readout channels tạo `z[t,aspect]`. Readout context nằm trước target, nên localization không đọc Gold-label/evidence target. Head chỉ tham gia train.

Với một valid side/aspect, P là Teacher-positive tokens; U là phần source tokens còn lại:

```text
b = −log(rho), khi prior calibration bật và 0<rho<1
L_loc,group = mean_P softplus(−(z+b))
            + rho × mean_U softplus(z+b)
            + mass_weight × [logsumexp_review(z) − logsumexp_P(z)]
```

Mean các valid groups trong pair rồi mean original pairs; group không có background dùng positive-only nhánh riêng; pair không có group hợp lệ đóng góp0. Current rho0.1,mass_weight0.25,λ_loc0.1. Không gọi đây là PU estimator đã chứng minh. Teacher recall/precision tại10%source-token coverage và score separation là train agreement metrics, không phải independent evidence correctness.

V3.2: `CE_y + λ_loc L_loc`, **không render evidence-generation task**, dù settings có thể còn `EVIDENCE_LOSS_WEIGHT` từ parent. Control A tắtλ_loc, B bậtλ_loc. V3.3: `CE_y + λ_e CE_e + λ_loc L_loc`; control C tắtλ_loc, D bậtλ_loc. Current code có4channels; các run1channel lịch sử không được mô tả thành đã có kiến trúc4channel.

### 2.8 V3.4 — retrieval few-shot cho Rationale

File: `SUDO_Student_Rationale_V3_4.ipynb`; runtime `rag_v34.py`.

Chỉ mục `sudo-rag-v34-index.json` chứa top3train demonstration IDs/query từ retrieval tính trước. Notebook kiểm hashes/order của train pool và query; không cần train retriever. `N_FEWSHOT=0..3`, mặc định2. Label task đưa label demonstrations; evidence task đưa evidence demonstrations từ accepted Teacher data, ưu tiên high; có thể underfill nếu top3 không đủ evidence hợp lệ.

Chat gồm system → demo user/assistant turns → query user → query target. Demo tokens nằm trong prompt và không nhận CE; chỉ query response nhận loss. Base selection/paired objective vẫn V3.1 Rationale, không append Gold records vì có demos. Val/test label task cũng retrieval demonstrations từ train. Cấm lấy query/held-out targets làm demos; index provenance còn kiểm reviewer/shared-review exclusions. Dữ liệu cần thêm là retrieval index đã tính, ngoài Gold và Teacher JSONL.

### 2.9 V3.5 — CSLS, orientation alignment, localization và selective CE

File: `SUDO_Student_Rationale_V3_5.ipynb`; runtime `rag_v35.py` + `rationale_localization.py`.

1. BGE encode reviews; similarity CSLS trừ local-density penalty để giảm candidate trở thành hub cho nhiều queries. Tính pair similarity theo direct `(q1,d1)+(q2,d2)` và crossed `(q1,d2)+(q2,d1)` rồi chọn orientation phù hợp.
2. Nếu crossed thắng và `orientation_align=True`, swap reviews, evidence sides và R1↔R2 **của demo**; SAME/MISSING giữ nguyên. Query Gold không dùng để chọn orientation.
3. Index lưu top32; kiểm eligibility/self/shared review/reviewer trước dùng. Label demos lấy từ train candidates của index, không bị renderer ép vào Teacher-selected subset; evidence demos mới bị giới hạn vào accepted supervision trong fixed selected-high pool. Index có thể attach hoặc được build bởi notebook nếu chưa có; không giống V3.4 chỉ đọc index top3.
4. `n_fewshot` mặc định2; `eval_n_fewshot=None` giữ số demos tương ứng, có thể đặt0/1 để thử inference nhẹ hơn. `min_similarity` tùy chọn gating candidate. Cần ghi actual demo IDs/orientation để audit.
5. Train fixed-pair Rationale +4channel localization. `SELECTIVE_TOKEN_LOSS` hiện bật: decision label values/boundary `=` weight1, deterministic boilerplate/EOS weight0.25; mean Gold CE theo tổng weights. Evidence CE vẫn weight1; **không** phải frozen-reference token cleaning.

Giới hạn: nhiều thay đổi cùng lúc; semantic similarity không bảo đảm demo dạy đúng SAME/preference. RAG có thể làm context dài; preflight phải báo overflow thay vì truncate review âm thầm.

### 2.10 V3.1 Ordinal và V3.3 Ordinal

Files có hậu tố `_Ordinal.ipynb`. Dùng hidden tại token tên aspect ngay trước `=` của Gold-label response; offsets xác nhận readout không chứa token BPE của nhãn hiện tại. Các aspect sau vẫn có thể nhìn Gold labels của aspect trước qua teacher forcing; đây không phải bốn classifier độc lập reviews-only ở train.

Projection128/GELU/LayerNorm + aspect embedding → scalar score và pair-presence logit. Hai thresholds có thứ tự nhờ `softplus(half_gap_raw)`; cumulative BCE targets lần lượt `R2:(0,0)`, `SAME:(1,0)`, `R1:(1,1)`. MISSING không nhận cumulative BCE; mọi aspect nhận binary active/MISSING BCE. `L_ord` mean active aspects cộng presence_weight0.5×presence BCE; total cộngλ_ord0.25. Ordinal head LR5e-4.

V3.1 Ordinal tắt localization; V3.3 Ordinal bật localization0.1. Cả hai vẫn học evidence generation1.0. Inference bỏ auxiliary heads và dùng pretrained LM sinh bốn labels; ordinal metrics không phải final inference scores.

### 2.11 V3.7 — swap/smoothing/soup trên Rationale + localization

Ba files cùng thuật toán: `_V3_7_SwapSoup` (seed42,3ep,LR2e-4), hậu tố `_seed123` chỉ đổi seed, hậu tố `_4ep_lr15e5` đổi4ep/LR1.5e-4. Không coi ba preset là ba phương pháp mới.

Teacher/selection dùng K5-gated JSONL và fixed1660IDs đã nhúng từ manifest; không chạy MILP chọn lại mỗi epoch. Với từng original pair/epoch, seed quyết định khoảng50% dùng orientation đảo. Swap đồng bộ reviews, Gold R1/R2, evidence và sidecar spans; không append cả hai orientations vào epoch. Label smoothing0.05 áp dụng Gold-label CE; evidence CE không smoothing.

Giữ `CE_y + CE_e +0.1 L_loc`. Mỗi original pair vẫn có một Gold task, selected pair thêm một evidence task. Kết thúc Eepochs, lưu snapshots ở e(E−1).0/e(E−0.5)/eE.0, trung bình trainable parameters tạo thêm candidate soup rồi chọn bằng validation cùng các epoch checkpoints. Test chỉ chạy selected candidate; không chọn soup bằng test. Run E2 được báo cáo đã chọn soup e3/e3.5/e4.

### 2.12 V3.8 — Label-First fixed-pair với swap/smoothing/soup

File: `SUDO_Student_LabelFirst_V3_8_SwapSoup.ipynb`. Kế thừa cơ chế fixed-pair/section-additive của Label-First V3.1 nhưng chạy loop localization chung để giữ augmentation/budget/checkpoint handling tương ứng. Settings dùng key `epochs['rationale']` của shared loop dù target là Label-First; tên key không biến task thành Rationale.

N3320sequences/epoch; K1660combined targets; label section group1, `<EVIDENCE>`/evidence group2. Full-target offsets xác định nhóm; source K5 false-NONE mask áp dụng lên auxiliary tokens theo policy. Loss `CE_y +1.0 CE_e`, smoothing0.05 chỉ group1. λ_loc0 nên localization head không được train; không có task evidence riêng. Swap đổi đồng bộ toàn combined target. Soup và best-validation selection nhưV3.7; preset4ep,LR1.5e-4. Val/test labels được sinh trước evidence, không có Teacher evidence input.

## 3. V6 — Bridge nối evidence với quyết định

Ngoài hai task Rationale, Bridge thêm:

```text
Train:
  reviews                       → bốn Gold labels
  reviews                       → Teacher evidence
  reviews + Teacher evidence    → bốn Gold labels  [Bridge subset]

Val/test:
  reviews                       → bốn labels
```

`task_scale` nhân loss Bridge; không phải phần trăm dữ liệu hoặc phần trăm gradient.

| Version | Khác biệt |
|---|---|
| **V6** | Kế thừa V4 curriculum và V5 Token Cleaning rồi thêm Bridge. Cleaning cần reference checkpoint tương ứng; không warm-start Student từ reference. |
| **V6.1** | V4 + Bridge, bỏ Token Cleaning và phụ thuộc V5. Có Rationale/Label-First; curriculum vẫn có thể hoạt động. Modes `evidence / replay / off`; replay dùng reviews và cùng Gold để đối chứng phần train thêm. |
| **V6.2** | Chuyển sang fixed-original-pair loop: 3.320 Gold +1.660 evidence sequences +512 Bridge sequences/epoch, Bridge scale0.1. Tắt curriculum và localization; thêm K5 gating, swap, smoothing, soup. Run4epochs có415 attempted updates/epoch, không append original pair records để tăng updates. |

V6.2 tối ưu tổng theo original pairs, dạng `L_label + λ_e L_evidence + s L_bridge`; mỗi auxiliary chỉ có trên subset tương ứng. Khác V6.1, loop mới có thể xử lý thêm forwards/backwards trong cùng update. Giữ số updates không có nghĩa giữ tổng token compute hoặc Gold-target exposure.

**Điểm yếu:** Bridge thấy Teacher evidence lúc train nhưng không có ở test. Model có thể học tận dụng thông tin đặc quyền mà chưa chuyển được kỹ năng sang reviews-only. So sánh với baseline cần kiểm soát thêm Gold exposure/compute và các thay đổi kèm theo; một F1 cao chưa cô lập đóng góp riêng của Bridge.

### 3.1 V6 Rationale / Label-First — curriculum + Token Cleaning + Bridge

Files `SUDO_Student_Rationale_V6.ipynb`, `SUDO_Student_LabelFirst_V6.ipynb`. Cùng record builder/Trainer trong `student_enhancements.py`, khởi tạo Student từ base Qwen; reference chỉ dùng offline scoring.

- **Pool:** Rationale tạo Nlabel tasks rồi mix evidence tasks theo `LABEL_FRACTION`. Label-First tạo Nlabel-only rồi append combined targets. Evidence ưu tiên high/cân bằng theo active selection policy; manifest ghi unique/repeated slots. Các records phụ là sequences riêng, khác fixed-pair V6.2.
- **Curriculum:** frozen base/reference score mean NLL trên lexical evidence tokens. Auxiliary records được sắp từ dễ đến khó với strength ban đầu0.6, giảm về random ở epoch cuối. Chỉ đổi ordering, không tự bỏ hard pairs; DDP shard sau global ordering và ghi padding exposure.
- **Token Cleaning:** cần reference V4 cùng model/tokenizer/strategy. Score mỗi lexical auxiliary token bằng `NLL_base−NLL_reference`; giữ top retain_fraction0.6 theo mode `score`, hoặc random/off làm control. Chỉ mask loss tokens bị loại; không xóa tokens khỏi causal context. Labels, format, NONE và EOS thuộc nhóm bảo vệ theo encoder.
- **Bridge:** subset tối đa256 ở preset V6, scale0.1; input evidence hoặc replay, target đủ bốn Gold labels. Chọn IDs đủ caps cho cả hai arms để comparison không đổi eligible data vì input length.
- **Loss:** Rationale mean CE mỗi task sequence rồi nhân record scale, mean records. Label-First `SECTION_LOSS=True` dùng `α CE_y +(1−α) CE_e` cho combined records, khác V3.1 cộng loss với Gold coefficient1. `SECTION_ALPHA=None` lấy mean coefficient tương ứng weighted-token control trên selected combined targets; `False` dùng token-count-dependent coefficient. Bridge/replay records còn nhân `task_scale`.
- **Inference:** Rationale label-task; Label-First labels trước evidence. Không có curriculum/reference/Teacher query evidence trong inference.

### 3.2 V6.1 Rationale / Label-First — Bridge không Token Cleaning

Files `SUDO_Student_Rationale_V6_1.ipynb`, `SUDO_Student_LabelFirst_V6_1.ipynb`. Giữ pool, curriculum và objectives tương ứng ở3.1; cố định `CLEANING=off`, không cần reference checkpoint V4. `REFERENCE_CHECKPOINT_PATH=None` dùng base cho difficulty scoring, không bỏ curriculum khi nó vẫn bật.

Preset hiện tại `LABEL_FRACTION=0.65`, Bridge512×0.1,3epochs. `BRIDGE.mode='evidence'` cung cấp Teacher evidence; `replay` cung cấp cùng reviews/Gold nhưng bỏ evidence; `off` không có extra branch. Replay/evidence kiểm comparison fingerprint và ngân sách; những run hoàn tất không tự chứng minh matched control đã được chạy. Cả Rationale và Label-First dùng đủ bốn Gold labels; wrong-aspect-only không phải objective của họ này.

### 3.3 V6.2 — Bridge trong fixed-original-pair loop

File: `SUDO_Student_Rationale_V6_2_Bridge_SwapSoup.ipynb`; hiện **chỉ có Rationale**, chưa có Label-First V6.2 riêng.

Khởi tạo từ base, dùng Teacher GPT0611 K5-gated +fixed1660IDs. Chọn512Bridge IDs có seed từ selected pool; selection hiện là deterministic shuffle, không phải MILP cân bằng riêng subset512. Mỗi pair record có label task, evidence task tùy selection và Bridge task tùy subset. Swap đồng bộ cả ba tasks. Tắt curriculum/cleaning/localization; giữ smoothing0.05 và soup.

Evidence và Bridge forwards/backwards được tách khỏi label forward để giảm peak VRAM, nhưng gradients được cộng trước cùng optimizer step. Per-pair objective: `CE_y + I_selected CE_e +0.1 I_bridge CE_bridge`. DDP normalize theo số real original pairs trong accumulation window; không mean cả5492sequences để làm giảm Gold coefficient. Cấu hình4ep,LR1.5e-4,attempted updates415/epoch. Val/test chỉ label task, không đưa evidence vào input; current renderer và budget metadata còn các issue ở mục8.

## 4. V8 — Evidence-guided pooling

```text
system + hai reviews + bốn aspect queries
  → Qwen joint encoding
  → trọng số token theo aspect × review
  → pooled u1, u2 + difference/product + query context
  → pair representation128d
  → classification logits cho bốn aspects

Teacher evidence → source token masks → guide loss lúc train
```

Teacher masks **không thay thế** predicted attention/pooling weights. Student tự pool từ reviews ở cả train và inference; không sinh evidence text. Hidden states đã đến từ joint encoding, nên không phải hai review được encode độc lập như Siamese.

| Version | Objective/kiến trúc |
|---|---|
| **V8** | Guide loss khuyến khích attention mass trên Teacher spans đạt ngưỡng τ, không bắt mọi evidence tokens có cùng weight. Gold CE + λ_guide L_guide. |
| **V8.1** | Null-Sink cho phép mỗi aspect/review chọn “không có thông tin”; presence hai phía kết hợp để xác định MISSING. Thêm presence supervision và auxiliary classifier CE. |
| **V8.2** | Dùng Rao–Kupper cho preference có tie-width, width residual phụ thuộc pair; giữ Null-Sink. Run A1:guideλ1/τ0.3,presenceλ0.25,ordinalλ0.25,aux-classifier0.25; swap và soup bật. |

V8.2 còn cộng **verbalizer logits** vào classifier log-probabilities trước final CE/prediction. Đây là hybrid head, không phải quyết định thuần Rao–Kupper. A0 tắt guide/presence auxiliary; A1 dùng Teacher masks; A2 dùng random masks làm đối chứng.

**Điểm yếu:** token được chú ý không đồng nghĩa đã so sánh preference đúng. Các đường global/query context và verbalizer có thể cung cấp nhãn ngoài đường pooled evidence. Điểm preference lấy từ pair representation, không phải `f(R1)−f(R2)`; swap augmentation không bảo đảm phản đối xứng tuyệt đối.

### 4.1 V8 — attention pooling và guide objective

File: `SUDO_Student_EvidencePooling_V8.ipynb`. Dùng `AutoModel` Qwen +LoRA feature extraction; không tính full-vocabulary LM logits. Một chat chứa hai reviews rồi bốn query `aspect: ?`; states tại các queries làm contextual queries. Projection và learned aspect/side embeddings tạo attention scores; softmax tách theo review region, nên mỗi side luôn có tổng attention1.

Với mỗi aspect: pool u1/u2; concatenate `[u1,u2,u1−u2,u1*u2,g,q]` → MLP/GELU/LayerNorm128 →4class logits. Verbalizer là một linear4class readout riêng từ Qwen query hidden, cộng vào classifier logits. Trong source hiện tại, fresh-run verbalizer được init từ trung bình normalized label-token embeddings khi có tokenizer; không phải decoder đang sinh label tokens.

Teacher chunks align đúng side vào `evidence_mask[B,4,2,T]`; `evidence_valid` chỉ cho nhóm có lexical target hợp lệ. Guide mỗi side là `relu(τ−Σ_t attention_t×mask_t)^2`; mean valid sides trong pair rồi mean pairs. Non-selected/invalid side không nhận guide. A0 đặtλ0, A1Teacher mask, A2random mask cùng side/run-size constraints. Gold CE là mean4aspects/pair rồi mean real pairs; architecture/inference không thay khi λ0.

### 4.2 V8.1 — Null-Sink và MISSING factorization

File: `SUDO_Student_EvidencePooling_V8_1.ipynb`. Thêm learned null slot mỗi aspect/side; null score có `log(review_length)` để hiệu chỉnh số token cạnh tranh. Tổng token mass là presence probability p_s, null mass là1−p_s. Vector pooled theo conditional token attention được nhân p_s, rồi tạo pair representation.

Active classifier dự đoán ba lớp R1/R2/SAME. Nhánh classifier phân phối bốn lớp:

```text
P_active = p1×p2
P_cls(c) = P_active × P(c | active), c∈{R1,R2,SAME}
P_cls(MISSING) = 1−P_active
Final logits = log P_cls + verbalizer_logits
```

Guide dùng unconditional token mass, không ép evidence span khi NONE. Side có aligned evidence nhận `−log p_s`; side đủ điều kiện NONE nhận `−log(1−p_s)`; invalid/unavailable không tự coi là absence. Total thêmλ_presence×mean valid side NLL và optional `aux_cls_weight×CE_classifier_only`, ngoài final Gold CE và guide. A0 tắt guide/presence auxiliary nhưng giữ architecture và Gold objective.

### 4.3 V8.2 — Rao–Kupper preference trên pooled pair

File: `SUDO_Student_EvidencePooling_V8_2_NullSink_RaoKupper.ipynb`. Giữ V8.1 pooling/presence; thay active flat3class head bằng scalar `s(z)` và thresholds. Với aspect a:

```text
x = s(z) + center_a
h = max(0.15, softplus(half_gap_raw_a) +0.35 tanh(tie_delta(z)))
P(R1|active) = sigmoid(x−h)
P(R2|active) = sigmoid(−x−h)
P(SAME|active) = 1−P(R1|active)−P(R2|active)
```

Tính log-space ổn định, ghép với Null-Sink presence như4.2 rồi cộng verbalizer. Half-gap khởi tạo1.15; center/half-gap scalar LR1e-2 ở preset, head5e-4/LoRA2e-4/verbalizer1e-4,warmup5%. `ordinal_lambda0.25` thêm cumulative BCE cho active Gold labels; guide1,presence0.25,aux-classifier0.25. Đây là pair-conditioned tie model, không phải hai per-review scores hoặc một tie-width chỉ phụ thuộc aspect.

Swap thay orientation của cùng train slot, không nhân đôi Gold records; soup chọn bằng validation. Current selected1660IDs cố định; K5 gating còn vấn đề uncertainty. Run đã có là A1; nhánh A2 mất swap hiện được ghi riêng là bug, không coi A1/A2 đã là matched comparison.

## 5. V9 — Reader feature/logit distillation

```text
1. Train Reader Qwen3-1.7B:
   reviews + Teacher evidence → query features z_R[4,128] + bốn labels

2. Freeze selected Reader:
   selected train pairs → cache z_R + logits_R cho cả hai orientations

3. Train Student Qwen3-1.7B từ base:
   reviews → z_S + logits_S
   Gold CE + β × [cosine feature loss + w_KL × T² KL(p_R || p_S)]

4. Val/test: chỉ reviews → Student → bốn labels
```

GPT/Qwen Teacher ban đầu cung cấp **text evidence**; Reader là một Qwen Student-size được train thêm, không phải lấy hidden states trực tiếp từ GPT. Reader không chỉ inference từ đầu: train trước, rồi mới freeze/cache. Student không mặc định khởi tạo từ Reader weights.

| Version/control | Nội dung |
|---|---|
| **B0** | Student Gold-only, không Reader KD; các auxiliary từ Gold phụ thuộc version/settings. |
| **B1** | Reader không nhận evidence; Student nhận feature/logit KD từ Reader đó. |
| **B2** | Reader nhận Teacher evidence trên selected pairs; non-selected dùng `UNAVAILABLE`. |
| **V9** | QueryHead classification; nhánh đã cập nhật có cosine + logit KL. |
| **V9.1** | OrdinalQueryHead/CORAL, presence và auxiliary classifier objective. |
| **V9.2** | Rao–Kupper tie-width có residual, side-presence, fast threshold LR; swap và soup. Final logits vẫn cộng verbalizer. |

Run V9.2 chuẩn:3epochs,β1,T2,w_KL0.5,ordinalλ0.25,side-presenceλ0.25,aux-classifier0.25; K1660. Run4epochs còn đổi nhiều learning rates và ordinalλ0.5, nên không phải ablation chỉ thay epoch hoặc ordinal weight.

**Reader validation thực tế không có Teacher evidence**, dùng `Teacher evidence: UNAVAILABLE`, kể cả B2. Checkpoint được chọn theo reviews-only validation; không gọi điểm đó là privileged-evidence validation. Cache train B2 mới được tạo trong điều kiện có evidence. Student validation/test hoàn toàn reviews-only.

**Điểm yếu:** thêm Reader train/cache và nhiều loss; Reader sai có thể truyền tín hiệu sai. Feature matching không bảo đảm giữ đúng thông tin quyết định. `KD_VALIDITY_POLICY=all_selected` áp dụng đủ bốn aspects, kể cả both-NONE; không tự loại Reader predictions sai. Để đo lợi ích của Teacher evidence, B2 cần so với B1 cùng architecture/budget. Không thể quy mọi cải thiện so với V3 cho distillation khi head, loop và objective đều khác.

### 5.1 V9 — QueryHead và hai nguồn KD

File: `SUDO_Student_FeatureDistill_V9.ipynb`. Reader/Student đều joint-encode reviews; Reader B2 thêm evidence trước các query tokens, nên query states có thể nhìn evidence. Student prompt không có phần Teacher evidence. Mỗi query state Hdim →Linear/GELU/LayerNorm128 →linear4class; final logits cộng verbalizer readout trực tiếp từ query state. Bốn aspects được chấm song song, không sinh chuỗi labels bằng LM head.

Train Reader bằng Gold CE trên toàn Npairs, evidence chỉ cung cấp ở selected B2pairs. Freeze selected checkpoint, eval mode, cache features/logits theo ID/aspect; Student được khởi tạo lại cùng base/LoRA/head seed của control. Loss Student hiện tại:

```text
L_i = mean_aspects CE(final_logits, Gold)
    + beta × mean_valid_aspects [1−cos(z_S, stopgrad(z_R))
                                +0.5×T² KL(softmax(l_R/T) || softmax(l_S/T))]
T=2; beta=1 ở preset
```

Non-selected pair không có KD; vẫn nhận đủ4Gold CE. Cache targets không có gradients; Reader không được cập nhật trong Student training. Trong các run ban đầu có thời điểm chỉ cosine KD; không suy current dual-KD objective cho mọi kết quả lịch sử V9. B0 tắt KD và bỏ Reader/cache; B1/B2 giữ KD nhưng đổi evidence Reader input.

### 5.2 V9.1 — OrdinalQueryHead và pair presence

File: `SUDO_Student_FeatureDistill_V9_1_Ordinal.ipynb`. Giữ Reader/cache/Student, thay linear4class classifier bằng một pair-presence logit và scalar preference. Center±softplus(half_gap_raw) tạo thresholds; ba active probabilities tính từ sigmoid tails/tie interval, rồi nhân P_active và thêm MISSING. Không phải dùng independent review presence ở version này.

Ngoài final Gold CE và Student KD, `aux_cls_weight0.25` giám sát riêng classifier branch, `ordinal_lambda0.25` giám sát cumulative targets cho active aspects. Verbalizer vẫn được cộng ở final output; pretrained LM head không sinh evidence hay labels. CORAL ordinal targets là regularization thêm; không làm SAME nhập nhằng biến thành một Gold score thực sự.

### 5.3 V9.2 — side presence, adaptive tie-width, swap và soup

File: `SUDO_Student_FeatureDistill_V9_2_RaoKupper.ipynb`. Thay pair-presence logit bằng hai side-presence logits từ pair/query feature z. Cả hai side logits vẫn nhìn **hai reviews**, không phải independent encoders. Tạo p1,p2; product p=p1p2, sau đó dùng learnable `pres_offset_a` hiệu chỉnh log-odds:

```text
P_active = sigmoid(logit(p1×p2) + pres_offset_a)
P_missing = 1−P_active
```

Scalar preference/tie-width như4.3: initial half-gap1.15 và bounded residual±0.35, min0.15. `side_presence_lambda0.25` thêm mean BCE trên4×2sides với K5-derived targets, ngoài Gold CE, classifier-only CE0.25,ordinal BCE0.25 và Student KD. Reader không có KD loss. K5 targets chưa có uncertainty mask; xem mục8 trước khi dùng làm luận điểm.

Reader và Student có swap cache riêng hai orientations; khi swap một original pair, lookup đúng `z_reader_swp/logits_reader_swp`, không chỉ lật class logits rồi giả features tương ứng. Default all_selected KD mask giống hai orientations và không phụ thuộc V8 lexical alignment. Soup Reader/Student được đánh giá như checkpoint candidate theo validation; không dùng test chọn model.

### 5.4 V9.2 preset4ep/ordinal0.5

File: `SUDO_Student_FeatureDistill_V9_2_RaoKupper_4ep_ord05.ipynb`; cùng algorithm5.3 nhưng **cả Reader và Student** đổi3→4epochs,ordinal0.25→0.5,LoRA LR2e-4→1.5e-4,head5e-4→8e-4,threshold1e-2→5e-3. Đây là hyperparameter bundle, không phải một kiến trúc mới. Không thể dùng riêng chênh lệch F1 với standard để khẳng định “ordinal0.5 kém hơn” hoặc “4epochs overfit”.

### 5.5 Reader checkpoint, eligibility và inference chung

`STAGES=['reader','cache','student']` chạy tuần tự; có thể tách sessions với Reader adapter+head+tokenizer/metadata tương thích. Chọn Reader theo best validation hoặc last_epoch tùy policy; source hiện tại mặc định best validation. Val Reader chỉ có reviews +`UNAVAILABLE`, nên chưa trực tiếp đo năng lực Reader với evidence. Cache train có evidence cũng không phải independent held-out Teacher-quality test.

`KD_VALIDITY_POLICY='all_selected'`: bốn aspects của selected pair đều nhận KD, kể cả MISSING/both-NONE; `non_none_only` bỏ aspect both-NONE theo Teacher record, không phải dựa vào Reader confidence. B1/B2 cần cùng policy để hợp lệ khi so sánh. Student best-validation checkpoint dùng cho test; không cần Reader/evidence/cache ở deployment. Tổng chi phí pipeline gồm hai trainings và caching, không chỉ Student updates.

## 6. Siamese đã implement — BERT pairwise scoring

Nguồn thực tế: `baseline/notebooks/early/nlp-sudo.ipynb`, cells21/23/25/26. Đây là implementation BERT trước đây, không phải V8/V9 dùng Qwen.

```text
Sentence aspect predictions → lọc/gom câu theo review và aspect
aspect + aspect-text Review1 → BERT + scorer → d1
aspect + aspect-text Review2 → cùng BERT/scorer → d2
Δ = d1 − d2 → R1 / SAME / R2 theo margin
```

Mỗi record xử lý **một aspect**, không đồng thời trả bốn nhãn. Trước scorer, notebook đọc `*_with_aspect_predictions.csv`, gom các câu được dự đoán thuộc aspect thành `review_1/review_2`, rồi join với pair Gold. Các cell chuẩn bị ngay trước Siamese dùng `contain_aspect_sentences=False`: chỉ giữ câu có aspect prediction, không tự bổ sung câu trung tính. Vì vậy input nhánh này là **aspect-filtered review text**, không mặc định là full review như các Qwen notebooks.

Input tokenizer là `(aspect + "Scoring", aspect-text)`. Scorer lấy `[CLS]` → MLP → một số thực không bị chặn miền; không có Gold-score regression. Các cell chạy đóng băng embeddings và10BERT layers đầu.

Loss trên các records có nhãn hợp lệ:

```text
Gold R1:   softplus(−Δ)
Gold R2:   softplus( Δ)
Gold SAME: α × Δ²       [ranking_loss default α=0.5]

Prediction:
Δ > margin   → R1
Δ < −margin  → R2
còn lại      → SAME
```

Notebook có lượt margin0.7 và0.3. **α là hệ số loss SAME, margin là ngưỡng inference**, không phải cùng một tham số. Model train bằng pair labels; điểm từng review chỉ là latent relative scores. Không sinh evidence và không có Teacher distillation.

**Giới hạn cần biết trước khi tái dùng:**

- Train loại records MISSING; không học presence/MISSING head.
- Trong validation metric code, `is_null_review` gồm kiểm `aspect_pred` bị thiếu; prediction bị ép về MISSING nếu cờ này đúng. Như vậy có sử dụng availability của Gold khi quyết định MISSING, không tương đương pipeline hiện tại phải tự dự đoán MISSING từ text.
- Chọn checkpoint/early stopping theo validation loss trên active records, không theo current joint4-label validation F1. Không so trực tiếp số đo lịch sử nếu chưa đồng nhất protocol.
- Shared independent scorer cho Δ đổi dấu khi đảo reviews ở eval, nhưng không có cross-review attention. Hai review nói những thuộc tính không cùng thang có thể khó quy về một điểm; SAME “không xác lập preference” cũng không luôn là Δ≈0.

## 7. Kết quả tham chiếu để tiếp tục enhancement

Test Macro-Class F1 của **Student Qwen3-1.7B**; từng dòng là một run được ghi nhận, không phải matched comparison giữa tất cả methods.

| Implementation | Teacher / đặc trưng run | Test F1 |
|---|---|---:|
| V3 Rationale | Qwen14B V3 | **0.7053** |
| V3.1 Rationale | GPT0611,K1660 | 0.6931 |
| V3.1 Label-First | GPT0611,K900 | 0.6965 |
| V3.3 Rationale +4-ch localization | GPT0611 | 0.6929 |
| V3.4 RAG-2 | GPT0611,K1660 | 0.6897 |
| V3.7 Rationale +loc/swap/soup | GPT0611 K5-gated,4ep | 0.6883 |
| V3.8 Label-First +swap/soup | GPT0611 K5-gated,4ep | 0.6895 |
| V6.1 Rationale +Bridge | ChatGPT,01/11 | **0.7022** |
| V6.2 Rationale +Bridge | GPT0611 K5-gated,512×0.1 | 0.6957 |
| V8.2 A1 | GPT0611 K5-gated,Null-Sink/Rao–Kupper | 0.6740 |
| V9.2 B2 | GPT0611 K5-gated,3ep,ordinal0.25 | 0.6921 |
| V9.2 B2 | GPT0611 K5-gated,4ep,ordinal0.5 | 0.6867 |

Không có kết quả Siamese đã xác minh theo cùng protocol để thêm vào bảng. Chênh lệch F1 chưa đủ chứng minh nguyên nhân: Teacher, quota, loss normalization, số updates, smoothing, swap, checkpoint selection và precision có thể khác. Phần lớn run một seed; không chọn cấu hình mới bằng test F1.

## 8. Các điểm đang mở sau review 25/11 — chưa sửa

1. **K5 presence không luôn xác định duy nhất.** Với nhóm mọi cặp đều MISSING, code chọn một nghiệm rồi coi presence từng review là chắc chắn. Trong491phía evidence bị xoá của selected pool,253phía thuộc trường hợp presence không xác định duy nhất. Fit nhãn cặp99.98% không chứng minh presence review-level đúng. Việc sửa cần bắt đầu từ Teacher nguyên bản; đổi runtime không phục hồi được quote đã bị xoá trong file K5-gated.
2. **V6.2 dùng NONE chưa nhất quán:** Evidence task mask loss cho NONE bị K5 đánh dấu đáng ngờ, nhưng Bridge vẫn đưa NONE đó vào input. Cần giải quyết uncertainty của K5 trước khi kết luận những NONE này thực sự sai.
3. **Budget V6.2 đếm thiếu512Bridge sequences:** metadata ghi4.980/epoch; actual training audit là5.492. Original pairs/optimizer updates không sai.
4. **A2 V8.2 tắt swap trong khi A1 bật:** nhánh đối chứng random-mask hiện không giữ augmentation tương đương. Không ảnh hưởng run A1 đã hoàn tất.
5. **Các đường tắt/giới hạn nghiên cứu:** evidence generation ≠ evidence được dùng để so sánh; attention agreement ≠ causal faithfulness; Rao–Kupper hybrid ≠ independent review scores; Bridge train với evidence ≠ inference tự sử dụng evidence.

## 9. Vị trí code và artifacts

Các đường dẫn dưới tính từ root SUDO; tài liệu đã mô tả đủ flow mà không cần mở chúng để hiểu thiết kế.

- Notebook families: `distillation/experiments/training/student_v3/`, `student_v6/`, `student_v8/`, `student_v9/`.
- V3.2/3.3/3.7/3.8/V6.2 runtime: `distillation/experiments/resources/rationale_localization.py`; source alignment/K5: `evidence_source_spans.py` cùng folder.
- V6/V6.1 runtime/builder: `distillation/experiments/resources/student_enhancements.py`, `build_student_versions.py`.
- V8/V9 runtime/builder: `distillation/experiments/resources/student_evidence_classifier.py`, `build_evidence_classifier_notebooks.py`.
- Materialized K5 Teacher: `distillation/experiments/resources/build_k5gated_teacher_dataset.py`.
- Siamese: `baseline/notebooks/early/nlp-sudo.ipynb`.
- Kết quả chuẩn: `distillation/results/reports/SUMMARY_EXPERIMENT_RESULTS.md`; artifacts/audit từng run ở `distillation/results/student/`.

### 9.1 Danh mục mọi notebook trong phạm vi

Tên dưới tính từ `distillation/experiments/training/`, trừ Siamese. “Control”, “audit”, “preset” là vai trò file; không tự tạo thêm research method nếu objective không đổi.

| Folder | Notebook | Phần mô tả |
|---|---|---|
| student_v3 | `SUDO_Student_Distillation_V3.ipynb` | 2.1 — Rationale append |
| student_v3 | `SUDO_Student_LabelFirst_V3.ipynb` | 2.2 — weighted combined append |
| student_v3 | `SUDO_Student_LabelFirst_V3_0_0.ipynb` | 2.3 — append +audit |
| student_v3 | `SUDO_Student_Rationale_V3_1.ipynb` | 2.4 — fixed pair/two tasks |
| student_v3 | `SUDO_Student_LabelFirst_V3_1.ipynb` | 2.5 — fixed pair/combined target |
| student_v3 | `SUDO_Student_Rationale_V3_1_0.ipynb` | 2.6 — Rationale audit |
| student_v3 | `SUDO_Student_LabelFirst_V3_1_0.ipynb` | 2.6 — Label-First audit |
| student_v3 | `SUDO_Student_Rationale_V3_2_GoldOnly_Control.ipynb` | 2.7 — A,λ_loc0 |
| student_v3 | `SUDO_Student_Rationale_V3_2.ipynb` | 2.7 — B,λ_loc0.1 |
| student_v3 | `SUDO_Student_Rationale_V3_3_NoLocalization_Control.ipynb` | 2.7 — C,CE_e1/λ_loc0 |
| student_v3 | `SUDO_Student_Rationale_V3_3.ipynb` | 2.7 — D,CE_e1/λ_loc0.1 |
| student_v3 | `SUDO_Student_Rationale_V3_4.ipynb` | 2.8 — RAG top3/n2 |
| student_v3 | `SUDO_Student_Rationale_V3_5.ipynb` | 2.9 — CSLS/orientation/localization/selective loss |
| student_v3 | `SUDO_Student_Rationale_V3_1_Ordinal.ipynb` | 2.10 — ordinal,λ_loc0 |
| student_v3 | `SUDO_Student_Rationale_V3_3_Ordinal.ipynb` | 2.10 — ordinal +localization |
| student_v3 | `SUDO_Student_Rationale_V3_7_SwapSoup.ipynb` | 2.11 — seed42/3ep/LR2e-4 |
| student_v3 | `SUDO_Student_Rationale_V3_7_SwapSoup_seed123.ipynb` | 2.11 — seed123 preset |
| student_v3 | `SUDO_Student_Rationale_V3_7_SwapSoup_4ep_lr15e5.ipynb` | 2.11 — E2,4ep/LR1.5e-4 |
| student_v3 | `SUDO_Student_LabelFirst_V3_8_SwapSoup.ipynb` | 2.12 — Label-First swap/soup |
| student_v6 | `SUDO_Student_Rationale_V6.ipynb` | 3.1 — Rationale Cleaning/Bridge |
| student_v6 | `SUDO_Student_LabelFirst_V6.ipynb` | 3.1 — Label-First Cleaning/Bridge |
| student_v6 | `SUDO_Student_Rationale_V6_1.ipynb` | 3.2 — Rationale Bridge |
| student_v6 | `SUDO_Student_LabelFirst_V6_1.ipynb` | 3.2 — Label-First Bridge |
| student_v6 | `SUDO_Student_Rationale_V6_2_Bridge_SwapSoup.ipynb` | 3.3 — fixed-pair Bridge |
| student_v8 | `SUDO_Student_EvidencePooling_V8.ipynb` | 4.1 — pooling/guide |
| student_v8 | `SUDO_Student_EvidencePooling_V8_1.ipynb` | 4.2 — Null-Sink |
| student_v8 | `SUDO_Student_EvidencePooling_V8_2_NullSink_RaoKupper.ipynb` | 4.3 — Null-Sink/Rao–Kupper |
| student_v9 | `SUDO_Student_FeatureDistill_V9.ipynb` | 5.1 — QueryHead KD |
| student_v9 | `SUDO_Student_FeatureDistill_V9_1_Ordinal.ipynb` | 5.2 — OrdinalQueryHead KD |
| student_v9 | `SUDO_Student_FeatureDistill_V9_2_RaoKupper.ipynb` | 5.3 — Rao–Kupper/side-presence KD |
| student_v9 | `SUDO_Student_FeatureDistill_V9_2_RaoKupper_4ep_ord05.ipynb` | 5.4 — 4ep/hyperparameter bundle |
| baseline/notebooks/early | `nlp-sudo.ipynb`,cells21/23/25/26 | 6 — Siamese implementation thực tế |

### 9.2 Training và reproducibility cần giữ khi enhance

Qwen weights, LoRA và auxiliary heads ở các bản generative/classifier có objective khác nhau; không warm-start chéo một adapter rồi coi là cùng baseline. T4 dùng native FP16+GradScaler trong các loop đã cập nhật; BF16 chỉ khi GPU hỗ trợ native. Grad accumulation theo original pairs của fixed-pair loop khác record accumulation của appended loop.

Gold/Teacher/selection/tokenizer/source hashes và objective config cần được giữ trong manifests để phân biệt preset và artifact. Seed bao gồm Python/NumPy/Torch/CUDA và deterministic settings của notebook; cùng seed không tự bảo đảm bitwise reproducibility trên mọi package/GPU/kernel. Skipped optimizer updates phải được báo; scheduler trong updated loops chỉ tiến sau successful update. Một completed run reuse đúng key không có nghĩa mọi file cùng version đều dùng cùng data/weights.

Preflight full prompts/targets, không truncate source reviews âm thầm. Khi inference: V3/V6 giữ LM+LoRA và bỏ train-only auxiliary heads; V8/V9 giữ backbone+LoRA+classification head. Teacher text/masks, reference scoring, Reader và feature cache không phải input deployment Student. Siamese có protocol riêng ở mục6, không tự coi preprocessing/MISSING handling của nó tương đương Qwen baseline.

Chỉ cập nhật tài liệu trong lượt tổng hợp này; không sửa notebook/runtime/Teacher data và không chạy training/tests. Các đề xuất sửa ở mục8 vẫn chờ quyết định.
