# Student V8/V9 — evidence guidance và feature distillation

Cập nhật 15/11/2026, artifact schema `evidence-classifier-v2`. Default OUTPUT_DIR có hậu tố `_audit2` để giữ kết quả trước lần sửa này.

## File và input

| Version | Notebook | Điểm mới |
|---|---|---|
| V8 | `student_v8/SUDO_Student_EvidencePooling_V8.ipynb` | Evidence hướng dẫn aspect/review pooling, không làm text target |
| V8.1 | `student_v8/SUDO_Student_EvidencePooling_V8_1.ipynb` | Null-Sink Attention Pooling + Conjunctive Unary Presence (`#8`) |
| V9 | `student_v9/SUDO_Student_FeatureDistill_V9.ipynb` | Reader có evidence → frozen feature cache → Student reviews-only |
| V9.1 | `student_v9/SUDO_Student_FeatureDistill_V9_1_Ordinal.ipynb` | Factored Presence + CORAL Ordinal Query Head (`#9`) |

Import **một notebook** vào Kaggle, attach hai datasets dưới đây, bật Internet + **GPU T4 ×2**, Run All. Runtime, parser, evaluator và 1.660 selected IDs đã nhúng; không cần upload code/resources hoặc selection manifest riêng.

```text
Gold dataset:
/kaggle/input/datasets/nhphuoc/data-training

Teacher GPT 06/11:
/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl
```

Hai hướng là **classification**, không còn sinh label tokens/evidence bằng language-model head. Mỗi forward ra logits `[B,4,4]`, class order `R1, R2, SAME, MISSING`. Bốn argmax được serialize lại thành dòng labels để dùng nguyên evaluator. Không đổi cách xử lý MISSING trong metric chính. Không so F1 mới với generative V3 rồi quy toàn bộ chênh lệch cho evidence: phải có baseline cùng classification architecture.

## Controls và thứ tự chạy

Default V8 `VARIANTS=["A0"]`, V9 `VARIANTS=["B0"]`: mỗi notebook chạy một baseline, tránh tự tiêu quota cho toàn bộ controls. Để đánh giá contribution, chạy đủ bộ dưới đây bằng các session riêng hoặc một list `VARIANTS`. Không đổi settings khác giữa controls.

| Thứ tự | Variant | Gold CE | Auxiliary / evidence input |
|---|---|---|---|
| 1 | V8 A0 | Có | Không guide loss; cùng pooling architecture |
| 2 | V8 A1 | Có | Teacher lexical masks hướng dẫn predicted pooling weights |
| 3 | V8 A2 | Có | Random masks, cùng selected IDs/valid sides/số tokens |
| 4 | V9 B0 | Có | Student query-head baseline, không Reader KD |
| 5 | V9 B1 | Có | KD từ Reader được train không evidence |
| 6 | V9 B2 | Có | KD từ Reader được train với GPT evidence |

Hai comparison chính: **A1 vs A0/A2**, **B2 vs B1**; B0 cho biết tác động của feature transfer từ supervised Reader nói chung. Không dùng riêng B2 vs B0 để khẳng định improvement đến từ evidence.

Controls chạy riêng được đối chiếu qua `completed.json` hoặc selected checkpoint metadata. Khi đổi Kaggle session, attach outputs trước đó và điền folder/file vào `CONTROL_RESULTS_PATHS`. Registry `control_comparison_v2.json` giữ cả manifests đã thu thập ở các lần trước. Kiểm initialization, seed, selected IDs, Gold exposure, effective batch, actual updates, backbone/revision và các settings cần khớp; B1/B2 còn kiểm KD mask, Reader kiểm budget của checkpoint dùng tạo cache. Training keys/variant được khác có chủ đích. A0 có lambda0; A1/A2 phải cùng lambda và tau. B0 có beta0; B1/B2 phải cùng beta. `objective_configuration` được ghi vào completed.json, checkpoint metadata và control manifest; thiếu trường cần đối chiếu → not_checked. Thiếu control → `incomplete`; thiếu provenance → `not_checked`; mismatch được lưu report rồi báo lỗi. Smoke/pilot không được gộp vào full-run control budget.

## Thiết lập chung và budget

- Student/Reader: Qwen3-1.7B; NF4 + FP16 trên T4, BF16 chỉ khi GPU hỗ trợ native (Ampere trở lên và check native của PyTorch đạt). Không chọn BF16 chỉ vì tạo được tensor BF16/emulation. GradScaler bật khi dùng FP16; LoRA r16/alpha32/dropout0.05 trên q/k/v/o/gate/up/down projections.
- 3 epochs, LR2e-4, weight decay0.01, batch/GPU1, accumulation4, effective batch8; seed42, gradient checkpointing; warmup0, max grad norm1.0.
- Input cap2048, full reviews. Không có target-generation token budget vì classifier không sinh text. Vượt cap báo lỗi trước load backbone, không tự truncate.
- Fixed selection: **1.660 High IDs của Rationale GPT audit 14/11**, cùng Teacher SHA256 và full train hash. Không chạy lại balanced selection, không chọn quota mới; `SELECTION_MANIFEST_PATH=None` dùng reference đã nhúng. Thay Teacher/data mà hash không khớp sẽ fail thay vì âm thầm chọn corpus khác.
- Mỗi epoch giữ **3.320 Gold pairs, mỗi pair đúng một Gold CE gồm đủ4aspects**. Batch toàn dataset:1.660 microbatches/rank,415updates/epoch,1.245scheduledupdates/3epochs. Ghi actual updates và scaler overflows qua actual-vs-expected counts.
- DDP padding nếu dataset smoke không chia hết số ranks/batch dùng slot có loss0, không học thêm Gold. Gradient normalize theo **tổng real pairs trong accumulation window**, không chia thêm theo số microbatches. Giữ `no_sync()` trước boundary. Cùng initialization hash, epoch order/seed, settings, selected IDs và effective batch giữa controls.
- `RUN_TEST=True` mặc định theo yêu cầu: train, validation420pairs rồi test410pairs trên Student best validation macro-class F1 (tie chọn epoch sau). Có thể đặt False khi chỉ development. Bật lại True với output/checkpoints còn tồn tại sẽ reuse completed stages đúng key, không retrain. CE tính cùng forward trên **toàn split**, không dùng first128cohort. Không chọn cấu hình bằng test F1.
- V9 tách `READER_TRAIN` và `STUDENT_TRAIN`, mặc định cùng các giá trị trên. Đổi Student LR/epochs không invalidate Reader/cache. Experiment Student khác settings vẫn cần OUTPUT_DIR mới; attach selected Reader hợp lệ để tránh train lại Reader.
- CPU/CUDA được seed và deterministic warn-only; NF4/hardware/version không bảo đảm tái hiện bit-for-bit.

## V8: predicted pooling + guide loss

```text
system + Review1 + Review2 + four queries
  → Qwen last_hidden_state, một forward
  → projection128 + four learned aspect queries
  → masked token weights riêng cho aspect × review
  → u1,u2 + difference + product + global-last-token + aspect query
  → MLP → four classification logits

Gold labels → label CE
Teacher masks / random masks → guide loss (chỉ lúc train)
```

Student tự dự đoán weights ở cả train và inference; Teacher masks không thay weights hoặc vector pooling. Không lấy full attention matrices/all hidden layers/vocabulary logits.

`GUIDE={"dimension":128,"tau":0.3,"lambda":1.0}`. Trên mỗi valid review/aspect side, `mass=sum(predicted_weights*mask)`, `side_loss=relu(tau-mass)^2`. Mean valid sides **trong từng pair**, pair không valid side bằng0; mean toàn batch. `L=Gold_CE+lambda*guide_loss`. A0 tự đặt lambda0 nhưng không đổi kiến trúc/pool/Gold exposure. Không ép attention mass bằng1 hoặc bằng nhau giữa evidence tokens.

Alignment dùng whole-string Unicode NFKC/casefold, punctuation/whitespace normalization và giữ mapping về source characters, rồi **offsets của final chat tokenization**. Chunk phải contiguous sau normalization. Không fuzzy match, không ráp từ rời thành một span. Review regions tách bằng character positions khi render, không tìm bằng review text có thể trùng. Chunk lặp lại nhiều vị trí → ambiguous; bất kỳ chunk lỗi trong side → bỏ guide của side đó. Không mất Gold record.

Phân biệt `none`, `not_selected`, `teacher_unavailable`, `ambiguous_chunk`, `noncontiguous_or_absent_chunk`, `truncated_or_uncovered_chunk`. NONE không tạo lexical target. A2 giữ pattern valid, union-token counts và contiguous run sizes; giữ tách runs nếu review có đủ khoảng trống. Các chunks kề/chồng nhau vốn đã hợp thành một union run; không diễn giải chúng thành hai spans độc lập giả. Random local RNG theo seed/ID/aspect/side, không tác động RNG training.

## V9: Reader → cache → Student

```text
Reader input: system + reviews + Teacher evidence (hoặc UNAVAILABLE) + four queries
  → Qwen → states tại 4 query tokens, SAU evidence
  → Linear/GELU/LayerNorm128 → classifier → Gold CE

Frozen selected Reader → z_teacher[4,128] cho selected train IDs → một cache trong RAM

Student input: system + reviews + four queries (không evidence)
  → cùng query-head architecture, khởi tạo mới như B0/B1/B2
  → logits + z_student → Gold CE + beta × feature loss
```

`FEATURE_KD={"dimension":128,"beta":1.0}`. Distance là `1-cosine(z_student,stopgrad(z_teacher))`. Mean valid aspects trong pair, rồi mean tất cả real pairs; non-selected pairs đóng góp0 cho feature loss. `KD_VALIDITY_POLICY="all_selected"` mặc định: đủ4aspects của selected record, **kể cả both-NONE**, nhận feature KD. Option `non_none_only` loại aspects both-NONE để ablate. B1/B2 dùng **cùng validity mask**, dù B1 Reader không thấy evidence. Validity không phụ thuộc lexical alignment của V8. Đổi policy invalidate feature cache, không buộc train lại Reader. V8 vẫn bỏ lexical guidance cho NONE.

Reader B1/B2 cùng initialization/schedule/Gold exposure; B2 chỉ thêm nội dung evidence ở selected pairs, những pair khác dùng `UNAVAILABLE`, không giả thành NONE. Không đưa audit/gold-check, raw response reasoning hoặc Gold labels vào input. B1 Reader luôn `UNAVAILABLE`. Student không warm-start từ Reader; B0/B1/B2 cùng base/LoRA/head initialization seed. Features được align theo aspect order, không theo absolute token position giữa hai prompts. Last query of an earlier aspect không cần nhìn các query phía sau vì không có Gold label ở đó.

### Stages

1. `STAGES=["reader","cache","student"]`: default, một lần Run All cho B1 hoặc B2, từng model load tuần tự.
2. Nếu cần chia sessions: chạy `STAGES=["reader"]`, tải checkpoint theo **`reader_B2/completed.json → selected_checkpoint`**, gồm **LoRA + head.pt + tokenizer + checkpoint_metadata.json**. Attach checkpoint vào session sau, điền `READER_CHECKPOINT_PATHS["B2"]`, chạy `STAGES=["cache","student"]`. Path này là classification Reader mới, không phải adapter sinh labels V3.
3. Cache FP16, IDs và kd_valid lưu một file tensor; load vào RAM một lần, batch chỉ lookup ID. Hash source, checkpoint weights/head/metadata, Teacher/evidence/selection/data, tokenizer/template/aspect order và validity policy; checkpoint nguồn sai variant/Reader settings/provenance hoặc cache sai ID/shape đều báo lỗi. Reuse Reader encodings khi phù hợp. V9 không tạo/copy lexical masks không dùng.
4. B0 bỏ qua Reader/cache. `STAGES=["student"]` với B1/B2 vẫn cần Reader checkpoint; cache được tạo nếu chưa có. Không dùng feature cache của B2 cho B1.

Reader mặc định `READER_CHECKPOINT_POLICY="best_validation"`: train đủ scheduled epochs rồi dùng checkpoint có validation macro-class F1 cao nhất để tạo cache (hòa F1 chọn epoch sau). Validation Reader hiện là reviews-only, `Teacher evidence: UNAVAILABLE`, kể cả B2; đây không phải điểm đánh giá khả năng tận dụng evidence của Reader. Không đưa Teacher evidence vào benchmark val/test. Student tiếp tục chọn best reviews-only validation checkpoint.

B1/B2 phải cùng policy, tổng successful/attempted updates, Gold exposure và settings. Khi cùng dùng `best_validation`, epoch/update của checkpoint được chọn có thể khác nhau; report ghi từng variant và `selected_checkpoint_budget_matched`, không tuyên bố checkpoint nhận cùng số updates khi thực tế khác. `last_epoch` vẫn là option nếu cần checkpoint có budget giống nhau; policy này tiếp tục kiểm selected epoch/updates phải khớp.

Optional `READER_PILOT["enabled"]=True` chạy **B1/B2 Reader diagnostic** trên holdout20% reviewer của train,1epoch mặc định, kiểm không trùng exact source text. Báo riêng selected/non-selected holdout. B2 đánh giá selected holdout **có và không evidence trên cùng checkpoint/IDs**; nhánh có evidence ghi `diagnostic_privileged=true`, không phải deployment score. Pilot không train Student hoặc sửa benchmark splits; tắt pilot để chạy pipeline chính.

Tổng chi phí B1/B2 = Reader training + caching + Student training; phải báo riêng. Student steps matched không có nghĩa tổng pipeline compute hoặc input token counts bằng B0.

## Output và audit

- `OUTPUT_DIR/checkpoints/<model>_sem_v<version>_<variant/stage>_e<epoch>_<UTC>/`: mỗi epoch có LoRA, **head.pt**, tokenizer, optimizer/scheduler/scaler state và metadata.
- `<run>/completed.json`: selected checkpoint/epoch/policy, best validation checkpoint riêng, source hashes, training key, init hash, steps và history. Không tự resume giữa epoch; chỉ reuse stage hoàn tất và đúng key.
- Mỗi epoch: tqdm, Gold CE, guide/feature loss, per-aspect label CE, actual Gold exposure, updates, tokens, thời gian/RAM/VRAM per rank, Student feature variance. V8 có evidence mass; V9 cache có valid coverage và Reader feature variance.
- Validation từng epoch và test nếu bật RUN_TEST: metrics JSON, full predictions, report HTML, overall/per-aspect/per-class F1/accuracy/precision/recall + TP/FP/FN/TN, label CE toàn split và1–2 random predictions kèm full prompt. Test files có prefix `test_selected_`. Trước train in1–2 full prompts + Gold targets.
- `fixed_selection.json`, `teacher_decisions.jsonl`, `source_provenance_v2.json`, preprocessing summary và `control_comparison_v2.json` giữ provenance. Không đưa Teacher vào Student evaluation collator/model inputs.

V8 có selected/eligible/actual guided pairs/aspects/sides, alignment skip reasons theo aspect×Gold, mass, fraction đạt tau, uniform reference `evidence_tokens/review_tokens`, mass lift, raw/weighted guide loss. V9 có KD policy/NONE patterns/skip reasons, per-aspect/class coverage, cosine distance và raw/weighted feature loss. Mean có denominator, nhóm rỗng là null; pair loss khác mean valid-unit loss. Reader cache variance đo frozen/eval; Student variance đo online khi model đang cập nhật.

Statistics được buffer/reduce và chuyển CPU theo logging interval/cuối epoch; gradient diagnostic dùng backward có sẵn. Không thêm per-sample backward, full attention dumps hoặc lưu token hidden states. Model load được ghi một lần mỗi stage; CUDA synchronize/reset peak riêng cho train, evaluation, caching, test. Peak là resident memory trong phase, không phải phần tăng thêm so với baseline.

**Artifacts gửi lại:** root có `fixed_selection.json`, `teacher_decisions.jsonl`, `source_provenance_v2.json`, `control_comparison_v2.json`, `phase_costs_rank*.jsonl`. Mỗi run có `completed.json`, `run_setup.json`, `training_history.json`, `supervision_coverage.json`, `gradient_diagnostics_rank*.json`, `train_events_e*_rank*.jsonl`, validation/test metrics và full predictions. V9 gửi thêm metadata JSON cạnh feature cache, `reader_pilot_summary.json` nếu chạy pilot. Không cần gửi model weights hoặc feature tensors để phân tích audit.

## Cache và source provenance

Băm AST từ **source thực sự chạy** trong worker/notebook, gồm adapter/evaluator và các nhóm data/input/alignment/model/head/loss/training/features. Nhóm data bao phủ prepare_data và helpers hash; nhóm input bao phủ evidence_text, encode_pair và encoded_cache, tránh reuse prompt cũ sau khi sửa serialization. Build hash trong notebook metadata chỉ để nhận diện bản phát hành. Không dùng literal source hash để quyết định cache reuse.

Artifacts dùng dependency hashes: đổi head không invalidate preprocessing; đổi alignment invalidate pooling masks; đổi feature loss không invalidate Reader/cache nếu inputs/features không đổi. Reader key dùng Reader settings. Report paths, print samples, control paths, logging interval và RUN_TEST không nằm trong training key.

Preprocessing/features dùng namespace `v2_`. Artifact cũ thiếu provenance hoặc completed run khác key bị từ chối rõ ràng; giữ nguyên file cũ, dùng OUTPUT_DIR mới. Không tự xoá hoặc ghi đè completed training khác cấu hình.

Guide loss/feature loss thấp hoặc attention mass cao **không chứng minh** Student hiểu evidence hoặc evidence cải thiện F1. Dùng reviews-only validation/test và controls nêu trên.

## Kiểm chứng local và giới hạn

Đã chạy **28 CPU tests**: gradient accumulation N7/N8/N31/full-partial windows đối chiếu full-batch bằng averaging hai rank giả lập; actual train loop31pairs có dummy; train/eval/save-load trên tiny causal backbone/low-rank layers cho sáu controls; Reader→cache→Student/cache reuse khi đổi Student settings; masks, Unicode, source mutation, controls chạy riêng, pilot cùng checkpoint/IDs, Student evaluation không Teacher và tách smoke/full scope.

Đây **không phải** training Qwen3-1.7B, PEFT/NF4 kernel validation, FP16 scaler hoặc NCCL/DDP hai T4. Máy local không có CUDA. Chạy smoke Kaggle trước main run:

```python
SMOKE = {"enabled": True, "train_pairs": 31, "val_pairs": 8}
RUN_TEST = False
# V8: VARIANTS=["A1"]
# V9: VARIANTS=["B2"]; STAGES=["reader","cache","student"]
```

Run All: 1epoch mỗi stage, output riêng `OUTPUT_DIR/smoke31`, kiểm LoRA/head gradients finite/nonzero, Gold31pairs mỗi epoch và dummy loss0. Sau đó đặt `SMOKE["enabled"]=False`, Run All để chạy full data; registry không gộp smoke controls vào full run. Không dùng Reader reviewer pilot trên smoke31 vì có thể thiếu reviewer groups.

Preflight full dataset ở bản trước lần sửa audit này, GPT06/11 đúng SHA, tokenizer/chat template Qwen lưu local, không tải weights (prompt không đổi):

| Split | Reviews-only median / p95 / max tokens | Reader median / p95 / max tokens |
|---|---|---|
| Train3320 | 380 / 652,1 / 1201 | 448 / 750,05 / 1358 |
| Validation420 | 390 / 617,05 / 1132 | 396 / 623,05 / 1138 |
| Test410 | 424 / 625,85 / 868 | 430 / 631,85 / 874 |

Không prompt nào vượt2048. Reader train có evidence chỉ trên1660fixed IDs; Reader val/test chỉ cóUNAVAILABLE. Tokenizer revision khác vẫn được kiểm cap khi chạy.

Preflight trước ghi nhận1.660selected High pass importer;13.280selected sides có9.695aligned,3.483NONE,102ambiguous. Đây là số tham khảo trước fix Unicode, chưa chạy lại toàn corpus với alignment mới. Coverage chính thức lấy từ `supervision_coverage.json` của run thực tế; không phục hồi/sửa evidence thủ công.

## Cơ sở nghiên cứu

- Huang et al., ACL-IJCNLP2021, *Exploring Distantly-Labeled Rationales in Neural Network Models*: https://aclanthology.org/2021.acl-long.433/ — động cơ không ép toàn bộ focus vào rationale hoặc coi mọi rationale words quan trọng ngang nhau.
- Chan et al., KNIFE, bản2023, TrustML Workshop tại ICLR: https://arxiv.org/abs/2212.09721 — Reader được rationale-conditioned supervision rồi transfer representations cho Student không cần rationale ở inference.

V8/V9 là **adaptations**, không phải tái lập nguyên bản paper; d128/tau0.3/lambda1/beta1 là cấu hình khởi đầu do thiết kế thí nghiệm này chỉ định, không phải hyperparameters lấy nguyên từ các paper hoặc đã được xác nhận hiệu quả. LR/LoRA/schedule giữ từ các runs trước để giảm thay đổi ngoài kiến trúc.
