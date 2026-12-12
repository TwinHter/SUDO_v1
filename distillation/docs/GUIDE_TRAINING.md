# Hướng dẫn train SUDO

## V7.1 gốc — Colab Qwen + checkpoint Google Drive

Notebook standalone: `../experiments/training/student_v7/SUDO_Student_EvidenceFirst_V7_1_Large_Colab.ipynb`.
Một A100/L4, NF4, native BF16 (FP16+GradScaler fallback), batch1×accum8 hoặc2×accum4; K1200, 3epochs, LR2e-4 và section CE của V7.1 gốc.
Chọn Qwen3-1.7B/4B/8B trong cell Settings (mặc định4B); hai Kaggle datasets Gold và GPT0611 K5-gated được download tự động.
Cho phép mount Drive; mặc định lưu vào `/content/drive/MyDrive/SUDO/student_v7/<RUN_NAME>/`. Full state mỗi100updates hoặc15phút tại optimizer boundary và cuối epoch; giữ hai rolling checkpoints. Run All tiếp tục **latest adapter/optimizer/scheduler/scaler/RNG/cursor**; test dùng **best validation** riêng. Phần chưa kịp commit có thể phải chạy lại khi VM bị ngắt.
Không cần helpers/Reader/checkpoint cũ. Val/Test tự sinh evidence rồi labels; lưu chunks20pairs để tiếp tục evaluation bị ngắt. Completed run không train lại khi đổi EVAL/RUN_TEST/checkpoint cadence; thay model/objective/config học phải có RUN_NAME mới.
Audit theo ID/aspect, loss labels/evidence, selection/import, updates/gradient/VRAM, evidence grounding và SAME confusion; không thêm model calls. Export ZIP chỉ best adapter/tokenizer + audit/results, không chứa mọi optimizer states hoặc base weights.
Chi tiết fix, authentication, cache, giới hạn và trạng thái compile-only nằm trong
`../experiments/training/student_v7/V7_1_LARGE_COLAB_REVIEW.md`. Chưa chạy GPU/training/tests; chưa bảo đảm wall time/VRAM.

## Hai notebook mới — 01/12/2026

Import riêng từng notebook, bật **GPU T4 ×2 + Internet**, attach `nhphuoc/data-training` và `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated`, rồi **Run All**. Không cần upload helper, manifest, Reader hoặc checkpoint cũ.

| Notebook | Cấu hình mặc định | Enhancement |
|---|---|---|
| `student_v6/SUDO_Student_Rationale_V6_4_BridgeDropout.ipynb` | Qwen3-1.7B; LoRA16/32/0.05; LR1.5e-4; 4 epochs; Bridge1024×0.1 hoặc0.2; input/total2304/2816 | Pair Bridge có ít nhất một Gold-active aspect với evidence grounded ở cả hai review. Drop nguyên chunk25%, đồng bộ hai hướng swap; context rỗng dùng đúng prompt label-only. |
| `student_v3/SUDO_Student_LabelFirst_V3_11_EvidenceGuided.ipynb` | Qwen3-1.7B; LoRA16/32/0.05; LR2e-4; 3 epochs; decision3/evidence0.5/format0.25; loc0.1; input/total 2048/2560 | Localizer bốn kênh → soft pool hai reviews/aspect có null → gated residual vào label readout → pretrained LM head. Giữ Sym-TTA. |

**Dữ liệu:** giữ 3.320 Gold pairs và frozen 1.660 Teacher IDs. Dùng đúng file gated hiện có, SHA `0008b038a48d0181c3bbd2c396e6d8c466b5b9139ae5be85b7945dfba286ba71`; không sửa file hoặc phục hồi quotes đã bị xoá. Không thêm output label/token UNKNOWN hay UNCERTAIN. Phần thiếu/không định vị được evidence dùng mask nội bộ; vẫn giữ Gold task. Span hợp lệ một phía của pair MISSING vẫn dùng được cho localization.

**V6.4:** `BRIDGE['chunk_dropout']=0` là control cùng eligible IDs đã chọn; `rotate_ids=False` mặc định. Eligibility không phụ thuộc dropout. Bridge input chỉ chứa grounded chunks được cung cấp; không dùng NONE như khẳng định review thiếu thông tin. Mọi Bridge target đủ bốn Gold labels. Preflight tokenize các epoch views ở cả hai hướng; không truncate. Hai cấu hình N1024 có **415 updates/epoch, 1.660 attempted/4 epochs, 6.004 sequences/epoch**, gồm1.024 Bridge hoặc label replay. N512 trước đây có5.492 sequences/epoch. Các file `bridge_audit.json`, `bridge_eligibility.jsonl`, `bridge_dropout_views.jsonl` và `bridge_length_audit.json` lưu composition, IDs, counts, dropout và độ dài.

Giữ label smoothing 0.05 và optional **LoRA-factor-average soup** của V6.2 để không âm thầm đổi baseline; đây **không phải exact merged-weight soup**. Best V6.2 lịch sử chọn epoch3, không chọn soup. Để đo riêng dropout, so hai cấu hình mới cùng eligibility/IDs và settings.

**V3.11:** loss = `3×decision + 0.25×format CE + 0.5×weighted evidence CE + 0.1×localization`, rho0.1/mass0.25. Pooling luôn dùng Student scores, kể cả pairs không có auxiliary và lúc inference; không dùng Teacher masks. Context localizer dừng trước Gold response. `GUIDED_READOUT['enabled']=False` là matched gate-off control; đặt thêm lambda_loc0 để tắt cả localization loss. Hai cấu hình khởi tạo gate0 hoặc0.05, sau đó gate được học bình thường. Chẩn đoán gate-off trên validation của best candidate mặc định bật qua `EVAL['readout_ablation']`, chạy sau selection, không dùng chọn lại winner.

Audit gồm `guided_audit.json`, localization agreement trên train, gate và null mass. Giữ exact LoRA FP16 soup của V3.9, đồng thời average readout weights FP32 trên đúng các snapshots. **Checkpoint/export phải giữ `evidence_readout.safetensors`, config và hash manifest** cùng adapter/best model. Vanilla HF `.generate()` một mình không chạy guided inference; dùng entrypoint trong notebook. Test-only reload cũng nạp readout.

Best V3.9 lịch sử dùng raw GPT0611, bản mới dùng gated theo yêu cầu. Muốn tách tác động kiến trúc phải dùng control gated cùng vòng lặp, không quy mọi chênh lệch với best raw cho readout.

Builder: `python distillation/experiments/resources/build_bridge_readout_notebooks.py`. Chỉ ghi hai notebook mới; không ghi đè baseline hoặc shared runtime cũ. Builder compile cell/worker text, **không chạy tests/model/training**. VRAM, wall time và F1 chưa đo; dropout0.25 là mức thử nghiệm, không phải giá trị paper chứng minh tối ưu. Policy/module đã vào source/config/encoded hashes; đổi objective cần output mới, không ngầm resume optimizer giữa chừng.

### Bốn runs được chuẩn bị — 01/12/2026

Mỗi notebook dùng tham số trực tiếp trong cell Settings, không có bộ chọn run hoặc phần ghi đè ngầm. Copy toàn bộ cell tương ứng từ [`V6_4_V3_11_RUN_SETTINGS.md`](../experiments/training/V6_4_V3_11_RUN_SETTINGS.md) trước khi chạy; file đã điền paths và OUTPUT_DIR riêng cho cả bốn runs.

| Run | Notebook | Tham số khác biệt | Output dưới `/kaggle/working/` |
|---|---|---|---|
| B1 | V6.4 | N1024 ×scale0.1 =102.4 | `v64_gpt0611_b1024_s01_d25` |
| B2 | V6.4 | N1024 ×scale0.2 =204.8 | `v64_gpt0611_b1024_s02_d25` |
| G1 | V3.11 | gate_init0; phần residual ban đầu bằng0 | `v311_gpt0611_g000_loc01` |
| G2 | V3.11 | gate_init0.05; tanh≈0.04996; label gradient vào pooling ngay từ forward đầu | `v311_gpt0611_g005_loc01` |

**Căn cứ dữ liệu:** đếm offline trên đúng Teacher gated SHA và1.660 IDs đã nhúng, dùng Gold K5 hiện tại + cùng alignment/eligibility, có **1.512 eligible Bridge pairs**. Không phục hồi/sửa Teacher, không chọn low hoặc backfill. N1024 vẫn nằm trong pool này. Notebook tự xác nhận lại số eligible khi preflight; sai input hoặc thiếu quota thì dừng, không âm thầm giảm N.

**So sánh Bridge:** B1/B2 cùng1.024 IDs, dropout views, seed42, LoRA16, LR1.5e-4,4epochs, EW1.0,loc0,LS0.05. Chỉ scale khác nhau nên không lẫn hiệu ứng đổi coverage với đổi trọng số. So mốc512×0.1, N×scale tăng2×/4×; đây là **proxy exposure có trọng số**, không phải đo trực tiếp loss/gradient share hay dự đoán mức tăng F1. Cả hai có6.004 sequences/epoch; tăng số sequences9.3% so5.492, không suy ra wall time tăng chính xác9.3%. Giữ1.660 attempted updates và không thay inference. Hai runs này khảo sát cường độ Bridge có dropout; không tách riêng lợi ích dropout so với không-dropout.

**So sánh readout:** G1/G2 cùng K1660,Gold3320,3epochs/1.245 updates,LR2e-4,decision3/evidence0.5/format0.25,loc0.1,rho0.1,projection128,Sym-TTA và gate-off Val diagnostic. Chỉ khởi tạo gate khác nhau để khảo sát warm-start. G2 có thể giúp nhánh mới nhận label gradient sớm, nhưng đưa residual ngẫu nhiên vào quyết định sớm hơn; đây là trade-off cần đọc validation. Gate0.05 không phải hệ số cố định của cả run và không thay LR hay tăng dữ liệu. Chưa có kết quả xác lập preset nào tốt hơn.

Các giá trị trên là lựa chọn thực nghiệm dựa trên base runs và ràng buộc coverage, không phải bộ tối ưu được paper hoặc validation chứng minh. Sau khi chạy, dùng cùng validation metric chọn checkpoint; Test dùng báo cáo, không đổi settings dựa trên Test. Đã bỏ bộ chọn run khỏi builder và hai notebook; các bản vá review và tham số trực tiếp được giữ nguyên.

### Đối chiếu review V6.4/V3.11 — 01/12/2026

| Trạng thái | Nhận xét và xử lý |
|---|---|
| **FIXED — V3.11** | `guided_source_features()` thiếu `selected_for_auxiliary` mà helper đọc trực tiếp: thêm cờ từ candidate thực tế, cho cả train và inference. Đây là lỗi crash đã xác nhận bằng đối chiếu source; chưa chạy preflight/model. |
| **FIXED — V3.11** | LayerNorm sau null-pooling có thể chuẩn hoá ngược độ co của vector. Đổi relation thành linear **không bias, không LayerNorm** để pooled zero vẫn thành residual zero; không khẳng định model trước đã collapse. Readout schema tăng v2. |
| **FIXED — cả hai** | V3.11 lưu chỉ số span dương, tạo dense target cho từng pair trên GPU; V6.4 bỏ dense targets khi lambda_loc=0, chỉ tạo zeros cho microbatch hiện tại. Job/encoded JSON dùng compact transport, report đọc tay vẫn có indent. Chưa đo con số 650–800 MB/2–4 GB trong review. |
| **FIXED — V6.4 smoke** | Chọn cả original/swapped và epoch Bridge views, có evidence+Bridge, dùng đúng split tasks, bridge scale và label smoothing. Báo độ dài cả ba tasks. Chỉ sửa nhánh code; không chạy smoke. |
| **FIXED — V6.4 resume/soup** | Khi resume ngay trước epoch cuối, chụp lại snapshot đầu từ model checkpoint đã nạp. Gắn tag đúng e3.0/e3.5/e4.0; chỉ tạo soup khi có đủ ba mốc. Resume không đủ snapshots thì bỏ soup và ghi `skipped_missing_snapshots`, không tự gán sai tên hoặc gộp hai mốc thành ứng viên ba mốc. Không thêm hệ thống recovery/snapshot riêng. |
| **FIXED — V6.4** | Đồng bộ nonfinite giữa ranks trước optimizer step; skip và scheduler đi cùng nhau. Đây là hardening, chưa có bằng chứng run trước thực sự bị lệch rank. PREPARE_ONLY bỏ chặn GPU trong setup; pairs=0 bị báo cấu hình không hỗ trợ ngay từ đầu thay vì KeyError. |
| **FIXED — V3.11** | Audit tách raw gate với effective gate (0 khi ablation/disabled). Optimizer giữ cùng LR nhưng không decay gates, bias, null bias và LayerNorm. |
| **PASS — static** | Giữ 3.320 Gold / frozen 1.660 Teacher IDs; Bridge512×0.1/dropout0.25; LoRA16 và các LR/epoch đã chốt; semantic output, MISSING evaluator và Teacher files không đổi. Inference readout lấy prefix, không lấy Teacher masks. |
| **SKIPPED — pooling prior** | Không tự cộng +2.30 hoặc đặt null bias âm. Với constant score và có background, loss đã hiệu chỉnh có nghiệm raw score 0: `(1+rho)*sigmoid(z-log(rho))=1`. Offset chỉ cộng vào token-vs-null sẽ đổi null prior; null 77–90% trên data chưa được đo. Giữ raw scores và learned null bias. |
| **SKIPPED — tuning/objective** | Chưa tăng readout LR lên1e-3–2e-3 hoặc thêm aspect weights vào localization. Chưa có matched validation xác lập lợi ích; localization và evidence CE là hai objectives riêng. Giữ gate_init=0 và warmup bắt đầu LR0 theo baseline; một step LR0 không phải lỗi train lặp/chi phí đáng kể. |

**Giới hạn kết luận:** không suy tỷ lệ loss/gradient từ số pairs × hệ số, không coi tổng LR là cận tuyệt đối cho AdamW gate, và chưa có multi-seed để gán nhiễu ±1–1.5 điểm. Tương quan giữa evidence availability và Gold vẫn là rủi ro của Bridge; dropout không bảo đảm xoá shortcut. Hidden states hai review có bất đối xứng causal; swap/Sym-TTA không chứng minh triệt tiêu nó. Giữ control dropout=0 cùng eligibility/IDs mới để đo dropout; không quy chênh lệch với V6.2 lịch sử cho riêng dropout. Full-vocabulary label smoothing và factor-average soup của V6.2 vẫn được giữ có chủ đích, chưa đổi baseline trong lượt sửa này.

Builder/source/config/encoded hashes đã đồng bộ; các thay đổi đổi training key nên dùng output mới nếu đã có run. Chỉ rebuild/compile notebook và worker, không chạy tests, CPU preflight, smoke, training hoặc commit/push.

## Review hyperparameters — 28/11/2026

- V3.9 giữ nguyên; không coi tỷ lệ hệ số loss là bằng chứng gradient đã cân bằng hoặc thông số đã tối ưu.
- V3.10 giữ soup [1.0,1.5,2.0], warmup .03, LR1.5e-4, 2 epochs. Lập luận snapshot50% chắc chắn kéo tụt soup chưa có validation hỗ trợ; đổi mốc còn cần sửa trigger lưu snapshot, không chỉ settings.
- V7.1: format .10→.25 để thống nhất format supervision với Label-First; selected-direct dropout .10→0 để đủ1660 selected pairs được học evidence mỗi epoch. Giữ decision3.0; chưa có chứng cứ cho2.5. Đây là preset đối chiếu, chưa chứng minh F1 tốt hơn.
- V3.6: decision2.0 / format.25 được khai báo rõ trong settings và training key, căn với V3.9. Giữ demo120từ và cap theo1/2shot hiện tại, không quay lại softcap1200. Preflight đã ghi số0/1/2demo; chưa có số đo chứng minh160từ tốt hơn hoặc cosine chắc chắn .65–.85.
- V6.3: sửa guard stale160→224 cho khớp settings. Giữ OOF2epochs/full3epochs và Stage2LR2e-4; ít updates ở OOF không tự chứng minh evidence kém hơn. Tăng epochs tất cả3fold làm tăng compute và có thể overfit. Đây là lỗi guard còn sót ở lần sửa cap trước, không phải cấu hình cũ đã chạy thành công.
- V9.3: giữ KD1.0/guide.35/side.50 và epsilon1e-6. Pooling/softmax/log-mass chạyFP32. Đạo hàm theo mass lớn không có nghĩa đạo hàm theo score chắc chắn nổ: softmax Jacobian có hệ số mass. Đổiepsilon1e-3 làm đổi objective, nhất là smallmass; chưa có overflow audit chứng minh cần đổi. Không cộng các hệ sốloss để kết luận nhánh phụ áp đảo hoặc suy luận từ kiến trúc Reader khác sang chắc chắn KD có hại.
- Các ngưỡng chỉnhpos_weight theo15ca hoặc chỉnhSAME margin chưa được xác lập bằng nghiên cứu/validation cho SUDO. Không tự thay chúng trước run đầu. Không khẳng định3epochs tối ưu cho mọi kiến trúc mới từ các run lịch sử không matched.

Sinh lại V3.6/V7.1/V6.3; không chạy tests/model/training. Các thay đổi objective/preset đổi training key, dùng output mới cho run đã bắt đầu.


## Cap CompactRAG cập nhật từ artifacts các run trước — 28/11/2026

**Cấu hình mới nhất:** cap tự động theo `RAG["n_fewshot"]`: 1-shot input/total **2.048 / 2.304**; 2-shot **3.072 / 3.328**. Dự phòng target+EOS 256 thay 512; cap là giới hạn, không padding bắt buộc. Artifact V3.4 đã đo evidence target max 188, nhưng serialization V3.6 khác nên preflight vẫn kiểm tra exact total và báo lỗi nếu vượt. Các mức 3.584 trong ghi chú bên dưới là cấu hình trước thay đổi này.

V3.4 K1660: 4.980 sequences/epoch, input median 1.207 / p95 1.819,05 / max 2.769; total max 2.923. Riêng evidence-task input p95 1.949,1. V3.4 K1200 input max 2.526, total max 2.672. Nguồn: `training_audit.json → preflight.token_lengths/by_task` của hai run V3.4 đã tải. V3.5: `preflight.json → length_summary`, train label input p95 1.696 / max 2.697; val max 2.104; test max 2.336. Artifact chỉ có quantiles/max nên chưa xác định chính xác số prompt vượt 2.048; không suy ra phần trăm chính xác từ p95.

Cấu hình CompactRAG hiện tại: `n_fewshot=2` (hỗ trợ 1 hoặc 2), soft cap 2.048, hard input cap 3.072, total cap 3.584. Giảm 2→1 khi vượt soft cap; giữ demo cuối nếu còn vừa hard cap. Chỉ về 0 khi không có candidate đủ điều kiện hoặc demo cuối không vừa hard cap. Không cắt review/demo. Đây là margin dựa trên prompt các run cũ; CompactRAG có system/serialization/compression khác, vì thế preflight hiện tại vẫn kiểm tra đầy đủ cả hai hướng và không bảo đảm trước mọi outlier đều vừa. Cap dài hơn làm tăng worst-case VRAM/thời gian; không tăng batch size.

## Review bổ sung — 28/11/2026

- **FIXED — CompactRAG V3.6:** subprocess dựng index nhúng cả `source_spans`; bốn code nhãn không còn nhận đồng thời vocabulary CE và metric loss; metric loss mean trên bốn aspect; format CE nhân 0.25; kiểm tra full/incremental tokenizer boundaries. Soft prompt cap 1.200, hard input cap 2.048, total cap 2.560 tokens. Bỏ demo để đáp ứng soft cap; không truncate query, không bỏ Gold pairs. Query riêng vượt hard cap vẫn báo lỗi với ID; chưa đo max thực tế trên Kaggle.
- **FIXED — V7.1 Clean:** chấp nhận `<LABELS>` theo sau bởi newline kể cả token chứa nhiều whitespace; tránh chạy tiếp chỉ vì hai newline. Checkpoint LM-head CE theo chunks 32 token và kiểm tra biên prompt/target. Giữ nguyên semantic AddedTokens và export embedding rows: đổi sang A/B/C/D là thay đổi thiết kế, không phải bản vá bắt buộc.
- **FIXED — V3.10:** loader thêm HF DatasetDict/load_dataset khi không có bộ CSV chuẩn; kiểm tra prompt/code boundary; exact soup cộng delta FP32 rồi mới cast FP16 một lần.
- **FIXED — V3.9:** backward ngoài autocast nhưng vẫn trong DDP no_sync context; swap query không bắt buộc có Gold.
- **FIXED — V6.3:** Extractor cap 224 thay 160. Đây là cap tối đa, chưa bảo đảm mọi output không bị truncation; theo dõi token-cap audit.
- **SKIPPED:** nâng guard VRAM 12 lên 14.5 GB, ép warmup step đầu có LR dương, đổi bootstrap reference, đổi V7.1 verbalizers, đổi revision V9.3 đã pin, thay Reader bằng OOF đầy đủ và tối ưu KV-cache SelfBridge. Những ý này thay policy/thiết kế hoặc chưa có bằng chứng là bug. Không thể khẳng định thời gian 9–12 giờ hay chất lượng F1 từ source alone.
- **SKIPPED — V9.3 nonfinite forward loss:** giữ fail-fast; GradScaler hỗ trợ gradient overflow nhưng không chữa forward loss NaN/Inf. Bỏ raise mà chưa đồng bộ/kiểm soát đường skip giữa các rank không phải bản vá an toàn.

Đã sinh lại năm notebook có thay đổi bằng builder, không chạy tests/model/training. Dùng OUTPUT_DIR mới nếu đã chạy code trước bản vá; metrics và MISSING semantics giữ nguyên.

## Review sáu notebook mới — 28/11/2026

Đã đối chiếu ba review với source, sửa builder/runtime và sinh lại đúng sáu notebook dưới đây.
Giữ preprocessing, splits, 1.660 selected IDs, semantic labels và `score_predictions`/`prf`,
đặc biệt `MISSING/MISSING` bị loại và MISSING↔active tạo FP/FN.

| Notebook | Lỗi đã sửa |
|---|---|
| `SUDO_Student_LabelFirst_V3_9_Clean.ipynb` | CPU `PREPARE_ONLY`; resolve đúng tên mount trước khi tìm CSV; chạy Test sau `RUN_TEST=False` không train lại; helper trả semantic labels và export bộ chuyển mã A/B/C/D. |
| `SUDO_Student_PerAspect_V3_10.ipynb` | VRAM probe phân biệt tensor sống với cache allocator; bỏ abort driver memory mỗi update; pin cùng Qwen SHA với V3.9; thêm probabilities, original-only, TTA flips, R1−R2 và error audit. |
| `SUDO_Student_EvidenceFirst_V7_1_Clean.ipynb` | Nhúng ba regex importer bị thiếu; loss mean trên đủ bốn aspect thay vì mỗi nhóm active/SAME có denominator riêng; mask EOS sớm khỏi KV-cache trước repair; cap evidence 224 thay 160; pin Qwen SHA. |
| `SUDO_Student_SelfBridge_V6_3_TwoStage.ipynb` | Loader mount/HF/CSV; chấp nhận quote lặp lại nhưng grounded; giữ chunk hợp lệ khi chunk khác lỗi; mask CE false-UNCERTAIN ở Extractor khi K5 chắc chắn có thông tin, kể cả hướng swap; Bridge vẫn nhận UNCERTAIN; loss metric cùng denominator bốn aspect. |
| `SUDO_Student_CompactRAG_V3_6.ipynb` | Demo chỉ từ selected Teacher pool; giữ mọi chunk grounded hoặc thử candidate tiếp theo nếu vượt budget; bỏ demo active thiếu evidence một phía; audit theo split/ID/hướng để không ghi đè cặp trùng/self-pair; EOS đúng evidence group; barrier ở nhánh Test sau training. |
| `SUDO_Student_SpanCompareBTD_V9_3.ipynb` | Strip/validate reviewer; tái dùng Reader/cache và Student đã train xong để tiếp tục evaluation; Test sau `RUN_TEST=False`; key dùng hash code cells thay hash worker chứa settings, nên đổi `RUN_TEST` không đổi key; cố định hai GPU trong launcher. |

K5 dùng chung bỏ last-row-wins trên review-text pair: giữ mọi cạnh quan sát, kể cả cặp
trùng/đảo/self-text; trả `1/0/-1` và giữ UNKNOWN khi nhiều nghiệm cùng min-error. V3.9 vốn
đã giữ mọi cạnh. Consumer V7.1 đổi `is True/False` thành `== 1/0` để tương thích. GradScaler
dùng chung cập nhật sang `torch.amp`.

**Không coi là bug / chưa thay đổi:** bootstrap V3.9 tham chiếu epoch2 (artifact đã ghi rõ);
LR=0 đầu warmup và overflow ban đầu của GradScaler; swap bù nhau qua hai epoch; full-vocab
CE bổ sung cho Bridge; sinh Extractor riêng chiều đảo; Reader OOF toàn bộ; head decay/LR
và tối ưu clone cache. Đây là thay đổi thiết kế/hiệu năng, chưa có bằng chứng gây crash hoặc
sai evaluator. Các dự phóng F1/VRAM/thời gian trong review không phải số đo của sáu bản này.

**Xác nhận:** đã chạy sáu builder (compilation khi sinh notebook); không chạy test suite,
smoke/model inference hay training GPU. Source sửa làm đổi key: giữ output cũ, dùng output
mới cho run bằng code trước. Tái dùng stage/Test áp dụng khi cùng code/data/training key
sau bản vá.

## Per-Aspect V3.10 — bốn yêu cầu độc lập (28/11/2026)

Notebook: [`SUDO_Student_PerAspect_V3_10.ipynb`](../experiments/training/student_v3/SUDO_Student_PerAspect_V3_10.ipynb).
Import, attach `nhphuoc/data-training` và **Teacher GPT0611 nguyên bản**
`nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`, bật Internet + 2×T4, Run All.
Output mới: `/kaggle/working/student_v3_10_peraspect_gpt0611_k1660_2ep`.

Một Qwen3-1.7B NF4 + LoRA16/32/0.05 xử lý từng aspect riêng. Dùng mã một token có sẵn
`A/B/C/D` (IDs `32/33/34/35`) tương ứng `R1/R2/SAME/MISSING`; không thêm vocab/head.
Giữ fixed1660High IDs và đủ 3.320 Gold pairs; mỗi epoch có 13.280 chuỗi, trong đó 6.640
chuỗi nối thêm đúng một dòng evidence. Hai epoch, 830 planned updates; 8 cặp gốc/update
= 2 GPUs × 1 pair × accum4. `TRAIN['batch_size']=2` là số chuỗi aspect mỗi forward;
bốn aspect của cặp được xử lý trong hai forward, dùng chung hướng swap 50/50 mỗi epoch.

Loss tại token nhãn: presence BCE (`pos_weight=0.88`), smoothing giới hạn ba lớp active,
SAME margin0.25; next-token CE không smoothing. Evidence weight0.5 nhân hệ số aspect
`appearance/aroma/palate/taste=1/1/0.40/0.75`. K5 đồng nghiệm trả `UNKNOWN=-1`, giữ nguyên
evidence và không mask false-NONE; không có side-presence BCE. Có thể đổi Teacher path
sang file `-k5gated` cũ: notebook kiểm checksum, giữ nguyên IDs và cảnh báo số cụm UNKNOWN;
không thể khôi phục evidence đã bị file cũ xóa.

Lưu adapter epoch1.0/1.5/2.0; epoch1.5 tại update boundary đầu tiên sau nửa epoch2
(actual epoch được ghi riêng vì mỗi epoch có 415 updates). Giải phóng NF4/optimizer rồi
đánh giá ba bản merge FP16 và soup `W0 + Σ(w×alpha/r×B@A)`, tích/cộng delta ở FP32,
cast một lần mỗi layer. Chọn bằng Val Macro-Class F1, in bootstrap paired theo 42 reviewer
(`B=1000`, tham chiếu epoch2.0), xuất `merged_fp16_best/`, rồi mới chạy Test.
Val/Test chỉ đọc reviews: prefill một lần mỗi chiều, crop cache sau mỗi suffix, trung bình
raw logits Sym-TTA và ánh xạ về nhãn chuẩn trước `score_predictions` nguyên bản.

Notebook tự đo forward/backward trên các chuỗi dài nhất trước train; lưu peak VRAM,
driver memory, overhead ngoài allocator và ước lượng Adam-state. Probe dừng nếu peak tensor
sống + overhead + allowance vượt 12 GB/GPU; cache nhàn rỗi không tính thành tensor sống,
và không abort theo driver memory sau mỗi update. Có dự phóng thời gian
train; giới hạn 4 giờ chưa được đo trên Kaggle. `PREPARE_ONLY` chỉ chuẩn bị dữ liệu/tokenizer,
`MEMORY_SMOKE_ONLY` chạy probe trong output con. Giữ `history.json`, manifest, K5/spans
audit, checkpoints, `*_metrics.json`, `*_predictions.jsonl`, bootstrap và selection recipe.
Builder: `experiments/resources/build_peraspect_v310.py`; không ghi lại notebook V3.8.
Đã kiểm cú pháp cell/worker và liên kết tên tĩnh; chưa chạy test suite hoặc training GPU.

## V10 — hai nhánh Qwen dùng chung, evidence + điểm so sánh

Notebook mới: `experiments/training/student_v10/SUDO_Student_PairwiseEvidence_V10.ipynb`.
Đã điền Qwen3-1.7B, GPT0611 **K5-gated**, fixed1660High IDs, 3epochs, NF4, 2×T4,
LR2e-4/head5e-4/warmup5%; few-shot tổng hợp bật mặc định (`FEWSHOT_ENABLED=True`,
`N_FEWSHOT=2`). Mỗi nhánh chỉ đọc một review; Teacher evidence là target CE, điểm
được đọc trước target. Bốn delta đưa qua Rao–Kupper + nhánh presence để trả đủ bốn
labels; giữ nguyên evaluator/MISSING. Import, attach `nhphuoc/data-training` và
`nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated`, bật Internet/2T4,
Run All. Không cần RAG/checkpoint/helpers riêng. Chưa chạy GPU training hoặc test
suite. Flow, loss, few-shot tự chấm điểm, artifacts và giới hạn:
[V10_IMPLEMENTATION.md](../experiments/training/student_v10/V10_IMPLEMENTATION.md).

## Rationale V3.4 — retrieval few-shot (20/11/2026)

`3/SUDO_Student_Rationale_V3_4.ipynb` kế thừa Rationale V3.1, preset GPT06/11 K1660/weight1 (validation0.697477, test0.693064 ở run tham chiếu; không khẳng định tối ưu toàn cục). Qwen3-1.7B,3epochs,LR2e-4,NF4,LoRA16/32/dropout0.05,2T4,batch/GPU1,accumulation4,seed42. Giữ loss label CE + evidence CE trên original pairs và metrics/MISSING. `N_FEWSHOT=2` (hỗ trợ0..3 từ top3 đã có); mỗi prompt thêm các lượt user/assistant train demos, toàn bộ demo tokens bị mask khỏi loss. Label task/val/test dùng demo Gold labels; evidence task dùng demo Teacher evidence đã qua importer. Nếu top3 có Teacher record bị loại thì dùng candidate hợp lệ tiếp theo; không đủ thì log số thực, không lấy query/held-out để bù.

RAG dùng thứ hạng BGE pair similarity có sẵn trong `data/retrieval_context`, không gọi retriever online. Index train IDs + review hashes và provenance ở file `resources/sudo-rag-v34-index.json`; kiểm tra train pool/order và query hashes trước dùng. Build đã kiểm không self-pair, cùng reviewer hoặc shared review với query. `rag_manifest.json` ghi demo IDs theo query/task, source/Teacher hashes; N_FEWSHOT và RAG identity tham gia cache key. Không đưa Gold/Teacher evidence của query vào input. Giữ đầy đủ reviews; giới hạn context tăng lên3072/input và3584/total để chứa demos, preflight báo lỗi thay vì truncate. Đã đo7462prompts (labels mọi split + mọi eligible train evidence) với tokenizer Qwen lưu local: max input2769, max total2923; hai prompt evidence underfill còn1demo hợp lệ. Chưa kiểm VRAM/train Qwen trên T4 với context dài này.

**Chạy:** import notebook, attach `nhphuoc/data-training` và `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`, bật Internet/2×T4 rồi Run All. Upload thêm `experiments/resources/sudo-rag-v34-index.json` thành một Kaggle Dataset rồi attach; notebook tự tìm file theo tên, không cần sửa path. Không cần Python helpers hoặc checkpoint. Output `/kaggle/working/rat_v34_rag2_gpt0611_s17_k1660_w1`. Thay N_FEWSHOT cho experiment khác thì dùng OUTPUT_DIR khác. Đây là Rationale V3.4; chưa tạo Label-first V3.4.

## Rationale V3.2 / V3.3 — auxiliary localization (20/11/2026)

Hai notebook mới cùng ở `3/`, phát triển từ V3.1 Rationale, giữ pretrained LM head và metrics/MISSING hiện tại. V3.2 học labels + localization; V3.3 thêm task sinh evidence riêng như V3.1. Đã điền GPT06/11 Kaggle path và tham chiếu manifest selection thực tế, không chọn lại IDs. Hướng dẫn Run All, defaults, offline spans, loss, checkpoints và giới hạn kiểm chứng: [GUIDE_V3_2_V3_3_LOCALIZATION.md](GUIDE_V3_2_V3_3_LOCALIZATION.md). Chưa chạy full training hoặc Qwen/NF4 hai GPU. V3.2/V3.3 dùng warmup3% (38/1.245 planned updates); `MEMORY_SMOKE_ONLY=True` chạy riêng pair selected dài nhất trên hai GPU rồi dừng, ghi peak VRAM từng GPU. Để False cho run chính; rho0.1 và lambda_loc0.1 giữ nguyên.

Đã chuẩn bị đủ **4 notebook import → attach datasets → Run All**, cùng folder `3/`, output riêng: A=`SUDO_Student_Rationale_V3_2_GoldOnly_Control.ipynb` (loc0), B=`SUDO_Student_Rationale_V3_2.ipynb` (loc0.1), C=`SUDO_Student_Rationale_V3_3_NoLocalization_Control.ipynb` (evidence1/loc0), D=`SUDO_Student_Rationale_V3_3.ipynb` (evidence1/loc0.1). Cả bốn dùng Qwen1.7B, GPT06/11, 3epochs, LR2e-4/warmup3%, fixed1660Teacher IDs và3320Gold pairs. Đo B−A và D−C, không dùng V3.1 cũ làm đối chứng duy nhất. Không cần sửa cell settings hay upload Python helpers; cần bật Internet/2×T4 và attach đủ hai datasets trong hướng dẫn.

Các notebook Teacher (Legacy/V2/V3/V4) nằm trong `teacher/`; chỉ đổi vị trí, nội dung notebook giữ nguyên.

## Hai hướng classification mới: V8 / V9 (14/11/2026)

V8 `student_v8/SUDO_Student_EvidencePooling_V8.ipynb`: predicted aspect/review pooling + evidence-mass guide loss; controls A0/A1/A2.
V9 `student_v9/SUDO_Student_FeatureDistill_V9.ipynb`: Reader → frozen aspect features → reviews-only Student; controls B0/B1/B2.
Chi tiết flow, hyperparameters, stage/checkpoint/cache và kiểm chứng: [GUIDE_V8_V9_EVIDENCE_CLASSIFIER.md](GUIDE_V8_V9_EVIDENCE_CLASSIFIER.md).

Defaults đã điền GPT06/11 Kaggle path, fixed1660High IDs từ run Rationale GPT audit, Qwen3-1.7B,3epochs,LR2e-4,batch/GPU1,accumulation4,NF4,2T4,input2048. Mỗi pair học đủ4Gold labels một lần/epoch, không append Gold. Hai notebook trả logits `[B,4,4]`, dùng nguyên evaluator; không còn sinh evidence ở inference. Vì khác kiến trúc generative V3, cần controls cùng classification head. Default chỉ chạy A0/B0; muốn controls đổi VARIANTS, giữ settings còn lại. Import từng notebook, attach hai datasets rồi Run All; không cần upload resources/manifest riêng.

Revision audit2: source hashes tính từ worker thực chạy, accumulation normalize theo real pairs toàn window, phase memory/runtime tách riêng, controls đối chiếu được qua nhiều sessions. V9 có `READER_TRAIN`/`STUDENT_TRAIN`, `KD_VALIDITY_POLICY="all_selected"` (gồm both-NONE), Reader và Student chọn best validation. `RUN_TEST=True` mặc định, test sau train bằng Student best validation checkpoint; bật/tắt không retrain completed stages đúng key. Chạy `SMOKE["enabled"]=True` trước (31train/8val,1epoch, folder smoke riêng), rồi tắt để train chính. OUTPUT_DIR hậu tố `_audit2` giữ kết quả trước. Objective controls kiểm A1/A2 cùng lambda/tau và B1/B2 cùng beta, data/serialization helpers đã tham gia source hash; chưa kiểm Qwen/NF4/NCCL hai T4 do local không có CUDA. Guide riêng có cách chạy stages/controls và danh sách artifacts cần gửi.

Cập nhật15/11: T4 luôn dùng FP16 + GradScaler; BF16 chỉ dùng khi GPU hỗ trợ native. Reader mặc định `READER_CHECKPOINT_POLICY="best_validation"`, theo validation reviews-only, vẫn train đủ3epochs. Hai Reader controls giữ cùng tổng budget; epoch/updates của checkpoint tốt nhất được ghi riêng và có thể khác nhau. Đổi precision/policy làm đổi training provenance/cache key; dùng session/output mới khi chạy lại, giữ artifacts lịch sử. LR2e-4, warmup0, head và loss hiện tại vẫn giữ nguyên. Đã qua31CPU tests, gồm mô phỏng capability T4/native BF16, chọn best Reader trước epoch cuối nhưng vẫn đủ updates, controls và smoke train/cache/eval; chưa chạy Qwen/NF4 trên GPU thực.

V7/V7.1 Evidence-First đã có runs nên vẫn được giữ. Chỉ xoá hai notebook V5 chưa có run thực tế; kernel tên `student-v5-2210` có metadata V6.1. Không xoá kết quả/Teacher/checkpoint hoặc sửa Legacy.

> Trạng thái 14/11/2026: notebook Student V5 đã được xoá theo yêu cầu; các đoạn mô tả chúng bên dưới chỉ là lịch sử, không phải hướng dẫn chạy hiện tại. Kết quả/checkpoint lịch sử được giữ.

Notebook Student được nhóm theo họ version chính trong `student_v2/`, `student_v3/` (toàn bộ V3, V3.0.0, V3.1, V3.1.0, V3.2, V3.3, V3.4, V3.5), `student_v4/`, `student_v6/` (V6 & V6.1), `student_v7/` (V7 & V7.1), `student_v8/` (V8 & V8.1), `student_v9/` (V9 & V9.1); Legacy ở `student_legacy/`. Teacher ở `teacher/`; tài liệu chung ở thư mục này. Import từng notebook vào Kaggle như trước; không cần upload cả folder.

## Ba notebook audit hiện tại — Qwen8B V4/P6, High-only (13/11/2026)

Đã sửa trực tiếp settings của ba file `.0` hiện có, không tạo version/notebook mới. Teacher là Qwen3-8B V4/P6, cùng contract evidenceV4 với Teacher GPT06/11. Các notebook cha, Legacy và Teacher data giữ nguyên. Ba file `_Qwen_V2` tạo nhầm đã xoá.

Input đã điền sẵn:

```text
/kaggle/input/datasets/nguyentwinhter/teacher-evd-8b-v4-1710/teacher-qwen3-8b-v4-p6-evidence-semantic-2026-10-16-complete.jsonl
```

| Notebook | Quota yêu cầu giữ từ GPT | High thực dùng/epoch | OUTPUT_DIR dưới `/kaggle/working/` |
|---|---:|---:|---|
| `SUDO_Student_Rationale_V3_1_0.ipynb` |1660|**1275High +0Low**|`sudo_student_rationale_v3_1_0_qwen8b_v4_p6_high`|
| `SUDO_Student_LabelFirst_V3_1_0.ipynb` |1200|**1200High +0Low**|`sudo_student_labelfirst_v3_1_0_qwen8b_v4_p6_high`|
| `SUDO_Student_LabelFirst_V3_0_0.ipynb` |fraction0.60 →2213combined|**1275High +0Low**|`sudo_student_labelfirst_v3_0_0_qwen8b_v4_p6_high`|

**Chính sách mới nhất:** `HIGH_PRIORITY_ONLY=True`, `HIGH_PRIORITY_MAX_EVIDENCE_WORDS=14`. Teacher input gốc có1802accepted =1153High+649Low. Theo yêu cầu mới, importer coi thêm122mẫu chỉ bị Low do dài13–14từ/review/aspect là **High** (73mẫu dài13,49mẫu dài14). Phải qua lại validator hiện tại, từng chunk vẫn contiguous trong đúng review và không có lý do Low khác, layout repair hoặc recovered data. Effective pool thành **1275High+527Low**. GPT manual-chat giữ nguyên priority do Teacher audit khai báo. Không sửa JSONL gốc; `raw_priority`/`raw_priority_reasons` giữ riêng với effective priority và reason `promoted_length_only_13_14` trong audit. Chính sách ghi trong metadata là `contiguous_max14_length_only_promotion_v1`.

Student loại toàn bộ effective Low khỏi selection. Thiếu quota thì dùng hết High riêng biệt, không lấy Low và không lặp để bù. `MIN_EVIDENCE_PAIRS=1` vẫn cho phép underfill nếu pool High thực tế ít hơn quota; không có High thì báo lỗi trước training. Hai bản Rationale3.1/LF3.0 dùng đủ1275High; LF3.1 chọn1200High trong pool1275theo seed/quota hiện tại, không tăng quota ngầm. Đây là mở rộng tiêu chuẩn độ dài, không phải chứng nhận chất lượng ngữ nghĩa.

**Cân bằng:** theo yêu cầu lấy hết High khi thiếu quota, hai bản3.1 đặt `EVIDENCE_BALANCE={"max_gap":1.0,"allow_smaller_quota":True}`. Đây là bỏ constraint5%, không phải tuyên bố đã cân bằng. Vẫn ghi phân phối/độ lệch thật và `balance_constraint_enforced=False`; CPU preflight đo gap lớn nhất **21,87điểm %** ở Rationale3.1/1275pairs và **21,59điểm %** ở LF3.1/1200pairs. LF3.0 tiếp tục high-first, không thêm balancing. Các ID Low không học auxiliary có reason `excluded_by_high_priority_only`.

**Giữ nguyên cách học:** Student Qwen3-1.7B,3epochs,LR2e-4,LoRA16/32/dropout0.05,NF4,2×T4,batch/GPU1,accumulation4,seed42,input2048/train2560,full reviews. Loss/label mapping/Gold/preprocessing/evaluator không đổi. Hai bản3.1 đặt `TEACHER_DATA_VERSION=4`; LF3.0 đã được bổ sung dispatcher/validator nativeV4 dùng đúng các helpers của LF3.1, không sửa weighted loss8:1. Các prompts Student được render giống preset GPT tương ứng, cap14từ/review/aspect. Nới High lên14chỉ áp dụng nhóm native length-only đủ điều kiện nêu trên; không nâng nhóm token-grounded noncontiguous hoặc GPT audit Low.

Gold vẫn3320pairs. Rationale3.1 có3320pair records và4595task sequences/epoch; LF3.1 có3320records (1200combined+2120label-only); LF3.0 có3320label-only+1275combined=4595records, actual label-only fraction0.722524 (requested0.60). Manifest/selection/audit ghi số thực tế, không báo đủ quota yêu cầu khi pool thiếu. Examples hash thay đổi khi selection đổi nên không reuse nhầm training cache1153pairs.

**So với preset GPT trước:** GPT06/11 có3312accepted (2842High+470Low), trước đó chọn1660/1200/2213High. Bản Qwen hiện giữ cùng contract và prompt Student theo từng method, nhưng khác Teacher content, priority definition, selected IDs/counts và class distribution; Rationale compute/LF3.0 updates cũng có thể khác do quota. Vì vậy đây là đối chiếu pipeline với nguồn Teacher khác, chưa là control chỉ khác chất lượng Teacher. GPT High dựa trên audit Teacher; Qwen High chủ yếu dựa format/grounding/length, không đồng nghĩa cùng mức semantic quality. Không chọn checkpoint hoặc chỉnh settings bằng test F1.

**Tải kết quả:** sau khi Run All hoàn tất, tải `OUTPUT_DIR/semantic/<strategy>/supervision_audit_bundle.zip` trong tab Output của Kaggle. ZIP chứa events, selection/importer metadata, label/evidence CE trajectories, predictions validation/test và provenance; không chứa checkpoint. Nếu chỉ đổi comparison, dùng `audit_compare_saved(...)`, không Run All.

**Audit revision1.2:** comparison không tham gia training cache key; cuối mỗi epoch chỉ flush events, cuối run tổng hợp đầy đủ một lần. Giữ các fix EOS/selection, validation comparison và paired label/evidence trajectories. Preset GPT đang chạy trên Kaggle không bị thay đổi bởi việc sửa file local.

**Metadata:** `sudo_notebook_version`/`sudo_experiment.version` nhận diện đúng3.1.0hoặc3.0.0; parent notebook và SHA256 được giữ riêng. `preset_defaults` là snapshot settings mặc định trong file, không phải kết quả training. Khi chạy, `provenance.json` ghi settings thực tế, model/version/strategy/seed, Teacher path+SHA256, data hash, quota/minimum và số evidence pairs thực sự được chọn. Manifest/checkpoint metadata có version và audit revision rõ ràng. Audit revision1.2 mô tả observer/report hiện tại; training instrumentation revision1.1 trong cache key được giữ ổn định vì cách quan sát loss không đổi, tránh retrain chỉ vì đổi metadata/hậu xử lý.

**Chạy:** import một notebook, attach `nhphuoc/data-training` và `nguyentwinhter/teacher-evd-8b-v4-1710`, bật Internet/2T4 rồi Run All. Không upload resources hoặc checkpoint. Audit bật sẵn trong cell Settings:

```python
SUPERVISION_AUDIT = {
    "enabled": True,
    "sample_batches": 2,  # Chỉ giới hạn sanity samples; trajectories vẫn ghi toàn bộ train.
    "comparison_predictions_path": None,  # Các trường comparison_* chỉ dùng hậu xử lý, không đổi training key.
    "comparison_split": "validation",  # Dùng validation để quyết định thay đổi tiếp theo.
    "comparison_current_checkpoint": "best",  # best theo validation F1, hoặc số epoch.
    "comparison_baseline_checkpoint": "from_file",  # File chỉ chứa 1 checkpoint; hoặc best/số epoch.
}
```

**Tái sử dụng:** CE unreduced từ training forward hiện tại, generation/predictions, metrics/validation history, selection manifest và aggregate training audit của3.1. Không thêm forward/backward, sinh evidence, semantic audit hoặc train-set inference. V3.0 chưa có aggregate training_audit như3.1; observer mới cung cấp per-record exposure thay vì tạo log cũ giả.

**Thông tin bổ sung:**

- Sequence slot → pair ID/hash → aspect/Gold, priority/source/status, lengths, số token có loss, mask/reason, actual weights/denominators và exposure. Phân biệt không được chọn auxiliary với label record có evidence ở sequence khác. Ba implementation không có partial aspect masks; vẫn học đủ4aspects.
- `importer_metadata.json` ghi đúng candidate sau validation/normalization/dedup, effective priority/reasons, số dòng và hash record nguồn. Metadata này được truyền tới worker, không chọn lại raw JSONL bằng last-record-wins. `teacher_decisions.jsonl` lưu mỗi train ID: accepted/rejected/missing, rejection reasons, effective priority, selected và selection reason. Raw status/priority lưu riêng; không dùng để suy quyết định importer. Nếu thiếu snapshot ở artifacts cũ thì báo unknown, không tự khẳng định rejected.
- Phân biệt sequence task và `pair_auxiliary_selected`. V3.0 label-only có thể vẫn có EOS nhận AUX_TOKEN_WEIGHT theo objective cũ: token đó được giữ trong loss/counts nhưng không làm pair có evidence. Chỉ target có marker evidence/task evidence thực sự mới là auxiliary selection.
- Giữ ID gốc qua shuffle/worker, không suy ID chỉ từ review text: corpus có3nhóm review-pair text trùng nhưng Gold khác. V3.1 dùng ordered IDs sẵn có; V3.0 shuffle các cặp `(ID, example)` bằng đúng RNG/seed/lượt shuffle cũ rồi tách metadata, không đổi thứ tự examples hoặc tiêu thụ thêm RNG draws.
- Full-target offsets tách label/content/format/NONE. Token qua ranh giới vào `boundary`; EOS/markers/separators có `__shared__`, không gán tùy ý cho một aspect. Decoded span samples và vài real-batch sanity checks xác nhận counts/masks/context. Không dump toàn bộ token tensors.
- `events_rank*.jsonl`: epoch, optimizer-step trước update, microbatch/rank/slot, sums/counts, denominators và objective contribution. `trajectories.jsonl`: cùng pair/aspect/task qua các epoch. `group_trajectories.json`: aspect×Gold, length/presence, auxiliary/no-aux, High/Low, nguồn/status, review length/shortening; kèm Gold distribution, counts và IDs. Chỉ aggregate sums/counts, không cộng group means.
- Nhóm `pair_auxiliary` với `task=label` đối chiếu trực tiếp Gold-label CE của pairs được/chưa được chọn evidence; `aspect_gold_pair_auxiliary` điều kiện thêm aspect/Gold. Nhóm sequence auxiliary vẫn giữ riêng, không gộp label task vào evidence task.
- `paired_trajectories.jsonl` nối label/auxiliary CE theo cùng train ID/aspect: first/last epoch, delta CE, selected flag, token sums/counts và exposure. `learning_changes.json`/`SUMMARY.md` thống kê cả hai giảm, aux giảm nhưng label đứng yên/tăng, hoặc cả hai ít đổi. Chỉ tổng hợp dữ liệu đã log, không thêm model calls; các nhóm là mô tả teacher-forced fit, không causal attribution. Shared/EOS/boundary tokens vẫn ở detailed events, không chia tùy ý vào aspect.
- `learning_changes.json`: examples giảm CE nhiều/ít/tăng, không đơn điệu và CE thấp từ đầu. Ngưỡng mô tả0.01/0.1 được ghi rõ, không phải nhãn chất lượng ngữ nghĩa.
- `predictions_validation_*.jsonl`/`predictions_test_best.jsonl`: IDs, Gold/prediction, raw response trước lấy dòng labels, parse failure/evaluator handling, generation length/cap. Có confusion và preference↔SAME/MISSING↔non-MISSING; F1/support lấy evaluator gốc. Cap full response không đồng nghĩa labels bị cắt nếu đã có đủ labels trước evidence tail.

Nếu đối chiếu run cũ, ưu tiên file **validation** có full predictions/sample_hashes hoặc `predictions_validation_2.jsonl` từ bundle khác. JSON metrics hoặc vài samples không đủ để join. Giữ `comparison_split="validation"`; current chọn `"best"` theo validation history hoặc số epoch. Baseline `"from_file"` dùng file explicit chỉ chứa1checkpoint; khi đưa folder phải chọn `"best"`/số epoch. Không gộp predictions nhiều epochs hoặc tự chọn best bằng test F1. Legacy JSON được map theo đúng `prepared['val']` hoặc `prepared['test']` của split đã chọn; không join theo vị trí.

Join hash+aspect, kiểm Gold; ghi scopes/checkpoints, số both-correct/both-wrong/fixed/regressed và IDs thay đổi. Không có records/hash overlap hoặc checkpoint không tồn tại thì báo **ValueError**, không báo joined với0matches. Finalize vẫn lưu bundle cùng `comparison.json` có status error trước khi báo lỗi, nên không mất kết quả training. Partial overlap được ghi rõ partial status, matched fraction và missing IDs. Config không có trong artifact sẽ là unknown; không tự gọi đây là matched control. Test comparison vẫn hỗ trợ khi chọn split test, nhưng dùng test để báo cáo cuối cùng, không chọn cấu hình.

**Chỉ so sánh artifacts đã có:** trong session còn definitions, sửa `comparison_*` rồi chạy riêng đoạn dưới, không Run All. Nếu đổi sang run khác, thay `current_path` tới folder run hoặc `supervision_audit/` đã giải nén. Đặt `output_dir` dưới `/kaggle/working/` khi artifacts nằm trong input chỉ đọc.

```python
audit_compare_saved(
    current_path=Path(OUTPUT_DIR) / "semantic" / AUDIT_STRATEGY / "supervision_audit",
    output_dir=Path(OUTPUT_DIR) / "comparison_only",
)
```

Hàm này chỉ đọc predictions/manifest, ghi `comparison.json` và `comparison_changes.jsonl`: không train, inference, đọc events hoặc nén lại bundle. Hai phía ở định dạng audit JSONL không cần nạp lại dataset/model; legacy JSON vẫn cần `prepared` của đúng split để lấy Gold như trước. Cấu hình comparison được lưu riêng trong report, không đưa vào key training. Cuối mỗi notebook có cell mẫu được comment sẵn.

Với bundle đã lưu của Rationale3.1, gọi riêng `audit_summarize(folder)` để tái tạo nhóm pair selection và paired trajectories từ catalog/events; không cần forward mới. Metadata importer chưa từng lưu ở bundle cũ không thể khôi phục chính xác chỉ từ raw status trong catalog; không tự sửa bằng last-record-wins. `audit_finalize()` dùng khi cần tổng hợp đầy đủ và tạo lại bundle, không dùng cho việc chỉ đổi comparison.

**Artifacts gửi lại — một file mỗi run:**

```text
OUTPUT_DIR/semantic/rationale/supervision_audit_bundle.zip
OUTPUT_DIR/semantic/label_first/supervision_audit_bundle.zip
```

Bundle chứa catalog/provenance/importer metadata/Teacher decisions, rank events, trajectories/groups/paired trajectories, learning changes, vài alignment/batch checks, predictions/confusion, `SUMMARY.md`, comparison và manifest/metrics/training-audit có sẵn. Không nén checkpoint. Trong training có thể đọc artifacts đang ghi ở folder `supervision_audit/`.

**Chi phí và giới hạn:** buffer scalar tensors nhỏ theo logging interval/epoch, không giữ graphs/logits/hidden states. Cuối mỗi epoch chỉ flush events; loss/metrics từng epoch của notebook cha vẫn giữ. Toàn bộ trajectories/groups/paired trajectories được tổng hợp một lần ở finalize sau test, đọc event files theo từng dòng, không đọc lại lịch sử sau mỗi epoch. Events vẫn có trên đĩa nếu run bị ngắt; có thể gọi `audit_summarize(folder)` thủ công. Audit thêm CPU/I/O và GPU reductions; chưa benchmark overhead Kaggle. CE là teacher-forced trên train tại model state đang thay đổi, không phải held-out/free-generation accuracy. Rationale evidence không nhận Gold-label prefix; Label-First evidence nhận Gold prefix. Loss contribution không phải gradient share/F1 attribution. Không join Teacher train attributes sang val/test, không sinh Teacher data val/test hoặc sửa Gold/evidence.

**Kiểm tra:** **21 regression/smoke tests PASS** cho QwenV4/default paths, High-only không backfill Low/lặp slots, nâng High chỉ nhóm native13–14từ length-only, giữ Low khi có lỗi khác và giữ GPT declared priority. Prompt Student khớp GPT; đổi comparison không retrain; loss/gradient on-off trùng trên batch CPU cả ba nhánh; tokenizer offsets và standalone worker compile; preprocessing/evaluator giữ nguyên; smoke DDP2rank CPU. CPU preflight thật: cả ba nhận1802Qwen candidates =1275effectiveHigh+527Low, nâng đúng122mẫu và chọn1275/1200/1275High,0Low. SHA256 Teacher gốc không đổi. Chưa full training/CUDA/NF4 hai T4. Source nhúng ở `../resources/supervision_audit.py`, builder `../resources/build_audit_notebooks.py` chỉ tạo ba notebook audit.

## Ba run GPT 06/11 sẵn import — 08/11/2026

Đã điền settings trực tiếp cho ba notebook: attach `nhphuoc/data-training` và `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`, bật **2×T4 + Internet**, rồi Run All từ đầu. Không cần checkpoint hoặc upload resources. Teacher file chung: `/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl`.

| Notebook | Preset | OUTPUT_DIR dưới `/kaggle/working/` |
|---|---|---|
| `SUDO_Student_Rationale_V6_1.ipynb` | fraction0.65; balanced gap0.05/quota cố định; curriculum0.6; evidence bridge512×0.1 | `rat_v61_gpt0611_s17_f65_b512_s01` |
| `SUDO_Student_Rationale_V3_1.ipynb` | K1660; evidence weight1; balanced gap0.05/quota cố định | `rat_v31_gpt0611_s17_k1660_w1` |
| `SUDO_Student_LabelFirst_V3_1.ipynb` | K900; evidence weight1; balanced gap0.05/quota cố định | `lf_v31_gpt0611_s17_k900_w1` |

Chung: Qwen3-1.7B,3epochs,LR2e-4,batch/GPU1,accumulation4,NF4,seed42,LoRA16/32/dropout0.05,input2048/train2560. Chỉ sửa settings, giữ prompts/loss/preprocessing/evaluation. Các mục preset phía dưới là lịch sử. Run GPT06/11 RationaleV3.1 K900 đã hoàn tất3epochs: bestval0.6941, testmacroF1 **0.6827**; K1660 là run mới, chưa có F1. Static compile/cell capture PASS cho ba presets; chưa chạy GPU training.

## Rationale V3.1 — preset GPT 06/11, cập nhật 07/11/2026

Import **`SUDO_Student_Rationale_V3_1.ipynb`**, bật **2×T4 + Internet**, attach `nhphuoc/data-training` và `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`, rồi Run All từ đầu. Settings đã điền đúng `TEACHER_FULL_PATH` do người dùng cung cấp, không cần checkpoint hoặc upload resources. Output mới: `/kaggle/working/rat_v31_gpt0611_s17_k900_w1`.

Preset: Qwen3-1.7B, NF4, seed42, **900 evidence pairs, evidence weight1.0, 3epochs, LR2e-4**, batch/GPU1, accumulation4, LoRA r16/alpha32/dropout0.05 trên đủ7projection targets; input2048/tổng2560, giữ review đầy đủ. Cân bằng từng aspect/label với gap0.05, ưu tiên High, `allow_smaller_quota=False` để không âm thầm đổi quota. Giữ đủ3.320 Gold pair records/epoch, 900pairs có thêm evidence task riêng, 415updates/epoch; quota được chọn trong code, không sửa Teacher data.

Đây là preset có **validation macro-class F1 cao nhất trong các run Rationale V3.1/Student1.7B hiện có**: run GPT01/11 K900/weight1 đạt val0.6953 và test0.6930; K1660/weight1 đạt val0.6833 và test0.6846. Dùng lại cấu hình đã có bằng chứng thay vì tăng coverage/loss chưa kiểm chứng. K900 trên GPT06/11 sau đó đạt testmacroF1 0.6827; không coi preset này là bảo đảm F1 tối ưu trên dữ liệu mới. Chỉ thay settings của notebook này; prompts, loss, loader, metrics và các notebook khác giữ nguyên.

CPU preflight theo đúng settings mới đã PASS: loader nhận3.312candidates, chọn **900High/0Low**, chênh phân phối lớn nhất2,50điểm %, đủ3.320Gold pair records và4.220task sequences/epoch, tổng1.245updates/3epochs. TokenizerQwen1.7B local: label input max1287, selected evidence input max1023, target evidence max188; tổng train max1301, vừa caps2048/2560. Validation/test label input max1218/954. Cell capture và standalone worker với torchrun2ranks compile PASS; không sửa JSONL, không cài dependencies hoặc chạy GPU training khi kiểm tra local.

## V6.1 chọn evidence cân bằng nhãn — 07/11/2026

Đã cập nhật **cả** `SUDO_Student_Rationale_V6_1.ipynb` và `SUDO_Student_LabelFirst_V6_1.ipynb`. Giữ preprocessing, Gold, prompts, loss, bridge, curriculum, DDP hai GPU và hyperparameters training hiện tại. Chỉ thay cách chọn các source pairs có auxiliary evidence; không sửa Teacher data hoặc đổi nhãn theo Phase 2.

Cell settings có thêm/cập nhật:

```python
TEACHER_PRIORITY_POLICY = "balanced_high_preference_v1"
EVIDENCE_BALANCE = {"max_gap": 0.05, "allow_smaller_quota": False}
```

- Quota vẫn do `LABEL_FRACTION` quyết định: `K = round(N * (1-f) / f)`, với `N` là số Gold pairs. Không thêm knob `EVIDENCE_PAIRS` vào V6.1. Giữ mặc định Rationale `f=0.60`, Label-First `f=0.65`.
- Reuse thuật toán selection của V3.1: cân bằng **16 marginal distributions** (4 aspects × R1/R2/SAME/MISSING) giữa nhóm source pairs có evidence và nhóm không có evidence. `max_gap=0.05` nghĩa là chênh tối đa **5 điểm %**, không ép bốn nhãn đều 25%. Chỉ dùng nhãn của split train.
- Ưu tiên số mẫu High tối đa trong constraint cân bằng; seed dùng cho tie-break. Có thể chọn Low khi High còn nhưng không thỏa balance. SciPy/solver version và selected IDs được ghi trong audit; không cam kết cùng IDs qua các phiên bản solver khác nhau.
- Mặc định `allow_smaller_quota=False`: thiếu unique candidates hoặc không có subset phù hợp thì báo lỗi **trước khi load model weights**, không tự giảm quota và không lặp auxiliary pairs. Nếu chủ động đặt `True`, có thể giảm quota; log ghi quota thực tế và `actual_label_fraction` mới.
- `teacher_priority_selection.json` và `enhancement_manifest.json` lưu bảng phân phối từng aspect/label trước/sau, available/selected High-Low, selected IDs/hash và balance settings. Training fingerprint/control manifest phản ánh selection mới, không tự reuse adapter theo fingerprint trước thay đổi.
- Bridge/replay giữ cách chọn subset ngẫu nhiên có seed từ **auxiliary pool đã cân bằng**, cùng ID eligibility và budget giữa hai arms. Không áp thêm constraint cân bằng riêng cho 512 bridge pairs. Toàn bộ Gold pairs vẫn được học; curriculum chỉ sắp xếp lại thứ tự các auxiliary examples đã chọn.

Kiểm tra CPU trên [Teacher GPT 06/11](https://www.kaggle.com/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126), seed42, SciPy1.15.2, quota giữ nguyên:

| V6.1 | LABEL_FRACTION | Auxiliary unique pairs | High / Low | Lệch lớn nhất trước → sau |
|---|---:|---:|---:|---:|
| Rationale | 0.60 | 2.213 | 2.213 / 0 | 5,90 → 3,32 điểm % |
| Label-First | 0.65 | 1.788 | 1.788 / 0 | 6,34 → 2,35 điểm % |

Cả hai giữ đủ **3.320 Gold examples** và **512 bridge examples** theo settings hiện tại. Dataset GPT chỉ đọc, không chỉnh evidence/Gold. Upload một notebook standalone, attach dataset gốc và file Teacher đã gộp; đặt `TEACHER_FULL_PATH` theo đường dẫn Kaggle sau khi upload. Các defaults Teacher path vẫn là GPT01/11 cho tới khi có path Kaggle của bộ 06/11.

**Kiểm tra:** 6 regression tests CPU cho cân bằng, ưu tiên High trong constraint, seed, quota fail/reduction, không lặp pairs, giữ Gold, matched bridge/replay, generator V4–V6.1 và standalone workers, kèm smoke test dữ liệu GPT thật. Thêm 8 kiểm tra loss/gradient, label spans, schema/priority và compile worker hiện có đều PASS: **14/14 tests**. Không full training; chưa có F1 mới. V3/V3.1/V4/V5/V6 và Teacher/Legacy notebooks không đổi.

## Review Student V3–V6.1 — 06/11/2026

Đã kiểm tra 12 notebook Rationale/Label-First của V3, V3.1, V4, V5, V6 và V6.1. Không sửa Teacher, Legacy, settings, prompts, preprocessing, label mapping hay evaluation/MISSING.

- **V3 custom loss:** hai Trainer Rationale/Label-First đặt `model_accepts_loss_kwargs=False` vì loss đã là mean theo example và không dùng `num_items_in_batch`. Điều này để Transformers chuẩn hoá đúng khi gradient accumulation; không đổi công thức loss. Cache training có revision mới để không tự dùng adapter từ code trước sửa. Cách xử lý theo [Trainer 4.56.2](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/trainer.py).
- **ChatGPT format trước đây:** V4/V5/V6 nhận manual-chat completion thay cho provider EOS, như các nhánh V3/V3.1/V6.1 đang có. Không bịa `finish_reason=eos`; giữ các validator của format đó.
- **Giữ schema Teacher cũ:** export vẫn dùng `reviewText_1/reviewText_2`, `sample_hash`, `gold`, `rationale`, `quality_priority` và các trường manual-chat completion quen thuộc. Đã gỡ nhánh loader/schema hai-phase thêm nhầm trước đó. Phase 2 chỉ audit ở phía Teacher; Student không đọc trạng thái PASS/NEEDS_RETRY/UNRESOLVED hoặc `gold_check`, không thêm task/loss mới.
- **Priority:** script export xác định High iff cả tám phía review/aspect PASS. Export ghi metadata `priority_policy=teacher_declared_v1`; Student dùng High/Low đã khai báo, không audit lại hay tự phân loại theo source-order. Chi tiết audit được lưu riêng. Snapshot 06/11 dùng high-first ở V3/V4/V6.1; V3.1 ưu tiên High trong constraint cân bằng. Từ 07/11, V6.1 cũng dùng cân bằng như mục phía trên.
- **Presence:** metadata `evidence_presence_policy=independent_reviews_v1` mô tả prompt mới lấy evidence độc lập từng phía. Chỉ với các manual-chat records có metadata này, validator không ép NONE theo Gold; vẫn kiểm ID/hash, Gold gốc, format, word grounding và độ dài. Records trước đây không có metadata giữ Gold/NONE gate như cũ. Không sửa evidence hoặc Gold để làm hợp lệ.
- File upload cho Student: `../chatgpt_teacher_enhanced_2026-11-05/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl`. Đặt `TEACHER_FULL_PATH` tới file sau khi attach Kaggle Dataset; V3.1 giữ `TEACHER_DATA_VERSION=4`. Không upload file `*-audit.jsonl` làm Teacher input. Notebook vẫn standalone, không cần thêm resources; các paths/hyperparameters mặc định được giữ nguyên.
- Snapshot hiện đã đủ **67/67 batch ở cả hai phase**. File export có 3.320 mẫu, **2.849 High + 471 Low**; **3.312 auxiliary candidates = 2.842 High + 470 Low** qua hard validation. Tám mẫu còn lại vẫn giữ evidence/Gold gốc, có `quality_status=review` do 4 chunk rỗng và 4 word-grounding failures; không dùng làm auxiliary nhưng các pair vẫn học Gold. `quality_status=accepted` chỉ xác nhận kiểm tra format/grounding, không bảo đảm ngữ nghĩa. File `*-audit.jsonl` lưu kết quả recheck; manifest lưu provenance/checksums và rule High/Low.
- Train vẫn DDP khi `NUM_GPUS=2`; val/test dùng reviews-only và dự đoán đủ bốn nhãn. V5/V6 Student dùng Token Cleaning vẫn cần reference adapter theo thiết kế; V6.1 không cần checkpoint V5.

Kiểm tra CPU/static: **9 regression tests PASS** trong `distillation/tests/test_student_review.py`, kiểm schema cũ, export/audit tách biệt, High/Low do Teacher khai báo, opt-in independent presence và giữ legacy Gold/NONE gate, ID/hash/Gold, loss/gradient/padding V3.1 và offsets của 6 Label-First bằng tokenizer Qwen local. Compile đủ 12 standalone workers và giữ đường chạy torchrun 2 ranks; generator build 8 notebook V4–V6.1 trong memory. Không full training hoặc xác nhận CUDA/NF4 hai T4 trên máy local; không suy ra F1 sau sửa. Với V3, bản sửa chuẩn hoá gradient không phải tái lập bit-for-bit run dùng code trước sửa.

## Gemini API Teacher — 31/10/2026

Xem `../GUIDE_GEMINI_TEACHER_API.md`. Script `../../tools/generate_gemini_teacher.py` sinh gold+evidence+semantic bằng API, một request/pair, mặc định pilot50pairs; promptcap12vàhai few-shot. Keyđặt ởfilelocal `.env.gemini` đãignore; xác nhận Free tier trước khi chạy.

Theo yêu cầu mới, **không kiểm/lọc output hoặc retry nội dung**. Script lưu `raw_responses.jsonl`, `teacher_generated.jsonl`, `summary.json`; STOP/MAX_TOKENS chỉ là metadata. Có resume và quota-stop, không accepted/rejected/high/low. Filegenerated chưa phải contract acceptedcủaStudent; không sửa các notebookStudent để coi output chưa kiểm là hợp lệ. Chưa gọi APIthật.

## Hai lượt tăng evidence coverage — chỉ dùng output inference, 29/10/2026

**Ràng buộc của người dùng:** không dùng Teacher data có evidence được sửa tay, repaired/recovered theo cách thay nội dung. Các lượt mới chỉ dùng output inference có provenance. Cho phép merge/dedup các shards hoặc resumed runs tương thích; không viết lại evidence để làm hợp lệ. Các chỉ dẫn recovered/revalidated ở phần lịch sử phía dưới không được dùng làm mặc định cho run mới.

**Dọn dữ liệu ngày 30/10/2026:** đã xoá các export recovered, expanded, priority-mix và hai export 14B V2 chứa records phục hồi. Chỉ dùng output inference; merge/dedup tương thích và chọn quota trong Student vẫn được phép. Các số liệu trên corpus đã xoá chỉ còn ý nghĩa lịch sử, không phải hướng dẫn upload lại. Giữ kết quả Student, checkpoint và provenance lịch sử.

Teacher dùng chung là Qwen3-8B V4/P6 sinh từ run `nguyentwinhter/teacher-v4`, không phải V3 converted:

```python
TEACHER_FULL_PATH = "/kaggle/input/datasets/nguyentwinhter/teacher-evd-8b-v4-1710/teacher-qwen3-8b-v4-p6-evidence-semantic-2026-10-16-complete.jsonl"
```

File local: `../../results/teacher/teacher-qwen3-8b-v4-p6-evidence-semantic-2026-10-16-complete.jsonl`; SHA256 `2f30434980a40a2abe6b2696fa8247d9a6dd6cb383b09054347f27cdb88263e1`. Merge report ghi nguồn partial và continuation từ2956; 1.802accepted =1.153high+649low. Đối chiếu parsed evidence với từng record raw_output:1.786khớp nguyên trường,16chỉ khác khoảng trắng quanh dấu`;`,0thay đổi nội dung. Không sửa JSONL khi kiểm tra này. High/low là validator status, chưa bảo đảm đúng hoặc đủ ngữ nghĩa.

| Run | Notebook | Settings | Coverage / budget |
|---|---|---|---|
| V3.1 Rationale | `SUDO_Student_Rationale_V3_1.ipynb` | `TEACHER_DATA_VERSION=4`, `EVIDENCE_PAIRS=1328`, `EVIDENCE_LOSS_WEIGHT=1.0`, balance `{"max_gap":0.05,"allow_smaller_quota":False}` |40%Gold pairs cóevidence;3.320pair records;1.245updates/3epochs. CPU selector:1.078high+250low, không phải toànhigh. |
| V6.1 Rationale | `SUDO_Student_Rationale_V6_1.ipynb` | `LABEL_FRACTION=0.65`, bridge `{"mode":"evidence","pairs":512,"task_scale":0.1}`,curriculumon0.6,swap0 |1.788evidence pairs=53,86%Gold pairs;35%evidence-only trướcbridge.5.620records→5.624paddedslots/epoch;2.109updates/3epochs. Dự kiến1.153high+635low,khôngrepeat. |

Giữ StudentQwen3-1.7B, NF4,2×T4,3epochs,seed42,LR2e-4,batch/GPU1,accum4,LoRAr16/alpha32/dropout0.05,7projectiontargets,weight decay0.01,gradientcheckpointing,input2048/total2560 vàreviewđầyđủ. Evalbatch1/generation40/loss128/print2. Freshbase,khôngcần Studentcheckpoint hoặc Teacher mới.

V6.1 giữ bridge512×0.1 để tham chiếu run cùngP6 `361206648`; chỉ đổi fraction từ0.7→0.65. BridgeIDs có thể đổi do auxiliary pool mở rộng. Compute và low-priority share tăng; không khẳng định giữ nguyên chất lượng chỉ vì số samples tăng. RationaleV3.1 giữ balanced selection; runtime solver có thể chọn IDs khác nên kiểm manifest.

Cell1 đầy đủ ở HTML `SUDO_V2_TRAINING_PLAN.html`, section **Kế hoạch tăng evidence coverage ·29/10/2026**. Outputs: `rat_v31_s17_t8p6_k1328_w10`, `rat_v61_s17_t8p6_f65_b512_s01`. Chưa sửa source/defaults notebooks hoặc bật utility selection. RationaleV3.1K1200/P6 là đối chiếu tùy chọn vớiV7.1K1200, không phải thiếu Teacher data.

Gom tài liệu ngày 16/10/2026; cập nhật V7/V7.1 ngày26/10/2026.

## Dependencies V3.1 trên Kaggle (28/10/2026)

**Fix Save Version ngày 30/10/2026:** hai notebook V3.1 không còn dừng chỉ vì Kaggle đã import NumPy. Cell lưu phiên bản các package đã nạp trước pip rồi đối chiếu với phiên bản sau cài và `__version__` trong RAM. Package không đổi thì chạy tiếp; package đã nạp thực sự đổi hoặc RAM còn phiên bản cũ thì mới yêu cầu restart. Không tự reload/unload NumPy hoặc thư viện native. Upload bản notebook đã sửa lên Kaggle, giữ cell1 của run rồi chọn **Save Version → Save & Run All**; trường hợp log chỉ có NumPy đã nạp nhưng không thay phiên bản sẽ không bị chặn nữa. Các worker DDP được tạo từ cell setup đã sửa.

Hai notebook Rationale/Label-First V3.1 giữ Transformers4.56.2 và Accelerate1.10.1 để tương thích implementation đã chạy. SciPy đổi từ `==1.13.1` sang `>=1.15,<2`: giữ bản Kaggle1.16.3 nếu đã có, hỗ trợ Python3.13 và MILP. Cài cả training stack trong một lượt pip; nếu training dependencies đã được import trước khi thay phiên bản thì cell yêu cầu restart kernel, sau đó Run All từ đầu. Không sửa loss, sampling, preprocessing hoặc evaluation. Solver version vẫn được ghi trong audit; SciPy khác phiên bản có thể chọn tập evidence khác khi có nghiệm đồng hạng, nên đối chiếu selected IDs khi so sánh run.

Pip có thể vẫn báo Gradio/Diffusers cần Hub1.x trong khi Transformers4.56.2 cần Hub<1. Đây là xung đột với gói có sẵn không dùng trong SUDO; không nâng Hub riêng lên1.x hoặc gỡ gói toàn môi trường. Cảnh báo Pillow cũng thuộc Gradio. Cảnh báo torchao thiếu Triton tự nó không xác nhận training bị lỗi; traceback khi load/generate/backward mới cần chẩn đoán riêng. Nếu pip trả lỗi exit code, import thất bại hoặc quantized forward/backward thất bại thì không tiếp tục training. Chưa xác nhận CUDA/Triton của session người dùng từ log này.

## Evidence-First V7 và V7.1 — hai nhánh kế thừa (26/10/2026)

**V7 kế thừa V3; V7.1 kế thừa V3.1.** Cả hai đảo output thành evidence trước, đủ bốn labels sau. Không thêm task Rationale/bridge mới ngoài hai contracts label-only và evidence-first đã mô tả.

| | V7 ← Label-First V3 | V7.1 ← Label-First V3.1 |
|---|---|---|
| Notebook | `SUDO_Student_EvidenceFirst_V7.ipynb` | `SUDO_Student_EvidenceFirst_V7_1.ipynb` |
| Pool train | Toàn bộ Gold label-only + append combined examples | Một record cho mỗi Gold pair; selected record dùng combined target |
| Knob số lượng | `LABEL_ONLY_FRACTION=0.70` | `EVIDENCE_PAIRS=900` |
| Teacher selection | High trước low, seed42; repeat chỉ sau khi hết unique IDs, giống V3 | Balanced theo16aspect/label marginals; high ưu tiên trong constraint |
| Loss | Weighted token mean/example, `LABEL_TOKEN_WEIGHT=8.0`, `AUX_TOKEN_WEIGHT=1.0` | Mean label CE + `EVIDENCE_LOSS_WEIGHT=1.0` × mean evidence CE, mean theo pair |
| Default examples/epoch | 3.320label-only +1.423combined =4.743 | 900combined +2.420label-only =3.320 |
| Selected Teacher P6 | 1.153high +270low | 857high +43low, balance max_gap0.05 |
| DDP padding/epoch | 1extra slot →4.744; chỉ phục vụ batch/sharding | 0; mỗi Gold row đúng một lần |
| Updates/epoch;3epochs | 593;1.779 | 415;1.245 |
| OUTPUT_DIR | `/kaggle/working/sudo_student_evidence_first_v7` | `/kaggle/working/sudo_student_evidence_first_v7_1` |
| Checkpoint name | `Qwen3-1.7B_sem_v7_ef_e3_YYMMDD-HHMMSSZ` | `Qwen3-1.7B_sem_v71_ef_e3_YYMMDD-HHMMSSZ` |

V7 đổi output order và prompt contracts để evidence-first, còn pool/selection/token-weighted objective theo nhánh V3; không gọi là reproduce V3 bit-for-bit. V7.1 là bản fixed-pair trước đó đã được đặt lại version đúng, **không phải** phiên bản thêm cả direct-label task và combined task trên cùng selected pair.

Upload **một notebook** muốn chạy lên Kaggle, bật **2×T4 + Internet**, attach dataset gốc và Teacher JSONL có sẵn. Không cần checkpoint Student hoặc sinh Teacher mới. Teacher data version độc lập với Student version. Path chung đã điền trong settings:

```text
/kaggle/input/datasets/nguyentwinhter/teacher-evd-8b-v4-1710/teacher-qwen3-8b-v4-p6-evidence-semantic-2026-10-16-complete.jsonl
```

Defaults chung: Qwen3-1.7B (đổi được0.6B), semantic, NF4, seed42,3epochs, LR2e-4, batch/GPU1, accumulation4, input2048, tổng train2560, generation384. Settings ở đầu, system prompts ngay sau. Native TeacherV3 dùng được khi đặt `TEACHER_DATA_VERSION=3`, word cap12 và path đúng; V4/P6 giữ version4/max14.

```text
Label-only target: four Gold labels
Combined target:   four Teacher evidence lines → <LABELS> → four Gold labels
Val/test:          reviews → Student-generated evidence → <LABELS> → four predicted labels
```

V7 giữ direct-label supervision cho mọi pair, kể cả pair được append combined. V7.1 giữ một target/pair: selected học labels trong Teacher-evidence context, còn non-selected học labels bằng prompt label-only riêng. Cả hai giữ đủ3.320unique Gold source rows. Fraction0.7 là tỷ lệ examples, không phải token/loss/gradient fraction; λ của V7.1 là hệ số section loss, không đổi qua fraction một cách trực tiếp.

Evidence + marker nhận auxiliary loss; final labels + EOS nhận label loss, prompt/padding masked. Full-target offsets xác định token spans; in decoded masks trước train. **V7.1 λ=0 vẫn cho labels nhìn Teacher evidence prefix khi train, nên không phải no-Teacher control.** V7 không có knob λ; chỉnh token weights đúng nhánh nếu cần. Không đổi loss giữa hai version rồi xem là chỉ thay record count.

**Val/test giống nhau:** chỉ reviews, không Gold/Teacher evidence trong input. Student sinh liên tục một response; parser lấy đủ bốn labels sau marker, thiếu/không đủ là invalid, không fallback label-only. Chấm evaluator ba lớp/MISSING hiện tại; evidence content không đưa vào F1. Generation384 thay40 vì nhãn nằm cuối. Preflight báo lỗi khi input/target vượt cap, không truncate.

**Log/output chung:** full prompts/targets và section masks trước train; mỗi epoch có train losses, exposure/token/update audit, validation overall/per-aspect P/R/F1/accuracy, random full response + prompt, thời gian và GPU memory. CE sau inference là **reviews-only label-task diagnostic**, không phải full-response evidence-first CE. Log thêm final-label validity, evidence-layout validity, output token lengths và generation-cap count; không chạy Teacher/model audit.

Sau train test best validation adapter. Kết quả ở `OUTPUT_DIR/semantic/evidence_first/`, gồm metrics/report, `test_predictions.json` có extracted `predictions` và full `raw_generations`, cùng best `adapter/`. Mỗi epoch lưu checkpoint ở `OUTPUT_DIR/checkpoints/`; metadata ghi parent implementation, version, settings và Teacher identity.

**Đã kiểm tra CPU/static:**16tests PASS,1test SKIP vì Accelerate chưa có local (không cài thêm dependency chỉ để test). Standalone workers và seed của21notebooks; loss, parser, sampling, DDP-padding audit và preflight Qwen tokenizer/Teacher8B P6 thật. Train input max1305, val1432, test1168; target max185, total train max1451, vừa caps2048/2560/generation384. Chưa GPU training/F1. Số examples/updates giữa hai bản khác nhau có chủ đích; không quy chênh lệch F1 tương lai chỉ cho một yếu tố.

### Chạy tiếp sau sửa reporter V7 — 27/10/2026

Đã sửa `update_reports()` của **V7**: đọc `label_token_weight` và `aux_token_weight` từ preflight, thay key `loss_weight` không tồn tại. V7.1 vẫn dùng `loss_weight` cho hệ số section loss của chính nhánh đó. Regression test chạy reporter thật với preflight được tạo bởi code notebook: tái hiện KeyError trước sửa, PASS sau sửa.

1. Attach dataset SUDO và **Teacher8B V4/P6 có sẵn**, theo path Kaggle ở trên. Không cần sinh Teacher mới hoặc attach checkpoint Student.
2. Chạy `SUDO_Student_EvidenceFirst_V7.ipynb` trước, Student1.7B,3epochs. Upload bản đã sửa, bật **2×T4 + Internet**, restart session rồi Run All từ cell settings.
3. Chạy `SUDO_Student_EvidenceFirst_V7_1.ipynb` sau, cùng Student/data/seed/epochs; khởi tạo từ base, **không tiếp tục checkpoint V7**.

| Hyperparameter cell1 | V7 | V7.1 |
|---|---|---|
| `STUDENT_VERSION` | `"7"` | `"7.1"` |
| `STUDENT_MODEL` | `"Qwen/Qwen3-1.7B"` | giống V7 |
| `TRAIN["epochs"]` | `{"evidence_first": 3}` | giống V7 |
| Số lượng evidence | `LABEL_ONLY_FRACTION=0.70` →1.423combined append | `EVIDENCE_PAIRS=900`; balance gap0.05, allow_smaller_quota=True |
| Loss | `LABEL_TOKEN_WEIGHT=8.0`, `AUX_TOKEN_WEIGHT=1.0` | `EVIDENCE_LOSS_WEIGHT=1.0` |
| Priority | `high_then_low_v1` | `balanced_high_preference_v1` |
| `OUTPUT_DIR` | `/kaggle/working/sudo_student_evidence_first_v7` | `/kaggle/working/sudo_student_evidence_first_v7_1` |

Giữ defaults chung: `NUM_GPUS=2`, `QUANT_4BIT=True`, LR2e-4, batch/GPU1, gradient accumulation4, LoRA r16/alpha32/dropout0.05 và đủ7projection targets, weight decay0.01, gradient checkpointing bật, logging20steps, seed42. Caps input2048/tổng train2560; review đầy đủ. `EVAL` batch1, generation384, diagnostic loss128samples, print2samples. Toàn bộ train/val/test, semantic, gold/evidence, Teacher data version4, word caps high12/max14; dependencies tự cài khi cần.

**Toàn bộ cell1 của từng run đã được copy nguyên từ notebook vào hai box đầu của [HTML kế hoạch](../experiments/training/training_plan/SUDO_V2_TRAINING_PLAN.html)**; mở mũi tên và dùng **Copy cell1**. Không dùng cell V7 cho V7.1 vì sampling/loss knobs khác nhau. Chưa cần đổi model0.6B, quét hyperparameters hoặc chạy các nhánh V5/V6 để bắt đầu hai lượt này.

HTML và state JSON đã tick15artifact V3.1/V4/V6.1 hoàn tất cùng Teacher8B P6; giữ các lượt V2/V3 đã tick. Hai run V7/V7.1 để chưa hoàn tất, vì chưa có artifact GPU training. Run kernel mang tên `student-v5-2210` được tính đúng là V6.1 theo metadata; V5 thật chưa được tick.

## Seed và cân bằng evidence — cập nhật 20/10/2026

**Seed:** 21 notebook Teacher/Student đang duy trì (không Legacy/output) dùng `SEED=42` cho Python, NumPy, Torch CPU, CUDA từng GPU/toàn GPU; TrainingArguments nhận cả `seed` và `data_seed`. Worker kế thừa `PYTHONHASHSEED` và `CUBLAS_WORKSPACE_CONFIG` ngay từ lúc khởi động. Tắt cuDNN benchmark/TF32, bật deterministic algorithms ở chế độ **warn-only** để không chặn NF4. Cấu hình và phiên bản thư viện được lưu trong `reproducibility.json`. Các helpers đã nhúng sẵn: chỉ upload notebook, không cần upload folder resources.

Cần giữ cùng GPU, thư viện, data SHA, seed và settings để tái hiện; không hứa bitwise giữa các môi trường hay kernel 4-bit không deterministic. `PYTHONHASHSEED` không thể thay đổi hash của kernel notebook đã khởi động, nhưng có hiệu lực với mọi worker mới. Khởi động session sạch trước run. [Giới hạn tái hiện của PyTorch](https://docs.pytorch.org/docs/stable/notes/randomness.html).

**Hai Student V3.1:** chọn Teacher sao cho tỷ lệ R1/R2/SAME/MISSING của **mỗi aspect** giữa nhóm có và không có evidence lệch tối đa 3 điểm phần trăm. Giữ phân phối tự nhiên của Gold; không ép mỗi nhãn thành 25%. Selection chỉ dùng train Gold và priority, không dùng validation/test, predictions hoặc confidence.

```python
TEACHER_FULL_PATH = None  # Bắt buộc đặt path JSONL sau khi upload lên Kaggle
TEACHER_DATA_VERSION = 4  # V4 contract; nguồn generation có thể vẫn là V3
MAX_EVIDENCE_WORDS = 14
HIGH_PRIORITY_MAX_EVIDENCE_WORDS = 12
EVIDENCE_PAIRS = 1423  # Quota tối đa, không phải số bắt buộc
EVIDENCE_BALANCE = {"max_gap": 0.03, "allow_smaller_quota": True}
TEACHER_PRIORITY_POLICY = "balanced_high_preference_v1"
EVIDENCE_LOSS_WEIGHT = 0.4
SEED = 42
```

Dữ liệu 14B mở rộng **đã xoá ngày 30/10/2026, không upload/train mới**. Thống kê lịch sử: **1.733 mẫu = 1.313 high + 420 low**, phục hồi từ output 14B V3 theo validator V4; đây không phải generation V4/P6 mới. Các con số selection bên dưới mô tả corpus lịch sử này, không áp dụng cho Teacher 8B P6.

Với dữ liệu này và seed42/SciPy1.13.1: chọn **1.115 evidence pairs = 1.053 high + 62 low**, còn **2.205 label-only pairs**. Tối ưu ưu tiên high **sau khi** thỏa constraint phân phối; vì vậy một số high vẫn chỉ học Gold. Giữ nguyên **3.320 Gold pairs,415updates/epoch**, loss weight0.4. Lệch lớn nhất giảm từ **17,9274 điểm %** (high-first trên pool mở rộng, quota1.423) còn **2,9971 điểm %**. Không thể giữ đủ1.423 trong ngưỡng3 điểm %: riêng palate=R1 pool chỉ có93, trong khi constraint cần ít nhất123.

Nếu pool không đủ, code giảm quota có log; `allow_smaller_quota=False` sẽ báo lỗi thay vì giảm. Sau khi gặp constraint joint bất khả thi, có bước giảm5%: không tuyên bố quota cuối là tối đa toán học. Không repeat evidence hoặc bỏ Gold pairs. Hệ số loss0.4 giữ nguyên nên giảm coverage cũng giảm tổng ảnh hưởng auxiliary; phải đọc audit, không coi đây chỉ là thay đổi shuffle.

Native V3 vẫn dùng được: đặt `TEACHER_DATA_VERSION=3`, `MAX_EVIDENCE_WORDS=12` và path native V3; giữ validator strict và low policy V3. Với Teacher V4/P6 hoặc V3 revalidated, đặt version4/max14. Không tự trộn 8B/14B hay các source contract/prompt revision; import dừng nếu phát hiện pool trộn. Một file V4 đã có thể dùng là `../../results/teacher/teacher-qwen3-8b-v4-p6-evidence-semantic-2026-10-16-complete.jsonl`; chọn lại quota theo pool đó, không dùng số1.115 của14B mặc định.

Audit lưu đủ16 aspect/label cells: counts và tỷ lệ hai nhóm, max gap trước/sau, selected high/low IDs, quota, seed, Teacher SHA256/source model/contract/revision và solver version. Chọn bằng [MILP deterministic của SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html) trên CPU, chỉ trước train; không thêm model inference hay GPU pass. Manifest của dataset mở rộng nằm cạnh JSONL, ghi nguồn và SHA256.

Đối chứng0.4/0.0 phải dùng **cùng file Teacher mới, balance config, seed, quota và selected IDs**; đây là selection khác run0.3 lịch sử, không dùng run0.3 đó làm matched control. Label-First vẫn3.320 sequences/epoch; Rationale là3.320 Gold +1.115 evidence sequences/epoch (vẫn3.320pair records), không claim cùng token/compute budget với Gold-only.

Kiểm tra: 70 tests PASS,3SKIP do điều kiện/dependency local; compile/schema của19notebooks và8bản generator trong memory đều pass. Preflight CPU với tokenizer Qwen local: toàn bộ train/val/test vừa input2048/total2560. Label-First max input1414/total1428; Rationale Gold max1287/1301, evidence1034/1195. Chưa full training2×T4.

---



Tài liệu chạy duy nhất cho Teacher và Student. Phần đầu là Student V4–V6; phần sau giữ cấu hình Teacher và các nhánh V2/V3/Hard/Soft để tái lập. Các giới hạn và settings của từng version không dùng thay thế lẫn nhau.

Nguồn hiện tại cho Student V4–V6 là output inference Teacher V4/P6. File 8B đã có sẵn:

```text
../results/teacher/teacher-qwen3-8b-v4-p6-evidence-semantic-2026-10-16-complete.jsonl
```

Upload JSONL này lên Kaggle rồi đặt `TEACHER_FULL_PATH`; đây là Teacher 8B V4/P6 inference, không phải V3 chuyển contract. Giữ cùng corpus cho các comparison Student; không trộn các prompt revisions.

- [Evidence-First V7/V7.1: kế thừa V3/V3.1](#evidence-first-v7-và-v71--hai-nhánh-kế-thừa-26102026)
- [Chạy Student V4–V6](#student-v4-v6)
- [Student V3.1: giữ nguyên số train pairs](#student-v3-1)
- [Student V6.1: nhánh V4 + bridge, độc lập V5](#student-v6-1)
- [Teacher V4 và các nhánh V2/V3, Hard, Soft](#teacher-and-v2-v3)


---

<a id="student-v3-1"></a>

## Student V3.1 — một pair, một record

Có hai notebook độc lập: `SUDO_Student_LabelFirst_V3_1.ipynb` và `SUDO_Student_Rationale_V3_1.ipynb`. Phần đầu dưới đây mô tả Label-First; khác biệt Rationale nằm cuối mục này. Cả hai nhận Teacher native V3 hoặc V4 contract theo config ở mục cập nhật trên; defaults Student1.7B/3epochs/2GPU/NF4/input2048/total2560 và EVIDENCE_LOSS_WEIGHT=0.4.

Dùng **`SUDO_Student_LabelFirst_V3_1.ipynb`** để kiểm tra distillation khi không tăng số examples hoặc optimizer updates. Đây là nhánh độc lập từ Label-First V3; V3 giữ nguyên. Upload một notebook lên Kaggle, bật **2×T4 + Internet**, attach dataset gốc và Teacher đúng `TEACHER_DATA_VERSION` rồi Run All. Không cần checkpoint Student hoặc sinh Teacher mới.

Cell settings đã có defaults:

```python
STUDENT_MODEL = "Qwen/Qwen3-1.7B"  # cũng hỗ trợ Qwen/Qwen3-0.6B
TEACHER_FULL_PATH = None  # Đặt path JSONL mở rộng sau khi upload, xem mục cập nhật trên
OUTPUT_DIR = "/kaggle/working/sudo_student_label_first_v3_1"
EVIDENCE_PAIRS = 1423
EVIDENCE_LOSS_WEIGHT = 0.4
```

Pool priority-mix 14B và pool 14B mở rộng đã bị xoá. Nếu cần native V3, dùng strict output đúng contract; quota phải được kiểm balance lại. Hai lượt mới ở đầu tài liệu dùng Teacher 8B V4/P6 inference.

- Mỗi epoch: **3.320 unique pairs = (3.320−K) label-only + K label+evidence**, K là quota thực tế sau balance. Combined target bắt đầu bằng đủ bốn Gold labels, tiếp theo `<EVIDENCE>` và bốn evidence lines. Không append evidence-only examples. Pair không có Teacher hợp lệ vẫn học Gold labels.
- Loss từng pair: **mean label CE + 0.4 × mean auxiliary CE**; sau đó mean qua pairs. Main coefficient luôn bằng 1, không normalize hai sections chung với nhau. Auxiliary gồm marker, evidence và EOS; label-only EOS thuộc main. `0.4` là hệ số loss, **không phải** fraction examples hoặc gradient; không dùng `LABEL_ONLY_FRACTION`/token weight8 của V3.
- `EVIDENCE_PAIRS` là quota unique tối đa; chọn balance trước, ưu tiên high trong các lựa chọn đạt constraint; deterministic theo seed, thiếu thì giảm quota có log, không repeat/drop pair. `0` tạo labels-only targets, không cần Teacher file.
- Defaults: **3 epochs, LR2e-4, batch/GPU1, accumulation4, NF4, LoRA16/32/dropout0.05, seed42; input2048/total2560**, review đầy đủ, không truncate. Không curriculum, scoring pass, swap, bridge hoặc token cleaning. Dependency Transformers4.56.2/Accelerate1.10.1 được pin cho custom-loss gradient accumulation.
- Preflight **lịch sử, trước balanced selection** với tokenizer Qwen đã lưu và Teacher14B native V3: **3.320 train + 420 val + 410 test đều vừa cap**; train max input1.401, target190, total1.415 tokens. Notebook vẫn kiểm lại khi chạy với corpus/tokenizer/config khác; đây không phải kết quả full training trên GPU.
- Effective batch8 → **415 updates/epoch, 1.245 updates/3 epochs**. Notebook kiểm số pairs chia hết effective batch để không padding lặp/drop pair; nếu đổi batch2 thì đặt accumulation2 để giữ batch8. Smoke test dùng train16. Manifest lưu ordered pair IDs, Teacher SHA256, selection high/low, loss weight và actual optimizer steps.
- Training DDP cả hai T4; validation/test chia inference lên cả hai GPU. Mỗi epoch in validation loss/F1/accuracy/precision/recall tổng và từng aspect, random predictions và runtime/memory. Checkpoint ở `OUTPUT_DIR/checkpoints/`; best adapter theo **validation macro-class F1** tại `OUTPUT_DIR/semantic/label_first/adapter/`. Test dùng adapter này, không dùng Teacher evidence trong input; evaluator MISSING giữ nguyên V3. Loss log có `main_label_ce`, `aux_ce`, `aux_contribution`, `objective`; đây là loss contribution, không phải gradient share.

Đối chứng cùng notebook nếu cần: giữ `EVIDENCE_PAIRS=1423`, mọi settings/input/seed giống nhau, đổi `EVIDENCE_LOSS_WEIGHT=0.0` và dùng OUTPUT_DIR khác. Target tensors, IDs, token counts và updates giữ nguyên, nhưng evidence suffix không nhận loss; causal masking ngăn suffix ảnh hưởng các label trước đó. Đây là control **không auxiliary loss**, không phải target labels-only literal (combined examples không học EOS cuối label). `EVIDENCE_PAIRS=0` là control labels-only thông thường, có chuỗi ngắn hơn và convention EOS khác nên không thay thế control trên.

**Audit V3.1:** không cần config mới; dùng `TRAIN["logging_steps"]` hiện tại. Trước train in coverage Teacher, high/low, phân phối Gold theo từng aspect trên selected Teacher pairs, cùng tổng/median/p95/max token input, label, auxiliary, total. Phân phối audit có cả MISSING; không thay semantics evaluation.

- Mỗi logging window gộp tất cả microbatches trên hai ranks: `main_label_ce`, `aux_ce`, `aux_contribution`, `objective`, `aux_loss_share`, `aux_to_main_loss_ratio`; kèm số pairs/combined pairs, label/aux/input tokens và padding fraction. `window_start_step/end_step` xác định khoảng log, có thể qua ranh giới epoch. `aux_ce` chỉ lấy mean trên combined pairs; `aux_contribution` lấy mean trên **mọi pair**, kể cả label-only đóng góp0. `aux_loss_share = Σ(weight × auxiliary CE) / Σ(objective)`, **không phải gradient share**. Auxiliary token fraction tính cả marker/format/EOS; không phải số lexical evidence tokens.
- Sau mỗi epoch có bảng audit ngay trước validation: số pair seen/unique/missing/repeat thực tế, combined coverage, optimizer updates actual/expected, loss breakdown, tốc độ pairs/s và sequence tokens/s. Thời gian này loại validation/checkpoint ở cuối epoch; sequence tokens gồm input+target, không gồm padding. Hiện riêng pairs/microbatches, thời gian và peak allocated/reserved VRAM/CPU RAM của từng rank. VRAM peak lấy bộ đếm PyTorch hiện tại, có thể gồm model load ở epoch đầu; không đo hardware utilization%.
- Đếm ID từ chính training forwards, không chỉ thống kê dataset kế hoạch. Cuối epoch gộp hai GPU, kiểm đủ mỗi pair đúng1lần, token/exposure counts và updates khớp budget; sai thì lưu audit rồi dừng. Kiểm tra này không đổi sampler, data, loss hay optimizer.
- Log chi tiết tại `OUTPUT_DIR/semantic/label_first/train_metrics.jsonl`: `event=train_window` và `event=train_epoch` (lọc theo `run_id`). File `training_audit.json` cùng folder chứa preflight và audit từng epoch; manifest cuối run nhúng cùng báo cáo. Bảng hiện trực tiếp trong notebook; không cần mở worker log. Không thêm inference, gradient probes hoặc model audit; chỉ cộng counters, một reduction nhỏ mỗi logging window và gộp counters/ID counts mỗi epoch.

Giữ nguyên số pairs/updates chưa đồng nghĩa cùng target tokens hoặc FLOPs với baseline lịch sử. Để claim lợi ích Teacher, cần control cùng Student/model/prompt/seed/budget; baseline T5-large trước đây không phải matched control cho Qwen1.7B. Đã có một run Label-First V3.1 Student0.6B + Teacher14B V3 với weight0.3: test Macro F1=0.6410, best epoch4/5. Weight0.4 là default mới, chưa có kết quả để khẳng định cải thiện.

**Rationale V3.1:** dùng `SUDO_Student_Rationale_V3_1.ipynb`. Kế thừa preprocessing, mapping và evaluator của `SUDO_Student_Distillation_V3.ipynb`; task chính `[LABEL] → đủ bốn Gold labels`, task phụ `[RATIONALE] → bốn dòng evidence`. Không đưa Teacher evidence hoặc Gold vào input inference. Không thêm curriculum/bridge/swap.

```python
OUTPUT_DIR = "/kaggle/working/sudo_student_rationale_v3_1"
EVIDENCE_PAIRS = 1423
EVIDENCE_LOSS_WEIGHT = 0.4
TRAIN["epochs"] = {"rationale": 3}
```

Teacher path/model/các defaults còn lại giống Label-First V3.1 ở trên, đã đặt sẵn trong cell settings. Không cần checkpoint Student hoặc sinh Teacher mới. Mỗi dataset record có một Gold task và tối đa một evidence task; loss từng pair là `Gold_mean_CE + 0.4 * evidence_mean_CE`, evidence bằng0 nếu không có. Mean qua số **pairs**, không qua số sequences; mọi pair giữ hệ số Gold1.

Với K=1.423 (lịch sử): **3.320 pair records =3.320Gold +1.423evidence =4.743task sequences/epoch**; với pool14B mở rộng/balance hiện tại K=1.115 →4.435task sequences/epoch, 415 updates/epoch và1.245updates/3epochs. Như vậy giữ pair/update budget, **không giữ Gold-only sequence/token/compute budget**. Rationale V3.0 xếp hai task thành các dataset examples riêng; V3.1 gom theo pair. Label-First V3.1 chỉ có3.320sequences vì labels/evidence nằm chung target. Không dùng con số3.320records để claim Rationale không tăng training supervision.

Collator flatten các task độc lập thành một model forward cho mỗi pair batch để DDP hoạt động dù hai ranks có số evidence tasks khác nhau; không để evidence sequence làm context cho Gold sequence. `batch_size=1` tính theo pair, có thể thành2task sequences trên GPU, VRAM/padding có thể cao hơn Label-First/Gold-only; giữ NF4 và gradient checkpointing, kiểm pilot Kaggle trước khi tăng batch. Các token caps áp dụng riêng từng sequence, không phải cộng hai tasks rồi truncate. Validation/test dùng prompt/target Gold gốc của Rationale V3 (có EOS khi tính CE), evaluator MISSING giữ nguyên.

Audit hiện riêng `pairs_seen`, `sequence_examples_seen`, token sums và `by_task` (label/evidence). Mỗi epoch kiểm3.320unique pair exposures,3.320+Ktask sequences, token sums và415updates đúng kế hoạch; hai GPU cùng contribute trước validation. Logs/report ở `OUTPUT_DIR/semantic/rationale/`; best adapter trong `adapter/` dưới folder này, epoch checkpoints tại `OUTPUT_DIR/checkpoints/`. `aux_loss_share` vẫn là phần giá trị loss, không phải gradient share. Weight0.0 giữ tasks/pair IDs/budget để làm no-aux-loss control; Rationale Gold task vẫn học EOS bình thường, evidence task có zero loss.

Preflight **lịch sử, trước balanced selection** với Teacher14B V3 priority mix và tokenizer Qwen đã lưu: Gold task max input1.287/total1.301 tokens; evidence task max input1.011/target173/total1.141 tokens. Cả3.320train Gold +1.423evidence +420val +410test vừa input2048/total2560. Đã kiểm CPU loss/gradients, collator nullable auxiliary qua Arrow, audit counters và worker compile; chưa full training/đo VRAM2×T4 trên Kaggle.

---

### Đối chứng weight0.4/0.0 (20/10/2026; dùng selection balanced mới ở đầu tài liệu)

Ưu tiên **hai run Label-First V3.1 Student0.6B + Teacher14B V3**, không cần sinh Teacher mới. Run đã tải có weight0.3,5epochs,batch/GPU2,accumulation2; kernel slug ghi8B nhưng SHA256 xác nhận14B, nên giữ Teacher14B, nhưng dùng cùng selection mới giữa hai arms; run0.3 lịch sử không còn là matched control.

| Run | Weight | Mục đích | OUTPUT_DIR |
|---|---:|---|---|
| LF0.6B / Teacher14B / w04 | 0.4 | So với kết quả weight0.3 đã có | /kaggle/working/lf_v31_s06_t14_w04 |
| LF0.6B / Teacher14B / w00 | 0.0 | Matched no-aux-loss control | /kaggle/working/lf_v31_s06_t14_w00 |

Cả hai chạy notebook `SUDO_Student_LabelFirst_V3_1.ipynb`, dataset gốc và **cùng** Teacher14B mở rộng path + balance config ở đầu tài liệu. Giữ:

```python
STUDENT_MODEL = "Qwen/Qwen3-0.6B"
EVIDENCE_PAIRS = 1423  # Giữ cả ở control weight0 để tasks/tensors/IDs giống nhau
TRAIN["epochs"] = {"label_first": 5}
TRAIN["batch_size"] = 2
TRAIN["gradient_accumulation"] = 2
SEED = 42
```

Đặt weight/OUTPUT_DIR theo bảng; giữ settings của hai arms giống nhau. Run0.3 dùng selection cũ nên không phải matched control. Effective batch8 →415updates/epoch,2075updates/5epochs ở cả hai arms. Khởi tạo từ cùng base Student, không tiếp tục từ adapter đã train0.3. Giữ test ngoài quá trình chọn weight; chọn bằng validation, báo cáo test đã quan sát minh bạch. Control0 giữ combined suffix nhưng zero auxiliary loss, không phải target labels-only literal.

Ước lượng sau chỉ áp dụng selection1.423 lịch sử, không tự tương đương với K1.115 hiện tại. Weight0.4 gần **tỷ trọng hệ số loss tổng thể** của Label-First V3 cũ nếu cũ dùng token weights8:1 và mix70/30: từ1.423targets thực tế, ước lượng lambda≈0.388. Metadata lịch sử không lưu đầy đủ token weights nên đây là ước lượng có điều kiện, không exact gradient/trajectory matching. **Không áp phép tương đương này sang Rationale**: hai task/pool/loss khác nhau. Cả hai notebooks được đặt default0.4 theo cấu hình mới thống nhất, nhưng0.4 của Rationale vẫn là setting thử nghiệm.

Sau hai run trên, nếu đánh giá thêm Rationale thì chạy `SUDO_Student_Rationale_V3_1.ipynb` với cùng corpus/model/seed/5epochs và hai arms weight0.4/0.0, OUTPUT_DIR riêng, TRAIN epochs key là rationale. Batch tính theo pair và collator có thể tạo2task sequences/pair; kiểm pilot VRAM trước khi dùng batch2, nếu cần dùng batch1/accum4 cho cả hai arms. Chưa cần mở toàn bộ ma trận8B/14B ×0.6B/1.7B trước khi có control này.

---

<a id="student-v4-v6"></a>

## Chạy Student V4–V6

## Chạy Student V4–V6

Cập nhật 16/10/2026. Chỉ **gold + evidence + semantic**. Mỗi notebook độc lập: upload đúng một `.ipynb` lên Kaggle, bật **2×T4 + Internet**, sửa settings rồi Run All. Không cần upload `../resources/`.

### 1. Notebook và thứ tự chạy

| Version | Rationale | Label-First | Phần thêm |
|---|---|---|---|
| V4 | `SUDO_Student_Rationale_V4.ipynb` | `SUDO_Student_LabelFirst_V4.ipynb` | H1 riêng Label-First; H4 curriculum; H6 swap, mặc định tắt |
| V5 | `SUDO_Student_Rationale_V5.ipynb` | `SUDO_Student_LabelFirst_V5.ipynb` | Kế thừa V4 + H3 Token Cleaning |
| V6 | `SUDO_Student_Rationale_V6.ipynb` | `SUDO_Student_LabelFirst_V6.ipynb` | Kế thừa V5 + H5 evidence→joint-label bridge |
| V6.1 | `SUDO_Student_Rationale_V6_1.ipynb` | `SUDO_Student_LabelFirst_V6_1.ipynb` | Kế thừa trực tiếp V4 + H5; không H3 Token Cleaning |

Tên `SUDO_Student_Distillation_V4.ipynb` được thay bằng `SUDO_Student_Rationale_V4.ipynb`. V2/V3/Legacy và historical results giữ nguyên. H2 context overlay chưa implement đợt này.

Chạy V4 trước cho từng strategy. V5/V6 dùng **best adapter V4 cùng model/strategy làm reference cố định để scoring**; training vẫn khởi tạo từ base Student, không tiếp tục train từ reference. Reference chọn bằng validation, không bằng test. Giữ cùng reference khi so V5 với V6. Không cần sinh Teacher thêm lần nữa.

### 2. Settings cần sửa

```python
STUDENT_MODEL = "Qwen/Qwen3-1.7B"
DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
TEACHER_FULL_PATH = "/kaggle/input/<teacher-dataset>/<teacher-v4-p6-full>.jsonl"
OUTPUT_DIR = "/kaggle/working/<ten-run-rieng>"
```

Teacher JSONL cần contract V4 `sudo_gold_evidence_v4`, đúng condition/supervision, ID/hash/gold và EOS. Ưu tiên corpus P6 mới; không trộn prompt revisions để so như cùng experiment. V2/V3 cần chuyển/revalidate contract trước; đổi tên file không đủ. Student kiểm lại high/low, dùng high trước low.

V5/V6 cần thêm:

```python
REFERENCE_CHECKPOINT_PATH = "/kaggle/input/<checkpoint-dataset>/<best-adapter-v4>"
```

Upload cả folder adapter gồm `adapter_config.json`, `adapter_model.safetensors`, tokenizer files và **`checkpoint_metadata.json`**. Reference cần metadata xác nhận model/strategy/semantic; hoặc giữ run `manifest.json` đúng nguồn ngay ở folder cha adapter. Thiếu thông tin sẽ báo chưa xác minh và dừng reference scoring, không tự đoán strategy từ notebook hoặc tên folder. Không tự viết metadata suy đoán cho checkpoint lịch sử. Không dùng reference 1.7B cho Student 0.6B. Reference có thể đã ghi nhớ train; score không chứng nhận evidence đúng nghĩa.

Defaults: **1.7B, 3 epochs, LR 2e-4, batch/GPU 1, accumulation 4, NF4, LoRA r16/alpha32/dropout0.05, seed42**. Effective batch=8. Input cap **2048** gồm toàn bộ chat; total cap **2560** gồm input+target+EOS. Giữ review đầy đủ, không cắt token; preflight actual targets kể cả swap/bridge. Vượt cap sẽ báo lỗi để tăng giới hạn. Chưa có audit toàn bộ corpus P6 mới để cam kết vừa cap.

`LABEL_FRACTION=0.7` điều khiển tỷ lệ **examples**, trước bridge/DDP padding:

- Rationale: 3.320 label-only + 1.423 evidence-only slots.
- Label-First: 3.320 label-only + 1.423 combined slots; combined cũng có đủ bốn Gold labels.

Auxiliary quota cố định qua epochs. Unique high trước low; chỉ lặp sau khi hết unique. Không tự luân phiên sang Teacher IDs chưa dùng ở epoch sau.

### 3. Enhancement và controls

**H1 — Label-First:** label/auxiliary có mean CE riêng. `SECTION_ALPHA=None` lấy mean hệ số label của weighted-token control trên selected combined train targets. `LABEL_TOKEN_WEIGHT=8`, `AUX_TOKEN_WEIGHT=1` dùng tính hệ số này, độc lập với `LABEL_FRACTION`. Combined loss=α×label mean CE+(1−α)×aux mean CE; label-only giữ convention EOS cũ. `SECTION_LOSS=False` là weighted-token control với cùng examples. Có decoded group preview.

**H4 — Curriculum:** `CURRICULUM={"enabled":True,"start_strength":0.6}`. Score mean lexical-evidence NLL một lần bằng frozen Student; V4 reference `None` dùng base Student. Strength 0.6→0.3→0 với 3 epochs; epoch cuối random. Chỉ đổi auxiliary ordering; giữ Gold slot locations và exposure. `enabled=False` là random-order control. NONE-only không có lexical score, thuộc nhóm neutral/random. Difficulty không phải quality/confidence.

Nếu chỉ1epoch, convention hiện tại giữ `start_strength` cho epoch đó; không tự đổi thành random. Muốn random đặt `enabled=False` hoặc `start_strength=0`.

**H6 — Swap:** `SWAP_FRACTION=0.0` mặc định. Đặt 0–1, ví dụ `0.25`: thay 25% label-only slots bằng pair đảo chiều và đổi R1↔R2; SAME/MISSING giữ nguyên. Deterministic theo seed, không append data/steps. Với 1.0, mọi label-only slot được đảo; combined/evidence vẫn hướng gốc. Chưa có position-bias diagnostic riêng để kết luận swap có ích.

**H3 — V5/V6:** `CLEANING={"mode":"score","retain_fraction":0.6}`. Score NLL_base−NLL_reference, giữ ceil(60% lexical tokens) mỗi auxiliary example theo score giảm dần. `random` giữ cùng quota ngẫu nhiên; `off` không mask. Không mask label, format, NONE hoặc EOS; tokens vẫn nguyên trong context. H1 coefficient tính từ groups gốc, không đổi theo cleaning. Mask không giảm forward cost/VRAM và không bảo đảm giữ negation/scope.

**H5 — V6:** `BRIDGE={"mode":"evidence","pairs":256,"task_scale":0.1}`. Thêm tối đa256 unique IDs từ selected Teacher pool: reviews+evidence→đủ bốn Gold labels. Input không chứa gold. `replay` dùng cùng IDs, reviews→Gold, cùng scale/count/steps để đối chứng extra-Gold exposure; `off` bỏ bridge. Eligibility kiểm cho cả hai arms trên cùng IDs; giảm quota nếu thiếu, không drop main Gold pairs. Chưa semantic-audit informativeness của bridge IDs; high priority không chứng minh evidence informative.

`task_scale=0.1` nhân loss từng bridge/replay example rồi mean qua batch; không phải 10% dataset/gradient. Với đủ3.320pairs, fraction0.7,256bridge: cả evidence/replay có4.999examples, pad5.000slots→625steps/epoch,1.875steps/3epochs. V4/V5 không bridge:4.743examples, pad4.744→593steps/epoch,1.779steps/3epochs. Padding IDs cố định và được log. So V6-vs-V5 đơn lẻ chưa tách hiệu ứng thêm training.

Versions mặc định cộng dồn. Để đo từng contribution, chỉ đổi một option, giữ teacher IDs/reference/seed/TRAIN/EVAL. So bridge với `replay`, cleaning với `random`/`off`, curriculum với `enabled=False`, H1 với `SECTION_LOSS=False`. Không dùng test để chọn cấu hình.

### 4. Chi phí và kết quả

Scoring train-only trước DDP, GPU0/batch1/không gradient: V4 một pass; V5/V6 hai pass base/reference, load tuần tự. GPU1 có thể rảnh ở bước này. `SCORING_CACHE_PATH` tùy chọn để reuse cache đã upload, chỉ khi fingerprint khớp. **Training dùng DDP cả hai GPU; inference chia pairs cho hai GPU.** Không cần Teacher weights trong Student session.

Cache kiểm đủ required phases, token count và finite values. Chuyển cleaning `off→score` sẽ tính bổ sung base phase nếu thiếu, giữ reference phase hợp lệ; `score→off` và `random→score` có thể reuse scores tương ứng. Giữ cùng `REFERENCE_CHECKPOINT_PATH` khi so các cleaning modes: difficulty luôn là frozen-reference lexical NLL, không tự đổi theo cleaning mode. Manifest có `curriculum_source.fingerprint` để đối chiếu. Nếu đổi reference thì đó là đổi điều kiện thí nghiệm.

`OUTPUT_DIR/semantic/` chứa selection IDs, `enhancement_manifest.json`, encoded payload, scoring cache, curriculum order mỗi epoch. Manifest log α, task counts, retained tokens, padding, batches/steps; cuối train assert optimizer steps thực tế. Resources phát triển đã được nhúng vào notebook.

Field `exposure` trong manifest tách nominal counts, exposure mỗi epoch gồm padding và planned run totals: Gold tính cả combined/bridge/replay, kèm label/aux/lexical token counts trước/sau cleaning và orientation. Group auxiliary chứa cả formatting/EOS theo convention; lexical counts mới chỉ evidence content. Đây là số lượng supervision, không phải gradient contribution.

V6 xuất `paired_control` ngay trong manifest, không thêm file spec riêng. Hai run evidence/replay phải có cùng `paired_control.fingerprint`; field này kiểm main examples/tensors, IDs/Gold của extra slots, Teacher identity, initialization, reference/difficulty, α, settings và budget. Ví dụ kiểm sau khi tải cả hai run:

```python
import json
from pathlib import Path
a = json.loads(Path("run_evidence/semantic/enhancement_manifest.json").read_text())["paired_control"]
b = json.loads(Path("run_replay/semantic/enhancement_manifest.json").read_text())["paired_control"]
assert a["applicable"] and b["applicable"]
assert {a["arm"], b["arm"]} == {"evidence", "replay"}
assert a["fingerprint"] == b["fingerprint"], "Comparison settings/data differ; inspect shared specs."
```

Không tự claim comparison sạch chỉ vì fingerprint khớp: token/input cost hai arms khác nhau; presence/NONE shortcuts vẫn cần audit nếu muốn claim lexical-evidence transfer.

Mỗi epoch in validation metrics/loss/predictions; checkpoint lưu trong `OUTPUT_DIR/checkpoints/`. Best adapter theo validation macro-class F1 ở `OUTPUT_DIR/semantic/<strategy>/adapter/`. Test dùng adapter này, xuất HTML/CSV/JSON tổng/per-aspect và runtime/memory. Giữ evaluator MISSING hiện tại. Không thêm exact-resume tự động; reference adapter không phải optimizer resume.

Best adapter và epoch checkpoint đều có metadata nguồn run, model/strategy, Teacher hash, dataset hash, selected epoch/step và validation selection. Metadata của best adapter không bị cập nhật thành epoch cuối nếu epoch cuối kém hơn.

Training loss diagnostics gộp toàn khoảng logging qua mọi microbatches/ranks, ghi vào `train_metrics.jsonl` hiện có: `main_label_ce`, `aux_ce`, `bridge_loss_unscaled`, `replay_loss_unscaled`, `objective` và các contribution đã weighting; kèm `_sum`/`_examples` để kiểm denominator. Raw section CE là mean các per-example means, không phải token mean. Bridge/replay tách riêng; LF label-only EOS tính vào main-label contribution. Không đổi loss dùng backward. Thêm một all-reduce nhỏ ở mốc logging, không thêm model forward. Validation history có global step. Không thêm logger framework hoặc file audit mới.

Đã chạy static/CPU smoke tests; chưa full training/đo VRAM trên Kaggle. H1/H3/H4/H5/H6 là adaptations cần ablation, chưa có bằng chứng tăng F1 từ notebooks mới.


---

<a id="student-v6-1"></a>

## Student V6.1 — V4 + bridge, độc lập V5

Cập nhật 17/10/2026. Dùng `SUDO_Student_Rationale_V6_1.ipynb` hoặc `SUDO_Student_LabelFirst_V6_1.ipynb`. V6.1 giữ các task/loss/curriculum/swap của V4 rồi thêm H5; **không Token Cleaning H3**. V6 ban đầu (V5 + H5) giữ nguyên để so sánh.

**Hai input:** dataset SUDO gốc và Teacher accepted JSONL đúng contract V4. Có thể dùng Teacher P6 mới hoặc Teacher V3 đã revalidate sang V4; không đưa native V3 JSONL trực tiếp vào notebook. Giữ cùng file Teacher với run V4 dùng để so sánh. Nếu Teacher chưa chạy hết, ghi nhận run dùng accepted subset và không thay corpus giữa các arms.

Chỉ upload một notebook, bật 2×T4 + Internet, sửa hai path trong cell settings rồi Run All:

```python
TEACHER_FULL_PATH = "/kaggle/input/<teacher-dataset>/<accepted-teacher>.jsonl"
REFERENCE_CHECKPOINT_PATH = None
BRIDGE = {"mode": "evidence", "pairs": 256, "task_scale": 0.1}
```

Không cần checkpoint V4/V5. `None` dùng frozen base Student cho H4 như V4; training cũng khởi tạo mới từ base. Giữ defaults **Qwen3-1.7B, 3 epochs, LR2e-4, batch/GPU1, accumulation4, fraction0.7, swap0, NF4, input2048/total2560**. `CLEANING` không có option ở cell1 và được cố định `off` trong setup; không cắt loss evidence xuống60% như V5/V6. Input/target được preflight, không tự truncate.

Task chính vẫn `reviews → đủ bốn labels`; task bridge train-only là `reviews + evidence → đủ bốn Gold labels`. Validation/test không có Teacher evidence. Scoring H4 hiện chạy GPU0; train DDP, validation và test chia trên hai GPUs.

Để đánh giá contribution H5, chạy cùng notebook lần hai với:

```python
BRIDGE = {"mode": "replay", "pairs": 256, "task_scale": 0.1}
OUTPUT_DIR = "/kaggle/working/student_v6_1_<strategy>_replay"
```

Giữ Teacher/model/seed/TRAIN/reference giống arm evidence. Replay dùng cùng IDs, full Gold labels, scale/count/optimizer-step budget nhưng không cung cấp evidence. Kiểm hai `paired_control.fingerprint` bằng nhau. `task_scale=0.1` là hệ số loss mỗi example, không phải10% dữ liệu. `BRIDGE["mode"]="off"` trả về objective V4 để kiểm parity; so trực tiếp V4 với V6.1 evidence vẫn có confound thêm Gold/steps.

Với đủ3320Gold, fraction0.7 và đủ256bridge: **4999examples, 625optimizer steps/epoch, 1875steps/3epochs** sau padding; evidence/replay có cùng budget. Checkpoint mỗi epoch trong `OUTPUT_DIR/checkpoints/`; best theo validation tại `OUTPUT_DIR/semantic/<strategy>/adapter/`. `STUDENT_VERSION="6.1"` được lưu riêng trong manifests/checkpoint metadata; không ghi đè output V6.

V6.1 không yêu cầu chạy V4 trước về mặt kỹ thuật; chạy V4 trước giúp có control để đánh giá enhancement. Đây là nhánh ablation triển khai từ H5 hiện có, chưa có bằng chứng tăng F1 và chưa full training trên Kaggle.

---

<a id="teacher-and-v2-v3"></a>

## Teacher V4 và các nhánh V2/V3, Hard, Soft

## Hướng dẫn training SUDO Distillation V2–V6

**Student V4–V6 (16/10/2026):** sáu notebooks Rationale/Label-First. Xem [`GUIDE_TRAINING.md#student-v4-v6`](GUIDE_TRAINING.md#student-v4-v6) để chọn file, settings và controls. Defaults: evidence/semantic, Qwen3-1.7B, 3 epochs, input2048/total2560, 2GPU. V4=H1(Label-First)+H4+H6(default0); V5 thêm H3; V6 thêm H5. V5/V6 cần best adapter V4 cùng Student/strategy để scoring; training vẫn từ base. Các cấu hình V2/V3 bên dưới giữ để tái lập, không phải defaults V4–V6.

Sau review16/10: upload kèm `checkpoint_metadata.json` của reference adapter hoặc run manifest tương ứng; không đoán strategy của artifact thiếu nguồn. Cache phase/diagnostics/exposure đã sửa; settings mặc định giữ nguyên. Chi tiết nhận xét nào FIXED/PASS/SKIPPED: [`SPEC_IMPLEMENTATION_REFERENCE.md#review-decisions`](SPEC_IMPLEMENTATION_REFERENCE.md#review-decisions).

### Notebook cần dùng

| Mục đích | File |
|---|---|
| Sinh Teacher token-grounded evidence mới | `teacher/SUDO_Teacher_Supervision_V4.ipynb` |
| Rationale với Teacher V4 | `SUDO_Student_Rationale_V4.ipynb` |
| Label-First với Teacher V4 | `SUDO_Student_LabelFirst_V4.ipynb` |
| Thêm Token Cleaning | `SUDO_Student_Rationale_V5.ipynb`, `SUDO_Student_LabelFirst_V5.ipynb` |
| Thêm evidence→joint-label bridge | `SUDO_Student_Rationale_V6.ipynb`, `SUDO_Student_LabelFirst_V6.ipynb` |
| Sinh Teacher multi-span evidence mới | `teacher/SUDO_Teacher_Supervision_V3.ipynb` |
| Distillation thông thường với multi-span evidence | `SUDO_Student_Distillation_V3.ipynb` |
| Teacher/Student single-span cũ để tái lập kết quả | `teacher/SUDO_Teacher_Supervision_V2.ipynb`, `SUDO_Student_Distillation_V2.ipynb` |
| Label-first với Teacher V3 strict | `SUDO_Student_LabelFirst_V3.ipynb` |
| Label-first V2 để tái lập run Teacher V2 cũ | `SUDO_Student_LabelFirst_V2.ipynb` |
| Soft-label KD | `SUDO_SoftLabel_KD_V2.ipynb` |
| Hard mining, Hard-SFT, Hard-KD | `SUDO_Student_Hard_V2.ipynb` |

Các file có `Legacy` chỉ để tham khảo. Với run evidence mới, dùng Teacher V4 và Student Rationale V4 hoặc Label-First V4. V4 cho phép evidence rút gọn nhưng yêu cầu mọi từ phải xuất hiện trong đúng review; không đưa JSONL V2/V3 trực tiếp vào Student V4 nếu chưa chuyển contract bằng tool revalidate.

### Teacher/Student V4 — cấu hình khuyến nghị

#### Kiểm tra input thực tế — 16/10/2026

Teacher V4 P6 mặc định `MAX_INPUT_TOKENS=2560`, `MAX_REVIEW_CHARS=None`, `MAX_NEW_TOKENS=384`. Đã đo đầy đủ3320train pairs bằng tokenizer chính thức Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`, Transformers4.56.2/tokenizers0.22.1; cùng chat template và enable_thinking=False như notebook. Có cả hai few-shot, actual reviews/gold, generation prefix và cả hai suffix retry có thể xuất hiện; không tải weights/generate output.

| Label format | Max input ban đầu | Max kể cả retry | Vượt2560 |
|---|---:|---:|---:|
| semantic | 1874 | 1938 | 0/3320 |
| numeric | 1862 | 1926 | 0/3320 |

Cap2560 còn622tokens so với maximum đo được; không cần tăng thêm. Row dài nhất là791 (0-based). Dataset gốc local có3320pairs;1683sample hashes có trong Teacher8B V3 strict history đều khớp, không mismatch. Chi tiết/checksums trong `TEACHER_V4_INPUT_LENGTH_AUDIT.json`. Kết quả áp dụng cho full/gold/evidence/P6/Qwen3-8B và dữ liệu đã đo; đổi model/prompt/dataset/hard requests cần chạy lại preflight. Không cắt reviews, không đổi evaluation hoặc data split.

V4 giữ output bốn dòng như V3, nâng `MAX_EVIDENCE_WORDS=14` và dùng policy `format_eos_multispan_token_grounded_v5`. Grounding không yêu cầu cụm từ liên tục: evidence hợp lệ khi từng từ, sau chuẩn hóa hoa thường và dấu câu, tồn tại ở đúng review. Target leakage, quan hệ `NONE`/gold, format và EOS vẫn được kiểm tra.

Prompt Teacher ưu tiên chunk liên tục lấy trực tiếp từ review và yêu cầu tách các từ ở xa nhau thành nhiều chunk bằng `;`. Với gold non-missing (`R1/R2/SAME` hoặc `1/-1/0`), cả hai phía bắt buộc khác `NONE`; retry prompt yêu cầu sinh lại theo toàn bộ system rules, đủ requested aspect lines và word cap; không nhắc riêng các rules grounding/presence.

Teacher V4 evidence hiện dùng `PROMPT_REVISION="p6-evaluative-context"`: kiểm từng review độc lập; MISSING không có nghĩa cả hai phía NONE; ưu tiên fragments giữ negation, intensity và scope trước descriptors bổ sung. Few-shot minh họa đủ bốn nhãn và trường hợp Review 1 thiếu nhưng Review 2 có evidence. Không yêu cầu câu hoàn chỉnh, không thêm semantic model audit hoặc partial retry; retry vẫn toàn request và cap 14/high cap 12 giữ nguyên. Flow và full prompt nằm trong [`SPEC_IMPLEMENTATION_REFERENCE.md#flow-and-prompts`](SPEC_IMPLEMENTATION_REFERENCE.md#flow-and-prompts).

P6 hiện tại (16/10): sửa few-shot1 để preferences được writer evaluation hỗ trợ; giải thích SAME/0 gồm tương đương hoặc text không xác lập preference; nhận diện aspect từ context nhưng chỉ lấy source-supported evidence; retry dùng "Generate a new response". Giữ đúng hai few-shot, ví dụ2 không đổi. Không áp dụng enhancement4: rule negation/intensity/scope và keyword/fragment semantics hiện có, validator và word cap giữ nguyên. System309từ, tăng18từ so với P5 (word count, không phải token count). Không thêm feedback theo aspect/side, model audit hoặc partial retry. Cần preflight input+retry; không merge P5/P6 như cùng prompt package.

Lịch sử P5 compact: system evidence giảm515→291từ, gộp các rule trùng ý; retry rút gọn nhưng vẫn nhắc system constraints và cap từ hyperparameter. Giữ nguyên hai few-shot, format, grounding, NONE/gold và negation/intensity/scope; không thêm sentiment nếu nguồn chỉ mô tả. Explanation/Student/settings/evaluation giữ nguyên. Token count thật cần đo bằng Kaggle preflight; không đảm bảo toàn corpus vừa2048 chỉ từ số từ. Chạy notebook từ settings; P5 là output mới, không resume/merge P4 như cùng prompt package.

Cập nhật16/10/2026: full evidence có đúng hai few-shot, tối đa hai. Ví dụ thứ hai minh hoạ SAME do các thuộc tính taste khác nhau nhưng không thể hiện ưu tiên, vẫn output đủ bốn aspect. System prompt giữ nguyên; cả hai ví dụ được đưa vào cache signature. Hard/explanation không thêm few-shot. P4 lưu output mới, không resume P3; preflight gồm cả hai ví dụ và retry.

Bản sửa correctness 15/10/2026 giữ prompt P3, thêm `validation_revision="v4-guards-20261015"`: preflight cả retry evidence; xử lý input overflow theo request; cache kiểm sample hash/request key và revalidate raw output; priority được tính lại khi resume; recovery giữ records ngoài selection và cách ly fragment cuối JSONL ghi dở. Teacher/Student V4 cho phép từ nguồn `same`/`missing` trong phrase nhưng vẫn cấm output nhãn/target relation. Giữ mapping gold hợp lệ, từ chối boolean/thập phân sai miền. Chạy lại notebook từ settings để cập nhật worker; không cần thêm settings. Các kiểm tra không chứng nhận evidence đúng nghĩa và không thêm GPU/model audit. `no_gold` chưa phải ablation gold-free vì acceptance còn dùng gold; hướng hiện tại dùng `gold + evidence`.

Revision được lưu trong metadata, cache key và tên output; P6 là prompt package mới, không resume/merge với P5/P4/P3/P2 hoặc artifact P1/V3. Giữ dữ liệu cũ và chạy output mới để so sánh; muốn resume P6 phải giữ settings/date/prompt tương ứng. Teacher V3 và nhánh explanation giữ prompt revision hiện có; không gọi thay đổi prompt này là đã chứng minh tăng F1 hoặc task-agnostic generalization.

Teacher ghi `quality_priority=high` cho record vẫn đạt chuẩn V3 strict; record chỉ hợp lệ nhờ token-grounding, 13–14 từ, safe layout repair hoặc recovery được ghi `low`. Student luôn dùng hết quota từ `high` trước rồi mới lấy `low`, và lưu audit tại `teacher_priority_selection.json`. Xem [`SPEC_IMPLEMENTATION_REFERENCE.md#validity-priority`](SPEC_IMPLEMENTATION_REFERENCE.md#validity-priority).

Teacher V3 và V4 đều hỗ trợ chạy riêng rejected IDs:

```python
START_FROM = None
EXTRA_IDS = []
RETRY_IDS_PATH = "/kaggle/input/<dataset>/<file>.retry-ids.json"
```

`RETRY_IDS_PATH` nhận JSON có key `quality_review_ids`, `retry_ids`, `rejected_ids`, hoặc nhận trực tiếp quality-review JSONL. Output có hậu tố `_retry-ids`.

Upload danh sách rejected IDs từ chính output inference để Teacher chỉ chạy lại các ID đó. Chỉ merge các phần chạy tiếp nếu provenance/prompt package tương thích. Với prompt P6 mới, lưu corpus riêng; không chuyển contract hoặc phục hồi output bị loại thành một corpus train mới theo quy tắc dữ liệu hiện tại.

### Cấu hình đề xuất cho các nhánh V2/V3

Dùng `Qwen3-8B` làm Teacher và `Qwen3-1.7B` làm Student trên `2 × T4`.

| Run | Epoch | LR | Batch/GPU | Grad accum | Thiết lập chính |
|---|---:|---:|---:|---:|---|
| Student distillation thường | 3 | `2e-4` | 1 | 4 | label fraction `0.7` |
| Label-first V3 | 3 | `2e-4` | 1 | 4 | label weight `8`, aux weight `1`, label-only `0.7` |
| Soft-label KD | 3 | `2e-4` | 1 | 4 | `lambda=0.5`, `T=2`, candidate microbatch `4` |
| Hard-SFT / Hard-KD Stage 2 | 2 | `2e-5` | 1 | 4 | hard-label `0.30`, evidence tối đa `0.15` |

Giữ `QUANT_4BIT=True`, LoRA `r=16`, `alpha=32`, dropout `0.05`, `max_input_tokens=1536`, `max_train_tokens=1792`. Nếu token audit báo vượt giới hạn, tăng cả hai; notebook không tự cắt token.

### 1. Distillation thông thường

#### Sinh Teacher full multi-span evidence V3

Trong `teacher/SUDO_Teacher_Supervision_V3.ipynb`:

```python
MODE = "full"
TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
LABEL_FORMAT = ["semantic"]
TEACHER_MODEL = "Qwen/Qwen3-8B"
NUM_GPUS = 2
QUANT_4BIT = True
MAX_INPUT_TOKENS = 2048
MAX_NEW_TOKENS = 384
MAX_EVIDENCE_WORDS = 12
RETRIES = 3
START_FROM = None
MAX_SAMPLES = None
```

V3 cho phép một hoặc nhiều evidence chunks trên mỗi review/aspect. Dấu `;` phân cách chunks; các dạng `A;B`, `A; B`, `A ;B`, `A ; B` đều hợp lệ và được lưu canonical thành `A ; B`. Dấu phẩy vẫn được giữ bên trong chunk. Từng chunk phải xuất hiện trong đúng review sau khi chuẩn hóa hoa thường, dấu câu và khoảng trắng; tổng mọi chunk trên một phía không quá `MAX_EVIDENCE_WORDS`. Với gold `R1/R2/SAME`, cả hai phía phải có evidence. Với `MISSING/null`, ít nhất một phía phải là `NONE`; `NONE | NONE` vẫn hợp lệ khi cả hai review đều thiếu evidence.

Mỗi chunk V3 phải giữ nguyên toàn bộ chuỗi từ liên tiếp trong nguồn. Nếu các từ cần lấy không liền nhau, Teacher phải tách thành nhiều chunk thay vì bỏ từ ở giữa. Retry prompt cũng bắt buộc cả hai phía non-`NONE` khi gold là quan hệ non-missing.

Contract V3 là `sudo_gold_evidence_v3`, quality policy là `format_eos_multispan_grounded_v4`. Prompt/hash/contract khác V2 nên phải chạy từ đầu, không resume bằng cache single-span.

Teacher full evidence dùng một lượt few-shot `user → assistant`; assistant example chỉ gồm đúng bốn dòng evidence, không có heading. Student học evidence dưới prompt auxiliary `[RATIONALE]`, nhưng validation/test inference dùng `[LABEL]` và output một dòng đủ bốn nhãn.

Không dùng recovery để nâng output bị loại thành Teacher train data mới. Các utility recovery được giữ làm mã tham khảo lịch sử, không nằm trong quy trình train hiện tại.

#### Train Student

Trong `SUDO_Student_Distillation_V3.ipynb`, đặt `TEACHER_FULL_PATH` tới Teacher V3 JSONL vừa sinh, sau đó chạy toàn bộ notebook. Student kiểm tra lại contract, quality policy, từng grounded chunk, giới hạn tổng 12 từ và quan hệ `MISSING/NONE` trước khi train. Main target và inference luôn là một dòng đủ bốn labels; multi-span evidence chỉ là auxiliary supervision.

V3 native accepted records có priority `high`. Nếu file đã qua recovery và có record `low`, Student chỉ dùng chúng sau khi pool `high` không đủ quota auxiliary.

Với Teacher Qwen3-14B V3, strict output còn giữ có 1.313 records. Pool tuyển chọn 1.313 high +110 low đã xoá theo yêu cầu; không dùng lại file priority-mix trên Kaggle cho run mới. Chọn quota trong code Student từ output inference đúng contract; không chuẩn bị một pool bổ sung bên ngoài.

Teacher JSONL V2 không dùng trực tiếp cho Student V3 vì khác contract và delimiter. Chọn checkpoint bằng validation macro-class F1; không chọn bằng test.

### 2. Label-first V3

Dùng `SUDO_Student_LabelFirst_V3.ipynb` với Teacher V3 strict JSONL (`sudo_gold_evidence_v3`, `format_eos_multispan_grounded_v4`). Cấu hình khuyến nghị:

```python
TEACHER_FULL_PATH = "/kaggle/input/<dataset>/teacher-qwen3-8b-v3-evidence-semantic-2026-09-30-complete-strict.jsonl"
TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
MAX_EVIDENCE_WORDS = 12
TEACHER_PRIORITY_POLICY = "high_then_low_v1"
LOW_PRIORITY_VALIDATION_POLICY = "token_grounded_noncontiguous_balanced_v1"
LABEL_TOKEN_WEIGHT = 8.0
AUX_TOKEN_WEIGHT = 1.0
LABEL_ONLY_FRACTION = 0.70
TRAIN["epochs"]["label_first"] = 3
```

Notebook lấy label span từ offset của **full tokenized target**. Chỉ dòng đủ bốn labels nhận `LABEL_TOKEN_WEIGHT`; `<EVIDENCE>` và bốn dòng evidence nhận `AUX_TOKEN_WEIGHT`. Target combined giữ đúng format nhiều chunk của Teacher V3. Student kiểm tra lại contract, EOS, grounding từng chunk, giới hạn 12 từ và quan hệ `MISSING/NONE`.

`LABEL_ONLY_FRACTION=0.70` tạo 3.320 label-only targets và khoảng 1.423 label+evidence targets. Tất cả targets đều chứa đủ bốn nhãn. Notebook lấy record `high` không lặp trước, chỉ dùng `low` nếu quota còn thiếu, rồi mới lặp sau khi mọi record hợp lệ đã dùng hết. Với file strict hiện tại có 1.683 record `high`, 1.423 combined targets không cần lặp. Selection audit được lưu tại `OUTPUT_DIR/<format>/teacher_priority_selection.json`.

Trước training notebook in một target label-only, một target combined và decoded weighted spans để kiểm tra alignment. Inference chỉ chấm dòng bốn labels đầu.

Không dùng checkpoint Label-first cũ làm kết quả V2 vì loss cũ có thể lệch token boundary.

### 3. Soft-label KD

Trong `SUDO_SoftLabel_KD_V2.ipynb`:

```python
RUN_STAGE = "all"  # hoặc teacher rồi student ở hai Kaggle session
KD = {"lambda": 0.5, "temperature": 2.0, "candidate_microbatch": 4}
```

Teacher và Student score toàn bộ token của từng candidate bằng mean log-probability:

```text
score = sum(candidate token log-probabilities) / candidate token count
```

Notebook log token IDs/count của `R1/R2/SAME/MISSING` và lưu scoring metadata. Soft-label JSONL cũ dùng raw sum sẽ bị từ chối.

Đây là **aspect-level auxiliary soft-label KD**: KL dùng single-aspect conditional prompts. Main Gold CE vẫn học joint four-label output và inference vẫn predict bốn labels cùng lúc. Đây không phải exact joint-output KD.

### 4. Hard Distillation

Cần Stage-1 Student checkpoint đã chọn trên validation.

#### Bước A — Mine hard samples

Trong `SUDO_Student_Hard_V2.ipynb`:

```python
PIPELINE_STAGE = "mine"
BASELINE_CHECKPOINT_PATH = "/kaggle/input/<dataset>/<stage1-checkpoint>"
MIN_WRONG_ASPECTS = 2
```

Một pair là hard khi sai ít nhất `2/4` aspects; mismatch `MISSING` và output `INVALID` vẫn tính là sai. Output chung cho cả Hard-SFT/Hard-KD nằm tại:

```text
OUTPUT_DIR/<label_format>/mining/hard_requests.jsonl
```

Mỗi record lưu `wrong_aspects` và `wrong_aspect_count`. Nếu đặt `DATA_LIMITS["hard"]`, notebook chỉ random-cap có seed, không stratify theo confidence/transition.

#### Bước B — Sinh Teacher hard evidence

Chạy Teacher V2:

```python
MODE = "hard"
TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
HARD_REQUESTS_PATH = "/kaggle/input/<hard-requests>/hard_requests.jsonl"
MAX_NEW_TOKENS = 160
```

Teacher chỉ sinh grounded evidence cho `wrong_aspects`; không sinh lại Teacher full dataset.

#### Bước C — Train cùng hard full-label pool

Cấu hình chung:

```python
PIPELINE_STAGE = "stage2"
MIN_WRONG_ASPECTS = 2
HARD_LABEL_FRACTION = 0.30
HARD_EVIDENCE_FRACTION = 0.15
TRAIN["epochs"] = 2
TRAIN["learning_rate"] = 2e-5
```

- Notebook tách `normal_pool` và `hard_pool`, rồi tạo Gold pool có đúng khoảng 30% hard examples. Không cộng hard duplicates lên toàn bộ train như implementation cũ.
- `hard_sft`: dùng shared Gold pool và các zero-loss control slots để giữ cùng dataloader/optimizer-step budget.
- `hard_kd`: dùng đúng shared Gold pool; các matched slots chứa Teacher evidence cho `wrong_aspects`.

Student Stage 2 luôn predict đủ `appearance + aroma + palate + taste`. `wrong_aspects` chỉ dùng để mine pair và giới hạn nội dung Teacher correction. Notebook log Gold/auxiliary counts, planned optimizer steps và `comparison_budget_key`; nếu output mode còn lại tồn tại, key phải khớp. Để so sánh công bằng, giữ nguyên Stage-1 checkpoint, file `hard_requests.jsonl`, seed và training settings; chỉ đổi `STAGE2_MODE` và thêm `TEACHER_HARD_PATH` cho `hard_kd`.

### Artifact cũ có thể dùng lại

- Stage-1 rationale checkpoint tốt có thể dùng để mine hard samples nếu đúng model/label format.
- Teacher/Soft-label output tạo trước các validator và score normalization mới không nên dùng lại.
- Label-first và Hard checkpoint cũ không dùng làm kết quả V2.
- Checkpoint LoRA upload lên Kaggle phải giữ ít nhất `adapter_config.json`, `adapter_model.safetensors`, tokenizer files và metadata.


## Teacher ChatGPT chat — corpus hoàn tất 01/11/2026

File local: `distillation/results/teacher/teacher-chatgpt-evidence-semantic-3320.jsonl`. Upload JSONL này làm Kaggle Dataset. Dùng bản vừa cập nhật của `SUDO_Student_Rationale_V3_1.ipynb` hoặc `SUDO_Student_LabelFirst_V3_1.ipynb`; đặt `TEACHER_FULL_PATH` tới file upload, `TEACHER_DATA_VERSION=4`, `TEACHER_CONDITION="gold"`, `TEACHER_SUPERVISION="evidence"`, semantic, `MAX_EVIDENCE_WORDS=14`, `HIGH_PRIORITY_MAX_EVIDENCE_WORDS=12`.

Corpus có 3.320 records, validator hiện tại chấp nhận 3.307 auxiliary candidates (3.247 high +60 low). 13 records vẫn giữ nguyên nhưng auxiliary bị từ chối: 9 Gold/NONE conflicts và 4 token-grounding do backtick quanh `tea`. Không sửa evidence hoặc Gold. Main Gold pool giữ đủ 3.320 pairs; số auxiliary thực sự được chọn vẫn do `EVIDENCE_PAIRS` và balance settings, không mặc định dùng hết 3.307.

Manual chat không cung cấp EOS/model snapshot/reasoning đáng tin cậy: export giữ `finish_reason=null`, model/reasoning chưa xác minh và hash source. Hai loaders V3.1 nhận policy manual riêng, kiểm lại bốn dòng raw so với parsed evidence rồi áp dụng cùng grounding/wordcap/Gold/NONE checks. Không giả EOS hoặc nới validator Qwen. V3, V3.1 và V6.1 (mỗi version có Rationale/Label-First) đã nhận adapter manual này; các notebook còn lại giữ loader cũ. Semantic correctness chưa được xác nhận từ acceptance kỹ thuật.


## Sáu run ChatGPT — settings điền sẵn 01/11/2026

Chỉ cần import một notebook trong `experiments/training/`, attach hai Kaggle datasets **nhphuoc/data-training** và **nguyentwinhter/teacher-gpt-med-med-01-11**, bật **GPU T4 x2 + Internet**, rồi Run All từ đầu. Teacher path đã điền đúng file `teacher-chatgpt-evidence-semantic-3320.jsonl`. Không cần upload modules/tools, Student checkpoint hay thêm API key.

| Notebook | Settings riêng |
|---|---|
| `SUDO_Student_Distillation_V3.ipynb` | Rationale; fraction0.70 |
| `SUDO_Student_LabelFirst_V3.ipynb` | Label-only fraction0.70; token weights8:1 |
| `SUDO_Student_Rationale_V3_1.ipynb` | K900; evidence weight1; balance gap0.05 |
| `SUDO_Student_LabelFirst_V3_1.ipynb` | K900; evidence weight1; balance gap0.05 |
| `SUDO_Student_Rationale_V6_1.ipynb` | Fraction0.65; bridge512×0.1; curriculum0.6; swap0 |
| `SUDO_Student_LabelFirst_V6_1.ipynb` | Cùng fraction/bridge/curriculum; section loss bật, alpha auto, token weights8:1 |

Chung: StudentQwen3-1.7B,3epochs,seed42,NF4,2GPU,LR2e-4,batch/GPU1,accum4,LoRAr16/alpha32/dropout0.05,7projections,weight decay0.01,input2048,total2560,review đầy đủ. Evalbatch1/generation40/loss128/print2. Mỗi notebook có OUTPUT_DIR riêng.

Căn cứ lựa chọn: V3 giữ fraction0.70 đã chạy; V3.1K900/weight1 có validation cao nhất đã đo trong từng strategy (Rationale0.6933;LF0.6761). V6.1Rationale fraction0.65/bridge512×0.1 có validation0.6866166, gần như hoà fraction0.70/bridge512×0.5=0.6865897; không coi chênh lệch này là có ý nghĩa thống kê. V6.1LF chưa có kết quả; dùng cùng ngân sách làm cấu hình khởi đầu, không tuyên bố tối ưu. Teacher ChatGPT là nguồn mới, chưa có F1; cấu hình kế thừa không bảo đảm thắng kết quả Qwen. Các mốc test chỉ dùng báo cáo, không dùng làm tiêu chí chọn settings lần này.

Manual adapter phân biệt provider/transport, không giả EOS. Kiểm raw4lines khớp parsed target và vẫn revalidate ID/hash/Gold/wordcap/grounding/NONE; rejected auxiliary không bỏ Gold pair. Qwen/native validation và preprocessing/evaluator giữ nguyên. Không chạy builder để ghi đè các notebook đã điền sẵn nếu muốn giữ nguyên preset này.

Kiểm chứng local cho preset ChatGPT: cả6loaders nhận đúng3.307candidates (3.247high+60low), hash khớp CSV; workers và nbformat PASS. Train input lớn nhất1.424tokens; tổng label/aux candidates lớn nhất1.564tokens; val/test input lớn nhất1.355tokens. Actual V6.1LF pool5.620examples, đủ512bridge; bridge maxinput1.325/tổng1.338. V3.1 chọn900high, max marginal gap0.0205234. Tất cả trong caps2048/2560. Đây là CPU/token preflight, chưa phải QLoRA/DDP GPU training.

V6.1 preset ChatGPT: đã bỏ option và code swap augmentation. Mọi train pair luôn giữ Review1/Review2 theo thứ tự gốc. Các trường audit swap lịch sử được giữ với giá trị0 để tương thích manifest; không còn là hyperparameter.

## Preset tăng evidence GPT — 02/11/2026 (hiện tại)

Ba notebook dưới đã điền sẵn Teacher GPT, paths và settings mới; bảng sáu run ngày 01/11 ở trên là cấu hình lịch sử. Import từng notebook, attach **nhphuoc/data-training** và **nguyentwinhter/teacher-gpt-med-med-01-11**, bật **GPU T4 ×2 + Internet**, rồi Run All. Không cần sửa cell hoặc attach code/checkpoint ngoài.

| Notebook | Preset hiện tại | OUTPUT_DIR trong /kaggle/working/ |
|---|---|---|
| `SUDO_Student_Rationale_V3_1.ipynb` | K1660, evidence weight1, balance gap0.05, allow_smaller_quota=True | `rat_v31_gpt_s17_k1660_w1` |
| `SUDO_Student_Rationale_V6_1.ipynb` | Label fraction0.60, bridge evidence512×0.1, curriculum0.6 | `rat_v61_gpt_s17_f60_b512_s01` |
| `SUDO_Student_LabelFirst_V3.ipynb` | Label-only fraction0.60, token weights8:1 | `lf_v3_gpt_s17_f60_l8_a1` |

Chung: Qwen3-1.7B, semantic, Gold+evidence, NF4, 2GPU DDP, 3epochs, LR2e-4, batch/GPU1, accumulation4, LoRA16/32/dropout0.05, seed42, input2048/total2560, giữ reviews đầy đủ. Teacher path: `/kaggle/input/datasets/nguyentwinhter/teacher-gpt-med-med-01-11/teacher-chatgpt-evidence-semantic-3320.jsonl`. Không đổi dữ liệu Teacher, prompts, preprocessing hoặc evaluation.

V3.1 vẫn 3.320 records/epoch; quota1660 tương ứng50% pairs. V3 LF append khoảng2.213 combined examples; V6.1 append khoảng2.213 evidence-only và512 bridge, nên hai run này tăng số updates. Hai fraction0.60 tính trên pool examples trước bridge/padding, không phải60% pairs không có evidence. Các cấu hình là thử nghiệm mở rộng coverage, chưa có kết quả để xác nhận tối ưu.
