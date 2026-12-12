# Báo cáo tiến độ ba tuần: Teacher GPT và Evidence–Label Bridge

**Giai đoạn:** 19/10–08/11/2026; dùng V4 đã chạy trước đó làm mốc đối chiếu.

**Bài toán:** so sánh hai beer reviews, dự đoán đồng thời bốn nhãn cho appearance, aroma, palate và taste. Các kết quả dưới đây dùng Student **Qwen3-1.7B**, 3 epoch, seed 42; báo cáo **test macro-class F1 trên 410 pairs**, checkpoint chọn bằng validation.

## 1. Vấn đề và hai hướng phát triển

**Vấn đề 1 — Evidence đúng hình thức chưa chắc đủ để quyết định nhãn.** Kiểm tra format, độ dài và từ có trong review giúp loại lỗi rõ ràng, nhưng chưa xác nhận evidence giữ đúng ý đánh giá. Một cụm có thể mô tả mùi hoặc vị mà không thể hiện người viết thích hay không thích; rút ngắn cũng có nguy cơ làm mất phủ định, mức độ hoặc điều kiện. Với SAME, hai review có thể được đánh giá tương đương, hoặc chỉ mô tả những đặc tính khác nhau mà không xác lập ưu tiên. Vì vậy, Student cần học cách so sánh theo ngữ cảnh, không chỉ nhận diện từ khóa. Đây là những rủi ro cần kiểm tra; chưa coi chúng là nguyên nhân đã được chứng minh cho toàn bộ mức giảm F1.

**Vấn đề 2 — Học sinh evidence chưa bảo đảm biết dùng evidence để phân loại.** Rationale học hai task riêng: reviews → labels và reviews → evidence. Chúng cùng cập nhật Student nhưng không buộc quyết định nhãn phải dựa vào evidence. Label-First kết hợp hai phần trong một target, song causal LM sinh labels trước nên chưa nhìn thấy evidence phía sau khi quyết định. Do đó, cải thiện khả năng tái tạo evidence có thể chưa chuyển thành cải thiện F1. Thêm evidence còn tăng lượng supervision và compute, nên cần phân biệt lợi ích từ nội dung Teacher với lợi ích từ được train thêm.

**Hướng 1 — Dùng GPT để cải thiện supervision từ phía Teacher.** Thử thay Qwen8B/14B bằng GPT, với kỳ vọng chọn được những cụm ngắn nhưng giữ rõ đánh giá và quan hệ ngữ cảnh hơn. Teacher vẫn nhận Gold, nên cần tránh chỉ chọn chi tiết thuận với nhãn và bỏ thông tin đối lập. Bộ 06/11 bổ sung recheck ở session độc lập để đánh giá evidence, không sửa output hoặc Gold. Câu hỏi nghiên cứu là: **Teacher có khả năng phân tích tốt hơn và evidence được audit có thực sự giúp Student học tốt hơn không?** Không mặc định Teacher mạnh hơn sẽ tạo Student tốt hơn.

**Hướng 2 — Dùng bridge để cải thiện cách Student học từ supervision.** Trên nền V4, bổ sung task reviews + Teacher evidence → bốn Gold labels. Mục tiêu là dạy mối liên hệ giữa chi tiết được trích và quyết định so sánh, bên cạnh hai task ban đầu. Khi val/test, Student vẫn chỉ nhận reviews; giả thuyết là liên kết học được có thể chuyển sang khả năng phân loại không cần Teacher. Đánh đổi là thêm training updates và khác biệt context giữa bridge train với inference. Vì vậy, cần thử số mẫu/trọng số vừa phải và chưa quy mọi mức tăng F1 cho riêng bridge.

Hai hướng bổ sung cho nhau: **GPT cải thiện thông tin được cung cấp; bridge cải thiện cách Student sử dụng thông tin đó.** Kết quả bên dưới kiểm tra từng giả thuyết, thay vì xem số mẫu hợp lệ hay độ mạnh của Teacher là bằng chứng đủ cho hiệu quả distillation.

## 2. Bridge: nối evidence với nhãn — V6.1

Giữ các task của V4, bổ sung một số mẫu theo luồng:

```text
Train bổ sung: 2 reviews + Teacher evidence → Student → 4 Gold labels
Val/test:      2 reviews                   → Student → 4 labels
```

Bridge tạo liên kết trực tiếp giữa evidence và nhãn, thay vì chỉ yêu cầu Student tái tạo evidence. Teacher evidence **chỉ được cung cấp khi train**, không đưa vào val/test. `task_scale` là hệ số loss của mỗi bridge example.

**Kết quả cùng Teacher Qwen8B V4/P6**, giữ tỷ lệ task chính trước bridge ở 70% label-only:

| Cấu hình | Test F1 |
|---|---:|
| V4, chưa có bridge | 0.6722 |
| V6.1, bridge 256 mẫu × 0.1 | 0.6810 |
| V6.1, bridge 256 mẫu × 0.5 | 0.6898 |
| V6.1, bridge 512 mẫu × 0.1 | **0.6931** |
| V6.1, bridge 512 mẫu × 0.5 | 0.6832 |

**Kết luận:** bridge có tín hiệu tích cực; cấu hình 512 × 0.1 cao hơn V4 **2,09 điểm %**. Tuy nhiên, tăng scale lên 0.5 lại giảm F1. Chưa chứng minh riêng tác dụng của evidence: bridge cũng tăng số optimizer updates (1.779 → 1.971 ở cấu hình 512 mẫu), chưa có matched Gold-replay control tương ứng.

## 3. Chuyển sang Teacher inference bằng GPT

GPT nhận **hai reviews + Gold labels**, sinh evidence ngắn cho từng aspect và từng phía review; không fine-tune Teacher, không thay Gold. Đã hoàn tất bộ GPT đầu tháng 11 và bộ cải tiến ngày 06/11, mỗi bộ đủ **3.320 pairs**.

Bộ 06/11 tăng chú trọng kiểm từng review độc lập, giữ đánh giá/phủ định/điều kiện và tránh ép evidence theo Gold. Hoàn tất **67 batch sinh evidence + 67 batch recheck**; recheck chỉ đánh giá, không sửa output. Có **3.312 mẫu qua kiểm tra cấu trúc/grounding**, trong đó **2.842 High** đạt PASS ở cả tám phía review/aspect. Format đưa vào Student vẫn giữ như trước; High không đồng nghĩa chắc chắn hữu ích cho học nhãn.

**Đối chiếu cùng V3.1 Rationale, 900 evidence pairs, loss weight 1.0:**

| Teacher | Best validation F1 | Test F1 |
|---|---:|---:|
| Qwen8B V4/P6 | 0.6933 | 0.6911 |
| GPT đầu tháng 11 | **0.6953** | **0.6930** |
| GPT 06/11, có recheck | 0.6941 | 0.6827 |

Với GPT đầu tháng 11, **V6.1 Rationale đạt 0.7022** (bridge 512 × 0.1; label fraction 0.65), còn **V3 Label-First đạt 0.6974**. Đây là các kết quả đáng chú ý, nhưng khác cấu hình nên không dùng để kết luận riêng tác dụng của việc đổi Teacher.

**Kết luận:** GPT chưa cải thiện đồng đều. Audit giúp kiểm soát supervision, nhưng chưa chuyển thành F1 tốt hơn ở run mới. Tăng coverage cũng chưa bảo đảm tốt hơn: V3.1 trên GPT đầu tháng 11 tăng từ 900 lên 1.660 evidence pairs thì F1 giảm **0.6930 → 0.6846**.

## 4. Kết luận chung và bước tiếp theo

Ba tuần qua đã chuyển trọng tâm từ **“sinh được evidence”** sang **“evidence có giúp học nhãn không”**, qua Teacher GPT, audit độc lập, bridge và V3.1 giữ đủ 3.320 pair records để kiểm soát số updates. V3.1 vẫn tốn thêm compute cho evidence task; không coi đây là ngân sách tính toán bằng nhau với Gold-only.

Hướng có tín hiệu hiện tại là **bridge với trọng số vừa phải**; điểm chưa giải quyết là chất lượng evidence được kiểm tra chưa phản ánh trực tiếp ích lợi cho Student. Các run mới đã chuẩn bị trên GPT 06/11: **V6.1 Rationale fraction0.65/bridge512×0.1**, **V3.1 Rationale K1660/weight1** và **V3.1 Label-First K900/weight1**. Chúng lần lượt kiểm tra bridge, coverage và cách kết hợp supervision. Kết quả hiện tại chủ yếu một seed, chưa đủ khẳng định cải thiện có ý nghĩa thống kê.

*Số liệu đối chiếu từ metrics, validation history và manifests của các run đã tải trong workspace; không tính các run mới chưa chạy hoặc artifact trùng lặp.*

---

## 5. Cập nhật 14/11/2026 — Đối chiếu kiểm soát `V3.0.0` & `V3.1.0` (GPT0611 vs Teacher8B V4/P6)

> Bảng tổng hợp chính: [SUMMARY_EXPERIMENT_RESULTS.md](../SUMMARY_EXPERIMENT_RESULTS.md).

Đợt 14/11 chạy đối xứng hai nguồn Teacher (`GPT0611` vs `Teacher8B V4/P6`) trên cùng runtime chuẩn hóa (`Qwen3-1.7B`, QLoRA `r=16/α=32`, eff. batch `8`, 3 epochs, seed 42):

| Cặp so sánh | GPT0611 (Test F1 / Val F1) | Teacher8B P6 (Test F1 / Val F1) | Chênh lệch (Test) |
|---|---:|---:|---:|
| `V3.0.0` Label-First (`k2213` vs `k1275`) | **0.6930** / 0.6803 | 0.6640 / 0.6820 | **+2.90 pts** |
| `V3.1.0` Label-First (`k1200/w1` matched) | **0.6835** / 0.6928 | 0.6593 / 0.6815 | **+2.42 pts** |
| `V3.1.0` Rationale (`k1660` vs `k1275`, `w1`) | **0.6931** / 0.6975 | 0.6730 / 0.6785 | **+2.01 pts** |

- **Kết luận**: Trên runtime thống nhất, `GPT0611` vượt `Teacher8B V4/P6` nhất quán `+2.0` đến `+2.9 pts` trên cả 3 cặp (đặc biệt cải thiện `palate` và `taste`), khẳng định chất lượng evidence GPT0611 đủ để làm nguồn Teacher chuẩn cho các đợt `V3.2–V3.4` và `V8/V9` sau đó.
- **Lưu ý khác**: Run `V6.1 Label-First` (01/11) chỉ hoàn tất một phần (`partial`) nên không đưa vào bảng chính.

## Đợt tải 24/11/2026 — V6.2 Rationale Bridge512×0.1 (`sv373179258`)

- Kernel `nguynnguynhung/sudo-student-rationale-v6-2-bridge-512-0-1`: COMPLETE; version verified consistently in authenticated session-output `/kf/373179258/` file URLs.
- Artifact: `distillation/results/student/student-qwen3-1.7b-v6.2-rationale-bridge512-s0p1-gpt0611-k5gated-2026-11-24-sv373179258/`.
- Settings: Qwen3-1.7B, seed42, 2×Tesla T4, NF4/FP16; LoRA16/32/dropout0.05, batch1/GPU × accumulation4; swap augmentation and intra-run soup enabled. 4 epochs; LR1.5e-4, warmup3%, label smoothing0.05, lambda_e1.0, lambda_loc0; Bridge512 pairs × task_scale0.1; input/total caps2304/2816.
- 3,320 Gold pairs/epoch; selected High=1660, Low=0; bridge ID hash `f7251e03aa63e5ecf9fe4119d263c36974095adbfcd8d43eab99d868b8d65dbf`.
- Training completed 4 epochs; selected best-validation epoch **3**, validation macro-class F1 **0.683014**, test **0.695683**, exact **0.358537**. Soup was evaluated but not selected.
- Validation history: 1=0.654632, 2=0.668259, 3=0.683014, 4=0.682076, soup=0.682547.
- Test aspects: appearance=0.690977, aroma=0.729931, palate=0.656132, taste=0.695323. Test410 records /1,640 labels, 0 invalid; evaluator/MISSING semantics unchanged.
- Successful optimizer updates **1660/1660**, GradScaler skips=0. Retained **70** files including one best checkpoint (adapter + head + tokenizer), reports, predictions, manifests, audit and logs. Excluded non-selected weights, optimizer/RNG state, tensor caches and generated worker files.
- Artifact checks: best checkpoint metadata agrees with validation history/training key; safetensors payload length and head ZIP container checked; SHA256 of every retained file recorded in download_provenance.json. Adapter identity hashes also match the test evaluation record.

## Đợt tải 28/11/2026 — V6.3 Self-Bridge Two-Stage (`sv375130245`)

- Kernel: `nguynnguynhung/sudo-student-self-bridge-v6-3-two-stage` (`scriptVersionId=375130245`) — **COMPLETE (100%)**, `0` invalid.
- Artifact: `distillation/results/student/student-qwen3-1.7b-v6.3-selfbridge-twostage-gpt0611-semantic-2026-11-28-seed42-sv375130245/` (`515.9 MB`, giữ `stage1_full/checkpoints`, `stage2_bridge/checkpoints`, toàn bộ OOF/Val/Test student evidence JSONLs, metrics, predictions, logs; bỏ `resume/` optimizer states, `prepared/` và OOF fold checkpoints).
- Pipeline: Stage 1 (3-fold OOF Extractor + full Extractor FP16 Soup `e2.0/e2.5/e3.0`, `teacher_used_at_generation=false` trên 420 Val & 410 Test) → Stage 2 Bridge Classifier (3 epochs, `seed=42`, `Qwen3-1.7B` rev `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`).
- Validation selection: `e2.0 = 0.6431`, `e2.5 = 0.6553`, **`e3.0 = 0.6940`** (selected, Exact `0.4071`, `R1=0.7121`, `R2=0.7237`, `SAME=0.6460`), `soup = 0.6695`.
- Test (`e3.0` + Sym-TTA): **Macro-Class F1 `0.6863`**, Exact `0.3561` | `R1=0.7273`, `R2=0.6974`, `SAME=0.6343` | `App=0.7047`, `Aro=0.7270`, `Pal=0.6210`, `Tas=0.6770` (`0` invalid).
- So sánh nhanh: Val rất cao (`0.6940`, Exact `0.4071`) và đứng #2 đợt 28/11 (sau `V3.9` `0.6925`), nhưng Test (`0.6863`) thấp hơn `V6.2 Bridge512×0.1` (`0.6957`, `-0.94 pts`), chủ yếu hụt ở `Palate` (`0.6210` vs `0.6561`) và `SAME` (`0.6343`).

## Rollback Archive — `SUDO_Student_Rationale_V6_2_Bridge_SwapSoup.ipynb`
- **Đợt 24/11 (`sv373179258`, Val `0.6830`, Test `0.6957`)**: `OUTPUT_DIR='/kaggle/working/student_v6_2_bridge512_s0p1_4ep'`, `epochs=4`, `lr=1.5e-4`, `warmup_ratio=0.03`, `lora_r=16/α=32/drop=0.05`, `weight_decay=0.01`, `EVIDENCE_LOSS_WEIGHT=1.0`, `LABEL_SMOOTHING=0.05`, `LOCALIZATION={"lambda_loc":0.0}`, `BRIDGE={"pairs":512,"task_scale":0.1,"seed":42}`, `SWAP_AUGMENTATION=True`, `LORA_SOUP=True`.
- **Đợt 28/11 (đã hoàn tất — tải 29/11)**: `twinhter/sudo-student-rationale-v6-2-bridge-512-0-1-swa` | `OUTPUT_DIR='/kaggle/working/student_v6_2_bridge512_s0p15_loc0p1_ls0_4ep'`, `epochs=4`, `lr=1.5e-4`, `warmup_ratio=0.03`, `lora_r=16/α=32/drop=0.05`, `weight_decay=0.01`, `EVIDENCE_LOSS_WEIGHT=1.0`, `LABEL_SMOOTHING=0.0`, `LOCALIZATION={"projection_dim":128,"lambda_loc":0.1,"rho":0.1}`, `BRIDGE={"pairs":512,"task_scale":0.15,"seed":42}`, `SWAP_AUGMENTATION=True`, `LORA_SOUP=True`.
  - Artifact: `distillation/results/student/student-qwen3-1.7b-v6.2-rationale-bridge512-s0p15-loc0p1-ls0-gpt0611-k5gated-2026-11-29-seed42/` (`106.0 MB`; giữ `checkpoint-best-soup`, metrics, predictions, reports, audits & logs).
  - Val (`420` pairs): `e1=0.6520`, `e2=0.6886`, `e3=0.6838`, `e4=0.6891`, **`soup=0.6913`** (selected, Exact `0.3762`).
  - Test (`410` pairs, `soup`): **Macro F1 `0.6897`** (`-0.60 pts` vs `V6.2` 24/11 `0.6957`), Exact `0.3488`, Invalid `0` | `R1=0.7253, R2=0.7067, SAME=0.6372` | `App=0.6980, Aro=0.7314, Pal=0.6385, Tas=0.6817`.
- **Đợt 29/11 (đã hoàn tất — tải 29/11)**: `twinhter/sudo-student-rationale-v6-2-29-11` | `OUTPUT_DIR='/kaggle/working/student_v6_2_bridge1024_s0p20_ew0p35_lora32_3ep'`, `epochs=3`, `lr=1.0e-4`, `warmup_ratio=0.06`, `lora_r=32/α=64/drop=0.10`, `weight_decay=0.02`, `lambda_e=0.35`, `LOCALIZATION={"projection_dim":128,"lambda_loc":0.0,"rho":0.1}`, `BRIDGE={"pairs":1024,"task_scale":0.20,"seed":42}`, `SWAP_AUGMENTATION=True`, `LORA_SOUP=True`, `gold_k5_mention_gating=True`.
  - Artifact: `distillation/results/student/student-qwen3-1.7b-v6.2-rationale-bridge1024-s0p20-ew0p35-lora32-3ep-gpt0611-k5gated-2026-11-29-seed42/` (giữ `checkpoint-best-soup` `e2.0/e2.5/e3.0`, metrics, predictions, reports, audits & logs; `1245/1245` updates, `0` GradScaler skips).
  - Val (`420` pairs): `e1=0.6644`, `e2=0.6904`, `e3=0.6862`, **`soup=0.6996`** (selected, Exact `0.4000`, `0` invalid).
  - Test (`410` pairs, `soup`, `458.7s`, VRAM peak `1.73/3.19 GB`): **Macro F1 `0.6906`** (`-0.51 pts` vs `V6.2` 24/11 `0.6957`, `+0.09 pts` vs `V6.2` 28/11 `0.6897`), Exact `0.3585`, Invalid `0` | `R1=0.7250, R2=0.7025, SAME=0.6443` | `App=0.7082, Aro=0.7197, Pal=0.6607, Tas=0.6713`.



