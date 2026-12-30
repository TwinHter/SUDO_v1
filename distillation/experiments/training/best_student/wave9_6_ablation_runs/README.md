# Wave 9 — Hoàn thiện ablation 1.7B, Train Swap OFF

Trạng thái 12/12/2026: **đã tải và curate Run35/36/38/39/40; còn Run37 chưa có kết quả**. Run35 s42 chọn epoch2, Val0.6869/Test0.6818/Exact0.3244; Run36 s123 chọn epoch3, Val0.6926/Test0.7081/Exact0.3512. Run39 EW1.0 s2026 chọn epoch2, Val0.6891/Test0.6989/Exact0.3659; đã có đối chứng Run38. [Kết quả và audit](../../../../results/reports/runs/2026-12_v3_9_best_student_ablations.md#13-wave-9--run3536-noformat--noswap-tải-12122026). Theo yêu cầu mới, Run39 thử **EW=1.0**; Run40 thay thử giảm LR bằng **Main không Swap seed42** để lấp đối chứng còn thiếu. Giữ LR2e-4 cho cả6. Chưa chuyển sang 0.6B vì cấu hình 1.7B hiện tại chưa đủ ablations ba seed.

Cố định `pw=0.90`, `p_w=0.5`, nhãn semantic 1-token `First/Second/Same/Missing`, **Train Swap OFF**, **Sym-TTA ON**. EW1.0 là biến thể thăm dò; Main vẫn EW0.5.

| Notebook | Thay đổi | Seed | Format weight | Evidence weight | Learning rate | Đối chứng không Swap cùng seed |
|---|---|---:|---:|---:|---:|---|
| [Run35](Run35_V39_Sem1Tok_NoFormatNoSwap_PW09_PWeight05_17B_s42.ipynb) | Bỏ standalone format CE | 42 | 0.0 | 0.5 | 0.0002 | Run40 |
| [Run36](Run36_V39_Sem1Tok_NoFormatNoSwap_PW09_PWeight05_17B_s123.ipynb) | Bỏ standalone format CE | 123 | 0.0 | 0.5 | 0.0002 | — |
| [Run37](Run37_V39_Sem1Tok_NoFormatNoSwap_PW09_PWeight05_17B_s2026.ipynb) | Bỏ standalone format CE | 2026 | 0.0 | 0.5 | 0.0002 | Run38 |
| [Run38](Run38_V39_Sem1Tok_NoSwapReference_PW09_PWeight05_17B_s2026.ipynb) | Mốc Main không Swap | 2026 | 0.05 | 0.5 | 0.0002 | — |
| [Run39](Run39_V39_Sem1Tok_NoSwapEW1_PW09_PWeight05_17B_s2026.ipynb) | Tăng evidence weight lên 1.0 | 2026 | 0.05 | 1.0 | 0.0002 | Run38 |
| [Run40](Run40_V39_Sem1Tok_NoSwapReference_PW09_PWeight05_17B_s42.ipynb) | Bổ sung Main không Swap seed42 | 42 | 0.05 | 0.5 | 0.0002 | — |

Run35 so với Run40 chỉ khác format weight ở seed42. Run37/39 so với Run38 chỉ khác format weight hoặc evidence weight ở seed2026. Run35/38/39/40 đã có kết quả; Run37 chưa có kết quả. Run36 còn thiếu Main không Swap seed123 ở FTW0.05/EW0.5.

## Phạm vi chính xác của ablation format

Tên file `NoFormat` được giữ để dùng các link hiện tại; ý nghĩa thực nghiệm là **bỏ standalone format-token cross-entropy**, tức term `FORMAT_TOKEN_WEIGHT * format_ce` trên nhóm `groups == -1`. Không gọi thí nghiệm này là “bỏ mọi format”, “bỏ toàn bộ supervision định dạng” hoặc “kiểm tra tự sinh output tự do”.

| Thành phần | Baseline FTW0.05 | Ablation FTW0 |
|---|---|---|
| Prompt yêu cầu dòng nhãn chuẩn | Giữ | Giữ giống baseline |
| Target và teacher-forcing với token cấu trúc | Giữ | Giữ giống baseline |
| Standalone format CE: aspect prefixes, dấu phân cách ngoài evidence lines, marker/EOS thuộc nhóm -1 | Có gradient từ term này | Đóng góp gradient của riêng term này bằng0 |
| Evidence CE trên toàn dòng `aspect: Review 1: … \| Review 2: …` | Giữ | Giữ, gồm cả boilerplate trong dòng |
| Inference nạp sẵn aspect prefixes rồi chấm4 token nhãn | Giữ | Giữ giống baseline |

Prompt/template/decoder phải giống nhau để đo riêng term loss. Xoá chúng chỉ trong nhóm ablation sẽ đồng thời thay bài toán và giao thức đánh giá. Format CE vẫn được tính để log khi FTW0; tính giá trị chẩn đoán không đồng nghĩa term đó đóng góp gradient. Các token cấu trúc vẫn có thể nhận ảnh hưởng gradient qua decision/evidence objectives khi làm context hoặc nằm trong evidence groups.

F1/Exact ở đây đánh giá **chọn nhãn bằng decoder có ràng buộc**. `invalid_count=0` có thể đạt theo cấu trúc decoder, không chứng minh model tự sinh đúng format khi dùng `generate()` tự do. Tắt format CE vẫn có thể đổi F1 do các objectives dùng chung tham số LoRA/representations; không có bảo đảm kết quả phải giữ nguyên. Không đổi prompt/masks/inference của sáu notebook để tránh mở một ablation khác.

Nếu sau này muốn đo khả năng tự sinh định dạng hoặc loại mọi CE trên boilerplate, cần thiết kế một nhóm khác với baseline/giao thức nhất quán. Đó không phải phạm vi của Wave9 hiện tại.

Giảm LR có thể dùng để khảo sát cập nhật thận trọng hơn hoặc độ ổn định, nhưng chưa có bằng chứng LR2e-4 hiện tại là vấn đề cần ưu tiên. Vì mục tiêu là hoàn thiện đối chứng và ba seed, slot LR1e-4 đã được thay bằng Main seed42; không mở thêm grid LR trong đợt này.

## Rà độ phủ 1.7B trước khi chuyển 0.6B

Đối chiếu manifests local hoàn tất ngày12/12/2026: Main Run20/26/34 và Gold-Only Run33/31/32 đủ seed42/123/2026 **nhưng đều Train Swap ON**. Run17/22 không Swap dùng p_w1.0. Những kết quả đó được giữ nguyên làm lịch sử và không lấp ô cho recipe NoSwap/p_w0.5.

| Nhóm tại pw0.90/p_w0.5, semantic 1-token, Swap OFF | Đã có kết quả | Đã chuẩn bị trong Wave9 | Còn thiếu sau khi chạy thành công Wave9 |
|---|---|---|---|
| Main, FTW0.05/EW0.5 | 2/3 seed: Run40 s42, Run38 s2026 | — | s123 |
| NoFormat, FTW0/EW0.5 | 2/3 seed: Run35 s42, Run36 s123 | Run37 s2026 chưa có kết quả | 0 seed nếu Run37 hoàn tất |
| EW1.0 thăm dò, K1660/FTW0.05 | 1/3 seed: Run39 s2026 | — | s42/s123 nếu đưa EW1.0 vào bảng so sánh ba seed |

Chưa thể coi bảng ablation 1.7B theo recipe mới là hoàn tất. Main NoSwap seed123 đã chuẩn bị ở Run41. Gold-Only Swap ON đã đủ ba seed Run33/31/32; không chạy lại Gold-Only, các biến thể NoSwap Run42–44 đã hủy. Với các ablations loss/encoding khác trong họ V3.9 cũ, báo cáo “đủ6/6 runs” chỉ nói đủ một wave lịch sử, không có nghĩa mọi nhánh đều đủ ba seed ở recipe hiện tại. Nhánh nào dùng cho kết luận paper phải được đối chiếu đúng điều kiện và seed; không tự mở lại grid pw/p_w hoặc đổi bộ nhãn đã chốt.

Sym-TTA có thể được so với original-only trên cùng checkpoint thông qua metrics/predictions đã xuất, không nhất thiết tốn thêm một training run; cần kiểm tra artifacts sau khi có kết quả Main mới. Chỉ ưu tiên chuẩn bị scaling0.6B sau khi phần1.7B cần báo cáo đã hoàn tất; chưa tạo hoặc launch0.6B trong đợt này.

## Chạy trên Kaggle

Import riêng notebook mới, bật **GPU T4 ×2 + Internet**, attach hai dataset rồi **Run All**:

- [nhphuoc/data-training](https://www.kaggle.com/datasets/nhphuoc/data-training)
- [nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126](https://www.kaggle.com/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126), bản raw, không dùng K5-gated.

Settings đã điền trực tiếp đường dẫn Gold `/kaggle/input/datasets/nhphuoc/data-training` và Teacher `/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl`. Không cần checkpoint cũ hoặc upload helper. Dùng link mới phía trên, đặc biệt Run39/40 đã đổi tên và output:

| Run | OUTPUT_DIR |
|---|---|
| Run35 | `/kaggle/working/best_student_w9_r35_nofmt_noswap_pw09_p05_s42` |
| Run36 | `/kaggle/working/best_student_w9_r36_nofmt_noswap_pw09_p05_s123` |
| Run37 | `/kaggle/working/best_student_w9_r37_nofmt_noswap_pw09_p05_s2026` |
| Run38 | `/kaggle/working/best_student_w9_r38_noswap_ref_pw09_p05_s2026` |
| Run39 | `/kaggle/working/best_student_w9_r39_noswap_ew1_pw09_p05_s2026` |
| Run40 | `/kaggle/working/best_student_w9_r40_noswap_ref_pw09_p05_s42` |

## Cấu hình chung và trạng thái kiểm tra

- Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, NF4 QLoRA r16/alpha32/dropout0.05.
- `LABEL_ENCODING="1token_semantic"`, tokens ` First`, ` Second`, ` Same`, ` Missing` có leading space. `DECISION_LOSS_MODE="4logit"`: Presence BCE + hard3-class CE; pw0.90/p_w0.5/LDW3; SAME margin, label smoothing và localization tắt.
- K1660, Teacher raw GPT0611, selection seed42, aspect weights1/1/0.4/0.75; K5/Soup tắt. Run39 giữ nguyên quota/selection, chỉ tăng EW0.5→1.0 so với Run38.
- 3epochs, LR2e-4, 3.320 Gold pairs/epoch, batch1×accum4×2 GPU DDP=effective batch8; 415 attempted updates/epoch, 1.245 tổng. Train dùng thứ tự reviews gốc.
- Input/total limits2048/2560, không truncate; số đo Main Run34 cũ max input1362/max total1533. Preparation notebook mới kiểm tra lengths trước training.
- Best chọn bằng Val F1, tie-band0.001 rồi Exact/later epoch; RUN_TEST=True/PREPARE_ONLY=False. Val/Test chỉ nhận reviews.

NoFormat vẫn giữ token cấu trúc làm ngữ cảnh; format CE có thể xuất hiện trong logs dù hệ số tối ưu bằng0. Run38/39/40 giữ format0.05. Cả6 train mới từ cùng base model.

Builder: [build_wave9_6_ablation_runs.py](../../../resources/build_wave9_6_ablation_runs.py).

```bash
/opt/anaconda3/bin/python distillation/experiments/resources/build_wave9_6_ablation_runs.py
```

Đã compile tĩnh từng code cell và exact exported worker, capture đủ8 roles, đối chiếu settings/nhãn/runtime hashes và output riêng. Outputs rỗng, execution counts=None. Đây là kiểm tra trước khi chạy; không chạy unit tests, smoke, model hoặc training local. Run35/36/39 hiện đã có kết quả Kaggle như đầu tài liệu.

## Review độc lập — 12/12/2026

Theo yêu cầu người dùng, reviewer **GPT-6.1-sol, reasoning Max** audit read-only cả6 notebooks và builder; agent chính đọc code và đối chiếu các phát hiện trước khi sửa. Verdict **READY trong phạm vi kiểm tra tĩnh**; không có P0/P1 hay lỗi runtime mới được chứng minh. Không dùng verdict này như xác nhận GPU/Kaggle/F1.

| Hạng mục | Kết quả và bằng chứng |
|---|---|
| Notebook/worker | 54 code cells và6 exact exported workers compile; đủ8 capture roles, hash metadata khớp, outputs rỗng/execution counts=None. Code runtime giữ nguyên so với Main Run34. |
| Prompt/nhãn | Cùng prompt ở train/inference; nhãn ` First/ Second/ Same/ Missing` giữ nguyên. Inference chỉ nhận reviews, không chèn query Gold/Teacher evidence. Câu Missing có parenthetical và RULES “If either … choose Missing”; sửa lại wording là tùy chọn, không cần tạo prompt drift trong đợt này. |
| Loss/masks | Decision lấy logits tại t−1 cho token t, tính FP32; bốn aspect được mean. Format/evidence reductions tách riêng nên FTW0 không rescale các term còn lại. Evidence groups bao trọn dòng, như phạm vi đã nêu trên. |
| Teacher forcing/inference | Evidence nằm sau labels trong causal training; inference không nhìn future evidence hoặc held-out Gold. Decoder chấm4 label tokens và chèn aspect boilerplate; Sym-TTA map R1/R2 và đồng bộ lịch sử. Original-only có lịch sử/cache riêng. |
| Cấu hình và cặp đối chứng | TrainSwap OFF đi tới cfg/vòng train; pw0.90/p_w0.5, K1660, selection seed42, LR2e-4/3epochs đúng. Run35/40 và37/38 chỉ khác FTW; Run39/38 chỉ khác EW (ngoài OUTPUT_DIR). Run36 còn thiếu Main không Swap seed123. |
| DDP/update budget | 3.320 pairs/epoch, không drop/nhân đôi; batch1×accum4×2 GPU=8, 415 attempted updates/epoch×3=1.245. Gradient normalization bù DDP averaging; nonfinite skip đồng bộ giữa ranks và được log riêng. |
| Checkpoint/evaluation | Chỉ dùng Val macro-class F1, tie-band0.001 rồi Exact/later epoch; Test sau selection. Các candidates cùng merged-FP16 evaluation. |
| Provenance/cache | Model revision pin, loss/seed/data/selection/source hashes và swap policy nằm trong training identity; cache khác key bị chặn. Không implicit restart/resume khi interrupted training. Các output paths riêng; dependency constraints có khoảng phiên bản nên không phải môi trường bitwise-pinned. |

**Sửa sau review:** làm rõ phạm vi standalone format CE trong markdown mở đầu của cả6 notebook, notebook metadata `format_loss_contract`, builder và tài liệu. Giữ nguyên mọi executable code cell, prompt, target, group masks, loss formula, decoder và settings. Không có cơ sở từ static review để sửa các phần đó hoặc dự đoán F1.

**Review lại sau sửa:** cùng reviewer GPT-6.1-sol Max đã đọc bản cuối và xác nhận P2 được xử lý, verdict READY (static). Cả54 executable code cells gồm settings không đổi so với trước sửa; metadata hashes/contract weights và markdown mới khớp cả6 notebook. Không còn lỗi cụ thể cần sửa được phát hiện trong phạm vi audit này.

Tham chiếu code resource đã đối chiếu nguyên văn với cell16 của cả6 notebook (cell16 có offset+73 dòng): [encode/masks](../../../resources/student_label_first_clean.py#L250), [loss](../../../resources/student_label_first_clean.py#L341), [decode](../../../resources/student_label_first_clean.py#L877), [training/DDP](../../../resources/student_label_first_clean.py#L1058), [Val selection](../../../resources/student_label_first_clean.py#L1195). Runtime thực thi nằm trong notebook, không cần upload resource này.

Giới hạn: chưa chạy tokenizer/model, tests/smoke, cài dependencies, network hoặc GPU. Token boundaries/lengths, actual mounts, package compatibility và VRAM/DDP trên Kaggle vẫn cần được xác nhận bởi preparation/training khi Run All.
