# Hợp đồng implementation

## Data và target

Train3320/Val420/Test410 pairs; giữ nguyên Gold/splits/preprocessing. Không dùng
review Rate columns làm nhãn. Aspect order: appearance → aroma → palate → taste.
R1/First = Review1 tốt hơn; R2/Second = Review2 tốt hơn; Same = đủ evidence ở cả hai
và không có ưu tiên rõ; Missing = ít nhất một review thiếu evidence cho aspect.

Prompt train/inference dùng chung `clean_system` và `clean_prompt`. Input chỉ có
reviews. Ví dụ target để minh hoạ format (nhãn thực phụ thuộc Gold):

```text
appearance= First aroma= Second palate= Same taste= Missing
<EVIDENCE>
appearance: Review 1: <source chunks or NONE> | Review 2: <source chunks or NONE>
aroma: Review 1: <source chunks or NONE> | Review 2: <source chunks or NONE>
palate: Review 1: <source chunks or NONE> | Review 2: <source chunks or NONE>
taste: Review 1: <source chunks or NONE> | Review 2: <source chunks or NONE>
```

Chỉ K1660 train pairs có khối evidence. Các chunks grounded trong review nguồn;
không tạo evidence giả. GoldOnly K0/EW0 chỉ có dòng nhãn. Hai nhóm cùng Gold labels.

## Loss chính xác

Đặt z=(z_First,z_Second,z_Same,z_Missing); A={First,Second,Same}; a=1 nếu Gold∈A.

```text
q = sum_{c∈A} exp(z_c) / sum_{c∈A∪{Missing}} exp(z_c)
r_y = exp(z_y) / sum_{c∈A} exp(z_c)
ell_decision = p_w * [-pw*a*log(q) - (1-a)*log(1-q)] - a*log(r_y)
L_decision = mean ell_decision trên 4 aspect
L = 3*L_decision + 0.05*L_format + 0.5*L_evidence
```

Hạng cuối của ell bằng0 khi Missing; hard targets, margin0. pw0.9 chỉ nhân positive
Active term, p_w0.5 nhân toàn Presence BCE. Active gồm cả Same. Tăng pw ở logits cố
định tăng phạt goldActive bị bỏ sót; không bảo đảm learned FN giảm đơn điệu.

- Decision token mask nhóm -2; causal logits lấy vị trí t−1, chỉ bốn label logits.
- Format là mean full-vocabulary CE trên nhóm -1.
- Evidence là `(1/4) Σ_aspect w_aspect * mean_CE(tokens thuộc nhóm aspect)`;
  weights1/1/0.4/0.75. Không có nhóm token thì đóng góp0.
- Evidence groups0..3 chứa **cả dòng evidence**, gồm boilerplate và newline đã gán.
- Các term được reduce riêng. Hệ số không phải tỷ lệ phần trăm token/loss.
- NoFormat35–37 chỉ đổi0.05→0; EW1 run39 chỉ đổi0.5→1.0. Không đổi prompt/mask/
  teacher-forcing/decoder. Format CE có thể vẫn được tính để log khi hệ số0.

## Inference Lockstep Sym-TTA

Chạy hai nhánh (R1,R2)/(R2,R1). Mỗi aspect, ánh xạ First↔Second ở nhánh đảo,
giữ Same/Missing, lấy trung bình **raw logits**, rồi chốt một nhãn. Nạp nhãn đó
vào lịch sử nhánh gốc và nhãn đã swap vào nhánh đảo, rồi đi aspect kế tiếp.
Hai nhánh chia sẻ lịch sử quyết định đồng bộ. Không mô tả là arithmetic mean
probabilities. Không dùng Gold/Teacher của Val/Test làm lịch sử.

Decoder nạp sẵn aspect prefixes và chấm bốn token semantic. Artifacts trả nhãn
R1/R2/SAME/MISSING cho evaluator. Invalid0 nhờ decoder không chứng minh free-form
format generation; symmetry không chứng minh accuracy. Không hứa bất biến tuyệt
đối ngoài điều kiện số học/tie-handling của implementation.

## Train, selection, metric

- Qwen/Qwen3-1.7B revision70d244cc86ccca08cf5af4e1e306ecf908b1ad5e.
- NF4 QLoRA r16/alpha32/dropout0.05, 3 epochs, LR2e-4, warmup0.03, weight decay0.01.
- T4×2 DDP, batch1×accum4 mỗi GPU = effective batch8; 415 attempted updates/epoch,
  1245 tổng. Successful updates có thể thấp hơn khi scaler skip; đọc manifest.
- Selection seed42 tách training seed; K1660 MILP balanced High-priority rawGPT0611.
- Input/total token limits2048/2560; không tự truncate hoặc đổi budget.
- Chọn Val Macro-Class F1; tie-band0.001 so với max, rồi Val Exact, rồi epoch muộn.
  Sau chọn chạy Test (`RUN_TEST=True`). Không chọn lại checkpoint bằng Test.
- Macro-Class F1 trung bình R1/R2/SAME; Missing/Missing loại khỏi metric này,
  mismatch Missing vẫn góp FP/FN. Pair Exact yêu cầu đúng đủ4 aspect, gồm Missing.

Nguồn cần mở khi sửa: `student_label_first_clean.py` (clean_system, clean_prompt,
clean_encode, metric_decision_loss, CleanDecisionModel.forward, clean_decode_pair,
select_best_checkpoint, launch_clean_label_first) trong `distillation/experiments/resources/`.
