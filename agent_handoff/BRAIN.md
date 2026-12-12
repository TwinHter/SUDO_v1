# Bộ nhớ quyết định SUDO

## Mục tiêu đang dùng

So sánh hai beer reviews của cùng người viết trên appearance, aroma, palate, taste.
Hướng đang chốt là distillation Label-First V3.9 Best Student với auxiliary Teacher
evidence lúc train; inference chỉ nhận reviews và sinh/chấm nhãn theo bốn aspect.

## Quyết định đã chốt

- Nhãn model là ` First`, ` Second`, ` Same`, ` Missing` (leading space, đúng hoa/thường).
  Kết quả evaluator vẫn dùng `R1/R2/SAME/MISSING`. Không quay lại A/B/C/D.
- `presence_pos_weight` (pw) = **0.9**; `presence_weight` (p_w) = **0.5**.
  Người dùng đã đóng grid này. Không gọi 0.9 là tối ưu toàn cục: pw0.5 có Val F1 tốt
  hơn trong grid hai seed, pw0.7 có Val Exact tốt hơn; 0.9 ít dao động hơn trong grid đó.
- **TrainSwap OFF** ở các notebook Main mới. Đây là quyết định phương pháp; các runs
  cũ còn Swap ON là lịch sử, không chỉnh lại metadata hoặc dùng lấp ô NoSwap.
- **Lockstep Sym-TTA ON** khi inference; tắt TrainSwap không có nghĩa tắt Sym-TTA.
- K5 gating, LoRA soup, ordinal soft targets, SAME margin, localization và label
  smoothing đều OFF ở Main. Giữ standalone format CE0.05; ablate ở nhóm riêng.
- Evidence weight Main **0.5**. Run39 thử **1.0** trên seed2026; không tăng quota K.
- Giữ LR2e-4. Slot thử LR thấp đã đổi sang đối chứng Main seed42 vì cần đủ seed.
- Ưu tiên ablation 1.7B đủ ba seed trước khi chuẩn bị scaling 0.6B.
- Aspect-wise, WUP/WordNet, baseline ngoài distillation và RAG không còn là hướng
  triển khai Main; source chỉ giữ local/commit lịch sử. Báo cáo lịch sử vẫn giữ.

## Cách diễn giải evidence và format

GoldOnly vẫn học Gold labels như Main; khác ở K0/EW0 nên không có Teacher evidence
target. Main có K1660 evidence targets sau nhãn, không đưa Teacher evidence vào input
Val/Test. Target sau nhãn không thể được causal attention nhìn ngược ở label slots;
evidence auxiliary tác động qua tham số chung. Không mô tả đó là inference có RAG.

NoFormat ở Wave9 = bỏ term standalone format CE nhóm -1. Evidence CE vẫn chấm toàn
dòng evidence có boilerplate, và decoder vẫn nạp aspect prefixes. Không kết luận đã
bỏ mọi format supervision hoặc đo khả năng free generation. Bỏ FTW có thể đổi F1 vì
các objectives chia sẻ LoRA/representations; không có bảo đảm F1 giữ nguyên.

## Kỷ luật kết luận

Checkpoint chọn bằng Val. Không chọn lại hyperparams từ Test tốt nhất. Chênh lệch
một seed, aggregate khác hyperparams hoặc n=3 không tự chứng minh ý nghĩa thống kê.
Main/GoldOnly cũ có lợi ích evidence khác nhau giữa seed; không gọi lợi ích bằng0
hoặc ổn định lớn. Cùng số Gold pairs/updates không đồng nghĩa cùng token compute.

Phân biệt: yêu cầu người dùng / code hiện có / kết quả hoàn tất / giả thuyết.
Handoff Gemini ngày01/12 và các thảo luận Bridge/RAG cũ là lịch sử; các quyết định
12/12 ở gói này và lời người dùng mới hơn được ưu tiên.
