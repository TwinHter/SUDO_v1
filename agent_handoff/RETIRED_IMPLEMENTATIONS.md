# Nhánh nghỉ — chỉ giữ local

Theo quyết định 12/12/2026, các nhóm này được thêm ignore và bỏ tracking; file trên
máy hiện tại vẫn giữ nguyên. Repo mới clone lấy Main/distillation và lịch sử kết
quả, không tự có các source đã nghỉ ở working tree.

| Nhóm | Source bỏ tracking | Phạm vi |
|---|---:|---|
| Aspect-wise | 9 | Toàn bộ `aspect-wise/` |
| WUP/WordNet | 15 | Toàn bộ `wup-wordnet/` |
| Baseline ngoài distillation | 20 | Toàn bộ `baseline/` |
| RAG | 17 | V3.4/V3.5/V3.6, V5, builders/modules/index và ghi chú RAG riêng |

Danh sách chính xác, SHA-256 và Git blob ID ở [RETIRED_FILES.json](RETIRED_FILES.json).
Các metrics/reports lịch sử vẫn ở `distillation/results/`. Baseline V3.1 New nằm
trong Best Student vẫn tracked. Không ignore cả `student_v3/`, `rationale_localization.py`,
source spans hoặc parent notebooks mà Main/Wave9 builder đang dùng.

## Khôi phục khi có nhiệm vụ cần lịch sử

Commit nguồn trước khi bỏ tracking: `78a36a9bcd5bb77f0b0cbca3920694a6b4deec65`. Người nhận cần fetch lịch sử Git
chứa commit đó. Gói context một mình không chứa source retired.
Dataset/checkpoint bị ignore từ trước cần lấy từ Kaggle/Drive.

Ví dụ xem file mà không thay working tree:

```bash
git show 78a36a9bcd5bb77f0b0cbca3920694a6b4deec65:distillation/experiments/resources/rag_v34.py
```

Nếu cần khôi phục, xuất nội dung từ commit nguồn vào đúng relative path sau khi
người dùng giao nhiệm vụ tương ứng. Không tự stage lại cả nhánh chỉ để đọc.
Các hướng nghiên cứu cũ trong handoff Gemini/guide dài là lịch sử, không là TODO Main.
