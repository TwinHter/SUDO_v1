# Trạng thái tiếp quản — 12/12/2026

## Đã hoàn tất

- Download/curate các run Kaggle qua Run34; cập nhật báo cáo hai tầng.
- Main và GoldOnly lịch sử tại pw0.9/p_w0.5 đủ seed42/123/2026, **Swap ON**.
- Chuẩn bị sáu notebook Wave9 theo recipe **NoSwap**, review tĩnh độc lập
  GPT-6.1-sol Max; sửa phạm vi mô tả/metadata format ablation, giữ runtime.
- Cập nhật mẫu Main/GoldOnly ngoài thư mục wave. Bỏ ba mẫu ablation ngoài lỗi thời
  và hai notebook TestOnly đã hoàn tất; kết quả/link Drive lịch sử vẫn còn.
- Upload 22 checkpoint Run13–34 vào folder Drive đã có, đủ242 adapter/tokenizer/config
  files. Kiểm tra từng member archive và SHA-256 sau tải lại; prune88 file nặng local,
  giải phóng1.755 GiB. Không còn Student `.safetensors` local tại snapshot.
- Dọn source/outputs/ignore ở commit nguồn ghi trong `state.json`.

## Wave9: đã chuẩn bị, chưa có kết quả

Đường dẫn chung: `distillation/experiments/training/best_student/wave9_6_ablation_runs/`.
Tên đầy đủ, output directories và settings thực nằm trong `state.json`.

| Run | Seed | Nhóm | FTW | EW | Đối chứng cùng seed |
|---:|---:|---|---:|---:|---|
| 35 | 42 | Bỏ standalone format CE | 0 | 0.5 | Run40 |
| 36 | 123 | Bỏ standalone format CE | 0 | 0.5 | Main NoSwap s123 còn thiếu |
| 37 | 2026 | Bỏ standalone format CE | 0 | 0.5 | Run38 |
| 38 | 2026 | Main NoSwap | 0.05 | 0.5 | Mốc cho37/39 |
| 39 | 2026 | NoSwap EW1 | 0.05 | 1.0 | Run38 |
| 40 | 42 | Main NoSwap | 0.05 | 0.5 | Mốc cho35 |

Tất cả pw0.9/p_w0.5, LR2e-4, TrainSwap OFF, Sym-TTA ON. Có thể ưu tiên Main38/40
trước để hình thành đối chứng. Không coi static READY là đã chạy training thành công.

## Kế tiếp khi được giao

1. Khi có links Kaggle: download, audit provenance/IDs/predictions, giữ best epoch
   theo Val, cập nhật Tier1+Tier2 và offload checkpoint nếu người dùng yêu cầu.
2. Đủ slot mới: chuẩn bị **Main NoSwap seed123** để ghép38/40 thành ba seed.
3. Chuẩn bị/chạy **GoldOnly NoSwap seed42/123/2026** nếu cần bảng ablation ba seed.
   Mẫu GoldOnly Colab seed2026 đã có; chưa tính là một run hoàn tất.
4. Chỉ mở rộng EW1 thêm seed nếu quyết định đưa nhóm này vào bảng paper.
5. Scaling0.6B đang chờ; không coi các runs0.6B khác recipe là đối chứng mới.

## Ranh giới kiểm chứng

Code cells, exact exported worker, terminal capture và source hashes đã được kiểm
tra tĩnh; các notebook mới chưa chạy GPU/tests/model inference. Dataset mount,
package resolution, VRAM và wall time vẫn cần xác nhận lúc thực chạy.
