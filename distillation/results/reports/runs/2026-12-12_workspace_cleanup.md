# Dọn workspace để đưa lên GitHub — 12/12/2026

## Source và notebook giữ lại

- Best Student Main và GoldOnly Colab theo recipe semantic First/Second/Same/Missing,
  pw0.9/p_w0.5, TrainSwap OFF. Main giữ EW0.5, standalone format CE0.05.
- Baseline V3.1, các họ implementation, notebook Legacy và các bản wave lịch sử
  phục vụ tái lập; sáu notebook Wave9 chưa chạy vẫn giữ nguyên source.
- Shared runtime, builders, công cụ dữ liệu và báo cáo hai tầng.

## Đã bỏ khỏi workspace

- Ba mẫu ngoài Best Student: Abl1 SymTTA, Abl2 NoSameMargin (trùng Main),
  Abl3 No1Token (không còn đúng ablation encoding sau khi chốt nhãn semantic).
- Hai notebook TestOnly đã hoàn tất: V3.1 New Colab và Run13 epoch3.
  Link Colab/Drive và kết quả lịch sử vẫn ở Drive index và báo cáo kết quả.
- Builder riêng cho V3.1 TestOnly, hướng dẫn KAGGLE_6_RUNS_COPY_PASTE cũ,
  Python cache và .DS_Store.
- Output/execution count nhúng trong 28 notebook source đã có trên Git;
  source của cả 28 notebook này không đổi.

## Phạm vi commit

Giữ source, notebook, tài liệu, metrics và metadata tái lập; không đưa checkpoint,
dataset, credential, predictions, manual-chat batches hoặc dump tạm vào Git.
Worker Python sinh tự động, snapshots RAG/selection và slide export được ignore.
Các file artifact đã tracked được bỏ tracking, giữ bản local nếu còn tồn tại.
Các thay đổi di chuyển tài liệu/notebook và bỏ tracking đã có sẵn trong workspace
được đưa vào cùng đợt dọn để snapshot Git phản ánh cấu trúc hiện tại.

## Checkpoint

Đích upload là thư mục đã có `MyDrive/SUDO/archive_checkpoints/`,
ID `1zPLoBKnc2Ds17c_07_uBq3puOiX3-mvu`; không tạo folder mới.
Receipt sau xác minh được ghi tại `2026-12-12_checkpoint_offload.json`.
Mỗi archive giữ đầy đủ adapter, tokenizer và config theo relative path repo.
Chỉ xoá binary local sau khi tải lại bản Drive và đối chiếu SHA-256.

## Kiểm tra

Đọc/parse Python, notebook JSON và metadata JSON; rà tên file credential và
mẫu token trong các file chuẩn bị commit; kiểm tra worker capture/compile của
Main, GoldOnly và Wave9. Không chạy unit tests, training hoặc model inference.
Không push GitHub trong tác vụ này.

Kết quả offload: đã xác minh 242 file trong archive và SHA-256 của cả ba file
sau khi tải từ Drive; đã prune 88 binary/tokenizer files local (1,884,381,928 bytes).
Không tạo folder Drive mới. Xem Drive index và receipt JSON cùng thư mục.
