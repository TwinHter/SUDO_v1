# Ghi chú triển khai `llm-sudo-aspect-wise-multi-task.ipynb`

Notebook [llm-sudo-aspect-wise-multi-task.ipynb](/Users/henry/Documents/hehe/NLP-Group/SUDO/aspect-wise/notebooks/llm-sudo-aspect-wise-multi-task.ipynb) hiện đã được rút gọn lại theo kiểu gần với `llm-sudo-rait-2-diagnosis-31-05.ipynb`.

## Điểm chính

- Không còn `CONFIG_FIELD_HELP`, `describe_config`, `validate_config`.
- Không còn preset dạng mảng cho train/inference.
- Phần cuối notebook được tách thành các cell riêng:
  - train `num_examples = 3`
  - train `num_examples = 2`
  - train `num_examples = 1`
  - train `num_examples = 0`
  - một cell inference riêng

## Data path

Path dữ liệu được đặt thẳng trong `TrainingConfig`, không cần truyền `data_dir` khi chạy:

- `train_file`
- `val_file`
- `test_file`
- `retrieval_train_file`
- `retrieval_val_file`
- `retrieval_test_file`

Nếu đổi dataset Kaggle thì chỉ cần sửa trực tiếp các path này trong config.

## Retrieval examples

Notebook vẫn hỗ trợ retrieved examples đã trích sẵn từ `retrieval_context`:

- `num_examples = 0` thì không dùng retrieval examples
- `num_examples = 1/2/3` thì lấy đúng số example tương ứng

Actual input vẫn lấy từ CSV aspect-wise, còn retrieved examples lấy từ JSON RA-IT đã trích sẵn.

## Verify đã làm

- Notebook là JSON hợp lệ.
- Toàn bộ code cell Python thuần compile được.
- Không còn các helper cũ như:
  - `describe_config`
  - `validate_config`
  - `resolve_aspect_reviews_dir`
  - `resolve_retrieval_context_dir`
  - `TRAINING_CONFIG_OPTIONS`
  - `INFERENCE_CONFIG_OPTIONS`
