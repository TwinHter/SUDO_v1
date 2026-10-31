# Aspect-wise

Dự đoán nhãn cho từng aspect được yêu cầu; gồm single-label và multi-task.

- [Multi-task](notebooks/llm-sudo-aspect-wise-multi-task.ipynb), các snapshot `run-01`/`run-02`.
- [Single aspect](notebooks/llm-sudo-aspect-wise.ipynb).
- [Aspect-wise clean](notebooks/llm-sudo-rait-2-diagnosis-aspect-wise-clean.ipynb).
- [Ghi chú multi-task](docs/multi_task.md).
- [Tổng hợp các notebook](reports/notebook_summary.md).
- [Script inference](tools/run_aspect_multi_task_inference.py), default notebook trỏ tới multi-task trong thư mục này.
- `results/legacy_aspect_multitask/`: ảnh, validation diagnostics và checkpoint ZIP của lượt chạy cũ.

Dữ liệu dùng chung ở `../data/aspect_reviews/` và `../data/retrieval_context/`. Settings Kaggle trong notebook giữ nguyên; với script local, chạy từ root SUDO. Notebook và output được giữ nguyên nội dung.
