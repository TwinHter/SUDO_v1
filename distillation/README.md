# SUDO distillation

Notebook và tài liệu trực tiếp về implementation nằm chung trong `experiments/training/`. Mỗi notebook chạy độc lập trên Kaggle.

| Cần làm | Tài liệu |
|---|---|
| Chọn notebook và chạy training | [TRAINING_GUIDE](experiments/training/TRAINING_GUIDE.md) và [danh sách notebook](experiments/README.md) |
| Ba sơ đồ tổng quan: Teacher, Student train, Student val/test | [Báo cáo tổng quan](results/reports/DISTILLATION_FLOW_OVERVIEW.md) |
| Input/output, loss và khác biệt mọi version | [Báo cáo chi tiết](results/reports/DISTILLATION_FLOW_DETAILED.md) |
| Prompt, validation và các enhancement | [IMPLEMENTATION_REFERENCE](experiments/training/IMPLEMENTATION_REFERENCE.md) |
| Sinh Teacher bằng Gemini API | [GEMINI_API_GUIDE](experiments/GEMINI_API_GUIDE.md) |
| Kế hoạch mentor và aspect-wise | [RESEARCH_PLANS](docs/RESEARCH_PLANS.md) |
| Lịch sử Teacher V1 và 20 mẫu review | [TEACHER_V1_HISTORY](docs/TEACHER_V1_HISTORY.md) |
| Phân tích kết quả toàn bộ thí nghiệm | [Danh mục kết quả](results/README.md) |
| Khôi phục cách chấm metrics | [Metric recovery](results/metric_recovery/README.md) |
| Strategy gốc | [Workbook](docs/SUDO_Distillation_Strategies.xlsx) |

`experiments/training/` giữ notebooks, HTML/state và server; `experiments/resources/` giữ mã đồng bộ notebook và các module hỗ trợ. `tools/` giữ các CLI download/merge/revalidate còn sử dụng; `tests/` giữ smoke/regression tests. Dữ liệu và checkpoint nằm trong `results/`.
