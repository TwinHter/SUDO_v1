# SUDO

Code và kết quả được chia theo bốn hướng:

```text
SUDO/
├── aspect-wise/  # Dự đoán riêng từng aspect, multi-task, diagnostics
├── wup-wordnet/  # Enrichment bằng WordNet/Wu–Palmer
├── baseline/     # No-enrichment, RAIT cũ và mô hình dataset gốc
├── distillation/ # Teacher → rationale JSONL → Student
├── data/         # Dữ liệu dùng chung
└── research/     # Paper và bản thảo
```

## Chọn pipeline

| Hướng | Tài liệu và notebook |
|---|---|
| Aspect-wise | [README](aspect-wise/README.md), [multi-task](aspect-wise/notebooks/llm-sudo-aspect-wise-multi-task.ipynb) |
| WUP/WordNet | [README](wup-wordnet/README.md), [28-06-full](wup-wordnet/notebooks/phuoc/28-06-full.ipynb) |
| Baseline | [README](baseline/README.md), [no-enrichment](baseline/notebooks/phuoc/25-06-no-enrichment.ipynb) |
| Distillation | [Danh sách notebook](distillation/experiments/README.md), [hướng dẫn train](distillation/docs/GUIDE_TRAINING.md) |

Teacher JSONL và kết quả Student được quản lý tại `distillation/results/`; tra [danh mục kết quả](distillation/results/README.md) để chọn đúng version/contract.

## Nguyên tắc phân loại

- Aspect-wise: input gồm aspect cần dự đoán; chứa notebook single-label/multi-task, script inference và kết quả aspect multi-task.
- WUP/WordNet: có pipeline enrichment đưa evidence WordNet/Wu–Palmer vào prompt. Gồm các phiên bản của Phước và RAIT enrichment.
- Baseline: notebook không dùng WUP evidence trong prompt, RAIT/multi-aspect cũ và các mô hình FastText/SVM/XGBoost/BART/T5 từ dataset nguồn.
- Distillation: giữ nguyên pipeline Teacher/Student hiện tại cùng docs, tools, tests và kết quả.

Hai bản `25-06-no-enrichment` vẫn có helper và tính WUP trong preprocessing, nhưng prompt trả về không dùng definitions/enrichment; chúng được đặt ở baseline theo input thực tế. Đây là sắp xếp file, không thay đổi code hay kết quả.

## Dữ liệu dùng chung

- [Dataset nguồn](data/sudo/README.md): `data/sudo/data/reviews/`, `sentences/`, guideline và code chuẩn bị dữ liệu.
- `data/aspect_reviews/`: ba CSV aspect-wise.
- `data/retrieval_context/`: context train/val/test của implement cũ.
- `research/papers/`, `research/manuscripts/`: tài liệu nghiên cứu và bản thảo.

Chạy script local từ root SUDO hoặc sửa đường dẫn trong settings. Đường dẫn `/kaggle/input/...` giữ nguyên.

## Các đường dẫn đã đổi

| Nguồn trước khi sắp xếp | Vị trí hiện tại |
|---|---|
| `own-code/distill/` | `distillation/` |
| Notebook aspect-wise trong `own-code/hist/` | `aspect-wise/notebooks/` |
| RAIT enrichment trong `own-code/hist/` | `wup-wordnet/notebooks/rait/` |
| RAIT/early notebook khác trong `own-code/hist/` | `baseline/notebooks/` |
| Notebook Phước có WUP enrichment | `wup-wordnet/notebooks/phuoc/` |
| Hai notebook Phước no-enrichment | `baseline/notebooks/phuoc/` |
| `evidence result/` | `aspect-wise/results/legacy_aspect_multitask/` |
| Feature/LM baseline trong dataset | `baseline/original/` |
| Dataset CSV và guideline | `data/sudo/data/` |

## Dọn file

Tài liệu distillation đã gom theo chủ đề: hướng dẫn train, Teacher, Student và prompt review trong `distillation/experiments/`; kế hoạch nghiên cứu và lịch sử V1 trong `distillation/docs/`. Các notebook reviewer trùng byte và `archive/misc/` ngoài dự án đã được xoá theo xác nhận. Notebook Legacy, dữ liệu, kết quả, checkpoint và ZIP reviewer được giữ lại.

Các skill dành riêng cho SUDO nằm trong [`.agents/skills/`](.agents/skills/), gồm download/phân tích kết quả Kaggle, cấu hình training và dọn workspace. Skill riêng cho project này được lưu tại đây, không cài vào thư mục skill dùng chung của tài khoản.

## Kiểm tra CPU

```bash
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s distillation/tests -v
```

## Bản đưa lên GitHub

- Main hiện tại: [Best Student](distillation/experiments/training/best_student/README_ABLATIONS.md).
- Sáu run tiếp theo: [Wave9](distillation/experiments/training/best_student/wave9_6_ablation_runs/README.md).
- Kết quả: [bảng tổng hợp](distillation/results/reports/SUMMARY_EXPERIMENT_RESULTS.md).
- Checkpoint và cách khôi phục: [Drive index](distillation/docs/DRIVE_COLAB_INDEX.md).

Git giữ source, notebook không có output mới, tài liệu và metadata/metrics cần thiết.
Dataset, credentials, checkpoint, predictions và các dump tạm được ignore.
