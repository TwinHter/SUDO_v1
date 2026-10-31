# SUDO distillation experiments

Notebook và phần theo dõi trạng thái được gom trong `training/`. Upload **một notebook** lên Kaggle, bật 2×T4 + Internet, sửa settings rồi chạy từ trên xuống. Không cần upload folder `resources/`.

## Tài liệu

| Cần xem | File |
|---|---|
| Thứ tự chạy, input, settings, checkpoint và controls | [TRAINING_GUIDE.md](training/TRAINING_GUIDE.md) |
| Ba sơ đồ tổng quan: Teacher, Student train, Student val/test | [DISTILLATION_FLOW_OVERVIEW.md](../results/reports/DISTILLATION_FLOW_OVERVIEW.md) |
| Input/output, loss và mọi Teacher/Student version | [DISTILLATION_FLOW_DETAILED.md](../results/reports/DISTILLATION_FLOW_DETAILED.md) |
| Tham chiếu Teacher/Student: full prompts, validation, priority, enhancement và lịch sử | [IMPLEMENTATION_REFERENCE.md](training/IMPLEMENTATION_REFERENCE.md) |
| Hướng enhance từ paper 2024–2026, mức phù hợp và chi phí Kaggle | [DISTILLATION_ENHANCEMENT_DIRECTIONS.md](DISTILLATION_ENHANCEMENT_DIRECTIONS.md) |
| Báo cáo tiếng Anh cho reviewer: implementation, 24 run V3–V6.1, nhược điểm và bằng chứng thực tế | [DISTILLATION_IMPLEMENTATIONS_RESULTS_V3_TO_V6_1.md](DISTILLATION_IMPLEMENTATIONS_RESULTS_V3_TO_V6_1.md) |
| Gemini API: sinh Teacher evidence và resume | [GEMINI_API_GUIDE.md](GEMINI_API_GUIDE.md) |
| Tick các run và copy settings | [Kế hoạch HTML](training/SUDO_V2_TRAINING_PLAN.html) |

Các tài liệu cùng chủ đề đã được gom vào những file trên; mục lịch sử được đánh dấu riêng để tránh nhầm với config hiện tại.

## Notebook đang triển khai

| Notebook | Vai trò |
|---|---|
| [SUDO_Student_EvidenceFirst_V7.ipynb](training/SUDO_Student_EvidenceFirst_V7.ipynb) | V7 ← V3: append evidence-first examples, fraction0.7, token weights8:1; mặc định4.743examples/epoch |
| [SUDO_Student_EvidenceFirst_V7_1.ipynb](training/SUDO_Student_EvidenceFirst_V7_1.ipynb) | V7.1 ← V3.1: một record/pair, balanced K900, additive section loss λ1; mặc định3.320records/epoch |
| [SUDO_Student_LabelFirst_V3_1.ipynb](training/SUDO_Student_LabelFirst_V3_1.ipynb) | Nhánh V3 độc lập: một pair/một example, Gold CE + 0.4×evidence CE, không tăng examples/updates; chọn evidence cân bằng nhãn từng aspect; xem [guide](training/TRAINING_GUIDE.md#student-v3-1) |
| [SUDO_Student_Rationale_V3_1.ipynb](training/SUDO_Student_Rationale_V3_1.ipynb) | Kế thừa Rationale V3: hai task riêng trong một pair record; giữ 3.320 records/415 updates mỗi epoch, vẫn xử lý thêm evidence sequences; nhận Teacher V3/V4 contract, chọn evidence cân bằng nhãn từng aspect |
| [SUDO_Teacher_Supervision_V4.ipynb](training/SUDO_Teacher_Supervision_V4.ipynb) | Sinh Teacher evidence; prompt hiện tại P6 |
| [SUDO_Student_Rationale_V4.ipynb](training/SUDO_Student_Rationale_V4.ipynb) | Rationale, curriculum H4 và swap H6 tùy chọn |
| [SUDO_Student_LabelFirst_V4.ipynb](training/SUDO_Student_LabelFirst_V4.ipynb) | Label-First, thêm section-normalized loss H1 |
| [SUDO_Student_Rationale_V5.ipynb](training/SUDO_Student_Rationale_V5.ipynb), [SUDO_Student_LabelFirst_V5.ipynb](training/SUDO_Student_LabelFirst_V5.ipynb) | Kế thừa V4 + Token Cleaning H3 |
| [SUDO_Student_Rationale_V6.ipynb](training/SUDO_Student_Rationale_V6.ipynb), [SUDO_Student_LabelFirst_V6.ipynb](training/SUDO_Student_LabelFirst_V6.ipynb) | Kế thừa V5 + bridge/replay H5 |
| [SUDO_Student_Rationale_V6_1.ipynb](training/SUDO_Student_Rationale_V6_1.ipynb), [SUDO_Student_LabelFirst_V6_1.ipynb](training/SUDO_Student_LabelFirst_V6_1.ipynb) | V6.1 kế thừa trực tiếp V4 + bridge/replay H5; không Token Cleaning |

Chạy V4 trước. V5/V6 lấy best V4 cùng model/strategy làm reference scoring, vẫn train từ base Student. Các lượt mới chỉ dùng Teacher inference đúng contract; nguồn hiện có cho V4–V6 là Teacher 8B V4/P6. Các export recovered/expanded/priority-mix đã xoá ngày 30/10/2026; kết quả lịch sử vẫn được giữ.

**Nhánh độc lập V6.1:** dùng cùng Teacher corpus và cấu hình V4 để đo bridge; không cần chạy V5 hoặc có checkpoint V4. Mặc định scoring bằng frozen base Student như V4, training từ base mới. So `evidence` với `replay` để kiểm soát phần tăng Gold exposure và optimizer steps. Cách chạy: [V6.1 trong guide](training/TRAINING_GUIDE.md#student-v6-1).

## Notebook giữ để tái lập và thử nghiệm riêng

| Nhánh | Notebook |
|---|---|
| Teacher V2/V3 | [V2](training/SUDO_Teacher_Supervision_V2.ipynb), [V3](training/SUDO_Teacher_Supervision_V3.ipynb) |
| Rationale V2/V3 | [V2](training/SUDO_Student_Distillation_V2.ipynb), [V3](training/SUDO_Student_Distillation_V3.ipynb) |
| Label-First V2/V3 | [V2](training/SUDO_Student_LabelFirst_V2.ipynb), [V3](training/SUDO_Student_LabelFirst_V3.ipynb) |
| Soft-label KD / Hard Stage 2 | [Soft-label KD V2](training/SUDO_SoftLabel_KD_V2.ipynb), [Hard V2](training/SUDO_Student_Hard_V2.ipynb) |
| Legacy | [Teacher](training/SUDO_Teacher_Legacy.ipynb), [Student](training/SUDO_Student_Legacy.ipynb), [Hard](training/SUDO_Student_Hard_Legacy.ipynb) |

Các notebook này có mục đích tái lập hoặc nhánh nghiên cứu riêng; không bị xoá chỉ vì version thấp hơn. Legacy được giữ nguyên.

## Mã hỗ trợ còn sử dụng

- `resources/build_student_versions.py` và `student_enhancements.py`: đồng bộ mã vào tám notebook standalone V4/V5/V6/V6.1; vẫn cần cho phát triển và tests.
- `resources/recover_teacher_evidence.py`: utility recovery lịch sử; không dùng để tạo Teacher train data mới.
- `../tools/`: download đúng version Kaggle và merge Teacher; utility revalidate/priority-mix chỉ giữ để tham khảo lịch sử.
- `training/serve_training_plan.py`: phục vụ HTML và tự lưu vào `SUDO_V2_TRAINING_STATE.json`.

Trên macOS, double-click [OPEN_TRAINING_PLAN.command](training/OPEN_TRAINING_PLAN.command). Hoặc từ root SUDO:

```bash
python3 distillation/experiments/training/serve_training_plan.py
```

Giữ Terminal server mở trong lúc sử dụng; nhấn `Ctrl+C` khi xong. Trạng thái được lưu vào JSON, không dùng localStorage.
