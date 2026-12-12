# SUDO distillation experiments

> **Tiếp quản / phạm vi hiện tại:** đọc [agent_handoff](../../agent_handoff/README.md).
> Aspect-wise/WUP/baseline ngoài và source RAG đã local-only/ignored;
> các link RAG trong phần lịch sử có thể không có ở fresh clone. Tra
> [archive index](../results/reports/runs/2026-12-12_retired_implementations_manifest.json) để khôi phục source.


**Cấu hình chốt 12/12:** [Main V3.9](training/best_student/SUDO_V3_9_BestStudent_Full_Kaggle.ipynb),
[Wave9: sáu notebook đang chuẩn bị](training/best_student/wave9_6_ablation_runs/README.md).
Target First/Second/Same/Missing, pw0.9/p_w0.5, TrainSwap OFF, Sym-TTA ON.
Các bảng phiên bản dưới đây là nhánh nghiên cứu và lịch sử, không phải recipe Main hiện tại.

**Mới 01/12:** [V6.4 Bridge Dropout](training/student_v6/SUDO_Student_Rationale_V6_4_BridgeDropout.ipynb) và [V3.11 Label-First Evidence-Guided Readout](training/student_v3/SUDO_Student_LabelFirst_V3_11_EvidenceGuided.ipynb). Settings đã điền cho GPT0611 **k5-gated**, Qwen3-1.7B, 2×T4; attach hai datasets rồi Run All. Hai baseline V6.2/V3.9 giữ nguyên. [Cấu hình, controls và artifacts](../docs/GUIDE_TRAINING.md#hai-notebook-mới--01122026).

**V10 (25/11):** [PairwiseEvidence notebook](training/student_v10/SUDO_Student_PairwiseEvidence_V10.ipynb) — hai review độc lập dùng chung Qwen, sinh evidence + chấm điểm, học từ Δ bằng Rao–Kupper. Few-shot tổng hợp có thể bật/tắt; settings GPT0611 K5-gated đã điền. [Implementation và cách chạy](training/student_v10/V10_IMPLEMENTATION.md).

Toàn bộ notebook Student được gom theo họ phiên bản chính (`student_v2/`, `student_v3/` gồm V3–V3.5, `student_v4/`, `student_v6/` gồm V6/V6.1, `student_v7/` gồm V7/V7.1, `student_v8/` gồm V8/V8.1, `student_v9/` gồm V9/V9.1); tên notebook phân biệt từng implementation.


Notebook và phần theo dõi trạng thái được gom trong `training/`. Upload **một notebook** lên Kaggle, bật 2×T4 + Internet, sửa settings rồi chạy từ trên xuống. Không cần upload folder `resources/`.

## Tài liệu

| Cần xem | File |
|---|---|
| Implementation chi tiết từng version V3/V6/V8/V9 và Siamese: 31 notebook, controls/audit/presets, flow, loss, selection và inference | [IMPLEMENTATION_OVERVIEW_V3_V6_V8_V9_SIAMESE.md](../docs/IMPLEMENTATION_OVERVIEW_V3_V6_V8_V9_SIAMESE.md) |
| Thứ tự chạy, input, settings, checkpoint và controls | [GUIDE_TRAINING.md](../docs/GUIDE_TRAINING.md) |
| V8 Evidence Pooling / V9 Feature Distillation: controls và cách chạy | [GUIDE_V8_V9_EVIDENCE_CLASSIFIER.md](../docs/GUIDE_V8_V9_EVIDENCE_CLASSIFIER.md) |
| Ba sơ đồ tổng quan: Teacher, Student train, Student val/test | [DISTILLATION_FLOW_OVERVIEW.md](../results/reports/DISTILLATION_FLOW_OVERVIEW.md) |
| Input/output, loss và mọi Teacher/Student version | [DISTILLATION_FLOW_DETAILED.md](../results/reports/DISTILLATION_FLOW_DETAILED.md) |
| Tham chiếu Teacher/Student: full prompts, validation, priority, enhancement và lịch sử | [SPEC_IMPLEMENTATION_REFERENCE.md](../docs/SPEC_IMPLEMENTATION_REFERENCE.md) |
| Hướng enhance từ paper 2024–2026, mức phù hợp và chi phí Kaggle | [RESEARCH_ENHANCEMENT_DIRECTIONS.md](../docs/RESEARCH_ENHANCEMENT_DIRECTIONS.md) |
| Báo cáo tiếng Anh cho reviewer: implementation, 24 run V3–V6.1, nhược điểm và bằng chứng thực tế | [REPORT_IMPLEMENTATIONS_RESULTS_V3_TO_V6_1.md](../results/reports/REPORT_IMPLEMENTATIONS_RESULTS_V3_TO_V6_1.md) |
| Tick các run và copy settings | [Kế hoạch HTML](training/training_plan/SUDO_V2_TRAINING_PLAN.html) |

Các tài liệu cùng chủ đề đã được gom vào những file trên; mục lịch sử được đánh dấu riêng để tránh nhầm với config hiện tại.

## Notebook đang triển khai

| Notebook | Vai trò |
|---|---|
| [SUDO_V3_9_BestStudent_Full_Kaggle.ipynb](training/best_student/SUDO_V3_9_BestStudent_Full_Kaggle.ipynb) | Main hiện tại: First/Second/Same/Missing, pw0.9/p_w0.5; TrainSwap/K5/Soup OFF; Lockstep Sym-TTA ON; K1660/EW0.5, format0.05. 3ep/LR2e-4, 2×T4. Recipe NoSwap chưa chạy GPU. |
| [SUDO_Student_PairwiseEvidence_V10.ipynb](training/student_v10/SUDO_Student_PairwiseEvidence_V10.ipynb) | Hai nhánh dùng chung Qwen: evidence target-only + điểm từng review; delta qua Rao–Kupper. Few-shot tổng hợp có bật/tắt. [Report](training/student_v10/V10_IMPLEMENTATION.md) |
| [SUDO_Student_EvidencePooling_V8.ipynb](training/student_v8/SUDO_Student_EvidencePooling_V8.ipynb), [V8.1](training/student_v8/SUDO_Student_EvidencePooling_V8_1.ipynb) | GPT evidence hướng dẫn aspect/review pooling (`V8.1` thêm Null-Sink + Conjunctive Presence); A0/A1/A2 controls |
| [SUDO_Student_FeatureDistill_V9.ipynb](training/student_v9/SUDO_Student_FeatureDistill_V9.ipynb), [V9.1 Ordinal](training/student_v9/SUDO_Student_FeatureDistill_V9_1_Ordinal.ipynb) | Reader → frozen features → reviews-only Student (`V9.1` thêm CORAL Ordinal head); B0/B1/B2 controls |
| [SUDO_Student_EvidenceFirst_V7.ipynb](training/student_v7/SUDO_Student_EvidenceFirst_V7.ipynb) | V7 Evidence-First; có run lịch sử, giữ để tái kiểm |
| [SUDO_Student_EvidenceFirst_V7_1.ipynb](training/student_v7/SUDO_Student_EvidenceFirst_V7_1.ipynb) | V7.1 ← V3.1: một record/pair, balanced K900, additive section loss λ1; mặc định3.320records/epoch |
| [SUDO_Student_LabelFirst_V3_1.ipynb](training/student_v3/SUDO_Student_LabelFirst_V3_1.ipynb) | Nhánh V3 độc lập: một pair/một example, Gold CE + 0.4×evidence CE, không tăng examples/updates; chọn evidence cân bằng nhãn từng aspect; xem [guide](../docs/GUIDE_TRAINING.md#student-v3-1) |
| [SUDO_Student_Rationale_V3_1.ipynb](training/student_v3/SUDO_Student_Rationale_V3_1.ipynb) | Kế thừa Rationale V3: hai task riêng trong một pair record; giữ 3.320 records/415 updates mỗi epoch, vẫn xử lý thêm evidence sequences; nhận Teacher V3/V4 contract, chọn evidence cân bằng nhãn từng aspect |
| [SUDO_Teacher_Supervision_V4.ipynb](training/teacher/SUDO_Teacher_Supervision_V4.ipynb) | Sinh Teacher evidence; prompt hiện tại P6 |
| [SUDO_Student_Rationale_V4.ipynb](training/student_v4/SUDO_Student_Rationale_V4.ipynb) | Rationale, curriculum H4 và swap H6 tùy chọn |
| [SUDO_Student_LabelFirst_V4.ipynb](training/student_v4/SUDO_Student_LabelFirst_V4.ipynb) | Label-First, thêm section-normalized loss H1 |
| [SUDO_Student_Rationale_V6.ipynb](training/student_v6/SUDO_Student_Rationale_V6.ipynb), [SUDO_Student_LabelFirst_V6.ipynb](training/student_v6/SUDO_Student_LabelFirst_V6.ipynb) | Kế thừa V5 + bridge/replay H5 |
| [SUDO_Student_Rationale_V6_1.ipynb](training/student_v6/SUDO_Student_Rationale_V6_1.ipynb), [SUDO_Student_LabelFirst_V6_1.ipynb](training/student_v6/SUDO_Student_LabelFirst_V6_1.ipynb) | V6.1 kế thừa trực tiếp V4 + bridge/replay H5; không Token Cleaning |

V5 đã ngừng sử dụng và đã xoá notebook ngày 14/11/2026; kết quả lịch sử vẫn được giữ. Builder không sinh lại V5.

Chạy V4 trước. V6 lấy best V4 cùng model/strategy làm reference scoring, vẫn train từ base Student. Các lượt mới chỉ dùng Teacher inference đúng contract; nguồn hiện có cho V4–V6 là Teacher 8B V4/P6. Các export recovered/expanded/priority-mix đã xoá ngày 30/10/2026; kết quả lịch sử vẫn được giữ.

**Nhánh độc lập V6.1:** dùng cùng Teacher corpus và cấu hình V4 để đo bridge; không cần chạy V5 hoặc có checkpoint V4. Mặc định scoring bằng frozen base Student như V4, training từ base mới. So `evidence` với `replay` để kiểm soát phần tăng Gold exposure và optimizer steps. Cách chạy: [V6.1 trong guide](../docs/GUIDE_TRAINING.md#student-v6-1).

## Notebook giữ để tái lập và thử nghiệm riêng

| Nhánh | Notebook |
|---|---|
| Teacher V2/V3 | [V2](training/teacher/SUDO_Teacher_Supervision_V2.ipynb), [V3](training/teacher/SUDO_Teacher_Supervision_V3.ipynb) |
| Rationale V2/V3 | [V2](training/student_v2/SUDO_Student_Distillation_V2.ipynb), [V3](training/student_v3/SUDO_Student_Distillation_V3.ipynb) |
| Label-First V2/V3 | [V2](training/student_v2/SUDO_Student_LabelFirst_V2.ipynb), [V3](training/student_v3/SUDO_Student_LabelFirst_V3.ipynb) |
| Soft-label KD / Hard Stage 2 | [Soft-label KD V2](training/student_v2/SUDO_SoftLabel_KD_V2.ipynb), [Hard V2](training/student_v2/SUDO_Student_Hard_V2.ipynb) |
| Legacy | [Teacher](training/teacher/SUDO_Teacher_Legacy.ipynb), [Student](training/student_legacy/SUDO_Student_Legacy.ipynb), [Hard](training/student_legacy/SUDO_Student_Hard_Legacy.ipynb) |

Các notebook này có mục đích tái lập hoặc nhánh nghiên cứu riêng; không bị xoá chỉ vì version thấp hơn. Legacy được giữ nguyên.

## Mã hỗ trợ còn sử dụng

- `resources/build_student_versions.py` và `student_enhancements.py`: đồng bộ mã vào các notebook standalone V4/V6/V6.1; vẫn cần cho phát triển và tests.
- `resources/build_evidence_classifier_notebooks.py` và `student_evidence_classifier.py`: source chung cho hai notebook standalone V8/V9; không cần attach lên Kaggle.
- `resources/recover_teacher_evidence.py`: utility recovery lịch sử; không dùng để tạo Teacher train data mới.
- `../tools/`: download đúng version Kaggle và merge Teacher; utility revalidate/priority-mix chỉ giữ để tham khảo lịch sử.
- `training/training_plan/serve_training_plan.py`: phục vụ HTML và tự lưu vào `SUDO_V2_TRAINING_STATE.json`.

Trên macOS, double-click [OPEN_TRAINING_PLAN.command](training/training_plan/OPEN_TRAINING_PLAN.command). Hoặc từ root SUDO:

```bash
python3 distillation/experiments/training/training_plan/serve_training_plan.py
```

Giữ Terminal server mở trong lúc sử dụng; nhấn `Ctrl+C` khi xong. Trạng thái được lưu vào JSON, không dùng localStorage.
