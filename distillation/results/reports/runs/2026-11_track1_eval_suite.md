# Track 1 Eval-Only Inference-Time Suite — Chi tiết & Trạng thái các run (23/11/2026)

## Run 1 — `sv373090281` (FAILED / PARTIAL — 9/10 models extracted)

- **Kernel**: `nguyentwinhter/sudo-track-1-eval-only-inference-time-suite` (`scriptVersionId=373090281`)
- **Mode**: `EVAL_TEST=False`, `splits=('val',)` (`420` Val pairs), 2× T4 GPU, `track1_root=/kaggle/input/datasets/nguyentwinhter/track-1-data`
- **Trạng thái**: **FAILED (partial)** tại model thứ 10/10 (`v8_a1`, `t=7,051.5s` ≈ 1h57m) ngay khi nạp head checkpoint, chưa chạy các cell phân tích CPU (Exp #1–#4).
- **Nguyên nhân lỗi**:
  - Cell `In [5]` → `track1_eval_suite.py:950` (`_extract_track_b_shard` → `head.load_state_dict(head_sd)`):
    ```text
    RuntimeError: Error(s) in loading state_dict for EvidencePoolHead:
        Missing key(s) in state_dict: "pool_norm.weight", "pool_norm.bias".
    ```
  - Bản `EvidencePoolHead` trong `track1_eval_suite.py` yêu cầu `pool_norm` (`LayerNorm`), trong khi `head.pt` của checkpoint `v8_a1` (`2026-11-22`) không có `pool_norm.weight`/`pool_norm.bias`.
- **Dữ liệu đã cứu và kiểm chứng (18/20 file cache Val — 100% nguyên vẹn)**:
  - Thư mục lưu cục bộ: `distillation/results/student/track1_eval_suite_partial_2026-11-23_sv373090281/`
  - Tất cả 18 file JSONL (`*_val_fwd.jsonl`, `*_val_swp.jsonl`) đều có đúng `420` rows, `420` unique IDs, `0` parse error:

| # | Model key | Tên | Forward Val F1 (extracted) | Recorded Val F1 | Delta | Thời gian (fwd + swp) | Trạng thái |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | `v31_lf` | V3.1 Label-First (`k900`) | 0.6939 | 0.6889 | +0.0050 | 1,107.7s | OK (`val_fwd` + `val_swp`) |
| 2 | `v31_rat` | V3.1 Rationale (`k1660`) | 0.6947 | 0.6975 | -0.0028 | 1,035.3s | OK (`val_fwd` + `val_swp`) |
| 3 | `v33_4ch` | V3.3 Run D (`4-ch loc`) | 0.6901 | 0.6890 | +0.0011 | 1,032.4s | OK (`val_fwd` + `val_swp`) |
| 4 | `v34_rag2` | V3.4 RAG-2 (`k1660`) | 0.6828 | 0.6804 | +0.0024 | 1,211.9s | OK (`val_fwd` + `val_swp`) |
| 5 | `v33_ord` | V3.3_Ordinal (`4-ch + CORAL`) | 0.6784 | 0.6793 | -0.0009 | 1,053.7s | OK (`val_fwd` + `val_swp`) |
| 6 | `v31_ord` | V3.1_Ordinal (`CORAL`) | 0.6891 | 0.6882 | +0.0009 | 1,055.6s | OK (`val_fwd` + `val_swp`) |
| 7 | `v9_b2` | V9 B2 (`Reader KD, FP16`) | 0.6720 | 0.6720 | -0.0000 | 135.8s | OK (`val_fwd` + `val_swp`) |
| 8 | `v81_a1` | V8.1 A1 (`Null-Sink`) | 0.6571 | 0.6574 | -0.0003 | 137.8s | OK (`val_fwd` + `val_swp`) |
| 9 | `v91_ord` | V9.1_Ordinal B2 (`CORAL KD`) | 0.6904 | 0.6886 | +0.0018 | 136.2s | OK (`val_fwd` + `val_swp`) |
| 10 | `v8_a1` | V8 A1 (`Evidence Pool`) | — | 0.6770 | — | fail tại 38s | **FAILED** (`Missing pool_norm.*`) |

- **Ghi chú**: Vì toàn bộ 9 model chính (tất cả 6 model sinh câu trả lời + `v9_b2`, `v91_ord`, `v81_a1`) đã trích xuất đầy đủ `val_fwd` và `val_swp`, phần phân tích CPU (Exp #1–#4 trên 9 models) có thể chạy trực tiếp từ cache cục bộ mà không cần chạy lại ~2 giờ GPU trên Kaggle (hoặc chỉ cần sửa `EvidencePoolHead` nếu muốn bổ sung thêm `v8_a1`).
