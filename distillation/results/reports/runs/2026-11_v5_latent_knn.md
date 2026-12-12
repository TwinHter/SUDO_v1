# V5.0 Latent-Space kNN + TTA-Geo — Log & Trạng thái (`sv373164254`)

- **Kernel**: `nguyentwinhter/sudo-rag-v5-0` (`scriptVersionId=373164254`)
- **Trạng thái**: Hoàn tất **4/4** checkpoint Track B (`v81_a1`, `v8_a1`, `v91_ord`, `v9_b2`), `EVAL_TEST=True`, tổng thời gian trích xuất & chấm ~48 phút (2×T4).
- **Artifact đã curate**: `distillation/results/student/rag-v5.0-latent-knn-2026-11-24-sv373164254/` (gồm `v50_latent_knn_summary.json`, `sudo-rag-v5-0.log`, và đủ 6 file `.npz` `train/val/test` `fwd/swp` + `v50_knn_val_report.json` cho từng model).
- **Ghi chú**: *Chưa phân tích sâu theo yêu cầu của user — đã ghi vào danh sách deferred tasks để phân tích sau.*

## Bảng số nhanh (Val 420 & Test 410)

| Model | Val Fwd | Val TTA-Geo | Val kNN-only | Val TTA+kNN | Test Fwd | Test TTA-Geo | Test TTA+kNN | Test Exact | App | Aro | Pal | Tas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v8_a1` | 0.6779 | 0.6925 | 0.6543 | 0.6859 | 0.6719 | 0.6819 | **0.6835** | 0.3561 | 0.7113 | 0.7211 | 0.6220 | 0.6681 |
| `v9_b2` | 0.6720 | 0.6955 | 0.6880 | 0.6910 | **0.6842** | 0.6832 | 0.6826 | 0.3537 | 0.6870 | 0.7101 | 0.6168 | 0.6893 |
| `v91_ord` | 0.6895 | 0.6943 | 0.6876 | 0.6930 | 0.6740 | 0.6800 | 0.6772 | 0.3488 | 0.6959 | 0.7159 | 0.6135 | 0.6670 |
| `v81_a1` | 0.6571 | 0.6696 | 0.6812 | 0.6732 | 0.6737 | 0.6743 | 0.6766 | 0.3610 | 0.6678 | 0.7030 | 0.6101 | 0.6960 |
