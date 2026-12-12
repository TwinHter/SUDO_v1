# TODO — Hàng Đợi Đóng Paper SUDO (cập nhật 12/12/2026)

> **Cấu hình chốt cho các run tiếp theo (12/12/2026):** pw0.90/p_w0.5, semantic 1-token First/Second/Same/Missing, Train Swap OFF, Sym-TTA ON. Wave9 giữ LR2e-4: Run35–37 NoFormat ba seed, Run38 Main s2026, Run39 thử EW1.0 s2026, Run40 Main s42 thay run giảm LR. Ưu tiên hoàn thiện ablation1.7B ba seed trước scaling0.6B.

> **Làm rõ sau review GPT-6.1-sol Max:** NoFormat ở Wave9 nghĩa là bỏ riêng standalone format CE nhóm -1, không xoá prompt/target/template và không bỏ boilerplate CE nằm trong evidence lines. Inference vẫn chấm4 nhãn với aspect prefixes được nạp sẵn. Đã sửa markdown/metadata/docs, giữ nguyên executable code; [review chi tiết](../experiments/training/best_student/wave9_6_ablation_runs/README.md#review-độc-lập--12122026). Run36 vẫn cần Main NoSwap seed123 để đủ cặp đối chứng ba seed.

> **Phương pháp chốt:** `V3.9` (`Qwen3-1.7B`, 3ep, `1token_semantic`: `' First'/' Second'/' Same'/' Missing'`, Anti-Dilution `3.0 / 0.05 / 0.5`, `K=1,660` MILP, `Presence BCE + Hard 3-class CE`, `Train Swap OFF + Lockstep Sym-TTA ON`, No K5 / No Soup / No Ordinal / No SAME Margin).

> **Lịch sử grid sau Wave6:** Đã thu hai seed `42/123` cho `pw=0.50/0.70/0.90/1.00`. `pw=0.50` dẫn đầu Val F1 hai seed (`0.7006 ± 0.0043`), `0.70` dẫn đầu Val Exact trung bình (`0.4036`), `0.90` ít dao động Val F1 hơn (`std=0.0010`). Main pw0.90 đã đủ ba seed sau Wave8. Grid còn lại được giữ làm lịch sử; không tiếp tục mở rộng presence weights trong đợt mới. Chi tiết: [bảng tổng hợp](../results/reports/SUMMARY_EXPERIMENT_RESULTS.md).

---

## 1. Đang chạy / Đã có link sẵn (chờ thu kết quả)

- [x] **Colab — Test-Only `Run 13` `epoch_3.0`:** Đã xong (`Test F1 = 0.6859`, `Exact = 0.3756`, `R1/R2 = 0.7184/0.7109`).
- [x] **Colab — Baseline `V3.1 New` `seed=42`:** Đã xong (`Val 0.6760`, `Test 0.6724`, `Swp 0.6437`, `Exact 0.3244`, `pair-incons 54.15%`). **3-seed đồng nhất `V3.1 New` (`42/123/2026`): Val `0.6760 ± 0.0003`, Test `0.6678 ± 0.0056`, Exact `0.3268 ± 0.0065`, pair-incons `54.23% ± 2.56%`.**
- [x] **Kaggle 2×T4 — Wave 4 (`wave4_4_runs/`, `Run 19–22`):** Đã xong 4/4 (`Run 21 pw=0.70, p_w=0.5` đạt `0.7010`, `Run 20 pw=0.90, p_w=0.5` đạt Val `0.6914` / Test `0.6908`, `Run 22 NoTrainSwap s123` xác nhận lệch `R1>>R2`).
- [x] **Kaggle 2×T4 — Wave 5 (`wave5_6_runs/`, `Run 23–28`):** Đã thu và curate đủ 6/6 runs, giữ best checkpoint theo Val; metrics và audit đã cập nhật trong báo cáo hai tầng. Run 25/26 bổ sung s123 cho hai cấu hình `pw=0.70/0.90, p_w=0.5`.
- [x] **Wave 6 — [Run 29: `pw=0.50, p_w=0.5, s123`](../experiments/training/best_student/wave6_2_runs/Run29_V39_Sem1Tok_PW05_PWeight05_17B_s123.ipynb):** Đã thu và curate; best e2, Val `0.7036`, Test `0.6970`, Exact `0.3585`; ghép Run 23 s42 thành đủ hai seed. Settings/runtime/data hashes khớp đối chứng.
- [x] **Wave 6 — [Run 30: `pw=1.00, p_w=0.5, s123`](../experiments/training/best_student/wave6_2_runs/Run30_V39_Sem1Tok_PW10_PWeight05_17B_s123.ipynb):** Đã thu và curate; best e3, Val `0.6990`, Test `0.6980`, Exact `0.3659`; ghép Run 27 s42 thành đủ hai seed. Hướng dẫn Kaggle và builder: [wave6_2_runs/README.md](../experiments/training/best_student/wave6_2_runs/README.md).
- [x] **Wave 7 — [Run 31 Gold-Only `pw=0.90, p_w=0.5, s123`](../experiments/training/best_student/wave7_2_goldonly_runs/Run31_V39_Sem1Tok_GoldOnly_PW09_PWeight05_17B_s123.ipynb):** Đã tải và curate 12/12/2026; best e2, Val `0.6879`, Test `0.6819`, Exact `0.3537`; K0/EW0, `0` invalid. Đối chứng cùng seed: Main Run 26; Main hơn 3.08 điểm phần trăm Test F1.
- [x] **Wave 7 — [Run 32 Gold-Only `pw=0.90, p_w=0.5, s2026`](../experiments/training/best_student/wave7_2_goldonly_runs/Run32_V39_Sem1Tok_GoldOnly_PW09_PWeight05_17B_s2026.ipynb):** Đã tải và curate 12/12/2026; best e2, Val `0.6933`, Test `0.6904`, Exact `0.3390`; K0/EW0, `0` invalid. Manifest xác nhận seed 2026 dù slug s202; Main s2026 chưa có.
- [x] **Wave 8 — [Run 33 Gold-Only `pw=0.90, p_w=0.5, s42`](../experiments/training/best_student/wave8_2_matched_runs/Run33_V39_Sem1Tok_GoldOnly_PW09_PWeight05_17B_s42.ipynb):** Đã tải và curate 12/12/2026; best epoch_3.0, Val `0.6969`, Test `0.6903`, Exact `0.3488`; đủ predictions, 0 invalid. Đã hoàn tất nhóm ba seed tương ứng.
- [x] **Wave 8 — [Run 34 Main `pw=0.90, p_w=0.5, s2026`](../experiments/training/best_student/wave8_2_matched_runs/Run34_V39_Sem1Tok_Main_PW09_PWeight05_17B_s2026.ipynb):** Đã tải và curate 12/12/2026; best epoch_3.0, Val `0.6986`, Test `0.6990`, Exact `0.3634`; đủ predictions, 0 invalid. Đã hoàn tất nhóm ba seed tương ứng.
- [ ] **Wave9 Run35 — [Bỏ format s42](../experiments/training/best_student/wave9_6_ablation_runs/Run35_V39_Sem1Tok_NoFormatNoSwap_PW09_PWeight05_17B_s42.ipynb):** Đã chuẩn bị lại, chưa chạy; Swap OFF/Sym-TTA ON, FTW0.0, EW0.5, LR2e-4, pw0.90/p_w0.5. Đối chứng Run40 cùng seed (đã chuẩn bị, chưa chạy).
- [ ] **Wave9 Run36 — [Bỏ format s123](../experiments/training/best_student/wave9_6_ablation_runs/Run36_V39_Sem1Tok_NoFormatNoSwap_PW09_PWeight05_17B_s123.ipynb):** Đã chuẩn bị lại, chưa chạy; Swap OFF/Sym-TTA ON, FTW0.0, EW0.5, LR2e-4, pw0.90/p_w0.5. Còn thiếu Main không Swap s123.
- [ ] **Wave9 Run37 — [Bỏ format s2026](../experiments/training/best_student/wave9_6_ablation_runs/Run37_V39_Sem1Tok_NoFormatNoSwap_PW09_PWeight05_17B_s2026.ipynb):** Đã chuẩn bị lại, chưa chạy; Swap OFF/Sym-TTA ON, FTW0.0, EW0.5, LR2e-4, pw0.90/p_w0.5. Đối chứng Run38 cùng seed (đã chuẩn bị, chưa chạy).
- [ ] **Wave9 Run38 — [Mốc Main không Swap s2026](../experiments/training/best_student/wave9_6_ablation_runs/Run38_V39_Sem1Tok_NoSwapReference_PW09_PWeight05_17B_s2026.ipynb):** Đã chuẩn bị lại, chưa chạy; Swap OFF/Sym-TTA ON, FTW0.05, EW0.5, LR2e-4, pw0.90/p_w0.5. Mốc Main không Swap cho các ablations cùng seed.
- [ ] **Wave9 Run39 — [Tăng evidence weight lên 1.0 s2026](../experiments/training/best_student/wave9_6_ablation_runs/Run39_V39_Sem1Tok_NoSwapEW1_PW09_PWeight05_17B_s2026.ipynb):** Đã chuẩn bị lại, chưa chạy; Swap OFF/Sym-TTA ON, FTW0.05, EW1.0, LR2e-4, pw0.90/p_w0.5. Đối chứng Run38 cùng seed (đã chuẩn bị, chưa chạy).
- [ ] **Wave9 Run40 — [Bổ sung Main không Swap seed42 s42](../experiments/training/best_student/wave9_6_ablation_runs/Run40_V39_Sem1Tok_NoSwapReference_PW09_PWeight05_17B_s42.ipynb):** Đã chuẩn bị lại, chưa chạy; Swap OFF/Sym-TTA ON, FTW0.05, EW0.5, LR2e-4, pw0.90/p_w0.5. Mốc Main không Swap cho các ablations cùng seed.

---

## 2. Hoàn thiện ablation 1.7B ba seed trước scaling0.6B

| Nhóm tại pw0.90/p_w0.5, semantic 1-token, Swap OFF | Đã có kết quả | Đã chuẩn bị trong Wave9 | Còn thiếu sau khi chạy thành công Wave9 |
|---|---|---|---|
| Main, FTW0.05/EW0.5 | 0/3 seed | Run40 s42, Run38 s2026 | s123 |
| NoFormat, FTW0/EW0.5 | 0/3 seed | Run35/36/37 s42/s123/s2026 | 0 seed, nếu cả3 hoàn tất |
| Gold-Only, K0/EW0/FTW0.05 | 0/3 seed | Chưa chuẩn bị trong đợt6 runs | s42/s123/s2026 |
| EW1.0 thăm dò, K1660/FTW0.05 | 0/3 seed | Run39 s2026 | s42/s123 nếu đưa EW1.0 vào bảng so sánh ba seed |

- [ ] **Ưu tiên đợt kế:** Main NoSwap s123, FTW0.05/EW0.5/LR2e-4, để ghép Run38/40 thành ba seed.
- [ ] **Ưu tiên đợt kế:** Gold-Only NoSwap s42/s123/s2026, K0/EW0/FTW0.05/LR2e-4, giữ các thiết lập khác của Main mới.
- [ ] **EW1.0:** Run39 là thăm dò s2026; chỉ bổ sung s42/s123 nếu đưa cấu hình này vào bảng ba seed. Không gọi toàn bộ ablations1.7B hoàn tất chỉ vì wave cũ đủ6/6.


- [x] **Đối chứng Main / Gold-Only lịch sử, Swap ON, ba seed tại `pw=0.90, p_w=0.5`:** Đã thu đủ Main `20/26/34` và Gold-Only `33/31/32`, cùng seed `42/123/2026`. Mean/std và chênh lệch theo từng seed đã cập nhật trong báo cáo tổng hợp Wave 8. Không thay thế các nhóm NoSwap mới.
- [x] **`V3.9 Sem1Tok Gold-Only` cấu hình cũ (`pw=0.90, p_w=1.0`, `seed=2026`, `K=0, EW=0.0`)** — Đã xong (`Test 0.6667`, `Exact 0.3146`, overfit sau `e2.0` cả 3/3 seed). **3-seed `Gold-Only` cấu hình cũ: Test `0.6766 ± 0.0118`, Exact `0.3276 ± 0.0226`.** Không thay thế Run 31/32 cấu hình mới `pw=0.90, p_w=0.5`.

---

## 3. Tùy chọn mở rộng quy mô (chỉ chạy nếu muốn thêm bảng Scaling trong paper)

- [ ] **`Qwen3-0.6B` scaling — CHỜ:** Chỉ ưu tiên sau khi hoàn thiện ablation1.7B theo recipe chốt không Swap và đủ ba seed cho các nhóm cần báo cáo. Chưa chuẩn bị hoặc launch0.6B trong đợt này; không dùng các runs0.6B lịch sử khác recipe để lấp bảng mới.
- [ ] **`Qwen3-8B` (`V3.9 Sem1Tok` chốt — chỉ khi có Colab L4/A100):** khảo sát trần hiệu năng 8B so với `1.7B` và trần Teacher (`~0.70–0.72`).
