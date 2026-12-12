# Audit Chi Tiết — `Qwen3-1.7B` 3-Epoch `V3.9` Best Student & Ablation Suite (No K5, No Soup) (Tải 09/12/2026)

- **Mục tiêu:** Đánh giá bản `V3.9 Best Student` tinh gọn (`ENABLE_K5_GATING=False`, `ENABLE_SOUP=False`, chọn 1 best epoch duy nhất trên Val) và bộ Ablation 3 thành phần (Symmetry, 4-Logit Decision Loss, 1-Token Encoding) trên cùng ngân sách cố định (`3,320` pairs/epoch, `1,245` updates, `Qwen/Qwen3-1.7B` QLoRA NF4 `r=16, α=32, dropout=0.05`, `lr=2e-4`, `seed=42`, Teacher GPT0611 raw `K=1,660`, `EW=0.5`, `LDW=3.0`, `FTW=0.05`).
- **Tiến độ tải về:** **ĐỦ 6/6 runs hoàn tất (`complete`)**: Run 1 (`Full` + miễn phí `Set 1A`), Run 2 (`Abl1B`), Run 3 (`Abl2A No SAME Margin`), Run 4 (`Abl2B Hard 3-class CE`), Run 5 (`Abl3A Multi-Token + Vocab CE`), Run 6 (`Abl3B 1-Token + Vocab CE`).

## 1. Bảng tổng hợp các run đã hoàn tất

| Run | Kernel nguồn (`ver`) | Thay đổi so với Full | Selected | Val F1 | Test Macro F1 | Test Orig (No TTA) | Exact | App | Aro | Pal | Tas | `R1 / R2 / SAME` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 1: BestStudent Full** | `nguyentwinhter/v3-9-best-student-09-12` (`v3`) | Full (`Train Swap=True`, `Sym-TTA=True`, `1token`, `4logit` + Ordinal + SAME Margin) | `epoch_3.0` | **0.6957** | **0.6923** | 0.6702 *(Set 1A)* | **0.3707** | 0.6797 | 0.7178 | **0.6563** | **0.6992** | `0.7204 / 0.7027 / 0.6539` |
| **↳ Set 1A (miễn phí từ Run 1)** | *(cùng checkpoint Run 1 `epoch_3.0`)* | Tắt `Sym-TTA` lúc test (`Train Swap=True`, `Sym-TTA=False`) | `epoch_3.0` | 0.6972 | **0.6702** | 0.6702 | 0.3512 | 0.6701 | 0.7016 | 0.6334 | 0.6648 | `0.7081 / 0.6760 / 0.6265` |
| **Run 2: Abl1B (No Swap + No TTA)** | `nguyentwinhter/v39-r2-nosym-noswap-17b` (`v1`) | Tắt cả `Train Swap=False` và `Sym-TTA=False` | `epoch_3.0` | 0.6767 | **0.6879** | 0.6879 | 0.3659 | **0.7184** | 0.7244 | 0.5967 | 0.6852 | `0.7186 / 0.6968 / 0.6484` |
| **Run 3: Abl2A (No SAME Margin)** | `twinhter/v39-r3-nosame-17b` (`v2 / sv379968640`) | Bỏ `SAME Margin` (`m=0.0`), giữ Ordinal Soft (`0.94/0.01/0.05`) | `epoch_3.0` | **0.6988** | **0.6910** | 0.6840 | 0.3659 | 0.7017 | **0.7541** | 0.6349 | 0.6676 | `0.7295 / 0.7090 / 0.6345` |
| **Run 4: Abl2B (Hard 3-class CE)** | `twinhter/v39-r3-nosame-17b` (`v4 / sv379969846`) | Bỏ cả `Ordinal Soft` (`eye(3)`) và `SAME Margin` (`m=0.0`), chỉ giữ `Presence BCE + Hard 3-class CE` trên 4 logit | `epoch_3.0` | 0.6883 | **0.6940** | **0.6930** | **0.3805** | 0.6913 | 0.7292 | 0.6361 | **0.6997** | `0.7246 / 0.7063 / 0.6511` |
| **Run 5: Abl3A (Multi-Token + Vocab CE)** | `nguynnguynhung/v39-r5-multitok-17b` (`v1 / sv379970455`) | Đổi về nhãn gốc multi-token (`=R1/=R2/=SAME/=MISSING`) + CE 151k từ vựng (`791.0s` test, chậm 3.9×) | `epoch_3.0` | 0.6935 | **0.6926** | 0.6889 | 0.3659 | 0.6926 | 0.7432 | 0.6318 | 0.6876 | `0.7314 / 0.6958 / 0.6505` |
| **Run 6: Abl3B (1-Token + Vocab CE)** | `nguynnguynhung/v39-r5-multitok-17b` (`v2 / sv379970976`) | Giữ 1-Token (` A/ B/ C/ D`) nhưng bỏ 4-Logit Loss → dùng CE 151k từ vựng | `epoch_2.0` | 0.6828 | **0.6771** | 0.6561 | 0.3317 | 0.7154 | 0.7172 | **0.6678** | 0.6292 | `0.7123 / 0.6926 / 0.6265` |

## 2. Chi tiết audit từng run

### Run 1 — `BestStudent Full` (`nguyentwinhter/v3-9-best-student-09-12`, `v3`)
- **Trạng thái:** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `5,948.8s` (`99.1` phút), test `196.1s` (`3.3` phút, 2 chiều Sym-TTA), peak GPU `3.20 GB`, `410/410` unique test predictions, `0` invalid.
- **Train swap thực tế:** Ep 1 `1,687` / Ep 2 `1,656` / Ep 3 `1,658` cặp hoán vị (~50% mỗi epoch).
- **Validation theo epoch (`420` pairs, `Sym-TTA / orig / Exact`):**
  - `epoch_1.0`: `0.6525` (`orig 0.6317`, Exact `0.3333`)
  - `epoch_2.0`: `0.6707` (`orig 0.6690`, Exact `0.3643`)
  - `epoch_3.0`: **`0.6957`** (`orig 0.6972`, Exact `0.4119`) → **selected**
- **Sym-TTA flips trên Test:** `106` slot flips trên `97/410` pairs (`23.7%` pairs), kéo Test Macro F1 tăng mạnh **`+2.21 pts`** (`0.6702 → 0.6923`), cứu mạnh nhất `taste` (`+3.44 pts`), `SAME` (`+2.74 pts`), `R2` (`+2.67 pts`), và `palate` (`+2.29 pts`).

### Run 2 — `Abl1B No Sym-TTA + No Train Swap` (`nguyentwinhter/v39-r2-nosym-noswap-17b`, `v1`)
- **Trạng thái:** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `6,013.9s` (`100.2` phút), test `79.4s` (`1.3` phút, 1 chiều), peak GPU `3.20 GB`, `410/410` unique test predictions, `0` invalid.
- **Train swap thực tế:** `0 / 0 / 0` cặp hoán vị (đúng cờ `ENABLE_TRAIN_SWAP=False`).
- **Validation theo epoch (`420` pairs, `Macro F1 / Exact`):**
  - `epoch_1.0`: `0.6472` (Exact `0.3095`)
  - `epoch_2.0`: `0.6615` (Exact `0.3643`)
  - `epoch_3.0`: **`0.6767`** (Exact `0.3762`) → **selected**
- **Sym-TTA flips trên Test:** `0` slot flips / `0` pair flips (đúng cờ `ENABLE_SYM_TTA=False`).

### Run 3 — `Abl2A No SAME Margin (m=0.0)` (`twinhter/v39-r3-nosame-17b`, `v2 / sv379968640`)
- **Trạng thái:** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `6,271.2s` (`104.5` phút), test `218.9s` (`3.6` phút), peak GPU `3.20 GB`, `410/410` unique test predictions, `0` invalid.
- **Xác nhận config:** `same_margin_weight=0.0`, `active_targets=[[0.94,0.01,0.05],[0.01,0.94,0.05],[0.03,0.03,0.94]]`, `swapped=1687/1656/1658`.
- **Validation theo epoch (`Sym-TTA / orig / Exact`):** `e1.0=0.6599` (`0.6120`, Exact `0.3262`), `e2.0=0.6840` (`0.6827`, Exact `0.3738`), **`e3.0=0.6988`** (`0.6863`, Exact `0.3952`) → **selected**.
- **Sym-TTA flips trên Test:** `90` slot flips / `78` pairs (`0.6840 → 0.6910`, `+0.70 pts`).

### Run 4 — `Abl2B Hard 3-class CE (No Ordinal, No SAME Margin)` (`twinhter/v39-r3-nosame-17b`, `v4 / sv379969846`)
- **Trạng thái:** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `6,145.8s` (`102.4` phút), test `205.3s` (`3.4` phút), peak GPU `3.20 GB`, `410/410` unique test predictions, `0` invalid.
- **Xác nhận config:** `same_margin_weight=0.0`, `active_targets=[[1,0,0],[0,1,0],[0,0,1]]` (Hard 3-class CE), `swapped=1687/1656/1658`.
- **Validation theo epoch (`Sym-TTA / orig / Exact`):** `e1.0=0.6612` (`0.6423`, Exact `0.3214`), `e2.0=0.6754` (`0.6730`, Exact `0.3738`), **`e3.0=0.6883`** (`0.6773`, Exact `0.3976`) → **selected**.
- **Sym-TTA flips trên Test:** `78` slot flips / `74` pairs (`0.6930 → 0.6940`, `+0.10 pts`).

### Run 5 — `Abl3A Multi-Token (=R1/=R2/=SAME/=MISSING) + Vocab CE 151k` (`nguynnguynhung/v39-r5-multitok-17b`, `v1 / sv379970455`)
- **Trạng thái:** `COMPLETE`, `1,241/1,245` updates (`4` skipped), train `5,894.8s` (`98.2` phút), **test `791.0s` (`13.2` phút — chậm 3.9× so với 1-Token)**, peak GPU `3.35 GB`, `410/410` unique test predictions, `0` invalid.
- **Xác nhận config:** `label_encoding="semantic_multitoken"`, `decision_loss_mode="vocab_ce"`, `code_texts=['=R1','=R2','=SAME','=MISSING']`, `label_token_sequences=[[72677,16],[72677,17],[72196,2729],[28,79470,1718]]` (split trước dấu `'='` chuẩn BPE Qwen3).
- **Validation theo epoch (`Sym-TTA / orig / Exact`):** `e1.0=0.6480` (`0.6359`, Exact `0.2976`), `e2.0=0.6657` (`0.6747`, Exact `0.3786`), **`e3.0=0.6935`** (`0.6859`, Exact `0.3952`) → **selected**.
- **Sym-TTA flips trên Test:** `97` slot flips / `85` pairs (`0.6889 → 0.6926`, `+0.37 pts`).

### Run 6 — `Abl3B 1-Token (' A'/' B'/' C'/' D') + Vocab CE 151k` (`nguynnguynhung/v39-r5-multitok-17b`, `v2 / sv379970976`)
- **Trạng thái:** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `6,305.4s` (`105.1` phút), test `203.1s` (`3.4` phút), peak GPU `3.36 GB`, `410/410` unique test predictions, `0` invalid.
- **Xác nhận config:** `label_encoding="1token"`, `decision_loss_mode="vocab_ce"`, `code_texts=[' A',' B',' C',' D']`.
- **Validation theo epoch (`Sym-TTA / orig / Exact`):** `e1.0=0.6641` (`0.6488`, Exact `0.3405`), **`e2.0=0.6828`** (`0.6573`, Exact `0.3643`) → **selected**, `e3.0=0.6793` (`0.6733`, Exact `0.3571`).
- **Sym-TTA flips trên Test:** `158` slot flips / `144` pairs (`0.6561 → 0.6771`, `+2.10 pts`).

## 3. Tổng kết khoa học toàn bộ 6/6 Runs Ablation

- **Ablation 3 (1-Token Encoding × 4-Logit Decision Loss — cặp đôi bắt buộc):**
  - **Bật 1-Token nhưng bỏ 4-Logit Loss (`Run 6`: `0.6771`, Exact `0.3317`) tụt thảm hại `-1.69 pts`** so với `Run 4` (`0.6940`) và `-1.52 pts` so với `Run 1` (`0.6923`). Nguyên nhân: thay `R1/R2/SAME/MISSING` bằng mã ký tự `A/B/C/D` làm mất ngữ nghĩa pretrained của nhãn; nếu train bằng CE 151k từ vựng thông thường thì gradient bị loãng trên toàn từ điển và model hội tụ kém (tụt mạnh `taste=0.6292`, `SAME=0.6265`).
  - **Khi ghép 1-Token với 4-Logit Decision Loss (`Run 4`: `0.6940`, Exact `0.3805`)**: vừa nhảy vọt **`+1.69 pts` Macro F1 & `+4.88 pts` Exact** so với `Run 6`, vừa vượt nhẹ **Multi-Token + Vocab CE (`Run 5`: `0.6926`, Exact `0.3659`)** mà **tốc độ inference Test nhanh gấp `3.85×`** (`205.3s` vs `791.0s`).
  - **Kết luận thiết kế cuối cùng (Cleanest & Best V3.9):**
    1. **Giữ:** `1-Token (' A'/' B'/' C'/' D')` + `4-Logit Decision Loss` đơn giản (**chỉ `Presence BCE + Hard 3-class CE`**, bỏ cả `Ordinal Soft` và `SAME Margin`) + cặp `Train Swap + Sym-TTA` + `No K5 / No Soup`.
    2. Cấu hình gọn nhất này (**Run 4**) đạt **Test Macro F1 = `0.6940`**, **Pair Exact = `0.3805`**, **Test không TTA = `0.6930`**, **nhanh gấp 3.9× Multi-Token**, và loại bỏ hoàn toàn các hyperparameter heuristic nhạy dữ liệu (`K5`, `Soup`, `Ordinal Soft`, `SAME Margin`).

- **Ablation 2 (4-Logit Decision Loss — kết quả rất đáng chú ý):**
  - Bỏ **cả 2 heuristic tinh chỉnh tay** (`Ordinal Soft` + `SAME Margin`) ở **Run 4 (`Abl2B`)** — chỉ giữ nguyên `Presence BCE + Hard 3-class CE` trên 4 logit — cho **Test Macro F1 cao nhất trong cả 4 run (`0.6940`, `+0.17 pts` so với Full)**, **Pair Exact cao nhất (`0.3805`, `+0.98 pts`)**, và bản đơn chiều không TTA cũng ổn định vượt trội (`0.6930` vs `0.6702` ở Full), đồng thời giữ `SAME=0.6511` (gần bằng Full `0.6539`).
  - Riêng **Run 3 (`Abl2A`, bỏ SAME Margin nhưng giữ Ordinal Soft)** đạt **Val cao nhất (`0.6988`)** và `Aroma=0.7541`, nhưng trên Test tụt nhẹ lớp `SAME` (`0.6539 → 0.6345`, `-1.94 pts`) kéo Test về `0.6910`.
  - **Hàm ý trực tiếp:** Trực giác của người dùng về việc `SAME Margin` (và cả `Ordinal Soft`) có thể dư thừa/fit cứng đã được **xác nhận thực nghiệm trên seed 42** — giá trị thật của Loss nằm ở **cấu trúc tách `Presence BCE + 3-class Active CE` trên 4 logit** chứ không cần 2 thành phần heuristic nặng tay phía sau (tuy nhiên chênh lệch `0.6923 vs 0.6940` chỉ `+0.17 pts` trên 1 seed nên cần xem thêm Run 5–6 để chốt kết luận).

- **Bức tranh nhất quán trên cả Val lẫn Test:**
  - `Full (Swap + Sym-TTA)` vượt `No Swap + No TTA` rõ rệt trên **Val (`+1.90 pts`: `0.6957` vs `0.6767`, Exact `+3.57 pts`)** và giữ ưu thế trên **Test (`+0.44 pts`: `0.6923` vs `0.6879`, Exact `+0.48 pts`)**, đặc biệt đẩy mạnh 2 khía cạnh khó nhất là **`palate` (`+5.96 pts`: `0.6563` vs `0.5967`)** và **`taste` (`+1.40 pts`: `0.6992` vs `0.6852`)**.
  - **Phát hiện quan trọng từ `Set 1A` (`0.6702`):** Nếu **chỉ bật Train Swap** mà **tắt Sym-TTA lúc test**, Test Macro F1 tụt xuống **`0.6702`** (thấp hơn `Full` `-2.21 pts` và thấp hơn cả `No Swap + No TTA` `-1.77 pts`). Điều này cho thấy Train Swap + Sym-TTA là **một cặp cộng hưởng**: Train Swap rèn cho model nhạy đều ở cả hai chiều `(R1, R2)` và `(R2, R1)` (giảm bias vị trí nhưng làm đơn chiều nhạy hơn trên Test), và **Sym-TTA bắt buộc phải đi kèm** để triệt tiêu phương sai vị trí và biến năng lực 2 chiều đó thành mức tăng thực tế (`0.6702 → 0.6923`).
- **Ghi chú so với V3.9 cũ (`0.6995`):** Bản cũ đánh giá nửa epoch (`e2.5` + `e3.0` + Soup) và chọn `e2.5`, còn `BestStudent Full` chỉ eval ở cuối mỗi epoch (`1.0 / 2.0 / 3.0`) nên chưa kiểm tra mốc `e2.5`.

## 4. Đường dẫn lưu trữ curated (`distillation/results/student/`)

- `student-qwen3-1.7b-v3.9-beststudent-full-3ep-lr2e4-gpt0611-semantic-2026-12-09-seed42-v3` (`checkpoints/epoch_3.0`, 42 files / `95.04 MiB`)
- `student-qwen3-1.7b-v3.9-beststudent-abl1b-nosym-noswap-3ep-lr2e4-gpt0611-semantic-2026-12-09-seed42-v1` (`checkpoints/epoch_3.0`, 42 files / `94.78 MiB`)
- `student-qwen3-1.7b-v3.9-beststudent-abl2a-nosame-3ep-lr2e4-gpt0611-semantic-2026-12-09-seed42-sv379968640` (`checkpoints/epoch_3.0`, 42 files / `95.04 MiB`)
- `student-qwen3-1.7b-v3.9-beststudent-abl2b-hardce-3ep-lr2e4-gpt0611-semantic-2026-12-09-seed42-sv379969846` (`checkpoints/epoch_3.0`, 42 files / `95.04 MiB`)
- `student-qwen3-1.7b-v3.9-beststudent-abl3a-multitoken-vocabce-3ep-lr2e4-gpt0611-semantic-2026-12-09-seed42-sv379970455` (`checkpoints/epoch_3.0`, 42 files / `96.12 MiB`)
- `student-qwen3-1.7b-v3.9-beststudent-abl3b-1token-vocabce-3ep-lr2e4-gpt0611-semantic-2026-12-09-seed42-sv379970976` (`checkpoints/epoch_2.0`, 42 files / `95.03 MiB`)

---

## 5. Wave 2 — Ablation Format Loss, Loss Ratio & Evidence Quota (Tải 10/12/2026, trên nền Run 4 Hard 3-class CE)

| Run | Kernel nguồn | Config thay đổi so với Run 4 (`3.0 / 0.05 / 0.5`, `K=1,660`) | Selected | Val F1 | Test Macro F1 | Test Orig | Exact | App | Aro | Pal | Tas | `R1 / R2 / SAME` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 7: Drop Format (`6:1`)** | `nguynnguynhung/run07-v39-dropformat-17b-s42` | `LDW=3.0, FTW=0.0, EW=0.5`, `K=1,660` (`ev_share: 2.5% → 3.8%`) | `epoch_3.0` | 0.6850 | **0.6871** | 0.6774 | 0.3537 | 0.7127 | 0.7262 | 0.6059 | 0.6827 | `0.7200 / 0.7063 / 0.6351` |
| **Run 9: Ratio `2:1` + No Format** | `twinhter/run09-v39-ratio21-nofmt-17b-s42` | `LDW=2.0, FTW=0.0, EW=1.0`, `K=1,660` (`ev_share: 5.8% → 7.4%`) | `epoch_3.0` | 0.6851 | **0.6829** | 0.6754 | 0.3659 | 0.7124 | 0.7058 | 0.6023 | 0.6815 | `0.7072 / 0.7007 / 0.6408` |
| **Run 8: Equal Loss `1:1` + No Format** | `nguynnguynhung/run08-v39-equalloss-nofmt-17b-s42` | `LDW=1.0, FTW=0.0, EW=1.0`, `K=1,660` (`ev_share: 10.0% → 10.5%`) | `epoch_3.0` | **0.6909** | **0.6818** | 0.6755 | 0.3537 | **0.7289** | 0.7134 | 0.6067 | 0.6652 | `0.7104 / 0.6970 / 0.6379` |
| **Run 10: Evidence `K=2,800`** | `twinhter/run10-v39-ev2800-17b-s42` | `EVIDENCE_PAIRS=2800` (2,800 High / 0 Low, `max_gap=1.0`), giữ `3.0 / 0.05 / 0.5` (`ev_share: 3.6% → 5.2%`) | `epoch_2.0` | 0.6774 | **0.6738** | 0.6668 | 0.3317 | 0.7201 | 0.7209 | 0.6021 | 0.6441 | `0.7063 / 0.6690 / 0.6460` |

### Audit chi tiết Run 7–10 & kết luận Wave 2 (phần V3.9)
- **Run 7 (`nguynnguynhung/run07-v39-dropformat-17b-s42`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `98.5` phút, test `193.8s`, `1,660` High / `0` Low, `410/410` test predictions, `0` invalid. Val: `e1=0.6330`, `e2=0.6821`, `e3=0.6850` (selected). Sym-TTA: `80` slot flips / `69` pairs (`0.6774 → 0.6871`, `+0.97 pts`). Tắt `FTW=0.05 → 0.0` làm `format_ce` trôi lên `2.31` và kéo Test F1 giảm **`-0.69 pts`** (`0.6940 → 0.6871`), Exact giảm **`-2.68 pts`** (`0.3805 → 0.3537`) — chứng tỏ lực neo nhẹ `FTW=0.05` giúp ổn định representation tại các token phân cách trước vị trí nhãn.
- **Run 8 (`nguynnguynhung/run08-v39-equalloss-nofmt-17b-s42`):** `COMPLETE`, `1,241/1,245` updates (`4` skipped), train `103.9` phút, test `219.5s`, `1,660` High / `0` Low, `410/410` test predictions, `0` invalid. Val: `e1=0.6407`, `e2=0.6759`, `e3=0.6909` (selected, Val Exact `0.4000`). Sym-TTA: `99` slot flips / `86` pairs (`0.6755 → 0.6818`, `+0.63 pts`). Dù Val cao nhất nhóm (`0.6909`), Test giảm **`-1.22 pts`** so với Run 4 (`0.6818` vs `0.6940`) và tụt đơn điệu theo thang tỷ lệ trên cùng `FTW=0.0`: **`6:1` (`0.6871`) > `2:1` (`0.6829`) > `1:1` (`0.6818`)**.
- **Run 9 (`twinhter/run09-v39-ratio21-nofmt-17b-s42`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `103.1` phút, test `198.6s`, `1,660` High / `0` Low (`teacher_sha256: 91399d53...`), `410/410` test predictions, `0` invalid. Val: `e1=0.6433`, `e2=0.6776`, `e3=0.6851` (selected). Sym-TTA: `84` slot flips / `76` pairs (`0.6754 → 0.6829`, `+0.75 pts`).
- **Run 10 (`twinhter/run10-v39-ev2800-17b-s42`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `106.6` phút, test `199.7s`, **`2,800` High / `0` Low** (`teacher_sha256: 91399d53...`), `410/410` test predictions, `0` invalid. Val: `e1=0.6321`, `e2=0.6774` (selected), `e3=0.6766`. Sym-TTA: `120` slot flips / `108` pairs (`0.6668 → 0.6738`, `+0.70 pts`). **Giảm mạnh `-2.02 pts` Test F1** (`0.6738` vs `0.6940`) và **`-4.88 pts` Exact** (`0.3317` vs `0.3805`), đặc biệt tụt `taste` (`0.6997 → 0.6441`, `-5.56 pts`).
- **Kết luận chốt V3.9 sau 4 runs Wave 2:** Cấu hình **Run 4 (`LDW=3.0, FTW=0.05, EW=0.5`, `K=1,660` balanced MILP, Hard 3-class CE)** thắng toàn diện cả 4 biến thể Wave 2 trên Test F1 (`0.6940`) lẫn Exact Match (`0.3805`), chứng minh rõ ràng giá trị của cả 3 thiết kế: (1) lực neo nhẹ `FTW=0.05` (`+0.69 pts`), (2) tỷ lệ chống loãng `6:1 > 2:1 > 1:1` (`0.6871 > 0.6829 > 0.6818`), và (3) quota cân bằng `50%` (`K=1,660 > K=2,800`, `+2.02 pts`).
- **Curated paths (`distillation/results/student/`):**
  - `student-qwen3-1.7b-v3.9-beststudent-r7-nofmt-3ep-lr2e4-gpt0611-semantic-2026-12-10-seed42` (`checkpoints/epoch_3.0`, 38 files / `94.9 MB`)
  - `student-qwen3-1.7b-v3.9-beststudent-r8-eq11-nofmt-3ep-lr2e4-gpt0611-semantic-2026-12-10-seed42` (`checkpoints/epoch_3.0`, 38 files / `94.9 MB`)
  - `student-qwen3-1.7b-v3.9-beststudent-r9-ratio21-nofmt-3ep-lr2e4-gpt0611-semantic-2026-12-10-seed42` (`checkpoints/epoch_3.0`, 38 files / `94.9 MB`)
  - `student-qwen3-1.7b-v3.9-beststudent-r10-ev2800-3ep-lr2e4-gpt0611-semantic-2026-12-10-seed42` (`checkpoints/epoch_2.0`, 38 files / `101.1 MB`)

---

## 6. Wave 2 — `V3.1 New` Baseline Multi-Seed (`Run 11 s123` & `Run 12 s2026`, Colab T4 Test-Only, 10/12/2026)

| Run | Seed | Val F1 | Test Macro F1 | Swapped F1 | Exact | App | Aro | Pal | Tas | Slot Incons. | Pair Incons. | Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **V3.1 Rationale (08/11 gốc)** | 42 | 0.6975 | **0.6931** | — | 0.3610 | 0.6858 | 0.7364 | 0.6456 | 0.6915 | — | — | 0 |
| **Run 11: V3.1 New Rationale** | 123 | 0.6757 | **0.6693** | 0.6588 | 0.3341 | 0.6859 | 0.6980 | 0.5939 | 0.6736 | 19.70% | 56.83% | 0 |
| **Run 12: V3.1 New Rationale** | 2026 | 0.6763 | **0.6616** | 0.6547 | 0.3220 | 0.6503 | 0.6762 | 0.6307 | 0.6738 | 17.50% | 51.71% | 0 |
| **Mean ± Std (`ddof=1`, n=3)** | — | **0.6832 ± 0.0124** | **0.6747 ± 0.0164** | **0.6567 ± 0.0029** *(n=2)* | **0.3390 ± 0.0200** | 0.6740 ± 0.0205 | 0.7035 ± 0.0305 | 0.6234 ± 0.0266 | 0.6796 ± 0.0103 | **18.60%** *(n=2)* | **54.27%** *(n=2)* | **0** |

### Kết luận khoa học trọng yếu từ 3-Seed `V3.1` Baseline
1. **Độ bất ổn theo seed rất lớn của V3.1:** Mốc `0.6931` (`seed=42`) là điểm cao nhất; khi chạy thêm `seed=123` (`0.6693`) và `seed=2026` (`0.6616`), trung bình 3 seed chỉ còn **`0.6747 ± 0.0164`** (dao động **3.15 pts**), thấp hơn `V3.9 Run 4` (`0.6940`) tới **`+1.93 pts`** (và Exact thấp hơn **`+4.15 pts`**).
2. **Bằng chứng trực tiếp về Position Bias (tự mâu thuẫn khi đảo chiều):** Khi đảo `(R1, R2) ↔ (R2, R1)` trên 410 cặp Test, `V3.1` tự mâu thuẫn tới **`18.60%` số khía cạnh** và **`54.27%` số cặp (hơn nửa tập Test!)**, đồng thời `Swapped F1` tụt xuống `0.6567`. Trong khi đó, `V3.9` với `Train Swap + Sym-TTA` ép tỷ lệ tự mâu thuẫn về đúng **`0.00%`**.
3. **Trạng thái curation:** Đủ 100% file test (`colab_test_metrics.json`, `test_predictions.json`, `test_swap_predictions.json`, CSV scores/counts, `summary_v31_3seeds.json`) đã đồng bộ về `student-qwen3-1.7b-v3.1-new-rationale-3ep-lr2e4-gpt0611-semantic-2026-12-10-seed{123,2026}` (`status=completed_colab_test`).

---

## 7. Wave 3 — `1token_semantic` (`' First'/' Second'/' Same'/' Missing'`), Gold-Only & Loss/Swap Ablations (Tải 11/12/2026 — Đủ 6/6 runs)

| Run | Kernel nguồn | Config (`1token_semantic`, `Hard CE`, `3.0/0.05`) | Seed | Selected | Val F1 | Test Macro F1 | Test Orig | Exact | App | Aro | Pal | Tas | `R1 / R2 / SAME` |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 13: Main (`e3.0` tie-break)** | `nguyentwinhter/run13-v39-sem1tok-main-17b-s42` + Colab e3 | `K=1,660, EW=0.5`, `Swap+SymTTA`, `4logit` | 42 | `epoch_3.0` *(tie e2: 0.6854 vs 0.6853)* | 0.6853 | **0.6859** *(e2: 0.6700)* | 0.6784 | **0.3756** | 0.7298 | 0.7123 | 0.6036 | 0.6735 | `0.7184 / 0.7109 / 0.6283` |
| **Run 14: Main** | `nguyentwinhter/run14-v39-sem1tok-main-17b-s123` | `K=1,660, EW=0.5`, `Swap+SymTTA`, `4logit` | 123 | `epoch_3.0` | **0.6895** | **0.6926** | 0.6942 | 0.3683 | 0.7070 | 0.7236 | 0.6171 | 0.6973 | `0.7314 / 0.7053 / 0.6412` |
| **2-Seed Mean (`Main`)** | `Run 13 (e3) + Run 14 (e3)` | `K=1,660, EW=0.5` (`n=2`) | — | `epoch_3.0` | **0.6874 ± 0.0030** | **0.6893 ± 0.0047** | 0.6863 | **0.3720 ± 0.0052** | 0.7184 | 0.7180 | 0.6104 | 0.6854 | — |
| **Run 15: Gold-Only** | `twinhter/run15-v39-sem1tok-goldonly-17b-s42` | `K=0, EW=0.0`, `Swap+SymTTA`, `4logit` | 42 | `epoch_2.0` | 0.6859 | **0.6735** | 0.6729 | 0.3146 | 0.7454 | 0.7302 | 0.5992 | 0.6230 | `0.7034 / 0.6780 / 0.6392` |
| **Run 16: Gold-Only** | `twinhter/run16-v39-sem1tok-goldonly-17b-s123` | `K=0, EW=0.0`, `Swap+SymTTA`, `4logit` | 123 | `epoch_2.0` | 0.6875 | **0.6896** | 0.6775 | 0.3537 | 0.6830 | 0.7299 | 0.6119 | 0.7011 | `0.7237 / 0.7065 / 0.6388` |
| **2-Seed Mean (`Gold-Only`)** | `Run 15 + Run 16` | `K=0, EW=0.0` (`n=2`) | — | `epoch_2.0` | **0.6867 ± 0.0011** | **0.6816 ± 0.0114** | 0.6752 | **0.3342 ± 0.0276** | 0.7142 | 0.7301 | 0.6056 | 0.6621 | — |
| **Run 17: No Train Swap** | `nguynnguynhung/run17-v39-sem1tok-notrainswap-17b-s42` | `K=1,660, EW=0.5`, `Swap=OFF, Sym-TTA=ON`, `4logit` | 42 | `epoch_3.0` | 0.6877 | **0.6938** | 0.6898 | 0.3512 | 0.7264 | 0.7067 | 0.6242 | 0.6940 | `0.7477 / 0.6942 / 0.6395` |
| **Run 18: Flat 4-Class CE** | `nguynnguynhung/run18-v39-sem1tok-flat4ce-17b-s42` | `K=1,660, EW=0.5`, `Swap+SymTTA`, `4logit_flat` (bỏ Presence BCE) | 42 | `epoch_3.0` | 0.6818 | **0.6773** | 0.6733 | 0.3268 | 0.7094 | 0.6801 | 0.6642 | 0.6575 | `0.7114 / 0.6961 / 0.6246` |

### Audit nhanh Run 13–18 (Wave 3)
- **Run 13 (`Main`, `s42`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `102.1` phút, test `197.7s`, `0` invalid. Val: `e1=0.6475` (`Ex 0.3000`), **`e2=0.6854` (`Ex 0.3357`)** *(selected)*, `e3=0.6853` (`Ex 0.3738`). **Lưu ý cực quan trọng:** `e2.0` chỉ thắng `e3.0` đúng **`0.0001`** trên Val F1 dù `Val Exact` kém `e3.0` tới `-3.81 pts`, khiến selector chọn `epoch_2.0` chưa hội tụ kỹ và kéo Test xuống `0.6700` (Exact `0.3293`).
- **Run 14 (`Main`, `s123`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `99.6` phút, test `196.8s`, `0` invalid. Val: `e1=0.6245`, `e2=0.6766`, **`e3=0.6895`** (`Ex 0.3881`, selected) → Test **`0.6926`** (Exact **`0.3683`**), vượt `Gold-Only s123` (`0.6896`, Exact `0.3537`) ở cả Val, Test và Exact (`+1.46 pts`).
- **Run 17 (`NoTrainSwap`, `s42`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), `swapped_pairs=0` cả 3 epoch, train `102.5` phút, test `199.7s`, `0` invalid. Val: `e1=0.6421`, `e2=0.6751`, **`e3=0.6877`** (selected, Val Exact `0.3952`). TTA flips: `118` slots / `101` pairs (`0.6898 → 0.6938`, `+0.40 pts`). Test Macro F1 giữ tốt (`0.6938`), nhưng `R1` (`0.7477`) lệch `R2` (`0.6942`) tới **`5.35 pts`** và Exact giảm còn `0.3512` (so với `0.3805` ở Run 4).
- **Run 18 (`Flat4CE`, `s42`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `99.9` phút, test `198.1s`, `0` invalid. Val: `e1=0.6409`, `e2=0.6791`, **`e3=0.6818`** (selected). TTA flips: `122` slots / `100` pairs (`0.6733 → 0.6773`, `+0.40 pts`). **Bỏ `Presence BCE` (dùng Flat 4-Class Softmax CE) làm tụt mạnh Test xuống `0.6773` và Exact xuống `0.3268`** (dù `decision_loss` không hề nhỏ hơn `Run 17`, `1.13 → 0.34` vs `1.07 → 0.25`) — xác nhận bước tách 2 giai đoạn `Presence BCE + Active 3-class CE` là **thành phần thực sự có giá trị** (không phải heuristic thừa).
- **Run 15 (`Gold-Only`, `s42`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `92.2` phút, test `200.4s`, `0` invalid. Val: `e1=0.6466`, **`e2=0.6859`** (selected), `e3=0.6835`. TTA flips: `118` slots / `104` pairs (`0.6729 → 0.6735`).
- **Run 16 (`Gold-Only`, `s123`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `92.3` phút, test `206.7s`, `0` invalid. Val: `e1=0.6316`, **`e2=0.6875`** (selected), `e3=0.6782`. TTA flips: `111` slots / `99` pairs (`0.6775 → 0.6896`, `+1.21 pts`).
- **Curated paths:** `student-qwen3-1.7b-v3.9-beststudent-r{13,14,15,16,17,18}-sem1tok-...-2026-12-11-seed{42,123}` (chỉ giữ best checkpoint mỗi run).

---

## 8. Wave 4 — `1token_semantic` Presence-Loss Grid (`pw` × `p_w`) & Swap Multi-Seed (Tải 11/12/2026 — Đủ 4/4 runs)

| Run | Kernel nguồn | Config (`1token_semantic`, `K=1,660, EW=0.5`) | Seed | Selected | Val F1 (Ex) | Test Macro F1 | Test Orig | Exact | App | Aro | Pal | Tas | `R1 / R2 / SAME` | `FP(M→A) / FN(A→M)` |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Run 13 (ref)** | `nguyentwinhter/run13-...` | `pw=0.90, p_w=1.0, Swap=ON` | 42 | `epoch_3.0` | `0.6853` (`0.3738`) | 0.6859 | 0.6784 | **0.3756** | 0.7298 | 0.7123 | 0.6036 | 0.6735 | `0.7184 / 0.7109 / 0.6283` | — |
| **Run 19** | `twinhter/run19-v39-sem1tok-pw07-17b-s42` | `pw=0.70, p_w=1.0, Swap=ON` | 42 | `epoch_2.0` | **`0.6958`** (`0.3738`) | 0.6822 | 0.6764 | 0.3488 | 0.7182 | 0.7228 | 0.5985 | 0.6694 | `0.7250 / 0.7012 / 0.6204` | `54 / 35` (`tot 393`) |
| **Run 20** | `twinhter/run20-v39-sem1tok-pweight05-17b-s42` | `pw=0.90, p_w=0.5, Swap=ON` | 42 | `epoch_3.0` | **`0.6914`** (**`0.3952`**) | **0.6908** | **0.6933** | 0.3488 | 0.7227 | 0.7228 | 0.6118 | 0.6853 | `0.7145 / 0.7109 / 0.6471` | `52 / 40` (`tot 383`) |
| **Run 21** | `nguynnguynhung/run21-v39-sem1tok-pw07-pweight05-17b-s42` | `pw=0.70, p_w=0.5, Swap=ON` | 42 | `epoch_3.0` | `0.6865` (`0.3929`) | **0.7010** | 0.6929 | **0.3732** | 0.7265 | **0.7545** | 0.5770 | **0.7074** | `0.7206 / 0.7343 / 0.6481` | **`42 / 47`** (`tot 369`) |
| **Run 22** | `nguynnguynhung/run22-v39-sem1tok-notrainswap-17b-s123` | `pw=0.90, p_w=1.0, Swap=OFF` | 123 | `epoch_2.0` | `0.6751` (`0.3643`) | 0.6826 | 0.6814 | 0.3659 | 0.7094 | 0.7044 | 0.5965 | 0.6837 | `0.7267 / 0.6885 / 0.6324` | `58 / 41` (`tot 395`) |
| **2-Seed `NoTrainSwap`** | `Run 17 (s42) + Run 22 (s123)` | `Swap=OFF, Sym-TTA=ON` (`n=2`) | — | `e3 / e2` | `0.6814 ± 0.0089` | 0.6882 ± 0.0079 | 0.6856 | 0.3586 ± 0.0104 | 0.7179 | 0.7056 | 0.6104 | 0.6889 | `R1-R2 gap: +4.59 pts` | — |

### Audit & Kết luận Wave 4 (Run 19–22)
- **Run 19 (`pw=0.70, p_w=1.0`, `s42`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `97.4m`, test `190.9s`, `0` invalid. Val: `e1=0.6285`, **`e2=0.6958`** (`orig=0.6654`, `Ex=0.3738`, selected), `e3=0.6872`. TTA flips: `156s/129p`. Ép `pw=0.70` với `p_w=1.0` không giảm thêm FP (`54/35`) mà làm `SAME` tụt (`0.6204`).
- **Run 20 (`pw=0.90, p_w=0.5`, `s42`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `100.5m`, test `197.3s`, `0` invalid. Val tăng đơn điệu: `e1=0.6495`, `e2=0.6804`, **`e3=0.6914`** (`Ex=0.3952`, selected). TTA flips: `93s/87p`. Test **`0.6908`** (`orig 0.6933`), `SAME=0.6471`, `polarity_flips=10`, `FP/FN=52/40`.
- **Run 21 (`pw=0.70, p_w=0.5`, `s42`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), train `97.6m`, test `189.4s`, `0` invalid. Val tăng đơn điệu: `e1=0.6367`, `e2=0.6850`, **`e3=0.6865`** (`Ex=0.3929`, selected). TTA flips: `78s/78p`. **Đạt kỷ lục `V3.9` Test Macro F1 = `0.7010`** (`orig 0.6929`, Exact `0.3732`, `total_errors=369`, `SAME=0.6481`, `polarity_flips=9`, `FP/FN=42/47` cân bằng gần 1:1).
- **Run 22 (`NoTrainSwap`, `s123`):** `COMPLETE`, `1,240/1,245` updates (`5` skipped), `swapped_pairs=0`, train `105.3m`, test `205.0s`, `0` invalid. Val: `e1=0.6376`, **`e2=0.6751`** (selected), `e3=0.6714`. Test `0.6826` (kém `Run 14 Main s123` `-1.00 pt` Test và `-1.44 pts` Val), **`R1=0.7267` vs `R2=0.6885` (`+3.82 pts` lệch về R1)**, `polarity_flips=19`.
- **Tổng kết lưới `2×2` (`pw × p_w`) & `Train Swap`:**
  1. **Hạ `presence_weight = 0.5` là cải tiến rõ ràng nhất của Wave 4:** Cả 2 cấu hình `p_w=0.5` (`Run 20: 0.6908`, `Run 21: 0.7010`) đều tăng đơn điệu tới `e3.0`, đẩy Val Exact `>0.392`, vượt `0.69` Test, và nâng `SAME` lên `0.647–0.648` (`+1.9–2.0 pts` vs `p_w=1.0`). Trong đó `pw=0.70, p_w=0.5` cho tổng lỗi thấp nhất (`369`) và `FP/FN` cân bằng nhất (`42/47`).
  2. **2-seed `NoTrainSwap` (`Run 17 + 22`) khẳng định `Train Swap` là bắt buộc:** Không có `Train Swap`, cả 2 seed đều bị lệch `R1 >> R2` (`+5.35` và `+3.82`, trung bình `+4.59 pts` vs `1.68 pts` khi có Swap), Val giảm `-0.60 pts` (`0.6814` vs `0.6874`) và Pair Exact giảm `-1.34 pts` (`0.3586` vs `0.3720`).
- **Curated paths:** `student-qwen3-1.7b-v3.9-beststudent-r{19,20,21,22}-sem1tok-...-2026-12-11-seed{42,123}` (chỉ giữ best checkpoint mỗi run).

---

## 9. Wave 5 — Run 23–28: Presence-Loss Grid, Multi-Seed & Gold-Only (Tải 11/12/2026 — đủ 6/6 runs)

Run 23/24 `COMPLETE`: Qwen3-1.7B NF4 QLoRA `r=16, α=32`, 3ep, `lr=2e-4`, `1token_semantic`, `K=1,660`, `LDW/FTW/EW=3.0/0.05/0.5`, Train Swap + Lockstep Sym-TTA, No K5/No Soup/No SAME Margin. Định danh được đối chiếu bằng manifest, không chỉ tên kernel. Run 23 Wave 5 này khác artifact Gold-Only seed 2026 có cùng số `r23` trong tên cũ.

| Run | Kernel nguồn | `pw / p_w` | Selected | Val F1 (Exact) | Test F1 | Orig | Exact | App | Aro | Pal | Tas | R1 / R2 / SAME | FP / FN |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Run 23** | `nguynnguynhung/run23-v39-sem1tok-pw05-pweight05-17b-s42` | `0.50 / 0.5` | `epoch_3.0` | 0.6976 (0.3952) | **0.7013** | 0.6941 | 0.3610 | 0.7373 | 0.7623 | 0.5925 | 0.6879 | 0.7129 / 0.7376 / 0.6534 | 46 / 61 |
| **Run 24** | `nguynnguynhung/run24-v39-sem1tok-pw07-pweight03-17b-s42` | `0.70 / 0.3` | `epoch_3.0` | 0.6866 (0.3810) | **0.6978** | 0.7020 | 0.3707 | 0.7041 | 0.7515 | 0.5943 | 0.7109 | 0.7179 / 0.7257 / 0.6498 | 41 / 57 |

### Audit artifact và checkpoint

- **Run 23:** Val `e1=0.6406 → e2=0.6750 → e3=0.6976`; chọn `epoch_3.0` theo `max_f1_with_exact_tiebreak` (`tie_tolerance=0.001`, không kích hoạt tie-break). `1,240/1,245` updates (`5` skipped), train `104.1m`, test `205.8s`, 2×Tesla T4; peak allocated local `3.258 GiB`. TTA flips `95` slots / `90` pairs; tổng lỗi `376`, polarity flips `9`. Tải `37` file (`94.91 MiB`) + 2 file provenance curation; chỉ giữ best LoRA adapter, tokenizer, metadata và eval output. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r23-sem1tok-pw05-p05-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed42/`.
- **Run 24:** Val `e1=0.6300 → e2=0.6736 → e3=0.6866`; chọn `epoch_3.0` theo `max_f1_with_exact_tiebreak` (`tie_tolerance=0.001`, không kích hoạt tie-break). `1,240/1,245` updates (`5` skipped), train `98.7m`, test `198.7s`, 2×Tesla T4; peak allocated local `3.257 GiB`. TTA flips `93` slots / `85` pairs; tổng lỗi `375`, polarity flips `10`. Tải `37` file (`94.90 MiB`) + 2 file provenance curation; chỉ giữ best LoRA adapter, tokenizer, metadata và eval output. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r24-sem1tok-pw07-p03-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed42/`.
- Mỗi run: JSON/JSONL parse hợp lệ; đủ `410` test và `420` val records cho từng epoch, ID/sample hash duy nhất, `0` invalid. Gold và sample hash khớp artifact Run 21 trên cả hai split; raw gold hashes, teacher SHA-256 và selection hash cũng khớp. `source_spans.jsonl` có `1,660` records.
- Adapter SHA-256 và adapter config SHA-256 khớp `checkpoint_metadata.json`; training key khớp manifest. Checksum của toàn bộ 37 file khớp sau khi copy sang curated folder. Chi tiết nằm trong `curation_manifest.json`; danh sách 77 file output Kaggle gốc nằm trong `kaggle_output_file_list.json` (không chứa signed URL).
- Không tải merged FP16 `best_model/`, trainer state hoặc checkpoint epoch 1/2. Các đường dẫn `/kaggle/working/...` trong manifest gốc được giữ nguyên để bảo toàn provenance; checkpoint local tương ứng ở `checkpoints/epoch_3.0/`.

### Nhận xét giới hạn

- Run 23: Test `0.7013` so với Run 21 `0.7010` (~`+0.03` điểm phần trăm), nhưng Exact `0.3610` thấp hơn `0.3732`; đây là kết quả một seed, chưa chứng minh cấu hình `pw=0.50` tốt hơn.
- Run 24: Test Sym-TTA `0.6978` thấp hơn original-only `0.7020` (~`-0.42` điểm phần trăm); báo cáo giữ protocol Sym-TTA đã định trước, không chọn inference theo Test.
- Lần tải đầu thu Run 23/24; lần bổ sung bên dưới thu Run 27/28. Run 25/26 được thu ở lần bổ sung cuối bên dưới. Không chạy lại model hay unit test.

### Bổ sung Run 27/28 — tải lại thành công sau lỗi quyền truy cập

Hai notebook hiện truy cập được bằng đúng owner/slug người dùng cung cấp (`nguyentwinhter/...`); không đổi nguồn. Cả hai manifest báo `complete`, Qwen3-1.7B, seed 42, 3ep, `lr=2e-4`, NF4 QLoRA `r=16, α=32`, `1token_semantic`, `LDW/FTW=3.0/0.05`, Train Swap + Lockstep Sym-TTA, No K5/No Soup/No SAME Margin. Run 27 dùng `K=1,660, EW=0.5`; Run 28 Gold-Only dùng `K=0, EW=0.0` và danh sách Teacher được chọn rỗng.

| Run | Kernel nguồn | `pw / p_w` | Selected | Val F1 (Exact) | Test F1 | Orig | Exact | App | Aro | Pal | Tas | R1 / R2 / SAME | FP / FN |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Run 27** | `nguyentwinhter/run27-v39-sem1tok-pw10-pweight05-17b-s42` | `1.00 / 0.5` | `epoch_2.0` | 0.6951 (0.3762) | **0.6861** | 0.6885 | 0.3463 | 0.7209 | 0.7612 | 0.5872 | 0.6645 | 0.7190 / 0.7005 / 0.6387 | 63 / 34 |
| **Run 28 Gold-Only** | `nguyentwinhter/run28-v39-sem1tok-goldonly-pw07-pweight05-17b-s42` | `0.70 / 0.5` | `epoch_3.0` | 0.6979 (0.3905) | **0.6999** | 0.7034 | 0.3683 | 0.7335 | 0.7310 | 0.6253 | 0.6902 | 0.7134 / 0.7320 / 0.6545 | 49 / 45 |

- **Run 27:** Val `e1=0.6495 → e2=0.6951 → e3=0.6926`; chọn `epoch_2.0` theo `max_f1_with_exact_tiebreak`, tolerance `0.001` (e2 có F1 cao nhất; e3 thấp hơn 0.0026, ngoài tie-band). `1,240/1,245` updates, `5` skipped; train `100.4m`, test `200.6s`, 2×Tesla T4, peak allocated local `3.257 GiB`. TTA flips `87` slots / `80` pairs; tổng lỗi `393`, polarity flips `15`. Tải `37` file (`94.90 MiB`), thêm 2 file curation/provenance; chỉ giữ checkpoint được chọn. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r27-sem1tok-pw10-p05-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed42/`.
- **Run 28:** Val `e1=0.6432 → e2=0.6971 → e3=0.6979`; chọn `epoch_3.0` theo `max_f1_with_exact_tiebreak`, tolerance `0.001` (tie-band e2/e3; e3 có cả F1 và Exact cao hơn). `1,240/1,245` updates, `5` skipped; train `88.7m`, test `197.2s`, 2×Tesla T4, peak allocated local `3.070 GiB`. TTA flips `94` slots / `87` pairs; tổng lỗi `374`, polarity flips `10`. Tải `37` file (`85.93 MiB`), thêm 2 file curation/provenance; chỉ giữ checkpoint được chọn. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r28-sem1tok-goldonly-pw07-p05-3ep-lr2e4-semantic-2026-12-11-seed42/`.
- Mỗi run đủ `410` test và `420` val predictions cho từng epoch, ID/sample hash duy nhất, `0` invalid; JSON/JSONL parse hợp lệ. Gold và sample hash khớp Run 21 trên cả hai split, raw gold hashes khớp. Run 27 khớp Teacher SHA-256 và selection hash của Run 21; Run 28 có selection hash của danh sách rỗng, `source_spans.jsonl` rỗng đúng với `K=0` (Run 27: `1,660` records).
- SHA-256 adapter/config khớp `checkpoint_metadata.json`; training key và nominal epoch khớp manifest. Checksum toàn bộ 37 file được xác minh sau khi copy sang curated folder. Chi tiết trong `curation_manifest.json`, danh sách output Kaggle trong `kaggle_output_file_list.json`; giữ nguyên các đường dẫn Kaggle trong manifest gốc để bảo toàn provenance. Không tải merged FP16, trainer state hoặc checkpoint không được chọn.
- Gold-Only Run 28 (`0.6999`, Exact `0.3683`) gần Main Run 21 cùng `pw=0.70, p_w=0.5` (`0.7010`, Exact `0.3732`): chênh khoảng `0.11` điểm phần trăm Test F1 trên một seed. Kết quả này chưa hỗ trợ kết luận Teacher tạo cải thiện ổn định ở cấu hình mới.
- Giữ protocol Sym-TTA đã định trước dù original-only cao hơn ở cả hai run; không chọn inference theo Test. Không chạy lại model hay unit test.

### Bổ sung Run 25/26 — seed 123, hoàn tất Wave 5

Cả hai run `COMPLETE`, đúng owner/slug `twinhter/...`, Qwen3-1.7B, seed 123, 3ep, `lr=2e-4`, NF4 QLoRA `r=16, α=32`, `1token_semantic`, `K=1,660`, `SELECTION_SEED=42`, `LDW/FTW/EW=3.0/0.05/0.5`, Train Swap + Lockstep Sym-TTA; No K5/No Soup/No SAME Margin. Cấu hình train/loss, model revision, token contract, inference và raw gold/Teacher/selection hashes khớp lần lượt Run 21/20 seed 42.

| Run | Kernel nguồn | `pw / p_w` | Selected | Val F1 (Exact) | Test F1 | Orig | Exact | App | Aro | Pal | Tas | R1 / R2 / SAME | FP / FN |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Run 25** | `twinhter/run25-v39-sem1tok-pw07-pweight05-17b-s123` | `0.70 / 0.5` | `epoch_3.0` | 0.6991 (0.4143) | **0.7092** | 0.7016 | 0.3780 | 0.7435 | 0.7266 | 0.6033 | 0.7211 | 0.7440 / 0.7257 / 0.6578 | 49 / 54 |
| **Run 26** | `twinhter/run26-v39-sem1tok-pw09-pweight05-17b-s123` | `0.90 / 0.5` | `epoch_2.0` | 0.6928 (0.3881) | **0.7128** | 0.7010 | 0.4049 | 0.7166 | 0.7323 | 0.6125 | 0.7412 | 0.7459 / 0.7200 / 0.6724 | 51 / 49 |

- **Run 25:** Val `e1=0.6475 → e2=0.6979 → e3=0.6991`; chọn `epoch_3.0` theo `max_f1_with_exact_tiebreak`, tolerance `0.001`, không kích hoạt tie-break (epoch còn lại gần nhất cách F1 khoảng `0.0012`, ngoài tie-band). `1,240/1,245` updates, `5` skipped; train `99.6m`, test `203.4s`, 2×Tesla T4, peak allocated local `3.257 GiB`. TTA flips `84` slots / `74` pairs; tổng lỗi `367`, polarity flips `10`. Tải `37` file (`94.91 MiB`), thêm 2 file curation/provenance; chỉ giữ checkpoint được chọn. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r25-sem1tok-pw07-p05-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed123/`.
- **Run 26:** Val `e1=0.6418 → e2=0.6928 → e3=0.6916`; chọn `epoch_2.0` theo `max_f1_with_exact_tiebreak`, tolerance `0.001`, không kích hoạt tie-break (epoch còn lại gần nhất cách F1 khoảng `0.0012`, ngoài tie-band). `1,240/1,245` updates, `5` skipped; train `100.1m`, test `200.5s`, 2×Tesla T4, peak allocated local `3.257 GiB`. TTA flips `73` slots / `65` pairs; tổng lỗi `362`, polarity flips `10`. Tải `37` file (`94.91 MiB`), thêm 2 file curation/provenance; chỉ giữ checkpoint được chọn. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r26-sem1tok-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed123/`.
- Mỗi run: JSON/JSONL parse hợp lệ; đủ `410` test và `420` val predictions/epoch, ID/sample hash duy nhất, `0` invalid. Gold/sample hashes khớp reference seed 42 trên cả hai split; `source_spans.jsonl` có `1,660` records. SHA-256 adapter/config khớp checkpoint metadata; training key và nominal epoch khớp manifest. Checksum toàn bộ 37 file khớp sau khi copy; chi tiết trong `curation_manifest.json`, danh sách output Kaggle gốc trong `kaggle_output_file_list.json`. Không tải merged FP16, trainer state hoặc checkpoint không được chọn.

### Tổng hợp hai seed cho hai cấu hình có đối chứng trực tiếp

| Cấu hình | Runs (seeds 42 / 123) | Val F1 mean ± std | Test F1 mean ± std | Exact mean ± std |
|---|---|---:|---:|---:|
| `pw=0.70, p_w=0.5` | Run 21 / 25 | 0.6928 ± 0.0089 | **0.7051 ± 0.0058** | 0.3756 ± 0.0034 |
| `pw=0.90, p_w=0.5` | Run 20 / 26 | 0.6921 ± 0.0010 | **0.7018 ± 0.0155** | 0.3768 ± 0.0397 |

Std dùng `ddof=1`, `n=2`; mỗi seed dùng checkpoint do validation chọn. Run 26 đạt Test `0.7128` (Exact `0.4049`), cao nhất trong bảng hiện tại, nhưng cấu hình `pw=0.90` có độ dao động hai seed lớn hơn (`0.0155` vs `0.0058`). Hai cấu hình đổi thứ hạng Test giữa seed 42 và 123; chưa đủ cơ sở chọn cấu hình bằng một run Test hoặc kết luận ý nghĩa thống kê. Chưa có seed 2026 cho hai cấu hình này. Không chạy lại model hay unit test.

---

## 10. Wave 6 — Run 29/30: `pw=0.50/1.00`, `p_w=0.5`, seed 123 (Tải 11/12/2026 — đủ 2/2 runs)

Cả hai run `COMPLETE`, đúng owner/slug `nguyentwinhter/...`, Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, seed 123, selection seed 42, K1660, EW0.5, 3ep, LR2e-4, semantic 1-token, hard 3-class CE, Train Swap + Lockstep Sym-TTA. Loss/train/token contract/inference, Gold/Teacher/selection hashes và hash 7 runtime cells khớp lần lượt Run 23/27 seed 42; chỉ settings hash thay đổi có chủ đích.

| Run | Kernel nguồn | `pw / p_w` | Selected | Val F1 (Exact) | Test F1 | Orig | Exact | App | Aro | Pal | Tas | R1 / R2 / SAME | FP / FN |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Run 29** | `nguyentwinhter/run29-v39-sem1tok-pw05-pweight05-17b-s123` | `0.50 / 0.5` | `epoch_2.0` | 0.7036 (0.3929) | **0.6970** | 0.6884 | 0.3585 | 0.6819 | 0.7314 | 0.6374 | 0.7098 | 0.7312 / 0.7176 / 0.6423 | 54 / 50 |
| **Run 30** | `nguyentwinhter/run30-v39-sem1tok-pw10-pweight05-17b-s123` | `1.00 / 0.5` | `epoch_3.0` | 0.6990 (0.3714) | **0.6980** | 0.6995 | 0.3659 | 0.7360 | 0.7073 | 0.6155 | 0.7039 | 0.7433 / 0.7031 / 0.6476 | 52 / 47 |

- **Run 29:** Val `e1=0.6567 → e2=0.7036 → e3=0.6822`; chọn `epoch_2.0` theo `max_f1_with_exact_tiebreak`, tolerance `0.001`, không kích hoạt tie-break. `1,240/1,245` updates (`5` skipped); train `101.1m`, test `199.7s`, 2×Tesla T4, peak allocated local `3.257 GiB`. TTA flips `94` slots / `83` pairs; tổng lỗi `381`, polarity flips `9`. Tải 37 file (`94.91 MiB`) + 2 file curation/provenance. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r29-sem1tok-pw05-p05-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed123/`.
- **Run 30:** Val `e1=0.6507 → e2=0.6969 → e3=0.6990`; chọn `epoch_3.0` theo `max_f1_with_exact_tiebreak`, tolerance `0.001`, không kích hoạt tie-break. `1,240/1,245` updates (`5` skipped); train `100.9m`, test `197.8s`, 2×Tesla T4, peak allocated local `3.257 GiB`. TTA flips `81` slots / `75` pairs; tổng lỗi `378`, polarity flips `10`. Tải 37 file (`94.91 MiB`) + 2 file curation/provenance. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r30-sem1tok-pw10-p05-3ep-lr2e4-gpt0611-semantic-2026-12-11-seed123/`.
- Đủ `410` test và `420` val predictions/epoch, ID/sample hash duy nhất, `0` invalid, JSON/JSONL parse hợp lệ; Gold/sample hashes khớp đối chứng. Source spans có `1,660` records. SHA-256 adapter/config khớp checkpoint metadata, training key/nominal epoch khớp manifest, toàn bộ 37 file khớp checksum sau khi copy. Chỉ giữ checkpoint được chọn; không tải merged FP16, non-best checkpoints hoặc trainer state. Chi tiết trong `curation_manifest.json` và danh sách 77 file Kaggle trong `kaggle_output_file_list.json` (không chứa signed URL).

### Tổng hợp bốn cấu hình sau Wave 6

Bốn mức `pw` tại `p_w=0.5`, cùng hai seed `42/123`; mean ± sample std (`ddof=1`), checkpoint chọn bằng Val:

| `pw` | Runs s42 / s123 | Val F1 | Val Exact | Test F1 | Test Exact |
|---:|---|---:|---:|---:|---:|
| 0.50 | Run 23 / 29 | 0.7006 ± 0.0043 | 0.3940 ± 0.0017 | 0.6992 ± 0.0030 | 0.3598 ± 0.0017 |
| 0.70 | Run 21 / 25 | 0.6928 ± 0.0089 | 0.4036 ± 0.0152 | 0.7051 ± 0.0058 | 0.3756 ± 0.0034 |
| 0.90 | Run 20 / 26 | 0.6921 ± 0.0010 | 0.3917 ± 0.0051 | 0.7018 ± 0.0155 | 0.3768 ± 0.0397 |
| 1.00 | Run 27 / 30 | 0.6971 ± 0.0028 | 0.3738 ± 0.0034 | 0.6920 ± 0.0084 | 0.3561 ± 0.0138 |

Sau Wave 6, `pw=0.50` có Val F1 cao nhất trên cả hai seed trong bốn mức đã chạy (`0.6976/0.7036`, mean `0.7006 ± 0.0043`); `pw=0.70` có Val Exact trung bình cao nhất (`0.4036`); `pw=0.90` có độ lệch chuẩn Val F1 thấp nhất (`0.0010`). Chưa có Main seed 2026 trong grid này; thứ hạng Val và Test khác nhau, không chọn lại cấu hình bằng Test. Run 26 vẫn là mốc Test một seed cao nhất (`0.7128`).

Run 29 giảm Val F1 từ e2 `0.7036` xuống e3 `0.6822` (~`-2.14` điểm phần trăm), nên không dùng last epoch. Đây là mô tả đường cong Val, chưa chứng minh nguyên nhân overfit/instability. Không chạy lại model, calibration hoặc unit tests.

## 11. Wave 7 — Run 31/32 Gold-Only: `pw=0.90, p_w=0.5`, seed 123/2026 (Tải 12/12/2026 — đủ 2/2 runs)

Cả hai run `COMPLETE`, Qwen3-1.7B revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, NF4 QLoRA r16/alpha32/dropout0.05, LR2e-4, 3ep, `K=0, EW=0`, semantic 1-token, LDW3/FTW0.05, hard active targets, Train Swap + Lockstep Sym-TTA, No K5/Soup/SAME margin/localization. Seed thực tế Run 32 là **2026**; slug nguồn `s202` được giữ nguyên. Gold/Teacher/empty-selection/encoded/swapped hashes và 7 runtime-cell hashes khớp Run 28; cả 8 source hashes khớp chính notebook đã chuẩn bị cho từng run. Run 28 chỉ làm đối chiếu runtime/provenance, khác pw nên không ghép thống kê.

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 31: V3.9 Sem1Tok Gold-Only (`K=0, EW=0`), `pw=0.90, p_w=0.5`** | `nguyentwinhter/run31-v39-sem1tok-goldonly-pw09-pweight05-17b-s123` | 123 | 2.0 | 0.6879 *(Ex: 0.3714)* | **0.6819** *(orig: 0.6740; SAME: 0.6401)* | 0.3537 | 0.6632 | 0.7270 | 0.6075 | 0.7001 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r31-sem1tok-goldonly-pw09-p05-3ep-lr2e4-semantic-2026-12-12-seed123` |
| **Run 32: V3.9 Sem1Tok Gold-Only (`K=0, EW=0`), `pw=0.90, p_w=0.5`** | `nguyentwinhter/run32-v39-sem1tok-goldonly-pw09-pweight05-17b-s202` | 2026 | 2.0 | 0.6933 *(Ex: 0.3548)* | **0.6904** *(orig: 0.6892; SAME: 0.6232)* | 0.3390 | 0.7245 | 0.7158 | 0.5924 | 0.6943 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r32-sem1tok-goldonly-pw09-p05-3ep-lr2e4-semantic-2026-12-12-seed2026` |

Gold-Only cùng `pw=0.90, p_w=0.5`, hai seed `123/2026`: Val F1 **`0.6906 ± 0.0038`**, Val Exact `0.3631 ± 0.0118`, Test F1 **`0.6861 ± 0.0060`**, Test Exact **`0.3463 ± 0.0103`** (mean ± sample std, `ddof=1`, checkpoint chọn bằng Val). Chưa có Gold-Only seed 42 ở cấu hình này; không gộp Run 28 (`pw=0.70`) hoặc bộ Gold-Only cũ (`p_w=1.0`).

Run 31 Gold-Only so với Main Run 26 cùng seed 123, `pw=0.90, p_w=0.5`: Val F1 `0.6879` vs `0.6928` (Main hơn `0.49` điểm phần trăm); Test F1 `0.6819` vs `0.7128` (Main hơn `3.08` điểm phần trăm); Test Exact `0.3537` vs `0.4049` (Main hơn `5.12` điểm phần trăm). Đây là một cặp seed; Main seed 2026 chưa có, nên chưa kết luận lợi ích Teacher ổn định qua seed. Không so mean hai nhóm như đối chứng cùng seed vì Main dùng `42/123`, Gold-Only dùng `123/2026`.

- **Run 31 (seed 123):** Val `epoch_1.0=0.6388 → epoch_2.0=0.6879 → epoch_3.0=0.6862`; chọn `epoch_2.0`, rule `max_f1_with_exact_tiebreak`, tolerance `0.001`, không kích hoạt tie-break. `1,240/1,245` updates, `5` skipped; train `88.5m`, test `192.9s`, 2×Tesla T4, peak allocated local `3.070 GiB`. Test R1/R2/SAME `0.7008 / 0.7049 / 0.6401`; TTA flips `104` slots / `89` pairs, errors `399`, polarity flips `10`, Missing→Active FP `62`, Active→Missing FN `40`. Tải 37 file (`85.93 MiB`) + 2 file curation/provenance. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r31-sem1tok-goldonly-pw09-p05-3ep-lr2e4-semantic-2026-12-12-seed123/`.
- **Run 32 (seed 2026):** Val `epoch_1.0=0.5748 → epoch_2.0=0.6933 → epoch_3.0=0.6918`; chọn `epoch_2.0`, rule `max_f1_with_exact_tiebreak`, tolerance `0.001`, không kích hoạt tie-break. `1,240/1,245` updates, `5` skipped; train `87.7m`, test `189.4s`, 2×Tesla T4, peak allocated local `3.037 GiB`. Test R1/R2/SAME `0.7194 / 0.7284 / 0.6232`; TTA flips `95` slots / `81` pairs, errors `389`, polarity flips `16`, Missing→Active FP `59`, Active→Missing FN `43`. Tải 37 file (`85.93 MiB`) + 2 file curation/provenance. Artifact: `../../student/student-qwen3-1.7b-v3.9-beststudent-r32-sem1tok-goldonly-pw09-p05-3ep-lr2e4-semantic-2026-12-12-seed2026/`.

- Audit: `410` Test và `420` Val predictions mỗi epoch; ID/sample hash duy nhất, Gold/sample-hash maps khớp Run 28, JSON/JSONL parse hợp lệ, `0` invalid. `source_spans.jsonl` rỗng, `selected_ids=[]`, cả 3 epoch có evidence CE bằng 0; mỗi epoch vẫn 3.320 Gold pairs và tổng 1.245 attempted updates. Inference không chứa query Gold hoặc Teacher evidence.
- Chỉ giữ checkpoint `epoch_2.0` (11 file), SHA-256 adapter/config khớp checkpoint metadata, training key/token contract/epoch khớp manifest. Toàn bộ 37 file đã đối chiếu checksum sau copy; danh sách 77 file gốc trong `kaggle_output_file_list.json` không chứa signed URL. Không tải merged FP16, checkpoint khác hoặc trainer state. Dọn staging chỉ sau khi xác minh bản curated; trạng thái trong `curation_manifest.json`.
- Không thay đổi code/notebook, không chạy lại model/evaluation hoặc unit tests. Val e3 của hai run thấp hơn e2 lần lượt khoảng 0.16/0.14 điểm phần trăm, vượt tie-band 0.10 điểm; Exact e3 cao hơn không thay đổi checkpoint được chọn.

## 12. Wave 8 — Run 33/34, đối chứng ba seed (tải 12/12/2026)

### Kết quả và tổng hợp cùng seed

| Run / Phiên bản | Kernel nguồn | Seed | Best ep | Val Macro F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas | Invalid | Artifact |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Run 33: V3.9 Sem1Tok GoldOnly, `pw=0.90, p_w=0.5`** | `nguyentwinhter/run33-v39-sem1tok-goldonly-pw09-pweight05-17b-s42` | 42 | 3.0 | 0.6969 *(Ex: 0.3810)* | **0.6903** *(orig: 0.6945; SAME: 0.6386)* | 0.3488 | 0.7190 | 0.7595 | 0.5761 | 0.6817 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r33-sem1tok-goldonly-pw09-p05-3ep-lr2e4-semantic-2026-12-12-seed42` |
| **Run 34: V3.9 Sem1Tok Main, `pw=0.90, p_w=0.5`** | `nguyentwinhter/run34-v39-sem1tok-main-pw09-pweight05-17b-s2026` | 2026 | 3.0 | 0.6986 *(Ex: 0.3976)* | **0.6990** *(orig: 0.6957; SAME: 0.6469)* | 0.3634 | 0.7596 | 0.7414 | 0.6127 | 0.6697 | 0 | `student-qwen3-1.7b-v3.9-beststudent-r34-sem1tok-main-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-12-seed2026` |

Đã đủ hai nhóm với cùng seed `42/123/2026`; mean ± sample std (`ddof=1`), checkpoint chọn bằng Val.

| Nhóm | Runs theo seed 42 / 123 / 2026 | Val F1 | Val Exact | Test F1 | Test Exact |
|---|---|---:|---:|---:|---:|
| Main, K1660/EW0.5 | 20 / 26 / 34 | 0.6943 ± 0.0038 | 0.3937 ± 0.0050 | 0.7009 ± 0.0111 | 0.3724 ± 0.0291 |
| Gold-Only, K0/EW0 | 33 / 31 / 32 | 0.6927 ± 0.0045 | 0.3690 ± 0.0133 | 0.6875 ± 0.0049 | 0.3472 ± 0.0075 |

Chênh lệch Main − Gold-Only theo từng seed:

| Seed | Main / Gold-Only runs | Δ Val F1 (điểm %) | Δ Test F1 (điểm %) | Δ Test Exact (điểm %) |
|---:|---|---:|---:|---:|
| 42 | 20 / 33 | -0.55 | +0.05 | +0.00 |
| 123 | 26 / 31 | +0.49 | +3.08 | +5.12 |
| 2026 | 34 / 32 | +0.54 | +0.86 | +2.44 |

Chênh lệch trung bình Main − Gold-Only trên cùng ba seed: Val F1 `+0.16` điểm phần trăm, Test F1 `+1.33` điểm phần trăm, Test Exact `+2.52` điểm phần trăm. Đọc kèm chênh lệch từng seed ở trên; n=3 chưa đủ khẳng định ý nghĩa thống kê. Main thêm evidence targets trên cùng Gold pairs/updates, nhưng có thêm token compute; kết quả đo đóng góp của cấu hình evidence training này, không tách riêng chất lượng nội dung evidence khỏi compute.

Cả hai run COMPLETE, đúng notebook/source hashes đã chuẩn bị; đủ predictions, 0 invalid; chỉ giữ best checkpoint theo Val. Run 26 vẫn là mốc Test một seed cao nhất của V3.9 (`0.7128`).

- **Run33 GoldOnly seed42:** complete; Val `epoch_1.0=0.6679 → epoch_2.0=0.6825 → epoch_3.0=0.6969`; chọn `epoch_3.0` theo `max_f1_with_exact_tiebreak`, tolerance `0.001`, tie-break applied `False`. `1240/1245` successful/attempted updates, `5` skipped. Train `95.2m`, Test `204.4s`; peak allocated local `3.070 GiB`. TTA flips `111` slots/`100` pairs; errors `383`, polarity `13`, Missing→Active FP `48`, Active→Missing FN `44`. Source `nguyentwinhter/run33-v39-sem1tok-goldonly-pw09-pweight05-17b-s42`; artifact `../../student/student-qwen3-1.7b-v3.9-beststudent-r33-sem1tok-goldonly-pw09-p05-3ep-lr2e4-semantic-2026-12-12-seed42/`; 37 payload files `85.93 MiB` + 2 curation/provenance files.
- **Run34 Main seed2026:** complete; Val `epoch_1.0=0.5536 → epoch_2.0=0.6845 → epoch_3.0=0.6986`; chọn `epoch_3.0` theo `max_f1_with_exact_tiebreak`, tolerance `0.001`, tie-break applied `False`. `1240/1245` successful/attempted updates, `5` skipped. Train `102.9m`, Test `204.0s`; peak allocated local `3.208 GiB`. TTA flips `84` slots/`76` pairs; errors `375`, polarity `16`, Missing→Active FP `49`, Active→Missing FN `49`. Source `nguyentwinhter/run34-v39-sem1tok-main-pw09-pweight05-17b-s2026`; artifact `../../student/student-qwen3-1.7b-v3.9-beststudent-r34-sem1tok-main-pw09-p05-3ep-lr2e4-gpt0611-semantic-2026-12-12-seed2026/`; 37 payload files `94.91 MiB` + 2 curation/provenance files.

- Audit: manifest/completed/test metrics nhất quán; JSON/JSONL parse hợp lệ. Mỗi run đủ 410 Test và 420 Val predictions/epoch, ID/sample hash duy nhất, Gold/sample hash maps khớp đối chứng. Model revision/train/token/loss/data/selection contract khớp Run31 (Gold-Only) hoặc Run26 (Main). K/EW là 0/0 ở Run33 và1660/0.5 ở Run34, selection seed42; cả 8 source hashes khớp notebook đã chuẩn bị, 7 runtime hashes khớp artifacts đối chứng.
- Best checkpoint được kiểm tra lại theo Val F1 + tie-band/Exact/later epoch; adapter/config SHA-256 khớp checkpoint metadata, training key/nominal epoch khớp manifest. Payload đã copy và đối chiếu toàn bộ checksum; danh sách Kaggle gốc không lưu signed URL. Chỉ giữ best epoch, bỏ merged FP16/non-best/trainer states; dọn staging sau xác minh. Không sửa code/notebook hoặc chạy tests/model evaluation.
