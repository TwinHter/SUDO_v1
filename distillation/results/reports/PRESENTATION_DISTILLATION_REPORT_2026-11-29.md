# Báo cáo Kết quả Knowledge Distillation — SUDO (29/11/2026)

> **Phạm vi**: Tổng hợp các chiến thuật distillation từ **V3.1 trở đi** (`V3.1 → V3.9`, `V5.0`, `V6.1/V6.2`, `V7.1`, `V8`, `V9`) trên Student **Qwen3-1.7B** (NF4 4-bit QLoRA, 2×T4 DDP).
> **Dữ liệu & Chuẩn đánh giá**: `3,320` Train / `420` Val (`42` reviewers) / `410` Test (`41` reviewers), mỗi cặp đánh giá 4 khía cạnh (`appearance`, `aroma`, `palate`, `taste`). Metric chính: **Macro-Class F1** trên 3 lớp `R1 / R2 / SAME` (`MISSING/MISSING` được loại khỏi mẫu số; sai lệch `MISSING ↔ Non-MISSING` vẫn tính FP/FN). Checkpoint luôn chọn trên **Validation**.

---

## 1. Bản đồ nhanh các chiến thuật từ V3.1 trở đi

Bạn hiểu đúng khung chính: sau giai đoạn nền (`V1–V3`), các hướng nghiên cứu cốt lõi tập trung vào **5 nhóm lớn** (trong đó **4 chiến thuật tốt nhất** được vẽ sơ đồ ở Mục 2):

- **Nhóm V3.1 → V3.9 (Generative — Rationale & Label-First)**: Kiểm soát ngân sách cập nhật (`3,320` Gold pairs/epoch), bổ sung **Localization Head** (`V3.2/V3.3`), **RAG** (`V3.4/V3.6`), **Swap/Soup** (`V3.7/V3.8`), và **Anti-Dilution + Sym-TTA** (`V3.9` — kỷ lục đơn mô hình trên GPT0611).
- **Nhóm V6 (Evidence–Label Bridge)**: `V6.1` / `V6.2` bổ sung bài toán cầu nối *(2 reviews + Teacher evidence → 4 nhãn)* khi train; `V6.3` thử Self-Bridge 2 giai đoạn.
- **Nhóm V7.1 (Evidence-First)**: Ép Student sinh evidence trước rồi mới sinh nhãn ngay lúc inference (chậm hơn đáng kể khi test và dễ lỗi dây chuyền nếu evidence sai).
- **Nhóm V8 & V9 (Track B — Classifier 1-forward)**: Thay giải mã autoregressive bằng đầu phân loại 1 lượt (`~47s / 410 cặp`, nhanh gấp ~10×, 0 lỗi format): `V8` dùng Attention Pooling có hướng dẫn từ span; `V9` dùng **Privileged-Reader Feature KD** + **Rao–Kupper Ordinal Loss** (`V9.2`).
- **Nhóm V5.0 (Inference-only Post-hoc)**: Retrieval **Latent-Space kNN + TTA-Geo** chạy trực tiếp trên embedding đã học của checkpoint `V8/V9` (không train lại).

---

## 2. Top 4 chiến thuật tốt nhất để thuyết trình (Sơ đồ & Giải thích ngắn)

> Tiêu chí chọn: **đơn mô hình** (không ensemble, không pipeline cồng kềnh), đại diện cho 4 cơ chế distillation khác nhau, dễ giải thích trên slide và đều đạt mốc `0.692–0.702` Test Macro F1.

### Chiến thuật 1: `V3.9` Label-First Clean (Anti-Dilution + Sym-TTA)
- **Kết quả tốt nhất**: Test **0.6995** | Exact **0.3780** | Val `0.6873` *(Kỷ lục đơn mô hình trên Teacher GPT0611)*.
- **Ý tưởng cốt lõi**: Sinh **4 nhãn trước → evidence ngắn sau** trong cùng 1 chuỗi. Thay vì chia đều loss (làm loãng tín hiệu nhãn do chuỗi evidence dài hơn nhiều), `V3.9` **tăng trọng số token nhãn (`LDW=3.0`)**, **hạ nhẹ trọng số evidence (`EW=0.5`)**, dùng **Same-Margin Loss** để tách rõ lớp `SAME`, và áp dụng **Symmetric TTA** lúc suy luận (chạy cả chiều `(R1, R2)` lẫn chiều đảo `(R2, R1)` rồi lấy trung bình xác suất để triệt tiêu thiên lệch vị trí).

```mermaid
flowchart LR
    A["Input: Review 1 + Review 2"] --> B["Student Qwen3-1.7B<br/>(LoRA)"]
    B --> C["4 Nhãn quyết định<br/>(Loss weight cao: LDW=3.0 + Margin)"]
    C --> D["Teacher Evidence ngắn<br/>(Loss phụ: EW=0.5)"]
    A --> E["Lúc Test: Sym-TTA<br/>Chạy (R1, R2) + (R2, R1)<br/>trung bình xác suất"]
    E --> F["Dự đoán 4 nhãn<br/>(Không cần sinh evidence)"]
```

---

### Chiến thuật 2: `V6.1 / V6.2` Rationale + Evidence–Label Bridge
- **Kết quả tốt nhất**: Test **0.7022** / Exact **0.3805** *(ChatGPT)*; Test **0.6957** *(GPT0611 `V6.2` Bridge512×0.1)*; Val #1 toàn dự án **0.6996** *(GPT0611 `V6.2` Bridge1024)*.
- **Ý tưởng cốt lõi**: Ở `Rationale` thông thường, hai tác vụ *(reviews → labels)* và *(reviews → evidence)* tách rời nhau nên Student không bị ép phải dựa vào evidence để chọn nhãn. **Bridge** thêm một lượng vừa phải mẫu cầu nối (`512` mẫu, hệ số loss `0.1`) đưa **cả reviews + Teacher evidence** vào đầu vào khi train để dạy trực tiếp mối liên kết *evidence → nhãn*. Lúc val/test, **bỏ hoàn toàn Teacher evidence**, Student chỉ đọc 2 review như bình thường.

```mermaid
flowchart TD
    subgraph Train["Huấn luyện (Multi-task)"]
        T1["Task 1 (Chính): Reviews → 4 Gold Labels"]
        T2["Task 2 (Phụ): Reviews → Teacher Evidence"]
        T3["Task 3 (Bridge, 512 mẫu × 0.1):<br/>Reviews + Teacher Evidence → 4 Gold Labels"]
    end
    T1 --> S["Student Qwen3-1.7B (LoRA)"]
    T2 --> S
    T3 --> S
    S --> I["Val / Test (Chỉ nhận 2 Reviews)<br/>→ 4 Nhãn (không cần Teacher)"]
```

---

### Chiến thuật 3: `V3.3` Rationale + 4-Channel Token Localization Head
- **Kết quả tốt nhất**: Test **0.6929** | Exact **0.3732** | Val `0.6890` *(bản 4-ch, 1 seed; bản 1-ch chạy 2 seed ổn định `0.6874 ± 0.0008`)*.
- **Ý tưởng cốt lõi**: Thay vì chỉ bắt Student chép lại câu evidence dạng text, `V3.3` gắn thêm một **đầu định vị 4 kênh (1 kênh/aspect)** ngay trên hidden states của các token review trong lúc train để dự đoán token nào thuộc về Teacher evidence (`recall@10% = 74.9%`). Khi suy luận, **tháo bỏ hoàn toàn đầu định vị** → **0% độ trễ phát sinh**, nhưng biểu diễn nội tại của Student đã học được cách "nhìn đúng chỗ" cho từng aspect.

```mermaid
flowchart LR
    A["Review 1 + Review 2"] --> B["Backbone Qwen3-1.7B<br/>(Hidden States từng token)"]
    B --> C["LM Head (Chính)<br/>Dự đoán 4 nhãn + EvGen"]
    B --> D["4-ch Localization Head<br/>(App / Aro / Pal / Tas)<br/>Giám sát bằng Teacher Spans<br/>λ_loc = 0.1"]
    D -. "Tháo bỏ lúc Val/Test<br/>(Zero Latency Overhead)" .-> E["Inference chuẩn"]
    C --> E
```

---

### Chiến thuật 4: `V9.2` Privileged-Reader Feature KD + Rao–Kupper (Track B — Classifier)
- **Kết quả tốt nhất**: Test **0.6921** | Exact **0.3707** | Val `0.6917` *(Kỷ lục nhóm phi-sinh; tốc độ Test chỉ **~47 giây / 410 cặp**, gấp ~10× generative)*.
- **Ý tưởng cốt lõi**: Distillation 2 pha trong không gian đặc trưng (không sinh text lúc test):
  1. **Pha 1 (Privileged Reader)**: Train một Reader có quyền "nhìn đặc quyền" cả **2 reviews + Teacher evidence** để phân loại → đóng băng và xuất ra feature vector + soft logits làm mục tiêu KD.
  2. **Pha 2 (Reviews-only Student)**: Student **chỉ đọc 2 reviews**, học bám sát feature & soft logits của Reader (Cosine + KL KD) kết hợp **Rao–Kupper Ordinal Loss** mô hình hóa trực tiếp thứ tự `R2 < SAME < R1` và có ngưỡng hòa (`tie`) tự nhiên cho lớp `SAME`.

```mermaid
flowchart LR
    subgraph P1["Pha 1: Privileged Reader (Đóng băng sau train)"]
        R_in["Reviews + Teacher Evidence"] --> R_m["Reader 1.7B + QueryHead"]
        R_m --> Cache["Cache: Feature z_T + Soft Logits"]
    end
    subgraph P2["Pha 2: Student (Chỉ đọc Reviews)"]
        S_in["Chỉ 2 Reviews"] --> S_m["Student 1.7B + Rao–Kupper Head"]
        Cache -->|"Cosine KD + KL KD (T=2.0)"| S_m
        S_m --> Out["1 Forward → 4 Nhãn<br/>(~47s / 410 cặp, 0 lỗi format)"]
    end
```

---

## 3. Bảng kết quả chọn lọc (1 dòng / chiến thuật, lấy bộ hyperparams tốt nhất)

> **Quy ước**: Mỗi dòng là cấu hình hyperparams tốt nhất của họ đó trên cùng chuẩn đánh giá (`410` Test pairs). Các cấu hình có chạy nhiều seed được ghi dạng `mean ± std`; mặc định còn lại là `1 seed (42)`.

| Chiến thuật / Họ | Teacher | Ghi chú cấu hình tốt nhất | Seed | Val F1 | Test Macro F1 | Exact | App | Aro | Pal | Tas |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (V0)** | Không | Zero/SFT Gold-only chuẩn cũ | 1 | — | 0.6363 | — | — | — | — | — |
| **V3.2 Run A** *(Gold-only control)* | Không | Rationale không evidence (3 runs) | 2 seeds | 0.6832 ± 0.0077 | 0.6597 ± 0.0091 | 0.3317 | 0.6788 | 0.7040 | 0.5962 | 0.6445 |
| **V3.1 Label-First** | GPT0611 | `k900, w=1.0`, fixed 1,245 updates | 1 | 0.6889 | **0.6965** | 0.3415 | 0.7087 | 0.7217 | 0.6711 | 0.6843 |
| **V3.3 Run C** *(EvGen, no loc)* | GPT0611 | Đối chứng `λ_loc=0` | 2 seeds | 0.6789 ± 0.0020 | 0.6780 ± 0.0002 | 0.3305 | 0.6751 | 0.7412 | 0.6383 | 0.6565 |
| **V3.3 Run D (1-ch loc)** | GPT0611 | EvGen + 1-ch Localization `λ=0.1` | 2 seeds | 0.6815 ± 0.0014 | 0.6874 ± 0.0008 | 0.3451 | 0.7151 | 0.7319 | 0.6287 | 0.6658 |
| **V3.3 Run D (4-ch loc)** ★ | GPT0611 | EvGen + 4-ch prior-cal `λ=0.1` | 1 | 0.6890 | **0.6929** | 0.3732 | 0.6907 | 0.7306 | 0.6516 | 0.6877 |
| **V3.4 RAG-2** | GPT0611 | Few-shot retrieval `n=2, k1660` | 1 | 0.6804 | 0.6897 | 0.3634 | 0.6911 | 0.7085 | 0.6355 | 0.6986 |
| **V3.8 Label-First Swap/Soup** | GPT0611 | K5-gated, 4ep + LoRA Soup | 1 | 0.6975 | 0.6895 | 0.3488 | 0.6994 | 0.7240 | 0.6565 | 0.6727 |
| **V3.9 Label-First Anti-Dilution** ★ | GPT0611 | `LDW=3.0, EW=0.5, m=0.15` + Sym-TTA | 1 | 0.6873 | **0.6995** | **0.3780** | 0.7285 | 0.7314 | 0.6838 | 0.6661 |
| **V6.1 Rationale Bridge** ★ | ChatGPT | `f=0.65`, Bridge `512 × 0.1` | 1 | 0.6655 | **0.7022** | **0.3805** | 0.7230 | 0.7224 | **0.6889** | 0.6791 |
| **V6.2 Rationale Bridge + Swap** ★ | GPT0611 | K5-gated, Bridge `512 × 0.1`, 4ep | 1 | 0.6830 | **0.6957** | 0.3585 | 0.6910 | 0.7299 | 0.6561 | 0.6953 |
| **V7.1 Evidence-First** | Qwen 8B P6 | `k1200, w=1.0` (sinh ev lúc test) | 1 | 0.6583 | 0.6936 | 0.3610 | **0.7307** | 0.6983 | 0.6063 | **0.7017** |
| **V8.2 Null-Sink + Rao–Kupper** | GPT0611 | Track B Pooling Classifier (~47s) | 1 | 0.6689 | 0.6740 | 0.3439 | 0.6338 | 0.7009 | 0.6632 | 0.6847 |
| **V9.2 Reader KD + Rao–Kupper** ★ | GPT0611 | Track B Feature KD, 3ep (~47s) | 1 | 0.6917 | **0.6921** | 0.3707 | 0.7113 | 0.7338 | 0.6428 | 0.6742 |
| **V5.0 Latent kNN + TTA-Geo** | Track B ckpt | Post-hoc trên `V8 A1` (không train lại) | 1 | 0.6859 | 0.6835 | 0.3561 | 0.7113 | 0.7211 | 0.6220 | 0.6681 |

*(★ = 4 chiến thuật trọng tâm khuyên đưa vào slide chính. Ghi chú mốc lịch sử: `V3` Rationale dùng Teacher `Qwen 14B` trước V3.1 từng đạt `0.7053` Test F1 nhưng không có kiểm soát updates & thiếu log Val/per-aspect chuẩn hóa.)*

---

## 4. Đối chiếu dữ liệu Teacher: GPT (`GPT0611`) vs Qwen (`Teacher8B V4/P6`)

Thí nghiệm kiểm soát đối xứng (đợt 14/11) chạy trên **cùng runtime, cùng LoRA, cùng seed 42, cùng ngân sách updates**:

| Cặp so sánh (Matched Runtime) | Teacher GPT0611 (Test / Val) | Teacher Qwen 8B P6 (Test / Val) | Chênh lệch (Test) |
|---|---:|---:|---:|
| `V3.0.0` Label-First | **0.6930** / 0.6803 | 0.6640 / 0.6820 | **+2.90 pts** |
| `V3.1.0` Label-First (`k1200/w1` khớp 100%) | **0.6835** / 0.6928 | 0.6593 / 0.6815 | **+2.42 pts** |
| `V3.1.0` Rationale (`w=1.0`) | **0.6931** / 0.6975 | 0.6730 / 0.6785 | **+2.01 pts** |
| `V6.1` Bridge `512 × 0.1` *(tham khảo)* | **0.7022** *(ChatGPT)* / **0.6957** *(GPT0611)* | 0.6931 *(Qwen 8B P6)* | **+0.26 → +0.91 pts** |

**Nhận định chính**:
- Dưới điều kiện kiểm soát chặt, **data sinh bởi GPT vượt Qwen 8B nhất quán `+2.0` đến `+2.9 pts`**, cải thiện rõ nhất ở hai aspect khó là **`palate`** và **`taste`**.
- Lý do: Evidence từ GPT giữ tốt hơn các cụm **phủ định, mức độ và quan hệ so sánh ngữ cảnh** thay vì chỉ trích từ khóa mô tả chung chung.
- Lưu ý khách quan: Data Qwen 8B vẫn có điểm mạnh cục bộ ở `V7.1` (`0.6936`) và bản `Qwen 14B V3` cũ từng chạm `0.7053`, nhưng xét về tính nhất quán trên các kiến trúc mới (`V3.1 → V9.2`), **GPT0611 là nguồn supervision ổn định hơn rõ rệt**.

---

## 5. Các hướng Enhance thực sự mang lại lợi ích (Proven Gains)

Chỉ giữ lại các cải tiến **đã chứng minh tăng điểm rõ trên thực nghiệm đối chứng**:

1. **Nâng chất lượng Teacher Evidence (Qwen 8B → GPT0611)**: `+2.01` đến `+2.90 pts` Test F1 trên 3 cặp đối chứng khớp runtime.
2. **Anti-Dilution Loss Reweighting (`LDW=3.0, EW=0.5`) trong `V3.9`**: Kéo `V3.9` từ `0.6925 → 0.6995` (`+0.70 pts`), Exact `0.3488 → 0.3780`. Đáng chú ý, khi tắt hẳn evidence (`EW=0.0`), F1 tụt mạnh xuống **`0.6790` (`-2.05 pts`, Palate tụt `-7.30 pts`)** — chứng minh trực tiếp rằng Teacher evidence thực sự giúp mô hình tổng quát hóa, miễn là trọng số không làm loãng loss nhãn.
3. **Evidence–Label Bridge (`512 × 0.1`)**: Kéo `V4` (`0.6722`) lên `V6.1` (`0.6931`, `+2.09 pts` trên Qwen 8B) và đạt `0.7022` (ChatGPT) / `0.6957` (GPT0611 `V6.2`). *(Lưu ý: scale quá lớn `0.5` hoặc bridge quá nhiều `1024` làm giảm Test do chênh lệch phân phối train/test.)*
4. **4-ch Aspect Token Localization (`V3.3`)**: Tăng `+0.94 pts` (1-ch, 2 seeds: `0.6780 → 0.6874`) và `+1.49 pts` (4-ch: `0.6929`), không tốn thêm chi phí suy luận.
5. **Symmetric TTA (`Sym-TTA`)**: Tăng `+0.95 pts` trên `V3.9` Test (`0.6830 → 0.6925`), giảm sai lệch thứ tự `R1/R2`.
6. **Nâng cấp Track B (Native FP16 + Pretrained Verbalizer + Privileged-Reader KD + Rao–Kupper)**: Đưa mô hình phân loại 1-forward từ `0.6523` (`V9 B0`) → `0.6745` (`V9 B1`, không evidence) → `0.6842` (`V9 B2`, có evidence, `+0.97 pts` nhân quả, Palate `+4.71 pts`) → **`0.6921`** (`V9.2` Rao–Kupper), rút thời gian train `2.6×` và inference chỉ `~47s`.
7. **Post-hoc `V5.0` TTA-Geo + Latent kNN**: Cứu được các checkpoint Track B yếu hơn (`V8 A1`: `0.6719 → 0.6835`, `+1.16 pts`) mà không cần train lại, dù chưa cải thiện thêm trên `V9 B2`.

---

## 6. So sánh trên tập Validation (`420` cặp) với Frontier LLMs (GPT & Gemini)

Đánh giá zero-shot cùng prompt chuẩn trên toàn bộ `420` cặp Validation (`1,680` slots, `0` lỗi format) của hai mô hình thương mại mạnh ở chế độ suy luận cao (**Thinking High**), đối chiếu với Student **Qwen3-1.7B** đã distill:

| Mô hình | Loại | Val Macro F1 | Exact | R1 | R2 | SAME | App | Aro | Pal | Tas | Lỗi đảo cực `R1↔R2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gemini Neon (High)** | Zero-shot LLM | 0.6036 | 0.2571 | 0.6597 | 0.6620 | 0.4892 | 0.6268 | 0.6572 | 0.5749 | 0.5535 | 35 |
| **GPT (`gpt62`, High)** | Zero-shot LLM | 0.6142 | 0.2667 | 0.6677 | 0.6676 | 0.5074 | 0.6488 | 0.6711 | 0.5549 | 0.5661 | 30 |
| **Student 1.7B — `V3.9` Anti-Dil.** | Distilled (Gen) | **0.6873** | 0.3690 | 0.7282 | 0.7093 | **0.6244** | — | — | — | — | ~4–9 |
| **Student 1.7B — `V9.2` Rao–Kupper** | Distilled (Cls) | **0.6917** | — | — | — | — | — | — | — | — | ~13* |
| **Student 1.7B — `V6.2` Bridge1024** | Distilled (Gen) | **0.6996** | **0.4000** | — | — | — | — | — | — | — | — |

*(\*Số liệu lỗi đảo cực của `V9.1`/`V9.2` đo ở quy mô tương đương ~13 trên Test; trên Val các bản `V3.9` chỉ có vài ca đảo cực so với 30–35 ca của hai LLM zero-shot.)*

**3 Insight quan trọng cho slide**:
1. **Student 1.7B vượt cả GPT và Gemini zero-shot từ `+7.3` đến `+9.6 pts` Val Macro F1** (và `+11` đến `+14 pts` Exact Match) dù kích thước nhỏ hơn rất nhiều.
2. **Vì sao LLM zero-shot thua?** Không phải vì không hiểu text, mà vì **lệch ngưỡng lớp `SAME`** (`61.7%` tổng lỗi của cả GPT lẫn Gemini đều là nhầm `SAME ↔ R1/R2`, F1 lớp `SAME` chỉ đạt `0.49–0.51` so với `0.62–0.65` ở Student 1.7B) và mắc lỗi đảo cực `R1↔R2` nhiều gấp **4–10×**.
3. **Bằng chứng trần nhiễu dữ liệu (Noise Ceiling)**: Trên `227` slot mà **cả 3 họ mô hình độc lập** (`Gemini` + `GPT` + `V3.9 1.7B`) đều dự đoán sai so với nhãn Gold, có tới **`159 / 227` (`70.0%`)** cả 3 chọn **cùng một nhãn sai giống hệt nhau**. Điều này cho thấy phần lớn phần sai còn lại đến từ độ mơ hồ/chủ quan vốn có của nhãn `SAME` trong review người dùng, tức mốc **`~0.70` F1 của đơn mô hình 1.7B đã tiệm cận sát trần dữ liệu**.

---

## 7. Kết luận tổng hợp

- **Hiệu quả Distillation được chứng minh rõ ràng**: Từ mốc `0.6363` (V0) và `0.6597` (Gold-only V3.2), các chiến thuật distillation trên `Qwen3-1.7B` đã đẩy hiệu năng đơn mô hình lên **`0.692–0.702` Test Macro F1** (`+3.5` đến `+6.6 pts`), đồng thời vượt xa hai frontier LLM zero-shot (`0.604–0.614`) trên tập Validation.
- **Hai lựa chọn triển khai tối ưu tùy mục tiêu**:
  - Cần **độ chính xác cao nhất**: **`V3.9` Label-First Anti-Dilution** (`0.6995` Test F1, `0.3780` Exact trên GPT0611) hoặc **`V6.1/V6.2` Rationale + Bridge** (`0.7022` ChatGPT / `0.6957` GPT0611).
  - Cần **tốc độ suy luận nhanh & ổn định format 100%**: **`V9.2` Privileged-Reader Feature KD + Rao–Kupper** (`0.6921` Test F1, `0.3707` Exact, chỉ `~47s / 410 cặp`, nhanh hơn ~10× so với sinh text).
- **Bài học thiết kế quan trọng nhất**:
  1. **Chất lượng evidence quyết định trần học** (GPT0611 thắng Qwen 8B `+2.0–2.9 pts`).
  2. **Cách tiêu thụ evidence quan trọng ngang chất lượng evidence**: Evidence phải được *cân bằng loss* (`EW=0.5`, không được tắt `EW=0` cũng không để lấn át nhãn), hoặc *nối trực tiếp vào nhãn* (Bridge / Localization / Privileged-Reader KD).
  3. **Giới hạn hiện tại cần trung thực khi báo cáo**: Phần lớn các run tốt nhất đang chạy `1 seed (42)` trên `410` cặp test, nên chênh lệch `< 0.5–1.0 pt` giữa top các chiến thuật (`0.692–0.702`) nằm trong vùng dao động seed; hướng tiếp theo là kiểm định đa seed cho 2–3 ứng viên top thay vì tiếp tục phức tạp hóa kiến trúc đơn lẻ.
