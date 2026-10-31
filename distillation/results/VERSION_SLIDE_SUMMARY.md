# SUDO Distillation — tổng hợp theo version

> Phạm vi: Baseline, Rationale Distillation và Label-first. Không gồm Hard Distillation.  
> `Macro F1`/`Micro F1` dùng evaluator chuẩn hiện tại; các run V1 bị sai cách tính `MISSING` đã được tính lại từ prediction.
> Quy ước cho slide: V0 là baseline; V1–V2 là hai implementation được report ở thời điểm hiện tại.

## Kết quả Student chính

Tất cả run so sánh chính dùng test set 410 pairs. `MISSING` được xử lý theo evaluator chuẩn hiện tại.

| Version | Implementation | Accuracy | Micro F1 | Macro F1 | Appearance | Aroma | Palate | Taste | Pair exact |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V0 | Baseline no-enrichment | — | 0.6298 | 0.6363 | 0.6926 | 0.6310 | 0.5696 | 0.6307 | — |
| V1 | Rationale, Teacher 8B explanation | 0.6121 | 0.6149 | 0.6183 | 0.6370 | 0.6635 | 0.5659 | 0.5910 | 0.3000 |
| V1 | Label-first, Teacher 8B explanation | 0.5047 | 0.5171 | 0.5148 | 0.5690 | 0.5459 | 0.4360 | 0.4601 | 0.2146 |
| V1 | Rationale, Teacher 14B explanation | 0.5640 | 0.5643 | 0.5674 | 0.5948 | 0.6278 | 0.5002 | 0.5189 | 0.2317 |
| V2 | Rationale 1.7B, Teacher 8B evidence | **0.6798** | **0.6792** | **0.6848** | 0.7137 | 0.7153 | 0.6124 | **0.6786** | **0.3561** |
| V2 | Label-first 1.7B, Teacher 8B evidence | 0.6638 | 0.6772 | 0.6840 | **0.7205** | 0.7197 | 0.5953 | 0.6749 | 0.3537 |

### Precision/Recall đầy đủ cho các run distillation

| Run | Micro P | Micro R | Micro F1 | Macro P | Macro R | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| V1 Rationale 8B | 0.6179 | 0.6121 | 0.6149 | 0.6177 | 0.6230 | 0.6183 |
| V1 Label-first 8B | 0.5302 | 0.5047 | 0.5171 | 0.5348 | 0.5309 | 0.5148 |
| V1 Rationale 14B | 0.5646 | 0.5640 | 0.5643 | 0.5640 | 0.5787 | 0.5674 |
| V2 Rationale 1.7B | 0.6786 | 0.6798 | 0.6792 | 0.6921 | 0.6797 | **0.6848** |
| V2 Label-first 1.7B | **0.6912** | 0.6638 | 0.6772 | **0.7010** | 0.6685 | 0.6840 |

Run V1 ngày 16/09 từng cho Micro F1 khoảng `0.6695`, Macro F1 `0.6319`, nhưng dùng evaluator bốn lớp cũ nên chỉ lưu để truy vết, không xếp hạng với bảng trên.

### Các baseline và hướng trước distillation

| Implementation | Micro F1 | Macro F1 | Kết luận ngắn |
|---|---:|---:|---|
| FastText + XGBoost | 0.4683 | 0.4643 | Feature-based thấp nhất |
| FastText + SVM | 0.5080 | 0.5105 | Tốt hơn XGBoost nhưng còn thấp |
| BART-large | 0.5497 | 0.5572 | Sequence model, vẫn dưới T5 |
| T5-large | 0.5679 | 0.5733 | Tốt nhất trong hai LM baseline |
| WUP no-QA | 0.5279 | 0.5314 | Bỏ QA làm giảm mạnh |
| WUP09 top6 / full enrichment | 0.6106 | 0.6181 | Retrieval/enrichment có ích nhưng chưa vượt baseline chính |
| WUP 28-06 full | 0.6229 | 0.6287 | WUP tốt nhất |
| **No-enrichment V0** | **0.6298** | **0.6363** | Baseline chính mạnh nhất trước distillation |

### Độ phủ dữ liệu Teacher liên quan

| Teacher | Đã xử lý | Dùng được | Trạng thái |
|---|---:|---:|---|
| 8B Explanation V1 semantic | 3.320 | 3.320 | Hoàn tất, chưa audit nội dung |
| 14B Explanation V1 semantic | Một phần | 1.406 shard rows | Dở dang, chưa merge hoàn chỉnh |
| 8B Explanation semantic, 17/09 | 3.320 | 3.210 | Format/EOS; rationale còn noise |
| 8B Explanation numeric, 19/09 | 3.320 | 2.996 | Hoàn tất; chưa có Student result |
| 14B Explanation semantic, 19/09 | 3.320 | 3.168 | Hoàn tất; Student result thấp |
| 8B Evidence V2 export A | 3.320 | 2.292 | Bản recovery đầu tiên |
| 8B Evidence V2, 29/09 | 3.320 | 2.563 | Nguồn của hai Student V2 |
| 14B Evidence V2 | 1.558/3.320 | 580 | Dở dang |

## Ví dụ output thực tế

### Implementation 1 (V1) — free-form explanation

**Ví dụ 1 — Gold chủ yếu là `MISSING`.**

> **Review 1:** `balanced taste ... bitter coffee taste ... gentle sweetness`  
> **Review 2:** `complex flavor ... spicy, nutty, fruity, and ultra-alcoholic`  
> **Gold:** `appearance=MISSING aroma=MISSING palate=MISSING taste=R2`

```text
appearance: Review 1 mentions the bottle's clarity but does not describe color or head/foam, while Review 2 lacks any appearance details.
aroma: Neither review describes aroma, smell, or aroma notes.
palate: Neither review describes mouthfeel, body, carbonation, smoothness, or texture.
taste: Review 2 explicitly describes complex flavors, spice, fruit, and alcohol, while Review 1 focuses on bitterness and sweetness without detailed taste notes.
```

**Ví dụ 2 — Nhiều aspect chọn Review 1.**

> **Review 1:** `holycrap hoppy ... decent head ... moderate retention ... bitterness and aftertaste`  
> **Review 2:** không có mô tả đủ rõ cho các aspect tương ứng  
> **Gold:** `appearance=R1 aroma=MISSING palate=R1 taste=R1`

```text
appearance: Review 1 describes head retention and foam, while Review 2 lacks any appearance details.
aroma: Review 1 mentions hop character and smell, but Review 2 does not discuss aroma at all.
palate: Review 1 notes mouthfeel and texture, while Review 2 lacks palate-specific details.
taste: Review 1 discusses flavor, bitterness, and aftertaste, while Review 2 lacks taste-specific details.
```

**Ví dụ bổ sung — thể hiện nhược điểm của V1.** Output này dài `133` từ, lặp lại kết luận quan hệ bằng `preferred/no clear preference`, và dòng taste bị cắt giữa chừng:

> **Gold:** `appearance=R2 aroma=R1 palate=SAME taste=R1`

```text
appearance: Review 2 describes a clean, clear pour with an orange head and small bubbles, while Review 1 mentions a hazy copper pour with a thin white head, making Review 2 more detailed and preferred.
aroma: Review 1 notes a brisk English hop note and wet cardboard mustiness, while Review 2 highlights sweet malt, apple notes, and a unique tang, making Review 1's aroma more distinct and preferred.
palate: Both reviews mention moderate carbonation but differ in mouthfeel details; Review 1 criticizes a mediocre glaze and suggests harder water for a brisker mouthfeel, while Review 2 mentions a firm body, resulting in no clear preference.
taste: Review 1 describes a mediocre glaze and a balanced hop profile, while Review 2 criticizes overemphasized flavor hops and lack of balance, making Review
```

V1 khiến auxiliary target dài hơn nhiều so với bốn labels. Những cụm như `preferred` và `no clear preference` cũng leak trực tiếp quan hệ nhãn; output bị cắt còn tạo supervision hỏng.

### Implementation 2 (V2) — structured evidence

**Ví dụ 1 — Evidence ngắn cho đủ bốn aspect.**

> **Gold:** `appearance=R1 aroma=SAME palate=R1 taste=R1`

```text
appearance: Review 1: dark brown with a medium creamy tan head | Review 2: slightly hazy orange-gold with a medium-sized white head
aroma: Review 1: dominated by chocolate | Review 2: floral aromas present and a hint of malt
palate: Review 1: Very smooth--exceptionally smooth | Review 2: buttery mouthfeel going down
taste: Review 1: dominated by chocolate and sweet roasty goodness | Review 2: apple-y sweet malts and finishes bitter
```

**Ví dụ 2 — Hai review có evidence khác nhau.**

> **Gold:** `appearance=SAME aroma=SAME palate=R1 taste=R1`

```text
appearance: Review 1: nearly black | Review 2: darker amber color
aroma: Review 1: potent | Review 2: strong hoppiness
palate: Review 1: strong presence of the alcohol | Review 2: little bit thin
taste: Review 1: strong coffee and chocolate bitterness | Review 2: strongly dominated by the hoppiness
```

V2 chỉ lưu evidence và không viết lại verdict trong output, nên target ngắn hơn, dễ kiểm tra nguồn và giảm label leakage. Hạn chế còn lại là source-grounded evidence vẫn có thể chưa đúng aspect.

## V0 — Baseline

**Lý thuyết.** Student học trực tiếp nhãn chung của bốn aspect, không dùng Teacher explanation/evidence.

**Kết quả.** Macro F1 `0.6363`, Micro F1 `0.6298`. Đây là mốc so sánh chính.

**Kết luận.** Baseline khá mạnh vì train và inference cùng một mục tiêu bốn nhãn. Điểm yếu là không có supervision phụ để chỉ ra chi tiết nào trong review liên quan đến từng aspect.

## V1 — Free-form explanation distillation

**Lý thuyết.** Teacher nhận gold labels và sinh giải thích ngắn cho bốn aspect. Rationale Student học labels và explanation. Label-first V1 đặt bốn nhãn trước explanation, nhưng implementation này chưa có label-only replay hoặc trọng số riêng cho label tokens.

**Kết quả.** Rationale 8B đạt Macro F1 `0.6183`, thấp hơn baseline `1.80` điểm. Label-first chỉ đạt `0.5148`, thấp hơn Rationale V1 `10.35` điểm. Dùng Teacher 14B đạt `0.5674`, thấp hơn Teacher 8B `5.09` điểm.

**Vì sao chưa cải thiện.** Explanation là văn bản tự do, khó kiểm tra source grounding và có thể chứa evidence sai aspect. Label-first V1 chỉ train `3.210` target combined label+explanation, không có label-only replay và không tăng trọng số riêng cho bốn label. Explanation dài hơn label line nhiều lần nên chiếm phần lớn gradient. Teacher lớn hơn không giải quyết được contract/data quality nên 14B không tốt hơn 8B.

## V2 — Structured single-span evidence

**Lý thuyết.** Teacher không viết reasoning tự do mà trích evidence có cấu trúc từ từng review. Evidence phải grounded, đúng format/EOS và giới hạn độ dài. Rationale Student dùng khoảng `70%` label-only và `30%` label+evidence. Label-first học target gồm labels trước evidence; label tokens có trọng số cao hơn auxiliary tokens.

**Kết quả.** Rationale đạt Macro F1 `0.6848`, tăng `4.85` điểm so với baseline và `6.65` điểm so với Rationale V1. Label-first đạt `0.6840`, tăng `16.92` điểm so với Label-first V1. Hai cách gần như hòa nhau; chênh lệch chỉ `0.08` điểm Macro F1.

**Vì sao cải thiện.** Evidence ngắn và grounded giảm hallucination, contradiction và train–inference mismatch. Label-first V2 sửa trực tiếp lỗi V1 bằng `3.320` label-only + `1.423` combined và tăng trọng số label tokens. Vì vậy Macro F1 tăng từ `0.5148` lên `0.6840`. V2 không còn yếu: nó chỉ thấp hơn Rationale V2 `0.0008`, đồng thời tốt hơn ở appearance và aroma.

**Nhược điểm còn lại.** Source grounding chỉ xác nhận evidence có trong review, chưa bảo đảm evidence đúng aspect. Label-first còn phải học labels và evidence trong cùng target nên vẫn phức tạp hơn target chỉ gồm labels.

## Kết luận dùng cho slide

- **V0 → V1:** free-form explanation chưa giúp; chất lượng rationale và objective mismatch làm kết quả giảm.
- **V1 → V2:** chuyển sang structured grounded evidence tạo cải thiện rõ nhất; Rationale V2 hiện tốt nhất với Macro F1 `0.6848`.
- **Rationale V2 vs Label-first V2:** gần như ngang nhau; chưa có bằng chứng Label-first tốt hơn tổng thể.
