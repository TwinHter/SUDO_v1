# WUP / WordNet enrichment

Notebook bổ sung evidence theo aspect bằng WordNet và độ tương đồng Wu–Palmer.

- `notebooks/phuoc/`: các phiên bản full/no-instruction/no-QA và WUP threshold/top-k của Phước.
- [28-06-full.ipynb](notebooks/phuoc/28-06-full.ipynb): notebook tham chiếu cho đọc dữ liệu, model và đánh giá của distillation.
- [RAIT enrichment](notebooks/rait/rait-enrichment.ipynb).
- [Mô tả RAIT enrichment](docs/rait_enrichment_pipeline.md).

Hai bản no-enrichment chuyển sang [baseline](../baseline/README.md): prompt không dùng WUP evidence dù preprocessing còn helper WUP. Phân loại theo pipeline/prompt thực tế; không thay đổi code cell, hyperparameter hay output.
