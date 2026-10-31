# Baseline

Các implement đối chiếu không dùng WUP evidence trong prompt và mô hình gốc của dataset.

- `notebooks/phuoc/`: [no-enrichment](notebooks/phuoc/25-06-no-enrichment.ipynb) và [bản có output](notebooks/phuoc/25-06-no-enrichment-output.ipynb). Preprocessing còn tính WUP nhưng prompt không dùng kết quả đó.
- `notebooks/rait/`: RAIT multi-aspect, diagnostics và các biến thể hierarchical cũ; các bản aspect-conditioned riêng nằm ở `aspect-wise/`.
- `notebooks/early/`: các notebook SUDO đầu tiên.
- `original/feature-based-model/`: FastText/SVM/XGBoost và checkpoint ZIP.
- `original/lm-based-model/`: BART/T5 của dataset gốc.
- `results/beer_sentences_predict/`: prediction theo câu của implement cũ.

Dataset/guideline ở `../data/sudo/data/`; requirements nguồn ở `../data/sudo/code/requirements.txt`. Đây là các implement có sẵn; không thêm baseline training vào notebook Student distillation.
