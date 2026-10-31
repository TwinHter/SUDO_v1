## Overview
This repository contains implementations and data. The proposed abstractive summarization model shown in the following Figure

<img width="1121" height="707" alt="model_baselines_05012026" src="https://github.com/user-attachments/assets/6a2e7cff-2682-4b6f-b1f4-9192c49abcb4" />

## Structure of the Repository
The structure of the repository is presented as:
- `data`: the folder contains the dataset in csv format, along with the guidelines used during the data labeling process.
- `code`: the folder contain the source code of the project, include the notebooks for training and inference with each component of the model.

## Dependencies requirements:
All the requirements are listed in file `requirements.txt`, simply install it by run the command:
```bash
pip install -r code/requirements.txt
```


## Local workspace layout

The original feature-based and language-model baseline notebooks/checkpoints are now in [baseline/original](../../baseline/original). The `code` folder here retains dataset preparation and requirements. CSV files and labeling guidelines remain in `data`.
