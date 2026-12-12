"""Build standalone V3.5: CSLS Hubness-Normalized + Orientation-Aligned RA-IT
+ 4-ch Token Localization (V3.3) + Rho-1 Selective Label-Token Loss Weighting.

Reuses verified V3.1 parent definitions and V3.3 localization loop; no parent
notebook is rewritten. Builds BGE+CSLS index automatically in an isolated
subprocess if not attached, so Kaggle execution is 1-click Run All.
"""
import ast
import copy
import hashlib
import json
import pprint
from pathlib import Path

from build_localization_notebooks import (
    HERE,
    PARENT,
    REFERENCE,
    TRAINING,
    embedded_source,
    parent_sources,
)


def v35_settings_source(parent):
    source = parent
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    replacements = {
        'STUDENT_VERSION': repr('3.5'),
        'OUTPUT_DIR': repr('/kaggle/working/student_v3_5_rag2_csls_oriented_loc01_gpt0611'),
    }
    original_train = next(
        node.value for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == 'TRAIN'
    )
    train = ast.literal_eval(original_train)
    train['warmup_ratio'] = 0.03
    train['max_input_tokens'] = 4096
    train['max_train_tokens'] = 4608
    replacements['TRAIN'] = pprint.pformat(train, sort_dicts=False, width=100)
    for node in reversed(tree.body):
        if (isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in replacements):
            lines[node.lineno - 1:node.end_lineno] = [
                node.targets[0].id + ' = ' + replacements[node.targets[0].id] + '\n'
            ]
    source = ''.join(lines)
    source = source.replace(
        '# Rationale V3.1 — Qwen3-1.7B + Teacher GPT 06/11; preset K1660/weight1.',
        '# Rationale V3.5 — CSLS + Orientation-Aligned RA-IT + 4-ch Localization + Selective Token Loss (Rho-1).',
    )
    source = source.replace(
        '# Giữ đủ 3.320 Gold pairs; 1.660 pairs (50%) có thêm evidence task.',
        '# Giữ selection manifest V3.1 (3.320 Gold pairs + 1.660 evidence pairs, 1.245 updates).',
    )
    source = source.replace(
        'EVIDENCE_PAIRS = 1660',
        '# Quota dưới đây chỉ là metadata V3.1; không chọn lại IDs.\nEVIDENCE_PAIRS = 1660',
    )
    source += '''
MODEL_REVISION = "main"  # Resolve thành commit SHA trước preflight; reuse SHA khi resume/completed.
RAG = {
    "n_fewshot": 2,                   # 0..32 demonstrations khi train (V3.4 baseline = 2)
    "eval_n_fewshot": None,           # None = giống n_fewshot; đặt 0 hoặc 1 cho On-Demand RA-IT (COLING 2025)
    "min_similarity": None,           # None = không lọc ngưỡng; hoặc float để gating demo yếu
    "similarity_mode": "csls",        # "csls" (Conneau et al. 2018 / Sakhawat 2026) hoặc "cosine"
    "csls_k": 10,                     # Số láng giềng train-only để tính local density r_K (khử super-hub)
    "top_k": 32,                      # Lưu top-32 ứng viên/query (đủ phủ chặt trong đúng 1.660 cặp manifest, 0 fallback ngoài ngân sách)
    "orientation_align": True,        # True: đảo (D2,D1), R1<->R2 và Review 1<->2 khi nhánh chéo thắng
    "retriever_model": "BAAI/bge-base-en-v1.5",
    "index_path": None,               # None: tự tạo sudo-rag-v35-index.json trong OUTPUT_DIR (hoặc tìm trong /kaggle/input)
}
LOCALIZATION = {"projection_dim": 128, "lambda_loc": 0.1, "rho": 0.1}  # Đặt lambda_loc=0.0 cho control RAG thuần
SELECTIVE_TOKEN_LOSS = {
    "enabled": True,                  # Rho-1 selective loss (Lin et al. 2024): dồn gradient vào 4 nhãn quyết định
    "decision_weight": 1.0,
    "boilerplate_weight": 0.25,       # Giữ neo 0.25 trên appearance=/aroma=/palate=/taste=/<eos> để 0 lỗi format
}
SELECTION_MANIFEST_PATH = None  # None: manifest GPT06/11 thực tế đã nhúng; không chọn lại/bù IDs.
SOURCE_SPANS_PATH = None        # None: build offline sidecar trước khi nạp Qwen weights.
RESUME_CHECKPOINT_PATH = None   # Epoch checkpoint của chính run này; giữ nguyên OUTPUT_DIR/settings.
PREPARE_ONLY = False            # True: build BGE+CSLS index + spans + token audit, chưa nạp Qwen weights.
MEMORY_SMOKE_ONLY = False       # True: longest padded pair probe trên 2 GPU rồi dừng.
RUN_TEST = True                 # Test trên best validation checkpoint; không chạy localization head lúc test.

# Auto-resolve chuẩn mount Kaggle (/kaggle/input/datasets/... vs /kaggle/input/...) để 1-click Run All.
from pathlib import Path as _Path
def _resolve_kaggle_inputs(dataset_path, teacher_path):
    root = _Path('/kaggle/input')
    dp, tp = _Path(dataset_path), _Path(teacher_path)
    if not dp.exists() and root.is_dir():
        cands = [p for p in sorted(root.rglob(dp.name)) if p.is_dir()]
        if len(cands) != 1:
            cands = sorted({p.parent for p in root.rglob('beer-com-reviews_train.csv')})
        if len(cands) != 1:
            cands = sorted({p.parent for p in root.rglob('train.csv')})
        if len(cands) != 1:
            cands = sorted({p.parent for p in root.rglob('dataset_dict.json')})
        if len(cands) == 1:
            dp = cands[0]
    if not tp.is_file() and root.is_dir():
        cands = [p for p in sorted(root.rglob(tp.name)) if p.is_file()]
        if len(cands) == 1:
            tp = cands[0]
    if not dp.exists() or not tp.is_file():
        avail = sorted(str(p) for p in root.iterdir()) if root.is_dir() else []
        raise FileNotFoundError(f'Thiếu input Kaggle (dataset={dp}, teacher={tp}); /kaggle/input={avail}')
    if str(dp) != str(dataset_path) or str(tp) != str(teacher_path):
        print('AUTO-RESOLVED KAGGLE INPUTS:', dp, '|', tp, flush=True)
    return str(dp), str(tp)
DATASET_PATH, TEACHER_FULL_PATH = _resolve_kaggle_inputs(DATASET_PATH, TEACHER_FULL_PATH)
remember_worker_cell('settings')
'''
    return source


def build(write=True):
    parent, sources = parent_sources()
    reference = json.loads(REFERENCE.read_text())
    spans = embedded_source(HERE / 'evidence_source_spans.py')
    rag_src = embedded_source(HERE / 'rag_v35.py')
    runtime = embedded_source(HERE / 'rationale_localization.py')

    helpers = sources['baseline_helpers']
    old_msg = "def messages(system, user): return [{'role':'system','content':system},{'role':'user','content':user}]"
    new_msg = "def messages(system, user): return rag_v35_messages(system, user)"
    if old_msg not in helpers:
        raise ValueError('Could not locate messages() definition in parent baseline_helpers.')
    helpers = helpers.replace(old_msg, new_msg, 1)

    parent_sha = hashlib.sha256(PARENT.read_bytes()).hexdigest()
    hashes = {
        name: hashlib.sha256(value.encode()).hexdigest()
        for name, value in [
            ('spans', spans),
            ('rag_v35', rag_src),
            ('localization', runtime),
            ('baseline_helpers', helpers),
            ('prompts', sources['prompts']),
            ('data', sources['data']),
            ('metrics', sources['metrics']),
            ('setup', sources['setup']),
        ]
    }

    nb = copy.deepcopy(parent)
    nb['metadata'].update(
        sudo_notebook_version='3.5',
        sudo_experiment={
            'version': '3.5',
            'parent': PARENT.name,
            'parent_sha256': parent_sha,
            'purpose': 'CSLS Hubness-Normalized + Orientation-Aligned RA-IT + 4-ch Localization + Selective Token Loss',
            'preset_defaults': {
                'n_fewshot': 2,
                'similarity_mode': 'csls',
                'csls_k': 10,
                'orientation_align': True,
                'lambda_loc': 0.1,
                'rho': 0.1,
                'selective_token_loss': {'enabled': True, 'decision_weight': 1.0, 'boilerplate_weight': 0.25},
                'warmup_ratio': 0.03,
                'evidence_pairs': 1660,
                'evidence_loss_weight': 1.0,
            },
            'shared_source_hashes': hashes,
            'method': 'csls_oriented_rait_plus_4ch_localization_and_selective_token_loss',
        },
    )

    cell_sources = [
        ('settings', v35_settings_source(sources['settings'])),
        ('prompts', sources['prompts'] + "remember_worker_cell('prompts')\n"),
        ('setup', sources['setup'] + "remember_worker_cell('setup')\n"),
        ('data', sources['data'] + "remember_worker_cell('data')\n"),
        ('metrics', sources['metrics'] + "remember_worker_cell('metrics')\n"),
        ('rag_v35', rag_src + "remember_worker_cell('rag_v35')\n"),
        ('baseline_helpers', helpers +
            '\nREFERENCE_SELECTION = ' + repr(reference) + '\n' +
            'PARENT_NOTEBOOK_SHA256 = ' + repr(parent_sha) + '\n' +
            'LOCALIZATION_SOURCE_HASHES = ' + repr(hashes) + '\n' +
            "remember_worker_cell('baseline_helpers')\n"),
        ('source_spans', spans + "remember_worker_cell('source_spans')\n"),
        ('localization', runtime + "remember_worker_cell('localization')\n"),
    ]

    nb['cells'] = [{
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            '# SUDO Student Rationale V3.5 — CSLS + Orientation-Aligned RA-IT + 4-ch Localization\n\n',
            'Nâng cấp trực tiếp từ `V3.4 RAG-2` + `V3.3 4-ch Localization`:\n',
            '1. **CSLS Hubness-Normalized Retrieval** (*Conneau et al., ICLR 2018; Sakhawat et al., 2026*): khử super-hub BGE cosine bằng mật độ láng giềng cục bộ chỉ tính trên tập train (không rò rỉ val/test).\n',
            '2. **Orientation-Aligned Pairwise Retrieval**: tự động đảo `(D2, D1)`, `R1 ↔ R2` và `Review 1 ↔ Review 2` trong evidence khi nhánh chéo `min(S12, S21) > min(S11, S22)` thắng.\n',
            '3. **4-ch Token Localization (`V3.3`) trên cặp query cuối**: giữ trọn giám sát token bằng chứng (có thể tắt bằng `LOCALIZATION["lambda_loc"] = 0.0`), kèm tách microbatch evidence/label chống OOM trên 2×T4 FP16.\n',
            '4. **Selective Label-Token Loss (`Rho-1`, Lin et al., 2024–2025)**: dồn trọng số vào 4 giá trị quyết định nhãn (`1.0`) so với boilerplate (`0.25`; tắt bằng `SELECTIVE_TOKEN_LOSS["enabled"] = False`).\n',
            '5. **On-Demand RA-IT (`Xie et al., COLING 2025`)**: hỗ trợ `RAG["eval_n_fewshot"] = 0 / 1 / None` và `min_similarity` gating.\n\n',
            '**Chạy 1-click trên Kaggle**: import notebook, attach `data-training` + `sudo-teacher-gpt-evidence-semantic-061126`, bật Internet/2×T4, Run All. Không cần upload thêm file RAG index (tự dựng bằng `BAAI/bge-base-en-v1.5` trong subprocess độc lập ~5 giây và cache vào `OUTPUT_DIR`).\n',
        ],
    }]
    for role, source in cell_sources:
        nb['cells'].append({'cell_type': 'markdown', 'metadata': {}, 'source': [f'## {role.replace("_", " ")}\n']})
        nb['cells'].append({'cell_type': 'code', 'metadata': {}, 'execution_count': None,
                            'outputs': [], 'source': source.splitlines(keepends=True)})
    nb['cells'].append({
        'cell_type': 'markdown',
        'metadata': {},
        'source': [
            '## Preflight (BGE CSLS index + source spans) → DDP training → best-validation test\n\n',
            'Đặt `PREPARE_ONLY = True` để kiểm tra thống kê hubness/orientation/MISSING rate của chỉ mục CSLS trước khi train. '
            'Đặt `MEMORY_SMOKE_ONLY = True` để kiểm tra peak VRAM trên cặp dài nhất với 2×T4.\n',
        ],
    })
    nb['cells'].append({
        'cell_type': 'code',
        'metadata': {},
        'execution_count': None,
        'outputs': [],
        'source': ['LOCALIZATION_JOB = launch_localization(globals())\n'],
    })

    for index, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'V3.5-cell{index}', 'exec')

    out = TRAINING / 'student_v3' / 'SUDO_Student_Rationale_V3_5.ipynb'
    if write:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    return out, nb


if __name__ == '__main__':
    out, _ = build()
    print(out)
