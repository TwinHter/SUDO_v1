"""Build standalone Track A CORAL Ordinal notebooks (V3.1 & V3.3):
  - SUDO_Student_Rationale_V3_1_Ordinal.ipynb (V3.1 Rationale k1660/w1 + CORAL Ordinal Head, lambda_loc=0.0)
  - SUDO_Student_Rationale_V3_3_Ordinal.ipynb (V3.3 Run D 4-ch + CORAL Ordinal Head, lambda_loc=0.1)

Grounded in Cao et al. (PRL 2020) CORAL rank-consistent ordinal regression on
{R2 < SAME < R1}. Auxiliary head runs only during training (0ms test overhead).
No parent notebook is overwritten.
"""
import ast
import copy
import hashlib
import json
import pprint

from build_localization_notebooks import (
    HERE,
    PARENT,
    REFERENCE,
    TRAINING,
    embedded_source,
    parent_sources,
)

ORDINAL_PRESETS = (
    {
        'version': '3.1',
        'lambda_loc': 0.0,
        'lambda_ord': 0.25,
        'presence_weight': 0.5,
        'head_lr': 5e-4,
        'filename': 'SUDO_Student_Rationale_V3_1_Ordinal.ipynb',
        'output_dir': '/kaggle/working/student_v3_1_rationale_ordinal_gpt0611',
        'title': 'SUDO Student Rationale V3.1 — Auxiliary CORAL Ordinal Head',
        'purpose': 'V3.1 Rationale (k1660/w1, Val 0.6975 / Test 0.6931, SAME gap 0.085) + CORAL Ordinal Preference Head (lambda_loc=0.0)',
    },
    {
        'version': '3.3',
        'lambda_loc': 0.1,
        'lambda_ord': 0.25,
        'presence_weight': 0.5,
        'head_lr': 5e-4,
        'filename': 'SUDO_Student_Rationale_V3_3_Ordinal.ipynb',
        'output_dir': '/kaggle/working/student_v3_3_rationale_4ch_ordinal_gpt0611',
        'title': 'SUDO Student Rationale V3.3 (4-ch) — Auxiliary CORAL Ordinal Head',
        'purpose': 'V3.3 Run D 4-ch (Test 0.6929, SAME gap 0.078) + 4-ch Token Localization (lambda_loc=0.1) + CORAL Ordinal Preference Head',
    },
)


def ordinal_settings_source(parent, preset):
    source = parent
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    replacements = {
        'STUDENT_VERSION': repr(preset['version']),
        'OUTPUT_DIR': repr(preset['output_dir']),
    }
    original_train = next(
        node.value for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == 'TRAIN'
    )
    train = ast.literal_eval(original_train)
    train['warmup_ratio'] = 0.03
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
        f'# {preset["title"]} — {preset["purpose"]}.',
    )
    source = source.replace(
        'EVIDENCE_PAIRS = 1660',
        '# Quota dưới đây chỉ là metadata V3.1; selection 1.660 IDs đã cố định trong manifest.\nEVIDENCE_PAIRS = 1660',
    )
    loc_repr = repr({'projection_dim': 128, 'lambda_loc': preset['lambda_loc'], 'rho': 0.1})
    ord_repr = repr({
        'projection_dim': 128,
        'lambda_ord': preset['lambda_ord'],
        'presence_weight': preset['presence_weight'],
        'head_lr': preset['head_lr'],
    })
    source += f'''
MODEL_REVISION = "main"  # Resolve thành commit SHA trước preflight; reuse SHA khi resume/completed.
LOCALIZATION = {loc_repr}  # 0.0 cho V3.1_Ordinal (chỉ CORAL); 0.1 cho V3.3_Ordinal (4-ch Loc + CORAL).
ORDINAL = {ord_repr}  # CORAL (Cao et al., 2020) trên 4 token tên aspect ngay trước '=' (0 rò rỉ BPE): R2 < SAME < R1 + presence BCE.
SELECTION_MANIFEST_PATH = None  # None: manifest GPT06/11 thực tế đã nhúng (1.660 IDs).
SOURCE_SPANS_PATH = None        # None: build offline sidecar trước khi nạp Qwen weights.
RESUME_CHECKPOINT_PATH = None   # Epoch checkpoint của chính run này; giữ nguyên OUTPUT_DIR/settings.
PREPARE_ONLY = False            # True: chỉ chạy preflight spans/token/ordinal positions, chưa train.
MEMORY_SMOKE_ONLY = False       # True: longest padded pair probe trên 2 GPU rồi dừng.
RUN_TEST = True                 # Test reviews-only trên best validation checkpoint; bỏ toàn bộ auxiliary heads.

# Auto-resolve chuẩn mount Kaggle (/kaggle/input/datasets/... vs /kaggle/input/...) để 1-click Run All.
from pathlib import Path as _Path
def _resolve_kaggle_inputs(dataset_path, teacher_path):
    root = _Path('/kaggle/input')
    dp, tp = _Path(dataset_path), _Path(teacher_path)
    if not dp.exists() and root.is_dir():
        cands = [p for p in sorted(root.rglob(dp.name)) if p.is_dir()]
        if len(cands) != 1:
            cands = sorted({{p.parent for p in root.rglob('beer-com-reviews_train.csv')}})
        if len(cands) != 1:
            cands = sorted({{p.parent for p in root.rglob('train.csv')}})
        if len(cands) != 1:
            cands = sorted({{p.parent for p in root.rglob('dataset_dict.json')}})
        if len(cands) == 1:
            dp = cands[0]
    if not tp.is_file() and root.is_dir():
        cands = [p for p in sorted(root.rglob(tp.name)) if p.is_file()]
        if len(cands) == 1:
            tp = cands[0]
    if not dp.exists() or not tp.is_file():
        avail = sorted(str(p) for p in root.iterdir()) if root.is_dir() else []
        raise FileNotFoundError(f'Thiếu input Kaggle (dataset={{dp}}, teacher={{tp}}); /kaggle/input={{avail}}')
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
    runtime = embedded_source(HERE / 'rationale_localization.py')
    parent_sha = hashlib.sha256(PARENT.read_bytes()).hexdigest()
    hashes = {
        name: hashlib.sha256(value.encode()).hexdigest()
        for name, value in [
            ('spans', spans),
            ('localization', runtime),
            ('baseline_helpers', sources['baseline_helpers']),
            ('prompts', sources['prompts']),
            ('data', sources['data']),
            ('metrics', sources['metrics']),
            ('setup', sources['setup']),
        ]
    }
    built = []
    for preset in ORDINAL_PRESETS:
        version = preset['version']
        nb = copy.deepcopy(parent)
        nb['metadata'].update(
            sudo_notebook_version=f'{version}_ordinal',
            sudo_experiment={
                'version': version,
                'variant': 'coral_ordinal',
                'parent': PARENT.name,
                'parent_sha256': parent_sha,
                'purpose': preset['purpose'],
                'preset_defaults': {
                    'lambda_loc': preset['lambda_loc'],
                    'rho': 0.1,
                    'lambda_ord': preset['lambda_ord'],
                    'ordinal_presence_weight': preset['presence_weight'],
                    'ordinal_head_lr': preset['head_lr'],
                    'warmup_ratio': 0.03,
                    'evidence_pairs': 1660,
                    'evidence_loss_weight': 1.0,
                },
                'shared_source_hashes': hashes,
                'method': ('label_and_evidence_generation_plus_coral_ordinal'
                           if preset['lambda_loc'] == 0.0
                           else 'label_and_evidence_generation_plus_4ch_localization_and_coral_ordinal'),
            },
        )
        cell_sources = [
            ('settings', ordinal_settings_source(sources['settings'], preset)),
            ('prompts', sources['prompts'] + "remember_worker_cell('prompts')\n"),
            ('setup', sources['setup'] + "remember_worker_cell('setup')\n"),
            ('data', sources['data'] + "remember_worker_cell('data')\n"),
            ('metrics', sources['metrics'] + "remember_worker_cell('metrics')\n"),
            ('baseline_helpers', sources['baseline_helpers'] +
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
                f'# {preset["title"]}\n\n',
                f'{preset["purpose"]}.\n\n',
                '- **Cơ chế `#9` (CORAL Ordinal — Cao et al., PRL 2020)**: Gắn `AuxiliaryOrdinalPreferenceHead` đọc causal hidden states tại 4 token tên aspect ngay trước dấu `=` (`appearance`, `aroma`, `palate`, `taste` — bất biến 100% qua cả 4 lớp `R1/R2/SAME/MISSING`, 0 rò rỉ BPE, được kiểm chứng tự động ở preflight). Ép thứ tự đơn điệu `R2 < SAME < R1` bằng 2 ngưỡng bảo toàn thứ bậc $b_1 = b_0 + \\text{softplus}(\\delta) > b_2 = b_0 - \\text{softplus}(\\delta)$ kèm nhánh phụ nhị phân `Active vs MISSING`.\n',
                '- **Tối ưu & Inference**: `head_lr = 5e-4` riêng cho CORAL head, LoRA `lr = 2e-4`, `warmup_ratio = 0.03`, `lambda_ord = 0.25`. Toàn bộ auxiliary head được bỏ lúc validation/test (**0 ms overhead**).\n\n',
                '**Chạy 1-click trên Kaggle**: import notebook, attach `data-training` + `sudo-teacher-gpt-evidence-semantic-061126`, bật Internet/2×T4, Run All.\n',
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
                '## Preflight → DDP training → best-validation test\n\n',
                'Đặt `PREPARE_ONLY = True` để kiểm tra trước toàn bộ alignment/eq_positions; `MEMORY_SMOKE_ONLY = True` để probe peak VRAM.\n',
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
                compile(''.join(cell['source']), f'{preset["filename"]}-cell{index}', 'exec')
        path = TRAINING / 'student_v3' / preset['filename']
        if write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
        built.append((path, nb))
    return built


if __name__ == '__main__':
    for path, _ in build():
        print(path)
