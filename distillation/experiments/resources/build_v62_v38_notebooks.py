"""Build standalone enhanced notebooks for SUDO's top historical generative families:

  1. SUDO_Student_Rationale_V6_2_Bridge_SwapSoup.ipynb  (under student_v6/)
     - Upgrades V6.1 (0.7022 Test, #1 Exact 0.3805, #1 Palate 0.6889):
       keeps Bridge (512 pairs x task_scale=0.1) on clean -k5gated Teacher evidence,
       drops the noisy V4 curriculum, and adds Gold-K5 false-NONE masking,
       Swap Augmentation 50/50 (synced across label/evidence/bridge),
       Label Smoothing 0.05 (label tokens only), Intra-run LoRA Soup (e3.0/e3.5/e4.0),
       4 epochs @ lr=1.5e-4, and RUN_TEST=True.

  2. SUDO_Student_LabelFirst_V3_8_SwapSoup.ipynb  (under student_v3/)
     - Upgrades V3.1 Label-First (0.6965 Test):
       single-sequence Label-First target (4 labels line 1 + <EVIDENCE> lines 2-5),
       fixes the line-1 vs false-NONE contradiction via -k5gated + Gold-K5 -100 masking,
       applies Label Smoothing 0.05 strictly to line-1 label tokens (0.0 on <EVIDENCE>),
       adds Swap Augmentation 50/50, Intra-run LoRA Soup (e3.0/e3.5/e4.0),
       4 epochs @ lr=1.5e-4, and RUN_TEST=True.
"""
import ast
import copy
import hashlib
import json
import pprint
from pathlib import Path

from build_localization_notebooks import (
    HERE,
    K5GATED_TEACHER_PATH,
    PARENT,
    REFERENCE,
    TRAINING,
    embedded_source,
    parent_sources,
    strip_capture,
)

PARENT_LF = TRAINING / 'student_v3/SUDO_Student_LabelFirst_V3_1.ipynb'


def _make_settings(parent_src, *, version, output_dir, purpose, epochs=4, lr=1.5e-4,
                   max_input=2048, max_train=2560, extra_block=''):
    source = parent_src
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    replacements = {
        'STUDENT_VERSION': repr(version),
        'TEACHER_FULL_PATH': repr(K5GATED_TEACHER_PATH),
        'OUTPUT_DIR': repr(output_dir),
    }
    original_train = next(
        node.value for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == 'TRAIN'
    )
    train = ast.literal_eval(original_train)
    train['epochs'] = {'rationale': int(epochs)}
    train['learning_rate'] = float(lr)
    train['warmup_ratio'] = 0.03
    train['max_input_tokens'] = int(max_input)
    train['max_train_tokens'] = int(max_train)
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
        f'# {purpose}',
    )
    source = source.replace(
        '# Giữ đủ 3.320 Gold pairs; 1.660 pairs (50%) có thêm evidence task.',
        '# Giữ nguyên selection manifest 1.660 pairs đã kiểm toán trên dataset -k5gated.',
    )
    source = source.replace(
        'EVIDENCE_PAIRS = 1660',
        '# Quota dưới đây chỉ là metadata manifest; không chọn lại IDs.\nEVIDENCE_PAIRS = 1660',
    )
    source += f'''
MODEL_REVISION = "main"  # Resolve thành commit SHA trước preflight; reuse SHA khi resume/completed.
LOCALIZATION = {{"projection_dim": 128, "lambda_loc": 0.0, "rho": 0.1}}
{extra_block}GOLD_K5_MENTION_GATING = True         # Bước 2.0: chạy trên -k5gated + mask 653 nhãn NONE giả bằng -100
SWAP_AUGMENTATION = True              # Đảo đồng bộ Review 1 <-> Review 2 (50/50 mỗi epoch)
LABEL_SMOOTHING = 0.05                # Làm mượt xác suất chỉ trên token nhãn (0.0 trên token bằng chứng)
LORA_SOUP = True                      # Trung bình trọng số LoRA tại e{epochs - 1}.0, e{epochs - 1}.5, e{epochs}.0
SELECTION_MANIFEST_PATH = None        # None: dùng manifest -k5gated đã nhúng
SOURCE_SPANS_PATH = None              # None: build offline sidecar trước khi nạp Qwen weights
RESUME_CHECKPOINT_PATH = None
PREPARE_ONLY = False
MEMORY_SMOKE_ONLY = False
RUN_TEST = True                       # Chọn checkpoint theo Validation, chạy đủ Test ở cuối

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
            cands = sorted({{p.parent for p in root.rglob('dataset_dict.json')}})
        if len(cands) == 1:
            dp = cands[0]
    if not tp.is_file() and root.is_dir():
        cands = [p for p in sorted(root.rglob(tp.name)) if p.is_file()]
        if len(cands) == 1:
            tp = cands[0]
    if str(dp) != str(dataset_path) or str(tp) != str(teacher_path):
        print('AUTO-RESOLVED KAGGLE INPUTS:', dp, '|', tp, flush=True)
    return str(dp), str(tp)
if _Path('/kaggle/input').is_dir():
    DATASET_PATH, TEACHER_FULL_PATH = _resolve_kaggle_inputs(DATASET_PATH, TEACHER_FULL_PATH)
remember_worker_cell('settings')
'''
    return source


def _assemble_notebook(*, version, title, intro_lines, settings_src, prompts_src,
                       helpers_src, purpose, method, preset_defaults, out_path, write=True):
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
            ('baseline_helpers', helpers_src),
            ('prompts', prompts_src),
            ('data', sources['data']),
            ('metrics', sources['metrics']),
            ('setup', sources['setup']),
        ]
    }
    nb = copy.deepcopy(parent)
    nb['metadata'].update(
        sudo_notebook_version=version,
        sudo_experiment={
            'version': version,
            'parent': PARENT.name,
            'parent_sha256': parent_sha,
            'purpose': purpose,
            'preset_defaults': preset_defaults,
            'shared_source_hashes': hashes,
            'method': method,
        },
    )
    cell_sources = [
        ('settings', settings_src),
        ('prompts', prompts_src + "remember_worker_cell('prompts')\n"),
        ('setup', sources['setup'] + "remember_worker_cell('setup')\n"),
        ('data', sources['data'] + "remember_worker_cell('data')\n"),
        ('metrics', sources['metrics'] + "remember_worker_cell('metrics')\n"),
        ('baseline_helpers', helpers_src +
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
        'source': [f'# {title}\n\n'] + intro_lines,
    }]
    for role, source in cell_sources:
        nb['cells'].append({'cell_type': 'markdown', 'metadata': {}, 'source': [f'## {role.replace("_", " ")}\n']})
        nb['cells'].append({
            'cell_type': 'code',
            'metadata': {},
            'execution_count': None,
            'outputs': [],
            'source': source.splitlines(keepends=True),
        })
    nb['cells'].append({
        'cell_type': 'markdown',
        'metadata': {},
        'source': ['## Preflight → training (2×T4 DDP) → validation + LoRA Soup → Test\n'],
    })
    nb['cells'].append({
        'cell_type': 'code',
        'metadata': {},
        'execution_count': None,
        'outputs': [],
        'source': ['LOCALIZATION_JOB = launch_localization(globals())\n'],
    })
    for idx, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), f'V{version}-cell{idx}', 'exec')
    if write:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    return out_path, nb


def build_v62_bridge(write=True):
    _, sources = parent_sources()
    settings_src = _make_settings(
        sources['settings'],
        version='6.2',
        output_dir='/kaggle/working/student_v6_2_rationale_bridge512_k5gated_4ep',
        purpose='V6.2 Rationale + Bridge 512x0.1 (-k5gated, Swap 50/50, LS 0.05, LoRA Soup, 4ep lr=1.5e-4)',
        epochs=4,
        lr=1.5e-4,
        max_input=2304,
        max_train=2816,
        extra_block='BRIDGE = {"pairs": 512, "task_scale": 0.1, "seed": 42}  # Giữ vũ khí Bridge của V6.1 (0.7022), tắt curriculum V4\n',
    )
    return _assemble_notebook(
        version='6.2',
        title='SUDO Student Rationale V6.2 — Bridge 512×0.1 + Swap + Label Smoothing + LoRA Soup (-k5gated)',
        intro_lines=[
            'Nâng cấp trực tiếp từ mốc **`V6.1` (`0.7022` Test, Exact `0.3805` #1, Palate `0.6889` #1)**:\n',
            '- Giữ **Bridge task** (`512` cặp × `task_scale=0.1`: `reviews + Teacher evidence → labels`) chạy trên dữ liệu sạch **`-k5gated`** (đã lọc `491` span bịa).\n',
            '- **Tắt `CURRICULUM` V4** (vốn gây tụt F1 ở V4), thay bằng **Swap Augmentation 50/50** đồng bộ cả 3 task (`label`, `evidence`, `bridge`), **Label Smoothing `0.05`** trên token nhãn, và **Intra-run LoRA Soup (`e3.0/e3.5/e4.0`)**.\n',
            '- Inference Val/Test hoàn toàn **reviews-only** (`RUN_TEST = True`, chọn checkpoint theo Validation).\n\n',
            '**Dataset Kaggle cần attach:** `nhphuoc/data-training` + `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated` (GPU **T4 ×2** + Internet, bấm **Run All**).\n',
        ],
        settings_src=settings_src,
        prompts_src=sources['prompts'],
        helpers_src=sources['baseline_helpers'],
        purpose='V6.2 Rationale + Bridge 512x0.1 on -k5gated + Swap Aug 50/50 + Label Smoothing 0.05 + LoRA Soup (4ep)',
        method='rationale_bridge_k5gated_swapsoup',
        preset_defaults={
            'epochs': 4, 'learning_rate': 1.5e-4, 'bridge_pairs': 512, 'bridge_scale': 0.1,
            'lambda_loc': 0.0, 'swap_augmentation': True, 'label_smoothing': 0.05, 'lora_soup': True,
        },
        out_path=TRAINING / 'student_v6/SUDO_Student_Rationale_V6_2_Bridge_SwapSoup.ipynb',
        write=write,
    )


def build_v38_labelfirst(write=True):
    _, sources = parent_sources()
    nb_lf = json.loads(PARENT_LF.read_text())
    lf_prompts = strip_capture(''.join(nb_lf['cells'][4]['source']))

    helpers = sources['baseline_helpers']
    old_lu = "def label_user(row):\n    return '[LABEL]\\n'+row['input']+'\\n\\n'+LABEL_INSTRUCTION"
    new_lu = "def label_user(row):\n    return label_first_user(row)"
    if old_lu not in helpers:
        raise ValueError('Could not locate label_user() in parent baseline_helpers for V3.8 Label-First.')
    helpers = helpers.replace(old_lu, new_lu, 1)

    settings_src = _make_settings(
        sources['settings'],
        version='3.8',
        output_dir='/kaggle/working/student_v3_8_labelfirst_k5gated_4ep',
        purpose='V3.8 Label-First (-k5gated + Gold-K5 false-NONE mask + Swap 50/50 + LS 0.05 + LoRA Soup, 4ep lr=1.5e-4)',
        epochs=4,
        lr=1.5e-4,
        max_input=2048,
        max_train=2560,
        extra_block='',
    )
    return _assemble_notebook(
        version='3.8',
        title='SUDO Student Label-First V3.8 — Gold-K5 Masked + Swap + Label Smoothing + LoRA Soup (-k5gated)',
        intro_lines=[
            'Nâng cấp trực tiếp từ mốc **`V3.1 Label-First` (`0.6965` Test)**:\n',
            '- 1 chuỗi gộp `4 nhãn` ở dòng đầu + `<EVIDENCE>` ở 4 dòng sau cho `1,660` cặp đã kiểm toán trên **`-k5gated`**.\n',
            '- **Sửa mâu thuẫn cốt lõi của Label-First**: mask `-100` cho `653` nhãn `NONE` giả ở phần `<EVIDENCE>` (không còn ép dòng 1 dự đoán `R1/R2/SAME` nhưng dòng dưới lại học `NONE`).\n',
            '- **Label Smoothing `0.05`** chỉ áp lên dòng nhãn đầu tiên (`group=1`), giữ `0.0` cho `<EVIDENCE>` (`group=2`).\n',
            '- Kèm **Swap Augmentation 50/50** đồng bộ nhãn + `<EVIDENCE>`, **Intra-run LoRA Soup (`e3.0/e3.5/e4.0`)**, và **`RUN_TEST = True`**.\n\n',
            '**Dataset Kaggle cần attach:** `nhphuoc/data-training` + `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated` (GPU **T4 ×2** + Internet, bấm **Run All**).\n',
        ],
        settings_src=settings_src,
        prompts_src=lf_prompts,
        helpers_src=helpers,
        purpose='V3.8 Label-First on -k5gated + Gold-K5 false-NONE masking + Swap Aug 50/50 + Label Smoothing 0.05 + LoRA Soup (4ep)',
        method='label_first_k5gated_swapsoup',
        preset_defaults={
            'epochs': 4, 'learning_rate': 1.5e-4, 'lambda_e': 1.0, 'lambda_loc': 0.0,
            'swap_augmentation': True, 'label_smoothing': 0.05, 'lora_soup': True,
        },
        out_path=TRAINING / 'student_v3/SUDO_Student_LabelFirst_V3_8_SwapSoup.ipynb',
        write=write,
    )


def build(write=True):
    return [build_v62_bridge(write=write), build_v38_labelfirst(write=write)]


if __name__ == '__main__':
    for path, _ in build():
        print(path)
