"""Generate V3.2/V3.3 from actual V3.1 Rationale definitions, not V8/V9.

No parent notebook is rewritten. Shared sources are embedded for standalone
Kaggle import; only generated children and their common guide are new outputs.
"""
import ast
import copy
import hashlib
import json
import pprint
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent / 'training'
PARENT = TRAINING / 'student_v3/SUDO_Student_Rationale_V3_1.ipynb'
REFERENCE = HERE.parent / 'chatgpt_teacher_enhanced_2026-11-05/k5gated_upload/teacher_priority_selection_k5gated.json'
K5GATED_TEACHER_PATH = '/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated/teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl'
HELPERS = {'messages', 'chat_prompt', 'load_student', 'tokenized_example', 'ResponseCollator',
           'label_user', 'label_first_user', 'rationale_user', 'label_example', 'rationale_example',
           'predict_labels', 'gold_label_loss', 'prediction_samples'}
RUN_PRESETS = (
    {'run': 'A', 'version': '3.2', 'lambda_loc': 0.0,
     'filename': 'SUDO_Student_Rationale_V3_2_GoldOnly_Control.ipynb',
     'purpose': 'Gold-only control in the localization training loop'},
    {'run': 'B', 'version': '3.2', 'lambda_loc': 0.1,
     'filename': 'SUDO_Student_Rationale_V3_2.ipynb',
     'purpose': 'Gold labels + Teacher localization'},
    {'run': 'C', 'version': '3.3', 'lambda_loc': 0.0,
     'filename': 'SUDO_Student_Rationale_V3_3_NoLocalization_Control.ipynb',
     'purpose': 'Gold labels + separate evidence generation control'},
    {'run': 'D', 'version': '3.3', 'lambda_loc': 0.1,
     'filename': 'SUDO_Student_Rationale_V3_3.ipynb',
     'purpose': 'Gold labels + separate evidence generation + Teacher localization'},
    {'run': 'E', 'version': '3.7', 'lambda_loc': 0.1,
     'swap_augmentation': True, 'label_smoothing': 0.05, 'lora_soup': True,
     'filename': 'SUDO_Student_Rationale_V3_7_SwapSoup.ipynb',
     'purpose': 'Step 2.2 Flagship (3ep, lr=2e-4, seed=42): Gold-K5 gated data + Swap Aug 50/50 + Intra-run LoRA Soup (e2.0/e2.5/e3.0) + Label Smoothing 0.05 + 4-ch localization'},
    {'run': 'E2', 'version': '3.7', 'lambda_loc': 0.1,
     'swap_augmentation': True, 'label_smoothing': 0.05, 'lora_soup': True,
     'epochs': 4, 'learning_rate': 1.5e-4, 'seed': 42,
     'filename': 'SUDO_Student_Rationale_V3_7_SwapSoup_4ep_lr15e5.ipynb',
     'purpose': 'Step 2.2 Hyperparam Variant (4ep, lr=1.5e-4, seed=42): Gold-K5 gated data + Swap Aug 50/50 + Intra-run LoRA Soup (e3.0/e3.5/e4.0) + Label Smoothing 0.05 + 4-ch localization'},
    {'run': 'E3', 'version': '3.7', 'lambda_loc': 0.1,
     'swap_augmentation': True, 'label_smoothing': 0.05, 'lora_soup': True,
     'epochs': 3, 'learning_rate': 2e-4, 'seed': 123,
     'filename': 'SUDO_Student_Rationale_V3_7_SwapSoup_seed123.ipynb',
     'purpose': 'Step 2.2 Seed-123 Confirmation (3ep, lr=2e-4, seed=123): Gold-K5 gated data + Swap Aug 50/50 + Intra-run LoRA Soup (e2.0/e2.5/e3.0) + Label Smoothing 0.05 + 4-ch localization'},
)


def strip_capture(source):
    return re.sub(r"\nremember_worker_cell\(['\"][^'\"]+['\"]\)\s*$", '', source).rstrip() + '\n'


def extract_definition(source, node):
    start = min([node.lineno] + [d.lineno for d in getattr(node, 'decorator_list', [])])
    return ''.join(source.splitlines(keepends=True)[start - 1:node.end_lineno]).rstrip() + '\n'


def embedded_source(path):
    source = Path(path).read_text()
    tree = ast.parse(source)
    # The CLI main guard is not executed inside a notebook/worker.
    for node in reversed(tree.body):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare) and ast.unparse(node.test.left) == '__name__':
            lines = source.splitlines(keepends=True)
            del lines[node.lineno - 1:node.end_lineno]
            source = ''.join(lines)
    return source.rstrip() + '\n'


def checked_selection(selection, rows, teacher_path, supervision):
    """Validate an actual selection artifact. Never mine/repair/backfill its IDs."""
    import hashlib
    import json
    from pathlib import Path
    reference = selection.get('fixed_pair_budget', selection)
    by_id = {row['id']: row for row in rows}
    high, low = reference.get('selected_high_ids'), reference.get('selected_low_ids')
    if not isinstance(high, list) or not isinstance(low, list):
        raise ValueError('Selection artifact must contain actual high/low selected IDs.')
    selected = high + low
    if len(set(selected)) != len(selected) or not set(selected).issubset(by_id):
        raise ValueError('Selection has duplicate/unknown pair IDs.')
    if not set(selected).issubset(supervision):
        raise ValueError('Some selected Teacher IDs are no longer eligible. Do not replace them.')
    if any(supervision[i]['priority'] != priority for priority, ids in [('high', high), ('low', low)] for i in ids):
        raise ValueError('Effective priorities differ from selection provenance.')
    teacher_sha = hashlib.sha256(Path(teacher_path).read_bytes()).hexdigest()
    data_sha = hashlib.sha256(json.dumps([r['sample_hash'] for r in rows], sort_keys=True, default=str).encode()).hexdigest()[:16]
    if reference.get('teacher_sha256') != teacher_sha or reference.get('data_hash') != data_sha:
        raise ValueError('Teacher/Gold hash differs from the actual selection artifact.')
    if reference.get('unique_pairs_per_epoch') != len(rows):
        raise ValueError('Gold pair count differs from selection provenance.')
    if reference.get('selected_high_unique') != len(high) or reference.get('selected_low_unique') != len(low):
        raise ValueError('Selection count/ID disagreement.')
    return sorted(selected)


def parent_sources():
    nb = json.loads(PARENT.read_text())
    sources = {role: strip_capture(''.join(nb['cells'][index]['source']))
               for role, index in [('settings', 2), ('prompts', 4), ('setup', 6),
                                   ('data', 8), ('metrics', 10), ('teacher', 14)]}
    original = ''.join(nb['cells'][12]['source'])
    definitions = []
    for node in ast.parse(original).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in HELPERS:
            source = extract_definition(original, node)
            if node.name == 'load_student':
                source = source.replace(
                    'torch.bfloat16 if (torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()) else torch.float16',
                    'native_compute_dtype()')
                source = source.replace('torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16',
                                        'native_compute_dtype()')
                source = source.replace('STUDENT_MODEL, use_fast=True)',
                                        'STUDENT_MODEL, use_fast=True, revision=RESOLVED_MODEL_REVISION)')
                source = source.replace('dtype=dtype, device_map=',
                                        'revision=RESOLVED_MODEL_REVISION, dtype=dtype, device_map=')
                source = source.replace('        if is_adapter:\n',
                    "        if not QUANT_4BIT and TRAIN['gradient_checkpointing']:\n"
                    "            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})\n"
                    '        if is_adapter:\n', 1)
            definitions.append(source)
    if len(definitions) != len(HELPERS):
        raise ValueError('Missing a required V3.1 helper; inspect parent before regeneration.')
    sources['baseline_helpers'] = '\n'.join(definitions) + '\n' + sources['teacher']
    checked_source = Path(__file__).read_text()
    checked_node = next(n for n in ast.parse(checked_source).body if isinstance(n, ast.FunctionDef)
                        and n.name == 'checked_selection')
    sources['baseline_helpers'] += '\n' + extract_definition(checked_source, checked_node)
    return nb, sources


def baseline_namespace():
    """Offline adapter: execute definitions only, with no notebook setup/driver."""
    from collections import defaultdict
    import hashlib
    import math
    import os
    import random
    import time
    import unicodedata
    import numpy as np
    import pandas as pd
    import torch
    _, sources = parent_sources()
    ns = dict(torch=torch, np=np, pd=pd, json=json, hashlib=hashlib, re=re, Path=Path,
              random=random, math=math, os=os, time=time, unicodedata=unicodedata, defaultdict=defaultdict)
    settings = [n for n in ast.parse(sources['settings']).body if isinstance(n, ast.Assign)
                and all(isinstance(t, ast.Name) for t in n.targets)
                and isinstance(n.value, (ast.Constant, ast.List, ast.Dict))]
    exec(compile(ast.Module(body=settings, type_ignores=[]), 'parent-literal-settings', 'exec'), ns)
    ns.update(ACTIVE_LABEL_FORMAT='semantic', MAX_REVIEW_CHARS=None,
              ASPECTS=['appearance', 'aroma', 'palate', 'taste'],
              NUM_TO_SEM={1: 'R1', -1: 'R2', 0: 'SAME', None: 'MISSING'},
              required={'reviewText_1', 'reviewText_2', 'appearance', 'aroma', 'palate', 'taste'})
    for role in ('prompts', 'setup', 'data', 'metrics', 'baseline_helpers'):
        nodes = [n for n in ast.parse(sources[role]).body
                 if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                 or (role in ('data', 'metrics', 'baseline_helpers') and isinstance(n, ast.Assign))]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), role, 'exec'), ns)
    ns['configure_student_prompts']()
    ns['configure_student_metrics']()
    return ns


def load_gold_csv(ns, path):
    import pandas as pd
    rows = pd.read_csv(path).to_dict('records')
    return [ns['make_row'](index, row) for index, row in enumerate(rows)]


def settings_source(parent, version, preset=None):
    preset = preset or next(p for p in RUN_PRESETS if p['version'] == version and p['lambda_loc'] == .1)
    if preset['version'] != version:
        raise ValueError('Preset and Student version disagree.')
    source = parent
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    loc_tag = '0' if preset['lambda_loc'] == 0 else '01'
    replacements = {'STUDENT_VERSION': repr(version),
                    'TEACHER_FULL_PATH': repr(K5GATED_TEACHER_PATH),
                    'OUTPUT_DIR': repr(f'/kaggle/working/student_v{version.replace(".", "_")}'
                                       f'_rationale_gpt0611_k5gated_run{preset["run"]}_loc{loc_tag}')}
    if 'seed' in preset:
        replacements['SEED'] = repr(int(preset['seed']))
    original_train = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                          and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'TRAIN')
    train = ast.literal_eval(original_train)
    train['warmup_ratio'] = 0.03
    if 'epochs' in preset:
        train['epochs'] = {'rationale': int(preset['epochs'])}
    if 'learning_rate' in preset:
        train['learning_rate'] = float(preset['learning_rate'])
    replacements['TRAIN'] = pprint.pformat(train, sort_dicts=False, width=100)
    # Retain actual parent hyperparameters. Selection comes from the checked
    # reference manifest, not a quota or a new optimization/selection problem.
    for node in reversed(tree.body):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in replacements:
            lines[node.lineno - 1:node.end_lineno] = [node.targets[0].id + ' = ' + replacements[node.targets[0].id] + '\n']
    source = ''.join(lines)
    source = source.replace('# Rationale V3.1 — Qwen3-1.7B + Teacher GPT 06/11; preset K1660/weight1.',
                            f'# Run {preset["run"]} — Rationale V{version}: {preset["purpose"]}.')
    source = source.replace('# Giữ đủ 3.320 Gold pairs; 1.660 pairs (50%) có thêm evidence task.',
        '# Giữ selection manifest V3.1. V3.2 không sinh evidence; V3.3 có task evidence riêng.')
    source = source.replace('EVIDENCE_PAIRS = 1660', '# Quota dưới đây chỉ là metadata V3.1; không chọn lại IDs.\nEVIDENCE_PAIRS = 1660')
    source += '''
# Defaults thử nghiệm, không phải optimum hoặc một PU loss lý thuyết.
MODEL_REVISION = "main"  # Resolve thành commit SHA trước preflight; reuse SHA khi resume/completed.
LOCALIZATION = __LOCALIZATION_PRESET__
GOLD_K5_MENTION_GATING = True  # Step 2.0: lọc span bịa (m_{i,a}=0) và mask nhãn NONE giả (m_{i,a}=1) từ đồ thị Gold K5.
SWAP_AUGMENTATION = __SWAP_AUG__  # Step 2.2: đảo đồng bộ Review 1 <-> Review 2 (50/50 mỗi epoch).
LABEL_SMOOTHING = __LABEL_SMOOTHING__  # Step 2.2: làm mượt xác suất token nhãn để giảm overconfidence ở Epoch 3.
LORA_SOUP = __LORA_SOUP__  # Step 2.2: trung bình trọng số LoRA+Head tại e2.0, e2.5, e3.0.
SELECTION_MANIFEST_PATH = None  # None: manifest GPT06/11 thực tế đã nhúng; không chọn lại/bù IDs.
SOURCE_SPANS_PATH = None  # None: build offline sidecar trước khi nạp Qwen weights.
RESUME_CHECKPOINT_PATH = None  # Epoch checkpoint của chính run này; giữ nguyên OUTPUT_DIR/settings.
PREPARE_ONLY = False  # True: build spans + full-token targets/caps, chưa nạp weights/train.
MEMORY_SMOKE_ONLY = False  # True: longest selected pair, mọi GPU, forward/backward/update; dừng, không train chính.
RUN_TEST = True  # Chạy đủ Test bằng best Val checkpoint (chọn model theo Val).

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
            cands = sorted({p.parent for p in root.rglob('dataset_dict.json')})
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
    source = source.replace('__LOCALIZATION_PRESET__',
        repr({'projection_dim': 128, 'lambda_loc': preset['lambda_loc'], 'rho': 0.1}))
    source = source.replace('__SWAP_AUG__', repr(bool(preset.get('swap_augmentation', False))))
    source = source.replace('__LABEL_SMOOTHING__', repr(float(preset.get('label_smoothing', 0.0))))
    source = source.replace('__LORA_SOUP__', repr(bool(preset.get('lora_soup', False))))
    return source


def build(write=True):
    parent, sources = parent_sources()
    reference = json.loads(REFERENCE.read_text())
    spans = embedded_source(HERE / 'evidence_source_spans.py')
    runtime = embedded_source(HERE / 'rationale_localization.py')
    parent_sha = hashlib.sha256(PARENT.read_bytes()).hexdigest()
    hashes = {name: hashlib.sha256(value.encode()).hexdigest() for name, value in
              [('spans', spans), ('localization', runtime), ('baseline_helpers', sources['baseline_helpers']),
               ('prompts', sources['prompts']), ('data', sources['data']), ('metrics', sources['metrics']),
               ('setup', sources['setup'])]}
    built = []
    for preset in RUN_PRESETS:
        version = preset['version']
        nb = copy.deepcopy(parent)
        nb['metadata'].update(sudo_notebook_version=version,
            sudo_experiment={'version': version, 'parent': PARENT.name, 'parent_sha256': parent_sha,
                             'run': preset['run'], 'purpose': preset['purpose'],
                             'preset_defaults': {'lambda_loc': preset['lambda_loc'], 'rho': .1,
                                                 'warmup_ratio': .03, 'evidence_pairs': 1660,
                                                 'evidence_loss_weight': 1. if version in ('3.3', '3.7') else 0.,
                                                 'swap_augmentation': bool(preset.get('swap_augmentation', False)),
                                                 'label_smoothing': float(preset.get('label_smoothing', 0.0)),
                                                 'lora_soup': bool(preset.get('lora_soup', False))},
                             'shared_source_hashes': hashes,
                             'method': 'label_generation_plus_localization' if version == '3.2' else
                                       'label_and_evidence_generation_plus_localization'})
        cell_sources = [
            ('settings', settings_source(sources['settings'], version, preset)),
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
            ('localization', runtime + "remember_worker_cell('localization')\n")]
        nb['cells'] = [{'cell_type': 'markdown', 'metadata': {}, 'source': [
            f'# SUDO Student Rationale V{version} — Run {preset["run"]}\n\n',
            f'{preset["purpose"]}. `lambda_loc={preset["lambda_loc"]}`. '
            'Đã điền paths/settings và OUTPUT_DIR riêng; không cần sửa cell settings.\n\n',
            'Pretrained LM head sinh bốn labels. Auxiliary tagging định vị các spans Teacher đã chọn, '
            'không phải annotation đầy đủ aspect terms. Không dùng classification head V8/V9.\n\n',
            'V3.2: label generation + localization. V3.3: label generation + evidence generation '
            '(hai prompts riêng như V3.1) + localization. Loss mean theo original pairs. '
            'Validation/test chỉ nhận reviews và sinh labels.\n\n',
            'Import notebook, attach data-training và sudo-teacher-gpt-evidence-semantic-061126-k5gated, '
            'bật Internet/2×T4 rồi Run All. Chi tiết: LOCALIZATION_GUIDE.md. Không cần upload Python helpers.\n']}]
        for role, source in cell_sources:
            nb['cells'].append({'cell_type': 'markdown', 'metadata': {}, 'source': [f'## {role.replace("_", " ")}\n']})
            nb['cells'].append({'cell_type': 'code', 'metadata': {}, 'execution_count': None,
                                'outputs': [], 'source': source.splitlines(keepends=True)})
        nb['cells'].append({'cell_type': 'markdown', 'metadata': {}, 'source': [
            '## Preflight → training → best-validation test\n\n',
            'No Teacher/API calls. PREPARE_ONLY=True chỉ build/alignment/token audit. '
            'Loss loc=0 tắt localization contribution; V3.3 giữ objective generation V3.1. '
            'Trình tự shuffle/implementation loop không được tuyên bố bitwise full-training parity.\n']})
        nb['cells'].append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                            'source': ["LOCALIZATION_JOB = launch_localization(globals())\n"]})
        for index, cell in enumerate(nb['cells']):
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), f'V{version}-cell{index}', 'exec')
        path = TRAINING / 'student_v3' / preset['filename']
        if write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
        built.append((path, nb))
    return built


if __name__ == '__main__':
    for path, _ in build():
        print(path)
