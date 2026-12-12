"""Build only the standalone V6.3 notebook; never rewrite a historical notebook."""
import ast
import copy
import hashlib
import json
from pathlib import Path

from build_localization_notebooks import embedded_source, extract_definition, strip_capture

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / 'training/student_v6/SUDO_Student_Rationale_V6_2_Bridge_SwapSoup.ipynb'
TARGET = PARENT.with_name('SUDO_Student_SelfBridge_V6_3_TwoStage.ipynb')
SELECTION = HERE.parents[1] / 'results/student/student-qwen3-1.7b-v3.1.0-rationale-teacher-gpt0611-semantic-2026-11-14-complete-k1660-w1/teacher_priority_selection.json'
GATED_SELECTION = HERE.parent / 'chatgpt_teacher_enhanced_2026-11-05/k5gated_upload/teacher_priority_selection_k5gated.json'

SETTINGS = '''# V6.3 Self-Bridge: 3-fold reviewer OOF -> full extractor -> fresh bridge LoRA.
STUDENT_VERSION = '6.3'
STUDENT_MODEL = 'Qwen/Qwen3-1.7B'
MODEL_REVISION = 'main'  # Resolved once, then pinned in run_manifest.json and all workers.
NUM_GPUS = 2
QUANT_4BIT = True
SEED = 42
DATASET_PATH = '/kaggle/input/datasets/nhphuoc/data-training'
TEACHER_FULL_PATH = '/kaggle/input/datasets/nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126/teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl'
OUTPUT_DIR = '/kaggle/working/student_v6_3_selfbridge_twostage_gpt0611_seed42'
STAGES = ['stage1_oof', 'stage1_full', 'stage2_bridge']
# For another Kaggle session, attach prior OUTPUT_DIR and list its root here.
# Completed tasks/caches are checked by content hashes; an unfinished epoch resumes locally.
CACHE_INPUT_DIRS = []
PREPARE_ONLY = False
RUN_TEST = True  # Benchmark inference after validation selection; does not run a test suite.
INSTALL_DEPS = True
ASPECT_AUX_WEIGHTS = {'appearance': 1.0, 'aroma': 1.0, 'palate': 0.40, 'taste': 0.75}
LABEL_SMOOTHING = 0.0
TRAIN = {'learning_rate': 2e-4, 'batch_size': 1, 'gradient_accumulation': 4,
         'lora_r': 16, 'lora_alpha': 32, 'lora_dropout': 0.05,
         'lora_targets': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
         'weight_decay': 0.01, 'warmup_ratio': 0.03,
         'max_input_tokens': 2304, 'max_train_tokens': 2560,
         'gradient_checkpointing': True}
EXTRACTOR = {'oof_epochs': 2, 'full_epochs': 3, 'folds': 3,
             'batch_size': 8, 'max_new_tokens': 224, 'do_sample': False}
BRIDGE_TRAIN = {'epochs': 3, 'teacher_probability_selected': 0.5}
METRIC_LOSS = {'pos_weight': 0.88, 'lambda_conf': 0.25, 'tau': 1.0,
               'ordinal_targets': [[0.94, 0.01, 0.05], [0.01, 0.94, 0.05], [0.03, 0.03, 0.94]]}
BOOTSTRAP = {'replicates': 1000, 'seed': 42}
ACTIVE_LABEL_FORMAT = 'semantic'
TEACHER_CONDITION = 'gold'
TEACHER_SUPERVISION = 'evidence'
TEACHER_DATA_VERSION = 4
MAX_EVIDENCE_WORDS = 14
HIGH_PRIORITY_MAX_EVIDENCE_WORDS = 12
MAX_REVIEW_CHARS = None
RATIONALE_CONTRACT = 'sudo_gold_evidence_v4'

import os
os.environ['PYTHONHASHSEED'] = str(SEED)
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
WORKER_CELLS = {}
def remember_worker_cell(name):
    source = get_ipython().history_manager.input_hist_raw[-1]
    markers = (f"remember_worker_cell('{name}')", f'remember_worker_cell("{name}")')
    marker = next((m for m in markers if source.rstrip().endswith(m)), None)
    if marker is None:
        raise RuntimeError(f'Run all cells from Settings; missing worker cell {name}.')
    WORKER_CELLS[name] = source[:source.rfind(marker)]
remember_worker_cell('settings')
'''

INTRO = '''# SUDO Student Self-Bridge V6.3 — Two Stage

**Input:** attach `nhphuoc/data-training` and `nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126`, enable Internet and **2×T4**, then Run All. No helper upload is required. Prefer the original GPT0611 JSONL. The historical gated file is supported with an explicit UNKNOWN warning; erased evidence cannot be recovered from that file alone.

1. **stage1_oof:** seed-42 partition of 332 Train reviewers into 3 disjoint folds. Each fresh extractor trains only on selected pairs from the other two folds, 2 epochs. Its final adapter is merged into a fresh FP16 base and generates held-out evidence (batch 8 per GPU, greedy, 224 new tokens). Exactly 3,320 rows, with a synchronously swapped evidence view, are cached.
2. **stage1_full:** fresh extractor, all fixed 1,660 selected pairs, 3 epochs, exact FP16 weight soup of 2.0/2.5/3.0. Generates Val/Test evidence from reviews alone.
3. **stage2_bridge:** fresh base + new LoRA, all 3,320 Train pairs, 3 epochs, LR 2e-4. Selected pairs independently draw clean Teacher/OOF evidence with probability 0.5 per epoch; others always use OOF evidence. Every pair has a four-line evidence block. Balanced random swap per epoch swaps reviews, labels and both evidence sides together.

K5 ties are **UNKNOWN=-1**. Unknown positive quotes are preserved; no unknown-side BCE is used. All unresolved absence, including false-NONE, becomes **UNCERTAIN** in both extractor targets and bridge inputs. Student outputs use the same review-only grounding sanitizer, without Gold/K5 gating. UNCERTAIN is a valid evidence field, not a missing-evidence mode.

Stage 2 uses four existing single-token digit verbalizers (1=R1, 2=R2, 3=SAME, 4=MISSING), checked against the tokenizer in full context; exported predictions retain the original semantic label format. Only those four positions receive loss: FP32 presence BCE, restricted ordinal smoothing, and SAME margin. There is no vocabulary-wide label smoothing. Evaluation synchronizes both directions at **each decision**, averages raw logits, and feeds back the chosen label and its inverse before the next aspect.

Only Stage 2 candidates (2.0/2.5/3.0 and exact merged soup) are selected by Val Macro-Class F1; paired reviewer bootstrap uses B=1000 on 42 Val reviewers. OOF uses a fixed final checkpoint, full extractor uses a fixed soup: no held-out reviewer labels select an extractor. Test is evaluated only with the selected Stage 2 model.

**Resume:** set `STAGES` to the stages still needed; list previous output roots in `CACHE_INPUT_DIRS`. Cache keys bind sources, data, fixed selection, prompts, adapters and generation settings. Unfinished training resumes at the last complete epoch, with optimizer, scaler, scheduler and per-rank RNG. A failed partial epoch is replayed. Run options and filesystem paths do not invalidate training. Keep the full output directory when transferring sessions.

**Compute:** effective pair batch 8 = 2 GPUs × 1 × accumulation 4, NF4 double quantization, FP16 + GradScaler, non-reentrant checkpointing. Five training jobs plus generation and FP16 candidate evaluation can exceed one 3–4.5h session; no wall-time or VRAM guarantee has been measured. The manifest separates real sequences, dummy DDP forwards, updates, generation and validation counts. `PREPARE_ONLY=True` writes the plan without loading model weights.
'''


def select_nodes(source, predicate):
    return '\n'.join(extract_definition(source, n) for n in ast.parse(source).body if predicate(n))


def build(write=True):
    parent = json.loads(PARENT.read_text())
    sources = {role: strip_capture(''.join(parent['cells'][i]['source']))
               for role, i in [('prompts', 4), ('setup', 6), ('data', 8), ('metrics', 10), ('helpers', 12)]}
    # Retain the parent's version-aware installation/restart guard, without model/data side effects.
    setup = sources['setup'].split('import re,gc,json,math,hashlib,random,time,unicodedata')[0]
    setup += '''import re, gc, json, math, hashlib, random, time, unicodedata
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset, load_from_disk, DatasetDict
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from peft.utils.save_and_load import set_peft_model_state_dict
'''
    # make_row/gold rendering and the benchmark evaluator are copied from V6.2.
    data = select_nodes(sources['data'], lambda n: isinstance(n, (ast.Assign, ast.FunctionDef))
                        and not (isinstance(n, ast.FunctionDef) and n.name == 'configure_student_data'))
    # The original importer/validator stays intact, with fixed original GPT IDs and hashes.
    helpers = select_nodes(sources['helpers'], lambda n: n.lineno >= 158 and (
        (isinstance(n, ast.FunctionDef) and n.name != 'checked_selection')
        or (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in {'TEACHER_LABEL_RE', 'TEACHER_NUMERIC_RELATION_RE',
                                     'EVIDENCE_TARGET_RELATION_RE'})))
    loc_source = (HERE / 'rationale_localization.py').read_text()
    loc_helpers = select_nodes(loc_source, lambda n: isinstance(n, ast.FunctionDef)
                              and n.name in {'full_sequence_encoding', 'seed_worker', 'make_scaler',
                                             'localization_schedule', 'make_localization_scheduler'})
    span_source = (HERE / 'evidence_source_spans.py').read_text()
    span_helpers = select_nodes(span_source, lambda n: isinstance(n, (ast.Import, ast.ImportFrom, ast.Assign))
        or (isinstance(n, ast.FunctionDef) and n.name in {
            '_is_pair_aspect_missing', 'infer_gold_k5_review_mentions', 'content_hash', 'file_hash',
            'review_hash', 'decomposed_with_offsets', 'normalized_word_offsets', 'align_chunk', 'align_side'}))
    raw_ref = json.loads(SELECTION.read_text())
    gated_ref = json.loads(GATED_SELECTION.read_text())
    fixed = {k: raw_ref[k] for k in ('selected_high_ids', 'selected_low_ids', 'teacher_sha256', 'data_hash')}
    fixed['gated_teacher_sha256'] = gated_ref['teacher_sha256']
    sources_to_embed = [('settings', SETTINGS), ('setup', setup), ('prompts', sources['prompts']),
                        ('data', data), ('metrics', sources['metrics']), ('teacher', helpers),
                        ('source_spans', span_helpers),
                        ('encoding', loc_helpers), ('selfbridge', embedded_source(HERE / 'student_selfbridge_v63.py'))]
    hashes = {role: hashlib.sha256((s + '\n').encode()).hexdigest()
              for role, s in sources_to_embed if role != 'settings'}
    nb = copy.deepcopy(parent)
    nb['metadata']['sudo_notebook_version'] = '6.3'
    nb['metadata']['sudo_experiment'] = {
        'version': '6.3', 'parent': PARENT.name, 'parent_sha256': hashlib.sha256(PARENT.read_bytes()).hexdigest(),
        'method': 'reviewer_oof_selfbridge_twostage', 'shared_source_hashes': hashes,
        'preset_defaults': {'oof_folds': 3, 'oof_epochs': 2, 'full_epochs': 3, 'bridge_epochs': 3,
                            'learning_rate': 2e-4, 'label_smoothing': 0.0, 'effective_pair_batch': 8}}
    nb['cells'] = [{'cell_type': 'markdown', 'metadata': {}, 'source': INTRO.splitlines(keepends=True)}]
    for role, source in sources_to_embed:
        if role != 'settings':
            source += f"\nremember_worker_cell({role!r})\n"
        nb['cells'].append({'cell_type': 'markdown', 'metadata': {}, 'source': [f'## {role.replace("_", " ")}\n']})
        nb['cells'].append({'cell_type': 'code', 'metadata': {'sudo_role': role},
                            'execution_count': None, 'outputs': [], 'source': source.splitlines(keepends=True)})
    driver = ('FIXED_SELECTION = ' + repr(fixed) + '\n'
              'SELFBRIDGE_SOURCE_HASHES = ' + repr(hashes) + '\n'
              'SELFBRIDGE_JOB = launch_selfbridge(globals())\n')
    nb['cells'].append({'cell_type': 'markdown', 'metadata': {}, 'source': ['## Prepare and run requested stages\n']})
    nb['cells'].append({'cell_type': 'code', 'metadata': {'sudo_role': 'driver'},
                        'execution_count': None, 'outputs': [], 'source': driver.splitlines(keepends=True)})
    # Compilation belongs to artifact generation; no test suite or notebook cell is executed.
    worker_sources = []
    for i, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            source = ''.join(cell['source'])
            compile(source, f'V6.3-cell-{i}', 'exec')
            if cell['metadata']['sudo_role'] != 'driver':
                worker_sources.append(strip_capture(source))
    compile('\n'.join(worker_sources), 'V6.3-standalone-worker', 'exec')
    if write:
        TARGET.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n')
    return TARGET, nb


if __name__ == '__main__':
    print(build()[0])
