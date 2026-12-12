"""V7.1 Large Colab: original section-CE objective, native semantic vocabulary.

Embedded with the original V7.1 prompts/importer/metrics by the dedicated builder.
Single-GPU original-pair batches; no Clean decision head, soup, swap or extra task.
"""
import copy
import gc
import hashlib
import importlib.metadata
import json
import math
import os
import random
import re
import shutil
import time
import unicodedata
import uuid
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import load_dataset, load_from_disk
from huggingface_hub import HfApi
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from torch.utils.checkpoint import checkpoint
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig
from transformers import get_linear_schedule_with_warmup


def signature(obj):
    # Exactly the historical sample-hash convention; do not change ensure_ascii.
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def write_jsonl(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def mount_persistent_drive():
    mount = Path('/content/drive')
    if not (mount / 'MyDrive').is_dir():
        try:
            from google.colab import drive
        except ImportError as exc:
            raise RuntimeError('Run in Colab with Google Drive mounted at /content/drive.') from exc
        drive.mount(str(mount), force_remount=False)
    if not (mount / 'MyDrive').is_dir():
        raise RuntimeError('Drive mount unavailable; refusing to save checkpoints to ephemeral storage.')
    if not Path(OUTPUT_DIR).resolve().is_relative_to(mount.resolve()):
        raise ValueError('OUTPUT_DIR must be on the mounted Google Drive.')
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    Path(LOCAL_WORK_DIR).mkdir(parents=True, exist_ok=True)


def messages(system, user):
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]


def chat_prompt(tok, system, user):
    return tok.apply_chat_template(messages(system, user), tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def label_user(row):
    return row['input'] + '\n\nReturn the four labels only.'


def evidence_first_user(row):
    return row['input'] + '\n\n' + LABEL_INSTRUCTION


def load_gold(root):
    root = Path(root)
    csvs = list(root.rglob('beer-com-reviews_train.csv'))
    if len(csvs) == 1:
        parent = csvs[0].parent
        raw = {}
        for split, aliases in [('train', ['train']), ('val', ['validation', 'val']), ('test', ['test'])]:
            matches = [parent / f'beer-com-reviews_{a}.csv' for a in aliases
                       if (parent / f'beer-com-reviews_{a}.csv').is_file()]
            if len(matches) != 1:
                raise ValueError(f'Expected one {split} CSV under {parent}.')
            raw[split] = pd.read_csv(matches[0]).to_dict('records')
    else:
        disks = list(root.rglob('dataset_dict.json'))
        ds = load_from_disk(str(disks[0].parent)) if len(disks) == 1 else load_dataset(str(root))
        raw = {s: list(ds['validation' if s == 'val' and 'validation' in ds else s])
               for s in ('train', 'val', 'test')}
    result = {}
    for split, rows in raw.items():
        result[split] = []
        for i, raw_row in enumerate(rows):
            row = make_row(i, raw_row)
            for aspect in ASPECTS:
                row[aspect] = numeric_gold(raw_row[aspect])
            reviewer = str(raw_row.get('profileName') or raw_row.get('reviewer') or '').strip()
            if reviewer in ('', 'nan', 'None'):
                raise ValueError(f'Missing reviewer: {split}/{i}.')
            row['reviewer'] = reviewer
            result[split].append(row)
    for split, n, reviewers in [('train', 3320, 332), ('val', 420, 42), ('test', 410, 41)]:
        if len(result[split]) != n or len({r['reviewer'] for r in result[split]}) != reviewers:
            raise ValueError(f'{split}: expected {n} pairs / {reviewers} reviewers.')
    groups = {s: {r['reviewer'] for r in rows} for s, rows in result.items()}
    if any(groups[a] & groups[b] for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]):
        raise ValueError('Reviewer overlap across splits.')
    return result


def import_current_teacher():
    """Historical validator and high-first duplicate selection; audit actual decisions."""
    rows = {r['id']: r for r in prepared['train']}
    imported, identities, decisions = {}, set(), []
    with Path(TEACHER_FULL_PATH).open() as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            identities.add((rec.get('teacher_model'), rec.get('rationale_contract'), rec.get('prompt_revision')))
            if len(identities) > 1:
                raise ValueError('Mixed Teacher identities.')
            row = rows.get(rec.get('id'))
            normalized, reason = validated_supervision(rec, row) if row is not None else (None, 'unknown ID')
            priority, reasons = None, []
            if not reason:
                priority, reasons, reason = teacher_priority(rec, row, normalized)
            if reason:
                decisions.append({'line': line_no, 'id': rec.get('id'), 'status': 'rejected', 'reason': reason})
                continue
            candidate = {'supervision': normalized, 'priority': priority, 'priority_reasons': reasons,
                         'false_none_sides': rec.get('gold_k5_false_none_sides', [])}
            previous = imported.get(row['id'])
            keep = previous is None or (previous['priority'] == 'low' and priority == 'high')
            if keep:
                imported[row['id']] = candidate
            decisions.append({'line': line_no, 'id': row['id'], 'status': 'accepted',
                              'priority': priority, 'priority_reasons': reasons, 'kept_at_this_line': keep})
    if not imported:
        raise ValueError('No valid Teacher records. Inspect teacher_import.jsonl.')
    return imported, decisions


def encode_pair(tok, row, teacher=None):
    if teacher:
        system, user = EVIDENCE_FIRST_SYSTEM, evidence_first_user(row)
        target = format_aux(teacher['supervision']) + '\n' + LABEL_MARKER + '\n' + row['gold']
        label_boundary = target.index('\n' + LABEL_MARKER + '\n') + len('\n' + LABEL_MARKER + '\n')
    else:
        system, user, target = LABEL_SYSTEM, label_user(row), row['gold']
        label_boundary = 0
    prompt = chat_prompt(tok, system, user)
    prompt_ids = tok(prompt, add_special_tokens=False)['input_ids']
    encoded = tok(prompt + target + tok.eos_token, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded['input_ids'], encoded['offset_mapping']
    if ids[:len(prompt_ids)] != prompt_ids or any(s < len(prompt) < e for s, e in offsets):
        raise ValueError(f'Pair {row["id"]}: tokenizer crosses prompt/target boundary.')
    if len(prompt_ids) > TRAIN['max_input_tokens'] or len(ids) > TRAIN['max_train_tokens']:
        raise ValueError(f'Pair {row["id"]}: input={len(prompt_ids)}, total={len(ids)}; no truncation.')
    false_ranges, evidence_ranges = [], []
    if teacher:
        for aspect in ASPECTS:
            line = re.search(r'^' + aspect + r': Review 1: (.*?) \| Review 2: (.*?)$', target, re.M)
            if line is None:
                raise ValueError(f'Unexpected evidence layout: {row["id"]}/{aspect}.')
            for side in (1, 2):
                evidence_ranges.append((len(prompt) + line.start(side), len(prompt) + line.end(side),
                                        ASPECTS.index(aspect), side - 1))
                if f'{aspect}:review_{side}' in teacher['false_none_sides']:
                    if line.group(side).strip().upper() != 'NONE':
                        raise ValueError('False-NONE mask must identify the literal NONE, not source words.')
                    false_ranges.append((len(prompt) + line.start(side), len(prompt) + line.end(side)))
    final_labels = list(re.finditer(r'(appearance|aroma|palate|taste)=(R1|R2|SAME|MISSING)', row['gold']))
    label_ranges = [(len(prompt) + label_boundary + m.start(2), len(prompt) + label_boundary + m.end(2),
                     ASPECTS.index(m.group(1))) for m in final_labels]
    positions, groups, label_aspects, evidence_sides, masked = [], [], [], [], 0
    for i in range(len(prompt_ids), len(ids)):
        s, e = offsets[i]
        if any(s < b and e > a for a, b in false_ranges):
            masked += 1
            continue
        boundary = len(prompt) + label_boundary
        if s < boundary < e:
            raise ValueError(f'Pair {row["id"]}: token crosses evidence/label boundary.')
        group = 2 if teacher and e > s and e <= boundary else 1
        positions.append(i)
        groups.append(group)
        label_aspects.append(next((a for b, f, a in label_ranges if s < f and e > b), -1))
        evidence_sides.append(next((2*a+side for b, f, a, side in evidence_ranges if s < f and e > b), -1))
    if not positions or positions[0] < 1 or not any(g == 1 for g in groups):
        raise ValueError('Missing supervised labels.')
    return {'id': row['id'], 'input_ids': ids, 'positions': positions, 'groups': groups,
            'label_aspects': label_aspects, 'evidence_sides': evidence_sides,
            'input_tokens': len(prompt_ids), 'selected': teacher is not None, 'masked_false_none_tokens': masked}


def prepare_colab():
    global prepared, TEACHER_FULL_PATH, MAX_REVIEW_CHARS
    if not torch.cuda.is_available():
        raise RuntimeError('Select a GPU runtime in Colab.')
    if STUDENT_MODEL not in {'Qwen/Qwen3-1.7B', 'Qwen/Qwen3-4B', 'Qwen/Qwen3-8B'}:
        raise ValueError('Supported original dense Qwen3 Students: 1.7B, 4B, 8B.')
    if TRAIN['batch_size'] not in (1, 2) or TRAIN['batch_size'] * TRAIN['gradient_accumulation'] != 8 or NUM_GPUS != 1:
        raise ValueError('One GPU; train batch1 or2; batch × accumulation must equal8.')
    if not isinstance(EVAL['batch_size'], int) or EVAL['batch_size'] < 1:
        raise ValueError('EVAL batch_size must be a positive integer.')
    if CHECKPOINT['every_updates'] < 1 or CHECKPOINT['every_minutes'] <= 0 or CHECKPOINT['keep_resume'] < 2:
        raise ValueError('Checkpoint intervals must be positive; retain at least two resume states.')
    if TRAIN['max_review_chars'] is not None:
        raise ValueError('Keep full reviews; silent character truncation is disabled.')
    if type(EVIDENCE_PAIRS) is not int or EVIDENCE_PAIRS < 1:
        raise ValueError('EVIDENCE_PAIRS must be a positive integer.')
    if not math.isfinite(EVIDENCE_LOSS_WEIGHT) or EVIDENCE_LOSS_WEIGHT < 0:
        raise ValueError('Evidence weight must be finite and nonnegative.')
    if not (isinstance(START_EPOCH_OFFSET, int) and not isinstance(START_EPOCH_OFFSET, bool) and START_EPOCH_OFFSET >= 0):
        raise ValueError('START_EPOCH_OFFSET must be a non-negative integer.')
    mount_persistent_drive()
    init_adapter_path = None
    init_adapter_sha256 = None
    if INIT_ADAPTER_PATH:
        init_dir = Path(INIT_ADAPTER_PATH)
        if not init_dir.is_dir():
            # Auto-resolve checkpoints/epoch_N -> checkpoints/epoch_N_<8hex> via epoch_checkpoints.json or unique prefix.
            index_file = init_dir.parent.parent / 'epoch_checkpoints.json'
            resolved = None
            if index_file.is_file() and init_dir.name.startswith('epoch_'):
                try:
                    target_ep = int(init_dir.name.split('_', 1)[1])
                    entries = json.loads(index_file.read_text())
                    hit = next((e for e in entries if e.get('epoch') == target_ep), None)
                    if hit:
                        resolved = index_file.parent / hit['path']
                except (ValueError, OSError):
                    resolved = None
            if resolved is None and init_dir.parent.is_dir():
                matches = sorted(p for p in init_dir.parent.glob(init_dir.name + '_*') if p.is_dir())
                if len(matches) == 1:
                    resolved = matches[0]
            if resolved is not None:
                init_dir = resolved
        if not init_dir.is_dir() or not (init_dir / 'adapter_model.safetensors').is_file() or not (init_dir / 'adapter_config.json').is_file():
            raise ValueError(f'INIT_ADAPTER_PATH must be a directory containing adapter_model.safetensors and adapter_config.json: {INIT_ADAPTER_PATH}')
        if init_dir.resolve().is_relative_to(Path(OUTPUT_DIR).resolve()):
            raise ValueError('Use a new RUN_NAME / OUTPUT_DIR when continuing from INIT_ADAPTER_PATH.')
        init_adapter_path = str(init_dir)
        init_adapter_sha256 = file_sha(init_dir / 'adapter_model.safetensors')
    seed_everything()
    import kagglehub
    # Existing Kaggle credentials or optional Colab Secrets; never print secrets.
    if not os.environ.get('KAGGLE_API_TOKEN'):
        try:
            from google.colab import userdata
            token = userdata.get('KAGGLE_API_TOKEN')
            if token:
                os.environ['KAGGLE_API_TOKEN'] = token
            else:
                for key in ('KAGGLE_USERNAME', 'KAGGLE_KEY'):
                    if not os.environ.get(key):
                        val = userdata.get(key)
                        if val:
                            os.environ[key] = val
        except Exception:
            pass
    gold_root = Path(DATASET_PATH) if DATASET_PATH else Path(kagglehub.dataset_download(GOLD_DATASET))
    if TEACHER_FULL_PATH is None:
        teacher_root = Path(kagglehub.dataset_download(TEACHER_DATASET))
        matches = list(teacher_root.rglob(TEACHER_FILENAME))
        if len(matches) != 1:
            raise FileNotFoundError(f'Expected exactly {TEACHER_FILENAME} in {TEACHER_DATASET}.')
        TEACHER_FULL_PATH = str(matches[0])
    digest = file_sha(TEACHER_FULL_PATH)
    if digest != EXPECTED_TEACHER_SHA256:
        raise ValueError('Teacher SHA differs from the GPT0611 K5-gated corpus used in prior runs. Do not substitute silently.')
    MAX_REVIEW_CHARS = None
    prepared = load_gold(gold_root)
    imported, import_audit = import_current_teacher()
    candidates = {i: {'priority': r['priority']} for i, r in imported.items()}
    importer_identity = {'condition': TEACHER_CONDITION, 'supervision': TEACHER_SUPERVISION,
                         'schema': TEACHER_DATA_VERSION, 'max_words': MAX_EVIDENCE_WORDS,
                         'high_max_words': HIGH_PRIORITY_MAX_EVIDENCE_WORDS,
                         'priority_policy': TEACHER_PRIORITY_POLICY,
                         'low_policy': LOW_PRIORITY_VALIDATION_POLICY}
    selection_identity = {'teacher_sha256': digest, 'train_hashes': [r['sample_hash'] for r in prepared['train']],
                          'quota': EVIDENCE_PAIRS, 'balance': EVIDENCE_BALANCE, 'seed': SEED,
                          'selection_source': SOURCE_HASHES['helpers'], 'importer': importer_identity}
    selection_path = Path(SELECTION_MANIFEST_PATH) if SELECTION_MANIFEST_PATH else (
        Path(DRIVE_ROOT) / 'selections' / f'v71_selection_{signature(selection_identity)}.json')
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
        if selection['identity'] != selection_identity:
            raise ValueError('Selection identity mismatch.')
        selected, audit = selection['ids'], selection['audit']
        if len(selected) != EVIDENCE_PAIRS or len(set(selected)) != len(selected) or not set(selected) <= set(imported):
            raise ValueError('Invalid frozen selection IDs.')
    else:
        selected, audit = balanced_evidence_ids(prepared['train'], candidates, EVIDENCE_PAIRS, SEED,
                                               max_gap=EVIDENCE_BALANCE['max_gap'], allow_smaller_quota=False)
        if len(selected) != EVIDENCE_PAIRS:
            raise ValueError('Requested quota unavailable; do not silently shrink it.')
        selection = {'identity': selection_identity, 'ids': selected, 'audit': audit}
        write_json(selection_path, selection)
    existing_config = Path(OUTPUT_DIR) / 'run_config.json'
    previous_config = json.loads(existing_config.read_text()) if existing_config.exists() else {}
    revision = MODEL_REVISION or (previous_config.get('revision') if previous_config.get('model') == STUDENT_MODEL else None)
    revision = revision or HfApi().model_info(STUDENT_MODEL).sha
    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL, revision=revision, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    chosen = set(selected)
    encoded = [encode_pair(tok, row, imported[row['id']] if row['id'] in chosen else None)
               for row in prepared['train']]
    eval_lengths = [len(tok(chat_prompt(tok, EVIDENCE_FIRST_SYSTEM, evidence_first_user(row)),
                           add_special_tokens=False)['input_ids'])
                    for split in ('val', 'test') for row in prepared[split]]
    if max(eval_lengths) > TRAIN['max_input_tokens']:
        raise ValueError(f'Evaluation input exceeds cap: max={max(eval_lengths)}; no truncation.')
    max_target = max(len(x['input_ids']) - x['input_tokens'] for x in encoded if x['selected'])
    if EVAL['max_new_tokens'] < max_target + 40:
        raise ValueError(f'Use EVAL max_new_tokens >= {max_target + 40} (measured Teacher target plus headroom).')
    packages = {p: importlib.metadata.version(p) for p in
                ('torch', 'transformers', 'peft', 'bitsandbytes', 'datasets', 'accelerate', 'scipy', 'kagglehub')}
    # Only training-affecting code hashes enter training_key so eval/audit/export tweaks never invalidate trained checkpoints.
    training_source_hashes = {k: SOURCE_HASHES[k] for k in ('runtime', 'prompts', 'data', 'helpers', 'training_core')
                              if k in SOURCE_HASHES}
    core_identity = {'student_version': STUDENT_VERSION, 'model': STUDENT_MODEL, 'revision': revision,
                     'seed': SEED, 'teacher_sha256': digest, 'selection_hash': signature(selection),
                     'teacher_importer': importer_identity,
                     'prompt_hash': signature([LABEL_SYSTEM, EVIDENCE_FIRST_SYSTEM, LABEL_INSTRUCTION]),
                     'split_hashes': {s: signature([r['sample_hash'] for r in rows]) for s, rows in prepared.items()},
                     'encoded_hash': signature(encoded), 'train': TRAIN, 'evidence_weight': EVIDENCE_LOSS_WEIGHT,
                     'training_source_hashes': training_source_hashes, 'checkpoint_schema': 2,
                     'objective': 'per_pair_label_ce_plus_alpha_evidence_ce_v71',
                     'precision': 'native_bf16_else_fp16', 'num_gpus': 1}
    if init_adapter_path:
        core_identity['init_adapter_path'] = init_adapter_path
        core_identity['init_adapter_sha256'] = init_adapter_sha256
    if START_EPOCH_OFFSET > 0:
        core_identity['start_epoch_offset'] = START_EPOCH_OFFSET
    identity = {**core_identity, 'source_hashes': SOURCE_HASHES, 'packages': packages,
                'training_key': signature(core_identity)}
    output = Path(OUTPUT_DIR)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'run_config.json').exists():
        previous = json.loads((output / 'run_config.json').read_text())
        if previous['training_key'] != identity['training_key']:
            raise ValueError('OUTPUT_DIR already belongs to another run. Choose a different directory.')
        if previous.get('packages') != packages:
            print('WARNING: Colab runtime package versions changed since run start (resume allowed):',
                  {k: (previous.get('packages', {}).get(k), v) for k, v in packages.items()
                   if previous.get('packages', {}).get(k) != v}, flush=True)
    write_json(output / 'run_config.json', identity)
    write_json(output / 'inference_config.json', {'model': STUDENT_MODEL, 'revision': revision,
         'label_system': LABEL_SYSTEM, 'evidence_first_system': EVIDENCE_FIRST_SYSTEM,
         'user_template': 'Review 1:\n{review_1}\n\nReview 2:\n{review_2}\n\n' + LABEL_INSTRUCTION,
         'label_marker': LABEL_MARKER, 'generation': EVAL,
         'decoder': 'native semantic vocabulary, greedy, thinking disabled',
         'query_gold_or_teacher_in_input': False})
    write_json(output / 'selection_manifest.json', selection)
    write_jsonl(output / 'teacher_import.jsonl', import_audit)
    catalog = []
    for row, item in zip(prepared['train'], encoded):
        candidate = imported.get(row['id'])
        evidence = candidate['supervision'] if candidate else None
        catalog.append({'id': row['id'], 'sample_hash': row['sample_hash'], 'reviewer': row['reviewer'],
                        'gold': row['gold'], 'selected': item['selected'],
                        'effective_priority': candidate['priority'] if candidate else None,
                        'priority_reasons': candidate['priority_reasons'] if candidate else [],
                        'selection_reason': 'selected_by_balanced_quota' if item['selected'] else
                            'valid_not_selected' if candidate else 'teacher_rejected_or_absent',
                        'review_1': row['reviewText_1'], 'review_2': row['reviewText_2'],
                        'evidence': evidence if item['selected'] else None,
                        'input_tokens': item['input_tokens'], 'total_tokens': len(item['input_ids']),
                        'label_section_tokens': sum(g == 1 for g in item['groups']),
                        'evidence_section_tokens': sum(g == 2 for g in item['groups']),
                        'masked_false_none_tokens': item['masked_false_none_tokens']})
    write_jsonl(output / 'training_catalog.jsonl', catalog)
    preflight = {'gold_pairs': len(encoded), 'selected_pairs': len(selected),
                 'selected_priorities': dict(Counter(imported[i]['priority'] for i in selected)),
                 'microbatch_pairs': TRAIN['batch_size'], 'gradient_accumulation': TRAIN['gradient_accumulation'],
                 'effective_pair_batch': 8, 'updates_per_epoch': len(encoded) // 8,
                 'planned_attempted_updates': len(encoded) // 8 * TRAIN['epochs'],
                 'max_input_tokens': max(x['input_tokens'] for x in encoded),
                 'max_train_tokens': max(len(x['input_ids']) for x in encoded),
                 'max_eval_input_tokens': max(eval_lengths), 'max_teacher_target_tokens': max_target,
                 'false_none_tokens_masked': sum(x['masked_false_none_tokens'] for x in encoded),
                 'gpu': torch.cuda.get_device_name(), 'gpu_vram_gb': torch.cuda.get_device_properties(0).total_memory / 2**30,
                 'original_vocabulary': True, 'teacher_data_modified': False, 'evaluation_teacher_input': False,
                 'init_adapter_path': init_adapter_path,
                 'init_adapter_sha256': init_adapter_sha256,
                 'start_epoch_offset': START_EPOCH_OFFSET}
    if len(encoded) % 8:
        raise ValueError('Gold pair count must divide effective batch8 without padding/repetition.')
    write_json(output / 'preflight.json', preflight)
    local_tokenizer = Path(LOCAL_WORK_DIR) / identity['training_key'] / 'tokenizer'
    tok.save_pretrained(local_tokenizer)
    if not (output / 'tokenizer/tokenizer.json').exists():
        shutil.copytree(local_tokenizer, output / 'tokenizer', dirs_exist_ok=True)
    print('PREFLIGHT', json.dumps(preflight, indent=2), flush=True)
    return tok, encoded, identity


def native_compute_dtype():
    native_bf16 = torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported()
    return torch.bfloat16 if native_bf16 else torch.float16


def load_model(identity, adapter=None, train=False):
    dtype = native_compute_dtype()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(STUDENT_MODEL, revision=identity['revision'],
             quantization_config=quant, torch_dtype=dtype, device_map={'': 0}, attn_implementation='sdpa')
    # Match nonquantized parameter dtypes in live validation and a fresh inference reload.
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=train,
                gradient_checkpointing_kwargs={'use_reentrant': False})
    if train:
        if adapter:
            model = PeftModel.from_pretrained(model, str(adapter), is_trainable=True)
        else:
            model = get_peft_model(model, LoraConfig(r=TRAIN['lora_r'], lora_alpha=TRAIN['lora_alpha'],
                        lora_dropout=TRAIN['lora_dropout'], target_modules=TRAIN['lora_targets'],
                        bias='none', task_type='CAUSAL_LM'))
        model.enable_input_require_grads()
    elif adapter:
        model = PeftModel.from_pretrained(model, str(adapter))
    model.config.use_cache = not train
    return model, dtype
