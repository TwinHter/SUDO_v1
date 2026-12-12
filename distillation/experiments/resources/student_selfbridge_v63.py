"""Standalone V6.3 runtime, embedded by build_selfbridge_v63_notebook.py.

Uses the V6.2 importer/evaluator and the shared K5/offset encoder, embedded before
this module. Notebook orchestration owns CPU preparation; fresh torchrun workers
own each training or FP16 inference phase, so NF4 optimizer memory never overlaps
FP16 merging. No runtime import of repository helpers is required on Kaggle.
"""
from contextlib import nullcontext
from datetime import timedelta
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

SELFBRIDGE_REVISION = 'selfbridge_v63_reviewer_oof_v1'
SEMANTIC_CLASSES = ('R1', 'R2', 'SAME', 'MISSING')
CLASS_CODES = ('1', '2', '3', '4')
SWAP_CLASS = (1, 0, 2, 3)
REQUIRED_STAGES = ('stage1_oof', 'stage1_full', 'stage2_bridge')
required = {'reviewText_1', 'reviewText_2', 'appearance', 'aroma', 'palate', 'taste'}


def sb_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def sb_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    temporary.replace(path)


def sb_read_jsonl(path):
    with Path(path).open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def signature(obj):
    # Exact parent make_row/sample_hash identity, also used by its Teacher importer.
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def sb_review_view(row):
    return {key: row[key] for key in ('id', 'sample_hash', 'reviewer', 'reviewText_1', 'reviewText_2')}


def sb_swap_evidence(evidence):
    swapped = {a: {'review_1': evidence[a]['review_2'], 'review_2': evidence[a]['review_1']}
               for a in ASPECT_ORDER}
    if '_false_none_sides' in evidence:
        swapped['_false_none_sides'] = [[a, 3 - side] for a, side in evidence['_false_none_sides']]
    return swapped


def sb_swap_row(row):
    swapped = dict(row)
    swapped['reviewText_1'], swapped['reviewText_2'] = row['reviewText_2'], row['reviewText_1']
    if 'gold' in row:
        swapped['gold'] = re.sub(r'\b(R1|R2)\b', lambda m: 'R2' if m[1] == 'R1' else 'R1', row['gold'])
    for a in ASPECT_ORDER:
        if a in row and row[a] in (1, -1):
            swapped[a] = -row[a]
    if 'input' in row:
        swapped['input'] = sb_pair_text(swapped)
    return swapped


def sb_pair_text(row):
    return f"Review 1:\n{row['reviewText_1']}\n\nReview 2:\n{row['reviewText_2']}"


def sb_format_evidence(evidence):
    return '\n'.join(f"{a}: Review 1: {evidence[a]['review_1']} | Review 2: {evidence[a]['review_2']}"
                     for a in ASPECT_ORDER)


def sb_clean_side(value, review):
    """One review-only policy for Teacher targets and all Student cache inputs.

    NONE never asserts absence in Bridge. Keep only contiguous source-aligned
    chunks; ungrounded, truncated and unresolved fields become UNCERTAIN.
    """
    if not isinstance(value, str) or value.strip().upper() in ('', 'NONE', 'UNCERTAIN'):
        return 'UNCERTAIN', 'unresolved_absence'
    if (sum(len(x.split()) for x in value.split(';')) > MAX_EVIDENCE_WORDS
            or v4_evidence_contains_target_label(value)
            or TEACHER_NUMERIC_RELATION_RE.search(value)):
        return 'UNCERTAIN', 'invalid_or_label_contaminated'
    quotes, rejected = [], 0
    for chunk in re.split(r'\s*;\s*', value.strip()):
        aligned = align_chunk(review, chunk)
        hit = aligned if aligned['status'] == 'valid' else (
            aligned['candidates'][0] if aligned['status'] == 'ambiguous' and aligned['candidates'] else None)
        if hit is None:
            rejected += 1
        elif hit['quote'] not in quotes:
            quotes.append(hit['quote'])
    if not quotes:
        return 'UNCERTAIN', 'no_contiguous_source_match'
    return ' ; '.join(quotes), 'grounded_partial' if rejected else 'grounded'


def sb_clean_student(raw, row):
    # No Gold labels, K5, Teacher, reviewers' other pairs, or model calls here.
    lines = str(raw).strip().splitlines()
    parsed, issues = {}, []
    for a in ASPECT_ORDER:
        matching = [re.fullmatch(re.escape(a) + r': Review 1: (.*?) \| Review 2: (.*)', line.strip())
                    for line in lines]
        matching = [m for m in matching if m]
        values = (matching[0][1], matching[0][2]) if len(matching) == 1 else ('UNCERTAIN', 'UNCERTAIN')
        if len(matching) != 1:
            issues.append(f'{a}:missing_or_duplicate_line')
        parsed[a] = {}
        for side, value in enumerate(values, 1):
            cleaned, reason = sb_clean_side(value, row[f'reviewText_{side}'])
            parsed[a][f'review_{side}'] = cleaned
            if reason != 'grounded':
                issues.append(f'{a}/review_{side}:{reason}')
    return parsed, issues


def sb_clean_teacher(rows, supervision, selected, mentions):
    cleaned, audit = {}, {'unknown_sides': 0, 'false_none': 0, 'cleared_hallucinations': 0,
                          'side_status': Counter()}
    for row in rows:
        if row['id'] not in selected:
            continue
        evidence = {}
        false_none_sides = []
        for a in ASPECT_ORDER:
            evidence[a] = {}
            for side in (1, 2):
                review = row[f'reviewText_{side}']
                mention = mentions.get((row['reviewer'], review, a), -1)
                original = supervision[row['id']]['supervision'][a][f'review_{side}']
                if mention == -1:
                    audit['unknown_sides'] += 1
                    # UNKNOWN does not clear a positive Teacher span or create a false-NONE mask.
                elif mention == 0 and str(original).upper() != 'NONE':
                    audit['cleared_hallucinations'] += 1
                    original = 'UNCERTAIN'
                elif mention == 1 and str(original).strip().upper() == 'NONE':
                    audit['false_none'] += 1
                    false_none_sides.append([a, side])
                value, status = sb_clean_side(original, review)
                evidence[a][f'review_{side}'] = value
                audit['side_status'][f'{a}:{status}'] += 1
        evidence['_false_none_sides'] = false_none_sides
        cleaned[row['id']] = evidence
    audit['side_status'] = dict(audit['side_status'])
    return cleaned, audit


def sb_systems():
    extractor = (
        'Extract aspect-specific evidence from the two reviews. Use only copied, contiguous source chunks; '
        'separate multiple chunks by semicolons. Do not output comparative labels or verdicts. '
        f'Use at most {MAX_EVIDENCE_WORDS} evidence words per review/aspect. '
        'Use UNCERTAIN when no reliable quote is available; UNCERTAIN does not assert absence.\n'
        + ASPECT_DEFINITIONS + '\nReturn exactly four lines in this order:\n'
        + '\n'.join(f'{a}: Review 1: <quotes or UNCERTAIN> | Review 2: <quotes or UNCERTAIN>' for a in ASPECT_ORDER))
    bridge = (STUDENT_CONTEXT +
              'Evidence is supplied by an extractor and may be incomplete. Verify it against the reviews. '
              'UNCERTAIN means unresolved extraction, not MISSING; decide using the reviews.\n'
              'Output four lines, one single digit per line, for appearance, aroma, palate, taste in order. '
              'Codes: 1=R1, 2=R2, 3=SAME, 4=MISSING. No explanations or aspect names.')
    return extractor, bridge


def sb_chat(tok, system, user):
    return tok.apply_chat_template([{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)


def sb_bridge_user(row, evidence):
    return sb_pair_text(row) + '\n\nExtracted evidence:\n' + sb_format_evidence(evidence)


def sb_tokenizer(revision):
    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL, revision=revision, use_fast=True, padding_side='left')
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if not tok.is_fast:
        raise ValueError('Offset-based encoding requires a fast tokenizer.')
    return tok


def sb_tokenizer_hash(tok):
    # Tokenizers mutates these two transient backend options when batching.
    backend = json.loads(tok.backend_tokenizer.to_str())
    backend.pop('padding', None)
    backend.pop('truncation', None)
    return content_hash({'backend': backend, 'special_tokens': tok.special_tokens_map,
                         'chat_template': tok.chat_template})


def sb_code_ids(tok):
    ids = [tok.encode(code, add_special_tokens=False) for code in CLASS_CODES]
    if any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != 4:
        raise ValueError('The four decision verbalizers must be distinct existing single tokens.')
    return [x[0] for x in ids]


def sb_encode(tok, row, stage, evidence):
    extractor_system, bridge_system = sb_systems()
    if stage == 'extractor':
        target = sb_format_evidence(evidence)
        encoded = full_sequence_encoding(tok, extractor_system, sb_pair_text(row), target, sb_chat,
                                         TRAIN['max_input_tokens'], TRAIN['max_train_tokens'], 2)
        start = len(encoded['prompt'])
        spans, false_ranges, cursor = [], [], start
        for a, line in zip(ASPECT_ORDER, target.splitlines(keepends=True)):
            spans.append((cursor, cursor + len(line), ASPECT_AUX_WEIGHTS[a]))
            match = re.fullmatch(re.escape(a) + r': Review 1: (.*?) \| Review 2: (.*)', line.rstrip('\n'))
            for side in (1, 2):
                if [a, side] in evidence.get('_false_none_sides', []):
                    if match.group(side) != 'UNCERTAIN':
                        raise ValueError('Extractor false-NONE mask must refer to UNCERTAIN.')
                    false_ranges.append((cursor + match.start(side), cursor + match.end(side)))
            cursor += len(line)
        positions = [i for i, label in enumerate(encoded['labels']) if label != -100
                     and not any(encoded['offsets'][i][0] < end and encoded['offsets'][i][1] > begin
                                 for begin, end in false_ranges)]
        weights = []
        for i in positions:
            left, right = encoded['offsets'][i]
            weights.append(next((w for a, b, w in spans if a <= left < b), 1.0))
        return {'ids': encoded['input_ids'], 'positions': positions,
                'targets': [encoded['input_ids'][i] for i in positions], 'weights': weights}
    classes = [SEMANTIC_CLASSES.index(re.search(rf'{a}=(R1|R2|SAME|MISSING)', row['gold'])[1])
               for a in ASPECT_ORDER]
    target = '\n'.join(CLASS_CODES[i] for i in classes)
    encoded = full_sequence_encoding(tok, bridge_system, sb_bridge_user(row, evidence), target, sb_chat,
                                     TRAIN['max_input_tokens'], TRAIN['max_train_tokens'], 1)
    boundary = len(encoded['prompt'])
    desired = [(boundary + m.start(), boundary + m.end()) for m in re.finditer(r'[1-4]', target)]
    positions = []
    for (left, right), cls in zip(desired, classes):
        indices = [i for i, (a, b) in enumerate(encoded['offsets']) if max(a, left) < min(b, right)]
        if len(indices) != 1 or encoded['input_ids'][indices[0]] != sb_code_ids(tok)[cls]:
            raise ValueError('A decision is not exactly one verbalizer token in its full context.')
        positions.append(indices[0])
    if len(positions) != 4:
        raise ValueError('Stage 2 must supervise exactly four decision tokens.')
    return {'ids': encoded['input_ids'], 'positions': positions, 'classes': classes}


def sb_metric_loss(logits, gold):
    """Four semantic slots only; all calculations FP32, without full-vocabulary CE."""
    z = logits.float()
    presence_logit = torch.logsumexp(z[..., :3], dim=-1) - z[..., 3]
    active = gold != 3
    presence = F.binary_cross_entropy_with_logits(
        presence_logit, active.float(), pos_weight=z.new_tensor(METRIC_LOSS['pos_weight']), reduction='none').mean()
    targets = z.new_tensor(METRIC_LOSS['ordinal_targets'])[gold.clamp_max(2)]
    ordinal = (-(targets * F.log_softmax(z[..., :3], dim=-1)).sum(-1) * active.float()).mean()
    terms = torch.stack([torch.zeros_like(z[..., 2]),
                         (z[..., 0] - z[..., 2]) / METRIC_LOSS['tau'],
                         (z[..., 1] - z[..., 2]) / METRIC_LOSS['tau']], dim=-1)
    margin = METRIC_LOSS['lambda_conf'] * (torch.logsumexp(terms, -1) * gold.eq(2).float()).mean()
    return presence + ordinal + margin, {'presence_bce': float(presence.detach()),
                                        'ordinal_ce': float(ordinal.detach()),
                                        'same_margin': float(margin.detach())}


def sb_budget(count, epochs):
    steps = math.ceil(count / NUM_GPUS)
    updates = math.ceil(steps / TRAIN['gradient_accumulation'])
    return {'unique_pairs': count, 'real_sequences_per_epoch': count,
            'dummy_forward_sequences_per_epoch': steps * NUM_GPUS - count,
            'total_forward_sequences_per_epoch': steps * NUM_GPUS,
            'microsteps_per_rank_per_epoch': steps, 'optimizer_attempts_per_epoch': updates,
            'epochs': epochs, 'total_real_sequences': count * epochs,
            'total_dummy_forward_sequences': (steps * NUM_GPUS - count) * epochs,
            'total_optimizer_attempts': updates * epochs, 'effective_pair_batch': 8}


def sb_task_complete(directory, key):
    path = Path(directory) / 'completed.json'
    if not path.is_file():
        return None
    info = json.loads(path.read_text())
    if info['task_key'] != key:
        raise ValueError(f'Incompatible completed task at {directory}; choose a new OUTPUT_DIR.')
    for relative, sha in info['files'].items():
        target = Path(directory) / relative
        if not target.is_file() or file_hash(target) != sha:
            raise ValueError(f'Corrupt/incomplete cache artifact: {target}')
    return info


def sb_mark_complete(directory, key, files, **metadata):
    directory = Path(directory)
    sb_json(directory / 'completed.json', {'task_key': key, **metadata,
            'files': {str(Path(p).relative_to(directory)): file_hash(p) for p in files}})


def sb_cached_task(api, relative, key):
    target = Path(api['OUTPUT_DIR']) / relative
    info = sb_task_complete(target, key)
    if info:
        return target, info
    for root in api['CACHE_INPUT_DIRS']:
        source = Path(root) / relative
        info = sb_task_complete(source, key)
        if info:
            return source, info
    return target, None


def sb_load_splits(api):
    root = Path(api['DATASET_PATH'])
    if not root.exists():
        candidates = sorted(p for p in Path('/kaggle/input').rglob(root.name) if p.is_dir())
        if len(candidates) != 1:
            candidates = sorted({p.parent for p in Path('/kaggle/input').rglob('beer-com-reviews_train.csv')})
        if len(candidates) != 1:
            candidates = sorted({p.parent for p in Path('/kaggle/input').rglob('dataset_dict.json')})
        if len(candidates) != 1:
            raise FileNotFoundError('Attach nhphuoc/data-training or set DATASET_PATH to its root.')
        root = candidates[0]
    csv_roots = sorted({p.parent for p in root.rglob('beer-com-reviews_train.csv')})
    if len(csv_roots) == 1:
        root = csv_roots[0]
    if (root / 'beer-com-reviews_train.csv').is_file():
        result = {}
        for split, aliases in [('train', ['train']), ('val', ['validation', 'val']), ('test', ['test'])]:
            matches = [root / f'beer-com-reviews_{s}.csv' for s in aliases
                       if (root / f'beer-com-reviews_{s}.csv').is_file()]
            if len(matches) != 1:
                raise ValueError(f'Expected one {split} review-pair CSV under {root}.')
            result[split] = pd.read_csv(matches[0]).to_dict('records')
    elif (root / 'dataset_dict.json').is_file():
        ds = load_from_disk(str(root))
        result = {s: list(ds['validation' if s == 'val' and 'validation' in ds else s])
                  for s in ('train', 'val', 'test')}
    else:
        try:
            ds = load_dataset(str(root))
            result = {s: list(ds['validation' if s == 'val' and 'validation' in ds else s])
                      for s in ('train', 'val', 'test')}
        except (FileNotFoundError, ValueError, KeyError):
            result = None
        # Resolve only the three benchmark split files, never auto-discover other data in a mount.
        files = {}
        for split, aliases in ([] if result is not None else
                               [('train', ('train',)), ('val', ('validation', 'val')), ('test', ('test',))]):
            matches = [p for p in root.rglob('*') if p.is_file() and p.suffix in ('.parquet', '.jsonl', '.csv')
                       and (p.stem in aliases or p.parent.name in aliases
                            or any(p.stem.startswith(s + '-') for s in aliases))]
            if not matches or len({p.suffix for p in matches}) != 1:
                raise ValueError(f'Cannot resolve the explicit benchmark {split} split under {root}.')
            files[split] = sorted(matches)
        if result is None:
            result = {s: [r for path in paths for r in
                          (pd.read_parquet(path).to_dict('records') if path.suffix == '.parquet' else
                           pd.read_csv(path).to_dict('records') if path.suffix == '.csv' else sb_read_jsonl(path))]
                      for s, paths in files.items()}
    prepared = {}
    for split, raw_rows in result.items():
        prepared[split] = []
        for i, raw in enumerate(raw_rows):
            row = make_row(i, raw)
            for a in ASPECT_ORDER:
                row[a] = numeric_gold(raw[a])  # Strict JSON null rather than nonstandard NaN.
            reviewer = str(raw.get('profileName') or raw.get('reviewer') or '').strip()
            if reviewer in ('', 'nan', 'None'):
                raise ValueError(f'Missing reviewer in {split}/{i}; reviewer-disjoint folds cannot be inferred.')
            row.update(reviewer=reviewer, profileName=reviewer)
            prepared[split].append(row)
    for split, size, reviewers in [('train', 3320, 332), ('val', 420, 42), ('test', 410, 41)]:
        if len(prepared[split]) != size or len({r['reviewer'] for r in prepared[split]}) != reviewers:
            raise ValueError(f'Benchmark size/reviewer mismatch for {split}. No subsampling is allowed.')
    names = {s: {r['reviewer'] for r in rows} for s, rows in prepared.items()}
    if any(names[a] & names[b] for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]):
        raise ValueError('Reviewer leakage between benchmark splits.')
    return prepared


def sb_prepare(api):
    if (api['NUM_GPUS'] != 2 or not api['QUANT_4BIT'] or api['STUDENT_MODEL'] != 'Qwen/Qwen3-1.7B'
            or api['TRAIN']['batch_size'] != 1 or api['TRAIN']['gradient_accumulation'] != 4
            or api['LABEL_SMOOTHING'] != 0.0):
        raise ValueError('V6.3 requires Qwen3-1.7B NF4, 2 ranks, batch 1, accumulation 4 and ls=0.0.')
    stages = api['STAGES']
    if not stages or len(set(stages)) != len(stages) or any(s not in REQUIRED_STAGES for s in stages):
        raise ValueError(f'STAGES must be a nonempty subset of {REQUIRED_STAGES}.')
    if EXTRACTOR['folds'] != 3 or EXTRACTOR['oof_epochs'] != 2 or EXTRACTOR['full_epochs'] != 3:
        raise ValueError('The extractor protocol is fixed: three OOF folds × two epochs, full three epochs.')
    if (EXTRACTOR['batch_size'], EXTRACTOR['max_new_tokens'], EXTRACTOR['do_sample']) != (8, 224, False):
        raise ValueError('Extractor inference requires batch 8 per replica, 224 new tokens and greedy decoding.')
    if BRIDGE_TRAIN != {'epochs': 3, 'teacher_probability_selected': 0.5}:
        raise ValueError('The Stage 2 protocol is fixed: three epochs and 50% Teacher for selected pairs.')
    if (TRAIN['lora_r'], TRAIN['lora_alpha'], TRAIN['lora_dropout'], TRAIN['gradient_checkpointing'], SEED) != (16, 32, .05, True, 42):
        raise ValueError('V6.3 requires LoRA 16/32/dropout .05, checkpointing and seed 42.')
    rows = sb_load_splits(api)
    api['prepared'] = rows
    teacher = Path(api['TEACHER_FULL_PATH'])
    if not teacher.is_file():
        for filename in ['teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl',
                         'teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl']:
            candidates = sorted(Path('/kaggle/input').rglob(filename))
            if len(candidates) == 1:
                teacher = candidates[0]
                break
    sha = file_hash(teacher)
    ref = api['FIXED_SELECTION']
    if sha not in (ref['teacher_sha256'], ref['gated_teacher_sha256']):
        raise ValueError('Expected the audited original GPT0611 or its historical gated file, not a new Teacher pool.')
    if signature([r['sample_hash'] for r in rows['train']]) != ref['data_hash']:
        raise ValueError('Train order/Gold/reviews differ from the fixed GPT0611 selection manifest.')
    api['TEACHER_FULL_PATH'] = str(teacher)
    supervision = api['import_full_rationales']()
    selected = sorted(ref['selected_high_ids'] + ref['selected_low_ids'])
    if len(set(selected)) != 1660 or ref['selected_low_ids'] or any(
            i not in supervision or supervision[i]['priority'] != 'high' for i in selected):
        raise ValueError('All 1,660 fixed selected High IDs must survive the original importer; no reselection.')
    mentions, k5_audit = infer_gold_k5_review_mentions(rows['train'])
    cleaned, clean_audit = sb_clean_teacher(rows['train'], supervision, set(selected), mentions)
    if sha == ref['gated_teacher_sha256']:
        print(f'WARNING: historical k5gated input; {k5_audit["unknown_cluster_count"]} UNKNOWN reviewer/aspect clusters. '
              'Previously erased quotes are not recoverable; unresolved NONE is now UNCERTAIN.', flush=True)
    reviewers = sorted({r['reviewer'] for r in rows['train']})
    random.Random(SEED).shuffle(reviewers)
    fold_by_reviewer = {name: i % 3 for i, name in enumerate(reviewers)}
    fold_rows, fold_audit = {}, []
    for fold in range(3):
        holdout = [r for r in rows['train'] if fold_by_reviewer[r['reviewer']] == fold]
        training = [r for r in rows['train'] if r['id'] in cleaned and fold_by_reviewer[r['reviewer']] != fold]
        train_reviewers = {r['reviewer'] for r in training}
        if train_reviewers & {r['reviewer'] for r in holdout}:
            raise ValueError('OOF training intersects held-out reviewers.')
        fold_rows[fold] = (training, holdout)
        fold_audit.append({'fold': fold, 'train_selected_ids': [r['id'] for r in training],
                           'heldout_ids': [r['id'] for r in holdout],
                           'train_reviewers': sorted(train_reviewers),
                           'heldout_reviewers': sorted({r['reviewer'] for r in holdout}),
                           'budget': sb_budget(len(training), 2)})
    configuration = {'revision': SELFBRIDGE_REVISION, 'model': STUDENT_MODEL,
                     'requested_model_revision': MODEL_REVISION, 'seed': SEED, 'train': TRAIN,
                     'extractor': EXTRACTOR, 'bridge': BRIDGE_TRAIN, 'metric_loss': METRIC_LOSS,
                     'aspect_weights': ASPECT_AUX_WEIGHTS, 'label_smoothing': LABEL_SMOOTHING,
                     'teacher_sha256': sha, 'selection': selected,
                     'split_hashes': {s: content_hash(v) for s, v in rows.items()},
                     'source_hashes': api['SELFBRIDGE_SOURCE_HASHES'],
                     'fold_by_reviewer': fold_by_reviewer, 'uncertain_policy': 'all_unresolved_absence_v1'}
    key = content_hash(configuration)
    root = Path(OUTPUT_DIR)
    prior = None
    for source in [root] + [Path(p) for p in api['CACHE_INPUT_DIRS']]:
        manifest = source / 'run_manifest.json'
        if manifest.is_file():
            info = json.loads(manifest.read_text())
            if info['training_key'] != key:
                raise ValueError(f'Incompatible run manifest at {manifest}; choose matching caches or a new output root.')
            if prior and prior['resolved_model_revision'] != info['resolved_model_revision']:
                raise ValueError('Cache roots use different pinned base model revisions.')
            prior = info
    if prior:
        revision = prior['resolved_model_revision']
    else:
        from huggingface_hub import HfApi
        revision = HfApi().model_info(STUDENT_MODEL, revision=MODEL_REVISION).sha
    tok = sb_tokenizer(revision)
    sb_code_ids(tok)
    if prior and (prior['tokenizer_sha256'] != sb_tokenizer_hash(tok)
                  or prior['chat_template_hash'] != content_hash(tok.chat_template)):
        raise ValueError('Tokenizer/chat-template identity changed since the cached run; use a new output root.')
    # Preflight every selected extractor target in both orientations before Qwen weights.
    max_lengths = {'extractor_input_plus_target': 0}
    for row in rows['train']:
        if row['id'] in cleaned:
            for swp in (False, True):
                enc = sb_encode(tok, sb_swap_row(row) if swp else row, 'extractor',
                                sb_swap_evidence(cleaned[row['id']]) if swp else cleaned[row['id']])
                max_lengths['extractor_input_plus_target'] = max(max_lengths['extractor_input_plus_target'], len(enc['ids']))
    plan = {'training_key': key, 'resolved_model_revision': revision, 'configuration': configuration,
            'fixed_selected_high_ids': selected, 'folds': fold_audit,
            'stage1_full_budget': sb_budget(1660, 3), 'stage2_bridge_budget': sb_budget(3320, 3),
            'total_real_training_sequences': sum(f['budget']['total_real_sequences'] for f in fold_audit) + 1660 * 3 + 3320 * 3,
            'total_dummy_training_forwards': sum(f['budget']['total_dummy_forward_sequences'] for f in fold_audit),
            'generation_pairs': {'train_oof': 3320, 'val': 420, 'test': 410},
            'stage2_validation_candidates': ['e2.0', 'e2.5', 'e3.0', 'soup'],
            'k5_audit': k5_audit, 'teacher_cleaning_audit': clean_audit, 'token_preflight': max_lengths,
            'tokenizer_sha256': sb_tokenizer_hash(tok),
            'chat_template_hash': content_hash(tok.chat_template),
            'runtime_packages': {name: importlib.metadata.version(name) for name in
                                 ('torch', 'transformers', 'peft', 'bitsandbytes', 'accelerate', 'datasets')},
            'bootstrap': BOOTSTRAP, 'wall_time_measured': False}
    # Provenance is written only after checking existing run identities above.
    root.mkdir(parents=True, exist_ok=True)
    if not (root / 'run_manifest.json').is_file():
        sb_json(root / 'run_manifest.json', plan)
    for split, values in rows.items():
        sb_jsonl(root / 'prepared' / f'{split}.jsonl', values)
    sb_jsonl(root / 'prepared/teacher_clean.jsonl', [{'id': i, 'evidence': e} for i, e in sorted(cleaned.items())])
    sb_json(root / 'fold_manifest.json', fold_audit)
    print('V6.3 PLAN:', json.dumps({'training_key': key[:16], 'stages': stages,
          'oof_selected_per_fold': [len(fold_rows[f][0]) for f in range(3)],
          'real_training_sequences_all_stages': plan['total_real_training_sequences'],
          'unknown_clusters': k5_audit['unknown_cluster_count']}, ensure_ascii=False), flush=True)
    return {'plan': plan, 'rows': rows, 'teacher': cleaned, 'folds': fold_rows, 'tokenizer': tok}


def sb_rank0_decision(callback):
    """Broadcast errors too, so a Rank-0 filesystem failure cannot strand Rank 1."""
    payload = [None]
    if dist.get_rank() == 0:
        try:
            payload[0] = {'value': callback()}
        except Exception as exc:
            payload[0] = {'error': f'{type(exc).__name__}: {exc}'}
    dist.broadcast_object_list(payload, src=0)
    if 'error' in payload[0]:
        raise RuntimeError(payload[0]['error'])
    return payload[0]['value']


def sb_worker_status(job):
    def inspect():
        directory = Path(job['output'])
        completed = sb_task_complete(directory, job['task_key'])
        if completed:
            return {'completed': True}
        started = directory / 'training_started.json'
        if started.is_file() and json.loads(started.read_text())['task_key'] != job['task_key']:
            raise ValueError(f'Incompatible unfinished task: {directory}')
        progress = directory / 'progress.json'
        resume = json.loads(progress.read_text()) if progress.is_file() else None
        if resume and resume['task_key'] != job['task_key']:
            raise ValueError('Unfinished epoch checkpoint belongs to a different task.')
        return {'completed': False, 'resume': resume}
    status = sb_rank0_decision(inspect)
    dist.barrier()  # Status/provenance decisions happen BEFORE the first write.
    if not status['completed']:
        sb_rank0_decision(lambda: sb_json(Path(job['output']) / 'training_started.json',
                                        {'task_key': job['task_key'], 'kind': job['kind']}))
    dist.barrier()
    return status


def sb_load_qlora(revision, rank):
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    lm = AutoModelForCausalLM.from_pretrained(
        STUDENT_MODEL, revision=revision, quantization_config=quant, dtype=torch.float16,
        device_map={'': rank}, attn_implementation='sdpa')
    lm.config.use_cache = False
    lm = prepare_model_for_kbit_training(
        lm, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False})
    lm = get_peft_model(lm, LoraConfig(
        r=TRAIN['lora_r'], lora_alpha=TRAIN['lora_alpha'], lora_dropout=TRAIN['lora_dropout'],
        target_modules=TRAIN['lora_targets'], bias='none', task_type='CAUSAL_LM'))
    # PEFT adapters stay FP32 for unscale_/optimizer stability; the NF4 matmuls use FP16.
    for parameter in lm.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    return lm


def sb_save_adapter(directory, model, tokenizer, metadata):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory, safe_serialization=True)
    tokenizer.save_pretrained(directory)
    sb_json(directory / 'checkpoint_metadata.json', metadata)


def sb_rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state()}


def sb_set_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state(state['cuda'])


def sb_epoch_choices(rows, epoch, stage):
    """Exact 50/50 orientation assignment; independent Bernoulli evidence source."""
    ids = sorted(r['id'] for r in rows)
    orientation = ids.copy()
    random.Random(SEED + 1009 * epoch).shuffle(orientation)
    swapped = set(orientation[:len(orientation) // 2])
    source_rng = random.Random(SEED + 100003 + 997 * epoch)
    teacher = {i for i in ids if source_rng.random() < BRIDGE_TRAIN['teacher_probability_selected']}
    order = ids.copy()
    random.Random(SEED + 200003 + 991 * epoch).shuffle(order)
    return order, swapped, teacher if stage == 'bridge' else set()


def sb_epoch_encoded(tok, rows, epoch, stage, teacher, oof):
    by_id = {row['id']: row for row in rows}
    order, swapped, use_teacher = sb_epoch_choices(rows, epoch, stage)
    encoded, counts = [], Counter()
    for pid in order:
        row = by_id[pid]
        source = 'teacher' if stage == 'extractor' or (pid in teacher and pid in use_teacher) else 'oof_student'
        evidence = teacher[pid] if source == 'teacher' else oof[pid]['evidence']
        if pid in swapped:
            row, evidence = sb_swap_row(row), sb_swap_evidence(evidence)
            counts['swapped'] += 1
        counts[source] += 1
        if stage == 'bridge':
            counts['selected_teacher' if source == 'teacher' else
                   'selected_oof' if pid in teacher else 'nonselected_oof'] += 1
        encoded.append(sb_encode(tok, row, stage, evidence))
    counts['real_sequences'] = len(encoded)
    counts['decision_tokens'] = 4 * len(encoded) if stage == 'bridge' else 0
    return encoded, dict(counts)


def sb_training_worker(job, status):
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device('cuda', rank)
    output = Path(job['output'])
    rows = sb_read_jsonl(job['rows_path'])
    teacher = {r['id']: r['evidence'] for r in sb_read_jsonl(job['teacher_path'])}
    if job['stage'] == 'extractor' and set(teacher) != {r['id'] for r in rows}:
        raise ValueError('An OOF/full extractor may read only its own selected training targets.')
    oof = {r['id']: r for r in sb_read_jsonl(job['oof_path'])} if job.get('oof_path') else {}
    if job['stage'] == 'bridge' and set(oof) != {r['id'] for r in rows}:
        raise ValueError('Stage 2 requires OOF evidence for every Train pair.')
    tok = sb_tokenizer(job['revision'])
    if job['tokenizer_sha256'] != sb_tokenizer_hash(tok):
        raise ValueError('Tokenizer changed since preflight.')
    code_ids = torch.tensor(sb_code_ids(tok), device=device)
    seed_worker(SEED)
    model = sb_load_qlora(job['revision'], rank)
    model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[rank], output_device=rank, broadcast_buffers=False, find_unused_parameters=False)
    core = model.module
    optimizer = torch.optim.AdamW([p for p in core.parameters() if p.requires_grad],
                                  lr=TRAIN['learning_rate'], weight_decay=TRAIN['weight_decay'])
    budget = sb_budget(len(rows), job['epochs'])
    scheduler = make_localization_scheduler(optimizer, localization_schedule(
        budget['total_optimizer_attempts'], TRAIN['warmup_ratio']))
    scaler = make_scaler(True)
    first_epoch, history, successful_updates, skipped_updates = 0, [], 0, 0
    seed_worker(SEED + rank)
    if status['resume']:
        progress = status['resume']
        checkpoint = output / progress['directory']
        if (file_hash(checkpoint / 'train_state.pt') != progress['state_sha256']
                or file_hash(checkpoint / 'adapter_model.safetensors') != progress['adapter_sha256']):
            raise ValueError('Training resume state hash mismatch.')
        from safetensors.torch import load_file
        state = load_file(str(checkpoint / 'adapter_model.safetensors'))
        set_peft_model_state_dict(core, state, adapter_name='default')
        saved = torch.load(checkpoint / 'train_state.pt', map_location='cpu', weights_only=False)
        if saved['task_key'] != job['task_key']:
            raise ValueError('Resume training key mismatch.')
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        scaler.load_state_dict(saved['scaler'])
        first_epoch, history = saved['next_epoch'], saved['history']
        successful_updates, skipped_updates = saved['successful_updates'], saved['skipped_updates']
        sb_set_rng(saved['rng'][rank])
        del saved, state
    snapshots = [job['epochs'] - 1.0, job['epochs'] - 0.5, float(job['epochs'])]
    for epoch in range(first_epoch, job['epochs']):
        encoded, choices = sb_epoch_encoded(tok, rows, epoch, job['stage'], teacher, oof)
        microsteps = math.ceil(len(encoded) / world)
        midpoint = math.ceil(microsteps / (2 * TRAIN['gradient_accumulation'])) * TRAIN['gradient_accumulation']
        midpoint = min(midpoint, microsteps)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        totals = torch.zeros(7, dtype=torch.float64, device=device)
        epoch_start = time.monotonic()
        for index in range(microsteps):
            window_start = (index // TRAIN['gradient_accumulation']) * TRAIN['gradient_accumulation']
            window_end = min(window_start + TRAIN['gradient_accumulation'], microsteps)
            real_window = min(len(encoded), window_end * world) - window_start * world
            global_index = index * world + rank
            is_real = global_index < len(encoded)
            item = encoded[global_index if is_real else 0]
            ids = torch.tensor([item['ids']], device=device)
            positions = torch.tensor(item['positions'], device=device)
            sync = index + 1 == window_end
            with nullcontext() if sync else model.no_sync():
                with torch.autocast('cuda', dtype=torch.float16):
                    # Only response positions/4 decisions materialize the 151k LM head.
                    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                                logits_to_keep=positions - 1)
                if job['stage'] == 'extractor':
                    targets = torch.tensor(item['targets'], device=device)
                    per_token = F.cross_entropy(out.logits[0].float(), targets, reduction='none', label_smoothing=0.0)
                    loss = (per_token * torch.tensor(item['weights'], device=device)).mean()
                    components = {}
                    if is_real:
                        totals[5] += len(item['positions'])
                else:
                    loss, components = sb_metric_loss(out.logits[0].index_select(-1, code_ids),
                                                      torch.tensor(item['classes'], device=device))
                # DDP averages gradients: undo world averaging then normalize by real pairs,
                # including the final partial accumulation window. Dummy forwards have zero loss.
                scaled = loss * (world / real_window if is_real else 0.0)
                scaler.scale(scaled).backward()
            if is_real:
                totals[0] += loss.detach().double()
                totals[1] += 1
                for k, name in enumerate(('presence_bce', 'ordinal_ce', 'same_margin'), 2):
                    totals[k] += components.get(name, 0.0)
            del out, loss, scaled, ids, positions
            if sync:
                scaler.unscale_(optimizer)
                params = [p for p in core.parameters() if p.requires_grad]
                finite = torch.tensor(int(all(p.grad is None or torch.isfinite(p.grad).all() for p in params)), device=device)
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if finite.item():
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    successful_updates += 1
                else:
                    scaler.update(new_scale=max(scaler.get_scale() / 2, 1.0))
                    skipped_updates += 1
                    totals[6] += 1 / world
                optimizer.zero_grad(set_to_none=True)
                if rank == 0 and (index + 1) % (20 * TRAIN['gradient_accumulation']) == 0:
                    print(f'{job["name"]} epoch={epoch + 1} microstep={index + 1}/{microsteps} '
                          f'updates={successful_updates} skipped={skipped_updates}', flush=True)
            stamp = epoch + 1.0 if index + 1 == microsteps else epoch + 0.5 if index + 1 == midpoint else None
            if stamp in snapshots:
                def snapshot():
                    sb_save_adapter(output / 'checkpoints' / f'e{stamp:.1f}', core, tok,
                                    {'task_key': job['task_key'], 'epoch': stamp,
                                     'actual_epoch_fraction': epoch + (index + 1) / microsteps,
                                     'successful_updates': successful_updates,
                                     'model_revision': job['revision'], 'budget': budget})
                sb_rank0_decision(snapshot)
                dist.barrier()
        dist.all_reduce(totals)
        record = {'epoch': epoch + 1, 'mean_loss': totals[0].item() / totals[1].item(),
                  'real_sequences': int(totals[1].item()), 'source_choices': choices,
                  'supervised_evidence_tokens': int(totals[5].item()),
                  'decision_tokens': 4 * len(encoded) if job['stage'] == 'bridge' else 0,
                  'components': {name: totals[i].item() / totals[1].item()
                                 for i, name in enumerate(('presence_bce', 'ordinal_ce', 'same_margin'), 2)},
                  'successful_updates_cumulative': successful_updates, 'skipped_updates_cumulative': skipped_updates,
                  'wall_seconds_rank0': time.monotonic() - epoch_start}
        history.append(record)
        if int(totals[1].item()) != len(rows):
            raise ValueError('Budget audit: real training sequences differ from the stage plan.')
        states = [None] * world
        dist.all_gather_object(states, sb_rng_state())
        def save_epoch():
            # New epoch directory + atomic pointer preserves the previous complete epoch on interruption.
            checkpoint = output / 'resume' / f'e{epoch + 1}'
            sb_save_adapter(checkpoint, core, tok, {'task_key': job['task_key'], 'next_epoch': epoch + 1})
            torch.save({'task_key': job['task_key'], 'next_epoch': epoch + 1, 'history': history,
                        'successful_updates': successful_updates, 'skipped_updates': skipped_updates,
                        'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                        'scaler': scaler.state_dict(), 'rng': states}, checkpoint / 'train_state.pt')
            sb_json(output / 'progress.json', {'task_key': job['task_key'], 'directory': str(checkpoint.relative_to(output)),
                                             'state_sha256': file_hash(checkpoint / 'train_state.pt'),
                                             'adapter_sha256': file_hash(checkpoint / 'adapter_model.safetensors')})
            sb_json(output / 'history.json', history)
            print(job['name'], json.dumps(record), flush=True)
        sb_rank0_decision(save_epoch)
        dist.barrier()
    def finish():
        files = [output / 'history.json']
        for stamp in snapshots:
            checkpoint = output / 'checkpoints' / f'e{stamp:.1f}'
            files.extend(p for p in checkpoint.rglob('*') if p.is_file())
            if not (checkpoint / 'adapter_model.safetensors').is_file():
                raise ValueError(f'Missing planned snapshot at {stamp}.')
        sb_mark_complete(output, job['task_key'], files, kind='training', budget=budget,
                         snapshots=[f'e{s:.1f}' for s in snapshots], successful_updates=successful_updates,
                         skipped_updates=skipped_updates, base_revision=job['revision'])
    sb_rank0_decision(finish)
    dist.barrier()


def sb_worker_main(job_path):
    job = json.loads(Path(job_path).read_text())
    globals().update(job['settings'])
    configure_student_prompts()
    configure_student_metrics()
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    dist.init_process_group('nccl', timeout=timedelta(minutes=60))
    try:
        if dist.get_world_size() != 2:
            raise ValueError('V6.3 requires exactly two GPU ranks.')
        status = sb_worker_status(job)
        if status['completed']:
            return
        seed_worker(SEED + rank)
        if job['kind'] == 'train':
            sb_training_worker(job, status)
        else:
            sb_inference_worker(job)
    finally:
        dist.destroy_process_group()


def sb_load_merged_fp16(job, rank):
    """Sum complete FP32 B@A updates into a fresh original FP16 base, layer by layer."""
    from safetensors.torch import load_file
    specs = job['adapters']
    if not specs or not math.isclose(sum(s['weight'] for s in specs), 1.0):
        raise ValueError('Merged model requires normalized checkpoint weights.')
    states, configs = [], []
    for spec in specs:
        directory = Path(spec['path'])
        if (file_hash(directory / 'adapter_model.safetensors') != spec['sha256']
                or file_hash(directory / 'adapter_config.json') != spec['config_sha256']):
            raise ValueError('Adapter weights differ from the inference cache identity.')
        cfg = json.loads((directory / 'adapter_config.json').read_text())
        if (cfg.get('use_dora') or cfg.get('use_rslora') or cfg.get('fan_in_fan_out')
                or cfg.get('modules_to_save') or cfg.get('rank_pattern') or cfg.get('alpha_pattern')
                or cfg.get('bias', 'none') != 'none' or set(cfg['target_modules']) != set(TRAIN['lora_targets'])):
            raise ValueError('Exact merging supports only the configured seven plain alpha/r LoRA targets.')
        states.append(load_file(str(directory / 'adapter_model.safetensors'), device='cpu'))
        configs.append(cfg)
    lm = AutoModelForCausalLM.from_pretrained(
        STUDENT_MODEL, revision=job['revision'], dtype=torch.float16,
        device_map={'': rank}, attn_implementation='sdpa')
    if getattr(lm, 'is_loaded_in_4bit', False):
        raise ValueError('Exact merged inference must start from the original unquantized FP16 base.')
    pattern = re.compile(r'^(.*?)\.lora_A(?:\.default)?\.weight$')
    names = [name for name in states[0] if pattern.fullmatch(name)]
    if not names or any(set(state) != set(states[0]) for state in states):
        raise ValueError('Incompatible LoRA checkpoint tensor structures.')
    consumed = set()
    with torch.no_grad():
        for a_name in names:
            b_name = a_name.replace('.lora_A', '.lora_B')
            module_name = pattern.fullmatch(a_name)[1]
            prefix = 'base_model.model.'
            if not module_name.startswith(prefix):
                raise ValueError(f'Unexpected PEFT weight path {module_name}.')
            layer = lm.get_submodule(module_name[len(prefix):])
            delta = torch.zeros(layer.weight.shape, dtype=torch.float32, device=layer.weight.device)
            for spec, state, cfg in zip(specs, states, configs):
                a = state[a_name].to(device=layer.weight.device, dtype=torch.float32)
                b = state[b_name].to(device=layer.weight.device, dtype=torch.float32)
                if a.shape[0] != cfg['r'] or b.shape[1] != cfg['r']:
                    raise ValueError('LoRA rank differs from its checkpoint config.')
                delta.addmm_(b, a, beta=1.0,
                             alpha=spec['weight'] * float(cfg['lora_alpha']) / int(cfg['r']))
                del a, b
            layer.weight.add_(delta.to(torch.float16))
            del delta
            consumed.update((a_name, b_name))
    if consumed != set(states[0]):
        raise ValueError('Unmerged adapter tensors exist; refusing an approximate soup.')
    del states
    gc.collect()
    lm.eval()
    lm.config.use_cache = True
    return lm


def sb_generation_rows(lm, tok, rows, job):
    system = sb_systems()[0]
    prompts = [(row, sb_chat(tok, system, sb_pair_text(row))) for row in rows]
    prompts.sort(key=lambda x: len(tok.encode(x[1], add_special_tokens=False)))
    results = []
    device = next(lm.parameters()).device
    for start in range(0, len(prompts), EXTRACTOR['batch_size']):
        batch = prompts[start:start + EXTRACTOR['batch_size']]
        inputs = tok([prompt for row, prompt in batch], add_special_tokens=False, padding=True,
                     truncation=False, return_tensors='pt').to(device)
        if inputs.input_ids.shape[1] > TRAIN['max_input_tokens']:
            raise ValueError('Extractor inference prompt exceeds token budget; reviews are never truncated.')
        with torch.inference_mode():
            generated = lm.generate(**inputs, do_sample=EXTRACTOR['do_sample'], num_beams=1,
                                    max_new_tokens=EXTRACTOR['max_new_tokens'],
                                    pad_token_id=tok.pad_token_id, use_cache=True)
        generated = generated[:, inputs.input_ids.shape[1]:]
        raw_outputs = tok.batch_decode(generated, skip_special_tokens=True)
        for (row, _), raw, tokens in zip(batch, raw_outputs, generated):
            evidence, issues = sb_clean_student(raw, row)
            eos = lm.generation_config.eos_token_id
            eos = {eos} if isinstance(eos, int) else set(eos or [tok.eos_token_id])
            at_cap = len(tokens) >= EXTRACTOR['max_new_tokens'] and not any(int(x) in eos for x in tokens)
            results.append({'id': row['id'], 'sample_hash': row['sample_hash'], 'reviewer': row['reviewer'],
                            'evidence': evidence, 'evidence_swapped': sb_swap_evidence(evidence),
                            'raw_output': raw, 'sanitizer_issues': issues, 'reached_token_cap': at_cap,
                            'producer_fold': job.get('fold'), 'training_task_key': job['training_task_key'],
                            'generation_task_key': job['task_key']})
        print(f'{job["name"]} rank={dist.get_rank()} generated={min(start + len(batch), len(prompts))}/{len(prompts)}',
              flush=True)
        del inputs, generated
    return results


def sb_validate_evidence(path, rows, fold_by_reviewer=None):
    cached = sb_read_jsonl(path)
    by_id = {r['id']: r for r in cached}
    if len(cached) != len(by_id) or set(by_id) != {r['id'] for r in rows}:
        raise ValueError(f'Evidence cache must cover every pair exactly once: {path}')
    for row in rows:
        item = by_id[row['id']]
        if item['sample_hash'] != row['sample_hash'] or item['reviewer'] != row['reviewer']:
            raise ValueError('Evidence cache pair identity mismatch.')
        if fold_by_reviewer is not None and item['producer_fold'] != fold_by_reviewer[row['reviewer']]:
            raise ValueError('OOF evidence was not generated by the reviewer-held-out extractor.')
        evidence = item['evidence']
        if set(evidence) != set(ASPECT_ORDER):
            raise ValueError('Evidence cache has an invalid aspect structure.')
        for a in ASPECT_ORDER:
            if set(evidence[a]) != {'review_1', 'review_2'}:
                raise ValueError('Evidence cache has an invalid side structure.')
            for side in (1, 2):
                value = evidence[a][f'review_{side}']
                cleaned, _ = sb_clean_side(value, row[f'reviewText_{side}'])
                if not isinstance(value, str) or cleaned != value or value.upper() == 'NONE':
                    raise ValueError('Unsanitized or false-NONE evidence cannot enter Bridge.')
        if item['evidence_swapped'] != sb_swap_evidence(evidence):
            raise ValueError('Reverse cache evidence is not a synchronized swap of the forward evidence.')
    return by_id


def sb_symmetric_decisions(lm, tok, row, evidence):
    """Same canonical decision history at every aspect, mapped to each direction."""
    code_ids = sb_code_ids(tok)
    system = sb_systems()[1]
    user12 = sb_bridge_user(row, evidence)
    user21 = sb_bridge_user(sb_swap_row(row), sb_swap_evidence(evidence))
    prefixes = [sb_chat(tok, system, user12), sb_chat(tok, system, user21)]
    histories, classes, all_logits = ['', ''], [], []
    device = next(lm.parameters()).device
    for aspect_index in range(4):
        inputs = tok([prefix + history for prefix, history in zip(prefixes, histories)],
                     add_special_tokens=False, padding=True, truncation=False, return_tensors='pt').to(device)
        if inputs.input_ids.shape[1] > TRAIN['max_input_tokens'] + 16:
            raise ValueError('Bridge inference prompt exceeds its token budget; no truncation.')
        # Recompute the short common prefix at each step to avoid directional KV/cache ambiguity.
        positions = inputs.attention_mask.long().cumsum(-1) - 1
        positions.masked_fill_(inputs.attention_mask == 0, 0)
        with torch.inference_mode():
            output = lm(**inputs, position_ids=positions, use_cache=False, logits_to_keep=1)
        raw = output.logits[:, -1, code_ids].float()
        averaged = 0.5 * (raw[0] + raw[1, list(SWAP_CLASS)])
        chosen = int(averaged.argmax())
        classes.append(chosen)
        all_logits.append(averaged.cpu().tolist())
        separator = '\n' if aspect_index < 3 else ''
        histories[0] += CLASS_CODES[chosen] + separator
        histories[1] += CLASS_CODES[SWAP_CLASS[chosen]] + separator
        del inputs, output
    prediction = ' '.join(f'{a}={SEMANTIC_CLASSES[c]}' for a, c in zip(ASPECT_ORDER, classes))
    return prediction, all_logits


def sb_inference_worker(job):
    rank, world = dist.get_rank(), dist.get_world_size()
    output = Path(job['output'])
    tok = sb_tokenizer(job['revision'])
    if job['tokenizer_sha256'] != sb_tokenizer_hash(tok):
        raise ValueError('Inference tokenizer differs from training/preflight.')
    lm = sb_load_merged_fp16(job, rank)
    all_files, summaries = [], []
    for source in job['sources']:
        rows = sb_read_jsonl(source['rows_path'])
        if job['kind'] == 'generate':
            allowed = {'id', 'sample_hash', 'reviewer', 'reviewText_1', 'reviewText_2'}
            if any(set(row) != allowed for row in rows):
                raise ValueError('Extractor generation must receive only review views, without Gold or Teacher fields.')
            values = sb_generation_rows(lm, tok, rows[rank::world], job)
            basename = source['name'] + '_student_evidence'
        else:
            cache = sb_validate_evidence(source['evidence_path'], rows)
            values = []
            for index, row in enumerate(rows[rank::world]):
                prediction, raw_logits = sb_symmetric_decisions(lm, tok, row, cache[row['id']]['evidence'])
                values.append({'id': row['id'], 'sample_hash': row['sample_hash'], 'reviewer': row['reviewer'],
                               'gold': row['gold'], 'prediction': prediction, 'logits': raw_logits,
                               'decoding': 'step_synchronized_raw_logit_avg_symmetric_tta'})
                if index % 25 == 0:
                    print(f'{job["name"]} rank={rank} evaluated={index + 1}', flush=True)
            basename = source['name']
        shard = output / f'{basename}.rank{rank}.jsonl'
        sb_jsonl(shard, values)
        dist.barrier()
        def merge():
            merged = [record for r in range(world) for record in sb_read_jsonl(output / f'{basename}.rank{r}.jsonl')]
            merged.sort(key=lambda r: r['id'])
            if len(merged) != len(rows) or [r['id'] for r in merged] != sorted(r['id'] for r in rows):
                raise ValueError('Missing/duplicate inference rows after rank merge.')
            if job['kind'] == 'generate':
                target = output / f'{basename}.jsonl'
                sb_jsonl(target, merged)
                sb_validate_evidence(target, rows)
                summary = {'split': source['name'], 'pairs': len(merged),
                           'uncertain_fields': sum(v == 'UNCERTAIN' for r in merged for a in ASPECT_ORDER
                                                   for v in r['evidence'][a].values()),
                           'token_cap_pairs': sum(r['reached_token_cap'] for r in merged)}
                sb_json(output / f'{basename}_audit.json', summary)
                return [str(target), str(output / f'{basename}_audit.json')], summary
            target = output / f'{basename}_predictions.jsonl'
            sb_jsonl(target, merged)
            by_id = {r['id']: r for r in merged}
            metric = score_predictions(rows, [by_id[r['id']]['prediction'] for r in rows])
            sb_json(output / f'{basename}_metrics.json', metric)
            print(job['name'], source['name'], 'Macro-Class F1:', metric['f1_macro_class'], flush=True)
            return [str(target), str(output / f'{basename}_metrics.json')], metric
        files, summary = sb_rank0_decision(merge)
        all_files.extend(files)
        summaries.append(summary)
        dist.barrier()
    def finish():
        sb_json(output / 'inference_manifest.json', {k: job[k] for k in
                ('task_key', 'training_task_key', 'kind', 'revision', 'adapters', 'protocol')})
        sb_mark_complete(output, job['task_key'], all_files + [str(output / 'inference_manifest.json')],
                         kind=job['kind'], summaries=summaries, base_revision=job['revision'])
    sb_rank0_decision(finish)
    dist.barrier()


def sb_worker_settings(api):
    names = ('STUDENT_MODEL', 'MODEL_REVISION', 'NUM_GPUS', 'QUANT_4BIT', 'SEED', 'TRAIN',
             'EXTRACTOR', 'BRIDGE_TRAIN', 'METRIC_LOSS', 'ASPECT_AUX_WEIGHTS', 'LABEL_SMOOTHING',
             'ACTIVE_LABEL_FORMAT', 'TEACHER_CONDITION', 'TEACHER_SUPERVISION', 'TEACHER_DATA_VERSION',
             'MAX_EVIDENCE_WORDS', 'HIGH_PRIORITY_MAX_EVIDENCE_WORDS', 'MAX_REVIEW_CHARS')
    return {name: api[name] for name in names}


def sb_write_worker(api):
    roles = ('settings', 'setup', 'prompts', 'data', 'metrics', 'teacher', 'source_spans', 'encoding', 'selfbridge')
    captured = api['WORKER_CELLS']
    if any(role not in captured for role in roles):
        raise ValueError('Run every cell from Settings to capture the standalone worker.')
    script = Path(OUTPUT_DIR) / 'selfbridge_worker.py'
    source = '\n\n'.join(captured[role] for role in roles)
    source += "\nif __name__ == '__main__':\n    sb_worker_main(sys.argv[1])\n"
    compile(source, str(script), 'exec')
    script.write_text(source)
    return script


def sb_run_job(api, state, job, relative, allow_run):
    directory, completed = sb_cached_task(api, relative, job['task_key'])
    if completed:
        if completed.get('base_revision') != state['plan']['resolved_model_revision']:
            raise ValueError('Completed task uses a different pinned base revision.')
        print('REUSE:', job['name'], directory, flush=True)
        return directory, completed
    if not allow_run:
        raise FileNotFoundError(f'{job["name"]} is missing. Include its stage in STAGES or attach its complete output root.')
    directory = Path(OUTPUT_DIR) / relative
    # Import an unfinished complete-epoch state from a previous attached output root.
    if not directory.exists():
        for source_root in api['CACHE_INPUT_DIRS']:
            source = Path(source_root) / relative
            pointer = source / 'progress.json'
            if pointer.is_file():
                progress = json.loads(pointer.read_text())
                if progress['task_key'] != job['task_key']:
                    raise ValueError('Attached unfinished training task has a different key.')
                shutil.copytree(source, directory)
                break
    directory.mkdir(parents=True, exist_ok=True)
    job.update(output=str(directory), revision=state['plan']['resolved_model_revision'],
               tokenizer_sha256=state['plan']['tokenizer_sha256'], settings=sb_worker_settings(api))
    job_path = Path(OUTPUT_DIR) / 'jobs' / (job['name'] + '.json')
    sb_json(job_path, job)
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
               str(state['worker']), str(job_path)]
    env = dict(os.environ, PYTHONHASHSEED=str(SEED), TOKENIZERS_PARALLELISM='false',
               CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='2')
    started = time.monotonic()
    with (directory / 'worker.log').open('a', encoding='utf-8') as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1, env=env)
        try:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end='', flush=True)
            code = process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    if code:
        raise RuntimeError(f'{job["name"]} failed with exit {code}; see {directory / "worker.log"}. '
                           'Rerun resumes from the last complete epoch.')
    completed = sb_task_complete(directory, job['task_key'])
    if not completed:
        raise RuntimeError(f'{job["name"]} exited without a complete artifact.')
    sb_json(directory / 'phase_runtime.json', {'wall_seconds': time.monotonic() - started,
                                             'training_key': state['plan']['training_key'], 'task_key': job['task_key']})
    return directory, completed


def sb_train_task(api, state, name, rows, stage, epochs, allow_run, oof_path=None):
    relative = 'training/' + name
    spec = {'run': state['plan']['training_key'], 'name': name, 'stage': stage, 'epochs': epochs,
            'training_ids': [r['id'] for r in rows], 'oof_sha256': file_hash(oof_path) if oof_path else None}
    key = content_hash(spec)
    rows_path = Path(OUTPUT_DIR) / 'prepared' / (name + '.jsonl')
    sb_jsonl(rows_path, rows)
    teacher_path = Path(OUTPUT_DIR) / 'prepared' / (name + '_teacher.jsonl')
    train_ids = {r['id'] for r in rows}
    sb_jsonl(teacher_path, [{'id': i, 'evidence': e} for i, e in sorted(state['teacher'].items()) if i in train_ids])
    job = {'name': name, 'kind': 'train', 'task_key': key, 'stage': stage, 'epochs': epochs,
           'rows_path': str(rows_path), 'teacher_path': str(teacher_path),
           'oof_path': str(oof_path) if oof_path else None}
    directory, completed = sb_run_job(api, state, job, relative, allow_run)
    if name == 'stage2_bridge' and directory.resolve() != (Path(OUTPUT_DIR) / relative).resolve():
        # Keep the final train checkpoints portable even when training was reused from an input mount.
        local = Path(OUTPUT_DIR) / relative
        for relative_file in completed['files']:
            target = local / relative_file
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(directory / relative_file, target)
        sb_json(local / 'completed.json', completed)
        directory = local
    return {'directory': directory, 'completed': completed, 'task_key': key, 'epochs': epochs}


def sb_adapter_specs(training, candidate):
    stamps = [f'e{training["epochs"] - 1:.1f}', f'e{training["epochs"] - .5:.1f}', f'e{training["epochs"]:.1f}']
    selected = stamps if candidate == 'soup' else [candidate]
    if any(stamp not in training['completed']['snapshots'] for stamp in selected):
        raise ValueError('Candidate snapshot was not captured by this training task.')
    result = []
    for stamp in selected:
        directory = training['directory'] / 'checkpoints' / stamp
        result.append({'path': str(directory), 'sha256': file_hash(directory / 'adapter_model.safetensors'),
                       'config_sha256': file_hash(directory / 'adapter_config.json'),
                       'weight': 1 / len(selected), 'epoch': stamp})
    return result


def sb_infer_task(api, state, name, training, candidate, sources, relative, kind, allow_run, fold=None):
    adapters = sb_adapter_specs(training, candidate)
    source_keys = [{k: v for k, v in source.items() if not k.endswith('_path')} | {
        'review_rows_hash': content_hash(sb_read_jsonl(source['rows_path'])),
        'evidence_sha256': file_hash(source['evidence_path']) if source.get('evidence_path') else None}
        for source in sources]
    protocol = {'merge': 'original_fp16_base_plus_mean_fp32_BA_updates',
                'generation': EXTRACTOR if kind == 'generate' else None,
                'decoding': 'greedy' if kind == 'generate' else 'step_synchronized_raw_logit_avg_symmetric_tta',
                'fold': fold}
    key = content_hash({'run': state['plan']['training_key'], 'training': training['task_key'],
                        'adapters': [{k: v for k, v in s.items() if k != 'path'} for s in adapters],
                        'sources': source_keys, 'protocol': protocol})
    job = {'name': name, 'kind': kind, 'task_key': key, 'training_task_key': training['task_key'],
           'adapters': adapters, 'sources': sources, 'fold': fold, 'protocol': protocol}
    directory, completed = sb_run_job(api, state, job, relative, allow_run)
    return directory, completed, key


def sb_publish_cache(source, filename, metadata):
    target = Path(OUTPUT_DIR) / filename
    if Path(source).resolve() != target.resolve():
        temporary = target.with_name(target.name + '.tmp')
        shutil.copyfile(source, temporary)
        temporary.replace(target)
    sb_json(target.with_suffix('.meta.json'), metadata | {'sha256': file_hash(target)})
    return target


def sb_find_published_cache(api, state, filename, rows, oof=False):
    for root in [Path(OUTPUT_DIR)] + [Path(p) for p in api['CACHE_INPUT_DIRS']]:
        path = root / filename
        sidecar = path.with_suffix('.meta.json')
        if not path.is_file() or not sidecar.is_file():
            continue
        meta = json.loads(sidecar.read_text())
        if meta['training_key'] != state['plan']['training_key'] or meta['sha256'] != file_hash(path):
            raise ValueError(f'Incompatible or corrupt published evidence cache at {path}.')
        if meta['pair_count'] != len(rows) or meta['teacher_used_at_generation']:
            raise ValueError('Evidence cache has incompatible coverage/generation provenance.')
        folds = state['plan']['configuration']['fold_by_reviewer'] if oof else None
        sb_validate_evidence(path, rows, folds)
        if oof:
            proofs = meta['folds']
            if len(proofs) != 3 or {proof['fold'] for proof in proofs} != {0, 1, 2}:
                raise ValueError('OOF cache requires all three fold provenance records.')
            for proof in proofs:
                training, heldout = state['folds'][proof['fold']]
                expected_train = {r['reviewer'] for r in training}
                expected_heldout = {r['reviewer'] for r in heldout}
                if (set(proof['train_reviewers']) != expected_train
                        or set(proof['heldout_reviewers']) != expected_heldout
                        or expected_train & expected_heldout):
                    raise ValueError('Published OOF cache does not prove reviewer-disjoint generation.')
            fold_keys = {proof['fold']: proof['training_task_key'] for proof in proofs}
            generation_keys = {proof['fold']: proof['generation_task_key'] for proof in proofs}
            if any(record['training_task_key'] != fold_keys[record['producer_fold']]
                   or record['generation_task_key'] != generation_keys[record['producer_fold']]
                   for record in sb_read_jsonl(path)):
                raise ValueError('OOF rows disagree with their extractor provenance.')
        elif any(record['generation_task_key'] != meta['generation_task_key']
                 or record['training_task_key'] != meta['training_task_key'] for record in sb_read_jsonl(path)):
            raise ValueError('Full-extractor rows disagree with their cache provenance.')
        print('REUSE EVIDENCE CACHE:', path, flush=True)
        return sb_publish_cache(path, filename, meta)
    return None


def sb_oof_stage(api, state, allow_run):
    published = sb_find_published_cache(api, state, 'train_oof_student_evidence.jsonl', state['rows']['train'], oof=True)
    if published:
        return published
    generated, dependencies = [], []
    for fold in range(3):
        train_rows, holdout = state['folds'][fold]
        training = sb_train_task(api, state, f'stage1_oof_fold{fold}', train_rows, 'extractor', 2, allow_run)
        views_path = Path(OUTPUT_DIR) / 'prepared' / f'oof_fold{fold}_reviews_only.jsonl'
        sb_jsonl(views_path, [sb_review_view(r) for r in holdout])
        directory, completed, key = sb_infer_task(
            api, state, f'stage1_oof_fold{fold}_generate', training, 'e2.0',
            [{'name': 'heldout', 'rows_path': str(views_path)}], f'cache/oof_fold{fold}', 'generate', allow_run, fold)
        values = sb_read_jsonl(directory / 'heldout_student_evidence.jsonl')
        if any(v['producer_fold'] != fold or v['training_task_key'] != training['task_key'] for v in values):
            raise ValueError('OOF fold provenance mismatch.')
        generated.extend(values)
        dependencies.append({'fold': fold, 'training_task_key': training['task_key'], 'generation_task_key': key,
                             'heldout_pair_count': len(holdout),
                             'train_reviewers': sorted({r['reviewer'] for r in train_rows}),
                             'heldout_reviewers': sorted({r['reviewer'] for r in holdout})})
    generated.sort(key=lambda r: r['id'])
    metadata = {'training_key': state['plan']['training_key'], 'folds': dependencies,
                'pair_count': len(generated), 'orientation': 'forward_plus_synchronously_swapped_evidence',
                'teacher_used_at_generation': False}
    path = Path(OUTPUT_DIR) / 'train_oof_student_evidence.jsonl'
    sb_jsonl(path, generated)
    sb_validate_evidence(path, state['rows']['train'], state['plan']['configuration']['fold_by_reviewer'])
    sb_json(path.with_suffix('.meta.json'), metadata | {'sha256': file_hash(path)})
    return path


def sb_full_stage(api, state, allow_run):
    published = {s: sb_find_published_cache(api, state, f'{s}_student_evidence.jsonl', state['rows'][s])
                 for s in ('val', 'test')}
    if all(published.values()):
        return published
    selected = set(state['teacher'])
    training = sb_train_task(api, state, 'stage1_full',
                             [r for r in state['rows']['train'] if r['id'] in selected],
                             'extractor', 3, allow_run)
    sources = []
    for split in ('val', 'test'):
        path = Path(OUTPUT_DIR) / 'prepared' / f'{split}_reviews_only.jsonl'
        sb_jsonl(path, [sb_review_view(r) for r in state['rows'][split]])
        sources.append({'name': split, 'rows_path': str(path)})
    directory, completed, key = sb_infer_task(api, state, 'stage1_full_generate', training, 'soup', sources,
                                            'cache/stage1_full', 'generate', allow_run)
    caches = {}
    for split in ('val', 'test'):
        source = directory / f'{split}_student_evidence.jsonl'
        sb_validate_evidence(source, state['rows'][split])
        caches[split] = sb_publish_cache(source, source.name,
            {'training_key': state['plan']['training_key'], 'generation_task_key': key,
             'training_task_key': training['task_key'], 'split': split,
             'pair_count': len(state['rows'][split]), 'extractor': 'exact_merged_fp16_soup_e2.0_e2.5_e3.0',
             'teacher_used_at_generation': False})
    return caches


def sb_bridge_preflight(state, oof_path, caches):
    oof = sb_validate_evidence(oof_path, state['rows']['train'], state['plan']['configuration']['fold_by_reviewer'])
    tok = state['tokenizer']
    maximum = 0
    for row in state['rows']['train']:
        sources = [oof[row['id']]['evidence']]
        if row['id'] in state['teacher']:
            sources.append(state['teacher'][row['id']])
        for evidence in sources:
            for swap in (False, True):
                enc = sb_encode(tok, sb_swap_row(row) if swap else row, 'bridge',
                                sb_swap_evidence(evidence) if swap else evidence)
                maximum = max(maximum, len(enc['ids']))
    # Fake semantic targets enumerate all four code tokens; held-out Gold is not needed for preflight.
    for split, path in caches.items():
        cache = sb_validate_evidence(path, state['rows'][split])
        for row in state['rows'][split]:
            view = sb_review_view(row) | {'gold': 'appearance=R1 aroma=R2 palate=SAME taste=MISSING'}
            for swap in (False, True):
                enc = sb_encode(tok, sb_swap_row(view) if swap else view, 'bridge',
                                sb_swap_evidence(cache[row['id']]['evidence']) if swap else cache[row['id']]['evidence'])
                maximum = max(maximum, len(enc['ids']))
    sb_json(Path(OUTPUT_DIR) / 'stage2_preflight.json', {'evidence_train_pairs': len(oof),
            'teacher_selected_pairs': len(state['teacher']), 'max_bridge_sequence_tokens': maximum,
            'decision_tokens_per_sequence': 4, 'truncation': False})


def sb_bootstrap(rows, predictions, baseline):
    """Reviewer-clustered paired bootstrap with the unchanged 3-class FP/FN rules."""
    names = sorted({r['reviewer'] for r in rows})
    if len(names) != 42:
        raise ValueError('Validation bootstrap requires all 42 benchmark reviewers.')
    indices = {name: i for i, name in enumerate(names)}
    def cluster_counts(values):
        counts = np.zeros((len(names), 3, 3), dtype=np.float64)  # class × TP/FP/FN
        for row, text in zip(rows, values):
            gold, pred = parse_labels(row['gold']), parse_labels(text)
            c = counts[indices[row['reviewer']]]
            for a in ASPECT_ORDER:
                for i, cls in enumerate((1, -1, 0)):
                    c[i, 0] += gold[a] == cls and pred[a] == cls
                    c[i, 1] += gold[a] != cls and pred[a] == cls
                    c[i, 2] += gold[a] == cls and pred[a] != cls
        return counts
    current, reference = cluster_counts(predictions), cluster_counts(baseline)
    rng = np.random.default_rng(BOOTSTRAP['seed'])
    draws = rng.integers(0, len(names), size=(BOOTSTRAP['replicates'], len(names)))
    def f1(counts):
        summed = counts[draws].sum(axis=1)
        tp, fp, fn = summed[..., 0], summed[..., 1], summed[..., 2]
        denominator = 2 * tp + fp + fn
        return np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator > 0).mean(axis=-1)
    deltas = f1(current) - f1(reference)
    return {'replicates': BOOTSTRAP['replicates'], 'reviewers': len(names), 'seed': BOOTSTRAP['seed'],
            'observed_delta': score_predictions(rows, predictions)['f1_macro_class'] - score_predictions(rows, baseline)['f1_macro_class'],
            'paired_delta_mean': float(deltas.mean()), 'paired_delta_ci95': np.quantile(deltas, [0.025, 0.975]).tolist(),
            'probability_delta_positive': float(np.mean(deltas > 0)),
            'selection_bias_adjusted': False, 'interval': 'paired_percentile_exploratory'}


def sb_bridge_stage(api, state, oof_path, caches):
    sb_bridge_preflight(state, oof_path, caches)
    training = sb_train_task(api, state, 'stage2_bridge', state['rows']['train'], 'bridge', 3, True, oof_path)
    candidates, prediction_lists, directories = [], {}, {}
    for candidate in ('e2.0', 'e2.5', 'e3.0', 'soup'):
        sources = [{'name': 'val', 'rows_path': str(Path(OUTPUT_DIR) / 'prepared/val.jsonl'),
                    'evidence_path': str(caches['val'])}]
        directory, completed, key = sb_infer_task(
            api, state, 'stage2_' + candidate + '_val', training, candidate, sources,
            f'evaluation/{candidate}/val', 'evaluate', True)
        metric = json.loads((directory / 'val_metrics.json').read_text())
        saved = {r['id']: r for r in sb_read_jsonl(directory / 'val_predictions.jsonl')}
        prediction_lists[candidate] = [saved[r['id']]['prediction'] for r in state['rows']['val']]
        directories[candidate] = directory
        candidates.append({'candidate': candidate, 'validation_macro_class_f1': metric['f1_macro_class'],
                           'evaluation_task_key': key, 'metrics': metric})
    selected = max(candidates, key=lambda c: (c['validation_macro_class_f1'], c['candidate'] == 'soup'))
    comparisons = {c['candidate']: sb_bootstrap(state['rows']['val'], prediction_lists[c['candidate']],
                                               prediction_lists['e3.0']) for c in candidates}
    selection = {'training_key': state['plan']['training_key'], 'training_task_key': training['task_key'],
                 'selected_candidate': selected['candidate'], 'selection_metric': 'validation_macro_class_f1',
                 'validation_macro_class_f1': selected['validation_macro_class_f1'],
                 'candidates': candidates, 'bootstrap_vs_e3.0': comparisons,
                 'resolved_model_revision': state['plan']['resolved_model_revision'],
                 'adapters': sb_adapter_specs(training, selected['candidate']),
                 'inference': 'original_fp16_base_plus_exact_weight_deltas_and_step_synchronized_tta'}
    sb_json(Path(OUTPUT_DIR) / 'stage2_selection.json', selection)
    # A portable recipe uses relative checkpoint paths; full FP16 weights are reconstructed exactly.
    recipe = {k: v for k, v in selection.items() if k not in ('candidates', 'bootstrap_vs_e3.0')}
    recipe['adapters'] = [{**spec, 'path': str(Path(spec['path']).relative_to(Path(OUTPUT_DIR)))}
                          for spec in selection['adapters']]
    recipe.update(model=STUDENT_MODEL, semantic_classes=SEMANTIC_CLASSES, verbalizers=CLASS_CODES,
                  aspect_order=ASPECT_ORDER, extractor_cache='stage1_full', evidence_contract='UNCERTAIN_review_only_v1')
    sb_json(Path(OUTPUT_DIR) / 'selected_model_recipe.json', recipe)
    for c in candidates:
        print('VAL CANDIDATE:', c['candidate'], 'Macro-Class F1:', c['validation_macro_class_f1'],
              'paired bootstrap vs e3.0:', json.dumps(comparisons[c['candidate']]), flush=True)
    best = directories[selected['candidate']]
    for name in ('val_metrics.json', 'val_predictions.jsonl'):
        shutil.copyfile(best / name, Path(OUTPUT_DIR) / name)
    test_metric = None
    if api['RUN_TEST']:
        directory, _, _ = sb_infer_task(
            api, state, 'stage2_selected_test', training, selected['candidate'],
            [{'name': 'test', 'rows_path': str(Path(OUTPUT_DIR) / 'prepared/test.jsonl'),
              'evidence_path': str(caches['test'])}], 'evaluation/selected_test', 'evaluate', True)
        for name in ('test_metrics.json', 'test_predictions.jsonl'):
            shutil.copyfile(directory / name, Path(OUTPUT_DIR) / name)
        test_metric = json.loads((directory / 'test_metrics.json').read_text())
    history = {'training_key': state['plan']['training_key'],
               'stage2_training': json.loads((training['directory'] / 'history.json').read_text()),
               'validation_candidates': candidates, 'selected_candidate': selected['candidate'],
               'test': test_metric}
    sb_json(Path(OUTPUT_DIR) / 'history.json', history)
    sb_json(Path(OUTPUT_DIR) / 'metrics.json', {'validation': selected['metrics'], 'test': test_metric,
            'selected_candidate': selected['candidate'], 'training_key': state['plan']['training_key']})
    return selection


def launch_selfbridge(api):
    # Hash the actual captured code, so edits made in notebook cells cannot reuse stale artifacts.
    roles = ('setup', 'prompts', 'data', 'metrics', 'teacher', 'source_spans', 'encoding', 'selfbridge')
    if any(role not in api['WORKER_CELLS'] for role in roles):
        raise ValueError('Run all notebook cells from Settings.')
    api['SELFBRIDGE_SOURCE_HASHES'] = {
        role: hashlib.sha256(api['WORKER_CELLS'][role].encode()).hexdigest() for role in roles}
    state = sb_prepare(api)
    if api['PREPARE_ONLY']:
        return state['plan']
    if torch.cuda.device_count() != 2:
        raise RuntimeError('Select Kaggle GPU T4 ×2 before launching training/inference.')
    state['worker'] = sb_write_worker(api)
    oof, full = None, None
    if 'stage1_oof' in api['STAGES'] or 'stage2_bridge' in api['STAGES']:
        oof = sb_oof_stage(api, state, 'stage1_oof' in api['STAGES'])
    if 'stage1_full' in api['STAGES'] or 'stage2_bridge' in api['STAGES']:
        full = sb_full_stage(api, state, 'stage1_full' in api['STAGES'])
    if 'stage2_bridge' in api['STAGES']:
        sb_bridge_stage(api, state, oof, full)
    sb_json(Path(OUTPUT_DIR) / 'requested_stages_completed.json',
            {'training_key': state['plan']['training_key'], 'stages': api['STAGES'], 'run_test': api['RUN_TEST']})
    print('Completed requested V6.3 stages:', api['STAGES'], '| outputs:', OUTPUT_DIR, flush=True)
    return state['plan']
