"""Evidence pooling / privileged-reader feature distillation for SUDO.

Embedded verbatim in standalone Kaggle notebooks. No model/data loading at import.
The notebook supplies the unchanged SUDO data adapter, importer and evaluator.
"""
import contextlib
import ast
import copy
import gc
import hashlib
import itertools
import json
import math
import os
import inspect
import random
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CLASS_NAMES = ['R1', 'R2', 'SAME', 'MISSING']
ASPECT_ORDER = ['appearance', 'aroma', 'palate', 'taste']
CLASS_TO_NUMERIC = [1, -1, 0, None]
RUNTIME_REVISION = 'evidence-classifier-audit-v2'
ARTIFACT_SCHEMA = 'evidence-classifier-v2'


def source_nodes(source):
    result = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            result[node.name] = ast.dump(node, include_attributes=False)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    result[target.id] = ast.dump(node, include_attributes=False)
    return result


def source_provenance(runtime_source=None, adapter_source=None, require_adapter=False):
    """Hash executed worker/notebook source, never a precomputed literal digest.

    AST hashing ignores comments/line numbers. A standalone worker's __file__
    contains both adapters and runtime; IPython uses the captured executed cell.
    Explicit strings also support mutation tests without editing working files.
    """
    if runtime_source is None:
        file = Path(globals().get('__file__', ''))
        if file.is_file():
            runtime_source = file.read_text()
        else:
            runtime_source = globals().get('WORKER_CELLS', {}).get('runtime')
        if not runtime_source:
            raise ValueError('Executed source unavailable; cannot establish cache provenance.')
    nodes = source_nodes(runtime_source)
    adapters = source_nodes(adapter_source) if adapter_source is not None else nodes
    if require_adapter and not {'make_row','validated_supervision','score_predictions'} <= adapters.keys():
        raise ValueError('Missing actual adapter/evaluator source in this worker.')
    groups = {
        'data': ['prepare_data','digest','file_sha','infer_gold_k5_review_mentions','apply_gold_k5_gating_track_b'],
        'input': ['evidence_text','render_input','review_token_mask','encode_pair','encoded_cache','PairCollator','model_inputs'],
        'alignment': ['nfkd_mapped','normalized_chars','word_spans','locate_chunk',
                      'align_evidence','mask_runs','random_span_mask'],
        'model': ['JointClassifier','load_classifier','compute_dtype','model_execution_settings','autocast_context'],
        'pool_head': ['EvidencePoolHead'],
        'nullsink_pool_head': ['NullSinkEvidencePoolHead'],
        'nullsink_raokupper_pool_head': ['NullSinkRaoKupperPoolHead','log1mexp'],
        'query_head': ['QueryHead'],
        'ordinal_query_head': ['OrdinalQueryHead','log1mexp'],
        'raokupper_query_head': ['RaoKupperBTDQueryHead','log1mexp'],
        'gold_loss': ['gold_ce','pair_losses','loss_vectors'],
        'guide_loss': ['guide_values'],
        'nullsink_guide_loss': ['nullsink_guide_values'],
        'ordinal_loss': ['coral_ordinal_loss'],
        'raokupper_loss': ['coral_ordinal_loss','side_presence_bce_loss'],
        'swap_and_soup': ['swap_train_row_track_b','swap_supervision_track_b',
                          'snapshot_trainable_weights','apply_weight_soup'],
        'feature_loss': ['feature_values'],
        'training': ['train_classifier','epoch_slots','accumulation_windows','backward_pair_sum',
                     'seeded','save_classifier','training_key_config','resolve_checkpoint_policy',
                     'train_settings_key','objective_configuration'],
        'features': ['cache_reader_features','feature_metadata','validate_feature_cache','kd_validity',
                     'checkpoint_digest','verify_reader_checkpoint'],
    }
    constants = ['CLASS_NAMES','ASPECT_ORDER','CLASS_TO_NUMERIC','ARTIFACT_SCHEMA']
    out = {'schema': ARTIFACT_SCHEMA}
    for group, names in groups.items():
        missing = [name for name in names if name not in nodes]
        if missing:
            raise ValueError(f'Missing executed source definitions for {group}: {missing}')
        out[group] = digest({name:nodes[name] for name in names+constants})
    metric_names = {'configure_student_metrics','parse_labels','prf','score_predictions',
                    'CLASSES','SEM_TO_NUM','SEM_RE','NUM_RE'}
    reporting_names = {'show_result','result_html','save_result_tables','metric_tables',
                       'class_count_table','runtime_table','notebook_reporting','write_json'}
    # Only adapter definitions, not settings, paths or the embedded selection values.
    adapter_names = set(globals().get('ADAPTER_SOURCE_NAMES', []))
    if not adapter_names:
        adapter_names = {name for name in adapters if name in metric_names or name in {
            'make_row','numeric_gold','gold_line','render_label','shorten_review','signature',
            'validated_supervision','teacher_priority','normalize_grounding_text'}}
    out['adapter'] = digest({name:adapters[name] for name in sorted(adapter_names-reporting_names-metric_names)
                             if name in adapters})
    out['evaluator'] = digest({'metrics':{name:adapters[name] for name in sorted(metric_names) if name in adapters},
                               'evaluation_forward':nodes['evaluate_classifier'],
                               'error_audit':nodes['classifier_error_audit'],
                               'prediction_serialization':nodes['prediction_line']})
    return out


def source_dependencies(cfg, purpose):
    h = cfg.get('source_hashes') or source_provenance()
    keys = ['schema','data','input','adapter']
    pooling = cfg['family'] in ('pooling', 'pooling_nullsink', 'pooling_nullsink_raokupper')
    if purpose == 'preprocessing':
        if pooling: keys += ['alignment']
        if cfg['family'] in ('query_raokupper', 'pooling_nullsink_raokupper'): keys += ['swap_and_soup']
    else:
        head_key = ('nullsink_raokupper_pool_head' if cfg['family']=='pooling_nullsink_raokupper' else
                    'nullsink_pool_head' if cfg['family']=='pooling_nullsink' else
                    'pool_head' if cfg['family']=='pooling' else
                    'raokupper_query_head' if cfg['family']=='query_raokupper' else
                    'ordinal_query_head' if cfg['family']=='query_ordinal' else 'query_head')
        keys += ['model', head_key]
        if purpose == 'features':
            keys += ['features']
            if cfg['family']=='query_raokupper': keys += ['swap_and_soup']
        else:
            keys += ['gold_loss','training','evaluator']
            if cfg['family']=='pooling_nullsink_raokupper':
                keys += ['alignment','guide_loss','nullsink_guide_loss','ordinal_loss','swap_and_soup']
            elif cfg['family']=='pooling_nullsink': keys += ['alignment','guide_loss','nullsink_guide_loss']
            elif cfg['family']=='pooling': keys += ['alignment','guide_loss']
            else:
                if cfg['family']=='query_ordinal': keys += ['ordinal_loss']
                elif cfg['family']=='query_raokupper': keys += ['raokupper_loss','swap_and_soup']
                if cfg['stage']=='student': keys += ['feature_loss']
    return {key:h[key] for key in keys}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     default=str).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dump_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str))
    temporary.replace(path)


def dump_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')


def seeded(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def nfkd_mapped(text):
    """Canonical decomposition/order, retaining provenance even across composition."""
    output, group = [], []
    def flush():
        if group:
            if unicodedata.combining(group[0][0]) == 0:
                output.append(group[0]); output.extend(sorted(group[1:],key=lambda x:unicodedata.combining(x[0])))
            else:
                output.extend(sorted(group,key=lambda x:unicodedata.combining(x[0])))
            group.clear()
    for i,char in enumerate(text):
        for unit in unicodedata.normalize('NFKD',char):
            if unicodedata.combining(unit)==0:flush()
            group.append((unit,(i,i+1)))
    flush()
    return output


def normalized_chars(text):
    """Exactly whole-string NFKC then casefold, with original [start,end) spans."""
    normalized = unicodedata.normalize('NFKC', text)
    source, target = nfkd_mapped(text), nfkd_mapped(normalized)
    if [x[0] for x in source] != [x[0] for x in target]:
        raise ValueError('Unicode normalization could not be mapped exactly.')
    spans = [[len(text),0] for _ in normalized]
    for (_,original),(_,destination) in zip(source,target):
        j=destination[0]
        spans[j][0]=min(spans[j][0],original[0]);spans[j][1]=max(spans[j][1],original[1])
    chars, mapping = [], []
    for char,span in zip(normalized,spans):
        for part in char.casefold():
            chars.append(' ' if unicodedata.category(part).startswith('P') else part)
            mapping.append(tuple(span))
    return ''.join(chars),mapping


def word_spans(text):
    normalized, mapping = normalized_chars(text)
    return [(m.group(), min(p[0] for p in mapping[m.start():m.end()]),
             max(p[1] for p in mapping[m.start():m.end()]))
            for m in re.finditer(r'\S+', normalized)]


def locate_chunk(source, chunk):
    """Strict normalized contiguous word match; repeated matches are ambiguous."""
    words = word_spans(source)
    target = [w for w, _, _ in word_spans(chunk)]
    if not target:
        return None, 'empty_chunk'
    matches = [(words[i][1], words[i+len(target)-1][2])
               for i in range(len(words)-len(target)+1)
               if [w for w, _, _ in words[i:i+len(target)]] == target]
    if len(matches) != 1:
        return None, 'ambiguous_chunk' if matches else 'noncontiguous_or_absent_chunk'
    return matches[0], None


def evidence_text(supervision):
    return '\n'.join(f'{a}: Review 1: {"[unquoted]" if supervision[a]["review_1"] == "NONE" else supervision[a]["review_1"]} | '
                     f'Review 2: {"[unquoted]" if supervision[a]["review_2"] == "NONE" else supervision[a]["review_2"]}'
                     for a in ASPECT_ORDER)


def render_input(tokenizer, row, system, reader=False, supervision=None):
    """Gold/audit metadata never enter the model input. Positions from final chat."""
    user, regions = '', []
    for side in (1, 2):
        user += f'Review {side}:\n'
        start = len(user)
        user += str(row[f'reviewText_{side}'])
        regions.append((start, len(user)))
        user += '\n\n'
    if reader:
        user += 'Teacher evidence:\n'
        user += evidence_text(supervision) if supervision is not None else 'UNAVAILABLE'
        user += '\n\n'
    query_chars = []
    for aspect in ASPECT_ORDER:
        user += aspect + ': '
        query_chars.append(len(user))
        user += '?\n'
    prompt = tokenizer.apply_chat_template(
        [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
        tokenize=False, add_generation_prompt=False, enable_thinking=False)
    if prompt.count(user) != 1:
        raise ValueError('Cannot uniquely locate the user content in the chat template.')
    shift = prompt.index(user)
    return prompt, [(a+shift, b+shift) for a, b in regions], [p+shift for p in query_chars]


def review_token_mask(offsets, regions):
    length=len(offsets)
    review_mask = np.zeros((2, length), dtype=bool)
    for side, (start, end) in enumerate(regions):
        review_mask[side] = [b > a and start <= a and b <= end for a, b in offsets]
        if not review_mask[side].any():
            raise ValueError(f'Review {side+1} has no tokens inside its review region.')
    return review_mask


def align_evidence(offsets, regions, reviews, supervision, selected):
    """Per-side all-or-nothing alignment; never change or reconstruct source data."""
    length = len(offsets)
    review_mask = review_token_mask(offsets,regions)
    mask = np.zeros((4, 2, length), dtype=bool)
    valid = np.zeros((4, 2), dtype=bool)
    statuses, chunk_lengths = [], []
    for aspect_i, aspect in enumerate(ASPECT_ORDER):
        aspect_status, aspect_chunks = [], []
        for side in range(2):
            status, lengths = 'not_selected', []
            if selected and supervision is None:
                status = 'teacher_unavailable'
            elif selected:
                value = supervision[aspect][f'review_{side+1}']
                if value == 'NONE':
                    status = 'none'
                else:
                    status = 'aligned'
                    combined = np.zeros(length, dtype=bool)
                    for chunk in re.split(r'\s*;\s*', value):
                        position, error = locate_chunk(reviews[side], chunk)
                        if error:
                            status = error
                            break
                        start, end = (p + regions[side][0] for p in position)
                        indices = [i for i, (a, b) in enumerate(offsets)
                                   if review_mask[side, i] and a < end and b > start]
                        # Explicitly require coverage through the end of the source span.
                        if not indices or offsets[indices[0]][0] > start or offsets[indices[-1]][1] < end:
                            status = 'truncated_or_uncovered_chunk'
                            break
                        combined[indices] = True
                        lengths.append(len(indices))
                    if status == 'aligned':
                        mask[aspect_i, side] = combined
                        valid[aspect_i, side] = combined.any()
            aspect_status.append(status)
            aspect_chunks.append(lengths if status == 'aligned' else [])
        statuses.append(aspect_status)
        chunk_lengths.append(aspect_chunks)
    assert not (mask & ~review_mask[None, :, :]).any()
    return review_mask, mask, valid, statuses, chunk_lengths


def mask_runs(mask):
    indices = np.flatnonzero(mask).tolist()
    runs = []
    for index in indices:
        if not runs or index != runs[-1][-1]+1:
            runs.append([index])
        else:
            runs[-1].append(index)
    return [len(run) for run in runs]


def random_span_mask(review_mask, evidence_mask, valid, seed, pair_id):
    """Same union-token counts and contiguous run sizes, within the same review."""
    result = np.zeros_like(evidence_mask)
    for a in range(4):
        for s in range(2):
            if not valid[a, s]:
                continue
            indices = np.flatnonzero(review_mask[s]).tolist()
            sizes = mask_runs(evidence_mask[a, s])
            n, k = sum(sizes), len(sizes)
            rng = random.Random(int(digest([seed, pair_id, a, s])[:16], 16))
            # Random non-overlapping placements; keep separating gaps when feasible.
            mandatory_gap = 1 if len(indices)-n >= k-1 else 0
            free = len(indices)-n-mandatory_gap*(k-1)
            if free < 0:
                raise ValueError('Evidence token count exceeds review token count.')
            # Uniform weak composition using stars-and-bars separators.
            bars = sorted(rng.sample(range(free+k), k))
            boundaries = [-1] + bars + [free+k]
            gaps = [boundaries[j+1]-boundaries[j]-1 for j in range(k+1)]
            cursor = gaps[0]
            for j, size in enumerate(sizes):
                result[a, s, indices[cursor:cursor+size]] = True
                cursor += size + gaps[j+1] + (mandatory_gap if j+1 < k else 0)
            assert result[a, s].sum() == evidence_mask[a, s].sum()
    assert not (result & ~review_mask[None, :, :]).any()
    return result


def infer_gold_k5_review_mentions(rows):
    """Infer review-level aspect mention m_{i,a} in {True, False} from Gold K5 reviewer cliques.

    Uses ONLY the 3,320 Gold train pairs (zero external sentence labels or ratings).
    Explains 13,261/13,264 (99.98%) pair-aspect slots via P(MISSING_{ij,a}) = 1 - m_{i,a}*m_{j,a}.
    """
    by_prof = defaultdict(list)
    for r in rows:
        prof = str(r.get('reviewer') or r.get('profileName') or f"__row_{r.get('id', 0)}")
        by_prof[prof].append(r)

    mention_map = {}
    total_pairs = 0
    total_fit_errors = 0
    mention_counts = {a: {'mentioned': 0, 'unmentioned': 0} for a in ASPECT_ORDER}

    for prof, group in sorted(by_prof.items()):
        revs = sorted({str(r['reviewText_1']) for r in group} | {str(r['reviewText_2']) for r in group})
        r_to_idx = {txt: idx for idx, txt in enumerate(revs)}
        n = len(revs)
        for aspect in ASPECT_ORDER:
            pair_miss = {}
            for r in group:
                i = r_to_idx[str(r['reviewText_1'])]
                j = r_to_idx[str(r['reviewText_2'])]
                if i == j:
                    continue
                pair_miss[(min(i, j), max(i, j))] = (r['gold_labels'][aspect] == 'MISSING')
            pairs = sorted(pair_miss.keys())
            total_pairs += len(pairs)
            if n <= 10 and pairs:
                best_u = min(
                    (set(u) for k in range(n + 1) for u in itertools.combinations(range(n), k)),
                    key=lambda u: (
                        sum(pair_miss[(i, j)] != ((i in u) or (j in u)) for i, j in pairs),
                        len(u),
                    ),
                )
                total_fit_errors += sum(pair_miss[(i, j)] != ((i in best_u) or (j in best_u)) for i, j in pairs)
            else:
                best_u = {
                    idx for idx in range(n)
                    if all(pair_miss.get((min(idx, j), max(idx, j)), True) for j in range(n) if j != idx)
                }
            for txt, idx in r_to_idx.items():
                is_m = idx not in best_u
                mention_map[(prof, txt, aspect)] = is_m
                mention_counts[aspect]['mentioned' if is_m else 'unmentioned'] += 1

    audit = {
        'total_pair_aspect_slots': total_pairs,
        'graph_fit_error_slots': total_fit_errors,
        'graph_fit_accuracy': round(1.0 - total_fit_errors / max(total_pairs, 1), 6),
        'review_mention_counts_by_aspect': mention_counts,
        'review_mention_rates_by_aspect': {
            a: round(
                mention_counts[a]['mentioned']
                / max(mention_counts[a]['mentioned'] + mention_counts[a]['unmentioned'], 1),
                4,
            )
            for a in ASPECT_ORDER
        },
    }
    return mention_map, audit


def apply_gold_k5_gating_track_b(full_train_rows, active_rows, supervision):
    """Side-Level Gold-K5 Mention Gating for Track B (Step 2.0).

    1. Attaches exact per-review Gold K5 mention booleans `row['gold_k5_mentions']` ([4, 2]).
    2. Replaces hallucinated Teacher quotes on truly unmentioned review sides (m_{i,a}=False)
       with 'NONE' (cleans 490 hallucinated spans in K=1660, 277 in palate).
    3. Records audit statistics including false-NONE Teacher omissions on mentioned sides
       (653 in K=1660, masked out of `none_valid` in `encode_pair`).
    """
    mention_map, k5_graph_audit = infer_gold_k5_review_mentions(full_train_rows)
    gated_sup = {}
    stats = {
        'selected_gated_hallucinations': 0,
        'selected_masked_false_none': 0,
        'selected_masked_false_none_active_pair': 0,
        'selected_masked_false_none_missing_pair': 0,
        'by_aspect': {a: {'gated_hallucinations': 0, 'masked_false_none': 0} for a in ASPECT_ORDER},
    }
    by_id = {r['id']: r for r in active_rows}
    for row in active_rows:
        prof = str(row.get('reviewer') or row.get('profileName') or f"__row_{row['id']}")
        row['gold_k5_mentions'] = [
            [bool(mention_map.get((prof, str(row[f'reviewText_{s}']), a), True)) for s in (1, 2)]
            for a in ASPECT_ORDER
        ]
    for pid, sup in supervision.items():
        row = by_id[pid]
        k5_m = row['gold_k5_mentions']
        new_sup = copy.deepcopy(sup)
        for a_i, aspect in enumerate(ASPECT_ORDER):
            pair_miss = (row['gold_labels'][aspect] == 'MISSING')
            for s_i, side in enumerate((1, 2)):
                is_m = k5_m[a_i][s_i]
                ev_str = str(new_sup[aspect][f'review_{side}']).strip()
                if not is_m and ev_str.upper() != 'NONE':
                    new_sup[aspect][f'review_{side}'] = 'NONE'
                    stats['selected_gated_hallucinations'] += 1
                    stats['by_aspect'][aspect]['gated_hallucinations'] += 1
                elif is_m and ev_str.upper() == 'NONE':
                    stats['selected_masked_false_none'] += 1
                    stats['by_aspect'][aspect]['masked_false_none'] += 1
                    if pair_miss:
                        stats['selected_masked_false_none_missing_pair'] += 1
                    else:
                        stats['selected_masked_false_none_active_pair'] += 1
        gated_sup[pid] = new_sup
    return gated_sup, {'enabled': True, 'k5_graph': k5_graph_audit, 'gating': stats}


def swap_train_row_track_b(row):
    """Synchronously swap Review 1 <-> Review 2, flip R1 <-> R2 gold labels, and swap gold_k5_mentions."""
    swp = dict(row)
    swp['reviewText_1'], swp['reviewText_2'] = row['reviewText_2'], row['reviewText_1']
    if 'beerId_1' in row and 'beerId_2' in row:
        swp['beerId_1'], swp['beerId_2'] = row['beerId_2'], row['beerId_1']
    flip_label = {'R1': 'R2', 'R2': 'R1', 'SAME': 'SAME', 'MISSING': 'MISSING'}
    gold_labels = {}
    for a in ASPECT_ORDER:
        orig_lbl = row['gold_labels'][a]
        new_lbl = flip_label[orig_lbl]
        gold_labels[a] = new_lbl
        num_val = CLASS_TO_NUMERIC[CLASS_NAMES.index(new_lbl)]
        swp[a] = num_val
    swp['gold_labels'] = gold_labels
    swp['gold'] = ' '.join(f'{a}={gold_labels[a]}' for a in ASPECT_ORDER)
    swp['sample_hash'] = f"{row['sample_hash']}_swp"
    if row.get('gold_k5_mentions') is not None:
        swp['gold_k5_mentions'] = [[m[1], m[0]] for m in row['gold_k5_mentions']]
    return swp


def swap_supervision_track_b(supervision):
    """Synchronously swap review_1 <-> review_2 inside Teacher evidence supervision."""
    if not supervision:
        return {}
    out = {}
    for pid, sup in supervision.items():
        if sup is None:
            out[pid] = None
            continue
        out[pid] = {
            a: {'review_1': sup[a]['review_2'], 'review_2': sup[a]['review_1']}
            for a in ASPECT_ORDER
        }
    return out


def snapshot_trainable_weights(model):
    """Capture CPU FP32 copy of all trainable LoRA + head parameters for Intra-run Model Soup."""
    core = unwrapped(model)
    return {
        name: param.detach().cpu().float().clone()
        for name, param in core.named_parameters()
        if param.requires_grad
    }


def apply_weight_soup(model, snapshots):
    """Load exact uniform average of trainable snapshots into model (DDP-synchronized)."""
    if not snapshots:
        raise ValueError('Cannot build model soup from empty snapshot list.')
    core = unwrapped(model)
    k = float(len(snapshots))
    with torch.no_grad():
        for name, param in core.named_parameters():
            if not param.requires_grad or name not in snapshots[0]:
                continue
            avg = torch.zeros_like(snapshots[0][name], dtype=torch.float32)
            for snap in snapshots:
                avg.add_(snap[name])
            avg.div_(k)
            param.data.copy_(avg.to(device=param.device, dtype=param.dtype))
            if torch.distributed.is_initialized():
                torch.distributed.broadcast(param.data, src=0)


def encode_pair(tokenizer, row, system, max_length, supervision=None, selected=False,
                reader=False, family='pooling'):
    prompt, regions, query_chars = render_input(tokenizer, row, system, reader, supervision)
    out = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True,
                    truncation=False)
    offsets = out.pop('offset_mapping')
    if len(out['input_ids']) > max_length:
        raise ValueError(f'ID {row["id"]}: {len(out["input_ids"])} input tokens > {max_length}; '
                         'no truncation. Increase MAX_INPUT_TOKENS explicitly.')
    query_positions = []
    for char in query_chars:
        matches = [i for i, (a, b) in enumerate(offsets) if a <= char < b]
        if len(matches) != 1:
            raise ValueError('Query token is missing or ambiguous after tokenization.')
        query_positions.append(matches[0])
    encoded={'id': int(row['id']), 'sample_hash': row['sample_hash'],
            'input_ids': out['input_ids'], 'query_positions': query_positions,
            'labels': [CLASS_NAMES.index(row['gold_labels'][a]) for a in ASPECT_ORDER],
            'selected': selected, 'prompt': prompt,
            'input_kind':'reader_evidence' if reader and supervision else 'reader_unavailable' if reader else 'reviews_only',
            'input_evidence_hash':digest(supervision) if reader and supervision else None,
            'none_pattern':[('not_selected' if not selected else 'unavailable' if supervision is None else
                'both_none' if all(supervision[a][f'review_{s}']=='NONE' for s in (1,2)) else
                'one_none' if any(supervision[a][f'review_{s}']=='NONE' for s in (1,2)) else 'both_evidence')
                for a in ASPECT_ORDER]}
    if family in ('pooling', 'pooling_nullsink', 'pooling_nullsink_raokupper'):
        review_mask,ev_mask,ev_valid,statuses,chunks=align_evidence(offsets,regions,
            [str(row[f'reviewText_{s}']) for s in (1,2)],supervision,selected)
        if family in ('pooling_nullsink', 'pooling_nullsink_raokupper'):
            k5_m = row.get('gold_k5_mentions')
            if k5_m is not None:
                for a_i in range(4):
                    for s_i in range(2):
                        if k5_m[a_i][s_i] and statuses[a_i][s_i] == 'none':
                            statuses[a_i][s_i] = 'false_none_masked_by_gold_k5'
            none_valid = np.array([[statuses[a][s] == 'none' for s in range(2)] for a in range(4)], dtype=bool)
            if (ev_valid & none_valid).any():
                raise AssertionError('Positive evidence_valid and none_valid masks must be disjoint.')
            encoded['none_valid'] = none_valid
        encoded.update(review_mask=review_mask,evidence_mask=ev_mask,evidence_valid=ev_valid,
                       alignment_status=statuses,chunk_token_counts=chunks)
    else:
        review_token_mask(offsets,regions)  # CPU preflight only; no masks cached/copied for V9.
        if family == 'query_raokupper' and row.get('gold_k5_mentions') is not None:
            encoded['gold_k5_mentions'] = [[int(m[0]), int(m[1])] for m in row['gold_k5_mentions']]
    return encoded


class PairCollator:
    def __init__(self, pad_token_id, padding_side='right', training=True, family='pooling'):
        self.pad_token_id = pad_token_id
        self.padding_side = padding_side
        self.training = training
        self.family = family
        self.is_pooling = family in ('pooling', 'pooling_nullsink', 'pooling_nullsink_raokupper')

    def __call__(self, examples):
        max_length, batch = max(len(x['input_ids']) for x in examples), len(examples)
        out = {'input_ids': torch.full((batch, max_length), self.pad_token_id, dtype=torch.long),
               'attention_mask': torch.zeros((batch, max_length), dtype=torch.long),
               'query_positions': torch.zeros((batch, 4), dtype=torch.long),
               'labels': torch.tensor([x['labels'] for x in examples]),
               'pair_weight': torch.tensor([0. if x.get('dummy') else 1. for x in examples])}
        if self.is_pooling:
            out['review_mask']=torch.zeros((batch,2,max_length),dtype=torch.bool)
        if self.training and self.is_pooling:
            out.update(evidence_mask=torch.zeros((batch, 4, 2, max_length), dtype=torch.bool),
                       evidence_valid=torch.tensor(np.stack([x['evidence_valid'] for x in examples])))
            if self.family in ('pooling_nullsink', 'pooling_nullsink_raokupper'):
                out['none_valid'] = torch.tensor(np.stack([x['none_valid'] for x in examples]))
        if self.training and self.family == 'query_raokupper' and all('gold_k5_mentions' in x for x in examples):
            out['gold_k5_mentions'] = torch.tensor([x['gold_k5_mentions'] for x in examples], dtype=torch.float32)
        for i, ex in enumerate(examples):
            length = len(ex['input_ids'])
            start = max_length-length if self.padding_side == 'left' else 0
            dest = slice(start, start+length)
            out['input_ids'][i, dest] = torch.tensor(ex['input_ids'])
            out['attention_mask'][i, dest] = 1
            if self.is_pooling:
                if not np.asarray(ex['review_mask']).any(-1).all():raise ValueError('Empty review region.')
                out['review_mask'][i, :, dest] = torch.as_tensor(ex['review_mask'])
            if len(ex['query_positions'])!=4 or not all(0<=p<length for p in ex['query_positions']):
                raise ValueError('Query positions outside non-padding input.')
            out['query_positions'][i] = torch.tensor(ex['query_positions']) + start
            if self.training and self.is_pooling:
                out['evidence_mask'][i, :, :, dest] = torch.as_tensor(ex['evidence_mask'])
        if not self.training:
            assert not any(key in out for key in ('evidence_mask', 'evidence_valid', 'none_valid', 'z_teacher', 'gold_k5_mentions'))
        return out


class EvidencePoolHead(nn.Module):
    def __init__(self, hidden_size, dim=128):
        super().__init__()
        self.projection = nn.Linear(hidden_size, dim)
        self.key_projection = nn.Linear(hidden_size, dim)
        self.query_projection = nn.Linear(hidden_size, dim)
        self.queries = nn.Parameter(torch.randn(4, dim) / math.sqrt(dim))
        self.side_embeddings = nn.Parameter(torch.zeros(2, dim))
        self.pool_norm = nn.LayerNorm(dim)
        self.pair_projection = nn.Sequential(nn.Linear(6*dim, dim), nn.GELU(), nn.LayerNorm(dim))
        self.classifier = nn.Linear(dim, 4)
        self.verbalizer = nn.Linear(hidden_size, 4, bias=False)
        nn.init.normal_(self.verbalizer.weight, std=1.0 / math.sqrt(hidden_size))

    def forward(self, hidden, attention_mask, review_mask, query_positions=None):
        # Fixed data invariants are checked by encoding/collation on CPU.
        hidden_f = hidden.float()
        tokens = self.projection(hidden_f)
        keys = self.key_projection(hidden_f)
        batch_idx = torch.arange(len(tokens), device=tokens.device)
        if query_positions is not None:
            query_hidden = hidden_f[batch_idx[:, None], query_positions]
        else:
            # Last actual token, correct for both left and right padding.
            end = torch.arange(tokens.shape[1], device=tokens.device)[None].masked_fill(~attention_mask.bool(), -1).max(1).values
            query_hidden = hidden_f[batch_idx, end][:, None].expand(-1, 4, -1)
        g = self.query_projection(query_hidden)
        q = self.queries[None].expand(len(tokens), -1, -1) + g
        q_side = q[:, :, None, :] + self.side_embeddings[None, None, :, :]
        allowed = review_mask[:, None] & attention_mask[:, None, None].bool()
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            scores = torch.einsum('btd,basd->bast', keys.float(), q_side.float()) / math.sqrt(tokens.shape[-1])
            weights = torch.softmax(scores.masked_fill(~allowed, -torch.inf), dim=-1)
        pooled = torch.einsum('bast,btd->basd', weights.to(tokens.dtype), tokens)
        u1, u2 = self.pool_norm(pooled[:, :, 0]), self.pool_norm(pooled[:, :, 1])
        z = self.pair_projection(torch.cat((u1, u2, u1-u2, u1*u2, g, q), -1))
        cls_logits = self.classifier(z)
        verb_logits = self.verbalizer(query_hidden)
        return {'logits': cls_logits + verb_logits, 'classifier_logits': cls_logits,
                'verbalizer_logits': verb_logits, 'z': z, 'token_weights': weights}


def log1mexp(x):
    """Numerically stable log(1 - exp(x)) for x < 0."""
    x = x.clamp(max=-1e-6)
    return torch.where(
        x < -math.log(2.0),
        torch.log1p(-torch.exp(x)),
        torch.log((-torch.expm1(x)).clamp_min(1e-12)),
    )


class NullSinkEvidencePoolHead(nn.Module):
    """V8.1: Null-Sink Attention Pooling + Conjunctive Unary Presence Factorization.

    Extends EvidencePoolHead with a length-calibrated learnable null-sink slot per
    (aspect, side) (Gu et al., ICLR 2025; Wang, 2026; Fesser et al., 2026;
    Clark & Gardner, ACL 2018):
      - alpha_{a,s,t}, alpha_{a,s,∅} = softmax([k_t^T q_{a,s}/sqrt(d), null_score])
      - p_a(r_s) = 1 - alpha_{a,s,∅} = sum_{t in R_s} alpha_{a,s,t}
      - P_cls(active | r1, r2) = p_a(r_1) * p_a(r_2)
      - P_cls(MISSING | r1, r2) = 1 - p_a(r_1) * p_a(r_2)
    """
    def __init__(self, hidden_size, dim=128):
        super().__init__()
        self.projection = nn.Linear(hidden_size, dim)
        self.key_projection = nn.Linear(hidden_size, dim)
        self.query_projection = nn.Linear(hidden_size, dim)
        self.queries = nn.Parameter(torch.randn(4, dim) / math.sqrt(dim))
        self.side_embeddings = nn.Parameter(torch.zeros(2, dim))
        self.null_keys = nn.Parameter(torch.zeros(4, 2, dim))
        self.null_bias = nn.Parameter(torch.zeros(4, 2))
        self.pool_norm = nn.LayerNorm(dim)
        self.pair_projection = nn.Sequential(nn.Linear(6 * dim, dim), nn.GELU(), nn.LayerNorm(dim))
        self.active_classifier = nn.Linear(dim, 3)
        self.verbalizer = nn.Linear(hidden_size, 4, bias=False)
        nn.init.normal_(self.verbalizer.weight, std=1.0 / math.sqrt(hidden_size))

    def forward(self, hidden, attention_mask, review_mask, query_positions=None):
        hidden_f = hidden.float()
        tokens = self.projection(hidden_f)
        keys = self.key_projection(hidden_f)
        batch_idx = torch.arange(len(tokens), device=tokens.device)
        if query_positions is not None:
            query_hidden = hidden_f[batch_idx[:, None], query_positions]
        else:
            end = torch.arange(tokens.shape[1], device=tokens.device)[None].masked_fill(
                ~attention_mask.bool(), -1).max(1).values
            query_hidden = hidden_f[batch_idx, end][:, None].expand(-1, 4, -1)
        g = self.query_projection(query_hidden)
        q = self.queries[None].expand(len(tokens), -1, -1) + g
        q_side = q[:, :, None, :] + self.side_embeddings[None, None, :, :]
        allowed = review_mask[:, None] & attention_mask[:, None, None].bool()
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            dim = tokens.shape[-1]
            scores = torch.einsum('btd,basd->bast', keys.float(), q_side.float()) / math.sqrt(dim)
            scores_masked = scores.masked_fill(~allowed, -torch.inf)
            review_len = allowed.sum(-1).float().clamp_min(1.0)
            null_score = (
                (self.null_keys[None].float() * q_side.float()).sum(-1) / math.sqrt(dim)
                + torch.log(review_len)
                + self.null_bias[None].float()
            )
            tok_lse = torch.logsumexp(scores_masked, dim=-1)
            delta = tok_lse - null_score
            log_present = F.logsigmoid(delta)
            log_null = F.logsigmoid(-delta)
            present_prob = torch.sigmoid(delta)
            null_mass = torch.sigmoid(-delta)
            cond_weights = F.softmax(scores_masked, dim=-1)
            token_weights = cond_weights * present_prob.unsqueeze(-1)
        pooled_cond = torch.einsum('bast,btd->basd', cond_weights.to(tokens.dtype), tokens)
        u1 = self.pool_norm(pooled_cond[:, :, 0]) * present_prob[:, :, 0:1].to(tokens.dtype)
        u2 = self.pool_norm(pooled_cond[:, :, 1]) * present_prob[:, :, 1:2].to(tokens.dtype)
        z = self.pair_projection(torch.cat((u1, u2, u1 - u2, u1 * u2, g, q), -1))
        active_logits = self.active_classifier(z)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            log_p_active_cond = F.log_softmax(active_logits.float(), dim=-1)
            log_p_comp = log_present[:, :, 0] + log_present[:, :, 1]
            log_p_miss = torch.logaddexp(log_null[:, :, 0], log_present[:, :, 0] + log_null[:, :, 1])
            cls_logits = torch.cat((log_p_active_cond + log_p_comp.unsqueeze(-1),
                                    log_p_miss.unsqueeze(-1)), dim=-1)
        verb_logits = self.verbalizer(query_hidden)
        return {'logits': cls_logits + verb_logits, 'classifier_logits': cls_logits,
                'verbalizer_logits': verb_logits, 'z': z, 'token_weights': token_weights,
                'null_mass': null_mass, 'log_present': log_present, 'log_null': log_null}


class NullSinkRaoKupperPoolHead(nn.Module):
    """V8.2: Null-Sink Attention Pooling + Rao-Kupper BTD Active Preference (R2 < SAME < R1).

    Combines V8.1's length-calibrated Null-Sink conjunctive unary presence factorization
    (P(active) = p1 * p2, P(MISSING) = 1 - p1 * p2) with V9.2's Rao-Kupper tie-width
    ordinal preference model (initial half-gap 1.15 per aspect + bounded pair-adaptive
    tie_delta residual, trained with fast scalar param group lr=1e-2, wd=0).
    """
    def __init__(self, hidden_size, dim=128, init_half_gap=1.15, tie_alpha=0.35):
        super().__init__()
        self.projection = nn.Linear(hidden_size, dim)
        self.key_projection = nn.Linear(hidden_size, dim)
        self.query_projection = nn.Linear(hidden_size, dim)
        self.queries = nn.Parameter(torch.randn(4, dim) / math.sqrt(dim))
        self.side_embeddings = nn.Parameter(torch.zeros(2, dim))
        self.null_keys = nn.Parameter(torch.zeros(4, 2, dim))
        self.null_bias = nn.Parameter(torch.zeros(4, 2))
        self.pool_norm = nn.LayerNorm(dim)
        self.pair_projection = nn.Sequential(nn.Linear(6 * dim, dim), nn.GELU(), nn.LayerNorm(dim))
        self.score = nn.Linear(dim, 1, bias=False)
        self.center = nn.Parameter(torch.zeros(4))
        hg_raw = math.log(math.expm1(max(float(init_half_gap), 1e-3)))
        self.half_gap_raw = nn.Parameter(torch.full((4,), hg_raw))
        self.tie_delta = nn.Linear(dim, 1, bias=False)
        nn.init.zeros_(self.tie_delta.weight)
        self.tie_alpha = float(tie_alpha)
        self.verbalizer = nn.Linear(hidden_size, 4, bias=False)
        nn.init.normal_(self.verbalizer.weight, std=1.0 / math.sqrt(hidden_size))

    def forward(self, hidden, attention_mask, review_mask, query_positions=None):
        hidden_f = hidden.float()
        tokens = self.projection(hidden_f)
        keys = self.key_projection(hidden_f)
        batch_idx = torch.arange(len(tokens), device=tokens.device)
        if query_positions is not None:
            query_hidden = hidden_f[batch_idx[:, None], query_positions]
        else:
            end = torch.arange(tokens.shape[1], device=tokens.device)[None].masked_fill(
                ~attention_mask.bool(), -1).max(1).values
            query_hidden = hidden_f[batch_idx, end][:, None].expand(-1, 4, -1)
        g = self.query_projection(query_hidden)
        q = self.queries[None].expand(len(tokens), -1, -1) + g
        q_side = q[:, :, None, :] + self.side_embeddings[None, None, :, :]
        allowed = review_mask[:, None] & attention_mask[:, None, None].bool()
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            dim = tokens.shape[-1]
            scores = torch.einsum('btd,basd->bast', keys.float(), q_side.float()) / math.sqrt(dim)
            scores_masked = scores.masked_fill(~allowed, -torch.inf)
            review_len = allowed.sum(-1).float().clamp_min(1.0)
            null_score = (
                (self.null_keys[None].float() * q_side.float()).sum(-1) / math.sqrt(dim)
                + torch.log(review_len)
                + self.null_bias[None].float()
            )
            tok_lse = torch.logsumexp(scores_masked, dim=-1)
            delta = tok_lse - null_score
            log_present = F.logsigmoid(delta)
            log_null = F.logsigmoid(-delta)
            present_prob = torch.sigmoid(delta)
            null_mass = torch.sigmoid(-delta)
            cond_weights = F.softmax(scores_masked, dim=-1)
            token_weights = cond_weights * present_prob.unsqueeze(-1)
        pooled_cond = torch.einsum('bast,btd->basd', cond_weights.to(tokens.dtype), tokens)
        u1 = self.pool_norm(pooled_cond[:, :, 0]) * present_prob[:, :, 0:1].to(tokens.dtype)
        u2 = self.pool_norm(pooled_cond[:, :, 1]) * present_prob[:, :, 1:2].to(tokens.dtype)
        z = self.pair_projection(torch.cat((u1, u2, u1 - u2, u1 * u2, g, q), -1))
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            z_f = z.float()
            s = self.score(z_f).squeeze(-1)
            base_hg = F.softplus(self.half_gap_raw)[None].clamp_min(1e-4)
            delta_hg = self.tie_alpha * torch.tanh(self.tie_delta(z_f).squeeze(-1))
            half_gap = (base_hg + delta_hg).clamp_min(0.15)
            b1 = self.center[None] + half_gap
            b2 = self.center[None] - half_gap
            a1 = s + b1
            a2 = s + b2
            coral_logits = torch.stack((a1, a2), dim=-1)
            log_p_r1_act = F.logsigmoid(a2)
            log_p_r2_act = F.logsigmoid(-a1)
            log_p_same_act = F.logsigmoid(a1) + F.logsigmoid(-a2) + log1mexp(-(2.0 * half_gap))
            log_p_comp = log_present[:, :, 0] + log_present[:, :, 1]
            log_p_miss = torch.logaddexp(log_null[:, :, 0], log_present[:, :, 0] + log_null[:, :, 1])
            cls_logits = torch.stack((
                log_p_comp + log_p_r1_act,
                log_p_comp + log_p_r2_act,
                log_p_comp + log_p_same_act,
                log_p_miss,
            ), dim=-1)
        verb_logits = self.verbalizer(query_hidden)
        return {'logits': cls_logits + verb_logits, 'classifier_logits': cls_logits,
                'verbalizer_logits': verb_logits, 'coral_logits': coral_logits,
                'half_gap': half_gap, 'z': z, 'token_weights': token_weights,
                'null_mass': null_mass, 'log_present': log_present, 'log_null': log_null}


class QueryHead(nn.Module):
    def __init__(self, hidden_size, dim=128):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(hidden_size, dim), nn.GELU(), nn.LayerNorm(dim))
        self.classifier = nn.Linear(dim, 4)
        self.verbalizer = nn.Linear(hidden_size, 4, bias=False)
        nn.init.normal_(self.verbalizer.weight, std=1.0 / math.sqrt(hidden_size))

    def forward(self, hidden, attention_mask, review_mask, query_positions):
        batch = torch.arange(len(hidden), device=hidden.device)[:, None]
        query_hidden = hidden[batch, query_positions].float()
        z = self.projection(query_hidden)
        cls_logits = self.classifier(z)
        verb_logits = self.verbalizer(query_hidden)
        return {'logits': cls_logits + verb_logits, 'classifier_logits': cls_logits,
                'verbalizer_logits': verb_logits, 'z': z}


class OrdinalQueryHead(nn.Module):
    """V9.1: Factored Presence + CORAL Rank-Consistent Ordinal Head (Cao et al., PRL 2020).

    Replaces flat Linear(dim, 4) with:
      - Binary presence logit g_a -> P(Active), P(MISSING)
      - Shared scalar preference score s_a + strictly monotonic thresholds b1 > b2
        over active classes R2 (0) < SAME (1) < R1 (2)
      - Exact log-space factored 4-class log-probabilities cls_logits [B, 4, 4]
    """
    def __init__(self, hidden_size, dim=128):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(hidden_size, dim), nn.GELU(), nn.LayerNorm(dim))
        self.presence = nn.Linear(dim, 1)
        self.score = nn.Linear(dim, 1, bias=False)
        self.center = nn.Parameter(torch.zeros(4))
        self.half_gap_raw = nn.Parameter(torch.zeros(4))
        self.verbalizer = nn.Linear(hidden_size, 4, bias=False)
        nn.init.normal_(self.verbalizer.weight, std=1.0 / math.sqrt(hidden_size))

    def forward(self, hidden, attention_mask, review_mask, query_positions):
        batch = torch.arange(len(hidden), device=hidden.device)[:, None]
        query_hidden = hidden[batch, query_positions].float()
        z = self.projection(query_hidden)
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            z_f = z.float()
            pres_logit = self.presence(z_f).squeeze(-1)
            log_p_act = F.logsigmoid(pres_logit)
            log_p_miss = F.logsigmoid(-pres_logit)
            s = self.score(z_f).squeeze(-1)
            half_gap = F.softplus(self.half_gap_raw)[None].clamp_min(1e-4)
            a1 = s + self.center[None] + half_gap
            a2 = s + self.center[None] - half_gap
            coral_logits = torch.stack((a1, a2), dim=-1)
            log_p_r1 = F.logsigmoid(a2)
            log_p_r2 = F.logsigmoid(-a1)
            log_p_same = F.logsigmoid(a1) + F.logsigmoid(-a2) + log1mexp(-(2.0 * half_gap))
            cls_logits = torch.stack((
                log_p_act + log_p_r1,
                log_p_act + log_p_r2,
                log_p_act + log_p_same,
                log_p_miss,
            ), dim=-1)
        verb_logits = self.verbalizer(query_hidden)
        return {'logits': cls_logits + verb_logits, 'classifier_logits': cls_logits,
                'verbalizer_logits': verb_logits, 'coral_logits': coral_logits, 'z': z}


class RaoKupperBTDQueryHead(nn.Module):
    """V9.2 (Step 2.1): 1D Rao-Kupper + Bounded-Residual 2D BTD + Gold-K5 Presence.

    Upgrades OrdinalQueryHead with three surgical fixes:
      1. Per-aspect half_gap initialized at delta_0 = 1.15 (in fast scalar param group lr=1e-2, wd=0)
         to eliminate the V9.1 threshold-stuck collapse (0.72 -> 1.15).
      2. Bounded-residual 2D BTD tie-width modulation:
           delta_a(x) = softplus(half_gap_raw_a) + alpha * tanh(w_tie^T z_a)
         initialized at zero residual so step 0 starts as pure 1D Rao-Kupper.
      3. Side-level Gold-K5 presence factorization P(m_{1,a}), P(m_{2,a}) with learnable
         product-shrinkage log-odds compensation offset pres_offset_a.
    """
    def __init__(self, hidden_size, dim=128, init_half_gap=1.15, tie_alpha=0.35, init_pres_offset=0.40):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(hidden_size, dim), nn.GELU(), nn.LayerNorm(dim))
        self.side_presence = nn.Linear(dim, 2)
        self.pres_offset = nn.Parameter(torch.full((4,), float(init_pres_offset)))
        self.score = nn.Linear(dim, 1, bias=False)
        self.center = nn.Parameter(torch.zeros(4))
        raw_hg = math.log(math.expm1(max(float(init_half_gap), 1e-3)))
        self.half_gap_raw = nn.Parameter(torch.full((4,), raw_hg))
        self.tie_delta = nn.Linear(dim, 1, bias=False)
        nn.init.zeros_(self.tie_delta.weight)
        self.tie_alpha = float(tie_alpha)
        self.verbalizer = nn.Linear(hidden_size, 4, bias=False)
        nn.init.normal_(self.verbalizer.weight, std=1.0 / math.sqrt(hidden_size))

    def forward(self, hidden, attention_mask, review_mask, query_positions):
        batch = torch.arange(len(hidden), device=hidden.device)[:, None]
        query_hidden = hidden[batch, query_positions].float()
        z = self.projection(query_hidden)
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            z_f = z.float()
            side_pres_logits = self.side_presence(z_f)  # [B, 4, 2]
            log_p1 = F.logsigmoid(side_pres_logits[..., 0])
            log_p2 = F.logsigmoid(side_pres_logits[..., 1])
            log_p_prod = (log_p1 + log_p2).clamp(max=-1e-6)
            raw_pair_pres_logit = log_p_prod - log1mexp(log_p_prod)
            pres_logit = raw_pair_pres_logit + self.pres_offset[None]
            log_p_act = F.logsigmoid(pres_logit)
            log_p_miss = F.logsigmoid(-pres_logit)

            s = self.score(z_f).squeeze(-1)
            base_half_gap = F.softplus(self.half_gap_raw)[None].clamp_min(1e-4)
            tie_res = self.tie_alpha * torch.tanh(self.tie_delta(z_f).squeeze(-1))
            half_gap = (base_half_gap + tie_res).clamp_min(0.15)
            a1 = s + self.center[None] + half_gap
            a2 = s + self.center[None] - half_gap
            coral_logits = torch.stack((a1, a2), dim=-1)
            log_p_r1 = F.logsigmoid(a2)
            log_p_r2 = F.logsigmoid(-a1)
            log_p_same = F.logsigmoid(a1) + F.logsigmoid(-a2) + log1mexp(-(2.0 * half_gap))
            cls_logits = torch.stack((
                log_p_act + log_p_r1,
                log_p_act + log_p_r2,
                log_p_act + log_p_same,
                log_p_miss,
            ), dim=-1)
        verb_logits = self.verbalizer(query_hidden)
        return {'logits': cls_logits + verb_logits, 'classifier_logits': cls_logits,
                'verbalizer_logits': verb_logits, 'coral_logits': coral_logits,
                'side_presence_logits': side_pres_logits, 'half_gap': half_gap, 'z': z}


class JointClassifier(nn.Module):
    def __init__(self, backbone, hidden_size, family, dim=128):
        super().__init__()
        self.backbone = backbone
        head_cls = (NullSinkRaoKupperPoolHead if family == 'pooling_nullsink_raokupper' else
                    NullSinkEvidencePoolHead if family == 'pooling_nullsink' else
                    EvidencePoolHead if family == 'pooling' else
                    RaoKupperBTDQueryHead if family == 'query_raokupper' else
                    OrdinalQueryHead if family == 'query_ordinal' else QueryHead)
        self.head = head_cls(hidden_size, dim)

    def forward(self, input_ids, attention_mask, query_positions, review_mask=None):
        positions = attention_mask.long().cumsum(-1)-1
        positions = positions.masked_fill(~attention_mask.bool(), 0)
        # AutoModel (not AutoModelForCausalLM): no vocabulary projection/logits.
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                               position_ids=positions, use_cache=False,
                               output_hidden_states=False, output_attentions=False,
                               return_dict=True).last_hidden_state
        return self.head(hidden, attention_mask, review_mask, query_positions)


def model_inputs(batch):
    return {key:batch[key] for key in ('input_ids','attention_mask','query_positions','review_mask') if key in batch}


def gold_ce(logits,labels):
    return F.cross_entropy(logits.float().flatten(0,1),labels.flatten(),reduction='none').reshape(-1,4)


def guide_values(weights,evidence_mask,valid,tau):
    mass=(weights*evidence_mask).sum(-1)
    return F.relu(tau-mass).square(),valid,mass


def nullsink_guide_values(weights,evidence_mask,evidence_valid,none_valid,log_present,log_null,tau):
    span_loss,ev_valid,mass=guide_values(weights,evidence_mask,evidence_valid,tau)
    pres_valid=evidence_valid | none_valid
    pres_nll=torch.where(evidence_valid,-log_present.float(),
                         torch.where(none_valid,-log_null.float(),torch.zeros_like(log_present.float())))
    return span_loss,ev_valid,mass,pres_nll,pres_valid


def coral_ordinal_loss(coral_logits, labels):
    """Mean CORAL cumulative BCE over active aspects (gold != MISSING) per pair."""
    active = labels.ne(3)
    active_f = active.float()
    t1 = ((labels == 2) | (labels == 0)).float()
    t2 = (labels == 0).float()
    targets = torch.stack((t1, t2), dim=-1)
    bce = F.binary_cross_entropy_with_logits(coral_logits.float(), targets, reduction='none').mean(-1)
    return (bce * active_f).sum(1) / active_f.sum(1).clamp_min(1.0)


def side_presence_bce_loss(side_pres_logits, gold_k5_mentions):
    """Review-level Gold-K5 mention supervision over all 4x2 (aspect, side) slots per pair."""
    return F.binary_cross_entropy_with_logits(
        side_pres_logits.float(), gold_k5_mentions.float(), reduction='none'
    ).mean((1, 2))


def feature_values(z,target,valid,student_logits=None,teacher_logits=None,kd_temperature=2.0,logit_kd_weight=0.5):
    if target.requires_grad:raise ValueError('Cached Reader target must not require gradients.')
    dist = 1-F.cosine_similarity(z.float(),target.detach().float(),dim=-1)
    if student_logits is not None and teacher_logits is not None:
        if teacher_logits.requires_grad:raise ValueError('Cached Reader logits must not require gradients.')
        temp = float(kd_temperature)
        log_ps = F.log_softmax(student_logits.float() / temp, dim=-1)
        pt = F.softmax(teacher_logits.detach().float() / temp, dim=-1)
        kl = F.kl_div(log_ps, pt, reduction='none').sum(-1) * (temp * temp)
        dist = dist + float(logit_kd_weight) * kl
    return dist,valid


def loss_vectors(result,batch,family,tau=0.3,target=None,kd_valid=None,teacher_logits=None):
    aspect_ce=gold_ce(result['logits'],batch['labels'])
    cls_ce=gold_ce(result['classifier_logits'],batch['labels']).mean(1) if 'classifier_logits' in result else None
    ordinal_loss=coral_ordinal_loss(result['coral_logits'],batch['labels']) if 'coral_logits' in result else None
    side_pres_loss=(side_presence_bce_loss(result['side_presence_logits'],batch['gold_k5_mentions'])
                    if ('side_presence_logits' in result and 'gold_k5_mentions' in batch) else None)
    masses=None;cosine_dist=None;logit_kl=None;presence_loss=None;presence_nll=None;presence_valid=None
    if family in ('pooling_nullsink', 'pooling_nullsink_raokupper'):
        side,valid,masses,presence_nll,pres_valid=nullsink_guide_values(
            result['token_weights'],batch['evidence_mask'],batch['evidence_valid'],batch['none_valid'],
            result['log_present'],result['log_null'],tau)
        presence_valid=pres_valid.float()
        presence_loss=(presence_nll*presence_valid).sum((1,2))/presence_valid.sum((1,2)).clamp_min(1)
    elif family == 'pooling':
        side,valid,masses=guide_values(result['token_weights'],batch['evidence_mask'],batch['evidence_valid'],tau)
    elif target is not None:
        side,valid=feature_values(result['z'],target,kd_valid,result['logits'],teacher_logits)
        with torch.no_grad():
            cosine_dist=1-F.cosine_similarity(result['z'].detach().float(),target.detach().float(),dim=-1)
            if teacher_logits is not None:
                temp=2.0
                log_ps=F.log_softmax(result['logits'].detach().float()/temp,dim=-1)
                pt=F.softmax(teacher_logits.detach().float()/temp,dim=-1)
                logit_kl=F.kl_div(log_ps,pt,reduction='none').sum(-1)*(temp*temp)
    else:
        valid = torch.zeros_like(result['logits'][...,0],dtype=torch.bool)
        side = result['z'].float().sum(-1)*0
    valid=valid.float()
    axes = tuple(range(1, side.ndim))
    auxiliary = (side*valid).sum(axes)/valid.sum(axes).clamp_min(1)
    return {'label_aspect':aspect_ce,'label':aspect_ce.mean(1),'cls_label':cls_ce,'auxiliary':auxiliary,
            'mass':masses,'side_loss':side,'aux_valid':valid,
            'presence_loss':presence_loss,'presence_nll':presence_nll,'presence_valid':presence_valid,
            'side_presence_loss':side_pres_loss,'ordinal_loss':ordinal_loss,
            'cosine_dist':cosine_dist,'logit_kl':logit_kl}


def pair_losses(result, batch, family, strength, tau=0.3, target=None, kd_valid=None, teacher_logits=None, aux_cls_weight=0.0, presence_lambda=0.0, ordinal_lambda=0.0, side_presence_lambda=0.0):
    v=loss_vectors(result,batch,family,tau,target,kd_valid,teacher_logits)
    weight = batch['pair_weight'].to(v['label'].device)
    extra = aux_cls_weight * v['cls_label'] if (aux_cls_weight > 0 and v['cls_label'] is not None) else 0.0
    if presence_lambda > 0 and v.get('presence_loss') is not None:
        extra = extra + presence_lambda * v['presence_loss']
    if ordinal_lambda > 0 and v.get('ordinal_loss') is not None:
        extra = extra + ordinal_lambda * v['ordinal_loss']
    if side_presence_lambda > 0 and v.get('side_presence_loss') is not None:
        extra = extra + side_presence_lambda * v['side_presence_loss']
    total=((v['label']+extra+strength*v['auxiliary'])*weight).mean()
    return total,v['label'],v['auxiliary'],v['mass']


def accumulation_windows(count,world,batch_size,accumulation):
    quantum=world*batch_size
    batches=math.ceil(count/quantum)
    return [min(count-start*quantum,quantum*accumulation)
            for start in range(0,batches,accumulation)]


def backward_pair_sum(label,auxiliary,pair_weight,strength,world,window_real_pairs,extra_loss=None):
    if window_real_pairs<=0:raise ValueError('Accumulation window contains no real pairs.')
    # DDP averages gradients over ranks. Do NOT divide again by microbatch count.
    pair_total = label + strength * auxiliary
    if extra_loss is not None:
        pair_total = pair_total + extra_loss
    return (pair_total * pair_weight).sum() * world / window_real_pairs


def train_settings_key(settings):
    return {k:v for k,v in settings.items() if k not in {'logging_steps','print_samples'}}


def resolve_checkpoint_policy(cfg):
    return cfg.get('reader_checkpoint_policy','best_validation') if cfg['stage'].startswith('reader') else 'best_validation'


def objective_configuration(cfg):
    aux_cls = float(cfg.get('train', {}).get('aux_cls_weight', 0.0))
    ord_lam = float(cfg.get('train', {}).get('ordinal_lambda', 0.0))
    side_pres_lam = float(cfg.get('train', {}).get('side_presence_lambda', 0.0))
    if cfg['stage'].startswith('reader'):
        out = {'kind':'gold_ce','gold_weight':1.0}
    elif cfg['family'] in ('pooling_nullsink', 'pooling_nullsink_raokupper'):
        out = {'kind':'pooling_nullsink_guide','gold_weight':1.0,
               'lambda':float(cfg['guide']['lambda']),'tau':float(cfg['guide']['tau']),
               'presence_lambda':float(cfg['guide'].get('presence_lambda',0.0))}
    elif cfg['family']=='pooling':
        out = {'kind':'pooling_guide','gold_weight':1.0,
               'lambda':float(cfg['guide']['lambda']),'tau':float(cfg['guide']['tau'])}
    else:
        out = {'kind':'feature_kd','gold_weight':1.0,'beta':float(cfg['beta']),
               'kd_temperature':2.0,'logit_kd_weight':0.5}
    if aux_cls > 0:
        out['aux_cls_weight'] = aux_cls
    if ord_lam > 0:
        out['ordinal_lambda'] = ord_lam
    if side_pres_lam > 0:
        out['side_presence_lambda'] = side_pres_lam
    return out


def training_key_config(cfg,encoded,val_rows,feature_cache=None):
    config={'schema':ARTIFACT_SCHEMA,'source_hashes':source_dependencies(cfg,'training'),
            'family':cfg['family'],'stage':cfg['stage'],'variant':cfg['variant'],
            'model':cfg['student_model'],'model_revision':cfg.get('model_revision'),
            'packages':cfg.get('packages'),'execution':model_execution_settings(cfg),
            'seed':cfg['seed'],'train':train_settings_key(cfg['train']),
            'dimension':cfg['dimension'],'world':cfg['num_gpus'],
            'inputs':digest([{k:x[k] for k in ('id','input_ids','labels')} for x in encoded]),
            'selection':cfg['selection_hash'],'teacher':cfg['teacher_sha256'],
            'tokenizer':cfg['tokenizer_hash'],'template':cfg['template_hash'],
            'cache':feature_cache['metadata'] if feature_cache else None,
            'validation_hash':digest([r['sample_hash'] for r in val_rows]),
            'checkpoint_selection':resolve_checkpoint_policy(cfg)}
    if cfg['family'] in ('pooling', 'pooling_nullsink', 'pooling_nullsink_raokupper'):
        config.update(guide=cfg['guide'],masks=digest([x['evidence_mask'].tolist() for x in encoded]))
        if cfg['family'] in ('pooling_nullsink', 'pooling_nullsink_raokupper'):
            config['none_masks'] = digest([x['none_valid'].tolist() for x in encoded])
    elif cfg['stage']=='student':config['beta']=cfg['beta']
    return config


def compute_dtype():
    # BF16 tensor creation/emulation is not native BF16 compute on Turing/T4.
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def model_execution_settings(cfg):
    return {'quant_4bit':cfg['quant_4bit'],'quant_type':'nf4' if cfg['quant_4bit'] else None,
            'double_quant':bool(cfg['quant_4bit']),'compute_dtype':str(compute_dtype()),
            'attention_backend':'sdpa','gpu_names':[torch.cuda.get_device_name(i)
                for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
            'cuda':torch.version.cuda}


def epoch_slots(count, world, rank, batch_size, seed, epoch):
    """Every real pair exactly once; DDP padding is zero-loss, never Gold replay."""
    indices = list(range(count))
    random.Random(seed+epoch).shuffle(indices)
    quantum = world*batch_size
    indices += [None]*((-len(indices)) % quantum)
    return indices[rank::world]


def checkpoint_digest(path):
    path = Path(path)
    metadata=json.loads((path/'checkpoint_metadata.json').read_text())
    if metadata.get('schema')!=ARTIFACT_SCHEMA or not metadata.get('source_hashes'):
        raise ValueError('Legacy checkpoint lacks source provenance; keep it and use a new OUTPUT_DIR.')
    names = ['adapter_config.json', 'adapter_model.safetensors', 'adapter_model.bin', 'head.pt']
    relevant={k:metadata[k] for k in ('source_hashes','architecture','dimension','class_order',
        'aspect_order','student_model','model_revision','training_key','epoch','global_step')}
    return digest({'weights':{name:file_sha(path/name) for name in names if (path/name).is_file()},
                   'metadata':relevant})


def validate_feature_cache(payload, expected, ids):
    if expected.get('schema')!=ARTIFACT_SCHEMA or not expected.get('source_hashes'):
        raise ValueError('Legacy feature cache lacks required source provenance.')
    if payload['metadata'] != expected:
        raise ValueError('Stale/incompatible feature cache: checkpoint/tokenizer/data/selection mismatch.')
    if payload['ids'].tolist() != list(ids) or len(set(ids)) != len(ids):
        raise ValueError('Feature cache ID mapping mismatch or duplicate IDs.')
    shape = (len(ids), 4, expected['dimension'])
    if tuple(payload['z_teacher'].shape) != shape or tuple(payload['kd_valid'].shape) != (len(ids), 4):
        raise ValueError('Invalid feature cache shape/aspect order.')
    if not torch.isfinite(payload['z_teacher']).all():
        raise ValueError('Non-finite Reader features.')
    if 'logits_teacher' in payload:
        if tuple(payload['logits_teacher'].shape) != (len(ids), 4, 4) or not torch.isfinite(payload['logits_teacher']).all():
            raise ValueError('Invalid or non-finite cached Reader logits.')
    if 'z_teacher_swp' in payload:
        if tuple(payload['z_teacher_swp'].shape) != shape or not torch.isfinite(payload['z_teacher_swp']).all():
            raise ValueError('Invalid or non-finite swapped Reader features.')
    if 'logits_teacher_swp' in payload:
        if tuple(payload['logits_teacher_swp'].shape) != (len(ids), 4, 4) or not torch.isfinite(payload['logits_teacher_swp']).all():
            raise ValueError('Invalid or non-finite swapped Reader logits.')
    if expected['aspect_order'] != ASPECT_ORDER:
        raise ValueError('Feature cache aspect order mismatch.')
    return payload


def group_holdout(rows, fraction, seed):
    groups = sorted({r['reviewer'] for r in rows})
    if len(groups) < 2:
        raise ValueError('Reader pilot requires at least two reviewer groups.')
    random.Random(seed).shuffle(groups)
    chosen = set(groups[:max(1, min(len(groups)-1, round(len(groups)*fraction)))])
    train = [r for r in rows if r['reviewer'] not in chosen]
    holdout = [r for r in rows if r['reviewer'] in chosen]
    train_text = {r[f'reviewText_{s}'] for r in train for s in (1, 2)}
    test_text = {r[f'reviewText_{s}'] for r in holdout for s in (1, 2)}
    if train_text & test_text:
        raise ValueError('Pilot reviewer split still has exact source text overlap.')
    return train, holdout


def parameter_hash(model):
    return digest({n: hashlib.sha256(p.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()
                   for n, p in model.named_parameters() if p.requires_grad})


def load_classifier(cfg, family, device, checkpoint=None):
    if checkpoint:
        metadata = json.loads((Path(checkpoint)/'checkpoint_metadata.json').read_text())
        if metadata.get('schema')!=ARTIFACT_SCHEMA or metadata.get('source_hashes')!=source_dependencies(cfg,'training'):
            raise ValueError('Checkpoint source provenance missing/changed; use a new run, old results are preserved.')
        for field, expected in [('architecture',family),('dimension',cfg['dimension']),
                                ('class_order',CLASS_NAMES),('aspect_order',ASPECT_ORDER),
                                ('student_model',cfg['student_model'])]:
            if metadata.get(field)!=expected:
                raise ValueError(f'Classifier checkpoint is incompatible: {field}')
        if cfg.get('model_revision') and metadata.get('model_revision')!=cfg['model_revision']:
            raise ValueError('Classifier checkpoint base model revision mismatch.')
    from transformers import AutoModel, BitsAndBytesConfig
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    seeded(cfg['seed'])
    dtype = compute_dtype()
    quant = None
    if cfg['quant_4bit']:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                  bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    backbone = AutoModel.from_pretrained(cfg['student_model'], dtype=dtype,
                quantization_config=quant, device_map={'': device.index},
                attn_implementation='sdpa', revision=cfg.get('model_revision'))
    backbone.config.use_cache = False
    if cfg['quant_4bit']:
        backbone = prepare_model_for_kbit_training(backbone,
            use_gradient_checkpointing=cfg['train']['gradient_checkpointing'],
            gradient_checkpointing_kwargs={'use_reentrant': False})
    elif cfg['train']['gradient_checkpointing']:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    if checkpoint:
        backbone = PeftModel.from_pretrained(backbone, str(checkpoint), is_trainable=True)
    else:
        backbone = get_peft_model(backbone, LoraConfig(task_type='FEATURE_EXTRACTION',
            r=cfg['train']['lora_r'], lora_alpha=cfg['train']['lora_alpha'],
            lora_dropout=cfg['train']['lora_dropout'], bias='none',
            target_modules=cfg['train']['lora_targets']))
    backbone.enable_input_require_grads()
    model = JointClassifier(backbone, backbone.config.hidden_size, family, cfg['dimension'])
    model.head.to(device=device, dtype=torch.float32)
    model.verbalizer_init = 'random'
    if checkpoint:
        model.head.load_state_dict(torch.load(Path(checkpoint)/'head.pt', map_location=device, weights_only=True))
        model.verbalizer_init = 'checkpoint'
    elif hasattr(backbone, 'get_input_embeddings') and 'TOKENIZER' in globals() and hasattr(model.head, 'verbalizer'):
        emb = backbone.get_input_embeddings()
        if emb is not None and hasattr(emb, 'weight'):
            with torch.no_grad():
                vectors = []
                for cname in CLASS_NAMES:
                    cids = TOKENIZER(cname, add_special_tokens=False)['input_ids']
                    vec = emb.weight[cids].detach().float().mean(0)
                    vectors.append(F.normalize(vec, dim=0) / math.sqrt(backbone.config.hidden_size))
                model.head.verbalizer.weight.copy_(torch.stack(vectors).to(device=device, dtype=torch.float32))
                model.verbalizer_init = 'pretrained_embeddings'
    return model


def distributed_context(num_gpus):
    import torch.distributed as dist
    rank, local_rank = int(os.environ.get('RANK', 0)), int(os.environ.get('LOCAL_RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1))
    if not torch.cuda.is_available() or world != num_gpus:
        raise RuntimeError(f'Expected torchrun with {num_gpus} CUDA workers; got world={world}.')
    torch.cuda.set_device(local_rank)
    if world > 1 and not dist.is_initialized():
        dist.init_process_group('nccl')
    return rank, world, torch.device('cuda', local_rank)


def sync():
    if torch.distributed.is_initialized():
        torch.distributed.barrier()


def gather(value):
    if not torch.distributed.is_initialized():
        return [value]
    parts = [None]*torch.distributed.get_world_size()
    torch.distributed.all_gather_object(parts, value)
    return parts


def unwrapped(model):
    return model.module if hasattr(model, 'module') else model


def autocast_context(device):
    return torch.autocast(device_type='cuda', dtype=compute_dtype()) if device.type=='cuda' else contextlib.nullcontext()


def measured_resources(device):
    rss = None
    try:
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                rss = int(line.split()[1]) / 1024**2
    except FileNotFoundError:
        pass
    return {'rank': int(os.environ.get('RANK', 0)), 'cpu_rss_gb': rss,
            'gpu_peak_allocated_gb': torch.cuda.max_memory_allocated(device)/1024**3 if device.type=='cuda' else None,
            'gpu_peak_reserved_gb': torch.cuda.max_memory_reserved(device)/1024**3 if device.type=='cuda' else None}


def phase_start(device):
    if device.type=='cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    return time.perf_counter()


def phase_end(cfg,device,name,started,**extra):
    if device.type=='cuda':torch.cuda.synchronize(device)
    record={'phase':name,'run':cfg.get('run_name'),'stage':cfg.get('stage'),
            'seconds':time.perf_counter()-started,**measured_resources(device),**extra}
    path=Path(cfg['output_dir'])/f'phase_costs_rank{os.environ.get("RANK","0")}.jsonl'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as handle:handle.write(json.dumps(record,default=str)+'\n')
    return record


def gradient_diagnostics(model):
    model=unwrapped(model)
    result={}
    for group in ('lora','head'):
        gradients=[p.grad.detach().float() for name,p in model.named_parameters()
                   if p.grad is not None and (('lora_' in name) if group=='lora' else name.startswith('head.'))]
        if not gradients:
            result[group]={'tensor_count':0,'all_finite':False,'l2':0.0,'nonzero_tensors':0}
            continue
        metrics=torch.stack([torch.stack((g.square().sum(),torch.isfinite(g).all().float(),
                                         g.ne(0).any().float())) for g in gradients]).sum(0).cpu().tolist()
        result[group]={'tensor_count':len(gradients),'l2':math.sqrt(metrics[0]),
                       'all_finite':metrics[1]==len(gradients),'nonzero_tensors':int(metrics[2])}
    return result


def safe_means(sums,counts):
    sums=np.asarray(sums,dtype=float);counts=np.asarray(counts,dtype=float)
    values=np.divide(sums,counts,out=np.zeros_like(sums),where=counts>0)
    return [[float(v) if n else None for v,n in zip(vrow,nrow)] for vrow,nrow in zip(values,counts)]


class EpochStatistics:
    """Small GPU sums + buffered detached per-pair scalars, no per-sample D2H."""
    def __init__(self,device,dimension):
        self.device=device
        self.values=torch.zeros((7,4,4),device=device,dtype=torch.float64)
        # label sum, auxiliary distance/guide sum, mass, >=tau, weighted aux, pure cosine dist, logit kl
        self.z_sum=torch.zeros((4,dimension),device=device,dtype=torch.float64)
        self.z_square=torch.zeros_like(self.z_sum)
        self.pair_sums=torch.zeros(5,device=device,dtype=torch.float64)
        self.null_stats=torch.zeros(4,device=device,dtype=torch.float64)
        # [null_mass_pos_sum, null_pos_cnt, null_mass_none_sum, null_none_cnt]
        self.gold_counts=np.zeros((4,4),dtype=np.int64)
        self.valid_counts=np.zeros((4,4),dtype=np.int64)
        self.uniform_sums=np.zeros((4,4),dtype=float)
        self.pairs=self.tokens=self.padding=0
        self.buffer=[];self.events=[]

    @torch.no_grad()
    def update(self,result,v,batch,examples,kd_valid_cpu,strength,tau,epoch,rank,step):
        weights=batch['pair_weight']
        one_hot=F.one_hot(batch['labels'],num_classes=4).double()*weights[:,None,None]
        self.values[0]+=(v['label_aspect'].double()[:,:,None]*one_hot).sum(0)
        per_aspect=(v['side_loss']*v['aux_valid']).sum(-1) if v['side_loss'].ndim==3 else v['side_loss']*v['aux_valid']
        self.values[1]+=(per_aspect.double()[:,:,None]*one_hot).sum(0)
        self.values[4]+=(per_aspect.double()[:,:,None]*one_hot*strength).sum(0)
        if v.get('cosine_dist') is not None:
            cos_aspect=v['cosine_dist']*v['aux_valid']
            self.values[5]+=(cos_aspect.double()[:,:,None]*one_hot).sum(0)
        if v.get('logit_kl') is not None:
            kl_aspect=v['logit_kl']*v['aux_valid']
            self.values[6]+=(kl_aspect.double()[:,:,None]*one_hot).sum(0)
        if v['mass'] is not None:
            mass=(v['mass']*v['aux_valid']).sum(-1)
            hits=((v['mass']>=tau)*v['aux_valid']).sum(-1)
            self.values[2]+=(mass.double()[:,:,None]*one_hot).sum(0)
            self.values[3]+=(hits.double()[:,:,None]*one_hot).sum(0)
        extra_term = v.get('presence_loss') if v.get('presence_loss') is not None else v.get('ordinal_loss')
        extra_sum=(extra_term*weights).sum() if extra_term is not None else weights.new_zeros(())
        cls_sum=(v['cls_label']*weights).sum() if v.get('cls_label') is not None else weights.new_zeros(())
        ord_sum=(v['ordinal_loss']*weights).sum() if v.get('ordinal_loss') is not None else weights.new_zeros(())
        self.pair_sums+=torch.stack(((v['label']*weights).sum(),(v['auxiliary']*weights).sum(),extra_sum,cls_sum,ord_sum)).double()
        if result.get('null_mass') is not None and 'evidence_valid' in batch and 'none_valid' in batch:
            nm=result['null_mass'].detach().double()
            ev_m=(batch['evidence_valid'].double()*weights[:,None,None])
            no_m=(batch['none_valid'].double()*weights[:,None,None])
            self.null_stats+=torch.stack(((nm*ev_m).sum(),ev_m.sum(),(nm*no_m).sum(),no_m.sum()))
        vectors=result['z'].detach().double()*weights[:,None,None]
        self.z_sum+=vectors.sum(0);self.z_square+=vectors.square().sum(0)
        scalar_rows=torch.stack((v['label'].detach(),v['auxiliary'].detach()),dim=-1)
        self.buffer.append((examples,scalar_rows,epoch,rank,step))
        for j,ex in enumerate(examples):
            self.tokens+=len(ex['input_ids'])
            if ex.get('dummy'):
                self.padding+=1;continue
            self.pairs+=1
            for a,c in enumerate(ex['labels']):
                self.gold_counts[a,c]+=1
                if v['mass'] is not None:
                    valid=np.asarray(ex['evidence_valid'][a])
                    self.valid_counts[a,c]+=int(valid.sum())
                    reference=ex['evidence_mask'][a].sum(-1)/np.maximum(ex['review_mask'].sum(-1),1)
                    self.uniform_sums[a,c]+=float(reference[valid].sum())
                elif kd_valid_cpu is not None:
                    self.valid_counts[a,c]+=int(kd_valid_cpu[j,a])

    def flush(self):
        if not self.buffer:return
        rows=torch.cat([block[1] for block in self.buffer]).cpu().tolist()
        pos=0
        for examples,_,epoch,rank,step in self.buffer:
            for ex in examples:
                label,aux=rows[pos];pos+=1
                if ex.get('dummy'):continue
                self.events.append({'id':ex['id'],'epoch':epoch,'rank':rank,'optimizer_step':step,
                    'label_ce':label,'auxiliary_loss':aux,'gold_exposure':1,'selected':ex['selected']})
        self.buffer.clear()

    def finish(self,strength,family):
        self.flush()
        tensors=[self.values,self.z_sum,self.z_square,self.pair_sums,self.null_stats]
        counts=torch.tensor(np.stack((self.gold_counts,self.valid_counts)),device=self.device,dtype=torch.float64)
        uniform=torch.tensor(self.uniform_sums,device=self.device,dtype=torch.float64)
        scalar=torch.tensor([self.pairs,self.tokens,self.padding],device=self.device,dtype=torch.float64)
        if torch.distributed.is_initialized():
            for tensor in tensors+[counts,uniform,scalar]:torch.distributed.all_reduce(tensor)
        values,zsum,zsquare,pair_sums,null_stats=[t.cpu().numpy() for t in tensors]
        gold,valid=counts.cpu().numpy();uniform=uniform.cpu().numpy();pairs,tokens,padding=scalar.cpu().tolist()
        n=max(pairs,1)
        is_pool = family in ('pooling', 'pooling_nullsink', 'pooling_nullsink_raokupper')
        out={'actual_gold_exposure':int(pairs),'input_tokens':int(tokens),'zero_loss_padding':int(padding),
            'label_ce':float(pair_sums[0]/n),'auxiliary_loss':float(pair_sums[1]/n),
            'raw_cls_label_ce':float(pair_sums[3]/n),
            'weighted_auxiliary_loss':float(strength*pair_sums[1]/n),
            'label_ce_per_aspect':(values[0].sum(1)/np.maximum(gold.sum(1),1)).tolist(),
            'label_ce_by_aspect_gold':safe_means(values[0],gold),'gold_counts':gold.astype(int).tolist(),
            'valid_auxiliary_counts':valid.astype(int).tolist(),
            'auxiliary_by_aspect_gold':safe_means(values[1],valid),
            'weighted_auxiliary_by_aspect_gold':safe_means(values[4],valid),
            'auxiliary_unit':'valid review/aspect side' if is_pool else 'valid aspect target',
            'aspect_order':ASPECT_ORDER,'class_order':CLASS_NAMES,
            'loss_reduction':'mean valid sides/aspects within pair, zero for none, mean all real pairs',
            'online_feature_variance_per_aspect':np.maximum(zsquare/n-(zsum/n)**2,0).mean(-1).tolist(),
            'feature_variance_scope':'online training states, not frozen checkpoint scoring'}
        if is_pool:
            out.update(evidence_mass_by_aspect_gold=safe_means(values[2],valid),
                uniform_reference_mass_by_aspect_gold=safe_means(uniform,valid),
                evidence_mass_lift_by_aspect_gold=safe_means(values[2]-uniform,valid),
                fraction_at_tau_by_aspect_gold=safe_means(values[3],valid),
                evidence_mass_per_aspect=[float(s/n) if n else None for s,n in zip(values[2].sum(1),valid.sum(1))],
                valid_sides=int(valid.sum()))
            out.update(raw_guide_loss=out['auxiliary_loss'],weighted_guide_loss=out['weighted_auxiliary_loss'])
            if family in ('pooling_nullsink', 'pooling_nullsink_raokupper'):
                out.update(
                    raw_presence_loss=float(pair_sums[2]/n),
                    null_mass_on_evidence_sides=float(null_stats[0]/max(null_stats[1],1.0)) if null_stats[1]>0 else None,
                    null_mass_on_none_sides=float(null_stats[2]/max(null_stats[3],1.0)) if null_stats[3]>0 else None,
                    supervised_none_sides=int(null_stats[3]),
                )
                if family == 'pooling_nullsink_raokupper':
                    out['raw_ordinal_loss'] = float(pair_sums[4]/n)
        else:
            out.update(raw_feature_loss=out['auxiliary_loss'],weighted_feature_loss=out['weighted_auxiliary_loss'],
                combined_kd_loss_per_aspect=[float(s/n) if n else None for s,n in zip(values[1].sum(1),valid.sum(1))],
                cosine_distance_per_aspect=[float(s/n) if n else None for s,n in zip(values[5].sum(1),valid.sum(1))],
                logit_kl_per_aspect=[float(s/n) if n else None for s,n in zip(values[6].sum(1),valid.sum(1))],
                logit_kl_by_aspect_gold=safe_means(values[6],valid),
                kd_targets_per_aspect=valid.sum(1).astype(int).tolist())
            if family in ('query_ordinal', 'query_raokupper'):
                out['raw_ordinal_loss'] = float(pair_sums[2]/n)
        return out


def kd_validity(supervision,policy='all_selected'):
    if policy not in {'all_selected','non_none_only'}:raise ValueError('Unsupported KD validity policy.')
    if supervision is None:return [False]*4
    return [policy=='all_selected' or any(supervision[a][f'review_{s}']!='NONE' for s in (1,2))
            for a in ASPECT_ORDER]


def coverage_report(cfg,encoded,rows,feature_cache=None):
    report={'schema':ARTIFACT_SCHEMA,'aspect_order':ASPECT_ORDER,'class_order':CLASS_NAMES,
            'gold_pairs':len(rows),'selected_pairs':sum(ex['selected'] for ex in encoded),
            'denominator':'pairs for label counts; selected review/aspect sides for V8; aspect targets for V9',
            'rows':[]}
    cache_index={int(i):j for j,i in enumerate(feature_cache['ids'].tolist())} if feature_cache else {}
    guided_pairs=guided_aspects=guided_sides=0
    for a,aspect in enumerate(ASPECT_ORDER):
        for c,gold in enumerate(CLASS_NAMES):
            cohort=[ex for ex in encoded if ex['labels'][a]==c]
            selected=[ex for ex in cohort if ex['selected']]
            record={'aspect':aspect,'gold':gold,'gold_pairs':len(cohort),'selected_pairs':len(selected)}
            if cfg['family'] in ('pooling', 'pooling_nullsink', 'pooling_nullsink_raokupper'):
                reasons=Counter(status for ex in selected for status in ex['alignment_status'][a])
                valid=sum(int(ex['evidence_valid'][a].sum()) for ex in selected)
                aspects=sum(bool(ex['evidence_valid'][a].any()) for ex in selected)
                record.update(selected_sides=2*len(selected),alignment_reasons=dict(reasons),
                              eligible_guidance_sides=valid,eligible_guidance_aspects=aspects,
                              actual_guidance_sides=valid if cfg['guide']['lambda']>0 else 0)
                if cfg['family'] in ('pooling_nullsink', 'pooling_nullsink_raokupper'):
                    none_cnt=sum(int(ex['none_valid'][a].sum()) for ex in selected)
                    record.update(eligible_none_sides=none_cnt,
                                  actual_none_sides=none_cnt if cfg['guide'].get('presence_lambda',0)>0 else 0)
            else:
                reasons=Counter();patterns=Counter();valid=0
                for ex in cohort:
                    pattern=ex['none_pattern'][a];patterns[pattern]+=1
                    if not ex['selected']:reasons['not_selected']+=1;continue
                    if feature_cache:
                        pos=cache_index.get(ex['id'])
                        allowed=pos is not None and bool(feature_cache['kd_valid'][pos,a])
                    else:
                        allowed=cfg.get('kd_validity_policy','all_selected')=='all_selected' or pattern not in {'both_none','unavailable'}
                    valid+=int(allowed)
                    reasons['valid' if allowed else 'both_none_excluded' if pattern=='both_none' else 'no_cached_target']+=1
                record.update(none_patterns=dict(patterns),kd_valid_targets=valid,reasons=dict(reasons),
                              kd_policy=cfg.get('kd_validity_policy','all_selected'),
                              actual_kd_targets=valid if feature_cache and cfg['beta']>0 else 0)
            report['rows'].append(record)
    if cfg['family'] in ('pooling', 'pooling_nullsink', 'pooling_nullsink_raokupper'):
        for ex in encoded:
            has=bool(ex['evidence_valid'].any())
            guided_pairs+=has;guided_aspects+=int(ex['evidence_valid'].any(-1).sum());guided_sides+=int(ex['evidence_valid'].sum())
        report.update(eligible_guidance_pairs=guided_pairs,eligible_guidance_aspects=guided_aspects,
                      eligible_guidance_sides=guided_sides,
                      actual_guidance_pairs=guided_pairs if cfg['guide']['lambda']>0 else 0,
                      actual_guidance_aspects=guided_aspects if cfg['guide']['lambda']>0 else 0,
                      actual_guidance_sides=guided_sides if cfg['guide']['lambda']>0 else 0)
        if cfg['family'] in ('pooling_nullsink', 'pooling_nullsink_raokupper'):
            none_sides=sum(int(ex['none_valid'].sum()) for ex in encoded)
            report.update(eligible_none_sides=none_sides,
                          actual_none_sides=none_sides if cfg['guide'].get('presence_lambda',0)>0 else 0)
    else:
        report['kd_validity_policy']=cfg.get('kd_validity_policy','all_selected')
    return report


def feature_metadata(cfg,checkpoint,rows,supervision,system):
    metadata=json.loads((Path(checkpoint)/'checkpoint_metadata.json').read_text())
    return {'schema':ARTIFACT_SCHEMA,'source_hashes':source_dependencies(cfg,'features'),
            'checkpoint_hash':checkpoint_digest(checkpoint),'reader_variant':cfg['variant'],
            'reader_training_key':metadata['training_key'],'reader_epoch':metadata['epoch'],
            'reader_checkpoint_policy':metadata['checkpoint_selection_rule'],
            'aspect_order':ASPECT_ORDER,'class_order':CLASS_NAMES,'dimension':cfg['dimension'],
            'tokenizer_hash':cfg['tokenizer_hash'],'template_hash':digest(system),
            'teacher_sha256':cfg['teacher_sha256'],'evidence_hash':digest(supervision),
            'selection_hash':cfg['selection_hash'],'data_hash':cfg['full_train_hash'],
            'row_hashes':digest([r['sample_hash'] for r in rows]),
            'input_has_evidence':cfg['variant']=='B2',
            'validity_policy':cfg.get('kd_validity_policy','all_selected')}


def prediction_line(classes):
    return ' '.join(f'{a}={CLASS_NAMES[c]}' for a, c in zip(ASPECT_ORDER, classes))


def classifier_error_audit(rows, all_records, metric):
    """Structured SUDO error taxonomy + calibration audit for Track B classifiers."""
    gold_dist = {c: 0 for c in CLASS_NAMES}
    pred_dist = {c: 0 for c in CLASS_NAMES}
    per_aspect_err = {a: {'errors': 0, 'same_vs_pref': 0, 'flips': 0, 'm_to_r': 0, 'r_to_m': 0} for a in ASPECT_ORDER}
    pref_to_same = same_to_pref = flips = m_to_r = r_to_m = total_errors = 0
    ent_all, conf_correct, conf_wrong = [], [], []
    ent_by_gold = {c: [] for c in CLASS_NAMES}
    ece_bins = [[] for _ in range(10)]
    for row, rec in zip(rows, all_records):
        pred_ids = rec['pred_ids']
        logits_row = rec.get('logits')
        for ai, a in enumerate(ASPECT_ORDER):
            gl = row['gold_labels'][a]
            pl = CLASS_NAMES[pred_ids[ai]]
            gold_dist[gl] += 1
            pred_dist[pl] += 1
            is_correct = (gl == pl)
            if logits_row is not None:
                lv = np.asarray(logits_row[ai], dtype=np.float64)
                lv = lv - lv.max()
                pr = np.exp(lv); pr = pr / pr.sum()
                ent = float(-(pr * np.log(np.clip(pr, 1e-12, 1.0))).sum())
                conf = float(pr.max())
                ent_all.append(ent)
                ent_by_gold[gl].append(ent)
                (conf_correct if is_correct else conf_wrong).append(conf)
                ece_bins[min(9, int(conf * 10))].append((conf, 1.0 if is_correct else 0.0))
            if is_correct:
                continue
            total_errors += 1
            per_aspect_err[a]['errors'] += 1
            if gl == 'MISSING' and pl != 'MISSING':
                m_to_r += 1; per_aspect_err[a]['m_to_r'] += 1
            elif gl != 'MISSING' and pl == 'MISSING':
                r_to_m += 1; per_aspect_err[a]['r_to_m'] += 1
            elif gl in ('R1', 'R2') and pl == 'SAME':
                pref_to_same += 1; per_aspect_err[a]['same_vs_pref'] += 1
            elif gl == 'SAME' and pl in ('R1', 'R2'):
                same_to_pref += 1; per_aspect_err[a]['same_vs_pref'] += 1
            elif (gl == 'R1' and pl == 'R2') or (gl == 'R2' and pl == 'R1'):
                flips += 1; per_aspect_err[a]['flips'] += 1
    same_vs_pref = pref_to_same + same_to_pref
    cls_f1 = {entry['label']: round(float(entry['f1']), 4) for entry in metric.get('per_class', [])}
    r1_f1, r2_f1, same_f1 = cls_f1.get('R1', 0.0), cls_f1.get('R2', 0.0), cls_f1.get('SAME', 0.0)
    total_slots = max(1, 4 * len(rows))
    ece = sum((len(b) / total_slots) * abs(float(np.mean([x[1] for x in b])) - float(np.mean([x[0] for x in b])))
              for b in ece_bins if b)
    error_audit = {
        'total_slots': 4 * len(rows),
        'total_errors': total_errors,
        'same_vs_pref_total': same_vs_pref,
        'pref_to_same': pref_to_same,
        'same_to_pref': same_to_pref,
        'same_vs_pref_share': round(same_vs_pref / max(total_errors, 1), 4),
        'polarity_flips': flips,
        'polarity_flip_share': round(flips / max(total_errors, 1), 4),
        'missing_to_active_fp': m_to_r,
        'active_to_missing_fn': r_to_m,
        'per_class_f1': cls_f1,
        'same_gap': round(0.5 * (r1_f1 + r2_f1) - same_f1, 4),
        'per_aspect_f1': {a: round(float(metric['per_aspect'][a]['f1_macro_class']), 4)
                          for a in ASPECT_ORDER if a in metric.get('per_aspect', {})},
        'per_aspect_errors': per_aspect_err,
        'gold_distribution': gold_dist,
        'pred_distribution': pred_dist,
    }
    calibration = {
        'mean_entropy': round(float(np.mean(ent_all)), 4) if ent_all else None,
        'mean_entropy_by_gold': {c: round(float(np.mean(v)), 4) if v else None for c, v in ent_by_gold.items()},
        'mean_conf_correct': round(float(np.mean(conf_correct)), 4) if conf_correct else None,
        'mean_conf_wrong': round(float(np.mean(conf_wrong)), 4) if conf_wrong else None,
        'ece_10bin': round(float(ece), 4) if ent_all else None,
    }
    return error_audit, calibration


@torch.no_grad()
def evaluate_classifier(model, encoded, rows, cfg, device, rank, world, output, name,
                        privileged_diagnostic=False):
    if not rows:
        return {'status':'empty','pair_count':0,'diagnostic_privileged':privileged_diagnostic}
    if cfg['stage']=='student' and (privileged_diagnostic or any(x['input_kind']!='reviews_only' for x in encoded)):
        raise ValueError('Student validation/test must contain reviews only, no Teacher input.')
    model=unwrapped(model);model.eval()
    started=phase_start(device)
    local=[];tokens=0;has_branches=False
    collate=PairCollator(cfg['pad_token_id'],training=False,family=cfg['family'])
    shard=list(range(rank,len(rows),world))
    for start in range(0,len(shard),cfg['eval']['batch_size']):
        indices=shard[start:start+cfg['eval']['batch_size']]
        examples=[encoded[i] for i in indices]
        tokens+=sum(len(ex['input_ids']) for ex in examples)
        batch={k:v.to(device) for k,v in collate(examples).items()}
        with autocast_context(device):result=model(**model_inputs(batch))
        logits_f=result['logits'].detach().float()
        ce=gold_ce(logits_f,batch['labels']).cpu().tolist()
        preds=logits_f.argmax(-1).cpu().tolist()
        logits_list=np.round(logits_f.cpu().numpy(),5).tolist()
        cls_preds=verb_preds=cls_sq=verb_sq=cls_csq=verb_csq=null_miss=ord_miss=coral_sc=cls_list=verb_list=None
        if 'classifier_logits' in result and 'verbalizer_logits' in result:
            has_branches=True
            cls_l=result['classifier_logits'].detach().float()
            verb_l=result['verbalizer_logits'].detach().float()
            cls_preds=cls_l.argmax(-1).cpu().tolist()
            verb_preds=verb_l.argmax(-1).cpu().tolist()
            cls_sq=cls_l.square().mean((1,2)).cpu().tolist()
            verb_sq=verb_l.square().mean((1,2)).cpu().tolist()
            cls_csq=(cls_l-cls_l.mean(-1,keepdim=True)).square().mean((1,2)).cpu().tolist()
            verb_csq=(verb_l-verb_l.mean(-1,keepdim=True)).square().mean((1,2)).cpu().tolist()
            cls_list=np.round(cls_l.cpu().numpy(),5).tolist()
            verb_list=np.round(verb_l.cpu().numpy(),5).tolist()
            if 'coral_logits' in result:
                ord_miss=np.round(cls_l[...,3].exp().clamp(0.0,1.0).cpu().numpy(),5).tolist()
                coral_sc=np.round(result['coral_logits'].detach().float().mean(-1).cpu().numpy(),5).tolist()
        if 'null_mass' in result:
            p_pres=(1.0-result['null_mass'].detach().float()).clamp(0.0,1.0)
            null_miss=np.round((1.0-p_pres[:,:,0]*p_pres[:,:,1]).cpu().numpy(),5).tolist()
        for j,i in enumerate(indices):
            rec={'index':i,'id':rows[i]['id'],'sample_hash':rows[i]['sample_hash'],
                 'prediction':prediction_line(preds[j]),'pred_ids':preds[j],'gold':rows[i]['gold'],
                 'label_ce':ce[j],'logits':logits_list[j]}
            if cls_preds is not None:
                rec.update(classifier_prediction=prediction_line(cls_preds[j]),
                           verbalizer_prediction=prediction_line(verb_preds[j]),
                           classifier_logit_sq=cls_sq[j],verbalizer_logit_sq=verb_sq[j],
                           classifier_logit_centered_sq=cls_csq[j],verbalizer_logit_centered_sq=verb_csq[j],
                           classifier_logits=cls_list[j],verbalizer_logits=verb_list[j])
            if null_miss is not None:
                rec['null_missing_prob']=null_miss[j]
            if ord_miss is not None:
                rec['ordinal_missing_prob']=ord_miss[j]
                rec['coral_score']=coral_sc[j]
            local.append(rec)
    timing=phase_end(cfg,device,'evaluation_'+name,started,input_tokens=tokens,
                     privileged_diagnostic=privileged_diagnostic)
    all_records=sorted([r for part in gather(local) for r in part],key=lambda x:x['index'])
    timings=gather(timing)
    if [r['index'] for r in all_records]!=list(range(len(rows))):
        raise ValueError('Evaluation shard join lost/duplicated examples.')
    metric=score_predictions(rows,[r['prediction'] for r in all_records])
    error_audit, calibration = classifier_error_audit(rows, all_records, metric)
    metric['error_audit'] = error_audit
    metric['calibration_diagnostics'] = calibration
    if all_records and all('classifier_prediction' in r for r in all_records):
        cls_metric=score_predictions(rows,[r['classifier_prediction'] for r in all_records])
        verb_metric=score_predictions(rows,[r['verbalizer_prediction'] for r in all_records])
        metric['branch_diagnostics']={
            'classifier_only_f1_macro_class':cls_metric['f1_macro_class'],
            'verbalizer_only_f1_macro_class':verb_metric['f1_macro_class'],
            'classifier_only_per_class_f1':{e['label']:round(float(e['f1']),4) for e in cls_metric.get('per_class',[])},
            'verbalizer_only_per_class_f1':{e['label']:round(float(e['f1']),4) for e in verb_metric.get('per_class',[])},
            'classifier_logit_rms':math.sqrt(float(np.mean([r['classifier_logit_sq'] for r in all_records]))),
            'verbalizer_logit_rms':math.sqrt(float(np.mean([r['verbalizer_logit_sq'] for r in all_records]))),
            'classifier_logit_centered_rms':math.sqrt(float(np.mean([r['classifier_logit_centered_sq'] for r in all_records]))),
            'verbalizer_logit_centered_rms':math.sqrt(float(np.mean([r['verbalizer_logit_centered_sq'] for r in all_records]))),
        }
        if all('null_missing_prob' in r for r in all_records):
            miss_probs=[p for r,row in zip(all_records,rows) for a,p in zip(ASPECT_ORDER,r['null_missing_prob']) if row['gold_labels'][a]=='MISSING']
            act_probs=[p for r,row in zip(all_records,rows) for a,p in zip(ASPECT_ORDER,r['null_missing_prob']) if row['gold_labels'][a]!='MISSING']
            mean_m=float(np.mean(miss_probs)) if miss_probs else None
            mean_a=float(np.mean(act_probs)) if act_probs else None
            by_asp={}
            for ai,a in enumerate(ASPECT_ORDER):
                mp=[r['null_missing_prob'][ai] for r,row in zip(all_records,rows) if row['gold_labels'][a]=='MISSING']
                ap=[r['null_missing_prob'][ai] for r,row in zip(all_records,rows) if row['gold_labels'][a]!='MISSING']
                by_asp[a]={'gold_missing':round(float(np.mean(mp)),4) if mp else None,
                           'gold_active':round(float(np.mean(ap)),4) if ap else None}
            metric['branch_diagnostics'].update({
                'null_missing_prob_gold_missing':mean_m,
                'null_missing_prob_gold_active':mean_a,
                'null_missing_separation':round(mean_m-mean_a,4) if (mean_m is not None and mean_a is not None) else None,
                'null_missing_prob_by_aspect':by_asp,
            })
        if all('ordinal_missing_prob' in r for r in all_records):
            miss_probs=[p for r,row in zip(all_records,rows) for a,p in zip(ASPECT_ORDER,r['ordinal_missing_prob']) if row['gold_labels'][a]=='MISSING']
            act_probs=[p for r,row in zip(all_records,rows) for a,p in zip(ASPECT_ORDER,r['ordinal_missing_prob']) if row['gold_labels'][a]!='MISSING']
            mean_m=float(np.mean(miss_probs)) if miss_probs else None
            mean_a=float(np.mean(act_probs)) if act_probs else None
            by_asp={}
            for ai,a in enumerate(ASPECT_ORDER):
                mp=[r['ordinal_missing_prob'][ai] for r,row in zip(all_records,rows) if row['gold_labels'][a]=='MISSING']
                ap=[r['ordinal_missing_prob'][ai] for r,row in zip(all_records,rows) if row['gold_labels'][a]!='MISSING']
                by_asp[a]={'gold_missing':round(float(np.mean(mp)),4) if mp else None,
                           'gold_active':round(float(np.mean(ap)),4) if ap else None}
            by_gold_sc={c:[r['coral_score'][ai] for r,row in zip(all_records,rows) for ai,a in enumerate(ASPECT_ORDER) if row['gold_labels'][a]==c]
                        for c in ('R2','SAME','R1')}
            sc_means={c:(round(float(np.mean(v)),4) if v else None) for c,v in by_gold_sc.items()}
            ordered=(sc_means['R2'] is not None and sc_means['SAME'] is not None and sc_means['R1'] is not None
                     and sc_means['R2'] < sc_means['SAME'] < sc_means['R1'])
            metric['branch_diagnostics'].update({
                'ordinal_missing_prob_gold_missing':mean_m,
                'ordinal_missing_prob_gold_active':mean_a,
                'ordinal_missing_separation':round(mean_m-mean_a,4) if (mean_m is not None and mean_a is not None) else None,
                'ordinal_missing_prob_by_aspect':by_asp,
                'coral_score_mean_by_gold':sc_means,
                'coral_ordering_preserved':ordered,
            })
    loss=float(np.mean([r['label_ce'] for r in all_records]))
    wall=max(r['seconds'] for r in timings)
    metric.update(gold_label_ce=loss,diagnostic_privileged=privileged_diagnostic,
        evaluation_scope=cfg.get('evaluation_scope','benchmark_reviews_only'),
        inference={'prediction_seconds':wall,'prediction_count':len(rows),
                   'pairs_per_second':len(rows)/max(wall,1e-9),
                   'input_tokens':sum(r['input_tokens'] for r in timings),
                   'gpu_peak_allocated_gb':max((r['gpu_peak_allocated_gb'] or 0) for r in timings),
                   'gpu_peak_reserved_gb':max((r['gpu_peak_reserved_gb'] or 0) for r in timings),
                   'cpu_rss_gb':sum(r['cpu_rss_gb'] or 0 for r in timings),
                   'gpu_per_device':{str(r['rank']):r for r in timings},
                   'memory_scope':'reset after model load, this evaluation phase only',
                   'ce_in_same_classifier_forward':True})
    if rank==0:
        dump_json(output/f'{name}_metrics.json',metric)
        dump_jsonl(output/f'{name}_predictions.jsonl',all_records)
        chosen=random.Random(cfg['seed']).sample(range(len(rows)),min(cfg['eval']['print_samples'],len(rows)))
        samples=[{'id':rows[i]['id'],'prompt':encoded[i]['prompt'],
                  'prediction':all_records[i]['prediction'],'gold':rows[i]['gold']} for i in chosen]
        show_result(name,metric,loss,samples)
        (output/f'{name}_report.html').write_text(result_html(name,metric,loss,samples))
        ea=error_audit;cf=ea['per_class_f1'];af=ea['per_aspect_f1']
        bd=metric.get('branch_diagnostics') or {}
        branch_msg=(f' | cls={bd["classifier_only_f1_macro_class"]:.3f} verb={bd["verbalizer_only_f1_macro_class"]:.3f}'
                    if 'classifier_only_f1_macro_class' in bd else '')
        null_msg=(f' | null_miss={bd["null_missing_prob_gold_missing"]:.3f}/{bd["null_missing_prob_gold_active"]:.3f}'
                  if bd.get('null_missing_prob_gold_missing') is not None and bd.get('null_missing_prob_gold_active') is not None else
                  f' | ord_miss={bd["ordinal_missing_prob_gold_missing"]:.3f}/{bd["ordinal_missing_prob_gold_active"]:.3f} sc={bd.get("coral_score_mean_by_gold")}'
                  if bd.get('ordinal_missing_prob_gold_missing') is not None and bd.get('ordinal_missing_prob_gold_active') is not None else '')
        print(
            f'AUDIT[{cfg["run_name"]}/{name}] macro-F1={metric["f1_macro_class"]:.4f} '
            f'(R1={cf.get("R1",0):.3f} R2={cf.get("R2",0):.3f} SAME={cf.get("SAME",0):.3f} gap={ea["same_gap"]:.3f}) | '
            f'App={af.get("appearance",0):.3f} Aro={af.get("aroma",0):.3f} '
            f'Pal={af.get("palate",0):.3f} Tas={af.get("taste",0):.3f} | '
            f'Exact={metric["pair_exact_match_accuracy"]:.4f} | '
            f'err={ea["total_errors"]} (S<->R={ea["same_vs_pref_total"]} '
            f'[R->S={ea["pref_to_same"]} S->R={ea["same_to_pref"]}] '
            f'flips={ea["polarity_flips"]} M->R={ea["missing_to_active_fp"]} R->M={ea["active_to_missing_fn"]}) | '
            f'ent={calibration["mean_entropy"]} ece={calibration["ece_10bin"]}{branch_msg}{null_msg} | {wall:.1f}s',
            flush=True,
        )
    return metric


def save_classifier(model, optimizer, scheduler, scaler, cfg, output, epoch, step, metrics,
                    training_key, initialization_hash, rank):
    from datetime import datetime,timezone
    sync();path=None
    if rank==0:
        stamp=datetime.now(timezone.utc).strftime('%y%m%d-%H%M%SZ')
        tag=re.sub(r'[^A-Za-z0-9._-]+','_',cfg['student_model'].rsplit('/',1)[-1])
        path=Path(cfg['output_dir'])/'checkpoints'/f'{tag}_sem_v{cfg["version"]}_{cfg["run_name"]}_e{epoch}_{stamp}'
        path.mkdir(parents=True)
        model=unwrapped(model);model.backbone.save_pretrained(path)
        torch.save(model.head.state_dict(),path/'head.pt')
        TOKENIZER.save_pretrained(path)
        torch.save({'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
                    'scaler':scaler.state_dict(),'epoch':epoch,'step':step},path/'training_state.pt')
        dump_json(path/'checkpoint_metadata.json',{
            'schema':ARTIFACT_SCHEMA,'source_hashes':source_dependencies(cfg,'training'),
            'architecture':cfg['family'],'student_version':cfg['version'],'variant':cfg['variant'],
            'run_name':cfg['run_name'],'stage':cfg['stage'],'epoch':epoch,'global_step':step,
            'training_key':training_key,'seed':cfg['seed'],'initialization_hash':initialization_hash,
            'dimension':cfg['dimension'],'student_model':cfg['student_model'],
            'validation_macro_class_f1':metrics['f1_macro_class'],
            'selection_hash':cfg['selection_hash'],'teacher_sha256':cfg['teacher_sha256'],
            'data_hash':cfg['full_train_hash'],'tokenizer_hash':cfg['tokenizer_hash'],
            'template_hash':cfg['template_hash'],'training_settings':train_settings_key(cfg['train']),
            'execution':model_execution_settings(cfg),'num_gpus':cfg['num_gpus'],
            'model_revision':cfg.get('model_revision'),'packages':cfg.get('packages'),
            'checkpoint_selection_rule':resolve_checkpoint_policy(cfg),
            'objective_configuration':objective_configuration(cfg),
            'checkpoint_type':'feature_extraction_lora_plus_custom_head',
            'class_order':CLASS_NAMES,'aspect_order':ASPECT_ORDER})
    return gather(str(path) if path is not None else None)[0]


def train_classifier(cfg, train_encoded, train_rows, val_encoded, val_rows, feature_cache=None,
                     train_encoded_swp=None):
    from tqdm.auto import tqdm
    from transformers import get_linear_schedule_with_warmup
    rank,world,device=distributed_context(cfg['num_gpus'])
    output=Path(cfg['output_dir'])/cfg['run_name'];output.mkdir(parents=True,exist_ok=True)
    if not train_rows or not val_rows:raise ValueError('Train/validation cannot be empty.')
    key_config=training_key_config(cfg,train_encoded,val_rows,feature_cache);key=digest(key_config)
    completed=output/'completed.json'
    if completed.exists():
        old=json.loads(completed.read_text())
        if old.get('schema')!=ARTIFACT_SCHEMA or not old.get('source_hashes'):
            raise ValueError('Legacy completed run lacks source provenance. Keep it; choose a new OUTPUT_DIR.')
        if old['training_key']!=key:
            raise ValueError(f'{output} contains different source/data/settings; old artifacts kept. Use a new OUTPUT_DIR.')
        if not Path(old['selected_checkpoint']).is_dir():raise ValueError('Selected checkpoint is missing.')
        if rank==0:print('REUSE completed training:',output,flush=True)
        return old
    started=phase_start(device)
    model=load_classifier(cfg,cfg['family'],device)
    load_cost=phase_end(cfg,device,'model_load_train',started)
    initial=parameter_hash(model)
    if rank==0:
        print('INITIALIZATION:',initial,'| trainable:',sum(p.numel() for p in model.parameters() if p.requires_grad),flush=True)
        for ex in train_encoded[:cfg['eval']['print_samples']]:
            print(f'\nID {ex["id"]} COMPLETE PROMPT:\n{ex["prompt"]}\nGOLD: {prediction_line(ex["labels"])}',flush=True)
        dump_json(output/'supervision_coverage.json',coverage_report(cfg,train_encoded,train_rows,feature_cache))
    if world>1:
        model=torch.nn.parallel.DistributedDataParallel(model,device_ids=[device.index],
            output_device=device.index,find_unused_parameters=False,broadcast_buffers=False)
    scalar_names=('head.half_gap_raw','head.center','head.pres_offset')
    use_scalar_group=(cfg['family'] in ('query_raokupper','pooling_nullsink_raokupper'))
    def is_scalar_param(n):
        return use_scalar_group and any(n.endswith(s) for s in scalar_names)
    lora_params=[p for n,p in model.named_parameters() if p.requires_grad and 'head.' not in n]
    scalar_params=[p for n,p in model.named_parameters() if p.requires_grad and is_scalar_param(n)]
    cls_head_params=[p for n,p in model.named_parameters() if p.requires_grad and 'head.' in n and 'head.verbalizer' not in n and not is_scalar_param(n)]
    verb_params=[p for n,p in model.named_parameters() if p.requires_grad and 'head.verbalizer' in n]
    params=lora_params+scalar_params+cls_head_params+verb_params
    no_decay=('bias','norm','queries','side_embeddings','null_keys','null_bias','center','half_gap_raw','pres_offset')
    base_lr=cfg['train']['learning_rate']
    head_lr=cfg['train'].get('head_learning_rate',base_lr)
    verb_lr=cfg['train'].get('verbalizer_learning_rate',base_lr*0.5)
    threshold_lr=float(cfg['train'].get('threshold_learning_rate',1e-2))
    aux_cls_weight=float(cfg['train'].get('aux_cls_weight',0.0))
    ordinal_lambda=float(cfg['train'].get('ordinal_lambda',0.0))
    side_presence_lambda=float(cfg['train'].get('side_presence_lambda',0.0))
    swap_aug=bool(cfg['train'].get('swap_augmentation',False)) and (train_encoded_swp is not None)
    lora_soup_enabled=bool(cfg['train'].get('lora_soup',False))
    wd=cfg['train']['weight_decay']
    param_groups=[];group_tags=[]
    group_specs=[
        ('lora',base_lr,lambda n:'head.' not in n),
        ('head',head_lr,lambda n:'head.' in n and 'head.verbalizer' not in n and not is_scalar_param(n)),
        ('verb',verb_lr,lambda n:'head.verbalizer' in n),
    ]
    if use_scalar_group:
        group_specs.append(('scalar',threshold_lr,lambda n:is_scalar_param(n)))
    for tag,group_lr,pred in group_specs:
        named=[(n,p) for n,p in model.named_parameters() if p.requires_grad and pred(n)]
        decay_p=[p for n,p in named if p.ndim>1 and not any(k in n.lower() for k in no_decay)]
        nodecay_p=[p for n,p in named if p.ndim<=1 or any(k in n.lower() for k in no_decay)]
        if decay_p:param_groups.append({'params':decay_p,'lr':group_lr,'weight_decay':wd});group_tags.append(tag)
        if nodecay_p:param_groups.append({'params':nodecay_p,'lr':group_lr,'weight_decay':0.0});group_tags.append(tag)
    optimizer=torch.optim.AdamW(param_groups,lr=base_lr,weight_decay=wd)
    def current_lr(tag):
        for t,g in zip(group_tags,optimizer.param_groups):
            if t==tag:return float(g['lr'])
        return 0.0
    windows=accumulation_windows(len(train_rows),world,cfg['train']['batch_size'],cfg['train']['gradient_accumulation'])
    per_epoch=len(windows);epochs=cfg['train']['epochs']
    total_steps=per_epoch*epochs;warmup_steps=round(total_steps*cfg['train']['warmup_ratio'])
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,
        lambda s:(s+1)/max(1,warmup_steps) if s<warmup_steps else max(0.0,(total_steps-s)/max(1,total_steps-warmup_steps)))
    scaler=torch.cuda.amp.GradScaler(init_scale=2.**14,enabled=device.type=='cuda' and compute_dtype()==torch.float16)
    collate=PairCollator(cfg['pad_token_id'],family=cfg['family'])
    id_to_cache={int(i):pos for pos,i in enumerate(feature_cache['ids'].tolist())} if feature_cache else {}
    step=attempted=0;best=None;history=[];gradient_checked=False
    soup_snapshots=[]
    is_pool=cfg['family'] in ('pooling','pooling_nullsink','pooling_nullsink_raokupper')
    strength=cfg['guide']['lambda'] if is_pool else cfg['beta']
    presence_lambda=float(cfg.get('guide',{}).get('presence_lambda',0.0)) if cfg['family'] in ('pooling_nullsink','pooling_nullsink_raokupper') else 0.0
    tau=cfg.get('guide',{}).get('tau',.3)
    load_costs=gather(load_cost)
    if rank==0:
        dump_json(output/'run_setup.json',{'schema':ARTIFACT_SCHEMA,'training_key_config':key_config,
            'execution':model_execution_settings(cfg),'packages':cfg.get('packages'),'model_load':load_costs,
            'source_hashes':source_dependencies(cfg,'training'),'initialization_hash':initial,
            'verbalizer_init':getattr(unwrapped(model),'verbalizer_init','unknown'),
            'swap_augmentation':swap_aug,'lora_soup_enabled':lora_soup_enabled and epochs>=3,
            'threshold_learning_rate':threshold_lr if use_scalar_group else None,
            'none_placeholder':'[unquoted]',
            'cost_note':'Model-load cost recorded once, not added again per epoch.'})
    for epoch in range(1,epochs+1):
        model.train();stats=EpochStatistics(device,cfg['dimension'])
        epoch_step_start=step;epoch_attempted_start=attempted
        lora_norms=[];head_norms=[];verb_norms=[];lora_clipped=head_clipped=verb_clipped=0
        optimizer.zero_grad(set_to_none=True)
        slots=epoch_slots(len(train_encoded),world,rank,cfg['train']['batch_size'],cfg['seed'],epoch)
        batches=list(range(0,len(slots),cfg['train']['batch_size']))
        mid_batch_idx=max(0,len(batches)//2-1)
        mid_snap_taken=False
        loss_nonfinite=torch.zeros((),device=device,dtype=torch.bool)
        started=phase_start(device)
        for bi,start in enumerate(tqdm(batches,desc=f'{cfg["run_name"]} epoch {epoch}/{epochs}',disable=rank!=0)):
            indices=slots[start:start+cfg['train']['batch_size']]
            examples=[]
            for i in indices:
                if i is None:
                    examples.append(dict(train_encoded[0],dummy=True,_swapped=False))
                elif swap_aug and random.Random(cfg['seed']+10007*epoch+int(i)).random()<0.5:
                    examples.append(dict(train_encoded_swp[i],_swapped=True))
                else:
                    examples.append(dict(train_encoded[i],_swapped=False))
            batch={k:v.to(device,non_blocking=True) for k,v in collate(examples).items()}
            target=kd_valid=teacher_logits=None;kd_valid_cpu=None
            if feature_cache:
                positions=torch.tensor([id_to_cache.get(ex['id'],-1) if not ex.get('dummy') else -1 for ex in examples])
                kd_valid_cpu=feature_cache['kd_valid'][positions.clamp_min(0)] & positions.ge(0)[:,None]
                has_swp_cache=('z_teacher_swp' in feature_cache)
                if has_swp_cache and any(ex.get('_swapped') for ex in examples):
                    z_list=[];l_list=[]
                    for ex,pos_t in zip(examples,positions.clamp_min(0).tolist()):
                        if ex.get('_swapped'):
                            z_list.append(feature_cache['z_teacher_swp'][pos_t])
                            if 'logits_teacher_swp' in feature_cache:
                                l_list.append(feature_cache['logits_teacher_swp'][pos_t])
                        else:
                            z_list.append(feature_cache['z_teacher'][pos_t])
                            if 'logits_teacher' in feature_cache:
                                l_list.append(feature_cache['logits_teacher'][pos_t])
                    target=torch.stack(z_list).to(device,non_blocking=True).float()
                    if l_list:
                        teacher_logits=torch.stack(l_list).to(device,non_blocking=True).float()
                else:
                    target=feature_cache['z_teacher'][positions.clamp_min(0)].to(device,non_blocking=True).float()
                    if 'logits_teacher' in feature_cache:
                        teacher_logits=feature_cache['logits_teacher'][positions.clamp_min(0)].to(device,non_blocking=True).float()
                kd_valid=kd_valid_cpu.to(device,non_blocking=True)
            accum=cfg['train']['gradient_accumulation']
            boundary=(bi+1)%accum==0 or bi+1==len(batches)
            with contextlib.nullcontext() if boundary or world==1 else model.no_sync():
                with autocast_context(device):
                    result=model(**model_inputs(batch))
                    v=loss_vectors(result,batch,cfg['family'],tau,target,kd_valid,teacher_logits)
                    extra_loss=None
                    if aux_cls_weight>0 and v['cls_label'] is not None:
                        extra_loss=aux_cls_weight*v['cls_label']
                    if presence_lambda>0 and v.get('presence_loss') is not None:
                        pres_term=presence_lambda*v['presence_loss']
                        extra_loss=pres_term if extra_loss is None else (extra_loss+pres_term)
                    if ordinal_lambda>0 and v.get('ordinal_loss') is not None:
                        ord_term=ordinal_lambda*v['ordinal_loss']
                        extra_loss=ord_term if extra_loss is None else (extra_loss+ord_term)
                    if side_presence_lambda>0 and v.get('side_presence_loss') is not None:
                        sp_term=side_presence_lambda*v['side_presence_loss']
                        extra_loss=sp_term if extra_loss is None else (extra_loss+sp_term)
                    backward_loss=backward_pair_sum(v['label'],v['auxiliary'],batch['pair_weight'],
                                                   strength,world,windows[bi//accum],extra_loss=extra_loss)
                loss_nonfinite|=~torch.isfinite(backward_loss.detach())
                scaler.scale(backward_loss).backward()
            if boundary:
                if bool(loss_nonfinite.item()):raise FloatingPointError('Non-finite loss in accumulation window.')
                loss_nonfinite.zero_()
                scaler.unscale_(optimizer)
                if not gradient_checked:
                    diag=gradient_diagnostics(model)
                    diag.update(epoch=epoch,attempted_update=attempted+1,rank=rank)
                    dump_json(output/f'gradient_diagnostics_rank{rank}.json',diag)
                    gradient_checked=all(diag[g]['all_finite'] and diag[g]['nonzero_tensors']>0 for g in ('lora','head'))
                max_gn=cfg['train']['max_grad_norm']
                last_lora_norm=float(torch.nn.utils.clip_grad_norm_(lora_params,max_gn,error_if_nonfinite=not scaler.is_enabled())) if lora_params else 0.0
                last_head_norm=float(torch.nn.utils.clip_grad_norm_(cls_head_params+scalar_params,max_gn,error_if_nonfinite=not scaler.is_enabled())) if (cls_head_params or scalar_params) else 0.0
                last_verb_norm=float(torch.nn.utils.clip_grad_norm_(verb_params,max_gn,error_if_nonfinite=not scaler.is_enabled())) if verb_params else 0.0
                previous_scale=scaler.get_scale();scaler.step(optimizer);scaler.update();attempted+=1
                if scaler.get_scale()>=previous_scale:
                    if math.isfinite(last_lora_norm):
                        lora_norms.append(last_lora_norm)
                        if last_lora_norm>max_gn:lora_clipped+=1
                    if math.isfinite(last_head_norm):
                        head_norms.append(last_head_norm)
                        if last_head_norm>max_gn:head_clipped+=1
                    if math.isfinite(last_verb_norm):
                        verb_norms.append(last_verb_norm)
                        if last_verb_norm>max_gn:verb_clipped+=1
                    scheduler.step();step+=1
                optimizer.zero_grad(set_to_none=True)
                if lora_soup_enabled and epochs>=3 and epoch==epochs and not mid_snap_taken and bi>=mid_batch_idx:
                    soup_snapshots.append(snapshot_trainable_weights(model))
                    mid_snap_taken=True
                    if rank==0:print(f'SOUP SNAPSHOT captured at e{epochs - 0.5:.1f} (step={step})',flush=True)
            stats.update(result,v,batch,examples,kd_valid_cpu,strength,tau,epoch,rank,step)
            if boundary and attempted%cfg['train']['logging_steps']==0:
                stats.flush()
                if rank==0:
                    means=stats.pair_sums.cpu().tolist()
                    pres_msg=(f' raw_pres={means[2]/max(stats.pairs,1):.5f} raw_ord={means[4]/max(stats.pairs,1):.5f}'
                              if cfg['family']=='pooling_nullsink_raokupper' else
                              f' raw_pres={means[2]/max(stats.pairs,1):.5f}' if cfg['family']=='pooling_nullsink' else
                              f' raw_ord={means[2]/max(stats.pairs,1):.5f}' if cfg['family'] in ('query_ordinal','query_raokupper') else '')
                    cls_msg=(f' cls_ce={means[3]/max(stats.pairs,1):.5f}' if aux_cls_weight>0 else '')
                    sc_msg=(f'/{current_lr("scalar"):.2e}' if use_scalar_group else '')
                    print(f'updates={step}/{attempted} label_ce={means[0]/max(stats.pairs,1):.5f} '
                          f'raw_aux={means[1]/max(stats.pairs,1):.5f}{pres_msg}{cls_msg} '
                          f'lora_gn={last_lora_norm:.3f} head_gn={last_head_norm:.3f} verb_gn={last_verb_norm:.3f} '
                          f'lr={current_lr("lora"):.2e}/{current_lr("head"):.2e}/{current_lr("verb"):.2e}{sc_msg}',flush=True)
        # Finish device stats/record train peak BEFORE evaluation resets memory counters.
        summary=stats.finish(strength,cfg['family'])
        train_phase=phase_end(cfg,device,'training',started,epoch=epoch)
        if summary['actual_gold_exposure']!=len(train_rows):raise AssertionError('Incorrect actual Gold exposure.')
        dump_jsonl(output/f'train_events_e{epoch}_rank{rank}.jsonl',stats.events)
        train_costs=gather(train_phase)
        record={'epoch':epoch,**summary,'optimizer_steps_per_epoch_expected':per_epoch,
            'attempted_optimizer_updates':attempted-epoch_attempted_start,
            'successful_optimizer_updates':step-epoch_step_start,
            'scaler_skipped_updates':(attempted-epoch_attempted_start)-(step-epoch_step_start),
            'actual_optimizer_step':step,'train_wall_seconds':max(x['seconds'] for x in train_costs),
            'lora_grad_norm_mean':float(np.mean(lora_norms)) if lora_norms else None,
            'lora_grad_norm_max':float(np.max(lora_norms)) if lora_norms else None,
            'head_grad_norm_mean':float(np.mean(head_norms)) if head_norms else None,
            'head_grad_norm_max':float(np.max(head_norms)) if head_norms else None,
            'verb_grad_norm_mean':float(np.mean(verb_norms)) if verb_norms else None,
            'verb_grad_norm_max':float(np.max(verb_norms)) if verb_norms else None,
            'lora_clipped_updates':lora_clipped,'head_clipped_updates':head_clipped,'verb_clipped_updates':verb_clipped,
            'last_lora_lr':current_lr('lora'),'last_head_lr':current_lr('head'),'last_verb_lr':current_lr('verb'),
            'resources':train_costs}
        head_mod = unwrapped(model).head
        if cfg['family'] in ('pooling_nullsink', 'pooling_nullsink_raokupper'):
            with torch.no_grad():
                nb_vals = head_mod.null_bias.detach().float().cpu().tolist()
                nk_norms = head_mod.null_keys.detach().float().norm(dim=-1).cpu().tolist()
                geom = {
                    'null_bias_by_aspect': {a: [round(nb_vals[i][0], 4), round(nb_vals[i][1], 4)] for i, a in enumerate(ASPECT_ORDER)},
                    'null_key_norm_by_aspect': {a: [round(nk_norms[i][0], 4), round(nk_norms[i][1], 4)] for i, a in enumerate(ASPECT_ORDER)},
                }
                if cfg['family'] == 'pooling_nullsink_raokupper':
                    c_vec = head_mod.center.detach().float().cpu().tolist()
                    hg_vec = F.softplus(head_mod.half_gap_raw.detach().float()).clamp_min(1e-4).cpu().tolist()
                    td_norm = float(head_mod.tie_delta.weight.detach().float().norm().item())
                    geom['ordinal_thresholds'] = {
                        a: {'center': round(c_vec[i], 4), 'half_gap': round(hg_vec[i], 4),
                            'b1': round(c_vec[i] + hg_vec[i], 4), 'b2': round(c_vec[i] - hg_vec[i], 4)}
                        for i, a in enumerate(ASPECT_ORDER)
                    }
                    geom['tie_delta_weight_l2'] = round(td_norm, 4)
                record['head_geometry'] = geom
        elif cfg['family'] in ('query_ordinal', 'query_raokupper'):
            with torch.no_grad():
                c_vec = head_mod.center.detach().float().cpu().tolist()
                hg_vec = F.softplus(head_mod.half_gap_raw.detach().float()).clamp_min(1e-4).cpu().tolist()
                geom = {
                    'ordinal_thresholds': {
                        a: {'center': round(c_vec[i], 4), 'half_gap': round(hg_vec[i], 4),
                            'b1': round(c_vec[i] + hg_vec[i], 4), 'b2': round(c_vec[i] - hg_vec[i], 4)}
                        for i, a in enumerate(ASPECT_ORDER)
                    }
                }
                if cfg['family'] == 'query_raokupper':
                    po_vec = head_mod.pres_offset.detach().float().cpu().tolist()
                    td_norm = float(head_mod.tie_delta.weight.detach().float().norm().item())
                    geom['pres_offset_by_aspect'] = {a: round(po_vec[i], 4) for i, a in enumerate(ASPECT_ORDER)}
                    geom['tie_delta_weight_l2'] = round(td_norm, 4)
                record['head_geometry'] = geom
        if lora_soup_enabled and epochs>=3 and epoch in (epochs-1,epochs):
            soup_snapshots.append(snapshot_trainable_weights(model))
            if rank==0:print(f'SOUP SNAPSHOT captured at e{epoch}.0 (count={len(soup_snapshots)})',flush=True)
        metric=evaluate_classifier(model,val_encoded,val_rows,cfg,device,rank,world,output,f'validation_e{epoch}')
        path=save_classifier(model,optimizer,scheduler,scaler,cfg,output,epoch,step,metric,key,initial,rank)
        record.update(validation_macro_class_f1=metric['f1_macro_class'],checkpoint=path)
        history.append(record)
        if best is None or metric['f1_macro_class']>=best['validation_macro_class_f1']:best=record
        if rank==0:
            dump_json(output/'training_history.json',history)
            print('EPOCH:',json.dumps(record),flush=True)
    if lora_soup_enabled and len(soup_snapshots)>=2:
        apply_weight_soup(model,soup_snapshots)
        soup_metric=evaluate_classifier(model,val_encoded,val_rows,cfg,device,rank,world,output,'validation_soup')
        soup_tag=f'soup_e{epochs-1}0_e{epochs-1}5_e{epochs}0'
        soup_path=save_classifier(model,optimizer,scheduler,scaler,cfg,output,soup_tag,step,soup_metric,key,initial,rank)
        soup_rec={'epoch':'soup','soup_checkpoints':[f'e{epochs-1}.0',f'e{epochs-1}.5',f'e{epochs}.0'][:len(soup_snapshots)],
                  'actual_optimizer_step':step,'actual_gold_exposure':len(train_rows),
                  'validation_macro_class_f1':soup_metric['f1_macro_class'],'checkpoint':soup_path}
        history.append(soup_rec)
        if best is None or soup_metric['f1_macro_class']>=best['validation_macro_class_f1']:best=soup_rec
        if rank==0:
            dump_json(output/'training_history.json',history)
            print('SOUP EPOCH:',json.dumps(soup_rec),flush=True)
        soup_snapshots.clear()
    if cfg.get('smoke',{}).get('enabled') and not gradient_checked:
        raise AssertionError('Smoke did not confirm finite/nonzero LoRA + head gradients.')
    policy=resolve_checkpoint_policy(cfg)
    int_history=[r for r in history if isinstance(r.get('epoch'),int)]
    chosen=int_history[-1] if policy=='last_epoch' else best
    result={'schema':ARTIFACT_SCHEMA,'source_hashes':source_dependencies(cfg,'training'),
        'training_key':key,'initialization_hash':initial,'stage':cfg['stage'],'variant':cfg['variant'],
        'run_name':cfg['run_name'],'selected_checkpoint':chosen['checkpoint'],'selected_epoch':chosen['epoch'],
        'selected_checkpoint_updates':chosen['actual_optimizer_step'],
        'checkpoint_selection_rule':policy,'best_checkpoint':best['checkpoint'],'best_epoch':best['epoch'],
        'optimizer_steps':step,'attempted_optimizer_updates':attempted,'scaler_skipped_updates':attempted-step,
        'history':history,'gold_exposure_by_epoch':[r['actual_gold_exposure'] for r in history],
        'selected_ids_hash':cfg['selection_hash'],'teacher_sha256':cfg['teacher_sha256'],
        'data_hash':cfg['full_train_hash'],'family':cfg['family'],'student_model':cfg['student_model'],
        'model_revision':cfg.get('model_revision'),'execution':model_execution_settings(cfg),
        'effective_batch_size':world*cfg['train']['batch_size']*cfg['train']['gradient_accumulation'],
        'training_settings':train_settings_key(cfg['train']),'gold_count':len(train_rows),'seed':cfg['seed'],
        'model_load':load_costs,'dimension':cfg['dimension'],'gradient_check_passed':gradient_checked,
        'tokenizer_hash':cfg['tokenizer_hash'],
        'template_hash':cfg['template_hash']}
    result['smoke'] = bool(cfg.get('smoke',{}).get('enabled'))
    result['objective_configuration'] = objective_configuration(cfg)
    result.update(kd_validity_policy=(feature_cache['metadata'].get('validity_policy',cfg.get('kd_validity_policy','all_selected'))
                                     if feature_cache else None),
                  kd_validity_hash=(digest({'ids':feature_cache['ids'].tolist(),'valid':feature_cache['kd_valid'].tolist()})
                                    if feature_cache else None))
    if rank==0:
        metadata_path=Path(chosen['checkpoint'])/'checkpoint_metadata.json'
        metadata=json.loads(metadata_path.read_text())
        metadata.update(selected_for_next_stage=True,checkpoint_selection_rule=policy,
                        trained_total_successful_updates=step,trained_total_attempted_updates=attempted)
        metadata['control_manifest']={k:v for k,v in result.items() if k not in {'history','model_load'}}
        dump_json(metadata_path,metadata)
        dump_json(completed,result)
    del model,optimizer,scheduler,scaler,params
    gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    sync()
    return result


def prepare_data(cfg, reference):
    """Reuse exact parent preprocessing, semantic mapping and evidence validators."""
    from datasets import load_dataset
    raw = load_dataset(cfg['dataset_path'])
    prepared = {}
    split_sources=[('train','train'),('val','validation')]
    if cfg.get('run_test',False) and not cfg.get('pilot',{}).get('enabled'):
        split_sources.append(('test','test'))
    for split,source in split_sources:
        prepared[split] = []
        for i, item in enumerate(raw[source]):
            row = make_row(i, item)
            row['gold_labels'] = {a: CLASS_NAMES[CLASS_TO_NUMERIC.index(numeric_gold(row[a]))]
                                  for a in ASPECT_ORDER}
            row['reviewer'] = str(item.get('profileName', ''))
            if not row['reviewer']:
                raise ValueError('Missing profileName: cannot verify reviewer-group pilot split.')
            prepared[split].append(row)
    train_hash = signature([r['sample_hash'] for r in prepared['train']])
    teacher_sha = file_sha(cfg['teacher_path'])
    if reference['teacher_sha256'] != teacher_sha or reference['data_hash'] != train_hash:
        raise ValueError('Fixed selection provenance does not match this Teacher/data. '
                         'Supply an explicit compatible selection manifest; do not silently reselect.')
    selected = sorted(reference['selected_high_ids'] + reference.get('selected_low_ids', []))
    if len(set(selected)) != len(selected):
        raise ValueError('Duplicate IDs in the fixed selection manifest.')
    by_id = {r['id']: r for r in prepared['train']}
    imported, rejected, chosen_raw, rejected_by_id = {}, Counter(), {}, {}
    for line in Path(cfg['teacher_path']).read_text().splitlines():
        rec = json.loads(line)
        row = by_id.get(rec.get('id'))
        if row is None:
            continue
        normalized, reason = validated_supervision(rec, row)
        if reason:
            rejected[reason] += 1
            rejected_by_id.setdefault(row['id'],set()).add(reason)
            continue
        priority, reasons, reason = teacher_priority(rec, row, normalized)
        if reason:
            rejected[reason] += 1
            rejected_by_id.setdefault(row['id'],set()).add(reason)
            continue
        previous = imported.get(row['id'])
        if previous is None or (previous['priority'] == 'low' and priority == 'high'):
            imported[row['id']] = {'supervision': normalized, 'priority': priority, 'reasons': reasons}
            chosen_raw[row['id']] = rec
    absent = [i for i in selected if i not in imported]
    if absent:
        raise ValueError(f'Fixed selected IDs failed the existing importer: {absent[:20]}.')
    high_ids = set(reference['selected_high_ids'])
    if any(imported[i]['priority'] != 'high' for i in high_ids):
        raise ValueError('A selected High record no longer has the expected effective priority.')
    # Data limits are smoke-only and applied AFTER verifying the full-data hash.
    full_train_rows = list(prepared['train'])
    for split in prepared:
        limit = cfg['data_limits'].get(split)
        if limit is not None:
            prepared[split] = prepared[split][:limit]
    actual_train = {r['id'] for r in prepared['train']}
    selected = [i for i in selected if i in actual_train]
    supervision = {i: imported[i]['supervision'] for i in selected}
    gold_k5_audit = None
    if cfg.get('gold_k5_mention_gating', False):
        supervision, gold_k5_audit = apply_gold_k5_gating_track_b(full_train_rows, prepared['train'], supervision)
    cfg.update(teacher_sha256=teacher_sha, selection_hash=digest(selected),
               full_train_hash=train_hash, selected_ids=selected)
    # Preserve actual importer decisions without forwarding audit fields to model input.
    decisions = [{'id': r['id'], 'sample_hash': r['sample_hash'],
                  'accepted': r['id'] in imported, 'selected': r['id'] in supervision,
                  'effective_priority': imported.get(r['id'], {}).get('priority'),
                  'priority_reasons': imported.get(r['id'], {}).get('reasons'),
                  'rejection_reasons': sorted(rejected_by_id.get(r['id'],[])),
                  'selection_reason': ('fixed_manifest_selected' if r['id'] in supervision else
                       'valid_not_in_fixed_selection' if r['id'] in imported else 'import_rejected_or_missing'),
                  'source_record_sha256': digest(chosen_raw[r['id']]) if r['id'] in chosen_raw else None}
                 for r in prepared['train']]
    if int(os.environ.get('RANK', 0)) == 0:
        dump_json(Path(cfg['output_dir'])/'fixed_selection.json', {
            **reference, 'actual_selected_ids': selected, 'selection_hash': cfg['selection_hash'],
            'smoke_limits': cfg['data_limits'], 'actual_gold_pairs': len(prepared['train']),
            'import_rejection_counts': dict(rejected)})
        dump_jsonl(Path(cfg['output_dir'])/'teacher_decisions.jsonl', decisions)
        if gold_k5_audit is not None:
            dump_json(Path(cfg['output_dir'])/'gold_k5_mention_gating.json', gold_k5_audit)
            print('GOLD-K5 MENTION GATING (Step 2.0):', json.dumps(gold_k5_audit), flush=True)
        print('FIXED SELECTION:', len(selected), '| Gold:', len(prepared['train']),
              '| Teacher SHA:', teacher_sha, '| data:', train_hash, flush=True)
    return prepared, supervision


def encoded_cache(cfg,tokenizer,rows,system,supervision,reader=False,include_selected=True,swapped=False):
    rank=int(os.environ.get('RANK',0))
    selected=set(cfg.get('selected_ids',supervision.keys())) if include_selected else set()
    fingerprint=digest({'schema':ARTIFACT_SCHEMA,'source_hashes':source_dependencies(cfg,'preprocessing'),
        'tokenizer':cfg['tokenizer_hash'],'system':system,'reader':reader,'family':cfg['family'],
        'include_selected':bool(include_selected),'swapped':bool(swapped),
        'gold_k5_mention_gating':bool(cfg.get('gold_k5_mention_gating', False)),
        'max_length':cfg['max_input_tokens'],'rows':[r['sample_hash'] for r in rows],
        'ids':[r['id'] for r in rows],'supervision':supervision,'selection':cfg['selection_hash']})
    path=Path(cfg['output_dir'])/'preprocessing'/f'v2_{fingerprint[:24]}.pt'
    started=time.perf_counter();built=False
    if rank==0 and not path.exists():
        result=[encode_pair(tokenizer,r,system,cfg['max_input_tokens'],
                supervision=supervision.get(r['id']),selected=r['id'] in selected,reader=reader,family=cfg['family']) for r in rows]
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(path.suffix+'.tmp')
        torch.save({'schema':ARTIFACT_SCHEMA,'fingerprint':fingerprint,'examples':result},tmp)
        tmp.replace(path)
        lengths=[len(x['input_ids']) for x in result]
        status=Counter(f'{ASPECT_ORDER[a]}/review_{side+1}/{x["alignment_status"][a][side]}'
                       for x in result if 'alignment_status' in x for a in range(4) for side in range(2))
        dump_json(path.with_suffix('.json'),{'schema':ARTIFACT_SCHEMA,'fingerprint':fingerprint,
            'source_hashes':source_dependencies(cfg,'preprocessing'),'records':len(rows),
            'alignment_status':dict(status),'preprocessing_seconds':time.perf_counter()-started,
            'input_tokens':{'median':float(np.median(lengths)) if lengths else None,
                            'p95':float(np.percentile(lengths,95)) if lengths else None,
                            'max':max(lengths,default=0)}})
        built=True
        print('PREPROCESS:',len(rows),'pairs | max tokens:',max(lengths,default=0),flush=True)
    sync()
    cached=torch.load(path,map_location='cpu',weights_only=False)
    if cached.get('schema')!=ARTIFACT_SCHEMA or cached.get('fingerprint')!=fingerprint:
        raise ValueError('Legacy/stale preprocessing cache; no implicit reuse.')
    cost={'phase':'preprocessing','rank':rank,'cache_status':'built' if built else 'reused',
          'key':fingerprint,'records':len(rows),'seconds':time.perf_counter()-started}
    root=Path(cfg['output_dir']);root.mkdir(parents=True,exist_ok=True)
    with (root/f'phase_costs_rank{rank}.jsonl').open('a') as handle:handle.write(json.dumps(cost)+'\n')
    return cached['examples']


@torch.no_grad()
def cache_reader_features(cfg,checkpoint,tokenizer,rows,supervision,system,reader_encoded=None,
                          rows_swp=None,supervision_swp=None,reader_encoded_swp=None):
    rank,world,device=distributed_context(cfg['num_gpus'])
    verify_reader_checkpoint(cfg,checkpoint)
    selected_rows=[r for r in rows if r['id'] in supervision]
    if not selected_rows:raise ValueError('No selected train IDs for feature cache.')
    ids=[r['id'] for r in selected_rows]
    cache_swp=(rows_swp is not None)
    meta=feature_metadata(cfg,checkpoint,selected_rows,supervision,system)
    if cache_swp:
        meta=dict(meta,dual_orientation_swap_cache=True)
    folder=Path(cfg['output_dir'])/'features';path=folder/f'v2_{cfg["variant"]}_{digest(meta)[:20]}.pt'
    if path.exists():
        started=time.perf_counter()
        payload=torch.load(path,map_location='cpu',weights_only=True)
        validate_feature_cache(payload,meta,ids)
        folder.parent.mkdir(parents=True,exist_ok=True)
        with (folder.parent/f'phase_costs_rank{rank}.jsonl').open('a') as handle:
            handle.write(json.dumps({'phase':'feature_cache_load','stage':cfg['stage'],
                'run':cfg['run_name'],'rank':rank,'seconds':time.perf_counter()-started,
                'cache_status':'reused','gpu_activity':False})+'\n')
        if rank==0:print('REUSE feature cache:',path,flush=True)
        return payload
    if reader_encoded is not None:
        by_id={ex['id']:ex for ex in reader_encoded}
        encoded=[]
        for row in selected_rows:
            ex=by_id[row['id']]
            expected=digest(supervision[row['id']]) if cfg['variant']=='B2' else None
            if ex['sample_hash']!=row['sample_hash'] or ex['input_evidence_hash']!=expected:
                raise ValueError('Reader encodings do not match selected inputs.')
            encoded.append(ex)
    else:
        encoded=encoded_cache(cfg,tokenizer,selected_rows,system,supervision if cfg['variant']=='B2' else {},reader=True)
    encoded_swp=None
    if cache_swp:
        sel_swp=[r for r in rows_swp if r['id'] in supervision]
        if [r['id'] for r in sel_swp]!=ids:
            raise ValueError('Swapped rows ID order mismatch for dual-orientation Reader cache.')
        if reader_encoded_swp is not None:
            by_id_swp={ex['id']:ex for ex in reader_encoded_swp}
            encoded_swp=[by_id_swp[row['id']] for row in sel_swp]
        else:
            encoded_swp=encoded_cache(cfg,tokenizer,sel_swp,system,
                (supervision_swp or {}) if cfg['variant']=='B2' else {},reader=True,swapped=True)
    started=phase_start(device)
    model=load_classifier(cfg,cfg['family'],device,checkpoint=checkpoint).eval()
    for param in model.parameters():param.requires_grad_(False)
    if any(p.requires_grad for p in model.parameters()):raise AssertionError('Reader is not frozen.')
    load_cost=phase_end(cfg,device,'model_load_cache_reader',started)
    collate=PairCollator(cfg['pad_token_id'],training=False,family=cfg['family'])
    def run_reader_pass(enc_list):
        local_out=[]
        shard=list(range(rank,len(ids),world))
        for start in range(0,len(shard),cfg['eval']['batch_size']):
            positions=shard[start:start+cfg['eval']['batch_size']]
            batch={k:v.to(device) for k,v in collate([enc_list[i] for i in positions]).items()}
            with autocast_context(device):out=model(**model_inputs(batch))
            cpu_z=out['z'].detach().cpu().half()
            cpu_logits=out['logits'].detach().cpu().half()
            for j,i in enumerate(positions):
                local_out.append((i,cpu_z[j],kd_validity(supervision[ids[i]],cfg.get('kd_validity_policy','all_selected')),cpu_logits[j]))
        merged_out=sorted([x for part in gather(local_out) for x in part],key=lambda x:x[0])
        if [x[0] for x in merged_out]!=list(range(len(ids))):raise ValueError('Reader cache shard join mismatch.')
        return merged_out
    started=phase_start(device)
    merged=run_reader_pass(encoded)
    merged_swp=run_reader_pass(encoded_swp) if cache_swp else None
    loads=gather(load_cost)
    payload={'metadata':meta,'ids':torch.tensor(ids),'z_teacher':torch.stack([x[1] for x in merged]),
             'kd_valid':torch.tensor([x[2] for x in merged],dtype=torch.bool),
             'logits_teacher':torch.stack([x[3] for x in merged])}
    if merged_swp is not None:
        payload['z_teacher_swp']=torch.stack([x[1] for x in merged_swp])
        payload['logits_teacher_swp']=torch.stack([x[3] for x in merged_swp])
    validate_feature_cache(payload,meta,ids)
    if rank==0:
        folder.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(path.suffix+'.tmp')
        torch.save(payload,tmp)
        tmp.replace(path)
    cache_cost=phase_end(cfg,device,'feature_caching',started,scope='frozen forward, shard merge and FP16 file write; excludes model load')
    costs=gather(cache_cost)
    if rank==0:
        probs=F.softmax(payload['logits_teacher'].float(),dim=-1)
        entropy=(-(probs*probs.clamp_min(1e-12).log()).sum(-1).mean(0)).tolist()
        gold_idx=torch.tensor([[CLASS_NAMES.index(r['gold_labels'][a]) for a in ASPECT_ORDER] for r in selected_rows])
        acc=(payload['logits_teacher'].argmax(-1)==gold_idx).float().mean(0).tolist()
        dump_json(path.with_suffix('.json'),{'metadata':meta,'selected_pairs':len(ids),
            'valid_aspects':payload['kd_valid'].sum(0).tolist(),
            'logits_teacher_cached':True,'none_placeholder':'[unquoted]',
            'reader_frozen_eval_feature_variance_per_aspect':payload['z_teacher'].float().var(0,unbiased=False).mean(-1).tolist(),
            'reader_cached_entropy_per_aspect':entropy,
            'reader_cached_train_accuracy_per_aspect':acc,
            'feature_variance_scope':'frozen Reader eval features on selected train pairs',
            'caching_costs':costs,'model_load':loads,'targets_frozen':True,
            'fp16_bytes':payload['z_teacher'].numel()*2+payload['logits_teacher'].numel()*2})
    del model
    gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    sync()
    return payload


def best_checkpoint(output_dir,run_name):
    completed=Path(output_dir)/run_name/'completed.json'
    if not completed.is_file():raise FileNotFoundError(f'Run Reader first: missing {completed}')
    result=json.loads(completed.read_text())
    if result.get('schema')!=ARTIFACT_SCHEMA:raise ValueError('Legacy Reader completion has no verified provenance.')
    return result['selected_checkpoint']


def test_best(cfg,completed,encoded,rows):
    rank,world,device=distributed_context(cfg['num_gpus'])
    started=phase_start(device)
    model=load_classifier(cfg,cfg['family'],device,completed['selected_checkpoint'])
    phase_end(cfg,device,'model_load_test',started)
    metric=evaluate_classifier(model,encoded,rows,cfg,device,rank,world,
                               Path(cfg['output_dir'])/cfg['run_name'],'test_selected')
    del model
    gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    sync()
    return metric


def assert_matched_comparison(completed,expected=None,strict=True):
    expected=expected or sorted({r.get('variant',str(i)) for i,r in enumerate(completed)})
    present=sorted({r.get('variant',str(i)) for i,r in enumerate(completed)})
    missing=sorted(set(expected)-set(present))
    fields=['initialization_hash','selected_ids_hash','effective_batch_size','training_settings',
            'gold_count','gold_exposure_by_epoch','seed','attempted_optimizer_updates',
            'student_model','model_revision','execution','dimension',
            'data_hash','teacher_sha256','tokenizer_hash','template_hash','checkpoint_selection_rule','source_hashes']
    audit_fields=['optimizer_steps','scaler_skipped_updates']
    absent={str(r.get('variant',i)):[k for k in fields+audit_fields if k not in r] for i,r in enumerate(completed)}
    absent={k:v for k,v in absent.items() if v}
    if absent:
        return {'status':'not_checked','present':present,'missing_controls':missing,'missing_metadata':absent}
    objectives=[]
    for r in completed:
        objective=r.get('objective_configuration')
        required={'kind','gold_weight'}
        if not r.get('stage','').startswith('reader'):
            if r.get('family') in ('pooling_nullsink','pooling_nullsink_raokupper'):
                required |= {'lambda','tau','presence_lambda'}
            else:
                required |= {'lambda','tau'} if r.get('family')=='pooling' else {'beta'}
        if not isinstance(objective,dict) or any(objective.get(k) is None for k in required):
            return {'status':'not_checked','reason':'missing objective configuration',
                    'present':present,'missing_controls':missing,'variant':r.get('variant')}
        objectives.append((r,objective))
    mismatches=[key for key in fields if len({digest(r[key]) for r in completed})>1]
    if len({digest(o['gold_weight']) for _,o in objectives})>1:
        mismatches.append('objective.gold_weight')
    for r,o in objectives:
        reader=r.get('stage','').startswith('reader')
        expected_kind=('gold_ce' if reader else 'pooling_nullsink_guide' if r.get('family') in ('pooling_nullsink','pooling_nullsink_raokupper')
                       else 'pooling_guide' if r.get('family')=='pooling' else 'feature_kd')
        if o['kind']!=expected_kind:mismatches.append('objective.kind')
        for key in set(o)-{'kind'}:
            if not isinstance(o[key],(int,float)) or not math.isfinite(o[key]):
                mismatches.append('objective.'+key)
        if not reader:
            if r.get('variant')=='A0' and o['lambda']!=0:mismatches.append('objective.A0.lambda')
            if r.get('variant')=='A0' and r.get('family') in ('pooling_nullsink','pooling_nullsink_raokupper') and o.get('presence_lambda',0)!=0:
                mismatches.append('objective.A0.presence_lambda')
            if r.get('variant')=='B0' and o['beta']!=0:mismatches.append('objective.B0.beta')
    for variants,keys in [({'A1','A2'},('lambda','tau')),({'B1','B2'},('beta',))]:
        treatment=[(r,o) for r,o in objectives if r.get('stage')=='student' and r.get('variant') in variants]
        if {r['variant'] for r,_ in treatment}==variants:
            req_keys = keys + (('presence_lambda',) if variants=={'A1','A2'} and treatment[0][0].get('family') in ('pooling_nullsink','pooling_nullsink_raokupper') else ())
            for key in req_keys:
                if any(o.get(key)!=treatment[0][1].get(key) for _,o in treatment):mismatches.append('objective.'+key)
    kd=[r for r in completed if r.get('stage')=='student' and r.get('family') in ('query','query_ordinal','query_raokupper') and r.get('variant') in {'B1','B2'}]
    if len({r['variant'] for r in kd})>=2:
        for key in ('kd_validity_policy','kd_validity_hash'):
            if any(key not in r for r in kd):
                return {'status':'not_checked','reason':'missing KD validity provenance','present':present,'missing_controls':missing}
            if len({digest(r[key]) for r in kd})>1:mismatches.append(key)
    readers=[r for r in completed if r.get('stage')=='reader']
    reader_selection=None
    if len({r['variant'] for r in readers})>=2:
        for key in ('selected_epoch','selected_checkpoint_updates'):
            if any(key not in r for r in readers):
                return {'status':'not_checked','reason':'missing selected Reader budget','present':present,'missing_controls':missing}
            if (key=='selected_epoch' and readers[0]['checkpoint_selection_rule']=='last_epoch'
                    and len({digest(r[key]) for r in readers})>1):mismatches.append(key)
        reader_selection={
            'policy':readers[0]['checkpoint_selection_rule'],
            'selected_epoch_by_variant':{r['variant']:r['selected_epoch'] for r in readers},
            'selected_updates_by_variant':{r['variant']:r['selected_checkpoint_updates'] for r in readers},
            'selected_checkpoint_budget_matched':len({r['selected_checkpoint_updates'] for r in readers})==1}
    report={'status':'mismatch' if mismatches else 'incomplete' if missing or len(present)<2 else 'matched',
            'present':present,'expected':expected,'missing_controls':missing,'mismatched_fields':mismatches,
            'optimizer_steps_by_variant':{r.get('variant',str(i)):r['optimizer_steps'] for i,r in enumerate(completed)},
            'scaler_skipped_updates_by_variant':{r.get('variant',str(i)):r['scaler_skipped_updates'] for i,r in enumerate(completed)},
            'note':'Training keys/variants may differ. Attempted update budgets must match; FP16 GradScaler skips are audited per variant. A1/A2 must match lambda/tau (+presence_lambda for V8.1); B1/B2 must match beta; A0/B0 auxiliary is zero.'}
    if reader_selection is not None:
        report['reader_checkpoint_selection']=reader_selection
        if reader_selection['policy']=='best_validation':
            report['note']+=' Reader total training budgets and selection policies must match; validation-selected checkpoint epochs/updates may differ and are reported separately.'
    if mismatches and strict:raise AssertionError('Unmatched comparison: '+', '.join(mismatches))
    return report



def collect_control_manifests(cfg):
    report_path=Path(cfg['output_dir'])/'control_comparison_v2.json'
    previous=json.loads(report_path.read_text()) if report_path.exists() else {}
    entries={}
    smoke=bool(cfg.get('smoke',{}).get('enabled'))
    def same_scope(rec,path):
        # A smoke run lives under OUTPUT_DIR/smoke31. Do not accidentally mix its
        # 31-pair budget into a later full-data comparison in the parent folder.
        return bool(rec.get('smoke','smoke31' in Path(path).parts))==smoke
    for entry in previous.get('records',[]):
        rec=entry['record']
        if same_scope(rec,entry['path']):
            entries[(rec['stage'],rec['variant'],rec['training_key'])]=entry
    unverified=previous.get('unverified',[])
    roots=[Path(cfg['output_dir'])]+[Path(x) for x in cfg.get('control_results_paths',[])]
    for root in roots:
        files=[root] if root.is_file() else sorted(root.rglob('completed.json'))+sorted(root.rglob('checkpoint_metadata.json'))
        for path in files:
            rec=json.loads(path.read_text())
            if path.name=='checkpoint_metadata.json':
                if 'control_manifest' not in rec:
                    if root==path:unverified.append({'path':str(path),'reason':'no completed control manifest in checkpoint'})
                    continue
                rec=rec['control_manifest']
            if rec.get('family')!=cfg['family']:continue
            if not same_scope(rec,path):continue
            if rec.get('schema')!=ARTIFACT_SCHEMA or not rec.get('source_hashes'):
                unverified.append({'path':str(path),'reason':'legacy/missing source provenance'});continue
            if rec.get('stage')=='reader_pilot':continue
            identity=(rec['stage'],rec['variant'],rec['training_key'])
            entries[identity]={'path':str(path),'record':rec}
    conflicts=[]
    for stage,variant in sorted({key[:2] for key in entries}):
        matching=[entry for key,entry in entries.items() if key[:2]==(stage,variant)]
        if len(matching)>1:
            conflicts.append({'stage':stage,'variant':variant,'paths':[x['path'] for x in matching],
                              'reason':'distinct training configurations for one control; separate experiment roots'})
    groups={'student':['A0','A1','A2']} if cfg['family'] in ('pooling','pooling_nullsink','pooling_nullsink_raokupper') else {'reader':['B1','B2'],'student':['B0','B1','B2']}
    report={'schema':ARTIFACT_SCHEMA,'groups':{},'unverified':list({digest(x):x for x in unverified}.values()),
            'conflicts':conflicts,'records':list(entries.values()),
            'smoke':smoke,
            'sources':[x['path'] for x in entries.values()],
            'scope':'Completed manifests only; not a claim about proposed/unrun settings.'}
    for stage,expected in groups.items():
        group=[entry['record'] for (s,v,_),entry in entries.items() if s==stage and v in expected]
        report['groups'][stage]=assert_matched_comparison(group,expected,strict=False)
    dump_json(report_path,report)
    if conflicts or any(r['status']=='mismatch' for r in report['groups'].values()):
        raise AssertionError('Control comparison mismatch; see control_comparison_v2.json. Original manifests preserved.')
    return report




def reader_stage_config(cfg,variant,pilot=False):
    train=dict(cfg['reader_train'])
    if pilot:train['epochs']=cfg['pilot']['epochs']
    return {**cfg,'train':train,'stage':'reader_pilot' if pilot else 'reader','variant':variant,
            'run_name':('pilot_' if pilot else 'reader_')+variant,'beta':0.0}


def verify_reader_checkpoint(cfg,checkpoint):
    metadata=json.loads((Path(checkpoint)/'checkpoint_metadata.json').read_text())
    checks={'schema':ARTIFACT_SCHEMA,'run_name':cfg['run_name'],'architecture':cfg['family'],
            'source_hashes':source_dependencies(cfg,'training'),
            'selection_hash':cfg['selection_hash'],'teacher_sha256':cfg['teacher_sha256'],
            'data_hash':cfg['full_train_hash'],'tokenizer_hash':cfg['tokenizer_hash'],
            'template_hash':cfg['template_hash'],'student_model':cfg['student_model'],'seed':cfg['seed'],
            'dimension':cfg['dimension'],'training_settings':train_settings_key(cfg['train']),
            'num_gpus':cfg['num_gpus'],'execution':model_execution_settings(cfg),
            'model_revision':cfg.get('model_revision'),
            'checkpoint_selection_rule':resolve_checkpoint_policy(cfg)}
    for field,expected in checks.items():
        if metadata.get(field)!=expected:raise ValueError(f'Reader checkpoint provenance mismatch: {field}')
    if not metadata.get('selected_for_next_stage'):
        raise ValueError('Reader checkpoint was not selected by its declared policy.')
    if resolve_checkpoint_policy(cfg)=='last_epoch' and metadata['epoch']!=cfg['train']['epochs']:
        raise ValueError('Reader selected checkpoint is not the declared final epoch.')
    return metadata


def run_reader_pilot(cfg,rows,supervision,system,rank,world,device):
    train,holdout=group_holdout(rows,cfg['pilot']['holdout_fraction'],cfg['seed'])
    selected=[r for r in holdout if r['id'] in supervision]
    nonselected=[r for r in holdout if r['id'] not in supervision]
    summary={'scope':'internal_train_reviewer_holdout','not_deployment_score':True,
             'train_ids':[r['id'] for r in train],'holdout_ids':[r['id'] for r in holdout],
             'selected_holdout_count':len(selected),'nonselected_holdout_count':len(nonselected),'variants':{}}
    controls=[]
    for variant in ('B1','B2'):
        current=reader_stage_config(cfg,variant,pilot=True)
        current['evaluation_scope']='internal_train_holdout_no_evidence'
        train_sup=supervision if variant=='B2' else {}
        train_encoded=encoded_cache(current,TOKENIZER,train,system,train_sup,reader=True,include_selected=True)
        val_encoded=encoded_cache(current,TOKENIZER,holdout,system,{},reader=True,include_selected=False)
        completed=train_classifier(current,train_encoded,train,val_encoded,holdout);controls.append(completed)
        started=phase_start(device)
        model=load_classifier(current,current['family'],device,completed['selected_checkpoint']).eval()
        phase_end(current,device,'model_load_reader_pilot',started)
        results={}
        scopes=[('selected_no_evidence',selected,{},False),('nonselected_no_evidence',nonselected,{},False)]
        if variant=='B2':scopes.append(('selected_with_evidence',selected,supervision,True))
        for name,cohort,evidence,privileged in scopes:
            encoded=encoded_cache(current,TOKENIZER,cohort,system,evidence,reader=True,include_selected=bool(evidence)) if cohort else []
            results[name]=evaluate_classifier(model,encoded,cohort,
                {**current,'evaluation_scope':'internal_train_holdout_'+name},device,rank,world,
                Path(cfg['output_dir'])/current['run_name'],name,privileged_diagnostic=privileged)
        summary['variants'][variant]={'selected_checkpoint':completed['selected_checkpoint'],
                                     'selection_rule':completed['checkpoint_selection_rule'],'metrics':results}
        del model
        gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
    summary['controls']=assert_matched_comparison(controls,['B1','B2'])
    if rank==0:dump_json(Path(cfg['output_dir'])/'reader_pilot_summary.json',summary)
    return summary


def worker_main(cfg,reference,system):
    global TOKENIZER
    from transformers import AutoConfig,AutoTokenizer
    from importlib.metadata import version,PackageNotFoundError
    rank,world,device=distributed_context(cfg['num_gpus'])
    cfg=dict(cfg)
    cfg['source_hashes']=source_provenance(require_adapter=cfg.get('require_adapter_source',False))
    model_config=AutoConfig.from_pretrained(cfg['student_model'])
    cfg['model_revision']=getattr(model_config,'_commit_hash',None)
    packages={}
    for name in ('torch','transformers','peft','bitsandbytes','accelerate','tokenizers'):
        try:packages[name]=version(name)
        except PackageNotFoundError:packages[name]=None
    import platform
    packages.update(python=platform.python_version(),unicode_database=unicodedata.unidata_version)
    cfg['packages']=packages
    TOKENIZER=AutoTokenizer.from_pretrained(cfg['student_model'],use_fast=True,revision=cfg['model_revision'])
    if not TOKENIZER.is_fast:raise ValueError('Fast tokenizer with offsets required.')
    if TOKENIZER.pad_token_id is None:TOKENIZER.pad_token=TOKENIZER.eos_token
    cfg.update(pad_token_id=TOKENIZER.pad_token_id,
        tokenizer_hash=digest({'backend':TOKENIZER.backend_tokenizer.to_str(),'chat_template':TOKENIZER.chat_template,
                               'special_tokens':TOKENIZER.special_tokens_map}),template_hash=digest(system))
    rows,supervision=prepare_data(cfg,reference)
    if rank==0:
        dump_json(Path(cfg['output_dir'])/'source_provenance_v2.json',cfg['source_hashes'])
        print('Artifact schema v2: legacy caches/checkpoints are not implicitly reused; old files are retained.',flush=True)
    if cfg['family'] in ('query','query_ordinal','query_raokupper') and cfg['pilot']['enabled']:
        run_reader_pilot(cfg,rows['train'],supervision,system,rank,world,device)
    else:
        ordinary={split:encoded_cache(cfg,TOKENIZER,cohort,system,supervision if split=='train' else {},
                                      include_selected=(split=='train'))
                  for split,cohort in rows.items()}
        use_swap_aug=bool(cfg.get('student_train',cfg.get('train',{})).get('swap_augmentation',False)
                          or cfg.get('reader_train',{}).get('swap_augmentation',False))
        train_rows_swp=([swap_train_row_track_b(r) for r in rows['train']] if use_swap_aug else None)
        supervision_swp=(swap_supervision_track_b(supervision) if use_swap_aug else None)
        ordinary_train_swp=(encoded_cache(cfg,TOKENIZER,train_rows_swp,system,supervision_swp,
                                          include_selected=True,swapped=True) if use_swap_aug else None)
        if cfg['family'] in ('pooling','pooling_nullsink','pooling_nullsink_raokupper'):
            for variant in cfg['variants']:
                if variant not in {'A0','A1','A2'}:raise ValueError('V8/V8.1/V8.2 variants: A0/A1/A2.')
                guide_cfg={**cfg['guide'],'lambda':0.0 if variant=='A0' else cfg['guide']['lambda']}
                if cfg['family'] in ('pooling_nullsink','pooling_nullsink_raokupper'):
                    guide_cfg['presence_lambda']=0.0 if variant=='A0' else cfg['guide'].get('presence_lambda',0.25)
                current={**cfg,'stage':'student','variant':variant,'run_name':variant,'guide':guide_cfg}
                train=ordinary['train']
                if variant=='A2':
                    train=[dict(ex,evidence_mask=random_span_mask(ex['review_mask'],ex['evidence_mask'],
                             ex['evidence_valid'],cfg['seed'],ex['id'])) for ex in train]
                completed=train_classifier(current,train,rows['train'],ordinary['val'],rows['val'],
                                           train_encoded_swp=ordinary_train_swp if variant!='A2' else None)
                if cfg.get('run_test',False):test_best(current,completed,ordinary['test'],rows['test'])
        else:
            for variant in cfg['variants']:
                if variant not in {'B0','B1','B2'}:raise ValueError('V9 variants: B0/B1/B2.')
                cache=None;reader_encoded=None;reader_encoded_swp=None
                if variant!='B0':
                    reader_cfg=reader_stage_config(cfg,variant)
                    reader_swap=bool(reader_cfg['train'].get('swap_augmentation',False))
                    if 'reader' in cfg['stages']:
                        reader_encoded=encoded_cache(reader_cfg,TOKENIZER,rows['train'],system,
                            supervision if variant=='B2' else {},reader=True,include_selected=True)
                        if reader_swap:
                            reader_encoded_swp=encoded_cache(reader_cfg,TOKENIZER,train_rows_swp,system,
                                supervision_swp if variant=='B2' else {},reader=True,include_selected=True,swapped=True)
                        validation=encoded_cache(reader_cfg,TOKENIZER,rows['val'],system,{},reader=True,include_selected=False)
                        train_classifier(reader_cfg,reader_encoded,rows['train'],validation,rows['val'],
                                         train_encoded_swp=reader_encoded_swp)
                    if 'cache' in cfg['stages'] or 'student' in cfg['stages']:
                        checkpoint=cfg['reader_checkpoint_paths'].get(variant) or best_checkpoint(cfg['output_dir'],'reader_'+variant)
                        verify_reader_checkpoint(reader_cfg,checkpoint)
                        student_swap=bool(cfg['student_train'].get('swap_augmentation',False))
                        cache=cache_reader_features(reader_cfg,checkpoint,TOKENIZER,rows['train'],supervision,system,
                                                    reader_encoded=reader_encoded,
                                                    rows_swp=train_rows_swp if student_swap else None,
                                                    supervision_swp=supervision_swp if student_swap else None,
                                                    reader_encoded_swp=reader_encoded_swp if student_swap else None)
                if 'student' in cfg['stages']:
                    current={**cfg,'train':cfg['student_train'],'stage':'student','variant':variant,
                             'run_name':'student_'+variant,'beta':0.0 if variant=='B0' else cfg['beta']}
                    completed=train_classifier(current,ordinary['train'],rows['train'],ordinary['val'],rows['val'],cache,
                                               train_encoded_swp=ordinary_train_swp if current['train'].get('swap_augmentation',False) else None)
                    if cfg.get('run_test',False):test_best(current,completed,ordinary['test'],rows['test'])
                del cache
        sync()
        manifest_err = None
        if rank==0:
            try:
                collect_control_manifests(cfg)
            except Exception as exc:
                manifest_err = f'{type(exc).__name__}: {exc}'
        errs = [e for e in gather(manifest_err) if e]
        if errs:
            raise AssertionError(errs[0])
    sync()
    if torch.distributed.is_initialized():torch.distributed.destroy_process_group()

