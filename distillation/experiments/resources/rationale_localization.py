"""V3.2/V3.3: V3.1 generative objectives plus weak evidence localization.

The pretrained CausalLM/LM head remains the sole label predictor. The auxiliary
head consumes the final decoder states from the SAME label-task forward.
"""
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F

if 'validate_span_record' not in globals():
    try:
        from .evidence_source_spans import (ASPECT_ORDER, ALIGNMENT_POLICY, build_source_spans,
            content_hash, file_hash, infer_gold_k5_review_mentions, validate_span_record,
            write_span_artifacts, teacher_source_snapshots)
    except ImportError:
        from evidence_source_spans import (ASPECT_ORDER, ALIGNMENT_POLICY, build_source_spans,
            content_hash, file_hash, infer_gold_k5_review_mentions, validate_span_record,
            write_span_artifacts, teacher_source_snapshots)

LOCALIZATION_REVISION = 'generation_localization_v1'


def native_compute_dtype():
    if not torch.cuda.is_available():
        return torch.float32
    if torch.cuda.get_device_capability()[0] < 8:
        return torch.float16
    try:
        native = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # Older PyTorch: capability >=8 is already required.
        native = torch.cuda.is_bf16_supported()
    return torch.bfloat16 if native else torch.float16


def rendered_review_regions(prompt, user, row):
    """Locate only the actual user pair, never a few-shot or the other side."""
    source1, source2 = row['reviewText_1'], row['reviewText_2']
    pair_text = f'Review 1:\n{source1}\n\nReview 2:\n{source2}'
    if row['input'] != pair_text:
        raise ValueError('Localization requires original, unshortened review text; Gold pair is not dropped.')
    # Last exact complete user turn is the real request; review strings may repeat.
    user_start = prompt.rfind(user)
    if user_start < 0 or user.count(pair_text) != 1:
        raise ValueError('Cannot locate the actual complete user turn/pair in rendered chat.')
    pair_start = user_start + user.index(pair_text)
    start1 = pair_start + len('Review 1:\n')
    start2 = start1 + len(source1) + len('\n\nReview 2:\n')
    regions = [(start1, start1 + len(source1)), (start2, start2 + len(source2))]
    if any(prompt[s:e] != source for (s, e), source in zip(regions, (source1, source2))):
        raise ValueError('Rendered review offsets do not reproduce original reviews.')
    return regions


def full_sequence_encoding(tok, system, user, target, chat_render, max_input, max_total, group):
    """All offsets and response masks come from one full rendered target encoding."""
    if not getattr(tok, 'is_fast', False):
        raise ValueError('Localization requires a fast tokenizer with original-text offsets.')
    prompt = chat_render(tok, system, user)
    full = prompt + target + (tok.eos_token or '')
    encoded = tok(full, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
    ids, offsets = encoded['input_ids'], encoded['offset_mapping']
    boundary = len(prompt)
    if any(s < boundary < e for s, e in offsets):
        raise ValueError('A full-target token crosses the input/response boundary; cannot mask safely.')
    response = next((i for i, (s, e) in enumerate(offsets) if s >= boundary and e > s), None)
    if response is None or response == 0:
        raise ValueError('Missing/nonseparable response boundary in full target.')
    # Verification only. The positions/masks above are never inferred by adding
    # independently tokenized text lengths. Fail rather than silently retokenize.
    prefix_ids = tok(prompt, add_special_tokens=False, truncation=False)['input_ids']
    if ids[:response] != prefix_ids:
        raise ValueError('Full-sequence input prefix differs from generation prefix.')
    if response > max_input or len(ids) > max_total:
        raise ValueError(f'No truncation: input={response}/{max_input}, total={len(ids)}/{max_total}.')
    return {'input_ids': ids, 'attention_mask': [1] * len(ids),
            'labels': [-100] * response + ids[response:],
            'group_ids': [0] * response + [group] * (len(ids) - response),
            'prefix_end_index': response - 1, 'offsets': offsets, 'rendered': full,
            'prompt': prompt, 'label_token_count': len(ids) - response if group == 1 else 0,
            'aux_token_count': len(ids) - response if group == 2 else 0}


def source_token_targets(encoded, regions, sidecar, row, special_ids=()):
    size = len(encoded['input_ids'])
    sides = [0] * size
    targets = [[0.0] * 4 for _ in range(size)]
    valid = [[False] * 4 for _ in range(2)]
    reasons = [[None] * 4 for _ in range(2)]
    text, offsets = encoded['rendered'], encoded['offsets']
    specials = set(special_ids)
    for index, ((start, end), token_id) in enumerate(zip(offsets, encoded['input_ids'])):
        if index > encoded['prefix_end_index'] or end <= start or token_id in specials:
            continue
        for side, (left, right) in enumerate(regions, 1):
            a, b = max(start, left), min(end, right)
            if a >= b:
                continue
            # A token may include leading whitespace before the review, but must
            # never include a heading, delimiter, or another review's characters.
            if text[start:a].strip() or text[b:end].strip():
                continue
            sides[index] = side
    for side, (left, right) in enumerate(regions, 1):
        for aspect_index, aspect in enumerate(('appearance', 'aroma', 'palate', 'taste')):
            group = sidecar['aspects'][aspect][f'review_{side}']
            if not sidecar['selected_for_auxiliary']:
                reasons[side - 1][aspect_index] = 'pair_not_selected'
                continue
            if group['alignment_status'] != 'valid':
                reasons[side - 1][aspect_index] = group['ignore_reason'] or group['alignment_status']
                continue
            spans = [(left + s['start'], left + s['end']) for s in group['merged_spans']]
            positive, covered = [], set()
            problem = None
            for index, (start, end) in enumerate(offsets):
                if sides[index] != side:
                    continue
                wanted = {j for a, b in spans for j in range(max(start, a), min(end, b))}
                if not wanted:
                    continue
                # If a token mixes an evidence word with a different word, there
                # is no honest token-level target. Ignore the group, not Gold.
                extra = [text[j] for j in range(max(start, left), min(end, right))
                         if j not in wanted and not text[j].isspace()]
                if any(char.isalnum() for char in extra):
                    problem = 'token_crosses_evidence_word_boundary'
                    break
                positive.append(index)
                covered.update(wanted)
            required = {j for a, b in spans for j in range(a, b) if not text[j].isspace()}
            if problem or not positive or not required.issubset(covered):
                reasons[side - 1][aspect_index] = problem or 'span_not_fully_covered_by_review_tokens'
                continue
            valid[side - 1][aspect_index] = True
            for index in positive:
                targets[index][aspect_index] = 1.0
    return {'review_side_ids': sides, 'localization_targets': targets,
            'localization_valid': valid, 'localization_ignore_reasons': reasons}


def compute_label_token_weights(encoded, target, selective_cfg):
    """Rho-1 style selective token weighting on the 4 decision values vs deterministic boilerplate.

    Includes the '=' boundary inside group 1 so Qwen3 BPE decision tokens ('=R', '=S', '=')
    are weighted symmetrically across all 4 classes (R1, R2, SAME, MISSING), while only the
    deterministic aspect names ('appearance', ' aroma', ' palate', ' taste') and EOS get bp_w.
    """
    size = len(encoded['input_ids'])
    if not selective_cfg or not selective_cfg.get('enabled', False):
        return None
    dec_w = float(selective_cfg.get('decision_weight', 1.0))
    bp_w = float(selective_cfg.get('boilerplate_weight', 0.25))
    if not (math.isfinite(dec_w) and math.isfinite(bp_w) and dec_w > 0 and bp_w >= 0):
        raise ValueError('Invalid selective token loss weights.')
    boundary = len(encoded['prompt'])
    spans = [(boundary + m.start(1), boundary + m.end(1))
             for m in re.finditer(r'(?:appearance|aroma|palate|taste)(=(?:R1|R2|SAME|MISSING))', target)]
    if len(spans) != 4:
        raise ValueError(f'Expected 4 label decision spans in target, found {len(spans)}: {target!r}')
    weights = [0.0] * size
    for i, ((s, e), lab) in enumerate(zip(encoded['offsets'], encoded['labels'])):
        if lab == -100:
            continue
        is_decision = any(s < sp_e and e > sp_s for sp_s, sp_e in spans)
        weights[i] = dec_w if is_decision else bp_w
    return weights


ORDINAL_CLASS_MAP = {'R1': 0, 'R2': 1, 'SAME': 2, 'MISSING': 3}


def extract_label_eq_positions(encoded, target):
    """Locate the 4 causal aspect-name readout positions strictly BEFORE '=' (zero BPE label leakage).

    In Qwen3 BPE, '=R'/'=S' are merged while '=MISSING' splits into '=' + 'MISS' + 'ING'.
    Reading the last token of each aspect name strictly before '=' guarantees the exact same
    causal readout token across all 4 gold classes (R1, R2, SAME, MISSING), with zero leakage.
    """
    boundary = len(encoded['prompt'])
    offsets = encoded['offsets']
    labels = encoded['labels']
    eq_positions, gold_classes = [], []
    for aspect in ASPECT_ORDER:
        match = re.search(rf'\b{aspect}=(R1|R2|SAME|MISSING)\b', target)
        if match is None:
            raise ValueError(f'Missing {aspect} label in target: {target!r}')
        eq_char = boundary + match.start(1) - 1
        aspect_last_char = eq_char - 1
        readout_tok = next((i for i, (s, e) in enumerate(offsets) if s <= aspect_last_char < e), None)
        if readout_tok is None or readout_tok <= 0:
            raise ValueError(f'Cannot locate causal aspect readout token for {aspect} at char {aspect_last_char}.')
        if offsets[readout_tok][1] > eq_char or labels[readout_tok] == -100:
            raise ValueError(
                f'Unsafe ordinal readout token for {aspect}: offset={offsets[readout_tok]} vs eq_char={eq_char}.'
            )
        eq_positions.append(readout_tok)
        gold_classes.append(ORDINAL_CLASS_MAP[match.group(1)])
    return eq_positions, gold_classes


def apply_gold_k5_gating_track_a(rows, supervision, by_id, selected_set, review_mentions):
    """Side-Level Gold-K5 Mention Gating for Track A (Step 2.0).

    - When m_{i,a} == False (Gold K5 proves review i does NOT mention aspect a) and Teacher
      extracted a span/quote: drop the hallucinated localization span AND replace the quote
      with 'NONE' in the gated supervision used for [RATIONALE] generation.
    - When m_{i,a} == True (Gold K5 proves review i DOES mention aspect a) and Teacher wrote
      'NONE': tag the side with ignore_reason='gold_k5_mentioned_teacher_false_none' so its
      'NONE' token(s) in [RATIONALE] are masked to -100 (0 false-negative gradient).
    Returns deep-copied gated supervision, deep-copied gated by_id sidecar map, and audit stats.
    """
    import copy
    gated_sup = {}
    gated_by_id = {}
    stats = {
        'selected_gated_hallucinations': 0,
        'selected_masked_false_none': 0,
        'selected_masked_false_none_active_pair': 0,
        'selected_masked_false_none_missing_pair': 0,
        'by_aspect': {
            a: {'gated_hallucinations': 0, 'masked_false_none': 0}
            for a in ASPECT_ORDER
        },
    }
    for row in rows:
        pid = row['id']
        is_sel = pid in selected_set
        prof = str(row.get('profileName') or row.get('reviewer') or f'__row_{pid}')
        rec = copy.deepcopy(by_id[pid])
        cand = copy.deepcopy(supervision[pid]) if pid in supervision else None
        for aspect in ASPECT_ORDER:
            pair_miss = f'{aspect}=MISSING' in str(row.get('gold', ''))
            for side in (1, 2):
                r_txt = str(row[f'reviewText_{side}'])
                is_m = review_mentions.get((prof, r_txt, aspect), -1)
                group = rec['aspects'][aspect][f'review_{side}']
                group['gold_k5_mentioned'] = is_m
                if is_m == -1:
                    continue  # UNKNOWN must neither clear spans nor mask false NONE.
                ev_str = cand['supervision'][aspect][f'review_{side}'] if cand is not None else 'NONE'
                if not is_m and (group['alignment_status'] == 'valid' or (isinstance(ev_str, str) and ev_str.strip().upper() != 'NONE')):
                    if is_sel:
                        stats['selected_gated_hallucinations'] += 1
                        stats['by_aspect'][aspect]['gated_hallucinations'] += 1
                    group['alignment_status'] = 'NONE'
                    group['ignore_reason'] = 'gold_k5_unmentioned_teacher_hallucination'
                    group['spans'] = []
                    group['merged_spans'] = []
                    group['canonical_evidence'] = 'NONE'
                    if cand is not None:
                        cand['supervision'][aspect][f'review_{side}'] = 'NONE'
                elif is_m and (group['alignment_status'] == 'NONE' or (isinstance(ev_str, str) and ev_str.strip().upper() == 'NONE')):
                    if is_sel:
                        stats['selected_masked_false_none'] += 1
                        stats['by_aspect'][aspect]['masked_false_none'] += 1
                        if pair_miss:
                            stats['selected_masked_false_none_missing_pair'] += 1
                        else:
                            stats['selected_masked_false_none_active_pair'] += 1
                    group['ignore_reason'] = 'gold_k5_mentioned_teacher_false_none'
        gated_by_id[pid] = rec
        if cand is not None:
            gated_sup[pid] = cand
    return gated_sup, gated_by_id, stats


def mask_false_none_in_auxiliary(auxiliary, target, sidecar):
    """Mask 'NONE' value token(s) to -100 on sides where Gold K5 proves m_{i,a} == True."""
    boundary = len(auxiliary['prompt'])
    offsets = auxiliary['offsets']
    labels = auxiliary['labels']
    masked_spans = []
    pos = 0
    for line in target.split('\n'):
        for aspect in ASPECT_ORDER:
            m = re.fullmatch(re.escape(aspect) + r': Review 1: (.*?) \| Review 2: (.*)', line)
            if m is None:
                continue
            for side in (1, 2):
                group = sidecar['aspects'][aspect][f'review_{side}']
                if group.get('ignore_reason') == 'gold_k5_mentioned_teacher_false_none' and m.group(side).strip().upper() == 'NONE':
                    masked_spans.append((boundary + pos + m.start(side), boundary + pos + m.end(side)))
            break
        pos += len(line) + 1
    if not masked_spans:
        return 0
    masked_tokens = 0
    for i, ((s, e), lab) in enumerate(zip(offsets, labels)):
        if lab == -100:
            continue
        if any(s < sp_e and e > sp_s for sp_s, sp_e in masked_spans):
            labels[i] = -100
            masked_tokens += 1
    return masked_tokens


def format_evidence_lines(supervision):
    return '\n'.join(
        f"{aspect}: Review 1: {supervision[aspect]['review_1']} | Review 2: {supervision[aspect]['review_2']}"
        for aspect in ASPECT_ORDER
    )


def select_bridge_ids(rows, selected, count=512, seed=42):
    """Deterministically select up to `count` pairs from `selected` for V6.2 Bridge task."""
    ordered = sorted(int(i) for i in selected)
    if count <= 0 or not ordered:
        return []
    if len(ordered) <= count:
        return ordered
    rng = random.Random(int(seed) + 62003)
    shuffled = list(ordered)
    rng.shuffle(shuffled)
    return sorted(shuffled[:int(count)])


def bridge_example(row, supervision, api):
    bridge_sys = (
        api['LABEL_SYSTEM']
        + '\nTeacher evidence, when supplied, is supporting context; classify all four aspects '
          'using the reviews and relevant evidence. Do not output evidence.'
    )
    bridge_usr = (
        '[BRIDGE]\n' + row['input']
        + '\n\nTeacher evidence:\n' + format_evidence_lines(supervision)
        + '\n\n' + api['LABEL_INSTRUCTION']
    )
    return (bridge_sys, bridge_usr, row['gold'])


def encode_localization_pair(tok, row, paired_record, sidecar, api, version, max_input, max_total,
                             selective_cfg=None, ordinal_enabled=False):
    validate_span_record(sidecar, row)
    if version == '3.8' and paired_record.get('label_first_evidence') is not None:
        lf_sys, lf_usr, lf_gold = paired_record['label']
        lf_ev = paired_record['label_first_evidence']
        lf_target = lf_gold + '\n<EVIDENCE>\n' + lf_ev
        label = full_sequence_encoding(tok, lf_sys, lf_usr, lf_target, api['chat_prompt'],
                                       max_input, max_total, 1)
        ev_char_start = len(label['prompt']) + len(lf_gold)
        resp_start = label['prefix_end_index'] + 1
        for i in range(resp_start, len(label['group_ids'])):
            tok_start, tok_end = label['offsets'][i]
            if tok_start >= ev_char_start or (tok_end == tok_start and i > resp_start and label['group_ids'][i - 1] == 2):
                label['group_ids'][i] = 2
        mask_false_none_in_auxiliary(label, lf_target, sidecar)
        lbl_cnt = sum(1 for lab, g in zip(label['labels'], label['group_ids']) if lab != -100 and g == 1)
        aux_cnt = sum(1 for lab, g in zip(label['labels'], label['group_ids']) if lab != -100 and g == 2)
        if lbl_cnt == 0 or aux_cnt == 0:
            raise ValueError(f'V3.8 Label-First split failed on pair {row["id"]}: lbl={lbl_cnt}, aux={aux_cnt}.')
        label['label_token_count'] = lbl_cnt
        label['aux_token_count'] = aux_cnt
    else:
        label = full_sequence_encoding(tok, *paired_record['label'], api['chat_prompt'],
                                       max_input, max_total, 1)
    regions = rendered_review_regions(label['prompt'], paired_record['label'][1], row)
    label.update(source_token_targets(label, regions, sidecar, row, getattr(tok, 'all_special_ids', ())))
    tw = compute_label_token_weights(label, paired_record['label'][2], selective_cfg)
    if tw is not None:
        label['token_weights'] = tw
    if ordinal_enabled:
        eq_pos, gold_cls = extract_label_eq_positions(label, paired_record['label'][2])
        label['eq_positions'] = eq_pos
        label['gold_classes'] = gold_cls
    item = {k: v for k, v in label.items() if k not in ('rendered', 'offsets', 'prompt')}
    item.update(pair_id=row['id'], auxiliary=None, bridge=None,
                selected_for_auxiliary=sidecar['selected_for_auxiliary'])
    if version in ('3.1', '3.3', '3.5', '3.7', '5.1', '6.2') and paired_record.get('evidence') is not None:
        auxiliary = full_sequence_encoding(tok, *paired_record['evidence'], api['chat_prompt'],
                                           max_input, max_total, 2)
        mask_false_none_in_auxiliary(auxiliary, paired_record['evidence'][2], sidecar)
        if tw is not None:
            auxiliary['token_weights'] = [1.0 if lab != -100 else 0.0 for lab in auxiliary['labels']]
        item['auxiliary'] = {k: v for k, v in auxiliary.items()
                             if k not in ('rendered', 'offsets', 'prompt', 'prefix_end_index')}
    if version == '6.2' and paired_record.get('bridge') is not None:
        bridge = full_sequence_encoding(tok, *paired_record['bridge'], api['chat_prompt'],
                                        max_input, max_total, 1)
        item['bridge'] = {k: v for k, v in bridge.items()
                          if k not in ('rendered', 'offsets', 'prompt', 'prefix_end_index')}
    return item


def swap_track_a_pair(row, sup_entry, sidecar):
    """Synchronously swap Review 1 <-> Review 2, gold R1 <-> R2, evidence text, and 4-ch sidecar spans."""
    import copy
    row_swp = dict(row)
    row_swp['reviewText_1'], row_swp['reviewText_2'] = row['reviewText_2'], row['reviewText_1']
    row_swp['input'] = f'Review 1:\n{row_swp["reviewText_1"]}\n\nReview 2:\n{row_swp["reviewText_2"]}'
    if 'beerId_1' in row and 'beerId_2' in row:
        row_swp['beerId_1'], row_swp['beerId_2'] = row['beerId_2'], row['beerId_1']
    flip_tok = {'R1': 'R2', 'R2': 'R1', 'SAME': 'SAME', 'MISSING': 'MISSING'}
    gold_parts = []
    for part in str(row['gold']).split():
        if '=' in part:
            asp, lbl = part.split('=', 1)
            gold_parts.append(f'{asp}={flip_tok.get(lbl, lbl)}')
        else:
            gold_parts.append(part)
    row_swp['gold'] = ' '.join(gold_parts)
    for a in ASPECT_ORDER:
        if a in row_swp and row_swp[a] in (1, -1):
            row_swp[a] = -row_swp[a]
        elif a in row_swp and str(row_swp[a]) in ('R1', 'R2'):
            row_swp[a] = flip_tok[str(row_swp[a])]
    row_swp['sample_hash'] = f"{row['sample_hash']}_swp"

    sup_swp = None
    if sup_entry is not None:
        sup_swp = copy.deepcopy(sup_entry)
        for a in ASPECT_ORDER:
            ev_a = sup_swp['supervision'][a]
            ev_a['review_1'], ev_a['review_2'] = ev_a['review_2'], ev_a['review_1']

    sc_swp = copy.deepcopy(sidecar)
    sc_swp['review_hashes']['1'], sc_swp['review_hashes']['2'] = (
        sc_swp['review_hashes']['2'], sc_swp['review_hashes']['1']
    )
    for a in ASPECT_ORDER:
        asp_d = sc_swp['aspects'][a]
        asp_d['review_1'], asp_d['review_2'] = asp_d['review_2'], asp_d['review_1']
    return row_swp, sup_swp, sc_swp


def snapshot_localization_weights(model):
    """Capture CPU FP32 copy of trainable LoRA + auxiliary head parameters for Intra-run LoRA Soup."""
    core = model.module if hasattr(model, 'module') else model
    return {
        name: param.detach().cpu().float().clone()
        for name, param in core.named_parameters()
        if param.requires_grad
    }


def apply_localization_soup(model, snapshots):
    """Load uniform average of trainable snapshots into model (DDP-synchronized)."""
    if not snapshots:
        raise ValueError('Cannot build LoRA soup from empty snapshots.')
    core = model.module if hasattr(model, 'module') else model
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


class LocalizationCollator:
    def __init__(self, pad_token_id):
        self.pad = pad_token_id

    def __call__(self, items):
        sequences, owners, label_indices = [], [], []
        for owner, item in enumerate(items):
            label_indices.append(len(sequences))
            sequences.append(item)
            owners.append(owner)
            if item.get('auxiliary') is not None:
                sequences.append(item['auxiliary'])
                owners.append(owner)
        size = max(len(x['input_ids']) for x in sequences)
        result = {key: torch.tensor([x[key] + [padding] * (size - len(x[key])) for x in sequences],
                                    dtype=torch.long)
                  for key, padding in [('input_ids', self.pad), ('attention_mask', 0),
                                       ('labels', -100), ('group_ids', 0)]}
        if 'token_weights' in sequences[0]:
            result['token_weights'] = torch.tensor(
                [x['token_weights'] + [0.0] * (size - len(x['token_weights'])) for x in sequences],
                dtype=torch.float32)
        if 'eq_positions' in items[0]:
            result['eq_positions'] = torch.tensor([x['eq_positions'] for x in items], dtype=torch.long)
            result['gold_classes'] = torch.tensor([x['gold_classes'] for x in items], dtype=torch.long)
        result.update(owner_index=torch.tensor(owners), label_sequence_index=torch.tensor(label_indices),
                      prefix_end_index=torch.tensor([x['prefix_end_index'] for x in items]),
                      pair_ids=torch.tensor([x['pair_id'] for x in items]),
                      selected_for_auxiliary=torch.tensor([x['selected_for_auxiliary'] for x in items]),
                      review_side_ids=torch.tensor([x['review_side_ids'] + [0] *
                          (size - len(x['review_side_ids'])) for x in items]),
                      localization_targets=torch.tensor([x['localization_targets'] + [[0.] * 4] *
                          (size - len(x['localization_targets'])) for x in items]),
                      localization_valid=torch.tensor([x['localization_valid'] for x in items]))
        return result


class AuxiliaryOrdinalPreferenceHead(nn.Module):
    """CORAL rank-consistent ordinal preference head (Cao et al., PRL 2020) + binary presence.

    Reads causal hidden states at the 4 aspect '=' readout positions [B, 4, H].
    Active preference classes are ordered R2 (0) < SAME (1) < R1 (2) with strictly
    monotonic thresholds b1 = center + softplus(half_gap_raw) > b2 = center - softplus(half_gap_raw).
    """
    def __init__(self, hidden_size, projection_dim=128):
        super().__init__()
        self.hidden_size = hidden_size
        self.projection_dim = projection_dim
        self.projection = nn.Sequential(
            nn.Linear(hidden_size, projection_dim),
            nn.GELU(),
            nn.LayerNorm(projection_dim),
        )
        self.aspect_embedding = nn.Parameter(torch.empty(4, projection_dim))
        nn.init.normal_(self.aspect_embedding, std=0.02)
        self.score = nn.Linear(projection_dim, 1, bias=False)
        self.center = nn.Parameter(torch.zeros(4))
        self.half_gap_raw = nn.Parameter(torch.zeros(4))
        self.presence = nn.Linear(projection_dim, 1)

    def forward(self, hidden, eq_positions):
        batch_idx = torch.arange(hidden.size(0), device=hidden.device)[:, None]
        h = hidden[batch_idx, eq_positions].float()
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            z = self.projection(h) + self.aspect_embedding[None].float()
            s = self.score(z).squeeze(-1)
            half_gap = F.softplus(self.half_gap_raw)[None].clamp_min(1e-4)
            b1 = self.center[None] + half_gap
            b2 = self.center[None] - half_gap
            coral_logits = torch.stack((s + b1, s + b2), dim=-1)
            presence_logits = self.presence(z).squeeze(-1)
        return coral_logits, presence_logits


def ordinal_preference_pair_loss(coral_logits, presence_logits, gold_classes, presence_weight=0.5):
    """CORAL cumulative BCE on active aspects {R2 < SAME < R1} + binary presence BCE."""
    active = gold_classes.ne(3)
    active_f = active.float()
    t1 = ((gold_classes == 2) | (gold_classes == 0)).float()
    t2 = (gold_classes == 0).float()
    targets = torch.stack((t1, t2), dim=-1)
    coral_bce = F.binary_cross_entropy_with_logits(coral_logits.float(), targets, reduction='none').mean(-1)
    ord_pair = (coral_bce * active_f).sum(1) / active_f.sum(1).clamp_min(1.0)
    pres_bce = F.binary_cross_entropy_with_logits(presence_logits.float(), active_f, reduction='none').mean(1)
    per_pair = ord_pair + float(presence_weight) * pres_bce
    with torch.no_grad():
        probs = torch.sigmoid(coral_logits.float())
        pred_rank = (probs > 0.5).sum(-1)
        true_rank = torch.where(gold_classes == 0, 2, torch.where(gold_classes == 2, 1, 0))
        hits = ((pred_rank == true_rank) & active).sum()
        same_mask = gold_classes.eq(2)
        same_hits = ((pred_rank == 1) & same_mask).sum()
        flip_hits = (((gold_classes == 0) & (pred_rank == 0)) | ((gold_classes == 1) & (pred_rank == 2))).sum()
        pred_active = presence_logits.float() > 0.0
        pres_hits = (pred_active == active).sum()
        pres_tp = (pred_active & active).sum()
        pres_fp = (pred_active & ~active).sum()
        pres_fn = (~pred_active & active).sum()
    return per_pair, {
        'ordinal_pair_sum': per_pair.detach().sum(),
        'ordinal_coral_pair_sum': ord_pair.detach().sum(),
        'ordinal_presence_pair_sum': pres_bce.detach().sum(),
        'ordinal_active_hits': hits.to(torch.float32),
        'ordinal_active_total': active.sum().to(torch.float32),
        'ordinal_same_hits': same_hits.to(torch.float32),
        'ordinal_same_total': same_mask.sum().to(torch.float32),
        'ordinal_flip_hits': flip_hits.to(torch.float32),
        'ordinal_presence_hits': pres_hits.to(torch.float32),
        'ordinal_presence_tp': pres_tp.to(torch.float32),
        'ordinal_presence_fp': pres_fp.to(torch.float32),
        'ordinal_presence_fn': pres_fn.to(torch.float32),
        'ordinal_presence_total': torch.tensor(float(active.numel()), device=active.device, dtype=torch.float32),
    }


class EvidenceLocalizationHead(nn.Module):
    def __init__(self, hidden_size, projection_dim=128):
        super().__init__()
        self.hidden_size, self.projection_dim = hidden_size, projection_dim
        self.token_projection = nn.Linear(hidden_size, projection_dim)
        self.context_projection = nn.Linear(hidden_size, projection_dim, bias=False)
        self.aspect_embedding = nn.Parameter(torch.empty(4, projection_dim))
        self.output = nn.Linear(projection_dim, 4, bias=False)
        self.aspect_bias = nn.Parameter(torch.zeros(4))
        nn.init.normal_(self.aspect_embedding, std=.02)

    def forward(self, hidden, prefix_end_index):
        if prefix_end_index.ndim != 1 or bool((prefix_end_index < 0).any()):
            raise ValueError('Invalid input-prefix readout positions.')
        context = hidden[torch.arange(hidden.size(0), device=hidden.device), prefix_end_index]
        token = self.token_projection(hidden)
        pair = self.context_projection(context).unsqueeze(1)
        # Four independent aspect channels with dedicated per-aspect readout weights.
        return torch.stack([F.linear(F.gelu(token + pair + self.aspect_embedding[a]),
                                     self.output.weight[a:a + 1]).squeeze(-1)
                            + self.aspect_bias[a] for a in range(4)], dim=-1)


class GenerationWithLocalization(nn.Module):
    def __init__(self, lm, head, ordinal_head=None):
        super().__init__()
        self.lm, self.localization_head, self.ordinal_head = lm, head, ordinal_head
        base = lm.get_base_model() if hasattr(lm, 'get_base_model') else lm
        # Qwen3ForCausalLM.model is the decoder. Tiny GPT2 uses .transformer.
        decoder = base.get_decoder() if hasattr(base, 'get_decoder') else getattr(
            base, 'model', getattr(base, 'transformer', None))
        if decoder is None:
            raise TypeError('Cannot identify the final decoder output; do not request every layer.')
        # Avoid registering a second module reference/state-dict copy of the decoder.
        object.__setattr__(self, '_decoder_for_hook', decoder)

    def forward(self, input_ids, attention_mask, label_sequence_index, prefix_end_index, eq_positions=None):
        captured = []
        def retain_final(_module, _args, output):
            captured.append(output.last_hidden_state if hasattr(output, 'last_hidden_state') else output[0])
        handle = self._decoder_for_hook.register_forward_hook(retain_final)
        try:
            result = self.lm(input_ids=input_ids, attention_mask=attention_mask,
                             output_hidden_states=False, use_cache=False, return_dict=True)
        finally:
            handle.remove()
        if len(captured) != 1:
            raise RuntimeError('Expected exactly one final decoder state from the LM forward.')
        hidden = captured[0].index_select(0, label_sequence_index)
        localization = self.localization_head(hidden, prefix_end_index)
        if self.ordinal_head is not None and eq_positions is not None:
            coral_logits, pres_logits = self.ordinal_head(hidden, eq_positions)
            return result.logits, localization, coral_logits, pres_logits
        return result.logits, localization


def generative_pair_losses(logits, labels, groups, owners, pair_count, token_weights=None, return_audit=False,
                           label_smoothing=0.0):
    targets, groups = labels[:, 1:], groups[:, 1:]
    valid = targets.ne(-100)
    # Gather RESPONSE predictive positions before FP32 conversion: prompt/pad
    # logits otherwise cost gigabytes for Qwen's vocabulary, despite ignore_index.
    sequence_ids, positions = valid.nonzero(as_tuple=True)
    sel_logits = logits[sequence_ids, positions].float()
    sel_targets = targets[sequence_ids, positions]
    if label_smoothing > 0.0:
        is_gold_tok = groups[sequence_ids, positions].eq(1)
        response_ce = sel_logits.new_empty(sel_targets.shape, dtype=torch.float32)
        if bool(is_gold_tok.any()):
            response_ce[is_gold_tok] = F.cross_entropy(
                sel_logits[is_gold_tok], sel_targets[is_gold_tok],
                reduction='none', label_smoothing=float(label_smoothing))
        if bool((~is_gold_tok).any()):
            response_ce[~is_gold_tok] = F.cross_entropy(
                sel_logits[~is_gold_tok], sel_targets[~is_gold_tok],
                reduction='none')
    else:
        response_ce = F.cross_entropy(sel_logits, sel_targets, reduction='none')
    g1_mask = valid & groups.eq(1)
    g2_mask = valid & groups.eq(2)
    gold, auxiliary = g1_mask.any(1), g2_mask.any(1)
    if not bool((gold | auxiliary).all()):
        raise ValueError('Each sequence must have at least one valid response group.')
    counts = response_ce.new_zeros(pair_count).index_add(0, owners, gold.to(response_ce.dtype))
    extra = response_ce.new_zeros(pair_count).index_add(0, owners, auxiliary.to(response_ce.dtype))
    if not bool((counts == 1).all() & (extra <= 1).all()):
        raise ValueError('Each original pair requires exactly one Gold objective and at most one evidence task.')
    audit = {}
    is_g1_tok = groups[sequence_ids, positions].eq(1)
    is_g2_tok = groups[sequence_ids, positions].eq(2)
    if token_weights is not None:
        w_valid = token_weights[:, 1:].float()[sequence_ids, positions]
        g1_sums = response_ce.new_zeros(targets.size(0)).index_add(
            0, sequence_ids, response_ce * w_valid * is_g1_tok.to(response_ce.dtype))
        g1_denoms = response_ce.new_zeros(targets.size(0)).index_add(
            0, sequence_ids, w_valid * is_g1_tok.to(response_ce.dtype)).clamp_min(1e-6)
        g2_sums = response_ce.new_zeros(targets.size(0)).index_add(
            0, sequence_ids, response_ce * w_valid * is_g2_tok.to(response_ce.dtype))
        g2_denoms = response_ce.new_zeros(targets.size(0)).index_add(
            0, sequence_ids, w_valid * is_g2_tok.to(response_ce.dtype)).clamp_min(1e-6)
        g1_means = g1_sums / g1_denoms
        g2_means = g2_sums / g2_denoms
        if return_audit:
            with torch.no_grad():
                unw_sums = response_ce.new_zeros(targets.size(0)).index_add(
                    0, sequence_ids, response_ce.detach() * is_g1_tok.to(response_ce.dtype))
                unw_means = unw_sums / g1_mask.sum(1).clamp_min(1)
                unw_gold = response_ce.new_zeros(pair_count).index_add(0, owners, unw_means * gold)
                gold_w = w_valid[is_g1_tok]
                gold_ce = response_ce.detach()[is_g1_tok]
                max_w = gold_w.max() if gold_w.numel() else w_valid.new_tensor(1.0)
                dec_mask = gold_w >= (max_w - 1e-6)
                bp_mask = ~dec_mask
                audit = {
                    'unweighted_label_sum': unw_gold.sum(),
                    'decision_token_ce_sum': (gold_ce * dec_mask).sum(),
                    'decision_token_count': dec_mask.sum().to(torch.float32),
                    'boilerplate_token_ce_sum': (gold_ce * bp_mask).sum(),
                    'boilerplate_token_count': bp_mask.sum().to(torch.float32),
                }
    else:
        g1_sums = response_ce.new_zeros(targets.size(0)).index_add(
            0, sequence_ids, response_ce * is_g1_tok.to(response_ce.dtype))
        g2_sums = response_ce.new_zeros(targets.size(0)).index_add(
            0, sequence_ids, response_ce * is_g2_tok.to(response_ce.dtype))
        g1_means = g1_sums / g1_mask.sum(1).clamp_min(1)
        g2_means = g2_sums / g2_mask.sum(1).clamp_min(1)
    pair_gold = response_ce.new_zeros(pair_count).index_add(0, owners, g1_means * gold)
    pair_aux = response_ce.new_zeros(pair_count).index_add(0, owners, g2_means * auxiliary)
    if return_audit:
        return pair_gold, pair_aux, audit
    return pair_gold, pair_aux


def localization_pair_loss(logits, targets, sides, valid, selected, rho=.1, mass_weight=.25, calibrate_prior=True):
    if not math.isfinite(rho) or rho < 0:
        raise ValueError('rho must be finite and nonnegative.')
    if not math.isfinite(mass_weight) or mass_weight < 0:
        raise ValueError('mass_weight must be finite and nonnegative.')
    if targets.shape != logits.shape or valid.shape != (logits.size(0), 2, 4):
        raise ValueError('Unexpected localization tensor dimensions.')
    # Never pass ignore=-100 to BCE. Ignore is expressed by masks only.
    if not bool(((targets == 0) | (targets == 1)).all()):
        raise ValueError('BCE targets must be 0/1, with a separate validity mask.')
    logits_fp32 = logits.float()
    prior_offset = -math.log(rho) if (calibrate_prior and 0 < rho < 1) else 0.
    shifted_logits = logits_fp32 + prior_offset
    positive_ce_raw = F.softplus(-logits_fp32)
    positive_ce_cal = F.softplus(-shifted_logits)
    background_ce = F.softplus(shifted_logits)
    pair_sums = logits_fp32.sum((1, 2)) * 0  # Connected zero on every rank.
    positive_sums, background_sums, mass_sums = pair_sums.clone(), pair_sums.clone(), pair_sums.clone()
    group_counts = pair_sums.detach().clone()
    stats = {key: logits.new_zeros((), dtype=torch.float32) for key in (
        'positive_tokens', 'background_tokens', 'positive_score_sum', 'background_score_sum',
        'predicted_positive_tokens', 'eligible_tokens', 'recall_at_10pct_hits',
        'recall_at_10pct_positives', 'selected_at_10pct_tokens')}
    aspect_stats = {key: torch.zeros(4, device=logits.device, dtype=torch.float32) for key in (
        'positive_tokens_by_aspect', 'background_tokens_by_aspect',
        'positive_score_sum_by_aspect', 'background_score_sum_by_aspect',
        'recall_at_10pct_hits_by_aspect', 'recall_at_10pct_positives_by_aspect')}
    group_coverage = torch.zeros((2, 4), device=logits.device, dtype=torch.float32)
    for side in (1, 2):
        for aspect in range(4):
            review = sides.eq(side)
            positives = review & targets[:, :, aspect].eq(1)
            background = review & targets[:, :, aspect].eq(0)
            pn, un = positives.sum(1), background.sum(1)
            active = valid[:, side - 1, aspect] & selected & pn.gt(0)
            has_bg = active & un.gt(0)
            pos_ce = torch.where(has_bg[:, None], positive_ce_cal[:, :, aspect], positive_ce_raw[:, :, aspect])
            p = (pos_ce * positives).sum(1) / pn.clamp_min(1)
            u = (background_ce[:, :, aspect] * background).sum(1) / un.clamp_min(1)
            if mass_weight > 0:
                safe_rev = torch.where(has_bg[:, None], review, torch.ones_like(review))
                safe_pos = torch.where(has_bg[:, None], positives, torch.ones_like(positives))
                rev_lse = logits_fp32[:, :, aspect].masked_fill(~safe_rev, -torch.inf).logsumexp(dim=1)
                pos_lse = logits_fp32[:, :, aspect].masked_fill(~safe_pos, -torch.inf).logsumexp(dim=1)
                m = (rev_lse - pos_lse) * has_bg
            else:
                m = pair_sums
            positive_sums = positive_sums + p * active
            background_sums = background_sums + u * has_bg
            mass_sums = mass_sums + m
            group_counts = group_counts + active
            with torch.no_grad():
                pos_mask, bg_mask = positives & active[:, None], background & active[:, None]
                probabilities = logits_fp32[:, :, aspect].sigmoid()
                pos_tok_n = pos_mask.sum()
                bg_tok_n = bg_mask.sum()
                pos_prob_sum = (probabilities * pos_mask).sum()
                bg_prob_sum = (probabilities * bg_mask).sum()
                stats['positive_tokens'] += pos_tok_n
                stats['background_tokens'] += bg_tok_n
                stats['positive_score_sum'] += pos_prob_sum
                stats['background_score_sum'] += bg_prob_sum
                aspect_stats['positive_tokens_by_aspect'][aspect] += pos_tok_n
                aspect_stats['background_tokens_by_aspect'][aspect] += bg_tok_n
                aspect_stats['positive_score_sum_by_aspect'][aspect] += pos_prob_sum
                aspect_stats['background_score_sum_by_aspect'][aspect] += bg_prob_sum
                stats['predicted_positive_tokens'] += ((probabilities >= .5) & (pos_mask | bg_mask)).sum()
                stats['eligible_tokens'] += (pos_mask | bg_mask).sum()
                group_coverage[side - 1, aspect] += active.sum()
                for index in torch.where(active)[0].tolist():
                    positions = torch.where(review[index])[0]
                    k = max(1, math.ceil(.1 * len(positions)))
                    top = positions[torch.topk(logits_fp32[index, positions, aspect], k).indices]
                    hits = positives[index, top].sum()
                    stats['recall_at_10pct_hits'] += hits
                    stats['recall_at_10pct_positives'] += pn[index]
                    stats['selected_at_10pct_tokens'] += k
                    aspect_stats['recall_at_10pct_hits_by_aspect'][aspect] += hits
                    aspect_stats['recall_at_10pct_positives_by_aspect'][aspect] += pn[index]
    p = positive_sums / group_counts.clamp_min(1)
    u = background_sums / group_counts.clamp_min(1)
    m = mass_sums / group_counts.clamp_min(1)
    per_pair = pair_sums + p + rho * u + mass_weight * m
    return per_pair, {**stats, **aspect_stats, 'valid_groups': group_counts.sum(),
                      'guided_pairs': group_counts.gt(0).sum(), 'coverage_by_side_aspect': group_coverage,
                      'positive_pair_sum': p.detach().sum(), 'background_pair_sum': u.detach().sum(),
                      'mass_pair_sum': m.detach().sum()}


def localization_objective(lm_logits, loc_logits, batch, lambda_e=1., lambda_loc=.1, rho=.1,
                           coral_logits=None, pres_logits=None, lambda_ord=0.0, ordinal_presence_weight=0.5,
                           label_smoothing=0.0):
    for value in (lambda_e, lambda_loc, lambda_ord):
        if not math.isfinite(value) or value < 0:
            raise ValueError('Loss coefficients must be finite and nonnegative.')
    count = len(batch['pair_ids'])
    label, evidence, gen_audit = generative_pair_losses(
        lm_logits, batch['labels'], batch['group_ids'],
        batch['owner_index'], count,
        token_weights=batch.get('token_weights'), return_audit=True,
        label_smoothing=label_smoothing)
    loc, stats = localization_pair_loss(loc_logits, batch['localization_targets'],
        batch['review_side_ids'], batch['localization_valid'], batch['selected_for_auxiliary'], rho)
    if gen_audit:
        stats.update(gen_audit)
    total = label + lambda_e * evidence + lambda_loc * loc
    if coral_logits is not None and pres_logits is not None and lambda_ord > 0:
        ord_pair, ord_stats = ordinal_preference_pair_loss(
            coral_logits, pres_logits, batch['gold_classes'], presence_weight=ordinal_presence_weight)
        total = total + lambda_ord * ord_pair
        stats.update(ord_stats)
        stats['ordinal_contribution_sum'] = (lambda_ord * ord_pair).detach().sum()
    with torch.no_grad():
        stats.update(label_sum=label.sum(), evidence_sum=evidence.sum(), localization_sum=loc.sum(),
                     evidence_contribution_sum=(lambda_e * evidence).sum(),
                     localization_contribution_sum=(lambda_loc * loc).sum(), objective_sum=total.sum(),
                     original_pairs=label.new_tensor(count),
                     selected_pairs=batch['selected_for_auxiliary'].sum(),
                     task_sequences=label.new_tensor(batch['input_ids'].size(0)),
                     label_tokens=((batch['labels'][:, 1:] != -100) & (batch['group_ids'][:, 1:] == 1)).sum(),
                     evidence_tokens=((batch['labels'][:, 1:] != -100) & (batch['group_ids'][:, 1:] == 2)).sum())
    return total.mean(), {key: value.detach() for key, value in stats.items()}


def pair_windows(pair_count, world_size, batch_size, accumulation, seed, epoch):
    """No sampled duplicates/dropped Gold. Last window is normalized by its real count."""
    if min(pair_count, world_size, batch_size, accumulation) < 1:
        raise ValueError('Nonempty pairs/ranks/batches/accumulation required.')
    order = list(range(pair_count))
    random.Random(seed + epoch).shuffle(order)
    micro_size = world_size * batch_size
    window_size = micro_size * accumulation
    return [[order[k:k + micro_size] for k in range(start, min(start + window_size, pair_count), micro_size)]
            for start in range(0, pair_count, window_size)]


def gradient_debug(model, allow_nonfinite=False):
    result = {}
    groups = [('head', [p for p in model.localization_head.parameters() if p.requires_grad]),
              ('lora', [p for n, p in model.lm.named_parameters() if 'lora_' in n and p.requires_grad])]
    if getattr(model, 'ordinal_head', None) is not None:
        groups.append(('ordinal_head', [p for p in model.ordinal_head.parameters() if p.requires_grad]))
    for group, values in groups:
        gradients = [p.grad for p in values if p.grad is not None]
        result[group] = {'trainable_tensors': len(values), 'gradient_tensors': len(gradients),
                         'finite': all(bool(g.isfinite().all()) for g in gradients),
                         'nonzero_tensors': sum(bool(g.abs().sum() > 0) for g in gradients),
                         'gradient_l2': math.sqrt(sum(float(g.float().square().sum()) for g in gradients))}
        if values and (not gradients or (not allow_nonfinite and not result[group]['finite'])):
            raise RuntimeError(f'Invalid {group} gradient path: {result[group]}')
    return result


def train_localization_epoch(model, encoded, collator, optimizer, scheduler, scaler, *,
                             epoch, seed, batch_size, accumulation, device, dtype,
                             lambda_e, lambda_loc, rho, global_step=0, log_every=20,
                             on_log=None, split_tasks=False,
                             lambda_ord=0.0, ordinal_presence_weight=0.5,
                             label_smoothing=0.0, encoded_swp=None,
                             swap_augmentation=False, midpoint_callback=None,
                             bridge_scale=0.0):
    distributed = torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if distributed else 0
    world = torch.distributed.get_world_size() if distributed else 1
    core = model.module if hasattr(model, 'module') else model
    model.train()
    local_exposure = torch.zeros(len(encoded), device=device, dtype=torch.long)
    sums, logs, skipped = {}, [], 0
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    windows = pair_windows(len(encoded), world, batch_size, accumulation, seed, epoch)
    mid_window_idx = max(0, len(windows) // 2 - 1)
    use_swap = bool(swap_augmentation) and (encoded_swp is not None)
    for w_idx, window in enumerate(windows):
        real_window_pairs = sum(len(micro) for micro in window)
        optimizer.zero_grad(set_to_none=True)
        for micro_index, indices in enumerate(window):
            local_indices = indices[rank * batch_size:(rank + 1) * batch_size]
            real_count = len(local_indices)
            if use_swap:
                micro_items = [
                    (encoded_swp[i] if random.Random(seed + 10007 * (epoch + 1) + int(i)).random() < 0.5 else encoded[i])
                    for i in (local_indices or [0])
                ]
            else:
                micro_items = [encoded[i] for i in (local_indices or [0])]
            sync = micro_index == len(window) - 1
            sync_context = nullcontext() if sync or not distributed else model.no_sync()
            amp = torch.autocast('cuda', dtype=dtype) if device.type == 'cuda' else nullcontext()
            scale_factor = real_count * world / real_window_pairs
            if split_tasks and any(item.get('auxiliary') is not None or item.get('bridge') is not None for item in micro_items):
                # Split evidence-generation & V6.2 bridge forwards (core.lm only, explicit no_sync) from
                # label+localization forward (full DDP wrapper) to avoid large-batch OOM on T4.
                ev_pairs = [(owner, item['auxiliary']) for owner, item in enumerate(micro_items) if item.get('auxiliary') is not None]
                ev_loss_vec = torch.zeros(len(micro_items), device=device, dtype=torch.float32)
                ev_tokens_val = torch.zeros((), device=device, dtype=torch.long)
                if real_count and lambda_e > 0 and ev_pairs:
                    ev_max = max(len(x['input_ids']) for _, x in ev_pairs)
                    ev_ids = torch.tensor([x['input_ids'] + [collator.pad] * (ev_max - len(x['input_ids'])) for _, x in ev_pairs], dtype=torch.long, device=device)
                    ev_mask = torch.tensor([x['attention_mask'] + [0] * (ev_max - len(x['attention_mask'])) for _, x in ev_pairs], dtype=torch.long, device=device)
                    ev_labels = torch.tensor([x['labels'] + [-100] * (ev_max - len(x['labels'])) for _, x in ev_pairs], dtype=torch.long, device=device)
                    with (model.no_sync() if distributed else nullcontext()):
                        with amp:
                            ev_logits = core.lm(input_ids=ev_ids, attention_mask=ev_mask,
                                                output_hidden_states=False, use_cache=False, return_dict=True).logits
                            ev_targets = ev_labels[:, 1:]
                            ev_valid = ev_targets.ne(-100)
                            sids, pos = ev_valid.nonzero(as_tuple=True)
                            ev_ce = F.cross_entropy(ev_logits[sids, pos].float(), ev_targets[sids, pos], reduction='none')
                            ev_seq_sums = ev_ce.new_zeros(ev_targets.size(0)).index_add(0, sids, ev_ce)
                            ev_seq_means = ev_seq_sums / ev_valid.sum(1).clamp_min(1)
                            ev_owners = torch.tensor([o for o, _ in ev_pairs], dtype=torch.long, device=device)
                            ev_loss_vec = ev_ce.new_zeros(len(micro_items)).index_add(0, ev_owners, ev_seq_means)
                            ev_obj = (lambda_e * ev_loss_vec).mean() * scale_factor
                        scaler.scale(ev_obj).backward()
                    ev_loss_vec = ev_loss_vec.detach()
                    ev_tokens_val = ev_valid.sum().detach()
                    del ev_logits, ev_ids, ev_mask, ev_labels
                br_pairs = [(owner, item['bridge']) for owner, item in enumerate(micro_items) if item.get('bridge') is not None]
                br_loss_vec = torch.zeros(len(micro_items), device=device, dtype=torch.float32)
                if real_count and bridge_scale > 0 and br_pairs:
                    br_max = max(len(x['input_ids']) for _, x in br_pairs)
                    br_ids = torch.tensor([x['input_ids'] + [collator.pad] * (br_max - len(x['input_ids'])) for _, x in br_pairs], dtype=torch.long, device=device)
                    br_mask = torch.tensor([x['attention_mask'] + [0] * (br_max - len(x['attention_mask'])) for _, x in br_pairs], dtype=torch.long, device=device)
                    br_labels = torch.tensor([x['labels'] + [-100] * (br_max - len(x['labels'])) for _, x in br_pairs], dtype=torch.long, device=device)
                    with (model.no_sync() if distributed else nullcontext()):
                        with amp:
                            br_logits = core.lm(input_ids=br_ids, attention_mask=br_mask,
                                                output_hidden_states=False, use_cache=False, return_dict=True).logits
                            br_targets = br_labels[:, 1:]
                            br_valid = br_targets.ne(-100)
                            bsids, bpos = br_valid.nonzero(as_tuple=True)
                            br_ce = F.cross_entropy(
                                br_logits[bsids, bpos].float(), br_targets[bsids, bpos],
                                reduction='none', label_smoothing=float(label_smoothing))
                            br_seq_sums = br_ce.new_zeros(br_targets.size(0)).index_add(0, bsids, br_ce)
                            br_seq_means = br_seq_sums / br_valid.sum(1).clamp_min(1)
                            br_owners = torch.tensor([o for o, _ in br_pairs], dtype=torch.long, device=device)
                            br_loss_vec = br_ce.new_zeros(len(micro_items)).index_add(0, br_owners, br_seq_means)
                            br_obj = (float(bridge_scale) * br_loss_vec).mean() * scale_factor
                        scaler.scale(br_obj).backward()
                    br_loss_vec = br_loss_vec.detach()
                    del br_logits, br_ids, br_mask, br_labels
                label_only_items = [{**item, 'auxiliary': None, 'bridge': None} for item in micro_items]
                batch = {key: value.to(device) for key, value in collator(label_only_items).items()}
                with sync_context:
                    with amp:
                        fwd = model(input_ids=batch['input_ids'],
                            attention_mask=batch['attention_mask'], label_sequence_index=batch['label_sequence_index'],
                            prefix_end_index=batch['prefix_end_index'], eq_positions=batch.get('eq_positions'))
                        if len(fwd) == 4:
                            lm_logits, loc_logits, coral_logits, pres_logits = fwd
                        else:
                            lm_logits, loc_logits = fwd
                            coral_logits = pres_logits = None
                        loss, stats = localization_objective(
                            lm_logits, loc_logits, batch, 0.0, lambda_loc, rho,
                            coral_logits=coral_logits, pres_logits=pres_logits,
                            lambda_ord=lambda_ord, ordinal_presence_weight=ordinal_presence_weight,
                            label_smoothing=label_smoothing)
                        scaled_loss = loss * scale_factor
                    scaler.scale(scaled_loss).backward()
                with torch.no_grad():
                    ev_sum = ev_loss_vec.sum()
                    br_sum = br_loss_vec.sum()
                    stats['evidence_sum'] = ev_sum
                    stats['evidence_contribution_sum'] = lambda_e * ev_sum
                    stats['objective_sum'] = stats['objective_sum'] + lambda_e * ev_sum + float(bridge_scale) * br_sum
                    stats['task_sequences'] = (
                        stats['task_sequences']
                        + (len(ev_pairs) if (real_count and lambda_e > 0) else 0)
                        + (len(br_pairs) if (real_count and bridge_scale > 0) else 0)
                    )
                    stats['evidence_tokens'] = ev_tokens_val
                    if bridge_scale > 0:
                        stats['bridge_sum'] = br_sum
                        stats['bridge_contribution_sum'] = float(bridge_scale) * br_sum
                        stats['bridge_pairs'] = torch.tensor(float(len(br_pairs) if real_count else 0), device=device)
            else:
                batch = collator(micro_items)
                batch = {key: value.to(device) for key, value in batch.items()}
                with sync_context:
                    with amp:
                        fwd = model(input_ids=batch['input_ids'],
                            attention_mask=batch['attention_mask'], label_sequence_index=batch['label_sequence_index'],
                            prefix_end_index=batch['prefix_end_index'], eq_positions=batch.get('eq_positions'))
                        if len(fwd) == 4:
                            lm_logits, loc_logits, coral_logits, pres_logits = fwd
                        else:
                            lm_logits, loc_logits = fwd
                            coral_logits = pres_logits = None
                        loss, stats = localization_objective(
                            lm_logits, loc_logits, batch, lambda_e, lambda_loc, rho,
                            coral_logits=coral_logits, pres_logits=pres_logits,
                            lambda_ord=lambda_ord, ordinal_presence_weight=ordinal_presence_weight,
                            label_smoothing=label_smoothing)
                        # DDP averages ranks. Undo that average and divide by original
                        # pairs in this full accumulation window, including partials.
                        scaled_loss = loss * scale_factor
                    scaler.scale(scaled_loss).backward()
            if real_count:
                local_exposure[local_indices] += 1
                for key, value in stats.items():
                    sums[key] = sums.get(key, torch.zeros_like(value, dtype=torch.float64)) + value.to(torch.float64)
        scaler.unscale_(optimizer)
        if global_step < 2:
            debug = {'event': 'gradient_debug', 'rank': rank, 'step': global_step,
                     **gradient_debug(core, allow_nonfinite=scaler.is_enabled())}
            debug['recoverable_amp_overflow'] = scaler.is_enabled() and any(
                not debug[group]['finite'] for group in debug if isinstance(debug[group], dict) and 'finite' in debug[group])
            logs.append(debug)
            if on_log:
                on_log(debug)
        step_group_norms = None
        if (global_step + 1) % log_every == 0 and on_log:
            step_group_norms = {
                'head_grad_norm': math.sqrt(sum(float(p.grad.detach().float().square().sum())
                    for p in core.localization_head.parameters() if p.requires_grad and p.grad is not None)),
                'lora_grad_norm': math.sqrt(sum(float(p.grad.detach().float().square().sum())
                    for n, p in core.lm.named_parameters() if 'lora_' in n and p.requires_grad and p.grad is not None)),
            }
            if getattr(core, 'ordinal_head', None) is not None:
                step_group_norms['ordinal_head_grad_norm'] = math.sqrt(sum(
                    float(p.grad.detach().float().square().sum())
                    for p in core.ordinal_head.parameters() if p.requires_grad and p.grad is not None))
        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                              1., error_if_nonfinite=not scaler.is_enabled())
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        overflow = scaler.get_scale() < old_scale
        if overflow:
            skipped += 1
        elif scheduler is not None:
            scheduler.step()
        global_step += 1
        if midpoint_callback is not None and w_idx == mid_window_idx:
            midpoint_callback(core, global_step)
        if global_step % log_every == 0 and on_log:
            ord_lrs = [float(g['lr']) for g in optimizer.param_groups if g.get('lr_group') == 'ordinal_head']
            upd = {'event': 'update', 'rank': rank, 'epoch': epoch + 1,
                   'global_step': global_step, 'lr': float(optimizer.param_groups[0]['lr']),
                   'gradient_norm': float(norm), **(step_group_norms or {}),
                   'scaler_scale': scaler.get_scale(), 'scaler_skipped_updates': skipped}
            if ord_lrs:
                upd['ordinal_lr'] = ord_lrs[0]
            on_log(upd)
    # All ranks contribute the same metric structure, even if a whole rank has
    # zero real pairs in a tiny smoke run. Gather objects for audit, not tensors
    # carrying autograd history.
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        peak_alloc_gb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
        peak_res_gb = round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 3)
    else:
        peak_alloc_gb = peak_res_gb = None
    local = {'rank': rank, 'sums': {key: value.cpu().tolist() for key, value in sums.items()},
             'exposure': local_exposure.cpu().tolist(), 'seconds': time.perf_counter() - started,
             'skipped': skipped, 'gpu_peak_allocated_gb': peak_alloc_gb,
             'gpu_peak_reserved_gb': peak_res_gb}
    parts = [local]
    if distributed:
        parts = [None] * world
        torch.distributed.all_gather_object(parts, local)
    aggregate = {}
    for part in parts:
        for key, value in part['sums'].items():
            aggregate[key] = aggregate.get(key, torch.zeros_like(torch.as_tensor(value, dtype=torch.float64))) + torch.as_tensor(value)
    exposure = torch.tensor([part['exposure'] for part in parts]).sum(0)
    if not bool(exposure.eq(1).all()):
        raise RuntimeError('Gold pair exposure must be exactly once per epoch on all ranks.')
    result = {key: value.tolist() for key, value in aggregate.items()}
    count = max(1, result['original_pairs'])
    pos_by_aspect = {a: result['positive_score_sum_by_aspect'][i] / max(1, result['positive_tokens_by_aspect'][i])
                     for i, a in enumerate(ASPECT_ORDER)}
    bg_by_aspect = {a: result['background_score_sum_by_aspect'][i] / max(1, result['background_tokens_by_aspect'][i])
                    for i, a in enumerate(ASPECT_ORDER)}
    sep_by_aspect = {a: pos_by_aspect[a] - bg_by_aspect[a] for a in ASPECT_ORDER}
    recall_by_aspect = {a: result['recall_at_10pct_hits_by_aspect'][i] / max(1, result['recall_at_10pct_positives_by_aspect'][i])
                        for i, a in enumerate(ASPECT_ORDER)}
    train_sec = max(p['seconds'] for p in parts)
    allocs = [p['gpu_peak_allocated_gb'] for p in parts if p.get('gpu_peak_allocated_gb') is not None]
    resvs = [p['gpu_peak_reserved_gb'] for p in parts if p.get('gpu_peak_reserved_gb') is not None]
    result.update(epoch=epoch + 1, global_step=global_step, optimizer_steps=len(windows),
                  attempted_updates=len(windows),
                  successful_optimizer_updates=len(windows) - max(p['skipped'] for p in parts),
                  successful_optimizer_steps=len(windows) - max(p['skipped'] for p in parts),
                  scaler_skipped_updates=max(p['skipped'] for p in parts),
                  last_lr=float(optimizer.param_groups[0]['lr']),
                  gold_exposures=int(exposure.sum()), unique_pairs=int(exposure.gt(0).sum()),
                  missing_pairs=int(exposure.eq(0).sum()), duplicate_pair_exposures=int((exposure - 1).clamp_min(0).sum()),
                  train_seconds=train_sec, pairs_per_second=round(count / max(train_sec, 1e-9), 3),
                  gpu_peak_allocated_gb=max(allocs) if allocs else None,
                  gpu_peak_reserved_gb=max(resvs) if resvs else None,
                  gpu_peak_by_rank={str(p['rank']): {'allocated_gb': p.get('gpu_peak_allocated_gb'),
                                                     'reserved_gb': p.get('gpu_peak_reserved_gb')} for p in parts},
                  label_ce=result['label_sum'] / count, evidence_generation_ce=result['evidence_sum'] / count,
                  evidence_generation_ce_per_selected=result['evidence_sum'] / max(1, result.get('selected_pairs', 0)),
                  localization_loss=result['localization_sum'] / count,
                  localization_loss_per_guided=result['localization_sum'] / max(1, result.get('guided_pairs', 0)),
                  positive_bce=result['positive_pair_sum'] / count,
                  background_bce=result['background_pair_sum'] / count,
                  softmax_mass_loss=result['mass_pair_sum'] / count,
                  positive_score=result['positive_score_sum'] / max(1, result['positive_tokens']),
                  background_score=result['background_score_sum'] / max(1, result['background_tokens']),
                  positive_score_by_aspect=pos_by_aspect,
                  background_score_by_aspect=bg_by_aspect,
                  score_separation_by_aspect=sep_by_aspect,
                  teacher_token_recall_at_10pct_by_aspect=recall_by_aspect,
                  predicted_token_fraction_at_05=result['predicted_positive_tokens'] / max(1, result['eligible_tokens']),
                  teacher_token_recall_at_10pct=result['recall_at_10pct_hits'] / max(1, result['recall_at_10pct_positives']),
                  teacher_token_precision_at_10pct=result['recall_at_10pct_hits'] / max(1, result['selected_at_10pct_tokens']),
                  score_separation=(result['positive_score_sum'] / max(1, result['positive_tokens'])
                                    - result['background_score_sum'] / max(1, result['background_tokens'])),
                  metric_interpretation='Weak Teacher-mask agreement on train; NOT evidence ground-truth accuracy. '
                    'Prior-calibrated BCE + within-review softmax mass loss; read score separation and ranking at fixed coverage.')
    if 'unweighted_label_sum' in result:
        result.update(
            unweighted_label_ce=result['unweighted_label_sum'] / count,
            decision_token_ce=result['decision_token_ce_sum'] / max(1, result.get('decision_token_count', 0)),
            boilerplate_token_ce=result['boilerplate_token_ce_sum'] / max(1, result.get('boilerplate_token_count', 0)),
        )
    ord_lrs = [float(g['lr']) for g in optimizer.param_groups if g.get('lr_group') == 'ordinal_head']
    if ord_lrs:
        result['last_ordinal_lr'] = ord_lrs[0]
    if 'ordinal_pair_sum' in result:
        tp = result.get('ordinal_presence_tp', 0.0)
        fp = result.get('ordinal_presence_fp', 0.0)
        fn = result.get('ordinal_presence_fn', 0.0)
        pres_f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
        ord_update = {
            'ordinal_loss': result['ordinal_pair_sum'] / count,
            'ordinal_coral_bce': result['ordinal_coral_pair_sum'] / count,
            'ordinal_presence_bce': result['ordinal_presence_pair_sum'] / count,
            'ordinal_active_acc': result['ordinal_active_hits'] / max(1, result['ordinal_active_total']),
            'ordinal_same_recall': result['ordinal_same_hits'] / max(1, result['ordinal_same_total']),
            'ordinal_polarity_flip_rate': result.get('ordinal_flip_hits', 0.0) / max(1, result['ordinal_active_total']),
            'ordinal_presence_acc': result.get('ordinal_presence_hits', 0.0) / max(1, result.get('ordinal_presence_total', 1.0)),
            'ordinal_presence_f1': pres_f1,
        }
        if getattr(core, 'ordinal_head', None) is not None:
            with torch.no_grad():
                c_vec = core.ordinal_head.center.detach().float().cpu().tolist()
                hg_vec = F.softplus(core.ordinal_head.half_gap_raw.detach().float()).clamp_min(1e-4).cpu().tolist()
                ord_update['ordinal_thresholds'] = {
                    a: {
                        'center': round(c_vec[i], 4),
                        'half_gap': round(hg_vec[i], 4),
                        'b1': round(c_vec[i] + hg_vec[i], 4),
                        'b2': round(c_vec[i] - hg_vec[i], 4),
                    }
                    for i, a in enumerate(ASPECT_ORDER)
                }
        result.update(ord_update)
    return global_step, result, logs


def save_localization_checkpoint(path, model, tokenizer, metadata, optimizer=None, scheduler=None, scaler=None):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    core = model.module if hasattr(model, 'module') else model
    core.lm.save_pretrained(path)
    tokenizer.save_pretrained(path)
    architecture = {'schema_version': LOCALIZATION_REVISION, 'aspect_order': list(ASPECT_ORDER),
                    'hidden_size': core.localization_head.hidden_size,
                    'projection_dim': core.localization_head.projection_dim}
    torch.save(core.localization_head.state_dict(), path / 'localization_head.pt')
    (path / 'localization_config.json').write_text(json.dumps(architecture, indent=2) + '\n')
    if getattr(core, 'ordinal_head', None) is not None:
        ord_cfg = {'schema_version': 'coral_ordinal_v1', 'aspect_order': list(ASPECT_ORDER),
                   'hidden_size': core.ordinal_head.hidden_size,
                   'projection_dim': core.ordinal_head.projection_dim}
        torch.save(core.ordinal_head.state_dict(), path / 'ordinal_head.pt')
        (path / 'ordinal_config.json').write_text(json.dumps(ord_cfg, indent=2) + '\n')
    (path / 'checkpoint_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str) + '\n')
    if optimizer is not None:
        torch.save({'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict() if scheduler else None,
                    'scaler': scaler.state_dict() if scaler else None}, path / 'training_state.pt')


def load_ordinal_head(path, device='cpu'):
    path = Path(path)
    config = json.loads((path / 'ordinal_config.json').read_text())
    if config['aspect_order'] != list(ASPECT_ORDER) or config['schema_version'] != 'coral_ordinal_v1':
        raise ValueError('Checkpoint ordinal head architecture mismatch.')
    head = AuxiliaryOrdinalPreferenceHead(config['hidden_size'], config['projection_dim']).to(device)
    try:
        state = torch.load(path / 'ordinal_head.pt', map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(path / 'ordinal_head.pt', map_location=device)
    head.load_state_dict(state)
    return head


def load_localization_head(path, device='cpu'):
    path = Path(path)
    config = json.loads((path / 'localization_config.json').read_text())
    if config['aspect_order'] != list(ASPECT_ORDER) or config['schema_version'] != LOCALIZATION_REVISION:
        raise ValueError('Checkpoint localization architecture/aspect order mismatch.')
    head = EvidenceLocalizationHead(config['hidden_size'], config['projection_dim']).to(device)
    try:
        state = torch.load(path / 'localization_head.pt', map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(path / 'localization_head.pt', map_location=device)
    if 'output.weight' in state and state['output.weight'].shape == (1, config['projection_dim']):
        state = dict(state)
        state['output.weight'] = state['output.weight'].expand(4, -1).contiguous()
    head.load_state_dict(state)
    return head


def preflight_token_coverage(encoded):
    cells = [[0] * 4 for _ in range(2)]
    reasons, guided = {}, 0
    for item in encoded:
        any_valid = False
        for side in range(2):
            for aspect in range(4):
                cells[side][aspect] += int(item['localization_valid'][side][aspect])
                any_valid |= item['localization_valid'][side][aspect]
                reason = item['localization_ignore_reasons'][side][aspect]
                if reason:
                    reasons[reason] = reasons.get(reason, 0) + 1
        guided += int(any_valid)
    return {'actual_guided_pairs': guided, 'actual_guided_groups': sum(map(sum, cells)),
            'valid_groups_by_side_aspect': cells, 'ignore_reasons': reasons,
            'gold_pairs': len(encoded), 'selected_pairs': sum(x['selected_for_auxiliary'] for x in encoded),
            'evidence_generation_sequences': sum(x.get('auxiliary') is not None for x in encoded)}


def tokenizer_identity(tok):
    backend = getattr(tok, 'backend_tokenizer', None)
    return {'class': type(tok).__name__, 'name_or_path': getattr(tok, 'name_or_path', None),
            'revision': getattr(tok, 'init_kwargs', {}).get('_commit_hash'),
            'tokenizer_sha256': hashlib.sha256(backend.to_str().encode()).hexdigest() if backend else None,
            'chat_template_hash': content_hash(getattr(tok, 'chat_template', None)),
            'eos_token_id': tok.eos_token_id, 'pad_token_id': tok.pad_token_id}


def stable_pair_order(pairs, selection):
    """Frozen preprocessing order is independent of the training sampler seed."""
    by_id = {row['id']: (row, record) for row, record in pairs}
    ordered = selection.get('ordered_pair_ids')
    if ordered is None:
        ordered = sorted(by_id)
    if len(ordered) != len(pairs) or len(set(ordered)) != len(ordered) or set(ordered) != set(by_id):
        raise ValueError('Reference encoded order must contain every Gold ID exactly once.')
    return [by_id[pair_id] for pair_id in ordered]


def sidecar_index(spans, rows):
    from collections import Counter
    counts = Counter(record['pair_id'] for record in spans)
    if len(spans) != len(rows) or any(n != 1 for n in counts.values()) or set(counts) != {r['id'] for r in rows}:
        raise ValueError('Sidecar must preserve ALL Gold IDs exactly once; duplicate records are forbidden.')
    return {record['pair_id']: record for record in spans}


def resolve_model_revision(model, revision):
    """Resolve a branch/tag once BEFORE preprocessing; workers use only this SHA."""
    import re
    if re.fullmatch(r'[0-9a-fA-F]{40}', revision or ''):
        return revision.lower()
    from huggingface_hub import model_info
    commit = model_info(model, revision=revision or 'main').sha
    if not re.fullmatch(r'[0-9a-f]{40}', commit or ''):
        raise ValueError('Cannot resolve model/tokenizer to an immutable Hub revision.')
    return commit


def verify_loaded_identity(lm, tok, cfg):
    if getattr(lm.config, '_commit_hash', None) != cfg['model_revision']:
        raise ValueError('Loaded model revision differs from pinned preprocessing/resume revision.')
    actual, expected = tokenizer_identity(tok), cfg['tokenizer']
    for key in ('tokenizer_sha256', 'chat_template_hash', 'eos_token_id', 'pad_token_id'):
        if actual[key] != expected[key]:
            raise ValueError(f'Loaded tokenizer identity mismatch: {key}.')


def prepare_localization_run(api):
    """CPU preflight before loading Qwen weights; selection stays manifest-owned."""
    version = str(api['STUDENT_VERSION'])
    if version not in ('3.1', '3.2', '3.3', '3.5', '3.7', '3.8', '5.1', '6.2'):
        raise ValueError('Only V3.1/V3.2/V3.3/V3.5/V3.7/V3.8/V5.1/V6.2 are implemented here.')
    if api['MAX_REVIEW_CHARS'] is not None:
        raise ValueError('Source spans require full original reviews; max_review_chars must remain None.')
    if api['RESUME_CHECKPOINT_PATH'] and api['PREPARE_ONLY']:
        raise ValueError('Resume is a training action, incompatible with PREPARE_ONLY.')
    if api.get('MEMORY_SMOKE_ONLY') and (api['PREPARE_ONLY'] or api['RESUME_CHECKPOINT_PATH']):
        raise ValueError('Memory smoke is a disposable fresh-model probe; disable PREPARE_ONLY/resume.')
    loc = api['LOCALIZATION']
    if type(loc['projection_dim']) is not int or loc['projection_dim'] < 1:
        raise ValueError('projection_dim must be a positive integer.')
    if not all(math.isfinite(loc[k]) and loc[k] >= 0 for k in ('lambda_loc', 'rho')):
        raise ValueError('Localization loss coefficients must be finite and nonnegative.')
    ord_cfg = dict(api.get('ORDINAL') or {})
    ord_enabled = bool(ord_cfg.get('lambda_ord', 0.0) > 0)
    if ord_enabled:
        if type(ord_cfg.get('projection_dim', 128)) is not int or ord_cfg.get('projection_dim', 128) < 1:
            raise ValueError('ORDINAL["projection_dim"] must be a positive integer.')
        for k in ('lambda_ord', 'presence_weight', 'head_lr'):
            v = ord_cfg.get(k, 0.5 if k == 'presence_weight' else 5e-4 if k == 'head_lr' else 0.0)
            if not math.isfinite(v) or v < 0:
                raise ValueError(f'ORDINAL[{k!r}] must be finite and nonnegative.')
    selective_cfg = dict(api.get('SELECTIVE_TOKEN_LOSS') or {})
    rows = api['prepared']['train']
    teacher = Path(api['TEACHER_FULL_PATH'])
    supervision = api['import_full_rationales']()
    selection = (json.loads(Path(api['SELECTION_MANIFEST_PATH']).read_text())
                 if api['SELECTION_MANIFEST_PATH'] else api['REFERENCE_SELECTION'])
    selected = api['checked_selection'](selection, rows, teacher, supervision)
    if api['SELECTION_MANIFEST_PATH'] is None and api['EVIDENCE_PAIRS'] != len(selected):
        raise ValueError('Default selection is frozen by its actual V3.1 manifest. Do not change quota to reselect/backfill IDs.')
    selected_set = set(selected)
    output = Path(api['OUTPUT_DIR']) / 'semantic' / 'rationale'
    output.mkdir(parents=True, exist_ok=True)
    rag_index_path = None
    rag_id = None
    if api['SOURCE_SPANS_PATH']:
        sidecar_path = Path(api['SOURCE_SPANS_PATH'])
        spans = [json.loads(line) for line in sidecar_path.read_text().splitlines() if line.strip()]
        meta_path = sidecar_path.with_suffix('.meta.json')
        span_meta = json.loads(meta_path.read_text())
        if (span_meta['sidecar_sha256'] != file_hash(sidecar_path)
                or span_meta['sidecar_content_hash'] != content_hash(spans)
                or span_meta['teacher_sha256'] != file_hash(teacher)
                or span_meta['gold_rows_hash'] != content_hash([(r['id'], r['sample_hash']) for r in rows])
                or span_meta['selection_hash'] != content_hash(sorted(selected))
                or span_meta['alignment_policy'] != ALIGNMENT_POLICY
                or span_meta.get('alignment_source_hash') != api['LOCALIZATION_SOURCE_HASHES']['spans']):
            raise ValueError('Sidecar data/selection/alignment implementation hash mismatch; rebuild offline.')
    else:
        snapshots = teacher_source_snapshots(api, rows, teacher, supervision)
        spans, span_meta = build_source_spans(rows, supervision, selected, file_hash(teacher), selection, snapshots)
        span_meta['alignment_source_hash'] = api['LOCALIZATION_SOURCE_HASHES']['spans']
        digest = hashlib.sha256()
        for record in spans:
            digest.update((json.dumps(record, ensure_ascii=False) + '\n').encode('utf-8'))
        span_meta['sidecar_sha256'] = digest.hexdigest()
    by_id = sidecar_index(spans, rows)
    for row in rows:
        record = by_id[row['id']]
        validate_span_record(record, row)
        if record['selected_for_auxiliary'] != (row['id'] in selected_set):
            raise ValueError('Sidecar selected IDs changed; do not repair/backfill selection.')
        candidate = supervision.get(row['id'])
        if record['teacher_record_hash'] != (content_hash(candidate) if candidate else None):
            raise ValueError('Sidecar importer-selected Teacher record differs from active importer.')

    # Step 2.0: Side-Level Gold-K5 Mention Gating (applied in-memory after raw provenance checks)
    gating_enabled = bool(api.get('GOLD_K5_MENTION_GATING', False))
    gold_k5_audit = None
    active_supervision = supervision
    active_by_id = by_id
    if gating_enabled:
        raw_data = api.get('data') or {}
        raw_train = raw_data['train'] if 'train' in raw_data else None
        k5_rows = []
        for r in rows:
            prof = r.get('profileName') or r.get('reviewer')
            raw_idx = int(r['id'])
            if (prof is None or str(prof).strip() in ('', 'nan', 'None')) and raw_train is not None and 0 <= raw_idx < len(raw_train):
                raw_item = raw_train[raw_idx]
                prof = raw_item.get('profileName') if hasattr(raw_item, 'get') else None
            if prof is not None and str(prof).strip() not in ('', 'nan', 'None'):
                r_copy = dict(r)
                r_copy['profileName'] = str(prof).strip()
                k5_rows.append(r_copy)
            else:
                k5_rows.append(r)
        if len(k5_rows) >= 20 and all(not (r.get('profileName') or r.get('reviewer')) for r in k5_rows):
            raise ValueError('GOLD_K5_MENTION_GATING requires real profileName on train rows.')
        review_mentions, k5_graph_audit = infer_gold_k5_review_mentions(k5_rows)
        active_supervision, active_by_id, gating_stats = apply_gold_k5_gating_track_a(
            k5_rows, supervision, by_id, selected_set, review_mentions
        )
        gold_k5_audit = {'enabled': True, 'k5_graph': k5_graph_audit, 'gating': gating_stats}

    if version in ('3.5', '5.1'):
        rag_index_path = str(api['ensure_rag_v35_index'](api, output))
        api['prepare_rag_v35'](index_path=rag_index_path, selected_high_ids=selected, teacher_map=active_supervision)
        rag_id = api['rag_v35_identity'](index_path=rag_index_path)

    bridge_cfg = dict(api.get('BRIDGE') or {}) if version == '6.2' else {}
    bridge_ids = set(select_bridge_ids(
        rows, selected,
        count=int(bridge_cfg.get('pairs', 512)),
        seed=int(bridge_cfg.get('seed', api['SEED'])),
    )) if (version == '6.2' and int(bridge_cfg.get('pairs', 512)) > 0) else set()

    pairs = [(row, {'label': api['label_example'](row),
                    # V3.2 never renders/processes an evidence-generation task; V3.8 embeds evidence in label-first sequence.
                    'evidence': api['rationale_example'](row, active_supervision[row['id']]['supervision'])
                    if version in ('3.1', '3.3', '3.5', '3.7', '5.1', '6.2') and row['id'] in selected_set else None,
                    'label_first_evidence': format_evidence_lines(active_supervision[row['id']]['supervision'])
                    if version == '3.8' and row['id'] in selected_set else None,
                    'bridge': bridge_example(row, active_supervision[row['id']]['supervision'], api)
                    if version == '6.2' and row['id'] in bridge_ids else None}) for row in rows]
    pairs = stable_pair_order(pairs, selection)

    # On resume/re-evaluation reuse the pinned SHA even if Hub main has moved.
    prior_path = (Path(api['RESUME_CHECKPOINT_PATH']) / 'checkpoint_metadata.json'
                  if api['RESUME_CHECKPOINT_PATH'] else output / 'manifest.json')
    prior = json.loads(prior_path.read_text()) if prior_path.exists() else {}
    requested = api.get('MODEL_REVISION', 'main')
    resolved = resolve_model_revision(api['STUDENT_MODEL'],
        prior['model_revision'] if prior.get('model_revision') and requested == 'main' else requested)
    api['RESOLVED_MODEL_REVISION'] = resolved
    tok = api['AutoTokenizer'].from_pretrained(api['STUDENT_MODEL'], use_fast=True, revision=resolved)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    encoded = [encode_localization_pair(tok, row, record, active_by_id[row['id']], api, version,
                api['MAX_INPUT_TOKENS'], api['MAX_TRAIN_TOKENS'],
                selective_cfg=selective_cfg, ordinal_enabled=ord_enabled) for row, record in pairs]
    swap_aug = bool(api.get('SWAP_AUGMENTATION', False))
    label_smoothing = float(api.get('LABEL_SMOOTHING', 0.0))
    lora_soup = bool(api.get('LORA_SOUP', False))
    if not math.isfinite(label_smoothing) or not 0.0 <= label_smoothing < 0.5:
        raise ValueError('LABEL_SMOOTHING must be finite and in [0.0, 0.5).')
    encoded_swp = None
    if swap_aug:
        encoded_swp = []
        for row, _ in pairs:
            pid = row['id']
            row_swp, sup_swp, sc_swp = swap_track_a_pair(
                row,
                active_supervision[pid] if pid in selected_set else None,
                active_by_id[pid],
            )
            rec_swp = {
                'label': api['label_example'](row_swp),
                'evidence': (api['rationale_example'](row_swp, sup_swp['supervision'])
                             if version in ('3.1', '3.3', '3.5', '3.7', '5.1', '6.2') and sup_swp is not None else None),
                'label_first_evidence': (format_evidence_lines(sup_swp['supervision'])
                                         if version == '3.8' and sup_swp is not None else None),
                'bridge': (bridge_example(row_swp, sup_swp['supervision'], api)
                           if version == '6.2' and pid in bridge_ids and sup_swp is not None else None),
            }
            encoded_swp.append(encode_localization_pair(
                tok, row_swp, rec_swp, sc_swp, api, version,
                api['MAX_INPUT_TOKENS'], api['MAX_TRAIN_TOKENS'],
                selective_cfg=selective_cfg, ordinal_enabled=ord_enabled,
            ))
    # Validate all held-out generation prefixes, without Teacher supervision there.
    prev_eval_mode = api.get('_RAG_V35_EVAL_MODE', False)
    heldout_lengths = {'val': [], 'test': []}
    if version in ('3.5', '5.1'):
        if 'set_rag_v35_eval_mode' in api:
            prev_eval_mode = api['set_rag_v35_eval_mode'](True)
        elif '_RAG_V35_EVAL_MODE' in api:
            api['_RAG_V35_EVAL_MODE'] = True
    try:
        for split in ('val', 'test'):
            for row in api['prepared'][split]:
                enc_eval = full_sequence_encoding(tok, *api['label_example'](row), api['chat_prompt'],
                                                  api['MAX_INPUT_TOKENS'], api['MAX_TRAIN_TOKENS'], 1)
                heldout_lengths[split].append(enc_eval['prefix_end_index'] + 1)
    finally:
        if version in ('3.5', '5.1'):
            if 'set_rag_v35_eval_mode' in api:
                api['set_rag_v35_eval_mode'](prev_eval_mode)
            elif '_RAG_V35_EVAL_MODE' in api:
                api['_RAG_V35_EVAL_MODE'] = prev_eval_mode
    token_coverage = preflight_token_coverage(encoded)
    train = dict(api['TRAIN'])
    n, effective = len(rows), api['TRAIN_BATCH_SIZE'] * api['NUM_GPUS'] * api['GRAD_ACCUM_STEPS']
    budget = {'unique_pairs_per_epoch': n, 'gold_examples_per_epoch': n,
              'optimizer_steps_per_epoch': math.ceil(n / effective),
              'effective_total_optimizer_steps': math.ceil(n / effective) * train['epochs']['rationale'],
              'effective_batch_size': effective, 'ddp_gold_padding_examples': 0,
              'task_sequences_per_epoch': n + token_coverage['evidence_generation_sequences']}
    schedule = localization_schedule(budget['effective_total_optimizer_steps'], train['warmup_ratio'])
    def _len_stats(vals):
        if not vals:
            return None
        s = sorted(vals)
        return {'count': len(s), 'median': s[len(s) // 2], 'p95': s[min(len(s) - 1, int(0.95 * len(s)))], 'max': s[-1]}
    lengths = [len(x['input_ids']) for x in encoded]
    aux_lengths = [len(x['auxiliary']['input_ids']) for x in encoded if x.get('auxiliary') is not None]
    length_summary = {
        'train_label_total': _len_stats(lengths),
        'train_label_input': _len_stats([x['prefix_end_index'] + 1 for x in encoded]),
        'train_evidence_total': _len_stats(aux_lengths),
        'val_label_input': _len_stats(heldout_lengths['val']),
        'test_label_input': _len_stats(heldout_lengths['test']),
    }
    ordinal_preflight = None
    if ord_enabled:
        idx_to_cls = {0: 'R1', 1: 'R2', 2: 'SAME', 3: 'MISSING'}
        readout_by_aspect_cls = {a: {c: set() for c in idx_to_cls.values()} for a in ASPECT_ORDER}
        for x in encoded:
            for ai, a in enumerate(ASPECT_ORDER):
                tok_str = tok.decode([x['input_ids'][x['eq_positions'][ai]]], skip_special_tokens=False)
                readout_by_aspect_cls[a][idx_to_cls[x['gold_classes'][ai]]].add(tok_str)
        invariant = all(
            len({t for s in readout_by_aspect_cls[a].values() for t in s}) == 1
            for a in ASPECT_ORDER
        )
        ordinal_preflight = {
            'invariant_across_classes': invariant,
            'readout_tokens_by_aspect_class': {
                a: {c: sorted(v) for c, v in d.items()} for a, d in readout_by_aspect_cls.items()
            },
        }
        if not invariant:
            raise AssertionError(f'Ordinal readout token varies across classes (BPE leakage): {ordinal_preflight}')
    selective_preflight = None
    if selective_cfg.get('enabled'):
        dec_w = float(selective_cfg.get('decision_weight', 1.0))
        dec_shares = []
        sample_weights = []
        for x in encoded:
            resp = [(t, w) for t, lab, w in zip(x['input_ids'], x['labels'], x['token_weights']) if lab != -100]
            tot_w = sum(w for _, w in resp)
            dec_shares.append(sum(w for _, w in resp if abs(w - dec_w) < 1e-6) / max(tot_w, 1e-9))
            if len(sample_weights) < 2:
                sample_weights.append({
                    'pair_id': x['pair_id'],
                    'tokens': [(tok.decode([t], skip_special_tokens=False), round(w, 3)) for t, w in resp],
                })
        selective_preflight = {
            'decision_weight': dec_w,
            'boilerplate_weight': float(selective_cfg.get('boilerplate_weight', 0.25)),
            'mean_decision_weight_share': round(sum(dec_shares) / max(len(dec_shares), 1), 4),
            'samples': sample_weights,
        }
    target_debug = [{'pair_id': x['pair_id'], 'prefix_end_index': x['prefix_end_index'],
                     'decoded_response': tok.decode([token for token, label in zip(x['input_ids'], x['labels'])
                                                     if label != -100], skip_special_tokens=False)}
                    for x in encoded[:2]]
    cfg = {'version': version, 'student_model': api['STUDENT_MODEL'], 'seed': api['SEED'],
           'model_revision': resolved,
           'quant_4bit': api['QUANT_4BIT'], 'num_gpus': api['NUM_GPUS'], 'train': train,
           'eval': api['EVAL'], 'label_format': 'semantic', 'localization': loc,
           'lambda_e': api['EVIDENCE_LOSS_WEIGHT'] if version in ('3.1', '3.3', '3.5', '3.7', '3.8', '5.1', '6.2') else 0.,
           'source_hashes': api['LOCALIZATION_SOURCE_HASHES'],
           'parent_notebook_sha256': api['PARENT_NOTEBOOK_SHA256'],
           'teacher_sha256': file_hash(teacher), 'gold_data_hash': api['DATA_HASH'],
           'train_rows_hash': content_hash(rows),
           'validation_rows_hash': content_hash(api['prepared']['val']),
           'selection_hash': content_hash(sorted(selected)), 'span_sha256': span_meta['sidecar_sha256'],
           'span_content_hash': span_meta['sidecar_content_hash'],
           'tokenizer': tokenizer_identity(tok),
           'encoded_data_hash': content_hash(encoded), 'budget': budget,
           'precision_policy': 'native_bf16_else_fp16_T4_v1',
           'optimizer': 'paged_adamw_8bit' if api['QUANT_4BIT'] else 'adamw_torch',
           'scheduler': schedule, 'max_grad_norm': 1.,
           'loss_normalization': ('selective_decision_token_weighted_then_pair_mean'
                                  if selective_cfg.get('enabled') else 'response_token_mean_per_task_then_original_pair_mean'),
           'systems_hash': content_hash([api['LABEL_SYSTEM'], api['RATIONALE_SYSTEM']]),
           'evaluation_policy': 'unchanged_baseline_three_class_v1',
           'inference': ('rag_v51_compressed_contrastive_pretrained_LM_head_label_generation'
                         if version == '5.1' else
                         'rag_v35_csls_oriented_pretrained_LM_head_label_generation'
                         if version == '3.5' else 'reviews_only_pretrained_LM_head_label_generation'),
           'checkpoint_selection': 'best_validation_macro_class_f1_strict_greater',
           'reproducibility': api['REPRODUCIBILITY']}
    if rag_id is not None:
        cfg['rag'] = rag_id
    if gating_enabled:
        cfg['gold_k5_mention_gating'] = True
    if swap_aug:
        cfg['swap_augmentation'] = True
        cfg['encoded_swp_data_hash'] = content_hash(encoded_swp)
    if label_smoothing > 0.0:
        cfg['label_smoothing'] = label_smoothing
    if lora_soup:
        cfg['lora_soup'] = True
    if version == '6.2' and bridge_ids:
        cfg['bridge'] = {
            'pairs': len(bridge_ids),
            'task_scale': float(bridge_cfg.get('task_scale', 0.1)),
            'seed': int(bridge_cfg.get('seed', api['SEED'])),
            'bridge_ids_hash': content_hash(sorted(bridge_ids)),
        }
    if selective_cfg:
        cfg['selective_token_loss'] = selective_cfg
    if ord_enabled:
        cfg['ordinal'] = {
            'kind': 'coral_ordinal_v1',
            'projection_dim': int(ord_cfg.get('projection_dim', 128)),
            'lambda_ord': float(ord_cfg['lambda_ord']),
            'presence_weight': float(ord_cfg.get('presence_weight', 0.5)),
            'head_lr': float(ord_cfg.get('head_lr', 5e-4)),
        }
    cfg['training_key'] = content_hash(cfg)
    # A changed preset must not overwrite the preprocessing/audit artifacts of an
    # earlier completed run, even if no training is launched after the error.
    manifest = output / 'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()).get('training_key') != cfg['training_key']:
        raise ValueError('OUTPUT_DIR contains another completed source/config/data key; choose a new directory.')
    if api['RESUME_CHECKPOINT_PATH']:
        resume = Path(api['RESUME_CHECKPOINT_PATH'])
        required = ['adapter_config.json', 'localization_config.json', 'localization_head.pt',
                    'training_state.pt', 'checkpoint_metadata.json'] + [
                    f'rng_rank{rank}.pt' for rank in range(api['NUM_GPUS'])]
        if ord_enabled:
            required += ['ordinal_config.json', 'ordinal_head.pt']
        if not all((resume / name).exists() for name in required):
            raise ValueError('Resume requires a full epoch adapter+head+optimizer+per-rank-RNG checkpoint.')
        if json.loads((resume / 'checkpoint_metadata.json').read_text()).get('training_key') != cfg['training_key']:
            raise ValueError('Resume source/config/data/selection/span hash mismatch; checked before model load.')
    if not api['SOURCE_SPANS_PATH']:
        _, saved_meta = write_span_artifacts(output / 'source_spans', rows, spans, span_meta)
        if saved_meta['sidecar_sha256'] != span_meta['sidecar_sha256']:
            raise RuntimeError('Written sidecar hash differs from preflight provenance.')
    job = {'config': cfg, 'output_dir': str(output), 'encoded_path': str(output / 'encoded_pairs.json'),
           'encoded_swp_path': str(output / 'encoded_pairs_swp.json') if encoded_swp is not None else None,
           'memory_smoke_only': bool(api.get('MEMORY_SMOKE_ONLY', False)),
           'resume': api['RESUME_CHECKPOINT_PATH'], 'span_metadata': span_meta,
           'selection_manifest': selection, 'token_coverage': token_coverage,
           'test_rows_hash': content_hash(api['prepared']['test'])}
    rag_audit_stats = None
    if rag_index_path is not None:
        job['rag_index_path'] = rag_index_path
        rag_state = api['prepare_rag_v35'](index_path=rag_index_path)
        rag_audit_stats = rag_state['payload'].get('audit_stats')
        api['write_json'](output / 'rag_manifest.json', {
            'identity': rag_id,
            'audit_stats': rag_audit_stats,
            'demonstrations': list(rag_state['audit'].values()),
        })
    preflight_payload = {
        **token_coverage, 'budget': budget,
        'label_sequence_max_tokens': max(lengths), 'length_summary': length_summary,
        'response_span_debug': target_debug, 'span_coverage': span_meta['coverage'],
        'gold_k5_mention_gating': gold_k5_audit,
        'ordinal_preflight': ordinal_preflight, 'selective_token_loss_preflight': selective_preflight,
        'rag_audit_stats': rag_audit_stats, 'config': cfg,
    }
    if gold_k5_audit is not None:
        api['write_json'](output / 'gold_k5_mention_gating.json', gold_k5_audit)
    api['write_json'](output / 'encoded_pairs.json', encoded)
    if encoded_swp is not None:
        api['write_json'](output / 'encoded_pairs_swp.json', encoded_swp)
    api['write_json'](output / 'job.json', job)
    api['write_json'](output / 'selection_manifest.json', selection)
    api['write_json'](output / 'preflight.json', preflight_payload)
    print('LOCALIZATION PREFLIGHT:', json.dumps({'version': version, **token_coverage,
          'budget': budget, 'scheduler': schedule, 'length_summary': length_summary}, ensure_ascii=False))
    if gold_k5_audit is not None:
        print('GOLD-K5 MENTION GATING (Step 2.0):', json.dumps(gold_k5_audit, ensure_ascii=False))
    if ordinal_preflight is not None:
        print('ORDINAL PREFLIGHT (anti-leakage):', json.dumps(ordinal_preflight, ensure_ascii=False))
    if selective_preflight is not None:
        print('SELECTIVE TOKEN LOSS PREFLIGHT:', json.dumps(selective_preflight, ensure_ascii=False))
    if rag_audit_stats is not None:
        print('RAG V3.5 CSLS AUDIT:', json.dumps(rag_audit_stats, ensure_ascii=False))
    print('Gold targets:', target_debug)
    return job


def seed_worker(seed):
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_scaler(enabled):
    return torch.amp.GradScaler('cuda', init_scale=2.**14, enabled=enabled)


def localization_schedule(total_attempts, warmup_ratio):
    if type(total_attempts) is not int or total_attempts < 1:
        raise ValueError('Scheduler requires a positive integer planned update budget.')
    if not math.isfinite(warmup_ratio) or not 0 <= warmup_ratio < 1:
        raise ValueError('warmup_ratio must be finite and in [0, 1).')
    warmup = math.ceil(total_attempts * warmup_ratio)
    return {'policy': 'linear_warmup_then_decay_v1', 'warmup_ratio': warmup_ratio,
            'warmup_updates': warmup, 'planned_attempted_updates': total_attempts,
            'advance_on': 'successful_optimizer_updates_only'}


def make_localization_scheduler(optimizer, configuration):
    warmup = configuration['warmup_updates']
    total = configuration['planned_attempted_updates']
    def multiplier(successful_updates):
        if successful_updates < warmup:
            return (successful_updates + 1) / max(1, warmup)
        return max(0., (total - successful_updates) / max(1, total - warmup))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def memory_smoke_pair(encoded, version):
    candidates = [item for item in encoded if item['selected_for_auxiliary']
                  and (version not in ('3.1', '3.3', '3.5', '3.7', '5.1') or item.get('auxiliary') is not None)]
    if not candidates:
        raise ValueError('Memory smoke requires a selected pair with all active tasks.')
    def footprint(item):
        lengths = [len(item['input_ids'])]
        if item.get('auxiliary') is not None:
            lengths.append(len(item['auxiliary']['input_ids']))
        # Collation pads both tasks to the longer sequence. Full vocabulary
        # logits scale with sequences * padded length, not sum of raw lengths.
        return len(lengths) * max(lengths), sum(lengths), item['pair_id']
    return max(candidates, key=footprint)


def run_memory_smoke(api, job, model, encoded, optimizer, scheduler, scaler, dtype, device, actual, pad_token_id):
    """Isolated disposable training probe, NEVER a completed dataset training run."""
    cfg = job['config']
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    world = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    item = memory_smoke_pair(encoded, cfg['version'])
    # The same worst padded pair on EVERY rank/microbatch. This intentionally
    # repeats one probe, not the real training dataset or its Gold audit counts.
    copies = world * cfg['train']['batch_size'] * cfg['train']['gradient_accumulation']
    probe = [item] * copies
    folder = Path(job['output_dir']) / 'memory_smoke'
    folder.mkdir(parents=True, exist_ok=True)
    lengths = [len(item['input_ids'])] + ([len(item['auxiliary']['input_ids'])]
               if item.get('auxiliary') is not None else [])
    report = {'status': 'running', 'rank': rank, 'pair_id': item['pair_id'],
              'task_sequence_lengths': lengths, 'padded_tokens_per_pair': len(lengths) * max(lengths),
              'original_pairs_per_rank_microbatch': cfg['train']['batch_size'],
              'task_sequences_per_rank_microbatch': len(lengths) * cfg['train']['batch_size'],
              'gradient_accumulation': cfg['train']['gradient_accumulation'],
              'max_attempted_updates': 3, 'attempted_updates': 0, 'successful_optimizer_updates': 0,
              'scaler_skipped_updates': 0, 'training_key': cfg['training_key'],
              'provenance': actual,
              'note': 'Disposable longest-padded-selected-pair probe repeated for accumulation on every GPU. '
                      'No full training, validation/test, checkpoint, or main-run weights are saved.'}
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    report['allocated_before_step_bytes'] = torch.cuda.memory_allocated(device)
    report['reserved_before_step_bytes'] = torch.cuda.memory_reserved(device)
    try:
        for attempt in range(3):
            ord_cfg = cfg.get('ordinal') or {}
            _, record, _ = train_localization_epoch(model, probe,
                LocalizationCollator(pad_token_id), optimizer, scheduler, scaler,
                epoch=attempt, seed=cfg['seed'], batch_size=cfg['train']['batch_size'],
                accumulation=cfg['train']['gradient_accumulation'], device=device, dtype=dtype,
                lambda_e=cfg['lambda_e'], lambda_loc=cfg['localization']['lambda_loc'],
                rho=cfg['localization']['rho'], global_step=attempt,
                split_tasks=(cfg.get('version') in ('3.5', '5.1')),
                lambda_ord=float(ord_cfg.get('lambda_ord', 0.0)),
                ordinal_presence_weight=float(ord_cfg.get('presence_weight', 0.5)))
            for key in ('attempted_updates', 'successful_optimizer_updates', 'scaler_skipped_updates'):
                report[key] += record[key]
            if report['successful_optimizer_updates']:
                break
        torch.cuda.synchronize(device)
        report['status'] = 'passed' if report['successful_optimizer_updates'] else 'overflow_no_successful_update'
    except RuntimeError as error:
        report.update(status='oom' if 'out of memory' in str(error).lower() else 'failed', error=str(error))
        raise
    finally:
        report.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
        api['write_json'](folder / f'rank{rank}.json', report)
        print('MEMORY SMOKE:', json.dumps({k: v for k, v in report.items() if k != 'provenance'}), flush=True)
    parts = [report]
    if world > 1:
        parts = [None] * world
        torch.distributed.all_gather_object(parts, report)
    if rank == 0:
        api['write_json'](folder / 'report.json', {'mode': 'memory_smoke_only', 'ranks': parts,
            'status': 'passed' if all(p['status'] == 'passed' for p in parts) else 'not_passed'})
    if any(p['status'] != 'passed' for p in parts):
        raise RuntimeError('Memory smoke did not complete a successful optimizer update; inspect per-rank reports.')


def compute_error_audit(rows, predictions, parse_fn, metric):
    """Structured SUDO error taxonomy across 4*N aspect slots (zero impact on official PRF)."""
    num_to_lbl = {1: 'R1', -1: 'R2', 0: 'SAME', None: 'MISSING'}
    gold_dist = {'R1': 0, 'R2': 0, 'SAME': 0, 'MISSING': 0}
    pred_dist = {'R1': 0, 'R2': 0, 'SAME': 0, 'MISSING': 0, 'INVALID': 0}
    per_aspect_err = {a: {'errors': 0, 'same_vs_pref': 0, 'flips': 0, 'm_to_r': 0, 'r_to_m': 0} for a in ASPECT_ORDER}
    pref_to_same = same_to_pref = flips = m_to_r = r_to_m = invalid_slots = total_errors = 0
    for row, pred_text in zip(rows, predictions):
        g = parse_fn(row['gold'])
        p = parse_fn(pred_text)
        for a in ASPECT_ORDER:
            gv, pv_raw = g[a], p[a]
            gold_dist[num_to_lbl[gv]] += 1
            if pv_raw == 'INVALID' or pv_raw not in (1, -1, 0, None):
                pred_dist['INVALID'] += 1
                invalid_slots += 1
                pv = None
            else:
                pred_dist[num_to_lbl[pv_raw]] += 1
                pv = pv_raw
            if gv == pv:
                continue
            total_errors += 1
            per_aspect_err[a]['errors'] += 1
            if gv is None and pv is not None:
                m_to_r += 1
                per_aspect_err[a]['m_to_r'] += 1
            elif gv is not None and pv is None:
                r_to_m += 1
                per_aspect_err[a]['r_to_m'] += 1
            elif gv in (1, -1) and pv == 0:
                pref_to_same += 1
                per_aspect_err[a]['same_vs_pref'] += 1
            elif gv == 0 and pv in (1, -1):
                same_to_pref += 1
                per_aspect_err[a]['same_vs_pref'] += 1
            elif (gv == 1 and pv == -1) or (gv == -1 and pv == 1):
                flips += 1
                per_aspect_err[a]['flips'] += 1
    same_vs_pref = pref_to_same + same_to_pref
    cls_f1 = {entry['label']: round(float(entry['f1']), 4) for entry in metric.get('per_class', [])}
    r1_f1, r2_f1, same_f1 = cls_f1.get('R1', 0.0), cls_f1.get('R2', 0.0), cls_f1.get('SAME', 0.0)
    return {
        'total_slots': 4 * len(rows),
        'total_errors': total_errors,
        'invalid_slots': invalid_slots,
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
        'per_aspect_f1': {a: round(float(metric['per_aspect'][a]['f1_macro_class']), 4) for a in ASPECT_ORDER if a in metric.get('per_aspect', {})},
        'per_aspect_errors': per_aspect_err,
        'gold_distribution': gold_dist,
        'pred_distribution': pred_dist,
    }


@torch.inference_mode()
def fast_gold_label_loss(api, lm, tok, rows):
    """Memory-safe Gold CE under native autocast with use_cache=False and response-only FP32 gather."""
    if not rows:
        return 0.0, 0
    system = api['LABEL_SYSTEM']
    examples = [api['tokenized_example'](tok, system, api['label_user'](r), r['gold'], add_eos=True) for r in rows]
    collate = api['ResponseCollator'](tok)
    device = lm.device
    amp = torch.autocast('cuda', dtype=native_compute_dtype()) if device.type == 'cuda' else nullcontext()
    total, count = 0.0, 0
    bs = int(api['EVAL']['batch_size'])
    for start in range(0, len(examples), bs):
        batch = collate(examples[start:start + bs])
        ids = batch['input_ids'].to(device)
        mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        with amp:
            logits = lm(input_ids=ids, attention_mask=mask, use_cache=False,
                        output_hidden_states=False, return_dict=True).logits
        targets = labels[:, 1:]
        valid = targets.ne(-100)
        sids, pos = valid.nonzero(as_tuple=True)
        if sids.numel():
            ce_sum = F.cross_entropy(logits[sids, pos].float(), targets[sids, pos], reduction='sum')
            total += float(ce_sum.item())
            count += int(valid.sum().item())
        del logits, ids, mask, labels
    return total, count


@torch.inference_mode()
def evaluate_localization_lm(api, lm, tok, rows, split, epoch, output_dir):
    """Exactly the parent's reviews-only generation/parser/evaluator; no head."""
    distributed = torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if distributed else 0
    world = torch.distributed.get_world_size() if distributed else 1
    lm.eval()
    shard = rows[rank::world]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    prev_eval_mode = api.get('_RAG_V35_EVAL_MODE', False)
    if str(api.get('STUDENT_VERSION')) in ('3.5', '5.1'):
        if 'set_rag_v35_eval_mode' in api:
            prev_eval_mode = api['set_rag_v35_eval_mode'](True)
        elif '_RAG_V35_EVAL_MODE' in api:
            api['_RAG_V35_EVAL_MODE'] = True
    eval_amp = (torch.autocast('cuda', dtype=native_compute_dtype())
                if torch.cuda.is_available() and lm.device.type == 'cuda' else nullcontext())
    try:
        with eval_amp:
            predictions = api['predict_labels'](lm, tok, shard, task='label')
        limit = api['EVAL']['loss_samples']
        loss_rows = rows[:limit] if limit is not None else rows
        total, tokens = fast_gold_label_loss(api, lm, tok, loss_rows[rank::world])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
            peak_res = round(torch.cuda.max_memory_reserved() / (1024 ** 3), 3)
        else:
            peak_alloc = peak_res = None
        part = {'rank': rank, 'indices': list(range(rank, len(rows), world)), 'predictions': predictions,
                'ce_total': total, 'ce_tokens': tokens, 'seconds': time.perf_counter() - started,
                'gpu_peak_allocated_gb': peak_alloc, 'gpu_peak_reserved_gb': peak_res}
        parts = [part]
        if distributed:
            parts = [None] * world
            torch.distributed.all_gather_object(parts, part)
        full = [None] * len(rows)
        for piece in parts:
            for index, prediction in zip(piece['indices'], piece['predictions']):
                full[index] = prediction
        if any(prediction is None for prediction in full):
            raise RuntimeError('Missing held-out predictions after DDP merge.')
        metric = api['score_predictions'](rows, full)
        error_audit = compute_error_audit(rows, full, api['parse_labels'], metric)
        loss = sum(p['ce_total'] for p in parts) / max(1, sum(p['ce_tokens'] for p in parts))
        pred_sec = max(p['seconds'] for p in parts)
        allocs = [p['gpu_peak_allocated_gb'] for p in parts if p.get('gpu_peak_allocated_gb') is not None]
        resvs = [p['gpu_peak_reserved_gb'] for p in parts if p.get('gpu_peak_reserved_gb') is not None]
        record = {'split': split, 'epoch': epoch, 'metrics': metric, 'error_audit': error_audit,
                  'gold_label_ce': loss, 'prediction_seconds': pred_sec,
                  'pairs_per_second': round(len(rows) / max(pred_sec, 1e-9), 3),
                  'gpu_peak_allocated_gb': max(allocs) if allocs else None,
                  'gpu_peak_reserved_gb': max(resvs) if resvs else None,
                  'input_contains_teacher_evidence': False, 'auxiliary_head_executed': False}
        if rank == 0:
            output = Path(output_dir)
            tag = f'validation_epoch_{epoch}' if split == 'val' else 'test_best'
            api['write_json'](output / (tag + '.json'), record)
            with (output / ('predictions_' + tag + '.jsonl')).open('w') as handle:
                for row, prediction in zip(rows, full):
                    handle.write(json.dumps({'id': row['id'], 'sample_hash': row['sample_hash'],
                        'gold': row['gold'], 'prediction': prediction, 'parsed_prediction': api['parse_labels'](prediction),
                        'split': split, 'epoch': epoch}, ensure_ascii=False) + '\n')
            samples = api['prediction_samples'](tok, rows, full, task='label')
            api['save_result_tables'](output / tag, f'V{api["STUDENT_VERSION"]} {split}', metric, loss, samples)
            ea = error_audit
            cf = ea['per_class_f1']
            af = ea['per_aspect_f1']
            print(
                f'{split} epoch={epoch} macro-F1={metric["f1_macro_class"]:.4f} '
                f'(R1={cf.get("R1", 0):.3f} R2={cf.get("R2", 0):.3f} SAME={cf.get("SAME", 0):.3f} gap={ea["same_gap"]:.3f}) | '
                f'App={af.get("appearance", 0):.3f} Aro={af.get("aroma", 0):.3f} '
                f'Pal={af.get("palate", 0):.3f} Tas={af.get("taste", 0):.3f} | '
                f'Exact={metric["pair_exact_match_accuracy"]:.4f} | '
                f'err={ea["total_errors"]} (S<->R={ea["same_vs_pref_total"]} '
                f'[R->S={ea["pref_to_same"]} S->R={ea["same_to_pref"]}] '
                f'flips={ea["polarity_flips"]} M->R={ea["missing_to_active_fp"]} R->M={ea["active_to_missing_fn"]}) | '
                f'{pred_sec:.1f}s peak={record["gpu_peak_allocated_gb"]}GB',
                flush=True,
            )
    finally:
        if str(api.get('STUDENT_VERSION')) in ('3.5', '5.1'):
            if 'set_rag_v35_eval_mode' in api:
                api['set_rag_v35_eval_mode'](prev_eval_mode)
            elif '_RAG_V35_EVAL_MODE' in api:
                api['_RAG_V35_EVAL_MODE'] = prev_eval_mode
    return record


def save_rank_rng(path, rank):
    import numpy as np
    torch.save({'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
                'cuda': torch.cuda.get_rng_state() if torch.cuda.is_available() else None},
               Path(path) / f'rng_rank{rank}.pt')


def load_rank_rng(path, rank):
    import numpy as np
    state = torch.load(Path(path) / f'rng_rank{rank}.pt', map_location='cpu', weights_only=False)
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'])


def run_localization_worker(api, job):
    """Explicit pair-window loop preserves CE/optimizer settings, including NF4 optimizer."""
    cfg, output = job['config'], Path(job['output_dir'])
    if cfg.get('version') in ('3.5', '5.1') and job.get('rag_index_path') and 'prepare_rag_v35' in api:
        api['prepare_rag_v35'](index_path=job['rag_index_path'], load_teacher=False)
    memory_smoke = job.get('memory_smoke_only', False)
    api['RESOLVED_MODEL_REVISION'] = cfg['model_revision']
    world = int(os.environ.get('WORLD_SIZE', '1'))
    rank, local_rank = int(os.environ.get('RANK', '0')), int(os.environ.get('LOCAL_RANK', '0'))
    if world != cfg['num_gpus']:
        raise ValueError('Worker world size differs from configured number of GPUs.')
    device = torch.device('cuda', local_rank)
    torch.cuda.set_device(local_rank)
    if world > 1 and not torch.distributed.is_initialized():
        torch.distributed.init_process_group('nccl')
    completed_path = output / 'manifest.json'
    completed = json.loads(completed_path.read_text()) if completed_path.exists() else None
    if not memory_smoke and completed and completed.get('training_key') == cfg['training_key'] and (output / 'adapter').exists():
        print('Training already complete for this exact source/config/data key; using saved best adapter.')
        if world > 1:
            torch.distributed.barrier()
        evaluate_saved_best(api, job)
        return
    if completed and not job['resume'] and not memory_smoke:
        raise ValueError('OUTPUT_DIR already has a different completed run. Choose a new output directory.')
    seed_worker(cfg['seed'])
    encoded = json.loads(Path(job['encoded_path']).read_text())
    if (content_hash(encoded) != cfg['encoded_data_hash']
            or content_hash(api['prepared']['train']) != cfg['train_rows_hash']
            or content_hash(api['prepared']['val']) != cfg['validation_rows_hash']):
        raise ValueError('Worker encoded/train/validation data changed after preflight.')
    encoded_swp = None
    if job.get('encoded_swp_path'):
        encoded_swp = json.loads(Path(job['encoded_swp_path']).read_text())
        if content_hash(encoded_swp) != cfg.get('encoded_swp_data_hash'):
            raise ValueError('Worker swapped encoded data changed after preflight.')
    lm, tok = api['load_student'](job['resume'], train=True)
    verify_loaded_identity(lm, tok, cfg)
    if cfg['train']['gradient_checkpointing'] and not lm.is_gradient_checkpointing:
        raise RuntimeError('gradient_checkpointing=True but model checkpointing is not enabled.')
    dtype = native_compute_dtype()
    lm.config.use_cache = False
    head = (load_localization_head(job['resume'], device) if job['resume'] else
            EvidenceLocalizationHead(lm.config.hidden_size, cfg['localization']['projection_dim']).to(device))
    if cfg['localization']['lambda_loc'] == 0:
        head.requires_grad_(False)
    ord_cfg = cfg.get('ordinal') or {}
    ordinal_head = None
    if float(ord_cfg.get('lambda_ord', 0.0)) > 0:
        ordinal_head = (load_ordinal_head(job['resume'], device) if job['resume'] else
                        AuxiliaryOrdinalPreferenceHead(lm.config.hidden_size, int(ord_cfg.get('projection_dim', 128))).to(device))
    model = GenerationWithLocalization(lm, head, ordinal_head=ordinal_head)
    parameters = [p for p in model.parameters() if p.requires_grad]
    # Same optimizer family/default eps/betas/decay policy as V3.1 Trainer.
    # Bias/LayerNorm and ordinal thresholds excluded from decay; ordinal_head gets its own head_lr.
    no_decay_substrings = ('bias', 'aspect_embedding', 'center', 'half_gap_raw')
    layer_norm_names = {name for name, module in model.named_modules()
                        if isinstance(module, nn.LayerNorm) or 'norm' in type(module).__name__.lower()}
    decay_names = set()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and not any(sub in name for sub in no_decay_substrings) and not any(
                name.startswith(prefix + '.') for prefix in layer_norm_names):
            decay_names.add(name)
    base_lr = cfg['train']['learning_rate']
    ord_lr = float(ord_cfg.get('head_lr', 5e-4))
    groups = []
    for lr_group, lr_val, pred in [
        ('base', base_lr, lambda n: not n.startswith('ordinal_head.')),
        ('ordinal_head', ord_lr, lambda n: n.startswith('ordinal_head.')),
    ]:
        dec = [p for n, p in model.named_parameters() if p.requires_grad and pred(n) and n in decay_names]
        nodec = [p for n, p in model.named_parameters() if p.requires_grad and pred(n) and n not in decay_names]
        if dec:
            groups.append({'params': dec, 'lr': lr_val, 'weight_decay': cfg['train']['weight_decay'], 'lr_group': lr_group})
        if nodec:
            groups.append({'params': nodec, 'lr': lr_val, 'weight_decay': 0., 'lr_group': lr_group})
    if cfg['quant_4bit']:
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit(groups, lr=base_lr, eps=1e-8, betas=(.9, .999))
    else:
        optimizer = torch.optim.AdamW(groups, lr=base_lr, eps=1e-8, betas=(.9, .999))
    scheduler = make_localization_scheduler(optimizer, cfg['scheduler'])
    scaler = make_scaler(dtype == torch.float16)
    start_epoch, step, best, history, epoch_logs = 0, 0, -1., [], []
    successful_updates, skipped_updates = 0, 0
    if job['resume']:
        previous = json.loads((Path(job['resume']) / 'checkpoint_metadata.json').read_text())
        if previous['training_key'] != cfg['training_key']:
            raise ValueError('Resume config/data/selection/span/source provenance differs from saved run.')
        state = torch.load(Path(job['resume']) / 'training_state.pt', map_location=device, weights_only=False)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        start_epoch, step, best = previous['epoch'], previous['global_step'], previous['best_validation_f1']
        successful_updates = previous['successful_optimizer_updates']
        skipped_updates = previous['scaler_skipped_updates']
        if previous['attempted_updates'] != step or successful_updates + skipped_updates != step:
            raise ValueError('Resume optimizer update counters are inconsistent.')
        if scheduler.last_epoch != successful_updates:
            raise ValueError('Resume scheduler position differs from successful optimizer updates.')
        history, epoch_logs = previous['validation_history'], previous['training_epochs']
        if not (output / 'adapter').exists():
            raise ValueError('Resume must retain the earlier best adapter in the same OUTPUT_DIR.')
        load_rank_rng(job['resume'], rank)
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel
        model = DistributedDataParallel(model, device_ids=[local_rank],
                                        broadcast_buffers=False, find_unused_parameters=False)
    optimizer_ids = {id(p) for group in optimizer.param_groups for p in group['params']}
    if optimizer_ids != {id(p) for p in parameters}:
        raise RuntimeError('Trainable head/LoRA parameters missing from optimizer or duplicated.')
    actual = {**cfg, 'compute_dtype': str(dtype), 'grad_scaler_enabled': scaler.is_enabled(),
              'localization_head_channels': int(head.output.out_features),
              'localization_calibrate_prior': True, 'localization_mass_weight': 0.25,
              'hardware': [{'rank': r, 'device': torch.cuda.get_device_name(r),
                            'capability': torch.cuda.get_device_capability(r)} for r in range(world)],
              'base_model_revision': getattr(lm.config, '_commit_hash', None),
              'tokenizer_actual': tokenizer_identity(tok), 'torch_version': torch.__version__,
              'auxiliary_parameters': sum(p.numel() for p in head.parameters()),
              'ordinal_parameters': sum(p.numel() for p in ordinal_head.parameters()) if ordinal_head is not None else 0,
              'trainable_parameters': sum(p.numel() for p in parameters)}
    if memory_smoke:
        run_memory_smoke(api, job, model, encoded, optimizer, scheduler, scaler, dtype, device,
                         actual, tok.pad_token_id)
        return
    if rank == 0:
        api['write_json'](output / 'provenance.json', actual)
    collator = LocalizationCollator(tok.pad_token_id)
    started = time.perf_counter()
    def on_log(record):
        with (output / f'events_rank{rank}.jsonl').open('a') as handle:
            handle.write(json.dumps(record) + '\n')
        if rank == 0:
            print(json.dumps(record), flush=True)
    swap_aug = bool(cfg.get('swap_augmentation', False)) and (encoded_swp is not None)
    label_smoothing = float(cfg.get('label_smoothing', 0.0))
    lora_soup_enabled = bool(cfg.get('lora_soup', False))
    total_epochs = cfg['train']['epochs']['rationale']
    soup_snapshots = []
    for epoch in range(start_epoch, total_epochs):
        def _mid_cb(core_m, gstep):
            soup_snapshots.append(snapshot_localization_weights(core_m))
            if rank == 0:
                print(f'SOUP SNAPSHOT captured at e{total_epochs - 0.5:.1f} (step={gstep})', flush=True)
        mid_cb = _mid_cb if (lora_soup_enabled and total_epochs >= 3 and epoch == total_epochs - 1) else None
        step, record, _ = train_localization_epoch(model, encoded, collator, optimizer, scheduler, scaler,
            epoch=epoch, seed=cfg['seed'], batch_size=cfg['train']['batch_size'],
            accumulation=cfg['train']['gradient_accumulation'], device=device, dtype=dtype,
            lambda_e=cfg['lambda_e'], lambda_loc=cfg['localization']['lambda_loc'],
            rho=cfg['localization']['rho'], global_step=step,
            log_every=cfg['train']['logging_steps'], on_log=on_log,
            split_tasks=(cfg.get('version') in ('3.5', '5.1', '6.2')),
            lambda_ord=float(ord_cfg.get('lambda_ord', 0.0)),
            ordinal_presence_weight=float(ord_cfg.get('presence_weight', 0.5)),
            label_smoothing=label_smoothing, encoded_swp=encoded_swp,
            swap_augmentation=swap_aug, midpoint_callback=mid_cb,
            bridge_scale=float((cfg.get('bridge') or {}).get('task_scale', 0.0)))
        epoch_logs.append(record)
        successful_updates += record['successful_optimizer_updates']
        skipped_updates += record['scaler_skipped_updates']
        if successful_updates + skipped_updates != step:
            raise RuntimeError('Attempted/successful/skipped optimizer counters disagree.')
        if scheduler.last_epoch != successful_updates:
            raise RuntimeError('Scheduler must advance only on successful optimizer updates.')
        if step != (epoch + 1) * cfg['budget']['optimizer_steps_per_epoch']:
            raise RuntimeError('Optimizer step budget mismatch.')
        on_log({'event': 'train_epoch', **record})
        if lora_soup_enabled and total_epochs >= 3 and epoch in (total_epochs - 2, total_epochs - 1):
            soup_snapshots.append(snapshot_localization_weights(model))
            if rank == 0:
                print(f'SOUP SNAPSHOT captured at e{epoch + 1}.0 (count={len(soup_snapshots)})', flush=True)
        validation = evaluate_localization_lm(api, lm, tok, api['prepared']['val'], 'val', epoch + 1, output)
        history.append(validation)
        score = float(validation['metrics']['f1_macro_class'])
        improved = score > best
        best = max(best, score)
        metadata = {**actual, 'training_key': cfg['training_key'], 'epoch': epoch + 1, 'global_step': step,
                    'attempted_updates': step, 'successful_optimizer_updates': successful_updates,
                    'scaler_skipped_updates': skipped_updates,
                    'best_validation_f1': best, 'validation_macro_class_f1': score,
                    'validation_history': history, 'training_epochs': epoch_logs,
                    'selection_manifest': job['selection_manifest'], 'span_manifest': job['span_metadata'],
                    'token_coverage': job['token_coverage'], 'gold_exposures_this_epoch': record['gold_exposures']}
        stamp = time.strftime('%y%m%d-%H%M%SZ', time.gmtime())
        checkpoint = Path(api['OUTPUT_DIR']) / 'checkpoints' / (
            f"{cfg['student_model'].split('/')[-1]}_sem_v{cfg['version'].replace('.', '')}_rat_e{epoch + 1}_{stamp}")
        # Synchronize the UTC timestamp/path selected by rank0 before writing RNG.
        if world > 1:
            shared = [str(checkpoint) if rank == 0 else None]
            torch.distributed.broadcast_object_list(shared, src=0)
            checkpoint = Path(shared[0])
        if rank == 0:
            save_localization_checkpoint(checkpoint, model, tok, metadata, optimizer, scheduler, scaler)
            if improved:
                save_localization_checkpoint(output / 'adapter', model, tok, metadata)
            api['write_json'](output / 'training_audit.json', {'preflight': job['token_coverage'], 'epochs': epoch_logs})
        if world > 1:
            torch.distributed.barrier()
        save_rank_rng(checkpoint, rank)
        if rank == 0:
            print('CHECKPOINT:', checkpoint, flush=True)
    soup_validation = None
    if lora_soup_enabled and len(soup_snapshots) >= 2:
        apply_localization_soup(model, soup_snapshots)
        soup_validation = evaluate_localization_lm(api, lm, tok, api['prepared']['val'], 'val', 'soup', output)
        history.append(soup_validation)
        soup_score = float(soup_validation['metrics']['f1_macro_class'])
        soup_improved = soup_score > best
        best = max(best, soup_score)
        soup_tag = f'soup_e{total_epochs - 1}0_e{total_epochs - 1}5_e{total_epochs}0'
        soup_meta = {**actual, 'training_key': cfg['training_key'], 'epoch': soup_tag, 'global_step': step,
                     'attempted_updates': step, 'successful_optimizer_updates': successful_updates,
                     'scaler_skipped_updates': skipped_updates,
                     'soup_checkpoints': [f'e{total_epochs - 1}.0', f'e{total_epochs - 1}.5', f'e{total_epochs}.0'][:len(soup_snapshots)],
                     'best_validation_f1': best, 'validation_macro_class_f1': soup_score,
                     'validation_history': history, 'training_epochs': epoch_logs,
                     'selection_manifest': job['selection_manifest'], 'span_manifest': job['span_metadata'],
                     'token_coverage': job['token_coverage']}
        stamp = time.strftime('%y%m%d-%H%M%SZ', time.gmtime())
        soup_ckpt = Path(api['OUTPUT_DIR']) / 'checkpoints' / (
            f"{cfg['student_model'].split('/')[-1]}_sem_v{cfg['version'].replace('.', '')}_rat_soup_{stamp}")
        if world > 1:
            shared = [str(soup_ckpt) if rank == 0 else None]
            torch.distributed.broadcast_object_list(shared, src=0)
            soup_ckpt = Path(shared[0])
        if rank == 0:
            save_localization_checkpoint(soup_ckpt, model, tok, soup_meta)
            if soup_improved:
                save_localization_checkpoint(output / 'adapter', model, tok, soup_meta)
            print('SOUP CHECKPOINT:', soup_ckpt, '| improved_best:', soup_improved, flush=True)
        if world > 1:
            torch.distributed.barrier()
        soup_snapshots.clear()
    if rank == 0:
        api['write_json'](completed_path, {**actual, 'training_key': cfg['training_key'],
            'actual_optimizer_steps': successful_updates,
            'attempted_updates': step, 'successful_optimizer_updates': successful_updates,
            'scaler_skipped_updates': skipped_updates,
            'best_validation_f1': best, 'validation_history': history,
            'soup_validation': soup_validation,
            'training_epochs': epoch_logs, 'training_seconds': time.perf_counter() - started,
            'token_coverage': job['token_coverage'], 'selected_pairs': job['token_coverage']['selected_pairs'],
            'status': 'complete'})
    if world > 1:
        torch.distributed.barrier()
    # Free training state before reloading the best adapter. Both GPUs evaluate
    # their test shards, using only reviews and the original LM generation path.
    del model, lm, head, ordinal_head, parameters, groups, optimizer, scheduler, scaler
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    evaluate_saved_best(api, job)


def saved_adapter_identity(path):
    path = Path(path)
    names = ('adapter_config.json', 'adapter_model.safetensors', 'adapter_model.bin', 'checkpoint_metadata.json')
    hashes = {name: file_hash(path / name) for name in names if (path / name).is_file()}
    if 'adapter_config.json' not in hashes or not any(n.startswith('adapter_model.') for n in hashes):
        raise ValueError('Best adapter is incomplete; cannot identify evaluation checkpoint.')
    return hashes


def evaluation_identity(api, job):
    ident = {'training_key': job['config']['training_key'],
             'adapter': saved_adapter_identity(Path(job['output_dir']) / 'adapter'),
             'test_rows_hash': content_hash(api['prepared']['test']),
             'generation_and_eval': api['EVAL'],
             'model_revision': job['config']['model_revision'],
             'tokenizer': job['config']['tokenizer'],
             'evaluator_source': job['config']['source_hashes']['metrics'],
             'generation_source': job['config']['source_hashes']['baseline_helpers'],
             'evaluation_runtime': job['config']['source_hashes']['localization']}
    if job['config'].get('version') in ('3.5', '5.1') and 'rag_v35_config' in api:
        ident['rag_eval'] = api['rag_v35_config'](api)
    return ident


def evaluate_saved_best(api, job):
    if not api['RUN_TEST']:
        return
    if job['config'].get('version') in ('3.5', '5.1') and job.get('rag_index_path') and 'prepare_rag_v35' in api:
        api['prepare_rag_v35'](index_path=job['rag_index_path'], load_teacher=False)
    output = Path(job['output_dir'])
    api['RESOLVED_MODEL_REVISION'] = job['config']['model_revision']
    identity = evaluation_identity(api, job)
    evaluation_key = content_hash(identity)
    existing = output / 'metrics.json'
    if existing.exists() and json.loads(existing.read_text()).get('evaluation_key') == evaluation_key:
        return
    lm, tok = api['load_student'](output / 'adapter', train=False)
    verify_loaded_identity(lm, tok, job['config'])
    result = evaluate_localization_lm(api, lm, tok, api['prepared']['test'], 'test', 'best', output)
    result['training_key'] = job['config']['training_key']
    result.update(evaluation_key=evaluation_key, evaluation_identity=identity)
    if int(os.environ.get('RANK', '0')) == 0:
        api['write_json'](output / 'metrics.json', result)
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    del lm, tok
    import gc
    gc.collect()
    torch.cuda.empty_cache()


def launch_localization(api):
    import subprocess
    import sys
    sources = api['WORKER_CELLS']
    roles = ('settings', 'prompts', 'setup', 'data', 'metrics', 'baseline_helpers', 'source_spans', 'localization')
    if 'rag_v35' in sources:
        roles = ('settings', 'prompts', 'setup', 'data', 'metrics', 'rag_v35', 'baseline_helpers', 'source_spans', 'localization')
    if not all(role in sources for role in roles):
        raise ValueError('Run all notebook cells from Settings to capture standalone DDP worker sources.')
    # Hash the ACTUAL captured cells, including edits made in Kaggle. Build-time
    # hashes alone cannot detect a user editing one alignment/head helper cell.
    api['LOCALIZATION_SOURCE_HASHES'] = {
        ('spans' if role == 'source_spans' else role): hashlib.sha256(sources[role].encode()).hexdigest()
        for role in roles if role != 'settings'}
    job = prepare_localization_run(api)
    if api['PREPARE_ONLY']:
        print('PREPARE_ONLY=True: source spans/token targets saved; no model training.')
        return job
    output = Path(job['output_dir'])
    script = output / 'localization_worker.py'
    script.write_text('\n\n'.join(sources[role] for role in roles) + '''
if __name__ == '__main__':
    import sys
    job = json.loads(Path(sys.argv[1]).read_text())
    try:
        run_localization_worker(globals(), job)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
''')
    env = os.environ.copy()
    for key in ('LOCAL_RANK', 'RANK', 'WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT'):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES=','.join(str(i) for i in range(api['NUM_GPUS'])),
               PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1')
    command = ([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                f'--nproc_per_node={api["NUM_GPUS"]}', str(script), str(output / 'job.json')]
               if api['NUM_GPUS'] > 1 else [sys.executable, str(script), str(output / 'job.json')])
    print('Launching:', ' '.join(command), flush=True)
    log_path = output / ('memory_smoke.log' if job.get('memory_smoke_only') else 'train.log')
    with log_path.open('a') as logfile:
        process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        for line in process.stdout:
            print(line, end='', flush=True)
            logfile.write(line)
            logfile.flush()
        code = process.wait()
    if code:
        raise RuntimeError(f'Localization worker failed (exit {code}); see {log_path}.')
    return job
