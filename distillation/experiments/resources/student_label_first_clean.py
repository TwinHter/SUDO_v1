"""V3.9: fixed pairs, restricted semantic decisions, tri-state K5, exact merged soup.

Embedded by build_label_first_clean.py / build_best_student.py. Older notebook runtimes are untouched.
Internal 1-token codes include a leading space: ' A'/' B'/' C'/' D' (1token) or
' First'/' Second'/' Same'/' Missing' (1token_semantic). Public artifacts always use
R1/R2/SAME/MISSING and the unchanged SUDO evaluator.
"""
from collections import Counter, defaultdict
from contextlib import nullcontext
import copy
import gc
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import time

import torch
from torch import nn
import torch.nn.functional as F

CLEAN_REVISION = 'v3_9_metric_decisions_v1'
SEMANTIC_LABELS = ('R1', 'R2', 'SAME', 'MISSING')
SEMANTIC_CANDIDATES = ('=R1', '=R2', '=SAME', '=MISSING')
CODE_VALUES = (' A', ' B', ' C', ' D')
SEMANTIC_1TOKEN_VALUES = (' First', ' Second', ' Same', ' Missing')
SWAP_CLASSES = (1, 0, 2, 3)
UNKNOWN = -1


def native_compute_dtype():
    # Never use the emulated BF16 capability check on Tesla T4.
    return torch.float16 if torch.cuda.is_available() else torch.float32


def clean_profile(row):
    return str(row.get('profileName') or row.get('reviewer') or f"__row_{row['id']}")


def infer_gold_k5_review_mentions(rows):
    """All min-error solutions count equally. Ambiguous groups are entirely UNKNOWN.

    No minimum-cardinality tie breaking; no inference from val/test labels.
    Groups too large for the bounded exhaustive search remain UNKNOWN as well.
    """
    groups = defaultdict(list)
    for row in rows:
        groups[clean_profile(row)].append(row)
    mentions, counts, audits = {}, Counter(), []
    errors = slots = 0
    for prof, group in sorted(groups.items()):
        reviews = sorted({str(r[f'reviewText_{s}']) for r in group for s in (1, 2)})
        index = {text: i for i, text in enumerate(reviews)}
        for aspect in ASPECT_ORDER:
            edges = [(index[str(r['reviewText_1'])], index[str(r['reviewText_2'])],
                      _is_pair_aspect_missing(r, aspect)) for r in group]
            best, winners, min_error = None, 0, None
            if len(reviews) <= 10 and edges:
                for absent_bits in range(1 << len(reviews)):
                    error = sum(bool((absent_bits >> i & 1) or (absent_bits >> j & 1)) != missing
                                for i, j, missing in edges)
                    if min_error is None or error < min_error:
                        min_error, winners, best = error, 1, absent_bits
                    elif error == min_error:
                        winners += 1
            ambiguous = winners != 1
            counts['unknown_groups' if ambiguous else 'identified_groups'] += 1
            if min_error is not None:
                errors += min_error
                slots += len(edges)
            for text, i in index.items():
                value = UNKNOWN if ambiguous else int(not (best >> i & 1))
                mentions[(prof, text, aspect)] = value
                counts[f'{aspect}:{value}'] += 1
            audits.append({'reviewer': prof, 'aspect': aspect, 'review_count': len(reviews),
                           'min_error': min_error, 'min_error_solutions': winners,
                           'status': 'UNKNOWN' if ambiguous else 'identified'})
    return mentions, {'policy': 'all_min_error_solutions_no_cardinality_tiebreak_v2',
                      'counts': dict(counts), 'fitted_pair_aspect_slots': slots,
                      'graph_fit_error_slots': errors, 'groups': audits}


def clean_gate_supervision(rows, supervision, selected_ids, mentions):
    """Gate only certain absence; mask false NONE only on certain presence.

    UNKNOWN is not truthy presence. No span replacement or false-NONE mask is
    applied to UNKNOWN. Persist only metadata; never rewrite input Teacher files.
    """
    selected = set(selected_ids)
    gated, masks, stats, decisions = copy.deepcopy(supervision), {}, Counter(), []
    for row in rows:
        pid = row['id']
        masks[pid] = []
        if pid not in gated:
            continue
        for aspect in ASPECT_ORDER:
            for side in (1, 2):
                mention = mentions.get((clean_profile(row), str(row[f'reviewText_{side}']), aspect), UNKNOWN)
                ev = gated[pid]['supervision'][aspect][f'review_{side}']
                is_none = str(ev).strip().upper() == 'NONE'
                action = 'preserve_unknown' if mention == UNKNOWN else 'preserve'
                if mention == 0 and not is_none:
                    gated[pid]['supervision'][aspect][f'review_{side}'] = 'NONE'
                    action = 'certain_absence_replace_with_NONE'
                elif mention == 1 and is_none:
                    masks[pid].append((aspect, side))
                    action = 'certain_presence_mask_false_NONE'
                if pid in selected:
                    stats[action] += 1
                    decisions.append({'pair_id': pid, 'aspect': aspect, 'side': side,
                                      'mention': mention, 'side_presence_bce_valid': mention != UNKNOWN,
                                      'action': action})
    return gated, masks, {'selected_side_actions': dict(stats), 'decisions': decisions}


def clean_token_contract(tok, label_encoding='1token'):
    if label_encoding == 'semantic_multitoken':
        # In Qwen3 BPE, '=R' and '=S' merge across '=' while '=MISSING' splits as '=' + 'MISS' + 'ING'.
        # Split strictly BEFORE '=' so prefix ends at aspect name and candidates include '='.
        seqs = [tok(cand, add_special_tokens=False)['input_ids'] for cand in SEMANTIC_CANDIDATES]
        if any(len(s) < 1 for s in seqs):
            raise ValueError(f'Empty tokenization for semantic candidates: {seqs}')
        for ai, aspect in enumerate(ASPECT_ORDER):
            prefix = ('' if ai == 0 else ' ') + aspect
            pids = tok(prefix, add_special_tokens=False)['input_ids']
            for cand, seq in zip(SEMANTIC_CANDIDATES, seqs):
                if tok(prefix + cand, add_special_tokens=False)['input_ids'] != pids + seq:
                    raise ValueError(f'Prefix/candidate token boundary changes: {prefix + cand!r}')
                if ai < 3:
                    tail = ' ' + ASPECT_ORDER[ai + 1]
                    if tok(cand + tail, add_special_tokens=False)['input_ids'] != seq + tok(tail, add_special_tokens=False)['input_ids']:
                        raise ValueError(f'Candidate/next-aspect boundary changes: {cand + tail!r}')
        return {'encoding': 'semantic_multitoken', 'semantic_order': list(SEMANTIC_LABELS),
                'code_texts': list(SEMANTIC_CANDIDATES), 'token_ids': None,
                'label_token_sequences': seqs, 'tokenizer_size': len(tok),
                'semantic_labels_are_not_assumed_single_token': True}
    if label_encoding not in ('1token', '1token_semantic'):
        raise ValueError(f'Unsupported label_encoding: {label_encoding!r}')
    values = CODE_VALUES if label_encoding == '1token' else SEMANTIC_1TOKEN_VALUES
    ids = []
    for code in values:
        value = tok(code, add_special_tokens=False)['input_ids']
        if len(value) != 1 or tok.decode(value) != code:
            raise ValueError(f'Internal code must be one exact token: {code!r}: {value}')
        ids.append(value[0])
    if len(set(ids)) != 4:
        raise ValueError('Internal code token IDs must be distinct.')
    # Cached inference concatenates a predicted code and a fixed next prefix.
    # Validate every transition, not just the one Gold path in a given target.
    nl_ids = tok('\n', add_special_tokens=False)['input_ids']
    ev_tail = '\n<EVIDENCE>\n'
    ev_ids = tok(ev_tail, add_special_tokens=False)['input_ids']
    for ai, aspect in enumerate(ASPECT_ORDER):
        prefix = ('' if ai == 0 else ' ') + aspect + '='
        pids = tok(prefix, add_special_tokens=False)['input_ids']
        for code, token in zip(values, ids):
            got = tok(prefix + code, add_special_tokens=False)['input_ids']
            if got != pids + [token]:
                raise ValueError(f'Prefix/code token boundary changes: {prefix + code!r}')
            if ai < 3:
                tail = ' ' + ASPECT_ORDER[ai + 1] + '='
                if tok(code + tail, add_special_tokens=False)['input_ids'] != [token] + tok(tail, add_special_tokens=False)['input_ids']:
                    raise ValueError('Code/next-aspect boundary changes under cached decoding.')
            else:
                if tok(code + '\n', add_special_tokens=False)['input_ids'] != [token] + nl_ids:
                    raise ValueError(f'Code/newline boundary changes: {code!r}')
                if tok(code + ev_tail, add_special_tokens=False)['input_ids'] != [token] + ev_ids:
                    raise ValueError(f'Code/<EVIDENCE> boundary changes: {code!r}')
    return {'encoding': label_encoding, 'semantic_order': list(SEMANTIC_LABELS), 'code_texts': list(values),
            'token_ids': ids, 'tokenizer_size': len(tok),
            'semantic_labels_are_not_assumed_single_token': True}


def clean_system(api):
    enc = api.get('LABEL_ENCODING', '1token')
    if enc == 'semantic_multitoken':
        return (api['STUDENT_CONTEXT'] +
                'Return the first line exactly as: appearance=R1 aroma=R2 palate=SAME taste=MISSING\n'
                'Choose the correct label (R1, R2, SAME, or MISSING) for each aspect. '
                'If evidence follows, write <EVIDENCE> on its own line, then four lines in aspect order, '
                'each formatted as aspect: Review 1: <source chunks or NONE> | Review 2: <source chunks or NONE>. '
                'Separate chunks with semicolons. Use source words and preserve meaning; '
                f'at most {api["MAX_EVIDENCE_WORDS"]} words per review/aspect.')
    if enc == '1token_semantic':
        aspect_defs = api.get('ASPECT_DEFINITIONS') or (
            'appearance: color, clarity, head/foam, lacing\n'
            'aroma: smell, nose, and aroma notes\n'
            'palate: mouthfeel, body, carbonation, smoothness, texture\n'
            'taste: flavor, sweetness, bitterness, aftertaste, finish'
        )
        return (
            'You are an expert beer-review analyst comparing two reviews written by the same person.\n'
            '### ASPECTS\n' + aspect_defs + '\n'
            '### LABELS\n'
            'First = Review 1 is better (preferred) for the aspect.\n'
            'Second = Review 2 is better (preferred) for the aspect.\n'
            'Same = both reviews contain evidence and are equal without clear preference.\n'
            'Missing = not mentioned in both reviews (at least one review lacks sufficient evidence).\n'
            '### RULES\n'
            'Use only explicit, aspect-specific evidence. If either review lacks sufficient aspect evidence, '
            'choose Missing. Do not infer details or use external beer knowledge.\n'
            'Return the first line exactly as: appearance= First aroma= Second palate= Same taste= Missing\n'
            'The words above illustrate the format; choose the correct label (First, Second, Same, or Missing) '
            'for each aspect. Include one space after each equals sign. If evidence follows, write <EVIDENCE> '
            'on its own line, then four lines in aspect order, each formatted as '
            'aspect: Review 1: <source chunks or NONE> | Review 2: <source chunks or NONE>. '
            'Separate chunks with semicolons. Use source words and preserve meaning; '
            f'at most {api["MAX_EVIDENCE_WORDS"]} words per review/aspect.'
        )
    return (api['STUDENT_CONTEXT'] +
            '### INTERNAL LABEL CODES\nA = R1; B = R2; C = SAME; D = MISSING.\n'
            'Return the first line exactly as: appearance= A aroma= B palate= C taste= D\n'
            'The letters above illustrate the format; choose the correct code for each aspect. '
            'Include one space after each equals sign. If evidence follows, write <EVIDENCE> '
            'on its own line, then four lines in aspect order, each formatted as '
            'aspect: Review 1: <source chunks or NONE> | Review 2: <source chunks or NONE>. '
            'Separate chunks with semicolons. Use source words and preserve meaning; '
            f'at most {api["MAX_EVIDENCE_WORDS"]} words per review/aspect.')


def clean_prompt(api, tok, row):
    # Neither query Gold nor Teacher evidence appears in this input.
    enc = api.get('LABEL_ENCODING', '1token')
    suffix = ('\n\nReturn appearance, aroma, palate, and taste labels first.'
              if enc in ('semantic_multitoken', '1token_semantic')
              else '\n\nReturn appearance, aroma, palate, and taste codes first.')
    if 'qwen' in str(api.get('STUDENT_MODEL', '')).lower():
        return api['chat_prompt'](tok, clean_system(api), row['input'] + suffix)
    return tok.apply_chat_template(
        api['messages'](clean_system(api), row['input'] + suffix),
        tokenize=False,
        add_generation_prompt=True,
        date_string='26 Jul 2024',
    )


def clean_swap(row, supervision=None):
    result = dict(row)
    result['reviewText_1'], result['reviewText_2'] = row['reviewText_2'], row['reviewText_1']
    result['input'] = (f'Review 1:\n{result["reviewText_1"]}\n\n'
                       f'Review 2:\n{result["reviewText_2"]}')
    flip = dict(zip(SEMANTIC_LABELS, ('R2', 'R1', 'SAME', 'MISSING')))
    if 'gold' in row:
        result['gold'] = ' '.join(f'{a}={flip[v]}' for a, v in (part.split('=') for part in row['gold'].split()))
    sup = copy.deepcopy(supervision)
    if sup is not None:
        for a in ASPECT_ORDER:
            item = sup['supervision'][a]
            item['review_1'], item['review_2'] = item['review_2'], item['review_1']
    return result, sup


def _normalize_localization_cfg(api):
    raw = api.get('LOCALIZATION') or {'lambda_loc': 0.0}
    if not isinstance(raw, dict):
        raise ValueError(f'LOCALIZATION must be a dict, got {type(raw).__name__}.')
    lam = float(raw.get('lambda_loc', 0.0))
    if not math.isfinite(lam) or lam < 0.0:
        raise ValueError(f'LOCALIZATION.lambda_loc must be finite and >= 0, got {lam!r}.')
    if lam == 0.0:
        return {'lambda_loc': 0.0}
    dim = int(raw.get('dim', 128))
    head_lr = float(raw.get('head_lr', 5e-4))
    rho = float(raw.get('rho', 0.1))
    mass_weight = float(raw.get('mass_weight', 0.25))
    calibrate_prior = bool(raw.get('calibrate_prior', True))
    drop_trailing = bool(raw.get('drop_trailing_text', float(api.get('EVIDENCE_LOSS_WEIGHT', 0.0)) == 0.0))
    aspect_weights = raw.get('aspect_weights', None)
    if dim < 8 or not math.isfinite(head_lr) or head_lr <= 0.0:
        raise ValueError(f'Invalid LOCALIZATION dim={dim} or head_lr={head_lr}.')
    if not math.isfinite(rho) or not (0.0 < rho < 1.0) or not math.isfinite(mass_weight) or mass_weight < 0.0:
        raise ValueError(f'Invalid LOCALIZATION rho={rho} or mass_weight={mass_weight}.')
    if aspect_weights is not None:
        if not isinstance(aspect_weights, dict) or set(aspect_weights) != set(ASPECT_ORDER):
            raise ValueError(f'LOCALIZATION.aspect_weights must map all four aspects, got {aspect_weights!r}.')
        aspect_weights = {a: float(aspect_weights[a]) for a in ASPECT_ORDER}
        if any((not math.isfinite(v) or v <= 0.0) for v in aspect_weights.values()):
            raise ValueError(f'LOCALIZATION.aspect_weights values must be finite and > 0: {aspect_weights!r}.')
    return {
        'lambda_loc': lam,
        'dim': dim,
        'head_lr': head_lr,
        'rho': rho,
        'mass_weight': mass_weight,
        'calibrate_prior': calibrate_prior,
        'drop_trailing_text': drop_trailing,
        'aspect_weights': aspect_weights,
    }


def _extract_review_loc_targets(prompt, row, offsets, ids, boundary, input_tokens, candidate, tok, prealigned=None):
    source1, source2 = str(row['reviewText_1']), str(row['reviewText_2'])
    pair_text = f'Review 1:\n{source1}\n\nReview 2:\n{source2}'
    if row['input'] != pair_text:
        raise ValueError('Localization requires original, unshortened review text.')
    pair_start = prompt.rfind(pair_text, 0, boundary)
    if pair_start < 0:
        raise ValueError(f'Pair {row["id"]}: cannot locate review pair inside rendered prompt.')
    start1 = pair_start + len('Review 1:\n')
    end1 = start1 + len(source1)
    start2 = end1 + len('\n\nReview 2:\n')
    end2 = start2 + len(source2)
    regions = [(start1, end1), (start2, end2)]
    if prompt[start1:end1] != source1 or prompt[start2:end2] != source2 or end2 > boundary:
        raise ValueError(f'Pair {row["id"]}: rendered review offsets do not match source reviews.')
    specials = set(getattr(tok, 'all_special_ids', ()) or ())
    sides = [0] * input_tokens
    for idx in range(input_tokens):
        s, e = offsets[idx]
        if e <= s or ids[idx] in specials:
            continue
        for side, (left, right) in enumerate(regions, 1):
            a, b = max(s, left), min(e, right)
            if a >= b:
                continue
            if prompt[s:a].strip() or prompt[b:e].strip():
                continue
            sides[idx] = side
    pos_indices = [[] for _ in range(4)]
    valid = [[False] * 4 for _ in range(2)]
    ignore_reasons = Counter()
    if candidate is None:
        return sides, pos_indices, valid, ignore_reasons
    for side, (left, right) in enumerate(regions, 1):
        source_text = source1 if side == 1 else source2
        for ai, aspect in enumerate(ASPECT_ORDER):
            if prealigned is not None:
                aligned = prealigned[aspect][f'review_{side}']
            else:
                ev_text = candidate['supervision'][aspect][f'review_{side}']
                aligned = align_side(source_text, ev_text)
            if aligned['alignment_status'] != 'valid':
                ignore_reasons[f'{aspect}:{aligned["alignment_status"]}'] += 1
                continue
            spans = [(left + sp['start'], left + sp['end']) for sp in aligned['merged_spans']]
            positive, covered, problem = [], set(), None
            for idx in range(input_tokens):
                if sides[idx] != side:
                    continue
                s, e = offsets[idx]
                wanted = {j for a, b in spans for j in range(max(s, a), min(e, b))}
                if not wanted:
                    continue
                extra = [prompt[j] for j in range(max(s, left), min(e, right))
                         if j not in wanted and not prompt[j].isspace()]
                if any(ch.isalnum() for ch in extra):
                    problem = 'token_crosses_evidence_word_boundary'
                    break
                positive.append(idx)
                covered.update(wanted)
            required = {j for a, b in spans for j in range(a, b) if not prompt[j].isspace()}
            if problem or not positive or not required.issubset(covered):
                ignore_reasons[f'{aspect}:{problem or "span_not_fully_covered"}'] += 1
                continue
            valid[side - 1][ai] = True
            pos_indices[ai].extend(positive)
    return sides, pos_indices, valid, ignore_reasons


def clean_encode(api, tok, row, candidate, false_none, contract, loc_cfg=None, prealigned=None):
    gold = dict(part.split('=') for part in row['gold'].split())
    cls = [SEMANTIC_LABELS.index(gold[a]) for a in ASPECT_ORDER]
    label_enc = contract.get('encoding', '1token')
    is_multi = label_enc == 'semantic_multitoken'
    values = SEMANTIC_LABELS if is_multi else (SEMANTIC_1TOKEN_VALUES if label_enc == '1token_semantic' else CODE_VALUES)
    target = ' '.join(f'{a}={values[c]}' for a, c in zip(ASPECT_ORDER, cls))
    evidence_loss_mode = str(api.get('EVIDENCE_LOSS_MODE', 'aspect_weighted_mean'))
    if evidence_loss_mode not in ('aspect_weighted_mean', 'content_token_mean'):
        raise ValueError(f'Unsupported EVIDENCE_LOSS_MODE: {evidence_loss_mode!r}')
    use_loc = bool(loc_cfg and loc_cfg.get('lambda_loc', 0.0) > 0.0)
    attach_text = (candidate is not None) and (not (use_loc and loc_cfg.get('drop_trailing_text', False)))
    evidence_ranges, content_ranges, false_ranges = [], [], []
    if attach_text:
        target += '\n<EVIDENCE>\n'
        for ai, aspect in enumerate(ASPECT_ORDER):
            ev = candidate['supervision'][aspect]
            line = f'{aspect}: Review 1: {ev["review_1"]} | Review 2: {ev["review_2"]}'
            start = len(target)
            # A source-final punctuation token can include the trailing newline
            # in Qwen BPE. Own that newline with its aspect line rather than
            # rejecting an otherwise valid target or guessing another aspect.
            evidence_ranges.append((start, start + len(line) + int(ai < 3), ai))
            m = re.fullmatch(re.escape(aspect) + r': Review 1: (.*?) \| Review 2: (.*)', line)
            if m is None:
                raise ValueError(f'Malformed evidence line for {aspect}: {line!r}')
            for side in (1, 2):
                content_ranges.append((start + m.start(side), start + m.end(side), ai))
                if (aspect, side) in false_none:
                    if m.group(side).strip().upper() != 'NONE':
                        raise ValueError('A false-NONE mask may only mask the literal NONE value.')
                    false_ranges.append((start + m.start(side), start + m.end(side)))
            target += line + ('\n' if ai < 3 else '')
    prompt = clean_prompt(api, tok, row)
    full = prompt + target + tok.eos_token
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    offsets, ids, boundary = enc['offset_mapping'], enc['input_ids'], len(prompt)
    if any(s < boundary < e for s, e in offsets):
        raise ValueError('A tokenizer token crosses the prompt/target boundary.')
    response = [i for i, (s, e) in enumerate(offsets) if e > s and s >= boundary]
    if not response or response[0] == 0:
        raise ValueError('No aligned response tokens.')
    if ids[:response[0]] != tok(prompt, add_special_tokens=False)['input_ids']:
        raise ValueError('Full target changed its prompt prefix tokenization.')
    if response[0] > api['TRAIN']['max_input_tokens'] or len(ids) > api['TRAIN']['max_train_tokens']:
        raise ValueError(f'Pair {row["id"]}: no truncation; input={response[0]}, total={len(ids)}.')
    # Teacher-forced boilerplate and class decisions must concatenate to the same
    # token stream as training, including the first aspect prefix.
    first_prefix = 'appearance' if is_multi else 'appearance='
    if tok(prompt + first_prefix, add_special_tokens=False)['input_ids'] != (
            ids[:response[0]] + tok(first_prefix, add_special_tokens=False)['input_ids']):
        raise ValueError('Cached decoding prefix does not match full training prefix.')
    first = target.split('\n', 1)[0]
    pat = (r'(appearance|aroma|palate|taste)(=R1|=R2|=SAME|=MISSING)' if is_multi
           else (r'(appearance|aroma|palate|taste)=( First| Second| Same| Missing)' if label_enc == '1token_semantic'
                 else r'(appearance|aroma|palate|taste)=( [ABCD])'))
    matches = list(re.finditer(pat, first))
    if [m.group(1) for m in matches] != list(ASPECT_ORDER):
        raise ValueError('Expected exactly four ordered label-value spans.')
    label_tokens = []
    aspect_token_lists = []
    for ai, m in enumerate(matches):
        span = (boundary + m.start(2), boundary + m.end(2))
        hit = [i for i, (s, e) in enumerate(offsets) if s < span[1] and e > span[0]]
        if is_multi:
            expected_seq = contract['label_token_sequences'][cls[ai]]
            if [ids[i] for i in hit] != expected_seq:
                raise ValueError(f'Pair {row["id"]}, {ASPECT_ORDER[ai]}: semantic candidate token mismatch.')
            label_tokens.extend(hit)
            aspect_token_lists.append(list(hit))
        else:
            if len(hit) != 1 or tuple(offsets[hit[0]]) != span or ids[hit[0]] != contract['token_ids'][cls[ai]]:
                raise ValueError(f'Pair {row["id"]}, {ASPECT_ORDER[ai]}: not an exact one-token code span.')
            label_tokens.append(hit[0])
            aspect_token_lists.append([hit[0]])
    label_token_set = set(label_tokens)
    groups, kept = [], []
    for i in response:
        s, e = offsets[i]
        if any(s < boundary + q and e > boundary + p for p, q in false_ranges):
            continue
        if i in label_token_set:
            group = -2  # decision token(s)
        else:
            overlaps = [(p, q, a) for p, q, a in evidence_ranges if s < boundary + q and e > boundary + p]
            if overlaps and not any(boundary + p <= s < e <= boundary + q for p, q, _ in overlaps):
                raise ValueError('Evidence token crosses aspect-line boundary.')
            if evidence_loss_mode == 'content_token_mean':
                content_hits = [(p, q, a) for p, q, a in content_ranges if s < boundary + q and e > boundary + p]
                group = content_hits[0][2] if content_hits else -1  # boilerplate, marker, EOS
            else:
                group = overlaps[0][2] if overlaps else -1  # format, marker, EOS
        groups.append(group)
        kept.append(i)
    if attach_text and evidence_loss_mode == 'content_token_mean' and not any(g >= 0 for g in groups):
        raise ValueError(f'Pair {row["id"]}: content_token_mean found zero evidence content tokens.')
    lookup = {token: j for j, token in enumerate(kept)}
    encoded_item = {'pair_id': row['id'], 'input_ids': ids, 'response_positions': kept,
                    'groups': groups, 'decision_indices': [lookup[i] for i in label_tokens],
                    'aspect_decision_spans': [[lookup[i] for i in span] for span in aspect_token_lists],
                    'gold_classes': cls, 'selected': candidate is not None,
                    'input_tokens': response[0], 'masked_false_NONE_tokens': len(response) - len(kept),
                    'decoded_decisions': [tok.decode([ids[i]]) for i in label_tokens]}
    if use_loc:
        sides, pos_indices, valid, _ = _extract_review_loc_targets(
            prompt, row, offsets, ids, boundary, response[0], candidate, tok, prealigned=prealigned)
        encoded_item['review_side_ids'] = sides
        encoded_item['loc_pos_indices'] = pos_indices
        encoded_item['loc_valid'] = valid
    return encoded_item


def metric_decision_loss(z, gold, cfg):
    """Vector of four-class-slot losses, all reductions/numerics in FP32.

    Active BCE logit is logsumexp(active) - z_MISSING. The pos_weight below 1
    changes active vs missing costs; this is not an exact differentiable F1.
    """
    z = z.float()
    active = gold.ne(3)
    presence_logit = torch.logsumexp(z[:, :3], dim=-1) - z[:, 3]
    presence = F.binary_cross_entropy_with_logits(
        presence_logit, active.float(), reduction='none',
        pos_weight=z.new_tensor(float(cfg['presence_pos_weight'])))
    presence_weight = float(cfg.get('presence_weight', 1.0))
    targets = z.new_tensor(cfg['active_targets'])
    safe_gold = gold.clamp_max(2)
    ordinal = -(targets[safe_gold] * F.log_softmax(z[:, :3], dim=-1)).sum(-1)
    tau = float(cfg['same_tau'])
    conf = torch.logsumexp(torch.stack((torch.zeros_like(z[:, 0]),
                                      (z[:, 0] - z[:, 2]) / tau,
                                      (z[:, 1] - z[:, 2]) / tau), -1), -1)
    return presence_weight * presence + ordinal * active + float(cfg['same_margin_weight']) * conf * gold.eq(2)


class CleanAspectSpanHead(nn.Module):
    """Training-only 4-channel token span localization probe on review hidden states."""

    def __init__(self, hidden_size, projection_dim=128):
        super().__init__()
        self.token_projection = nn.Linear(hidden_size, projection_dim, bias=True)
        self.context_projection = nn.Linear(hidden_size, projection_dim, bias=False)
        self.aspect_embedding = nn.Parameter(torch.empty(4, projection_dim))
        self.output = nn.Linear(projection_dim, 4, bias=False)
        self.aspect_bias = nn.Parameter(torch.zeros(4))
        nn.init.normal_(self.aspect_embedding, std=0.02)

    def forward(self, rev_hidden, context_vec):
        token = self.token_projection(rev_hidden)
        pair = self.context_projection(context_vec).unsqueeze(0)
        return torch.stack([
            F.linear(F.gelu(token + pair + self.aspect_embedding[a]),
                     self.output.weight[a:a + 1]).squeeze(-1) + self.aspect_bias[a]
            for a in range(4)
        ], dim=-1)


def clean_localization_loss(loc_logits, item, loc_cfg):
    """FP32 4-channel PU prior-calibrated BCE (p + rho*u) + within-review softmax mass loss."""
    logits = loc_logits.float()
    zero = logits.sum() * 0.0  # Graph-connected zero for DDP find_unused_parameters=False.
    empty_diag = (0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    if not item.get('selected'):
        return zero, empty_diag
    device = logits.device
    sides = torch.tensor(item['review_side_ids'], device=device, dtype=torch.long)
    targets = torch.zeros_like(logits)
    for ai, idxs in enumerate(item['loc_pos_indices']):
        if idxs:
            targets[torch.tensor(idxs, device=device, dtype=torch.long), ai] = 1.0
    valid = item['loc_valid']
    rho = float(loc_cfg['rho'])
    mass_weight = float(loc_cfg['mass_weight'])
    prior_offset = -math.log(rho) if (loc_cfg.get('calibrate_prior', True) and 0.0 < rho < 1.0) else 0.0
    shifted = logits + prior_offset
    aspect_weights = loc_cfg.get('aspect_weights')
    loss_sum = zero
    weight_sum = 0.0
    valid_groups = 0
    pos_bce_sum = 0.0
    bg_bce_sum = 0.0
    mass_sum = 0.0
    pos_score_sum = 0.0
    bg_score_sum = 0.0
    r10_hits = 0.0
    r10_pos = 0.0
    for side in (1, 2):
        review = sides.eq(side)
        rev_count = int(review.sum().item())
        if rev_count == 0:
            continue
        for ai in range(4):
            if not valid[side - 1][ai]:
                continue
            pos = review & targets[:, ai].eq(1.0)
            bg = review & targets[:, ai].eq(0.0)
            pn = int(pos.sum().item())
            if pn == 0:
                continue
            bn = int(bg.sum().item())
            has_bg = bn > 0
            if has_bg:
                pos_ce = F.softplus(-shifted[pos, ai]).mean()
                bg_ce = F.softplus(shifted[bg, ai]).mean()
                if mass_weight > 0.0:
                    mass = logits[review, ai].logsumexp(0) - logits[pos, ai].logsumexp(0)
                else:
                    mass = zero
            else:
                pos_ce = F.softplus(-logits[pos, ai]).mean()
                bg_ce = zero
                mass = zero
            w_a = float(aspect_weights[ASPECT_ORDER[ai]]) if aspect_weights else 1.0
            # Match V3.3 PU weak-background weighting: pos_ce + rho * bg_ce + mass_weight * mass
            loss_sum = loss_sum + w_a * (pos_ce + rho * bg_ce + mass_weight * mass)
            weight_sum += w_a
            valid_groups += 1
            with torch.no_grad():
                pos_bce_sum += float(pos_ce.item())
                bg_bce_sum += float(bg_ce.item())
                mass_sum += float(mass.item())
                probs = logits[:, ai].sigmoid()
                pos_score_sum += float(probs[pos].mean().item())
                bg_score_sum += float(probs[bg].mean().item()) if has_bg else 0.0
                k = max(1, math.ceil(0.10 * rev_count))
                rev_scores = logits[review, ai]
                rev_pos = targets[review, ai].eq(1.0)
                topk_idx = torch.topk(rev_scores, k=min(k, rev_count)).indices
                r10_hits += float(rev_pos[topk_idx].sum().item())
                r10_pos += float(pn)
    loc_loss = (loss_sum / weight_sum) if weight_sum > 0.0 else zero
    guided = 1.0 if valid_groups > 0 else 0.0
    vg_denom = float(max(valid_groups, 1))
    diag = (
        valid_groups,
        guided,
        pos_bce_sum / vg_denom if valid_groups > 0 else 0.0,
        bg_bce_sum / vg_denom if valid_groups > 0 else 0.0,
        mass_sum / vg_denom if valid_groups > 0 else 0.0,
        pos_score_sum / vg_denom if valid_groups > 0 else 0.0,
        bg_score_sum / vg_denom if valid_groups > 0 else 0.0,
        r10_hits,
        r10_pos,
    )
    return loc_loss, diag


class CleanDecisionModel(nn.Module):
    def __init__(self, lm, cfg):
        super().__init__()
        self.lm = lm
        self.cfg = cfg
        loc_cfg = cfg.get('localization') or {'lambda_loc': 0.0}
        self.loc_cfg = loc_cfg
        self.loc_head = None
        if float(loc_cfg.get('lambda_loc', 0.0)) > 0.0:
            hidden_size = getattr(lm.config, 'hidden_size', None)
            if not isinstance(hidden_size, int) or hidden_size <= 0:
                raise TypeError(f'Cannot determine LM hidden_size for localization head: {hidden_size!r}')
            base = lm.get_base_model() if hasattr(lm, 'get_base_model') else lm
            decoder = base.get_decoder() if hasattr(base, 'get_decoder') else getattr(
                base, 'model', getattr(base, 'transformer', None))
            if decoder is None:
                raise TypeError('Cannot identify final decoder module for localization hook.')
            # Avoid registering a second module reference in state_dict / DDP.
            object.__setattr__(self, '_decoder_for_hook', decoder)
            device = next(lm.parameters()).device
            torch.manual_seed(int(cfg['seed']))
            self.loc_head = CleanAspectSpanHead(hidden_size, projection_dim=int(loc_cfg['dim'])).to(
                device=device, dtype=torch.float32)

    def forward(self, item):
        device = next(self.lm.parameters()).device
        ids = torch.tensor([item['input_ids']], device=device)
        positions = torch.tensor(item['response_positions'], device=device)
        # Qwen3 4.56.2 supports logits_to_keep tensor indices. Project only
        # response prediction states, never all 2,560 input vocabulary logits.
        captured = []
        handle = None
        if self.loc_head is not None:
            def _retain_final(_module, _args, output):
                captured.append(output.last_hidden_state if hasattr(output, 'last_hidden_state') else output[0])
            handle = self._decoder_for_hook.register_forward_hook(_retain_final)
        try:
            logits = self.lm(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                             logits_to_keep=positions - 1, return_dict=True).logits[0]
        finally:
            if handle is not None:
                handle.remove()
        groups = torch.tensor(item['groups'], device=device)
        targets = ids[0, positions]
        zero = logits[0, 0].float() * 0.0
        loss_mode = self.cfg.get('decision_loss_mode', '4logit')
        if loss_mode == 'vocab_ce':
            # Exact per-aspect joint NLL: mean_{a=1..4} [-log P(label_a | x)].
            # Matches 1-token vocab_ce scale (4 aspects) without multi-token dilution or class-length skew.
            spans = item.get('aspect_decision_spans')
            if spans:
                per_tok = F.cross_entropy(logits.float(), targets, reduction='none', label_smoothing=0.0)
                aspect_nlls = [per_tok.index_select(0, torch.tensor(sp, device=device)).sum() for sp in spans]
                decision = torch.stack(aspect_nlls).mean()
            else:
                decision_mask = groups.eq(-2)
                decision = (F.cross_entropy(logits[decision_mask].float(), targets[decision_mask], label_smoothing=0.0)
                            if decision_mask.any() else zero)
        else:
            decision_indices = torch.tensor(item['decision_indices'], device=device)
            label_ids = torch.tensor(self.cfg['token_contract']['token_ids'], device=device)
            sub = logits.index_select(0, decision_indices).index_select(1, label_ids).float()
            gold = torch.tensor(item['gold_classes'], device=device)
            if loss_mode == '4logit_flat':
                decision = F.cross_entropy(sub, gold, label_smoothing=0.0)
            else:
                decision = metric_decision_loss(sub, gold, self.cfg['decision_loss']).mean()
        format_mask = groups.eq(-1)
        format_ce = (F.cross_entropy(logits[format_mask].float(), targets[format_mask], label_smoothing=0.0)
                     if format_mask.any() else zero)
        if self.cfg.get('evidence_loss_mode', 'aspect_weighted_mean') == 'content_token_mean':
            ev_mask = groups.ge(0)
            evidence = (F.cross_entropy(logits[ev_mask].float(), targets[ev_mask], label_smoothing=0.0)
                        if ev_mask.any() else zero)
        else:
            ev = []
            for ai, aspect in enumerate(ASPECT_ORDER):
                mask = groups.eq(ai)
                ce = (F.cross_entropy(logits[mask].float(), targets[mask], label_smoothing=0.0)
                      if mask.any() else zero)
                ev.append(ce * float(self.cfg['aspect_aux_weights'][aspect]))
            evidence = torch.stack(ev).mean()
        loc_loss = zero
        loc_diag = (0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        if self.loc_head is not None:
            if len(captured) != 1:
                raise RuntimeError(f'Expected 1 final decoder state from hook, got {len(captured)}.')
            in_len = int(item['input_tokens'])
            hidden = captured[0][0]
            with torch.amp.autocast('cuda', enabled=False):
                loc_logits = self.loc_head(hidden[:in_len].float(), hidden[in_len - 1].float())
                loc_loss, loc_diag = clean_localization_loss(loc_logits, item, self.loc_cfg)
        lam_loc = float(self.loc_cfg.get('lambda_loc', 0.0))
        loss = (self.cfg['label_decision_weight'] * decision +
                self.cfg['format_token_weight'] * format_ce +
                self.cfg['evidence_loss_weight'] * evidence +
                lam_loc * loc_loss)
        values = torch.stack([
            loss.detach(), decision.detach(), format_ce.detach(), evidence.detach(),
            loc_loss.detach(),
            *[loss.new_tensor(float(v)) for v in loc_diag],
        ])
        return loss, values


def clean_dist():
    active = torch.distributed.is_initialized()
    return (torch.distributed.get_rank(), torch.distributed.get_world_size()) if active else (0, 1)


def clean_rank0_action(fn):
    """Broadcast success OR error before peers enter the next collective."""
    rank, world = clean_dist()
    result = [None]
    if rank == 0:
        try:
            result[0] = {'value': fn(), 'error': None}
        except Exception as exc:
            result[0] = {'value': None, 'error': f'{type(exc).__name__}: {exc}'}
    if world > 1:
        torch.distributed.broadcast_object_list(result, src=0)
    if result[0]['error']:
        raise RuntimeError(result[0]['error'])
    return result[0]['value']


def clean_write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def clean_select_balanced_evidence(rows, supervision, quota, seed, max_gap=0.05, allow_smaller_quota=False):
    """Dynamic High-priority balanced evidence selector (zero hardcoded pair IDs).

    Solves a deterministic MILP over valid Teacher candidates so High-priority pairs
    are selected first while matching the 4-aspect x 4-label Gold marginals within
    `max_gap`. No val/test data is ever touched.
    """
    import numpy as np
    import scipy
    from scipy.optimize import Bounds, LinearConstraint, milp

    aspects = ('appearance', 'aroma', 'palate', 'taste')
    labels = ('R1', 'R2', 'SAME', 'MISSING')
    if not 0 <= max_gap <= 1 or type(quota) is not int or quota < 0:
        raise ValueError(f'Invalid EVIDENCE_BALANCE max_gap={max_gap!r} or EVIDENCE_PAIRS={quota!r}.')
    by_id = {r['id']: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError('Duplicate train pair IDs.')
    candidates = {pid: item for pid, item in supervision.items() if pid in by_id}
    ids = sorted(candidates)
    if any(candidates[i].get('priority') not in {'high', 'low'} for i in ids):
        raise ValueError('Unknown Teacher priority (expected "high" or "low").')
    n = len(rows)
    if quota == 0:
        avail_high = sum(1 for i in ids if candidates[i]['priority'] == 'high')
        avail_low = sum(1 for i in ids if candidates[i]['priority'] == 'low')
        audit = {'policy': 'dynamic_balanced_high_preference_v1', 'seed': seed,
                 'scipy_version': scipy.__version__, 'requested_quota': 0,
                 'available_candidates': len(ids), 'available_high': avail_high, 'available_low': avail_low,
                 'selected_quota': 0, 'selected_high_unique': 0, 'selected_low_unique': 0,
                 'quota_reduced': False, 'max_gap_allowed': max_gap,
                 'max_gap_before': None, 'max_gap_after': None,
                 'status': 'zero_quota', 'selected_ids_sha256': content_hash([])}
        return [], [], audit
    if not allow_smaller_quota and quota > min(n, len(ids)):
        raise ValueError(f'Requested EVIDENCE_PAIRS={quota} exceeds available valid Teacher pairs '
                         f'({min(n, len(ids))}); reduce EVIDENCE_PAIRS or set allow_smaller_quota=True.')
    gold = {i: dict(part.split('=', 1) for part in r['gold'].split()) for i, r in by_id.items()}
    if any(set(gold[i]) != set(aspects) or any(v not in labels for v in gold[i].values()) for i in gold):
        raise ValueError('Expected four semantic Gold labels (R1/R2/SAME/MISSING).')
    cells = [(a, label) for a in aspects for label in labels]
    totals = np.array([sum(gold[i][a] == label for i in by_id) for a, label in cells])
    matrix = np.array([[gold[i][a] == label for i in ids] for a, label in cells], dtype=float) if ids else np.zeros((16, 0), dtype=float)

    def distribution(chosen):
        chosen_set = set(chosen)
        result = []
        for (aspect, label), total in zip(cells, totals):
            count = sum(gold[i][aspect] == label for i in chosen_set)
            with_rate = count / len(chosen_set) if chosen_set else None
            without_rate = (int(total) - count) / (n - len(chosen_set)) if n > len(chosen_set) else None
            result.append({'aspect': aspect, 'label': label, 'all_count': int(total),
                           'with_evidence_count': count, 'without_evidence_count': int(total) - count,
                           'with_evidence_fraction': with_rate, 'without_evidence_fraction': without_rate,
                           'absolute_gap': abs(with_rate - without_rate)
                           if with_rate is not None and without_rate is not None else None})
        return result

    rng_ref = random.Random(seed)
    high_pool = [i for i in ids if candidates[i]['priority'] == 'high']
    low_pool = [i for i in ids if candidates[i]['priority'] == 'low']
    rng_ref.shuffle(high_pool)
    rng_ref.shuffle(low_pool)
    requested = min(quota, n, len(ids))
    before = distribution((high_pool + low_pool)[:requested])
    if requested == n:
        selected = sorted(ids[:requested])
        status = 'all_pairs_selected'
        attempts = []
    else:
        rng = random.Random(seed)
        costs = np.array([(n + 1 if candidates[i]['priority'] == 'low' else 0) + rng.random() for i in ids])
        available = matrix.sum(axis=1)
        selected = None
        attempts = []
        k = requested
        while k > 0:
            center = totals * k / n
            slack = max_gap * k * (n - k) / n
            lower = np.maximum(0, np.ceil(center - slack - 1e-9))
            upper = np.minimum(available, np.floor(center + slack + 1e-9))
            impossible = bool(np.any(lower > upper) or np.any(lower > available))
            if impossible:
                attempts.append({'quota': k, 'status': 'marginal_capacity_infeasible'})
            else:
                constraint = LinearConstraint(np.vstack([np.ones(len(ids)), matrix]),
                                              np.r_[k, lower], np.r_[k, upper])
                result = milp(costs, integrality=np.ones(len(ids)), bounds=Bounds(0, 1),
                              constraints=constraint,
                              options={'presolve': True, 'mip_rel_gap': 0.0, 'node_limit': 2000})
                attempts.append({'quota': k, 'status': int(result.status), 'message': result.message})
                if result.x is not None and np.max(np.abs(result.x - np.rint(result.x))) < 1e-6:
                    chosen = [i for i, x in zip(ids, result.x) if x > 0.5]
                    measured = distribution(chosen)
                    if len(chosen) == k and max(r['absolute_gap'] for r in measured) <= max_gap + 1e-9:
                        selected = sorted(chosen)
                        status = 'optimal_quality_within_tolerance' if result.success else 'feasible_node_budget'
                        break
                elif result.status != 2:
                    raise ValueError('Balance solver found no feasible incumbent: ' + str(result.message))
            if not allow_smaller_quota:
                raise ValueError(f'Evidence quota {requested} cannot satisfy max_gap={max_gap}; '
                                 'adjust EVIDENCE_PAIRS/max_gap or set allow_smaller_quota=True.')
            k = k - 1 if impossible else max(0, math.floor(k * 0.95))
        if selected is None:
            raise ValueError('No nonempty balanced evidence subset found for the provided Teacher file.')

    after = distribution(selected)
    valid_gaps = [r['absolute_gap'] for r in after if r['absolute_gap'] is not None]
    if valid_gaps and max(valid_gaps) > max_gap + 1e-9:
        raise AssertionError('Selected evidence composition exceeds max_gap tolerance.')
    high_ids = sorted(i for i in selected if candidates[i]['priority'] == 'high')
    low_ids = sorted(i for i in selected if candidates[i]['priority'] == 'low')
    audit = {'policy': 'dynamic_balanced_high_preference_v1', 'seed': seed,
             'scipy_version': scipy.__version__, 'requested_quota': quota,
             'available_candidates': len(ids), 'available_high': len(high_pool), 'available_low': len(low_pool),
             'selected_quota': len(selected), 'selected_high_unique': len(high_ids), 'selected_low_unique': len(low_ids),
             'quota_reduced': len(selected) < min(quota, n), 'max_gap_allowed': max_gap,
             'max_gap_before': max((r['absolute_gap'] or 0) for r in before) if before else None,
             'max_gap_after': max(valid_gaps, default=None), 'status': status,
             'quality_preference': 'minimize_low_subject_to_balance',
             'attempt_count': len(attempts), 'before': before, 'after': after,
             'selected_ids_sha256': content_hash(selected)}
    return high_ids, low_ids, audit


def clean_prepare(api):
    """Definitions only: callable before any Qwen weights are loaded."""
    if str(api['STUDENT_VERSION']) != '3.9':
        raise ValueError('This runtime implements only V3.9.')
    if api['LABEL_SMOOTHING'] != 0.0:
        raise ValueError('V3.9 requires full-vocabulary LS=0.')
    loc_cfg = _normalize_localization_cfg(api)
    if loc_cfg['lambda_loc'] > 0.0 and loc_cfg.get('drop_trailing_text', False) and float(api.get('EVIDENCE_LOSS_WEIGHT', 0.0)) > 0.0:
        raise ValueError('LOCALIZATION.drop_trailing_text=True requires EVIDENCE_LOSS_WEIGHT == 0.0.')
    if api['NUM_GPUS'] not in (1, 2) or api['TRAIN']['batch_size'] < 1 or api['TRAIN']['gradient_accumulation'] < 1:
        raise ValueError('NUM_GPUS must be 1 or 2; batch_size and gradient_accumulation must be >= 1.')
    enable_k5 = bool(api.get('ENABLE_K5_GATING', True))
    enable_soup = bool(api.get('ENABLE_SOUP', True))
    enable_sym_tta = bool(api.get('ENABLE_SYM_TTA', True))
    enable_train_swap = bool(api.get('ENABLE_TRAIN_SWAP', True))
    label_encoding = str(api.get('LABEL_ENCODING', '1token'))
    if label_encoding not in ('1token', '1token_semantic', 'semantic_multitoken'):
        raise ValueError(f'Unsupported LABEL_ENCODING: {label_encoding!r}')
    decision_loss_mode = str(api.get('DECISION_LOSS_MODE', 'vocab_ce' if label_encoding == 'semantic_multitoken' else '4logit'))
    if decision_loss_mode not in ('4logit', '4logit_flat', 'vocab_ce'):
        raise ValueError(f'Unsupported DECISION_LOSS_MODE: {decision_loss_mode!r}')
    if label_encoding == 'semantic_multitoken' and decision_loss_mode != 'vocab_ce':
        raise ValueError('semantic_multitoken requires DECISION_LOSS_MODE="vocab_ce".')
    evidence_loss_mode = str(api.get('EVIDENCE_LOSS_MODE', 'aspect_weighted_mean'))
    if evidence_loss_mode not in ('aspect_weighted_mean', 'content_token_mean'):
        raise ValueError(f'Unsupported EVIDENCE_LOSS_MODE: {evidence_loss_mode!r}')
    selection_mode = str(api.get('EVIDENCE_SELECTION_MODE', 'frozen' if 'REFERENCE_SELECTION' in api else 'dynamic'))
    if selection_mode not in ('dynamic', 'frozen'):
        raise ValueError(f'Unsupported EVIDENCE_SELECTION_MODE: {selection_mode!r}')
    total_epochs = api['TRAIN']['epochs']['rationale']
    min_epochs = 2 if enable_soup else 1
    evidence_pairs = api['EVIDENCE_PAIRS']
    if not isinstance(total_epochs, int) or isinstance(total_epochs, bool) or total_epochs < min_epochs:
        raise ValueError(f'V3.9 requires integer epochs >= {min_epochs}.')
    if not isinstance(evidence_pairs, int) or isinstance(evidence_pairs, bool) or evidence_pairs < 0:
        raise ValueError(f'EVIDENCE_PAIRS must be a non-negative integer, got {evidence_pairs!r}.')
    if selection_mode == 'frozen' and evidence_pairs != 1660:
        raise ValueError('Frozen selection mode requires EVIDENCE_PAIRS == 1660 (use EVIDENCE_SELECTION_MODE="dynamic" for any K).')
    rev = api.get('MODEL_REVISION')
    if not rev or rev == 'main':
        from huggingface_hub import HfApi
        rev = HfApi().model_info(api['STUDENT_MODEL']).sha
        api['MODEL_REVISION'] = rev
        api['RESOLVED_MODEL_REVISION'] = rev
    if not re.fullmatch('[a-f0-9]{40}', str(api['MODEL_REVISION'])):
        raise ValueError('MODEL_REVISION must be a pinned 40-character Hub commit, or None/"main" to auto-resolve.')
    train, val, test = (api['prepared'][s] for s in ('train', 'val', 'test'))
    if selection_mode == 'frozen' and (len(train), len(val), len(test)) != (3320, 420, 410):
        raise ValueError('Frozen mode requires exactly 3320/420/410 pairs.')
    if not train or not val:
        raise ValueError('Prepared train and val splits must be non-empty.')
    # Prepared rows omit reviewer metadata in the original loader. Restore only
    # from the matching raw training row, never from another split or ID order.
    for row in train:
        raw = api['data']['train'][int(row['id'])]
        row['profileName'] = raw.get('profileName') or raw.get('reviewer')
        if enable_k5 and not row['profileName']:
            raise ValueError('Gold K5 requires train reviewer identity.')
    sel_seed = int(api.get('SELECTION_SEED', api['SEED']))
    selection_audit = None
    if selection_mode == 'frozen':
        teacher = Path(api['TEACHER_FULL_PATH'])
        actual_sha = file_hash(teacher)
        source_ref = api['REFERENCE_SELECTION']
        ref = source_ref.get('fixed_pair_budget', source_ref)
        allowed = {ref.get('teacher_sha256'), ref.get('base_teacher_sha256')}
        if actual_sha not in allowed:
            raise ValueError('Only the frozen GPT0611 raw or historical gated Teacher file is supported in frozen mode.')
        selected_high = sorted(ref['selected_high_ids'])
        selected_low = []
        selected = list(selected_high)
        if len(selected) != 1660 or len(set(selected)) != 1660 or ref['selected_low_ids']:
            raise ValueError('Expected the frozen 1660 High IDs, with no Low/backfill.')
        gold_hash = hashlib.sha256(json.dumps([r['sample_hash'] for r in train], sort_keys=True, default=str).encode()).hexdigest()[:16]
        if gold_hash != ref['data_hash']:
            raise ValueError('Gold split/sample hashes changed from the fixed manifest.')
        supervision = api['import_full_rationales']()
        if any(pid not in supervision or supervision[pid]['priority'] != 'high' for pid in selected):
            raise ValueError('A frozen High ID is ineligible in the active Teacher file; do not backfill.')
        old_gated = actual_sha == ref.get('teacher_sha256') and actual_sha != ref.get('base_teacher_sha256')
        order = ref.get('ordered_pair_ids', [r['id'] for r in train])
        if len(order) != len(train) or set(order) != {r['id'] for r in train}:
            raise ValueError('Frozen original-pair ordering is incomplete or duplicated.')
    else:
        teacher_raw = api.get('TEACHER_FULL_PATH')
        teacher = Path(teacher_raw) if teacher_raw else None
        if evidence_pairs == 0 and (teacher is None or not teacher.is_file()):
            actual_sha = 'none'
            supervision = {}
            old_gated = False
        else:
            if teacher is None or not teacher.is_file():
                raise FileNotFoundError(f'Teacher file not found: {teacher_raw!r}')
            actual_sha = file_hash(teacher)
            supervision = api['import_full_rationales']()
            old_gated = ('k5gated' in teacher.name.lower()) if evidence_pairs > 0 else False
        balance_cfg = api.get('EVIDENCE_BALANCE') or {'max_gap': 0.05, 'allow_smaller_quota': False}
        selected_high, selected_low, selection_audit = clean_select_balanced_evidence(
            train, supervision, evidence_pairs, sel_seed,
            max_gap=float(balance_cfg.get('max_gap', 0.05)),
            allow_smaller_quota=bool(balance_cfg.get('allow_smaller_quota', False)),
        )
        selected = sorted(selected_high + selected_low)
        order = [r['id'] for r in train]
        print('DYNAMIC EVIDENCE SELECTION:', {
            'mode': selection_mode, 'selection_seed': sel_seed, 'requested': evidence_pairs,
            'selected_high': len(selected_high), 'selected_low': len(selected_low),
            'max_gap_after': selection_audit.get('max_gap_after'), 'status': selection_audit.get('status'),
        }, flush=True)
    if enable_k5:
        mentions, k5 = infer_gold_k5_review_mentions(train)
        gated, false_none, gating = clean_gate_supervision(train, supervision, selected, mentions)
    else:
        k5 = {'policy': 'disabled', 'counts': {}}
        gated = supervision
        false_none = {r['id']: [] for r in train}
        gating = {'policy': 'disabled', 'selected_side_actions': {}, 'decisions': []}
    warning = None
    if old_gated:
        if enable_k5:
            warning = (f'OLD k5gated INPUT: {k5["counts"].get("unknown_groups", 0)} UNKNOWN reviewer/aspect '
                       'groups are protected going forward; quotes removed by the historical file cannot be restored. '
                       'Use raw GPT0611 for the clean experiment.')
        else:
            warning = ('OLD k5gated INPUT attached while ENABLE_K5_GATING=False: historical file already has K5 gating '
                       'applied. Attach raw GPT0611 (`teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl`) instead.')
        print('WARNING:', warning, flush=True)
    tok = api['AutoTokenizer'].from_pretrained(api['STUDENT_MODEL'], revision=api['MODEL_REVISION'], use_fast=True)
    if not tok.is_fast:
        raise ValueError('A fast tokenizer with full-target offsets is required.')
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    contract = clean_token_contract(tok, label_encoding=label_encoding)
    print('TOKEN CONTRACT:', json.dumps(contract), flush=True)
    selected_set, encoded, swapped, spans = set(selected), [], [], []
    train_by_id = {r['id']: r for r in train}
    for row in (train_by_id[pid] for pid in order):
        pid = row['id']
        candidate = gated[pid] if pid in selected_set else None
        aligned_aspects = None
        aligned_aspects_s = None
        if candidate is not None:
            # Compute source-span alignment once per selected pair and reuse for audit + localization.
            aligned_aspects = {a: {f'review_{s}':
                align_side(str(row[f'reviewText_{s}']), candidate['supervision'][a][f'review_{s}'])
                for s in (1, 2)} for a in ASPECT_ORDER}
            aligned_aspects_s = {a: {'review_1': aligned_aspects[a]['review_2'],
                                     'review_2': aligned_aspects[a]['review_1']} for a in ASPECT_ORDER}
            spans.append({'pair_id': pid, 'aspects': aligned_aspects})
        encoded.append(clean_encode(api, tok, row, candidate, false_none[pid], contract,
                                    loc_cfg=loc_cfg, prealigned=aligned_aspects))
        row_s, candidate_s = clean_swap(row, candidate)
        masks_s = [(a, 3 - side) for a, side in false_none[pid]]
        swapped.append(clean_encode(api, tok, row_s, candidate_s, masks_s, contract,
                                    loc_cfg=loc_cfg, prealigned=aligned_aspects_s))
    if loc_cfg['lambda_loc'] > 0.0:
        per_aspect_valid = {a: sum(int(x['loc_valid'][s][ai]) for x in encoded for s in (0, 1))
                            for ai, a in enumerate(ASPECT_ORDER)}
        total_valid_pairs = sum(1 for x in encoded if x['selected'] and any(v for row_v in x['loc_valid'] for v in row_v))
        print('LOCALIZATION AUDIT:', {
            'lambda_loc': loc_cfg['lambda_loc'],
            'drop_trailing_text': loc_cfg['drop_trailing_text'],
            'selected_pairs': len(selected_set),
            'pairs_with_valid_spans': total_valid_pairs,
            'valid_review_aspect_groups': sum(per_aspect_valid.values()),
            'per_aspect_valid_groups': per_aspect_valid,
        }, flush=True)
        if sum(per_aspect_valid.values()) == 0:
            raise ValueError('Localization is enabled (lambda_loc > 0) but zero valid review-aspect spans were aligned.')
    for split in ('val', 'test'):
        for row in api['prepared'][split]:
            for direction in (row, clean_swap(row)[0]):
                length = len(tok(clean_prompt(api, tok, direction), add_special_tokens=False)['input_ids'])
                if length > api['TRAIN']['max_input_tokens']:
                    raise ValueError(f'{split} {row["id"]}: prompt overflow {length}; no truncation.')
    sources = api['WORKER_CELLS']
    cfg = {'version': '3.9', 'runtime_revision': CLEAN_REVISION, 'student_model': api['STUDENT_MODEL'],
           'model_revision': api['MODEL_REVISION'], 'train': api['TRAIN'], 'seed': api['SEED'],
           'quant_4bit': api['QUANT_4BIT'], 'token_contract': contract,
           'decision_loss': api['DECISION_LOSS'], 'label_decision_weight': api['LABEL_DECISION_WEIGHT'],
           'format_token_weight': api['FORMAT_TOKEN_WEIGHT'], 'evidence_loss_weight': api['EVIDENCE_LOSS_WEIGHT'],
           'aspect_aux_weights': (None if evidence_loss_mode == 'content_token_mean' else api['ASPECT_AUX_WEIGHTS']),
           'teacher_sha256': actual_sha,
           'selected_ids': selected, 'selection_hash': content_hash(selected),
           'source_hashes': {k: hashlib.sha256(s.encode()).hexdigest() for k, s in sources.items()},
           'raw_gold_hashes': {s: content_hash([(r['id'], r['sample_hash']) for r in api['prepared'][s]])
                               for s in ('train', 'val', 'test')},
           'encoded_hash': content_hash(encoded), 'swapped_hash': content_hash(swapped),
           'swap_policy': ('seeded_bernoulli_half_original_pairs_per_epoch'
                           if enable_train_swap else 'disabled_original_order_only'),
           'soup': ({'kind': 'exact_merged_fp16',
                     'epochs': [float(total_epochs - 1), total_epochs - 0.5, float(total_epochs)],
                     'weights': [1/3] * 3}
                    if enable_soup else
                    {'enabled': False, 'kind': 'per_epoch_fp16',
                     'epochs': [float(e) for e in range(1, total_epochs + 1)],
                     'weights': None}),
           **({} if selection_mode == 'frozen' else {
               'selection_mode': selection_mode, 'selection_seed': sel_seed,
               'selected_high_ids': selected_high, 'selected_low_ids': selected_low,
           }),
           **({} if enable_k5 else {'enable_k5_gating': False}),
           **({} if enable_sym_tta else {'enable_sym_tta': False}),
           **({} if enable_train_swap else {'enable_train_swap': False}),
           **({} if label_encoding == '1token' else {'label_encoding': label_encoding}),
           **({} if decision_loss_mode == '4logit' else {'decision_loss_mode': decision_loss_mode}),
           **({} if evidence_loss_mode == 'aspect_weighted_mean' else {'evidence_loss_mode': evidence_loss_mode}),
           'inference': ('step_synchronized_raw_logit_average_symmetry_v1'
                         if enable_sym_tta else 'single_direction_original_only_v1'),
           'vocabulary_label_smoothing': 0.0, 'lambda_loc': loc_cfg['lambda_loc'],
           **({} if loc_cfg['lambda_loc'] == 0.0 else {'localization': loc_cfg}),
           'bootstrap': {'replicates': 1000, 'unit': 'validation_reviewer', 'seed': api['SEED']}}
    # Evaluation switch and filesystem destination never change training identity.
    train_key_cfg = copy.deepcopy(cfg)
    train_key_cfg['source_hashes'].pop('settings', None)
    cfg['training_key'] = content_hash(train_key_cfg)
    n_train = len(train)
    n_comb = len(selected)
    eff_batch = api['NUM_GPUS'] * api['TRAIN']['batch_size'] * api['TRAIN']['gradient_accumulation']
    updates_per_epoch = math.ceil(n_train / eff_batch)
    budget = {'original_pairs_per_epoch': n_train, 'combined_pairs_per_epoch': n_comb,
              'label_only_pairs_per_epoch': n_train - n_comb, 'sequence_examples_per_epoch': n_train,
              'effective_original_pair_batch': eff_batch, 'attempted_updates_per_epoch': updates_per_epoch,
              'total_attempted_updates': updates_per_epoch * total_epochs, 'label_decisions_per_epoch': n_train * 4}
    return {'config': cfg, 'encoded': encoded, 'swapped': swapped, 'budget': budget,
            'k5_audit': k5, 'gating_audit': gating, 'span_audit': spans, 'selection_audit': selection_audit,
            'warning': warning,
            'output': str(Path(api['OUTPUT_DIR']) / 'semantic' / 'label_first'),
            'lengths': {'max_total': max(len(x['input_ids']) for x in encoded + swapped),
                        'max_input': max(x['input_tokens'] for x in encoded + swapped)},
            'alignment_examples': [{'pair_id': x['pair_id'], 'decisions': x['decoded_decisions'],
                                    'selected': x['selected']} for x in encoded[:4]]}


def clean_save_adapter(model, tok, path, metadata):
    core = model.module if hasattr(model, 'module') else model
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    core.lm.save_pretrained(path, safe_serialization=True)
    if getattr(core, 'loc_head', None) is not None:
        torch.save(core.loc_head.state_dict(), path / 'loc_head.pt')
    tok.save_pretrained(path)
    clean_write_json(path / 'checkpoint_metadata.json', {
        **metadata, 'base_model': core.cfg['student_model'], 'model_revision': core.cfg['model_revision'],
        'adapter_sha256': file_hash(path / 'adapter_model.safetensors'),
        'adapter_config_sha256': file_hash(path / 'adapter_config.json')})


def clean_load_merged(api, adapters, weights, device):
    """W0_fp16 + sum_k w_k*(alpha/r)*(B_k @ A_k), one FP16 rounding.

    Delta products/accumulation run FP32 on CPU one target layer at a time.
    No SVD and no averaging A/B separately. All candidates, including single
    adapters, are evaluated with this SAME unquantized FP16 policy.
    """
    from safetensors import safe_open
    gc.collect()
    torch.cuda.empty_cache()
    model = api['AutoModelForCausalLM'].from_pretrained(
        api['STUDENT_MODEL'], revision=api['MODEL_REVISION'], torch_dtype=torch.float16,
        device_map={'': device.index}, attn_implementation='sdpa')
    configs = [json.loads((Path(p) / 'adapter_config.json').read_text()) for p in adapters]
    if len(adapters) != len(weights) or abs(sum(weights) - 1.) > 1e-6:
        raise ValueError('Merged-soup weights must sum to one.')
    for path in adapters:
        meta = json.loads((Path(path) / 'checkpoint_metadata.json').read_text())
        if (meta['model_revision'] != api['MODEL_REVISION'] or
            meta['adapter_sha256'] != file_hash(Path(path) / 'adapter_model.safetensors') or
            meta['adapter_config_sha256'] != file_hash(Path(path) / 'adapter_config.json')):
            raise ValueError('Checkpoint base revision or adapter contents differ from saved provenance.')
    for cfg in configs:
        if cfg.get('use_dora') or cfg.get('use_rslora') or cfg.get('rank_pattern') or cfg.get('alpha_pattern') or cfg.get('modules_to_save') or cfg.get('bias', 'none') != 'none':
            raise ValueError('Exact merger supports the configured standard bias-free LoRA only.')
    with safe_open(str(Path(adapters[0]) / 'adapter_model.safetensors'), framework='pt', device='cpu') as handle:
        keys = sorted(k for k in handle.keys() if k.endswith('.lora_A.weight'))
    if not keys:
        raise ValueError('No LoRA matrices in checkpoint.')
    for key_a in keys:
        key_b = key_a.replace('.lora_A.weight', '.lora_B.weight')
        module_name = key_a[:-len('.lora_A.weight')]
        if not module_name.startswith('base_model.model.'):
            raise ValueError(f'Unexpected LoRA module path: {module_name}')
        module_name = module_name[len('base_model.model.'):]
        layer = model.get_submodule(module_name)
        merged = layer.weight.detach().float().cpu()
        for path, weight, cfg in zip(adapters, weights, configs):
            with safe_open(str(Path(path) / 'adapter_model.safetensors'), framework='pt', device='cpu') as handle:
                a, b = handle.get_tensor(key_a).float(), handle.get_tensor(key_b).float()
            delta = b @ a
            if cfg.get('fan_in_fan_out', False):
                delta = delta.T
            if delta.shape != merged.shape:
                raise ValueError(f'LoRA merge shape mismatch at {module_name}')
            merged.add_(delta, alpha=float(weight) * float(cfg['lora_alpha']) / int(cfg['r']))
        with torch.no_grad():
            layer.weight.copy_(merged.to(device=layer.weight.device, dtype=torch.float16))
    model.eval()
    model.config.use_cache = True
    return model


def _crop_kv_cache(kv, target_len):
    if hasattr(kv, 'crop'):
        kv.crop(target_len)
        return kv
    return tuple((k[:, :, :target_len, :], v[:, :, :target_len, :]) for k, v in kv)


@torch.inference_mode()
def _score_candidate_slot(lm, tok, out_logits_last, cache, length, contract, device):
    """Return (4-element score vector, restored cache) for (R1, R2, SAME, MISSING)."""
    if contract.get('encoding', '1token') in ('1token', '1token_semantic'):
        codes = torch.tensor(contract['token_ids'], device=device)
        return out_logits_last.index_select(0, codes).float(), cache
    logp0 = F.log_softmax(out_logits_last.float(), dim=-1)
    scores = []
    for seq in contract['label_token_sequences']:
        total = logp0[seq[0]]
        if len(seq) > 1:
            m = len(seq) - 1
            cand_ids = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
            cand_mask = torch.ones((1, length + m), dtype=torch.long, device=device)
            cand_pos = torch.arange(length, length + m, dtype=torch.long, device=device)
            cand_out = lm(input_ids=cand_ids, attention_mask=cand_mask,
                          past_key_values=cache, cache_position=cand_pos,
                          use_cache=True, return_dict=True)
            cand_logp = F.log_softmax(cand_out.logits[0].float(), dim=-1)
            for t in range(m):
                total = total + cand_logp[t, seq[t + 1]]
            cache = _crop_kv_cache(cand_out.past_key_values, length)
        scores.append(total)
    return torch.stack(scores), cache


@torch.inference_mode()
def clean_decode_pair(api, lm, tok, row, contract, enable_sym_tta=True, decision_loss_mode='4logit'):
    """Causal decoding with optional Lockstep Sym-TTA; never supply held-out Gold."""
    device = next(lm.parameters()).device
    enc = contract.get('encoding', '1token')
    is_multi = enc == 'semantic_multitoken'
    emit_texts = (tuple(contract['code_texts']) if 'code_texts' in contract else
                  (SEMANTIC_CANDIDATES if is_multi else
                   (SEMANTIC_1TOKEN_VALUES if enc == '1token_semantic' else CODE_VALUES)))
    # Keep Sym-TTA decoding identical across 4logit and 4logit_flat (raw logit avg
    # is invariant to per-direction additive shifts and equals geometric prob avg).
    prefixes = ([clean_prompt(api, tok, row), clean_prompt(api, tok, clean_swap(row)[0])]
                if enable_sym_tta else [clean_prompt(api, tok, row)])
    branches = (0, 1) if enable_sym_tta else (0,)
    caches, lengths = [None, None], [0, 0]
    previous = [None, None]
    preds, audit = [], []
    plain_previous, plain_predictions = None, []
    plain_cache, plain_length = None, 0
    for ai, aspect in enumerate(ASPECT_ORDER):
        boilerplate = ('' if ai == 0 else ' ') + aspect + ('' if is_multi else '=')
        branch_logits = []
        for branch in branches:
            text = prefixes[branch] + boilerplate if ai == 0 else previous[branch] + boilerplate
            ids = tok(text, add_special_tokens=False, return_tensors='pt')['input_ids'].to(device)
            mask = torch.ones((1, lengths[branch] + ids.shape[1]), dtype=torch.long, device=device)
            out = lm(input_ids=ids, attention_mask=mask, past_key_values=caches[branch],
                     use_cache=True, logits_to_keep=1, return_dict=True)
            caches[branch] = out.past_key_values
            lengths[branch] += ids.shape[1]
            sc, caches[branch] = _score_candidate_slot(lm, tok, out.logits[0, -1], caches[branch], lengths[branch], contract, device)
            branch_logits.append(sc)
        z12 = branch_logits[0]
        if enable_sym_tta:
            z21 = branch_logits[1]
            mapped21 = z21[list(SWAP_CLASSES)]
            averaged = .5 * (z12 + mapped21)
            probs = averaged.softmax(-1)
            winner = int(averaged.argmax())
            preds.append(SEMANTIC_LABELS[winner])
            previous[0], previous[1] = emit_texts[winner], emit_texts[SWAP_CLASSES[winner]]
            if ai == 0:
                plain_logits = z12
                plain_cache = copy.deepcopy(caches[0])
                plain_length = lengths[0]
            else:
                ids = tok(plain_previous + boilerplate, add_special_tokens=False, return_tensors='pt')['input_ids'].to(device)
                out = lm(input_ids=ids, attention_mask=torch.ones((1, plain_length + ids.shape[1]), dtype=torch.long, device=device),
                         past_key_values=plain_cache, use_cache=True, logits_to_keep=1, return_dict=True)
                plain_cache, plain_length = out.past_key_values, plain_length + ids.shape[1]
                plain_logits, plain_cache = _score_candidate_slot(lm, tok, out.logits[0, -1], plain_cache, plain_length, contract, device)
            plain_winner = int(plain_logits.argmax())
            plain_previous = emit_texts[plain_winner]
            plain_predictions.append(SEMANTIC_LABELS[plain_winner])
        else:
            mapped21 = None
            averaged = z12
            probs = F.softmax(z12, dim=-1)
            winner = int(z12.argmax())
            preds.append(SEMANTIC_LABELS[winner])
            previous[0] = emit_texts[winner]
            plain_logits = z12
            plain_winner = winner
            plain_predictions.append(SEMANTIC_LABELS[winner])
        audit.append({'aspect': aspect, 'z_12': z12.cpu().tolist(),
                      'z_21_mapped': mapped21.cpu().tolist() if mapped21 is not None else None,
                      'z_avg': averaged.cpu().tolist(), 'probabilities': probs.cpu().tolist(),
                      'z_original_only': plain_logits.cpu().tolist(),
                      'r1_minus_r2_logit': float(averaged[0] - averaged[1]),
                      'r1_minus_r2_probability': float(probs[0] - probs[1]),
                      'prediction': SEMANTIC_LABELS[winner], 'original_only_prediction': SEMANTIC_LABELS[plain_winner],
                      'tta_flip': winner != plain_winner})
    line = ' '.join(f'{a}={p}' for a, p in zip(ASPECT_ORDER, preds))
    return line, audit, ' '.join(f'{a}={p}' for a, p in zip(ASPECT_ORDER, plain_predictions))


def clean_eval(api, lm, tok, cfg, split, tag, output):
    rank, world = clean_dist()
    rows = api['prepared'][split]
    local, start = [], time.perf_counter()
    enable_sym_tta = bool(cfg.get('enable_sym_tta', True))
    decision_loss_mode = str(cfg.get('decision_loss_mode', '4logit'))
    lm.eval()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        for index in range(rank, len(rows), world):
            row = rows[index]
            prediction, logits, original_only = clean_decode_pair(
                api, lm, tok, row, cfg['token_contract'],
                enable_sym_tta=enable_sym_tta, decision_loss_mode=decision_loss_mode)
            local.append({'index': index, 'id': row['id'], 'sample_hash': row['sample_hash'],
                          'prediction': prediction, 'original_only_prediction': original_only,
                          'gold': row['gold'], 'split': split, 'checkpoint': tag,
                          'logits': logits, 'class_order': list(SEMANTIC_LABELS)})
    parts = [local]
    if world > 1:
        parts = [None] * world
        torch.distributed.all_gather_object(parts, local)
    records = sorted([r for part in parts for r in part], key=lambda r: r['index'])
    if [r['index'] for r in records] != list(range(len(rows))):
        raise RuntimeError('DDP evaluation lost or duplicated pairs.')
    predictions = [r['prediction'] for r in records]
    original = [r['original_only_prediction'] for r in records]
    metric = api['score_predictions'](rows, predictions)
    result = {'split': split, 'checkpoint': tag, 'metrics': metric,
              'original_only_metrics': api['score_predictions'](rows, original),
              'tta_slot_flips': sum(s['tta_flip'] for r in records for s in r['logits']),
              'tta_pair_flips': sum(any(s['tta_flip'] for s in r['logits']) for r in records),
              'prediction_seconds_local': time.perf_counter() - start,
              'input_contains_query_gold_or_teacher_evidence': False,
              'evaluation_precision': 'unquantized_fp16_merged_weights',
              'error_audit': compute_error_audit(rows, predictions, api['parse_labels'], metric)}
    def save():
        clean_write_json(output / f'{split}_{tag}_metrics.json', result)
        with (output / f'{split}_{tag}_predictions.jsonl').open('w') as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + '\n')
        print(f'{split} {tag}: F1={metric["f1_macro_class"]:.4f}; TTA flips={result["tta_slot_flips"]}', flush=True)
    clean_rank0_action(save)
    return result, records


def predict_labels(model, tok, rows, task='label'):
    """Compatibility entry point: do not return internal codes to the old parser."""
    if task != 'label':
        raise ValueError('V3.9 inference predicts four labels and stops before evidence.')
    model.eval()
    label_encoding = str(globals().get('LABEL_ENCODING', '1token'))
    enable_sym_tta = bool(globals().get('ENABLE_SYM_TTA', True))
    decision_loss_mode = str(globals().get('DECISION_LOSS_MODE', '4logit'))
    contract = clean_token_contract(tok, label_encoding=label_encoding)
    device = next(model.parameters()).device
    amp = torch.autocast('cuda', dtype=torch.float16) if device.type == 'cuda' else nullcontext()
    with amp:
        return [clean_decode_pair(globals(), model, tok, row, contract,
                                  enable_sym_tta=enable_sym_tta,
                                  decision_loss_mode=decision_loss_mode)[0] for row in rows]


def clean_bootstrap(api, rows, candidate_records, reference_records, seed=42, replicates=1000):
    """Paired bootstrap over reviewer clusters, not individual aspect slots."""
    raw_val = api['data']['val']
    clusters = defaultdict(list)
    for i, row in enumerate(rows):
        raw = raw_val[int(row['id'])]
        reviewer = raw.get('profileName') or raw.get('reviewer')
        if not reviewer:
            raise ValueError('Reviewer bootstrap requires validation reviewer IDs.')
        clusters[str(reviewer)].append(i)
    if len(clusters) != 42:
        raise ValueError(f'Expected 42 validation reviewers, found {len(clusters)}.')
    # Cache per-pair evaluator sufficient statistics; do not reparse 420 pairs
    # and run the full report builder 1,000 times per candidate.
    def sufficient(records):
        stats = []
        for row, pred in zip(rows, records):
            g, p = api['parse_labels'](row['gold']), api['parse_labels'](pred['prediction'])
            tp, fp, fn = [0] * 3, [0] * 3, [0] * 3
            vals = (1, -1, 0)
            for a in ASPECT_ORDER:
                for ci, value in enumerate(vals):
                    tp[ci] += int(g[a] == value and p[a] == value)
                    fp[ci] += int(g[a] != value and p[a] == value)
                    fn[ci] += int(g[a] == value and p[a] != value)
            stats.append((tp, fp, fn))
        return stats
    cand, ref = sufficient(candidate_records), sufficient(reference_records)
    def f1(stats, indices):
        tp, fp, fn = [[sum(stats[i][j][c] for i in indices) for c in range(3)] for j in range(3)]
        return sum(2 * tp[c] / max(2 * tp[c] + fp[c] + fn[c], 1) for c in range(3)) / 3
    keys, rng, deltas = sorted(clusters), random.Random(seed), []
    for _ in range(replicates):
        indices = [i for _ in keys for i in clusters[keys[rng.randrange(len(keys))]]]
        deltas.append(f1(cand, indices) - f1(ref, indices))
    deltas.sort()
    return {'unit': 'reviewer', 'cluster_count': len(keys), 'replicates': replicates,
            'reference': reference_records[0]['checkpoint'],
            'candidate': candidate_records[0]['checkpoint'], 'seed': seed,
            'observed_delta': f1(cand, range(len(rows))) - f1(ref, range(len(rows))),
            'paired_delta_percentile95': [deltas[int(.025 * replicates)], deltas[int(.975 * replicates)]],
            'caution': 'Validation-selected comparisons are descriptive; not independent confirmatory evidence.'}


def clean_train(api, job, device):
    rank, world = clean_dist()
    cfg, output = job['config'], Path(job['output'])
    encoded, swapped = job['encoded'], job['swapped']
    lm, tok = api['load_student'](train=True)
    lm.config.use_cache = False
    if not lm.is_gradient_checkpointing:
        raise RuntimeError('Gradient checkpointing must be enabled with use_reentrant=False.')
    core = CleanDecisionModel(lm, cfg)
    model = core
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(core, device_ids=[device.index],
                    broadcast_buffers=False, find_unused_parameters=False)
    params = [p for p in model.parameters() if p.requires_grad]
    import bitsandbytes as bnb
    lm_params = loc_decay = loc_nodecay = opt_groups = None
    if core.loc_head is not None:
        loc_ids = {id(p) for p in core.loc_head.parameters()}
        lm_params = [p for p in params if id(p) not in loc_ids]
        loc_decay = [p for n, p in core.loc_head.named_parameters()
                     if p.requires_grad and 'bias' not in n and 'embedding' not in n]
        loc_nodecay = [p for n, p in core.loc_head.named_parameters()
                       if p.requires_grad and ('bias' in n or 'embedding' in n)]
        head_lr = float(core.loc_cfg['head_lr'])
        opt_groups = [
            {'params': lm_params, 'lr': cfg['train']['learning_rate'], 'weight_decay': cfg['train']['weight_decay']},
            {'params': loc_decay, 'lr': head_lr, 'weight_decay': cfg['train']['weight_decay']},
            {'params': loc_nodecay, 'lr': head_lr, 'weight_decay': 0.0},
        ]
        opt = bnb.optim.PagedAdamW8bit(opt_groups, betas=(.9, .999), eps=1e-8)
    else:
        opt = bnb.optim.PagedAdamW8bit(params, lr=cfg['train']['learning_rate'],
                                      weight_decay=cfg['train']['weight_decay'], betas=(.9, .999), eps=1e-8)
    total = job['budget']['total_attempted_updates']
    warmup = math.ceil(float(cfg['train']['warmup_ratio']) * total)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step:
        step / max(1, warmup) if step < warmup else max(0., (total - step) / max(1, total - warmup)))
    amp_dtype = api['native_compute_dtype']() if 'native_compute_dtype' in api else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=(amp_dtype == torch.float16))
    attempts = successes = skipped = 0
    history, checkpoints = [], []
    start = time.perf_counter()
    total_epochs = cfg['train']['epochs']['rationale']
    for epoch in range(total_epochs):
        model.train()
        exposures = torch.zeros(len(encoded), dtype=torch.int32, device=device)
        sums = torch.zeros(16, dtype=torch.float64, device=device)
        windows = pair_windows(len(encoded), world, cfg['train']['batch_size'], cfg['train']['gradient_accumulation'], cfg['seed'], epoch)
        torch.cuda.reset_peak_memory_stats(device)
        for wi, window in enumerate(windows):
            opt.zero_grad(set_to_none=True)
            real_pairs = sum(len(micro) for micro in window)
            bs = cfg['train']['batch_size']
            for mi, indices in enumerate(window):
                local_slice = indices[rank * bs:(rank + 1) * bs]
                slots = local_slice if local_slice else [None]
                for si, slot in enumerate(slots):
                    is_real = slot is not None
                    index = slot if is_real else 0
                    use_swap = bool(cfg.get('enable_train_swap', True))
                    swapped_choice = (random.Random(cfg['seed'] + 10007 * (epoch + 1) + index).random() < .5) if use_swap else False
                    item = swapped[index] if swapped_choice else encoded[index]
                    is_last = (mi == len(window) - 1 and si == len(slots) - 1)
                    context = model.no_sync() if world > 1 and not is_last else nullcontext()
                    with context:
                        with torch.autocast('cuda', dtype=amp_dtype):
                            loss, values = model(item)
                            objective = loss * (world / real_pairs if is_real else 0.)
                        scaler.scale(objective).backward()
                    if is_real:
                        exposures[index] += 1
                        sums[:4] += values[:4].double()
                        sums[4] += 1
                        sums[5] += int(swapped_choice)
                        sums[6:16] += values[4:14].double()
            scaler.unscale_(opt)
            nonfinite = torch.zeros((), device=device)
            for p in params:
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    nonfinite.fill_(1.)
            if world > 1:
                torch.distributed.all_reduce(nonfinite, op=torch.distributed.ReduceOp.MAX)
            if nonfinite.item():
                # Explicit globally synchronized skip; GradScaler's rank-local
                # found_inf states must not let another rank update its weights.
                if scaler.is_enabled():
                    scaler.update(new_scale=scaler.get_scale() * .5)
                skipped += 1
            else:
                torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                scaler.step(opt)
                scaler.update()
                scheduler.step()
                successes += 1
            attempts += 1
            if attempts % cfg['train']['logging_steps'] == 0:
                record = {'rank': rank, 'epoch': epoch + 1, 'attempted_updates': attempts,
                          'successful_updates': successes, 'skipped_updates': skipped,
                          'grad_scale': scaler.get_scale(), 'lr': opt.param_groups[0]['lr']}
                if core.loc_head is not None and len(opt.param_groups) > 1:
                    record['loc_lr'] = opt.param_groups[1]['lr']
                with (output / f'events_rank{rank}.jsonl').open('a') as handle:
                    handle.write(json.dumps(record) + '\n')
                if rank == 0:
                    print(record, flush=True)
            stamp = None
            if cfg.get('soup', {}).get('enabled', True):
                if epoch == total_epochs - 2 and wi == len(windows) - 1:
                    stamp = float(total_epochs - 1)
                elif epoch == total_epochs - 1 and wi == math.ceil(len(windows) / 2) - 1:
                    stamp = total_epochs - 0.5
                elif epoch == total_epochs - 1 and wi == len(windows) - 1:
                    stamp = float(total_epochs)
            else:
                if wi == len(windows) - 1:
                    stamp = float(epoch + 1)
            if stamp is not None:
                path = output / 'checkpoints' / f'epoch_{stamp:.1f}'
                metadata = {'training_key': cfg['training_key'], 'nominal_epoch': stamp,
                            'actual_epoch_progress': epoch + (wi + 1) / len(windows),
                            'attempted_updates': attempts, 'successful_updates': successes,
                            'skipped_updates': skipped, 'token_contract': cfg['token_contract']}
                clean_rank0_action(lambda: clean_save_adapter(model, tok, path, metadata))
                if world > 1:
                    torch.distributed.barrier()
                checkpoints.append(str(path))
        if world > 1:
            torch.distributed.all_reduce(exposures)
            torch.distributed.all_reduce(sums)
        if not torch.all(exposures.eq(1)):
            raise RuntimeError('Each original Gold pair must be exposed exactly once per epoch.')
        record = {'epoch': epoch + 1, 'original_pair_exposures': int(exposures.sum()),
                  'loss': float(sums[0] / sums[4]), 'decision_loss': float(sums[1] / sums[4]),
                  'format_ce': float(sums[2] / sums[4]), 'weighted_aspect_evidence_ce': float(sums[3] / sums[4]),
                  'swapped_pairs': int(sums[5]), 'attempted_updates': attempts,
                  'successful_updates': successes, 'skipped_updates': skipped,
                  'peak_allocated_gb_local': torch.cuda.max_memory_allocated(device) / 1024**3,
                  'peak_reserved_gb_local': torch.cuda.max_memory_reserved(device) / 1024**3}
        if core.loc_head is not None:
            guided = max(float(sums[8]), 1.0)
            record['loc_loss_all_pairs'] = float(sums[6] / sums[4])
            record['loc_loss_guided'] = float(sums[6] / guided) if float(sums[8]) > 0.0 else 0.0
            record['loc_valid_groups'] = int(round(float(sums[7])))
            record['loc_guided_pairs'] = int(round(float(sums[8])))
            record['loc_pos_bce'] = float(sums[9] / guided) if float(sums[8]) > 0.0 else 0.0
            record['loc_bg_bce'] = float(sums[10] / guided) if float(sums[8]) > 0.0 else 0.0
            record['loc_mass'] = float(sums[11] / guided) if float(sums[8]) > 0.0 else 0.0
            record['loc_pos_score'] = float(sums[12] / guided) if float(sums[8]) > 0.0 else 0.0
            record['loc_bg_score'] = float(sums[13] / guided) if float(sums[8]) > 0.0 else 0.0
            record['loc_score_separation'] = record['loc_pos_score'] - record['loc_bg_score']
            record['loc_recall_at_10pct'] = float(sums[14] / sums[15]) if float(sums[15]) > 0.0 else None
        history.append(record)
        clean_rank0_action(lambda: clean_write_json(output / 'training_audit.json', {'budget': job['budget'], 'epochs': history}))
    expected_ckpts = len(cfg['soup']['epochs'])
    if attempts != total or len(checkpoints) != expected_ckpts or successes + skipped != attempts:
        raise RuntimeError('Training budget / checkpoint counters do not match.')
    clean_rank0_action(lambda: clean_write_json(output / 'training_finished.json', {
        'training_key': cfg['training_key'], 'checkpoints': checkpoints, 'training_epochs': history,
        'attempted_updates': attempts, 'successful_updates': successes, 'skipped_updates': skipped,
        'training_seconds': time.perf_counter() - start}))
    # Drop EVERY reference to NF4 weights/optimizer before FP16 candidate loading.
    del loss, objective, values, p, model, core, lm, params, lm_params, loc_decay, loc_nodecay, opt_groups, opt, scheduler, scaler
    gc.collect()
    torch.cuda.empty_cache()
    if world > 1:
        torch.distributed.barrier()
    return checkpoints


def select_best_checkpoint(evaluated, f1_tie_tol=0.001):
    """Select best checkpoint by f1_macro_class; if candidates fall within
    f1_tie_tol of the highest f1_macro_class, break ties by higher
    pair_exact_match_accuracy, then later epoch/candidate index.
    """
    if not evaluated:
        raise ValueError('No validation candidates to select from.')
    max_f1 = max(float(item['f1_macro_class']) for item in evaluated)
    tie_band = [item for item in evaluated if (max_f1 - float(item['f1_macro_class'])) <= (float(f1_tie_tol) + 1e-12)]
    winner = max(tie_band, key=lambda item: (float(item['pair_exact_match_accuracy']), int(item['index'])))
    selection_meta = {
        'rule': 'max_f1_with_exact_tiebreak',
        'primary_metric': 'f1_macro_class',
        'tie_tolerance': float(f1_tie_tol),
        'tie_breakers': ['pair_exact_match_accuracy', 'later_epoch'],
        'max_f1_macro_class': float(max_f1),
        'tie_band_candidates': [item['spec']['name'] for item in tie_band],
        'tie_break_applied': len(tie_band) > 1,
        'selected_candidate': winner['spec']['name'],
        'selected_f1_macro_class': float(winner['f1_macro_class']),
        'selected_pair_exact_match_accuracy': float(winner['pair_exact_match_accuracy']),
    }
    return winner, selection_meta


def clean_worker(api, job):
    rank = int(os.environ.get('RANK', 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1))
    expected_world = int(api.get('NUM_GPUS', 2))
    if world != expected_world or not torch.cuda.is_available():
        raise RuntimeError(f'V3.9 training requires {expected_world} CUDA worker(s).')
    torch.cuda.set_device(local_rank)
    if world > 1:
        torch.distributed.init_process_group('nccl')
    device = torch.device('cuda', local_rank)
    output, cfg = Path(job['output']), job['config']
    api['MODEL_REVISION'] = cfg['model_revision']
    api['RESOLVED_MODEL_REVISION'] = cfg['model_revision']
    api['configure_reproducibility'](cfg['seed'])
    if content_hash(job['encoded']) != cfg['encoded_hash'] or content_hash(job['swapped']) != cfg['swapped_hash']:
        raise ValueError('Encoded data changed after preflight.')
    for split, expected in cfg['raw_gold_hashes'].items():
        actual = content_hash([(r['id'], r['sample_hash']) for r in api['prepared'][split]])
        if actual != expected:
            raise ValueError(f'Worker {split} data changed after preflight.')
    def inspect_state():
        for name in ('completed.json', 'training_started.json', 'training_finished.json'):
            path = output / name
            if path.exists():
                item = json.loads(path.read_text())
                if item.get('training_key') != cfg['training_key']:
                    raise ValueError(f'{name} belongs to another run; use a new OUTPUT_DIR.')
        if (output / 'completed.json').exists():
            completed = json.loads((output / 'completed.json').read_text())
            if api['RUN_TEST'] and completed.get('test_metrics') is None:
                return 'test_only'
            return 'complete'
        if (output / 'training_finished.json').exists():
            return 'evaluate'
        if (output / 'training_started.json').exists():
            raise ValueError('Interrupted training exists. No implicit restart/resume: use a new OUTPUT_DIR.')
        return 'train'
    state = clean_rank0_action(inspect_state)
    if world > 1:
        torch.distributed.barrier()
    if state == 'complete':
        if rank == 0:
            print('Exact run already complete; no training or provenance overwrite.', flush=True)
        return
    if state == 'test_only':
        lm = api['AutoModelForCausalLM'].from_pretrained(output / 'best_model',
            torch_dtype=torch.float16, device_map={'': local_rank}, attn_implementation='sdpa')
        tok = api['AutoTokenizer'].from_pretrained(output / 'best_model', use_fast=True)
        test, _ = clean_eval(api, lm, tok, cfg, 'test', 'best', output)
        def finish_test():
            result = json.loads((output / 'completed.json').read_text())
            result['test_metrics'] = test
            clean_write_json(output / 'manifest.json', result)
            clean_write_json(output / 'completed.json', result)
        clean_rank0_action(finish_test)
        if world > 1:
            torch.distributed.barrier()
        return
    if state == 'train':
        def initial_artifacts():
            clean_write_json(output / 'training_started.json', {'training_key': cfg['training_key'], 'status': 'started'})
            train_dtype = api['native_compute_dtype']() if 'native_compute_dtype' in api else torch.float16
            clean_write_json(output / 'provenance.json', {**cfg, 'hardware':
                [{'name': torch.cuda.get_device_name(i), 'capability': torch.cuda.get_device_capability(i)} for i in range(world)],
                'training_compute_dtype': str(train_dtype), 'GradScaler': train_dtype == torch.float16})
            for name in ('budget', 'k5_audit', 'gating_audit', 'alignment_examples', 'lengths'):
                clean_write_json(output / f'{name}.json', job[name])
            sel_high = cfg.get('selected_high_ids', cfg['selected_ids'])
            sel_low = cfg.get('selected_low_ids', [])
            clean_write_json(output / 'teacher_priority_selection.json', {
                'selection_mode': cfg.get('selection_mode', 'frozen'),
                'selection_seed': cfg.get('selection_seed', cfg['seed']),
                'selected_high_ids': sel_high, 'selected_low_ids': sel_low,
                'selected_high_unique': len(sel_high), 'selected_low_unique': len(sel_low),
                'teacher_sha256': cfg['teacher_sha256'], 'selection_hash': cfg['selection_hash'],
                'no_reselection_or_backfill': cfg.get('selection_mode', 'frozen') == 'frozen',
                'selection_audit': job.get('selection_audit'),
                'k5_unknown_policy': 'preserve_teacher' if cfg.get('enable_k5_gating', True) else 'k5_gating_disabled'})
            with (output / 'source_spans.jsonl').open('w') as handle:
                for span in job['span_audit']:
                    handle.write(json.dumps(span, ensure_ascii=False) + '\n')
        clean_rank0_action(initial_artifacts)
        checkpoints = clean_train(api, job, device)
    else:
        checkpoints = clean_rank0_action(lambda: json.loads((output / 'training_finished.json').read_text())['checkpoints'])
    tok = api['AutoTokenizer'].from_pretrained(cfg['student_model'], revision=cfg['model_revision'], use_fast=True)
    soup_labels = [f'{e:.1f}' for e in cfg['soup']['epochs']]
    candidates = [(f'epoch_{i}', [path], [1.]) for i, path in zip(soup_labels, checkpoints)]
    if cfg.get('soup', {}).get('enabled', True):
        candidates.append(('exact_fp16_soup', checkpoints, [1/3] * 3))
    history, evaluated, baseline_records = [], [], None
    for idx, (name, paths, weights) in enumerate(candidates):
        lm = clean_load_merged(api, paths, weights, device)
        validation, records = clean_eval(api, lm, tok, cfg, 'val', name, output)
        def bootstrap():
            report = clean_bootstrap(api, api['prepared']['val'], records, baseline_records or records,
                                     seed=cfg['seed'], replicates=1000)
            clean_write_json(output / f'val_{name}_reviewer_bootstrap.json', report)
            print('PAIRED REVIEWER BOOTSTRAP:', report, flush=True)
        clean_rank0_action(bootstrap)
        if baseline_records is None:
            baseline_records = records
        history.append(validation)
        evaluated.append({
            'index': idx,
            'f1_macro_class': float(validation['metrics']['f1_macro_class']),
            'pair_exact_match_accuracy': float(validation['metrics']['pair_exact_match_accuracy']),
            'spec': {'name': name, 'adapters': paths, 'weights': weights},
        })
        clean_rank0_action(lambda: clean_write_json(output / 'history.json', history))
        del lm
        gc.collect()
        torch.cuda.empty_cache()
    winner, selection_meta = select_best_checkpoint(evaluated, f1_tie_tol=0.001)
    best = winner['f1_macro_class']
    best_exact = winner['pair_exact_match_accuracy']
    best_spec = winner['spec']
    if rank == 0:
        print('CHECKPOINT SELECTION:', selection_meta, flush=True)
    lm = clean_load_merged(api, best_spec['adapters'], best_spec['weights'], device)
    def save_best():
        path = output / 'best_model'
        lm.save_pretrained(path, safe_serialization=True, max_shard_size='2GB')
        tok.save_pretrained(path)
        clean_write_json(path / 'checkpoint_metadata.json', {'training_key': cfg['training_key'],
                         'candidate': best_spec, 'validation_f1': best, 'validation_exact': best_exact,
                         'selection_metadata': selection_meta, 'merge_precision': 'fp32_cpu_delta_to_fp16',
                         'token_contract': cfg['token_contract'],
                         'inference_entrypoint': 'predict_labels or clean_decode_pair in the standalone worker',
                         'unconstrained_generate_requires_code_to_semantic_postprocessing': (cfg.get('label_encoding', '1token') in ('1token', '1token_semantic'))})
        (path / 'decode_labels.py').write_text(
            'import re\n'
            'def semantic_label_line(text):\n'
            '    first = str(text).strip().splitlines()[0] if str(text).strip() else ""\n'
            '    mapping = dict(A="R1", B="R2", C="SAME", D="MISSING", First="R1", Second="R2", Same="SAME", Missing="MISSING")\n'
            '    return re.sub(r"(appearance|aroma|palate|taste)\\s*=\\s*(First|Second|Same|Missing|[ABCD])(?=\\s|$)", '
            'lambda m: m[1] + "=" + mapping[m[2]], first)\n')
    clean_rank0_action(save_best)
    test = None
    if api['RUN_TEST']:
        test, _ = clean_eval(api, lm, tok, cfg, 'test', 'best', output)
    def finish():
        training = json.loads((output / 'training_finished.json').read_text())
        result = {**cfg, 'training_key': cfg['training_key'], 'status': 'complete', 'best': best_spec,
                  'best_validation_f1': best, 'best_validation_exact': best_exact,
                  'selection_metadata': selection_meta, 'test_metrics': test, 'validation_history': history,
                  'budget': job['budget'], 'token_contract': cfg['token_contract'],
                  'actual_optimizer_steps': training['successful_updates'],
                  'attempted_updates': training['attempted_updates'],
                  'scaler_skipped_updates': training['skipped_updates'],
                  'training_seconds': training['training_seconds'],
                  'training_epochs': training['training_epochs']}
        clean_write_json(output / 'manifest.json', result)
        clean_write_json(output / 'completed.json', result)
    clean_rank0_action(finish)


def launch_clean_label_first(api):
    """Notebook entry point; writes only a worker/job before state is checked.

    Provenance and training artifacts are written by rank zero AFTER the
    broadcast state decision. A crash before evaluation can reuse checkpoints.
    """
    import subprocess
    import sys
    roles = ('settings', 'prompts', 'setup', 'data', 'metrics', 'baseline_helpers', 'source_spans', 'clean_runtime')
    sources = api['WORKER_CELLS']
    if any(r not in sources for r in roles):
        raise ValueError('Run all cells in order to capture a self-contained worker.')
    job = clean_prepare(api)
    output = Path(job['output'])
    output.mkdir(parents=True, exist_ok=True)
    # Preparation has no writes to completed/provenance, so it cannot make a
    # stale completion look current. job.json is an input, not an audit claim.
    clean_write_json(output / 'job.json', job)
    if api['PREPARE_ONLY']:
        print('PREPARE_ONLY: full token/selection/K5 checks complete; no model weights loaded.')
        return job
    script = output / 'clean_label_first_worker.py'
    script.write_text('\n\n'.join(sources[r] for r in roles) + '''
if __name__ == '__main__':
    import sys
    try:
        clean_worker(globals(), json.loads(Path(sys.argv[1]).read_text()))
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
''')
    env = os.environ.copy()
    for k in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT'):
        env.pop(k, None)
    num_gpus = int(api.get('NUM_GPUS', 2))
    env.update(CUDA_VISIBLE_DEVICES=','.join(str(i) for i in range(num_gpus)), OMP_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    if api.get('DATASET_PATH'):
        env['SUDO_DATASET_PATH'] = str(api['DATASET_PATH'])
    if api.get('TEACHER_FULL_PATH'):
        env['SUDO_TEACHER_FULL_PATH'] = str(api['TEACHER_FULL_PATH'])
    if api.get('RESOLVED_MODEL_REVISION'):
        env['SUDO_RESOLVED_MODEL_REVISION'] = str(api['RESOLVED_MODEL_REVISION'])
    if os.environ.get('PYTORCH_CUDA_ALLOC_CONF'):
        env['PYTORCH_CUDA_ALLOC_CONF'] = os.environ['PYTORCH_CUDA_ALLOC_CONF']
    cmd = ([sys.executable, '-m', 'torch.distributed.run', '--standalone', f'--nproc_per_node={num_gpus}',
            str(script), str(output / 'job.json')] if num_gpus > 1
           else [sys.executable, str(script), str(output / 'job.json')])
    print('Launching:', ' '.join(cmd), flush=True)
    with (output / 'train.log').open('a') as log:
        process = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line)
            log.flush()
        code = process.wait()
    if code:
        raise RuntimeError(f'V3.9 worker failed ({code}); inspect {output / "train.log"}.')
    return {'output': str(output), 'training_key': job['config']['training_key']}
