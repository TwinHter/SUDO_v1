"""V7.1 Clean: fixed-pair causal evidence -> labels, cached symmetric decoding.

Embedded by build_evidence_first_clean.py; notebook baseline supplies the data
adapter, Teacher importer, chat renderer, evaluator and fixed1660 manifest.
"""
import copy
from contextlib import nullcontext
import datetime
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

CLASS_NAMES = ('R1', 'R2', 'SAME', 'MISSING')
SWAP_CLASS = (1, 0, 2, 3)
EVIDENCE_MODE = '[MODE: EVIDENCE_THEN_LABEL]'
DIRECT_MODE = '[MODE: LABEL_DIRECT]'


def clean_prompt(row, evidence=True):
    return (EVIDENCE_MODE if evidence else DIRECT_MODE) + '\n' + row['input']


def review_query(row, swap=False):
    """The inference payload contains only the two review texts, never Gold/Teacher fields."""
    r1, r2 = row['reviewText_1'], row['reviewText_2']
    if swap:
        r1, r2 = r2, r1
    return {'reviewText_1': r1, 'reviewText_2': r2,
            'input': f'Review 1:\n{r1}\n\nReview 2:\n{r2}'}


def swapped_row(row):
    result = dict(row)
    result['reviewText_1'], result['reviewText_2'] = row['reviewText_2'], row['reviewText_1']
    result['input'] = (f'Review 1:\n{result["reviewText_1"]}\n\n'
                       f'Review 2:\n{result["reviewText_2"]}')
    parts = dict(part.split('=') for part in row['gold'].split())
    flip = dict(zip(CLASS_NAMES, ('R2', 'R1', 'SAME', 'MISSING')))
    result['gold'] = ' '.join(f'{a}={flip[parts[a]]}' for a in ASPECTS)
    for a in ASPECTS:
        value = numeric_gold(row[a])
        result[a] = -value if value in (1, -1) else value
    return result


def atomic_tokenizer(model, revision):
    """Keep literal semantic targets while making each decision exactly one token."""
    from tokenizers import AddedToken
    tok = AutoTokenizer.from_pretrained(model, revision=revision, use_fast=True)
    original_vocab = len(tok)
    original_pieces = {c: tok.encode(c, add_special_tokens=False) for c in CLASS_NAMES}
    tok.add_tokens([AddedToken(c, single_word=True, normalized=False, special=False)
                    for c in CLASS_NAMES])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ids = [tok.convert_tokens_to_ids(c) for c in CLASS_NAMES]
    for c, token_id in zip(CLASS_NAMES, ids):
        if tok.encode(c, add_special_tokens=False) != [token_id]:
            raise ValueError(f'{c} is not atomic after tokenizer extension.')
        text = 'appearance=' + c + ' aroma='
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        hits = [(i, b, e) for i, (b, e) in enumerate(enc['offset_mapping'])
                if b == len('appearance=') and e == len('appearance=') + len(c)]
        if len(hits) != 1 or enc['input_ids'][hits[0][0]] != token_id:
            raise ValueError('Semantic label is not atomic in its actual target context.')
    return tok, {'class_names': CLASS_NAMES, 'label_token_ids': ids,
                 'original_vocab_size': original_vocab, 'vocab_size': len(tok),
                 'initialization_pieces': original_pieces, 'tied_label_rows': True}


def fixed_selection(rows, supervision, teacher):
    ref = REFERENCE_SELECTION.get('fixed_pair_budget', REFERENCE_SELECTION)
    ids = sorted(ref['selected_high_ids'])
    if (len(ids) != 1660 or len(set(ids)) != 1660 or ref['selected_low_ids']
            or len(rows) != 3320 or DATA_HASH != ref['data_hash']):
        raise ValueError('Frozen Gold split / fixed1660High manifest mismatch.')
    allowed = {ref['teacher_sha256'], ref.get('base_teacher_sha256')}
    if file_hash(teacher) not in allowed:
        raise ValueError('Teacher bytes differ from both original GPT0611 and its audited k5gated copy.')
    if not set(ids).issubset(supervision):
        raise ValueError('A fixed selected ID is importer-ineligible; never replace/backfill IDs.')
    if any(supervision[i]['priority'] != 'high' for i in ids):
        raise ValueError('Fixed selected High priorities changed.')
    return ids


def gate_clean_evidence(rows, supervision, selected, teacher):
    """UNKNOWN never rewrites evidence and never masks NONE. No side-presence head."""
    mentions, audit = infer_gold_k5_review_mentions(rows)
    active = copy.deepcopy(supervision)
    snapshots = teacher_source_snapshots(globals(), rows, teacher, supervision)
    spans, meta = build_source_spans(rows, supervision, selected, file_hash(teacher),
                                    REFERENCE_SELECTION, snapshots)
    by_id = {r['pair_id']: r for r in spans}
    counts = {'rewritten_unmentioned_sides': 0, 'masked_false_none_sides': 0,
              'unknown_sides_untouched': 0}
    for row in rows:
        candidate = active.get(row['id'])
        if candidate is None:
            continue
        for a in ASPECTS:
            for side in (1, 2):
                key = f'review_{side}'
                state = mentions.get((row['profileName'], row[f'reviewText_{side}'], a), -1)
                group = by_id[row['id']]['aspects'][a][key]
                group['gold_k5_mentioned'] = state
                value = candidate['supervision'][a][key]
                if state == -1:
                    counts['unknown_sides_untouched'] += 1
                elif state == 0 and value != 'NONE':
                    candidate['supervision'][a][key] = 'NONE'
                    group.update(canonical_evidence='NONE', spans=[], merged_spans=[],
                                 alignment_status='NONE', ignore_reason='k5_proven_unmentioned')
                    counts['rewritten_unmentioned_sides'] += 1
                elif state == 1 and value == 'NONE':
                    group['ignore_reason'] = 'k5_proven_mentioned_false_none'
                    counts['masked_false_none_sides'] += 1
    legacy = 'k5gated' in Path(teacher).name
    print('K5 UNKNOWN clusters:', audit['unknown_cluster_count'], '|', counts, flush=True)
    if legacy:
        print('WARNING: legacy k5gated Teacher; UNKNOWN clusters =', audit['unknown_cluster_count'],
              '; previously deleted spans cannot be recovered. Attach original GPT0611 for clean gating.',
              flush=True)
    meta['raw_sidecar_content_hash'] = meta['sidecar_content_hash']
    meta['sidecar_content_hash'] = content_hash(spans)
    meta['coverage'] = span_coverage(spans)
    meta['gating_policy'] = 'unknown_untouched_false_none_only_when_proven_mentioned_v1'
    return active, by_id, spans, meta, {'graph': audit, 'gating': counts,
                                      'legacy_k5gated_input': legacy}


def causal_target(row, candidate, sidecar, evidence):
    """Ranges partition content groups, formatting and exactly four label decisions."""
    text, ranges, decisions = '', [], []

    def append(value, group=-1):
        nonlocal text
        start = len(text)
        text += value
        ranges.append((start, len(text), group))

    if evidence:
        append('<EVIDENCE>\n')
        for ai, a in enumerate(ASPECTS):
            append(a + ': Review 1: ')
            for side in (1, 2):
                key = f'review_{side}'
                value = candidate['supervision'][a][key]
                info = sidecar['aspects'][a][key]
                masked = info.get('ignore_reason') == 'k5_proven_mentioned_false_none'
                # Each side is a separate valid group. Mask only proven false-NONE content.
                append(value, -2 if masked else ai * 2 + side - 1)
                append(' | Review 2: ' if side == 1 else '\n')
    append('<LABELS>\n')
    labels = dict(part.split('=') for part in row['gold'].split())
    for ai, a in enumerate(ASPECTS):
        append((' ' if ai else '') + a + '=')
        start = len(text)
        append(labels[a], -3)
        decisions.append((start, len(text), CLASS_NAMES.index(labels[a])))
    return text, ranges, decisions


def encode_causal_pair(tok, row, candidate=None, sidecar=None, evidence=False):
    prompt = chat_prompt(tok, CLEAN_SYSTEM, clean_prompt(row, evidence))
    prompt_ids = tok.encode(prompt, add_special_tokens=False)
    target, ranges, decisions = causal_target(row, candidate, sidecar, evidence)
    encoded = tok(target, add_special_tokens=False, return_offsets_mapping=True)
    if tok.encode(prompt + target, add_special_tokens=False) != prompt_ids + encoded['input_ids']:
        raise ValueError('Prompt/target BPE boundary mismatch; refusing misaligned supervision.')
    if len(prompt_ids) > MAX_INPUT_TOKENS:
        raise ValueError(f'Pair {row["id"]}: full prompt over input cap; no truncation.')
    ids = prompt_ids + encoded['input_ids'] + [tok.eos_token_id]
    if len(ids) > MAX_TRAIN_TOKENS:
        raise ValueError(f'Pair {row["id"]}: causal sequence over train cap; no truncation.')
    groups, positions, gold = [], [], []
    for ti, (start, end) in enumerate(encoded['offset_mapping']):
        hits = [g for b, e, g in ranges if start < e and end > b]
        # Any BPE crossing masked content is masked conservatively.
        content_groups = [g for g in hits if g >= 0]
        group = -2 if -2 in hits else content_groups[0] if content_groups else -1
        if -3 in hits:
            exact = [(b, e, y) for b, e, y in decisions if (b, e) == (start, end)]
            if len(exact) != 1 or len(hits) != 1:
                raise ValueError('Non-atomic / ambiguous label decision token.')
            y = exact[0][2]
            if encoded['input_ids'][ti] != tok.convert_tokens_to_ids(CLASS_NAMES[y]):
                raise ValueError('Label decision token mismatch.')
            positions.append(len(prompt_ids) + ti - 1)  # causal predictor, before label
            gold.append(y)
        groups.append(group)
    if len(positions) != 4:
        raise ValueError('Every pair must have exactly four Gold decisions.')
    evidence_boundary = target.index('<LABELS>') + len('<LABELS>\n')
    evidence_tokens = (sum(b < evidence_boundary for b, _ in encoded['offset_mapping']) if evidence else 0)
    return {'id': row['id'], 'input_ids': ids, 'evidence_block_tokens': evidence_tokens,
            'groups': [-2] * len(prompt_ids) + groups + [-1],
            'decision_positions': positions, 'gold_classes': gold, 'evidence_mode': evidence}


def prepare_clean_job(source_hashes):
    from huggingface_hub import HfApi
    if (STUDENT_MODEL != 'Qwen/Qwen3-1.7B' or NUM_GPUS != 2 or not QUANT_4BIT
            or TRAIN['epochs']['rationale'] != 3 or SOUP_MILESTONES != [2.0, 2.5, 3.0]
            or TRAIN_BATCH_SIZE != 1 or GRAD_ACCUM_STEPS != 4 or MAX_REVIEW_CHARS is not None
            or EVIDENCE_PAIRS != 1660 or LABEL_SMOOTHING != 0.0):
        raise ValueError('V7.1 Clean requires Qwen1.7B, NF4, 2x1x4, 3 epochs, fixed1660 and smoothing=0.')
    if not 0 <= SELECTED_DIRECT_DROPOUT <= 1:
        raise ValueError('SELECTED_DIRECT_DROPOUT must be in [0,1].')
    rows = prepared['train']
    if {s: len(r) for s, r in prepared.items()} != {'train': 3320, 'val': 420, 'test': 410}:
        raise ValueError('Benchmark requires the original 3320/420/410 split sizes.')
    if any(not r.get('profileName') for r in rows + prepared['val']):
        raise ValueError('Real reviewer IDs are required for K5 and clustered bootstrap.')
    teacher = Path(TEACHER_FULL_PATH)
    supervision = import_full_rationales()
    selected = fixed_selection(rows, supervision, teacher)
    active, by_id, spans, span_meta, k5 = gate_clean_evidence(rows, supervision, selected, teacher)
    output = Path(OUTPUT_DIR) / 'semantic' / 'evidence_first'
    # A previously resolved revision is reused; a dynamic Hub SHA is not in training_key.
    stable = {'version': STUDENT_VERSION, 'model': STUDENT_MODEL, 'model_revision': MODEL_REVISION,
              'train': TRAIN, 'eval': EVAL, 'seed': SEED, 'data_hash': DATA_HASH,
              'teacher_sha256': file_hash(teacher), 'selection_hash': content_hash(selected),
              'source_hashes': source_hashes, 'label_smoothing': LABEL_SMOOTHING,
              'aspect_aux_weights': ASPECT_AUX_WEIGHTS, 'label_decision_weight': LABEL_DECISION_WEIGHT,
              'evidence_loss_weight': EVIDENCE_LOSS_WEIGHT,
              'teacher_importer_settings': {'condition': TEACHER_CONDITION,
                  'supervision': TEACHER_SUPERVISION, 'schema': TEACHER_DATA_VERSION,
                  'max_evidence_words': MAX_EVIDENCE_WORDS,
                  'high_priority_max_evidence_words': HIGH_PRIORITY_MAX_EVIDENCE_WORDS,
                  'priority_policy': TEACHER_PRIORITY_POLICY,
                  'low_priority_validation_policy': LOW_PRIORITY_VALIDATION_POLICY},
              'format_loss_weight': FORMAT_LOSS_WEIGHT, 'presence_pos_weight': PRESENCE_POS_WEIGHT,
              'same_margin_weight': SAME_MARGIN_WEIGHT, 'same_margin_tau': SAME_MARGIN_TAU,
              'ordinal_targets': ORDINAL_TARGETS, 'swap': SWAP_AUGMENTATION,
              'selected_direct_dropout': SELECTED_DIRECT_DROPOUT,
              'milestones': SOUP_MILESTONES, 'bootstrap_replicates': BOOTSTRAP_REPLICATES,
              'tokenizer_policy': 'atomic_literal_semantic_tied_rows_v1'}
    key = content_hash(stable)
    old = output / 'enhancement_manifest.json'
    previous = json.loads(old.read_text()) if old.exists() else None
    if previous and previous['training_key'] != key:
        raise ValueError('OUTPUT_DIR belongs to a different experiment. Choose a new directory.')
    revision = (previous['resolved_model_revision'] if previous else MODEL_REVISION
                if re.fullmatch(r'[0-9a-f]{40}', MODEL_REVISION) else
                HfApi().model_info(STUDENT_MODEL, revision=MODEL_REVISION).sha)
    tok, token_meta = atomic_tokenizer(STUDENT_MODEL, revision)
    selected_set = set(selected)
    encoded = {'normal': [], 'swapped': [], 'direct': [], 'direct_swapped': []}
    for row in rows:
        candidate, sidecar = active.get(row['id']), by_id[row['id']]
        use_evidence = row['id'] in selected_set
        swp = swapped_row(row)
        swp_candidate, swp_sidecar = copy.deepcopy(candidate), copy.deepcopy(sidecar)
        for a in ASPECTS:
            if swp_candidate:
                d = swp_candidate['supervision'][a]
                d['review_1'], d['review_2'] = d['review_2'], d['review_1']
            d = swp_sidecar['aspects'][a]
            d['review_1'], d['review_2'] = d['review_2'], d['review_1']
        swp_sidecar['review_hashes']['1'], swp_sidecar['review_hashes']['2'] = (
            swp_sidecar['review_hashes']['2'], swp_sidecar['review_hashes']['1'])
        encoded['normal'].append(encode_causal_pair(tok, row, candidate, sidecar, use_evidence))
        encoded['swapped'].append(encode_causal_pair(tok, swp, swp_candidate, swp_sidecar, use_evidence))
        encoded['direct'].append(encode_causal_pair(tok, row))
        encoded['direct_swapped'].append(encode_causal_pair(tok, swp))
    max_eval_prompt = 0
    for split in ('val', 'test'):
        for row in prepared[split]:
            for oriented in (review_query(row), review_query(row, swap=True)):
                n = len(tok.encode(chat_prompt(tok, CLEAN_SYSTEM, clean_prompt(oriented)),
                                   add_special_tokens=False))
                max_eval_prompt = max(max_eval_prompt, n)
                if n > MAX_INPUT_TOKENS:
                    raise ValueError('Held-out full prompt exceeds cap; no truncation.')
    manifest = {**stable, 'training_key': key, 'resolved_model_revision': revision,
                'tokenizer': token_meta, 'fixed_pair_budget': REFERENCE_SELECTION,
                'effective_pair_batch': NUM_GPUS * TRAIN_BATCH_SIZE * GRAD_ACCUM_STEPS,
                'gold_pairs_per_epoch': len(rows), 'selected_pairs': len(selected),
                'steps_per_epoch': math.ceil(len(rows) / (NUM_GPUS * TRAIN_BATCH_SIZE * GRAD_ACCUM_STEPS)),
                'all_28_layers_cross_review_attention': True,
                'max_train_tokens_observed': max(len(e['input_ids']) for v in encoded.values() for e in v),
                'max_eval_prompt_tokens_observed': max_eval_prompt,
                'max_teacher_evidence_block_tokens': max(e['evidence_block_tokens'] for e in encoded['normal']),
                'selected_teacher_blocks_exceeding_eval_cap': sum(
                    e['evidence_block_tokens'] > EVAL['max_new_tokens'] for e in encoded['normal']),
                'k5': k5, 'original_teacher_preferred': not k5['legacy_k5gated_input']}
    # Do not overwrite provenance while a partial run needs inspection, or on cache hits.
    completed = output / 'completed.json'
    started = output / 'training_started.json'
    if completed.exists() and json.loads(completed.read_text()).get('training_key') != key:
        raise ValueError('completed.json belongs to another experiment.')
    finished = output / 'training_finished.json'
    evaluation_recovery = (finished.exists() and
                           json.loads(finished.read_text()).get('training_key') == key and
                           all((output / 'checkpoints' / tag / 'head.pt').is_file()
                               for tag in ('e2.0', 'e2.5', 'e3.0')))
    if started.exists() and not completed.exists() and not evaluation_recovery:
        raise RuntimeError('Partial run found. Preserve artifacts and choose a fresh OUTPUT_DIR; no unsafe implicit resume.')
    output.mkdir(parents=True, exist_ok=True)
    if previous is None or not all((output / name).exists() for name in
                                 ('encoded_pairs.pt', 'tokenizer/tokenizer.json', 'source_spans.meta.json')):
        write_json(output / 'gold_k5_mention_gating.json', k5)
        write_json(output / 'teacher_priority_selection.json', REFERENCE_SELECTION)
        write_span_artifacts(output, rows, spans, span_meta)
        tok.save_pretrained(output / 'tokenizer')
        torch.save(encoded, output / 'encoded_pairs.pt')
        write_json(output / 'reproducibility.json', REPRODUCIBILITY)
        write_json(old, manifest)
    job = {'output_dir': str(output), 'training_key': key, 'resolved_model_revision': revision,
           'tokenizer': token_meta, 'selected_ids': selected}
    write_json(output / 'job.json', job)
    print('PREFLIGHT:', {k: manifest[k] for k in ('training_key', 'gold_pairs_per_epoch',
          'selected_pairs', 'effective_pair_batch', 'steps_per_epoch',
          'max_train_tokens_observed', 'max_eval_prompt_tokens_observed')}, flush=True)
    print('TEACHER EVIDENCE TOKEN BUDGET:', manifest['max_teacher_evidence_block_tokens'],
          'max; selected blocks over generation cap:',
          manifest['selected_teacher_blocks_exceeding_eval_cap'], flush=True)
    return job


class LabelInputRows(nn.Module):
    def __init__(self, base, rows, ids):
        super().__init__()
        self.base, self.rows = base, rows
        self.register_buffer('label_ids', torch.tensor(ids, device=rows.device))

    @property
    def weight(self):
        return self.base.weight

    def forward(self, ids):
        hidden = self.base(ids)
        matches = ids[..., None].eq(self.label_ids)
        replacement = F.embedding(matches.long().argmax(-1), self.rows).to(hidden.dtype)
        return torch.where(matches.any(-1, keepdim=True), replacement, hidden)


class LabelOutputRows(nn.Module):
    def __init__(self, base, rows, ids):
        super().__init__()
        self.base, self.rows = base, rows
        self.register_buffer('label_ids', torch.tensor(ids, device=rows.device))

    @property
    def weight(self):
        return self.base.weight

    def forward(self, hidden):
        logits = self.base(hidden.to(self.base.weight.dtype))
        labels = F.linear(hidden.to(self.rows.dtype), self.rows).to(logits.dtype)
        return logits.index_copy(-1, self.label_ids, labels)


def metric_decision_loss(z, gold):
    """Uniform four-slot mean; masks do not change a component's denominator."""
    z = z.float()
    active = gold.ne(3)
    active_logit = torch.logsumexp(z[:, :3], dim=-1) - z[:, 3]
    presence = F.binary_cross_entropy_with_logits(active_logit, active.float(),
                    pos_weight=z.new_tensor(PRESENCE_POS_WEIGHT), reduction='none')
    target = z.new_tensor(ORDINAL_TARGETS)[gold.clamp_max(2)]
    ordinal = -(target * F.log_softmax(z[:, :3], dim=-1)).sum(-1) * active.float()
    delta = (z[:, :2] - z[:, 2:3]) / SAME_MARGIN_TAU
    margin = torch.logsumexp(torch.cat((torch.zeros_like(delta[:, :1]), delta), -1), -1) * gold.eq(2).float()
    return (presence + ordinal + SAME_MARGIN_WEIGHT * margin).mean()


class CausalEvidenceTraining(nn.Module):
    """One fixed pair / one causal forward. LM head only on supervised target positions."""
    def __init__(self, lm, label_rows, label_ids):
        super().__init__()
        self.lm = lm
        self.label_rows = label_rows
        self.register_buffer('label_ids', torch.tensor(label_ids, device=label_rows.device))

    def forward(self, input_ids, attention_mask, groups, decision_positions, gold_classes):
        base = self.lm.get_base_model()
        hidden = base.model(input_ids=input_ids, attention_mask=attention_mask,
                            use_cache=False, return_dict=True).last_hidden_state
        head = base.get_output_embeddings()
        objectives, logs = [], []
        for bi in range(input_ids.size(0)):
            pos = decision_positions[bi]
            # Exactly four states, before the four atomic Gold labels.
            with torch.autocast('cuda', enabled=False):
                label_z = F.linear(hidden[bi, pos].float(), self.label_rows.float())
                decision = metric_decision_loss(label_z, gold_classes[bi])
            shifted_groups = groups[bi, 1:]
            valid_pos = (shifted_groups >= -1).nonzero(as_tuple=True)[0]
            zero = label_z.float().sum() * 0.0
            evidence_loss, formatting = zero, zero
            if valid_pos.numel():
                from torch.utils.checkpoint import checkpoint
                def chunk_ce(values, targets):
                    return F.cross_entropy(head(values).float(), targets, reduction='none', label_smoothing=0.0)
                ce = torch.cat([checkpoint(chunk_ce, hidden[bi, chunk], input_ids[bi, chunk + 1],
                                           use_reentrant=False) for chunk in valid_pos.split(32)])
                chosen_groups = shifted_groups[valid_pos]
                fmt = chosen_groups.eq(-1)
                if fmt.any():
                    formatting = ce[fmt].mean()
                terms = []
                for ai, a in enumerate(ASPECTS):
                    for side in (0, 1):
                        mask = chosen_groups.eq(ai * 2 + side)
                        if mask.any():
                            terms.append(ASPECT_AUX_WEIGHTS[a] * ce[mask].mean())
                if terms:
                    evidence_loss = torch.stack(terms).mean()
            loss = (LABEL_DECISION_WEIGHT * decision + EVIDENCE_LOSS_WEIGHT * evidence_loss
                    + FORMAT_LOSS_WEIGHT * formatting)
            objectives.append(loss)
            logs.append(torch.stack((decision.detach(), evidence_loss.detach(), formatting.detach())))
        return torch.stack(objectives).mean(), torch.stack(logs).mean(0)


def training_model(job, device):
    tok = AutoTokenizer.from_pretrained(Path(job['output_dir']) / 'tokenizer', use_fast=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    lm = AutoModelForCausalLM.from_pretrained(STUDENT_MODEL, revision=job['resolved_model_revision'],
         quantization_config=quant, torch_dtype=torch.float16, device_map={'': device.index},
         attn_implementation='sdpa')
    if lm.config.num_hidden_layers != 28 or not lm.config.tie_word_embeddings:
        raise ValueError('Expected all 28 Qwen3 layers and tied input/output embeddings.')
    # Derive row initializers before vocabulary resize; deterministic, no random new label vectors.
    init = torch.stack([lm.get_input_embeddings().weight[
                           job['tokenizer']['initialization_pieces'][c]].detach().float().mean(0)
                        for c in CLASS_NAMES])
    # Qwen may reserve unused model vocabulary rows above len(tokenizer); preserve W0's size.
    lm.resize_token_embeddings(max(lm.config.vocab_size, len(tok)), mean_resizing=False)
    lm = prepare_model_for_kbit_training(lm, use_gradient_checkpointing=True,
                                        gradient_checkpointing_kwargs={'use_reentrant': False})
    lm = get_peft_model(lm, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA,
         lora_dropout=LORA_DROPOUT, bias='none', task_type='CAUSAL_LM',
         target_modules=TRAIN['lora_targets']))
    lm.config.use_cache = False
    lm.enable_input_require_grads()
    rows = nn.Parameter(init.to(device))
    ids = job['tokenizer']['label_token_ids']
    base = lm.get_base_model()
    base.set_input_embeddings(LabelInputRows(base.get_input_embeddings(), rows, ids))
    base.set_output_embeddings(LabelOutputRows(base.get_output_embeddings(), rows, ids))
    return CausalEvidenceTraining(lm, rows, ids), tok


def pair_windows(pair_count, world_size, batch_size, accumulation, seed, epoch):
    """Same fixed-pair schedule as V3.8: no sampled duplicate or dropped Gold pair."""
    order = list(range(pair_count))
    random.Random(seed + epoch).shuffle(order)
    micro_size = world_size * batch_size
    window_size = micro_size * accumulation
    return [[order[k:k + micro_size] for k in range(start, min(start + window_size, pair_count), micro_size)]
            for start in range(0, pair_count, window_size)]


def causal_collate(items, pad, device):
    n = max(len(e['input_ids']) for e in items)
    return {
        'input_ids': torch.tensor([e['input_ids'] + [pad] * (n - len(e['input_ids'])) for e in items], device=device),
        'attention_mask': torch.tensor([[1] * len(e['input_ids']) + [0] * (n - len(e['input_ids'])) for e in items], device=device),
        'groups': torch.tensor([e['groups'] + [-2] * (n - len(e['groups'])) for e in items], device=device),
        'decision_positions': torch.tensor([e['decision_positions'] for e in items], device=device),
        'gold_classes': torch.tensor([e['gold_classes'] for e in items], device=device),
    }


def rank0_state(output, key, rank):
    """Only rank 0 touches guards; broadcast decision, then barrier, then any writes."""
    state = None
    if rank == 0:
        state = {'action': 'train', 'error': None}
        for name in ('completed.json', 'training_started.json'):
            path = output / name
            if path.exists():
                rec = json.loads(path.read_text())
                if rec.get('training_key') != key:
                    state = {'action': 'error', 'error': f'{name} fingerprint mismatch'}
                    break
                if name == 'completed.json':
                    state = {'action': 'done' if rec.get('test_evaluated') or not RUN_TEST else 'evaluate',
                             'error': None}
                    break
                finished = output / 'training_finished.json'
                ready = (finished.exists() and json.loads(finished.read_text()).get('training_key') == key
                         and all((output / 'checkpoints' / tag / 'head.pt').is_file()
                                 for tag in ('e2.0', 'e2.5', 'e3.0')))
                state = ({'action': 'evaluate', 'error': None} if ready else
                         {'action': 'error', 'error': 'Partial run exists; use a fresh OUTPUT_DIR.'})
    shared = [state]
    torch.distributed.broadcast_object_list(shared, src=0)
    torch.distributed.barrier()
    if shared[0]['error']:
        raise RuntimeError(shared[0]['error'])
    return shared[0]['action']


def save_clean_adapter(output, tag, core, tok, job, step, exposures):
    path = output / 'checkpoints' / tag
    path.mkdir(parents=True, exist_ok=True)
    core.lm.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
    tok.save_pretrained(path)
    torch.save({'label_rows': core.label_rows.detach().float().cpu(),
                'label_token_ids': job['tokenizer']['label_token_ids']}, path / 'head.pt')
    write_json(path / 'checkpoint_metadata.json', {'training_key': job['training_key'],
               'tag': tag, 'global_step': step, 'pair_exposures': exposures,
               'model_revision': job['resolved_model_revision'], 'tokenizer': job['tokenizer']})


def train_clean(job, rank, world, device):
    output = Path(job['output_dir'])
    encoded = torch.load(output / 'encoded_pairs.pt', map_location='cpu', weights_only=False)
    core, tok = training_model(job, device)
    model = DDP(core, device_ids=[device.index], broadcast_buffers=False, find_unused_parameters=False)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=TRAIN['learning_rate'], weight_decay=WEIGHT_DECAY)
    windows_per_epoch = math.ceil(len(encoded['normal']) / (world * TRAIN_BATCH_SIZE * GRAD_ACCUM_STEPS))
    total_steps = windows_per_epoch * 3
    warmup = max(1, math.ceil(total_steps * TRAIN['warmup_ratio']))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min((s + 1) / warmup,
                   max(0.0, (total_steps - s) / max(1, total_steps - warmup))))
    scaler = torch.amp.GradScaler('cuda', enabled=True)
    step, skipped, exposures = 0, 0, 0
    history = []
    start = time.perf_counter()
    for epoch in range(3):
        model.train()
        windows = pair_windows(len(encoded['normal']), world, TRAIN_BATCH_SIZE, GRAD_ACCUM_STEPS, SEED, epoch)
        # Exact 50/50 swap, deterministic per epoch; selected dropout replaces rather than appends a pair.
        swap_ids = list(range(len(encoded['normal'])))
        random.Random(SEED + 10007 * (epoch + 1)).shuffle(swap_ids)
        swap_set = set(swap_ids[:len(swap_ids) // 2]) if SWAP_AUGMENTATION else set()
        direct_ids = list(job['selected_ids'])
        random.Random(SEED + 20011 * (epoch + 1)).shuffle(direct_ids)
        direct_set = set(direct_ids[:round(len(direct_ids) * SELECTED_DIRECT_DROPOUT)])
        seen = torch.zeros(len(encoded['normal']), device=device, dtype=torch.int32)
        epoch_logs = torch.zeros(4, device=device, dtype=torch.float64)
        midpoint = math.ceil(len(windows) / 2)
        for wi, window in enumerate(windows):
            real_pairs = sum(map(len, window))
            optimizer.zero_grad(set_to_none=True)
            for mi, indices in enumerate(window):
                local = indices[rank * TRAIN_BATCH_SIZE:(rank + 1) * TRAIN_BATCH_SIZE]
                items = []
                for index in local or [0]:
                    direct = encoded['normal'][index]['id'] in direct_set
                    key = ('direct_swapped' if direct else 'swapped') if index in swap_set else ('direct' if direct else 'normal')
                    items.append(encoded[key][index])
                batch = causal_collate(items, tok.pad_token_id, device)
                sync = nullcontext() if mi == len(window) - 1 else model.no_sync()
                with sync:
                    with torch.autocast('cuda', dtype=torch.float16):
                        loss, logs = model(**batch)
                        scaled_loss = loss * (len(local) * world / real_pairs)
                    scaler.scale(scaled_loss).backward()
                if local:
                    seen[local] += 1
                    epoch_logs[:3] += logs.double() * len(local)
                    epoch_logs[3] += len(local)
                del batch, loss, scaled_loss
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            did_skip = scaler.get_scale() < old_scale
            skipped += int(did_skip)
            if not did_skip:
                scheduler.step()
            step += 1
            exposures += real_pairs
            if rank == 0 and (step % TRAIN['logging_steps'] == 0 or wi == len(windows) - 1):
                print(f'e{epoch+1} step={step}/{total_steps} scale={scaler.get_scale()} skipped={skipped}', flush=True)
            tag = ('e2.5' if epoch == 2 and wi + 1 == midpoint else
                   f'e{epoch+1}.0' if wi + 1 == len(windows) else None)
            if tag in ('e2.0', 'e2.5', 'e3.0'):
                torch.distributed.barrier()
                if rank == 0:
                    save_clean_adapter(output, tag, core, tok, job, step, exposures)
                torch.distributed.barrier()
        torch.distributed.all_reduce(seen)
        torch.distributed.all_reduce(epoch_logs)
        if not seen.eq(1).all():
            raise RuntimeError('Fixed-pair schedule must expose every Gold pair exactly once per epoch.')
        if rank == 0:
            history.append({'epoch': epoch + 1, 'global_step': step, 'pair_exposures': exposures,
                            'decision_loss': (epoch_logs[0] / epoch_logs[3]).item(),
                            'evidence_loss': (epoch_logs[1] / epoch_logs[3]).item(),
                            'format_loss': (epoch_logs[2] / epoch_logs[3]).item(),
                            'swapped_pairs': len(swap_set), 'selected_direct_dropout_pairs': len(direct_set),
                            'skipped_updates': skipped, 'elapsed_seconds': time.perf_counter() - start})
            write_json(output / 'history.json', history)
    del model, core, optimizer, scheduler, scaler, parameters, encoded
    gc.collect()
    torch.cuda.empty_cache()
    torch.distributed.barrier()
    if rank == 0:
        write_json(output / 'training_finished.json', {'training_key': job['training_key'],
                   'optimizer_step_attempts': step, 'skipped_updates': skipped,
                   'pair_exposures': exposures})


def exact_fp16_candidate(job, tags, device):
    """W0 + mean(alpha/r * B@A). Never average LoRA A and B separately."""
    from safetensors.torch import load_file
    output = Path(job['output_dir'])
    tok = AutoTokenizer.from_pretrained(output / 'tokenizer', use_fast=True)
    lm = AutoModelForCausalLM.from_pretrained(STUDENT_MODEL, revision=job['resolved_model_revision'],
          torch_dtype=torch.float16, device_map={'': device.index}, attn_implementation='sdpa')
    lm.resize_token_embeddings(max(lm.config.vocab_size, len(tok)), mean_resizing=False)
    adapters, heads = [], []
    for tag in tags:
        path = output / 'checkpoints' / tag
        cfg = json.loads((path / 'adapter_config.json').read_text())
        meta = json.loads((path / 'checkpoint_metadata.json').read_text())
        if meta['training_key'] != job['training_key']:
            raise ValueError('Adapter fingerprint mismatch.')
        if (cfg.get('use_dora') or cfg.get('use_rslora') or cfg.get('rank_pattern')
                or cfg.get('alpha_pattern') or cfg.get('fan_in_fan_out') or cfg.get('modules_to_save')):
            raise ValueError('Only plain fixed-rank linear LoRA is supported by exact soup.')
        state = load_file(str(path / 'adapter_model.safetensors'), device='cpu')
        adapters.append((state, float(cfg['lora_alpha']) / int(cfg['r'])))
        heads.append(torch.load(path / 'head.pt', map_location='cpu', weights_only=True))
    keys = {k for k in adapters[0][0] if k.endswith('.lora_A.weight')}
    if not keys or any({k for k in s if k.endswith('.lora_A.weight')} != keys for s, _ in adapters):
        raise ValueError('Adapter linear layer sets differ.')
    with torch.no_grad():
        for key in sorted(keys):
            name = key.removeprefix('base_model.model.').removesuffix('.lora_A.weight')
            layer = lm.get_submodule(name)
            # Accumulate each exact product in FP32, cast once after the complete delta sum.
            delta = torch.zeros_like(layer.weight, dtype=torch.float32, device=device)
            bkey = key.replace('.lora_A.weight', '.lora_B.weight')
            for state, scale in adapters:
                delta.addmm_(state[bkey].to(device=device, dtype=torch.float32),
                             state[key].to(device=device, dtype=torch.float32), beta=1.0,
                             alpha=scale / len(tags))
            layer.weight.add_(delta.to(layer.weight.dtype))
            del delta
        ids = torch.tensor(job['tokenizer']['label_token_ids'], device=device)
        if any(h['label_token_ids'] != job['tokenizer']['label_token_ids'] for h in heads):
            raise ValueError('Label rows / tokenizer mismatch.')
        merged_rows = torch.stack([h['label_rows'] for h in heads]).mean(0).to(device, torch.float16)
        lm.get_input_embeddings().weight.index_copy_(0, ids, merged_rows)
        lm.get_output_embeddings().weight.index_copy_(0, ids, merged_rows)
    del adapters, heads
    lm.config.use_cache = True
    lm.eval()
    return lm, tok


class CachedBranch:
    """A batched, left-padded decode with a single persistent KV cache."""
    def __init__(self, lm, tok, rows, device):
        self.lm, self.tok, self.device = lm, tok, device
        prompts = [tok.encode(chat_prompt(tok, CLEAN_SYSTEM, clean_prompt(r)), add_special_tokens=False)
                   for r in rows]
        width = max(map(len, prompts))
        ids = torch.tensor([[tok.pad_token_id] * (width - len(p)) + p for p in prompts], device=device)
        self.mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=device)
        self.cache = None
        self.position = 0
        self.feed(ids, initial=True)

    def feed(self, ids, initial=False, token_mask=None):
        if not initial:
            self.mask = torch.cat((self.mask, torch.ones_like(ids) if token_mask is None else token_mask), dim=1)
        positions = self.mask.long().cumsum(-1) - 1
        positions.masked_fill_(self.mask.eq(0), 0)
        positions = positions[:, -ids.size(1):]
        out = self.lm(input_ids=ids, attention_mask=self.mask, position_ids=positions,
                      cache_position=torch.arange(self.position, self.position + ids.size(1), device=self.device),
                      past_key_values=self.cache, use_cache=True, return_dict=True, logits_to_keep=1)
        self.cache = out.past_key_values
        self.logits = out.logits[:, -1].float()
        self.position += ids.size(1)

    def fixed_text(self, text):
        ids = self.tok.encode(text, add_special_tokens=False)
        self.feed(torch.tensor([ids] * self.mask.size(0), device=self.device))

    def generate_evidence(self):
        batch = self.mask.size(0)
        generated = [[] for _ in range(batch)]
        reasons = [None] * batch
        marker = self.tok.encode('<LABELS>\n', add_special_tokens=False)
        for _ in range(EVAL['max_new_tokens']):
            next_values = self.logits.argmax(-1).cpu().tolist()
            live = torch.tensor([r is None for r in reasons], device=self.device, dtype=torch.long)
            for i in range(batch):
                if reasons[i] is not None:
                    next_values[i] = self.tok.pad_token_id
                    continue
                token = next_values[i]
                generated[i].append(token)
                if generated[i][-len(marker):] == marker:
                    reasons[i] = 'labels_boundary'
                    continue
                # Also accept context-dependent tokenization, but never accept a partial marker.
                if re.search(r'<LABELS>\s*\n', self.tok.decode(generated[i][-len(marker)-8:], skip_special_tokens=False)):
                    reasons[i] = 'labels_boundary'
                elif token == self.tok.eos_token_id:
                    reasons[i] = 'early_eos'
                    # A repaired answer continues in this assistant turn; do
                    # not place the premature ChatML turn terminator in cache.
                    next_values[i] = self.tok.pad_token_id
                    live[i] = 0
            # Mask wait tokens before the forward: position_ids and attention remain row-correct.
            self.feed(torch.tensor(next_values, device=self.device)[:, None], token_mask=live[:, None])
            if all(r is not None for r in reasons):
                break
        raw = [self.tok.decode(ids, skip_special_tokens=False) for ids in generated]
        reasons = [r or 'token_cap' for r in reasons]
        # Failed boundaries are retained and audited. Inject only a delimiter, never Teacher/Gold evidence.
        repair = [r != 'labels_boundary' for r in reasons]
        if any(repair):
            suffix = '\n<LABELS>\n'
            # Apply row-specific suffix with padding masked; keep each cache, no second prefill.
            ids = self.tok.encode(suffix, add_special_tokens=False)
            block = torch.full((batch, len(ids)), self.tok.pad_token_id, device=self.device, dtype=torch.long)
            block_mask = torch.zeros_like(block)
            for i in range(batch):
                if repair[i]:
                    block[i] = torch.tensor(ids, device=self.device)
                    block_mask[i] = 1
            self.feed(block, token_mask=block_mask)
        return raw, reasons


@torch.inference_mode()
def synchronized_prediction(lm, tok, rows, device):
    forward = CachedBranch(lm, tok, [review_query(r) for r in rows], device)
    raw12, reason12 = forward.generate_evidence()
    reverse = CachedBranch(lm, tok, [review_query(r, swap=True) for r in rows], device)
    raw21, reason21 = reverse.generate_evidence()
    class_ids = torch.tensor([tok.convert_tokens_to_ids(c) for c in CLASS_NAMES], device=device)
    swap = torch.tensor(SWAP_CLASS, device=device)
    predictions = [[] for _ in rows]
    decision_logits = []
    decision_ties = []
    for ai, aspect in enumerate(ASPECTS):
        # Grammar is deterministic; only the four semantic decisions are sampled (greedy).
        prefix = (' ' if ai else '') + aspect + '='
        forward.fixed_text(prefix)
        reverse.fixed_text(prefix)
        z12 = forward.logits.index_select(-1, class_ids)
        z21 = reverse.logits.index_select(-1, class_ids).index_select(-1, swap)
        avg = 0.5 * (z12 + z21)
        choice = avg.argmax(-1)
        # Orientation cannot break an exact R1/R2 tie. Resolve this exceptional case as SAME.
        tied_preference = avg[:, 0].eq(avg[:, 1]) & avg[:, 0].eq(avg.max(-1).values)
        choice = torch.where(tied_preference, torch.full_like(choice, 2), choice)
        decision_ties.append(tied_preference.cpu().tolist())
        decision_logits.append(avg.cpu().tolist())
        for i, yi in enumerate(choice.cpu().tolist()):
            predictions[i].append(f'{aspect}={CLASS_NAMES[yi]}')
        # Both histories condition on the same canonical decision, expressed in their own orientation.
        forward.feed(class_ids[choice, None])
        reverse.feed(class_ids[swap[choice], None])
    records = [{'id': r['id'], 'sample_hash': r['sample_hash'], 'reviewer': r['profileName'],
                'prediction': ' '.join(predictions[i]), 'raw_12': raw12[i], 'raw_21': raw21[i],
                'evidence_cap_12': reason12[i] == 'token_cap', 'evidence_cap_21': reason21[i] == 'token_cap',
                'evidence_stop_12': reason12[i], 'evidence_stop_21': reason21[i],
                'evidence_format_12': evidence_format_ok(raw12[i]),
                'evidence_format_21': evidence_format_ok(raw21[i]),
                'label_logits': [step[i] for step in decision_logits],
                'symmetric_preference_ties': [step[i] for step in decision_ties]}
               for i, r in enumerate(rows)]
    del forward, reverse
    return records


def evidence_format_ok(text):
    head = text.split('<LABELS>', 1)[0].strip()
    lines = head.splitlines()
    return ('<LABELS>\n' in text and len(lines) == 5 and lines[0] == '<EVIDENCE>' and
            all(line.startswith(a + ': Review 1: ') and ' | Review 2: ' in line
                for a, line in zip(ASPECTS, lines[1:])))


def evaluate_clean_candidate(lm, tok, job, tag, split, rank, world, device):
    rows = prepared[split]
    local_rows = rows[rank::world]
    records = []
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    for start_index in range(0, len(local_rows), EVAL['batch_size']):
        records.extend(synchronized_prediction(lm, tok,
                       local_rows[start_index:start_index + EVAL['batch_size']], device))
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    gathered = [None] * world
    torch.distributed.all_gather_object(gathered, {'records': records, 'seconds': seconds})
    result = None
    if rank == 0:
        records = sorted([r for part in gathered for r in part['records']], key=lambda r: r['id'])
        if [r['id'] for r in records] != [r['id'] for r in rows]:
            raise ValueError('Inference sharding lost/duplicated a held-out pair.')
        predictions = [r['prediction'] for r in records]
        metrics = score_predictions(rows, predictions)
        elapsed = max(p['seconds'] for p in gathered)
        result = {'checkpoint': tag, 'split': split, 'metrics': metrics, 'seconds': elapsed,
                  'pairs_per_second': len(rows) / elapsed,
                  'evidence_capped_branches': sum(r['evidence_cap_12'] + r['evidence_cap_21'] for r in records),
                  'invalid_evidence_branches': sum(not r['evidence_format_12'] for r in records)
                                               + sum(not r['evidence_format_21'] for r in records),
                  'early_eos_branches': sum(r['evidence_stop_12'] == 'early_eos' for r in records)
                                        + sum(r['evidence_stop_21'] == 'early_eos' for r in records),
                  'symmetric_preference_tie_slots': sum(sum(r['symmetric_preference_ties']) for r in records),
                  'training_key': job['training_key']}
        output = Path(job['output_dir'])
        write_json(output / f'{split}_{tag}_metrics.json', result)
        with (output / f'{split}_{tag}_predictions.jsonl').open('w') as handle:
            for row, record in zip(rows, records):
                handle.write(json.dumps({**record, 'gold': row['gold']}, ensure_ascii=False) + '\n')
        with (output / f'{split}_{tag}_generated_evidence.jsonl').open('w') as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + '\n')
        print(split, tag, 'Macro-Class F1:', metrics['f1_macro_class'],
              '| seconds:', round(elapsed, 2), '| capped:', result['evidence_capped_branches'], flush=True)
    return result


def reviewer_bootstrap(output, candidate_tags):
    """Paired reviewer-clustered resampling with multiplicity, B=1000."""
    import numpy as np
    rows = prepared['val']
    reviewers = sorted({r['profileName'] for r in rows})
    if len(reviewers) != 42:
        raise ValueError(f'Expected 42 Val reviewers, found {len(reviewers)}.')
    true = [parse_labels(r['gold']) for r in rows]
    preds = {}
    for tag in candidate_tags:
        records = [json.loads(line) for line in (output / f'val_{tag}_predictions.jsonl').read_text().splitlines()]
        if [r['sample_hash'] for r in records] != [r['sample_hash'] for r in rows]:
            raise ValueError('Paired bootstrap prediction identity mismatch.')
        preds[tag] = [parse_labels(r['prediction']) for r in records]
    # Cluster confusion counts make all B replicates exact without repeatedly parsing 420 rows.
    matrices = {}
    semantic_values = (1, -1, 0, None)
    for tag, pred in preds.items():
        counts = np.zeros((42, 4, 4), dtype=np.int64)
        reviewer_index = {r: i for i, r in enumerate(reviewers)}
        for row, gold, guess in zip(rows, true, pred):
            for a in ASPECTS:
                counts[reviewer_index[row['profileName']], semantic_values.index(gold[a]),
                       semantic_values.index(guess[a])] += 1
        matrices[tag] = counts
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, 42, size=(BOOTSTRAP_REPLICATES, 42))
    samples = {}
    for tag, counts in matrices.items():
        cm = counts[draws].sum(1)
        tp = np.diagonal(cm, axis1=1, axis2=2)[:, :3]
        fp = cm[:, :, :3].sum(1) - tp
        fn = cm[:, :3, :].sum(2) - tp
        den = 2 * tp + fp + fn
        samples[tag] = np.divide(2 * tp, den, out=np.zeros_like(tp, dtype=float), where=den > 0).mean(1)
    comparisons = []
    for i, left in enumerate(candidate_tags):
        for right in candidate_tags[i + 1:]:
            delta = samples[right] - samples[left]
            rec = {'left': left, 'right': right, 'delta': 'right_minus_left',
                   'ci95': np.quantile(delta, [0.025, 0.975]).tolist(),
                   'bootstrap_probability_delta_positive': float((delta > 0).mean())}
            comparisons.append(rec)
            print('REVIEWER PAIRED BOOTSTRAP:', rec, flush=True)
    write_json(output / 'validation_reviewer_paired_bootstrap.json',
               {'reviewers': 42, 'B': BOOTSTRAP_REPLICATES, 'seed': SEED,
                'metric': 'f1_macro_class', 'comparisons': comparisons})


def run_clean_worker(job):
    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    torch.distributed.init_process_group('nccl', timeout=datetime.timedelta(minutes=90))
    output = Path(job['output_dir'])
    try:
        if world != 2 or NUM_GPUS != 2:
            raise ValueError('This notebook requires two T4 workers.')
        action = rank0_state(output, job['training_key'], rank)
        if action == 'done':
            if rank == 0:
                print('COMPLETED: matching training/evaluation artifacts already exist.', flush=True)
            return
        if action == 'train':
            if rank == 0:
                write_json(output / 'training_started.json', {'training_key': job['training_key'],
                           'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})
            torch.distributed.barrier()
            train_clean(job, rank, world, device)
        tags = ['e2.0', 'e2.5', 'e3.0', 'soup']
        history = []
        for tag in tags:
            sources = ['e2.0', 'e2.5', 'e3.0'] if tag == 'soup' else [tag]
            lm, tok = exact_fp16_candidate(job, sources, device)
            result = evaluate_clean_candidate(lm, tok, job, tag, 'val', rank, world, device)
            if rank == 0:
                history.append(result)
            del lm, tok
            gc.collect()
            torch.cuda.empty_cache()
            torch.distributed.barrier()
        best = None
        if rank == 0:
            best = max(history, key=lambda h: h['metrics']['f1_macro_class'])['checkpoint']
            write_json(output / 'validation_history.json', history)
            reviewer_bootstrap(output, tags)
            write_json(output / 'best_checkpoint.json', {'checkpoint': best,
                       'criterion': 'validation f1_macro_class only', 'training_key': job['training_key'],
                       'merge': 'W0_fp16 + mean(alpha/r * B@A) in FP32; average trained tied label rows'})
        shared = [best]
        torch.distributed.broadcast_object_list(shared, src=0)
        best = shared[0]
        sources = ['e2.0', 'e2.5', 'e3.0'] if best == 'soup' else [best]
        lm, tok = exact_fp16_candidate(job, sources, device)
        if RUN_TEST:
            evaluate_clean_candidate(lm, tok, job, 'best', 'test', rank, world, device)
        if rank == 0:
            lm.save_pretrained(output / 'merged_fp16_best', safe_serialization=True)
            tok.save_pretrained(output / 'merged_fp16_best')
            write_json(output / 'completed.json', {'training_key': job['training_key'],
                       'best_checkpoint': best, 'test_evaluated': RUN_TEST,
                       'merged_model': 'merged_fp16_best', 'validation_candidates': tags})
        torch.distributed.barrier()
    finally:
        torch.distributed.destroy_process_group()


def launch_evidence_first_clean(api):
    roles = ('settings', 'prompts', 'setup', 'data', 'metrics', 'baseline_helpers', 'source_spans', 'evidence_first_clean')
    sources = api['WORKER_CELLS']
    if not all(role in sources for role in roles):
        raise ValueError('Run all cells in order to capture the standalone worker.')
    hashes = {role: hashlib.sha256(sources[role].encode()).hexdigest() for role in roles if role != 'settings'}
    job = prepare_clean_job(hashes)
    if PREPARE_ONLY:
        return job
    output = Path(job['output_dir'])
    script = output / 'evidence_first_clean_worker.py'
    script.write_text('\n\n'.join(sources[role] for role in roles) +
                      "\nif __name__ == '__main__':\n    run_clean_worker(json.loads(Path(sys.argv[1]).read_text()))\n")
    # Syntax validation only; no execution during worker construction.
    compile(script.read_text(), str(script), 'exec')
    env = os.environ.copy()
    for key in ('LOCAL_RANK', 'RANK', 'WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT'):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES='0,1', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1')
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
               str(script), str(output / 'job.json')]
    with (output / 'train.log').open('a') as log:
        process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line)
            log.flush()
        code = process.wait()
    if code:
        raise RuntimeError(f'torchrun failed with exit {code}; see {output / "train.log"}.')
    return job
