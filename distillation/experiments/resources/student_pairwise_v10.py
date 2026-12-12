"""V10: shared Qwen scorer for independent reviews + evidence distillation.

Embedded with the existing SUDO adapters/helpers by build_pairwise_v10.py.
No Teacher text from the query is visible to the score/presence heads.
"""
import contextlib
import copy
import gc
import hashlib
import itertools
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CLASS_NAMES = ['R1', 'R2', 'SAME', 'MISSING']
CLASS_TO_NUMERIC = [1, -1, 0, None]
ASPECT_ORDER = ['appearance', 'aroma', 'palate', 'taste']
V10_SCHEMA = 'sudo-independent-review-scorer-v10-1'


def v10_messages(review, cfg):
    messages = [{'role': 'system', 'content': V10_SYSTEM}]
    examples = cfg['fewshot_examples'][:cfg['fewshot']['n']] if cfg['fewshot']['enabled'] else []
    for demo in examples:
        evidence = '\n'.join(f'{a}: {demo["evidence"][a]}' for a in ASPECT_ORDER)
        scores = ' '.join(f'{a}={demo["scores"][a] if demo["scores"][a] is not None else "NONE"}'
                          for a in ASPECT_ORDER)
        messages += [{'role': 'user', 'content': 'Review:\n' + demo['review']},
                     {'role': 'assistant', 'content': evidence + '\nManual reference scores: ' + scores}]
    messages.append({'role': 'user', 'content': 'Review:\n' + str(review)
                     + '\n\nAspect queries:\nappearance:\naroma:\npalate:\ntaste:'
                     + '\nReturn only the four evidence lines.'})
    return messages


def v10_encode_side(tokenizer, review, cfg, supervision=None, mentions=None, side=0):
    prompt = tokenizer.apply_chat_template(v10_messages(review, cfg), tokenize=False,
                 add_generation_prompt=True, enable_thinking=False)
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded['input_ids'], encoded['offset_mapping']
    if len(ids) > cfg['max_input_tokens']:
        raise ValueError(f'V10 full single-review prompt has {len(ids)} tokens > '
                         f'{cfg["max_input_tokens"]}. Raise cap or reduce few-shot; no truncation.')
    anchor = prompt.rindex('Aspect queries:\n')
    queries = []
    for a in ASPECT_ORDER:
        end = prompt.index(a + ':', anchor) + len(a)
        hits = [i for i, (lo, hi) in enumerate(offsets) if lo < end and hi >= end]
        if len(hits) != 1:
            raise ValueError(f'Cannot align full-tokenized query {a}: {hits}')
        queries.append(hits[0])
    target = ''; spans = []
    if supervision is not None:
        for ai, a in enumerate(ASPECT_ORDER):
            ev = str(supervision[a][f'review_{side + 1}']).strip()
            # K5-positive sides with Teacher NONE are not valid NONE supervision.
            valid = not (mentions is not None and mentions[ai][side] and ev.upper() == 'NONE')
            line = f'{a}: {ev}' + ('\n' if ai < 3 else '')
            spans.append((len(target), len(target) + len(line), ai, valid))
            target += line
    # Tokenize the WHOLE sequence; never infer a target boundary by adding lengths
    # from independently tokenized strings (subword boundary mismatch).
    full = tokenizer(prompt + target, add_special_tokens=False, return_offsets_mapping=True)
    if full['input_ids'][:len(ids)] != ids:
        raise ValueError('Chat/target tokenization changed the prompt prefix; inspect alignment.')
    groups = [-1] * len(full['input_ids'])
    for j, (lo, hi) in enumerate(full['offset_mapping']):
        if lo < len(prompt) or hi <= len(prompt):
            continue
        start, end = lo - len(prompt), hi - len(prompt)
        for left, right, ai, valid in spans:
            if valid and left <= start and end <= right:
                groups[j] = ai
                break
    if target:
        if tokenizer.eos_token_id is None:
            raise ValueError('Tokenizer must have EOS for evidence supervision.')
        full['input_ids'].append(tokenizer.eos_token_id)
        # End-of-response is taught only when the entire response is eligible.
        groups.append(3 if all(s[3] for s in spans) else -1)
    if len(full['input_ids']) > cfg['max_train_tokens']:
        raise ValueError(f'V10 total tokens {len(full["input_ids"])} > {cfg["max_train_tokens"]}; no truncation.')
    return {'input_ids': full['input_ids'], 'evidence_groups': groups, 'queries': queries,
            'prompt_length': len(ids), 'prompt': prompt, 'target': target}


def v10_encode_pairs(tokenizer, rows, cfg, supervision=None):
    encoded = []
    for row in rows:
        sup = (supervision or {}).get(row['id'])
        sides = [v10_encode_side(tokenizer, row[f'reviewText_{s+1}'], cfg, sup,
                                row.get('gold_k5_mentions'), s) for s in range(2)]
        encoded.append({'id': row['id'], 'sides': sides,
                        'labels': [CLASS_NAMES.index(row['gold_labels'][a]) for a in ASPECT_ORDER],
                        'mentions': row.get('gold_k5_mentions'), 'selected': sup is not None})
    return encoded


class V10Collator:
    def __init__(self, pad):
        self.pad = pad

    def __call__(self, examples, pair_weights=None):
        sides = [s for ex in examples for s in ex['sides']]
        length = max(len(s['input_ids']) for s in sides)
        ids = torch.full((len(sides), length), self.pad, dtype=torch.long)
        mask = torch.zeros_like(ids)
        groups = torch.full_like(ids, -1)
        for i, s in enumerate(sides):
            n = len(s['input_ids'])
            ids[i, :n] = torch.tensor(s['input_ids']); mask[i, :n] = 1
            groups[i, :n] = torch.tensor(s['evidence_groups'])
        mention = [ex['mentions'] if ex['mentions'] is not None else [[-1, -1]] * 4 for ex in examples]
        return {'input_ids': ids, 'attention_mask': mask, 'evidence_groups': groups,
                'query_positions': torch.tensor([s['queries'] for s in sides]),
                'prompt_lengths': torch.tensor([s['prompt_length'] for s in sides]),
                'labels': torch.tensor([ex['labels'] for ex in examples]),
                'mentions': torch.tensor(mention, dtype=torch.float32),
                'pair_weight': torch.tensor(pair_weights if pair_weights is not None else [1.] * len(examples))}


class V10Heads(nn.Module):
    def __init__(self, hidden_size, initial_gap):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.scorer = nn.Linear(hidden_size, 1, bias=False)
        self.presence = nn.Linear(hidden_size, 1)
        self.half_gap_raw = nn.Parameter(torch.full((4,), math.log(math.expm1(initial_gap))))
        nn.init.normal_(self.scorer.weight, std=0.01 / math.sqrt(hidden_size))
        nn.init.normal_(self.presence.weight, std=0.01 / math.sqrt(hidden_size))
        nn.init.constant_(self.presence.bias, 1.5)

    def forward(self, hidden):
        x = self.norm(hidden.float())
        return self.scorer(x).squeeze(-1), self.presence(x).squeeze(-1)


class V10Model(nn.Module):
    def __init__(self, backbone, cfg):
        super().__init__()
        self.backbone = backbone
        self.head = V10Heads(backbone.config.hidden_size, cfg['ranking']['initial_half_gap'])
        self.lm_chunk = cfg['train']['lm_chunk_tokens']

    def forward(self, input_ids, attention_mask, query_positions, prompt_lengths,
                evidence_groups, **unused):
        if torch.any(query_positions >= prompt_lengths[:, None]):
            raise ValueError('Score readout must precede all query Teacher evidence.')
        # Run the Qwen transformer without materializing full-sequence vocabulary logits.
        transformer = self.backbone.get_base_model().model
        hidden = transformer(input_ids=input_ids, attention_mask=attention_mask,
                             use_cache=False, return_dict=True).last_hidden_state
        idx = torch.arange(len(hidden), device=hidden.device)[:, None]
        query_hidden = hidden[idx, query_positions]
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            scores, presence = self.head(query_hidden)
            scores = scores.reshape(-1, 2, 4)
            presence = presence.reshape(-1, 2, 4)
            delta = scores[:, 0] - scores[:, 1]
            # A fixed-temperature, centered Rao-Kupper model. No pair-dependent
            # center: swapping reviews exactly negates delta at deterministic eval.
            gap = F.softplus(self.head.half_gap_raw) + 1e-4
            lp1 = F.logsigmoid(delta - gap)
            lp2 = F.logsigmoid(-delta - gap)
            lps = F.logsigmoid(delta + gap) + F.logsigmoid(-delta + gap) + log1mexp(-2 * gap)
            active = F.logsigmoid(presence).sum(1).clamp(max=-1e-7)
            missing = log1mexp(active)
            log_probs = torch.stack((active + lp1, active + lp2, active + lps, missing), -1)
        ev_losses = hidden.new_zeros((len(hidden) * 4,), dtype=torch.float32)
        ev_counts = torch.zeros_like(ev_losses)
        # Position j-1 predicts target token j; demos/prompt/pad never enter CE.
        seq, pos = torch.where(evidence_groups[:, 1:] >= 0)
        groups = evidence_groups[seq, pos + 1]
        bins = seq * 4 + groups
        targets = input_ids[seq, pos + 1]
        selected_hidden = hidden[seq, pos]
        lm_head = self.backbone.get_output_embeddings()
        for start in range(0, len(seq), self.lm_chunk):
            stop = start + self.lm_chunk
            h, target = selected_hidden[start:stop], targets[start:stop]
            def token_ce(states, labels):
                return F.cross_entropy(lm_head(states).float(), labels, reduction='none')
            # Recompute vocabulary logits during backward instead of retaining all
            # vocabulary-sized tensors for every evidence token in both branches.
            if self.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                ce = checkpoint(token_ce, h, target, use_reentrant=False)
            else:
                ce = token_ce(h, target)
            ev_losses = ev_losses.index_add(0, bins[start:stop], ce)
            ev_counts = ev_counts.index_add(0, bins[start:stop], torch.ones_like(ce))
        # Keep a gradient path for all adapter/head parameters in no-aux batches.
        ev_losses = ev_losses + hidden.sum() * 0.0
        return {'log_probs': log_probs, 'scores': scores, 'delta': delta, 'presence': presence,
                'gap': gap, 'ev_sum': ev_losses.reshape(-1, 2, 4),
                'ev_count': ev_counts.reshape(-1, 2, 4)}


def v10_losses(result, batch, cfg):
    ce = F.nll_loss(result['log_probs'].flatten(0, 1), batch['labels'].flatten(),
                    reduction='none').reshape(-1, 4)
    count = result['ev_count']; valid = count > 0
    ev_by_group = result['ev_sum'] / count.clamp_min(1)
    # Every selected side/aspect gets equal weight, regardless of target length.
    ev = (ev_by_group * valid).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)
    side_gold = batch['mentions'].transpose(1, 2)
    known = side_gold >= 0
    side = F.binary_cross_entropy_with_logits(result['presence'], side_gold.clamp(0, 1), reduction='none')
    side = (side * known).sum((1, 2)) / known.sum((1, 2)).clamp_min(1)
    total = ce.mean(1) + cfg['evidence_loss_weight'] * ev + cfg['ranking']['side_presence_weight'] * side
    return total, ce, ev, side


def v10_load_model(cfg, device, checkpoint=None):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    seeded(cfg['seed'])
    dtype = compute_dtype()
    quant = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
             bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype) if cfg['quant_4bit'] else None)
    backbone = AutoModelForCausalLM.from_pretrained(cfg['student_model'], revision=cfg['model_revision'],
                quantization_config=quant, torch_dtype=dtype, device_map={'': device.index},
                attn_implementation='sdpa')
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
        t = cfg['train']
        backbone = get_peft_model(backbone, LoraConfig(task_type='CAUSAL_LM', r=t['lora_r'],
            lora_alpha=t['lora_alpha'], lora_dropout=t['lora_dropout'], bias='none', target_modules=t['lora_targets']))
    backbone.enable_input_require_grads()
    model = V10Model(backbone, cfg)
    model.head.to(device=device, dtype=torch.float32)
    if checkpoint:
        model.head.load_state_dict(torch.load(Path(checkpoint)/'head.pt', map_location=device, weights_only=True))
    return model


def v10_optimizer(model, cfg):
    t = cfg['train']; groups = []
    for group, lr in [('lora', t['learning_rate']), ('head', t['head_learning_rate']),
                      ('threshold', t['threshold_learning_rate'])]:
        for decay in (False, True):
            params = []
            for name, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                tag = 'threshold' if 'half_gap_raw' in name else 'head' if name.startswith('head.') else 'lora'
                use_decay = p.ndim > 1 and 'norm' not in name.lower()
                if tag == group and use_decay == decay:
                    params.append(p)
            if params:
                groups.append({'params': params, 'lr': lr, 'weight_decay': t['weight_decay'] if decay else 0.0})
    return torch.optim.AdamW(groups)


def v10_prediction(pred):
    return ' '.join(f'{a}={CLASS_NAMES[int(k)]}' for a, k in zip(ASPECT_ORDER, pred))


@torch.no_grad()
def v10_evaluate(model, encoded, rows, cfg, device, rank, world, name):
    model = unwrapped(model); model.eval(); local = []; started = time.monotonic()
    collate = V10Collator(cfg['pad_token_id'])
    shard = list(range(rank, len(rows), world)); size = cfg['eval']['batch_size']
    torch.cuda.reset_peak_memory_stats(device)
    for start in range(0, len(shard), size):
        indices = shard[start:start+size]
        # Held-out encodings contain ONLY prompts, never Teacher target tokens.
        examples = [encoded[i] for i in indices]
        if any(s['target'] for e in examples for s in e['sides']):
            raise ValueError('Teacher evidence found in held-out input.')
        batch = {k: v.to(device) for k, v in collate(examples).items()}
        with autocast_context(device):
            out = model(**batch)
        ce = F.nll_loss(out['log_probs'].flatten(0, 1), batch['labels'].flatten(),
                       reduction='none').reshape(-1, 4)
        predictions = out['log_probs'].argmax(-1).tolist()
        for j, i in enumerate(indices):
            local.append({'index': i, 'id': rows[i]['id'], 'sample_hash': rows[i]['sample_hash'],
                'prediction': v10_prediction(predictions[j]), 'pred_ids': predictions[j], 'gold': rows[i]['gold'],
                'scores_review_1': out['scores'][j, 0].tolist(), 'scores_review_2': out['scores'][j, 1].tolist(),
                'delta': out['delta'][j].tolist(), 'probabilities': out['log_probs'][j].exp().tolist(),
                'side_presence': out['presence'][j].sigmoid().tolist(), 'label_ce': ce[j].tolist()})
    records = sorted([r for part in gather(local) for r in part], key=lambda x: x['index'])
    if [r['index'] for r in records] != list(range(len(rows))):
        raise ValueError('Held-out shard join lost or duplicated pairs.')
    metrics = score_predictions(rows, [r['prediction'] for r in records])
    metrics.update(gold_label_ce=float(np.mean([r['label_ce'] for r in records])),
        inference={'seconds': time.monotonic()-started, 'world_size': world,
                   'peak_allocated_gb_per_rank': [v for part in gather([torch.cuda.max_memory_allocated(device)/2**30]) for v in part]},
        architecture=V10_SCHEMA, half_gap=out['gap'].tolist(), teacher_input=False)
    if rank == 0:
        root = Path(cfg['output_dir'])
        dump_json(root/f'{name}_metrics.json', metrics)
        dump_jsonl(root/f'{name}_predictions.jsonl', records)
        print(f'{name}: F1={metrics["f1_macro_class"]:.6f}; Exact={metrics["pair_exact_match_accuracy"]:.6f}', flush=True)
    return metrics


def v10_save(model, tokenizer, cfg, epoch, step, metric):
    path = Path(cfg['output_dir'])/'checkpoint-best'
    path.mkdir(parents=True, exist_ok=True)
    model = unwrapped(model)
    model.backbone.save_pretrained(path, safe_serialization=True)
    tokenizer.save_pretrained(path)
    torch.save(model.head.state_dict(), path/'head.pt')
    dump_json(path/'checkpoint_metadata.json', {'schema': V10_SCHEMA, 'epoch': epoch,
        'successful_optimizer_updates': step, 'validation_f1': metric['f1_macro_class'],
        'training_key': cfg['training_key'], 'model_revision': cfg['model_revision'],
        'class_order': CLASS_NAMES, 'aspect_order': ASPECT_ORDER, 'config': cfg})


@torch.no_grad()
def v10_generate_evidence(model, tokenizer, cfg, encoded, rows, split):
    """Qualitative outputs only. They never alter scores or label metrics."""
    model.eval(); count = min(cfg['eval']['generate_evidence_pairs'], len(rows))
    chosen = sorted(random.Random(cfg['seed']).sample(range(len(rows)), count))
    records = []
    backbone = model.backbone
    for i in chosen:
        generated = []
        for s in encoded[i]['sides']:
            ids = torch.tensor([s['input_ids'][:s['prompt_length']]], device=next(model.head.parameters()).device)
            with autocast_context(ids.device):
                out = backbone.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                    max_new_tokens=cfg['eval']['max_new_tokens'], pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id, use_cache=True)
            generated.append(tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
        records.append({'id': rows[i]['id'], 'sample_hash': rows[i]['sample_hash'],
                        'review_1_evidence': generated[0], 'review_2_evidence': generated[1],
                        'split': split, 'teacher_input': False, 'affects_label_metrics': False})
    dump_jsonl(Path(cfg['output_dir'])/f'{split}_generated_evidence.jsonl', records)


def v10_worker(cfg, reference):
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    from torch.nn.parallel import DistributedDataParallel
    rank, world, device = distributed_context(cfg['num_gpus'])
    seeded(cfg['seed']); root = Path(cfg['output_dir']); root.mkdir(parents=True, exist_ok=True)
    revisions = [None]
    if rank == 0:
        revisions[0] = HfApi().model_info(cfg['student_model']).sha
    if world > 1:
        torch.distributed.broadcast_object_list(revisions, src=0)
    cfg['model_revision'] = revisions[0]
    tokenizer = AutoTokenizer.from_pretrained(cfg['student_model'], revision=cfg['model_revision'], use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    cfg['pad_token_id'] = tokenizer.pad_token_id
    prepared, supervision = prepare_data(cfg, reference)
    if not prepared['train'] or not prepared['val']:
        raise ValueError('V10 requires nonempty train and validation splits.')
    train_encoded = v10_encode_pairs(tokenizer, prepared['train'], cfg, supervision)
    val_encoded = v10_encode_pairs(tokenizer, prepared['val'], cfg)
    # Test data is encoded/evaluated only AFTER checkpoint selection.
    identity = {k: v for k, v in cfg.items() if k not in ('run_test', 'eval', 'output_dir', 'pad_token_id')}
    cfg['training_key'] = digest(identity)
    if rank == 0:
        metadata = {'schema': V10_SCHEMA, 'config': cfg, 'gold_pairs': len(train_encoded),
            'selected_evidence_pairs': len(supervision), 'review_sequences_per_epoch': 2*len(train_encoded),
            'examples_are_original_pairs': True, 'no_query_teacher_in_score_input': True,
            'fewshot_scores_are_synthetic': True, 'fewshot_scores_are_loss_targets': False,
            'input_tokens_max': max(s['prompt_length'] for e in train_encoded+val_encoded for s in e['sides']),
            'total_tokens_max': max(len(s['input_ids']) for e in train_encoded for s in e['sides']),
            'devices': [torch.cuda.get_device_name(i) for i in range(world)], 'compute_dtype': str(compute_dtype())}
        by_review = defaultdict(set)
        for ex in train_encoded:
            for s in ex['sides']:
                if s['target']:
                    by_review[digest(s['prompt'])].add(s['target'])
        metadata['selected_unique_review_prompts'] = len(by_review)
        metadata['review_prompts_with_multiple_teacher_targets'] = sum(len(v)>1 for v in by_review.values())
        dump_json(root/'run_setup.json', metadata)
        dump_json(root/'fewshot_examples.json', cfg['fewshot_examples'])
        print('V10 PREFLIGHT:', json.dumps({k:v for k,v in metadata.items() if k not in ('config','devices')}), flush=True)
        for i, e in enumerate(train_encoded[:cfg['eval']['print_samples']]):
            print(f'PAIR {e["id"]} SCORE INPUT (single review):\n{e["sides"][0]["prompt"]}', flush=True)
            print('Teacher TARGET, masked from score input:\n'+e['sides'][0]['target'], flush=True)
    completed = root/'completed.json'
    if completed.exists():
        previous = json.loads(completed.read_text())
        if previous['training_key'] != cfg['training_key']:
            raise ValueError('OUTPUT_DIR belongs to another training configuration; choose a new OUTPUT_DIR.')
        model = v10_load_model(cfg, device, root/'checkpoint-best')
        if rank == 0:
            print('Reusing completed V10 training; evaluation options do not retrain.', flush=True)
        history = previous['history']; step = previous['successful_updates']; best = previous['best_validation_f1']
    else:
        # Do not silently overwrite/restart a partial run under the same identity.
        started_path = root/'training_started.json'
        if started_path.exists():
            raise RuntimeError('Partial V10 training exists. Preserve it and use a fresh OUTPUT_DIR; exact resume is not implemented.')
        if rank == 0:
            dump_json(started_path, {'training_key': cfg['training_key'], 'config': cfg})
        sync()
        model = v10_load_model(cfg, device)
        optimizer = v10_optimizer(model, cfg); t = cfg['train']
        windows = accumulation_windows(len(train_encoded), world, t['batch_size'], t['gradient_accumulation'])
        total_steps = len(windows)*t['epochs']
        scheduler = get_linear_schedule_with_warmup(optimizer, round(total_steps*t['warmup_ratio']), total_steps)
        scaler = torch.amp.GradScaler('cuda', enabled=compute_dtype()==torch.float16)
        wrapped = DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False,
                   find_unused_parameters=False) if world > 1 else model
        collate = V10Collator(tokenizer.pad_token_id)
        best = -1.; history = []; step = 0; attempted = 0; skipped = 0
        if rank == 0:
            dump_json(root/'budget.json', {'pairs_per_epoch': len(train_encoded), 'world_size': world,
                'effective_pair_batch': world*t['batch_size']*t['gradient_accumulation'],
                'planned_optimizer_updates': total_steps, 'updates_per_epoch': len(windows),
                'synthetic_demos_are_context_only': True, 'warmup_updates': round(total_steps*t['warmup_ratio'])})
        for epoch in range(1, t['epochs']+1):
            wrapped.train(); optimizer.zero_grad(set_to_none=True); started = time.monotonic()
            slots = epoch_slots(len(train_encoded), world, rank, t['batch_size'], cfg['seed'], epoch)
            batches = [slots[i:i+t['batch_size']] for i in range(0, len(slots), t['batch_size'])]
            stats = torch.zeros(5, device=device, dtype=torch.float64); events = []; grad_first = None
            first_score_gradients = None
            for bi, indices in enumerate(batches):
                window = bi//t['gradient_accumulation']
                finish = (bi+1) % t['gradient_accumulation']==0 or bi+1==len(batches)
                examples = [train_encoded[i if i is not None else 0] for i in indices]
                weights = [1. if i is not None else 0. for i in indices]
                batch = {k:v.to(device) for k,v in collate(examples, weights).items()}
                context = wrapped.no_sync() if world > 1 and not finish else contextlib.nullcontext()
                with context:
                    with autocast_context(device):
                        result = wrapped(**batch)
                        total, ce, ev, side = v10_losses(result, batch, cfg)
                        loss = (total * batch['pair_weight']).sum()*world/windows[window]
                    if first_score_gradients is None:
                        result['scores'].retain_grad()
                    scaler.scale(loss).backward()
                    if first_score_gradients is None:
                        g = result['scores'].grad.detach().float() / scaler.get_scale()
                        first_score_gradients = {'review_1_l2': float(g[:, 0].norm()),
                            'review_2_l2': float(g[:, 1].norm()), 'finite': bool(torch.isfinite(g).all())}
                stats += torch.stack(((ce.mean(1)*batch['pair_weight']).sum(),
                         (ev*batch['pair_weight']).sum(), (side*batch['pair_weight']).sum(),
                         (total*batch['pair_weight']).sum(), batch['pair_weight'].sum())).detach().double()
                detached = list(zip(ce.detach().cpu().tolist(), ev.detach().cpu().tolist(),
                                   result['delta'].detach().cpu().tolist(), result['scores'].detach().cpu().tolist()))
                for j, pair_index in enumerate(indices):
                    if pair_index is not None:
                        events.append({'id': examples[j]['id'], 'epoch': epoch, 'rank': rank,
                            'selected_evidence': examples[j]['selected'], 'label_ce': detached[j][0],
                            'evidence_ce': detached[j][1], 'delta': detached[j][2], 'scores': detached[j][3]})
                if finish:
                    scaler.unscale_(optimizer)
                    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], t['max_grad_norm'])
                    if grad_first is None:
                        def grad_l2(named):
                            return math.sqrt(sum(float(p.grad.detach().float().square().sum()) for n,p in named if p.grad is not None))
                        grad_first = {'head_l2': grad_l2(model.head.named_parameters()),
                            'lora_l2': grad_l2((n,p) for n,p in model.backbone.named_parameters() if p.requires_grad),
                            'finite_global_norm': bool(torch.isfinite(norm))}
                    old_scale = scaler.get_scale(); scaler.step(optimizer); scaler.update(); attempted += 1
                    successful = scaler.get_scale() >= old_scale
                    if successful:
                        scheduler.step(); step += 1
                    else:
                        skipped += 1
                    optimizer.zero_grad(set_to_none=True)
                    if rank == 0 and attempted % t['logging_steps'] == 0:
                        print(f'epoch={epoch} update={attempted}/{total_steps} successful={step} skips={skipped} '
                              f'loss={float(loss.detach()):.5f}', flush=True)
            if world > 1:
                torch.distributed.all_reduce(stats)
            if rank == 0:
                summary = (stats[:4]/stats[4].clamp_min(1)).tolist()
                print(f'epoch={epoch} Gold/evidence/presence/total={summary}; half_gap='
                      f'{F.softplus(model.head.half_gap_raw).detach().tolist()}', flush=True)
            dump_jsonl(root/f'train_epoch{epoch}_rank{rank}.jsonl', events)
            metric = v10_evaluate(wrapped, val_encoded, prepared['val'], cfg, device, rank, world, f'validation_epoch{epoch}')
            entry = {'epoch': epoch, 'validation_macro_class_f1': metric['f1_macro_class'],
                     'train_gold_ce': float(stats[0]/stats[4]), 'train_evidence_ce': float(stats[1]/stats[4]),
                     'train_presence_ce': float(stats[2]/stats[4]), 'real_gold_pairs': int(stats[4]),
                     'successful_updates': step, 'attempted_updates': attempted, 'scaler_skipped_updates': skipped,
                     'first_window_gradients': grad_first, 'first_pair_score_gradients': first_score_gradients,
                     'training_seconds': time.monotonic()-started}
            if int(stats[4]) != len(train_encoded):
                raise ValueError('Gold exposure count differs from original pair budget.')
            history.append(entry)
            if metric['f1_macro_class'] > best:
                best = metric['f1_macro_class']
                if rank == 0:
                    v10_save(model, tokenizer, cfg, epoch, step, metric)
            if rank == 0:
                dump_json(root/'history.json', history)
            sync()
        # Reload best head and adapter on each rank; release optimizer state first.
        del wrapped, optimizer, scheduler, scaler, model, result, batch, total, ce, ev, side, loss
        gc.collect(); torch.cuda.empty_cache(); sync()
        model = v10_load_model(cfg, device, root/'checkpoint-best')
        if rank == 0:
            dump_json(completed, {'schema': V10_SCHEMA, 'training_key': cfg['training_key'],
                'best_validation_f1': best, 'history': history, 'successful_updates': step,
                'selected_checkpoint': str(root/'checkpoint-best'),
                'selected_epoch': json.loads((root/'checkpoint-best/checkpoint_metadata.json').read_text())['epoch']})
        sync()
    metric = v10_evaluate(model, val_encoded, prepared['val'], cfg, device, rank, world, 'validation_selected')
    if cfg['run_test']:
        test_encoded = v10_encode_pairs(tokenizer, prepared['test'], cfg)
        v10_evaluate(model, test_encoded, prepared['test'], cfg, device, rank, world, 'test_selected')
        if rank == 0 and cfg['eval']['generate_evidence_pairs']:
            v10_generate_evidence(model, tokenizer, cfg, test_encoded, prepared['test'], 'test')
    elif rank == 0 and cfg['eval']['generate_evidence_pairs']:
        v10_generate_evidence(model, tokenizer, cfg, val_encoded, prepared['val'], 'validation')
    sync()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
