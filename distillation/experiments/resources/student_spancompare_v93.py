"""V9.3 runtime; embedded with canonical SUDO adapters by build_spancompare_v93.py.

Imports are side-effect free. Only worker_v93 loads data/models or launches training.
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
import re
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CLASS_NAMES = ['R1', 'R2', 'SAME', 'MISSING']
CLASS_TO_NUMERIC = [1, -1, 0, None]
ASPECT_ORDER = ['appearance', 'aroma', 'palate', 'taste']
ARTIFACT_SCHEMA = 'sudo-spancompare-btd-v9.3-r1'


def rank0_call(action):
    """One filesystem decision on rank 0, including errors, then broadcast before barrier."""
    packet = [None]
    if int(os.environ.get('RANK', 0)) == 0:
        try:
            packet[0] = {'value': action(), 'error': None}
        except Exception as exc:
            packet[0] = {'value': None, 'error': f'{type(exc).__name__}: {exc}'}
    if torch.distributed.is_initialized():
        torch.distributed.broadcast_object_list(packet, src=0)
    if packet[0]['error']:
        raise RuntimeError(packet[0]['error'])
    sync()
    return packet[0]['value']


def gate_k5_v93(full_rows, supervision):
    mentions, graph = infer_gold_k5_review_mentions(full_rows)
    out, counts = copy.deepcopy(supervision), Counter()
    for row in full_rows:
        prof = row['reviewer']
        row['gold_k5_mentions'] = [[int(mentions.get((prof, str(row[f'reviewText_{s}']), a), -1))
                                   for s in (1, 2)] for a in ASPECT_ORDER]
        if row['id'] not in out:
            continue
        for ai, a in enumerate(ASPECT_ORDER):
            for si, s in enumerate((1, 2)):
                m = row['gold_k5_mentions'][ai][si]
                value = out[row['id']][a][f'review_{s}']
                if m == 0 and value != 'NONE':
                    out[row['id']][a][f'review_{s}'] = 'NONE'
                    counts[f'{a}/cleared_known_absent'] += 1
                elif m == 1 and value == 'NONE':
                    counts[f'{a}/false_none_masked'] += 1
                elif m == -1:
                    counts[f'{a}/unknown_preserved'] += 1
    return out, {'graph': graph, 'gating': dict(counts), 'unknown_value': -1}


def load_data_v93(cfg, reference):
    from datasets import load_dataset
    raw = load_dataset(cfg['dataset_path'])
    rows = {}
    for name, source, count in [('train', 'train', 3320), ('val', 'validation', 420), ('test', 'test', 410)]:
        rows[name] = []
        for i, item in enumerate(raw[source]):
            row = make_row(i, item)
            row['gold_labels'] = {a: CLASS_NAMES[CLASS_TO_NUMERIC.index(numeric_gold(row[a]))]
                                  for a in ASPECT_ORDER}
            row['reviewer'] = str(item.get('profileName') or item.get('reviewer') or '').strip()
            if row['reviewer'] in ('', 'nan', 'None'):
                raise ValueError('profileName/reviewer is required for grouped splitting and bootstrap.')
            rows[name].append(row)
        if len(rows[name]) != count:
            raise ValueError(f'Benchmark {name}: expected {count}, found {len(rows[name])}.')
    if signature([r['sample_hash'] for r in rows['train']]) != reference['data_hash']:
        raise ValueError('Train order/content differs from the fixed1660 benchmark.')
    if cfg['teacher_sha256'] not in reference['allowed_teacher_sha256']:
        raise ValueError('Teacher hash differs from the verified original/legacy-gated GPT0611 sources.')
    selected = set(reference['selected_high_ids'])
    if len(selected) != 1660 or reference.get('selected_low_ids'):
        raise ValueError('V9.3 requires exactly the fixed 1660 High IDs, no reselection.')
    imported, decisions = {}, []
    by_id = {r['id']: r for r in rows['train']}
    for line in Path(cfg['teacher_path']).read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        pid = rec.get('id')
        if pid not in selected:
            continue
        sup, reason = validated_supervision(rec, by_id[pid])
        priority, priority_reasons = None, []
        if reason is None:
            priority, priority_reasons, reason = teacher_priority(rec, by_id[pid], sup)
        decisions.append({'id': pid, 'reason': reason, 'priority': priority,
                          'priority_reasons': priority_reasons, 'source_record_sha256': digest(rec)})
        if reason is None and priority == 'high':
            if pid in imported and imported[pid] != sup:
                raise ValueError(f'Conflicting selected Teacher records at ID={pid}.')
            imported[pid] = sup
    absent = sorted(selected - imported.keys())
    if absent:
        raise ValueError(f'Fixed High IDs fail canonical GPT0611 importer: {absent[:20]}.')
    supervision, audit = gate_k5_v93(rows['train'], imported)
    cfg.update(selected_ids=sorted(selected), full_train_hash=reference['data_hash'],
               selection_hash=digest(sorted(selected)), supervision_hash=digest(supervision))
    # Partition full Gold train by reviewer FIRST; the Reader only sees eligible selected pairs.
    reader_fit_gold, reader_dev_gold = group_holdout(rows['train'], cfg['reader_dev_fraction'], cfg['seed'])
    reader_fit = [r for r in reader_fit_gold if r['id'] in selected]
    reader_dev = [r for r in reader_dev_gold if r['id'] in selected]
    if not reader_fit or not reader_dev:
        raise ValueError('Internal privileged split has no selected evidence pairs.')
    groups = {r['reviewer'] for r in rows['val']}
    if len(groups) != 42:
        raise ValueError(f'Expected 42 validation reviewers, found {len(groups)}.')
    split_manifest = {'fraction': cfg['reader_dev_fraction'], 'seed': cfg['seed'],
        'fit_reviewers': sorted({r['reviewer'] for r in reader_fit_gold}),
        'dev_reviewers': sorted({r['reviewer'] for r in reader_dev_gold}),
        'fit_gold_pairs': len(reader_fit_gold), 'dev_gold_pairs': len(reader_dev_gold),
        'fit_privileged_ids': [r['id'] for r in reader_fit],
        'dev_privileged_ids': [r['id'] for r in reader_dev],
        'selection_policy': 'best_internal_privileged_dev_macro_class_f1',
        'student_train_ids': [r['id'] for r in rows['train']],
        'note': '330 Gold pairs is not 330 selected evidence pairs; counts above are authoritative.'}
    def write_audits():
        root = Path(cfg['output_dir'])
        dump_json(root/'fixed_selection.json', {**reference, 'actual_teacher_sha256': cfg['teacher_sha256'],
                                              'selection_hash': cfg['selection_hash']})
        dump_json(root/'gold_k5_mention_gating.json', audit)
        dump_json(root/'reader_internal_split.json', split_manifest)
        dump_jsonl(root/'teacher_decisions.jsonl', decisions)
        print('K5 UNKNOWN reviewer/aspect clusters:', audit['graph']['unknown_cluster_count'], flush=True)
        if 'k5gated' in Path(cfg['teacher_path']).name:
            print('WARNING: legacy k5gated input; UNKNOWN clusters =', audit['graph']['unknown_cluster_count'],
                  '; previously removed quotes cannot be recovered. Prefer the original GPT0611 JSONL.', flush=True)
        print('READER INTERNAL DEV:', len(split_manifest['dev_reviewers']), 'reviewers |',
              len(reader_dev_gold), 'Gold pairs |', len(reader_dev), 'selected evidence pairs', flush=True)
    rank0_call(write_audits)
    return rows, supervision, reader_fit, reader_dev


def encode_v93(tokenizer, row, cfg, supervision=None, reader=False, swapped=False):
    if swapped:
        row = swap_train_row_track_b(row)
        if supervision is not None:
            supervision = {a: {'review_1': supervision[a]['review_2'],
                               'review_2': supervision[a]['review_1']} for a in ASPECT_ORDER}
    if reader and supervision is None:
        raise ValueError('Privileged Reader requires selected Teacher evidence; UNAVAILABLE is forbidden.')
    prompt, regions, query_chars = render_input(tokenizer, row, CLASSIFIER_SYSTEM, reader, supervision)
    out = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    offsets = out['offset_mapping']
    if len(out['input_ids']) > cfg['max_input_tokens']:
        raise ValueError(f'ID={row["id"]}, reader={reader}, swapped={swapped}: '
                         f'{len(out["input_ids"])} tokens exceeds {cfg["max_input_tokens"]}; no truncation.')
    positions = []
    for char in query_chars:
        found = [i for i, (a, b) in enumerate(offsets) if a <= char < b]
        if len(found) != 1:
            raise ValueError('Missing/ambiguous query token.')
        positions.append(found[0])
    rm, em, ev, statuses, chunks = align_evidence(offsets, regions,
        [str(row[f'reviewText_{s}']) for s in (1, 2)], supervision, supervision is not None)
    mentions = row.get('gold_k5_mentions', [[-1, -1] for _ in ASPECT_ORDER])
    none_valid = np.zeros((4, 2), dtype=bool)
    for a in range(4):
        for s in range(2):
            if statuses[a][s] == 'none':
                # UNKNOWN is neither true nor false; preserve its Teacher NONE status.
                if mentions[a][s] == 1:
                    statuses[a][s] = 'false_none_masked_by_gold_k5'
                else:
                    none_valid[a, s] = True
    kd_valid = [supervision is not None and any(supervision[a][f'review_{s}'] != 'NONE' for s in (1, 2))
                for a in ASPECT_ORDER]
    return {'id': row['id'], 'input_ids': out['input_ids'], 'query_positions': positions,
            'labels': [CLASS_NAMES.index(row['gold_labels'][a]) for a in ASPECT_ORDER],
            'review_mask': rm, 'evidence_mask': em, 'evidence_valid': ev,
            'none_valid': none_valid, 'gold_k5_mentions': mentions, 'kd_valid': kd_valid,
            'alignment_status': statuses, 'chunk_token_counts': chunks,
            'input_kind': 'privileged_evidence' if reader else 'reviews_only',
            'prompt_sha256': digest(prompt), 'swapped': swapped}


def encode_views(cfg, tokenizer, rows, supervision=None, reader=False, name=''):
    supervision = supervision or {}
    forward = [encode_v93(tokenizer, r, cfg, supervision.get(r['id']), reader) for r in rows]
    reverse = [encode_v93(tokenizer, r, cfg, supervision.get(r['id']), reader, True) for r in rows]
    def record():
        lengths = [len(e['input_ids']) for view in (forward, reverse) for e in view]
        dump_json(Path(cfg['output_dir'])/'preprocessing'/f'{name}.json', {
            'rows': len(rows), 'directions': 2, 'reader': reader,
            'max_tokens': max(lengths), 'p95_tokens': float(np.percentile(lengths, 95)),
            'input_hash': digest([[e['prompt_sha256'] for e in v] for v in (forward, reverse)]),
            'alignment': dict(Counter(f'{ASPECT_ORDER[a]}/{s}/{e["alignment_status"][a][s]}'
                              for e in forward for a in range(4) for s in range(2))),
            'kd_valid_by_aspect': np.asarray([e['kd_valid'] for e in forward]).sum(0).tolist()})
        print('ENCODE', name, len(rows), 'pairs, both directions; max tokens', max(lengths), flush=True)
    rank0_call(record)
    return forward, reverse


class SpanCollator:
    def __init__(self, pad_id, training=False):
        self.pad_id, self.training = pad_id, training

    def __call__(self, examples):
        b, length = len(examples), max(len(e['input_ids']) for e in examples)
        out = {'input_ids': torch.full((b, length), self.pad_id, dtype=torch.long),
               'attention_mask': torch.zeros((b, length), dtype=torch.long),
               'query_positions': torch.tensor([e['query_positions'] for e in examples]),
               'review_mask': torch.zeros((b, 2, length), dtype=torch.bool)}
        # Eval batches contain model inputs only: no query Gold, K5, Teacher spans, or KD targets.
        if self.training:
            out.update(labels=torch.tensor([e['labels'] for e in examples]),
                       pair_weight=torch.tensor([0.0 if e.get('dummy') else 1.0 for e in examples]),
                       evidence_mask=torch.zeros((b, 4, 2, length), dtype=torch.bool),
                       evidence_valid=torch.tensor(np.stack([e['evidence_valid'] for e in examples])),
                       gold_k5_mentions=torch.tensor([e['gold_k5_mentions'] for e in examples], dtype=torch.float32),
                       kd_valid=torch.tensor([e['kd_valid'] for e in examples]))
        for i, e in enumerate(examples):
            n = len(e['input_ids'])
            out['input_ids'][i, :n] = torch.tensor(e['input_ids'])
            out['attention_mask'][i, :n] = 1
            out['review_mask'][i, :, :n] = torch.as_tensor(e['review_mask'])
            if self.training:
                out['evidence_mask'][i, :, :, :n] = torch.as_tensor(e['evidence_mask'])
        return out


class SpanCompareBTDHead(nn.Module):
    """Shared side operators: swapping head inputs flips preference and preserves tie/presence.

    Qwen is causal/order-sensitive, so end-to-end swap consistency still uses symmetric TTA.
    ~1.16M FP32 parameters for Qwen3-1.7B (hidden=2048, d=256).
    """
    def __init__(self, hidden_size, dim=256):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, dim))
        self.queries = nn.Parameter(torch.empty(4, dim))
        nn.init.normal_(self.queries, std=0.02)
        # A shared null parameter per aspect; side-specific parameters would break swap equivariance.
        self.null_bias = nn.Parameter(-torch.tensor([1.50, 1.15, 0.37, 2.60]))
        self.cross = nn.MultiheadAttention(dim, 4, dropout=0.0, batch_first=True)
        self.cross_norm = nn.LayerNorm(dim)
        self.preference = nn.ModuleList([nn.Sequential(nn.Linear(dim, 64, bias=False), nn.Tanh(),
                                                       nn.Linear(64, 1, bias=False)) for _ in range(4)])
        self.tie = nn.ModuleList([nn.Sequential(nn.Linear(dim*3, 32), nn.Tanh(),
                                               nn.Linear(32, 1, bias=False)) for _ in range(4)])
        self.b_tie = nn.Parameter(torch.zeros(4))
        self.feature = nn.Sequential(nn.Linear(dim*3, dim), nn.LayerNorm(dim))

    def forward(self, hidden, attention_mask, review_mask, query_positions=None):
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            p = self.project(hidden.float())
            mask = review_mask.bool() & attention_mask[:, None, :].bool()
            score = torch.einsum('bld,ad->bal', p, self.queries) / math.sqrt(p.shape[-1])
            scores = score[:, :, None, :].expand(-1, -1, 2, -1).masked_fill(~mask[:, None], -torch.inf)
            lengths = mask.sum(-1).float().clamp_min(1)
            null = self.null_bias[None, :, None] + lengths.log()[:, None, :]
            weights = torch.softmax(torch.cat([scores, null[..., None]], dim=-1), dim=-1)
            token_weights = weights[..., :-1]
            u = torch.einsum('basl,bld->basd', token_weights, p)
            # This is the exact logit of p_side=1-w_null, without a saturating probability clamp.
            z_side = torch.logsumexp(scores, dim=-1) - null
            crossed = []
            for side in range(2):
                cross, _ = self.cross(u[:, :, side], p, p, key_padding_mask=~mask[:, 1-side],
                                      need_weights=False)
                crossed.append(self.cross_norm(u[:, :, side] + cross))
            u1, u2 = crossed
            delta, mean, prod = u1-u2, 0.5*(u1+u2), u1*u2
            s = torch.stack([self.preference[a](delta[:, a]).squeeze(-1) for a in range(4)], -1)
            symmetric = torch.cat([mean, delta.abs(), prod], -1)
            eta = torch.stack([self.tie[a](symmetric[:, a]).squeeze(-1) for a in range(4)], -1) + self.b_tie
            active_logits = torch.stack([0.5*s, -0.5*s, eta], dim=-1)
            log_active3 = F.log_softmax(active_logits, dim=-1)
            z1, z2 = z_side.unbind(-1)
            log_act = F.logsigmoid(z1) + F.logsigmoid(z2)
            # Analytic complement; no exp(log_act) subtraction / clamp / dead-gradient branch.
            log_miss = torch.logsumexp(torch.stack([-z1, -z2, -z1-z2], -1), -1) + log_act
            log_probs = torch.cat([log_act[..., None]+log_active3, log_miss[..., None]], -1)
            z = self.feature(torch.cat([mean, delta, prod], -1))
            return {'logits': log_probs, 'active_logits': active_logits, 'log_p_act': log_act,
                    'log_p_miss': log_miss, 'side_presence_logits': z_side, 'z': z,
                    'token_weights': token_weights, 'p_side': 1.0-weights[..., -1], 's': s, 'eta': eta}


class PrivilegedReaderHead(nn.Module):
    """Queries follow evidence in the causal sequence; all decisions flow through z_R."""
    def __init__(self, hidden_size, dim=256):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, dim), nn.Tanh(),
                                     nn.LayerNorm(dim))
        self.classifiers = nn.ModuleList([nn.Linear(dim, 4) for _ in range(4)])

    def forward(self, hidden, attention_mask, review_mask, query_positions):
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            query = hidden.float()[torch.arange(hidden.shape[0], device=hidden.device)[:, None], query_positions]
            z = self.project(query)
            logits = torch.stack([self.classifiers[a](z[:, a]) for a in range(4)], 1)
            log_probs = F.log_softmax(logits, -1)
            return {'z': z, 'logits': logits, 'active_logits': logits[..., :3],
                    'log_p_act': torch.logsumexp(log_probs[..., :3], -1), 'log_p_miss': log_probs[..., 3]}


class SpanModel(nn.Module):
    def __init__(self, backbone, reader=False):
        super().__init__()
        self.backbone = backbone
        self.head = (PrivilegedReaderHead if reader else SpanCompareBTDHead)(backbone.config.hidden_size)

    def forward(self, input_ids, attention_mask, query_positions, review_mask):
        positions = (attention_mask.long().cumsum(-1)-1).clamp_min(0)
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask, position_ids=positions,
                               use_cache=False, return_dict=True).last_hidden_state
        return self.head(hidden, attention_mask, review_mask, query_positions)


def load_model_v93(cfg, device, reader=False, checkpoint=None, fp16=False):
    from transformers import AutoModel, BitsAndBytesConfig
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    seeded(cfg['seed'])
    kwargs = dict(torch_dtype=torch.float16, device_map={'': device.index},
                  attn_implementation='sdpa', revision=cfg['model_revision'])
    if not fp16:
        kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    backbone = AutoModel.from_pretrained(cfg['student_model'], **kwargs)
    backbone.config.use_cache = False
    if not fp16:
        backbone = prepare_model_for_kbit_training(backbone, use_gradient_checkpointing=True,
                             gradient_checkpointing_kwargs={'use_reentrant': False})
        if checkpoint:
            backbone = PeftModel.from_pretrained(backbone, str(checkpoint), is_trainable=False)
        else:
            t = cfg['train']
            backbone = get_peft_model(backbone, LoraConfig(task_type='FEATURE_EXTRACTION',
                r=t['lora_r'], lora_alpha=t['lora_alpha'], lora_dropout=t['lora_dropout'],
                bias='none', target_modules=t['lora_targets']))
        backbone.enable_input_require_grads()
    model = SpanModel(backbone, reader=reader)
    model.head.to(device=device, dtype=torch.float32)
    if checkpoint:
        model.head.load_state_dict(torch.load(Path(checkpoint)/'head.pt', map_location=device, weights_only=True))
    return model


def loss_v93(result, batch, cfg, kd_target=None):
    """Per-pair reductions; all original Gold pairs retain unit exposure, including no-evidence rows."""
    y = batch['labels']
    active = y != 3
    active_f = active.float()
    presence = -(cfg['pos_weight']*active_f*result['log_p_act'] + (~active).float()*result['log_p_miss'])
    targets = result['logits'].new_tensor([[.94, .01, .05], [.01, .94, .05], [.03, .03, .94]])
    smoothed = targets[y.clamp_max(2)]
    conditional = -(smoothed*F.log_softmax(result['active_logits'].float(), -1)).sum(-1)*active_f
    al = result['active_logits'].float()
    margin = torch.logsumexp(torch.stack([torch.zeros_like(al[..., 0]), al[..., 0]-al[..., 2],
                                          al[..., 1]-al[..., 2]], -1), -1)*(y == 2).float()
    gold = (presence + conditional + cfg['lambda_conf']*margin).mean(-1)
    zero = result['logits'].float().sum((1, 2))*0.0
    guide, side, kd = zero, zero, zero
    aspect_w = result['logits'].new_tensor([cfg['aspect_aux_weights'][a] for a in ASPECT_ORDER])
    if 'token_weights' in result:
        mass = (result['token_weights']*batch['evidence_mask'].float()).sum(-1)
        valid = batch['evidence_valid'].float()
        # Divide by the count of valid cells, preserving the .40/.75 downweight (not renormalizing it away).
        guide = (-torch.log(mass+1e-6)*valid*aspect_w[None, :, None]).sum((1, 2))/valid.sum((1, 2)).clamp_min(1)
        mention = batch['gold_k5_mentions']
        known = (mention != -1).float()
        bce = F.binary_cross_entropy_with_logits(result['side_presence_logits'], mention.clamp(0, 1), reduction='none')
        side = (bce*known).sum((1, 2))/known.sum((1, 2)).clamp_min(1)
    if kd_target is not None:
        target_z, target_logits = kd_target
        valid = batch['kd_valid'].float()  # selected AND at least one non-NONE Teacher side, independent of Gold MISSING.
        cosine = 1-F.cosine_similarity(result['z'].float(), target_z.float(), dim=-1, eps=1e-6)
        temp = cfg['kd_temperature']
        kl = F.kl_div(F.log_softmax(result['logits'].float()/temp, -1),
                      F.softmax(target_logits.float()/temp, -1), reduction='none').sum(-1)*(temp*temp)
        kd = ((cosine+cfg['kd_logit_weight']*kl)*valid*aspect_w[None]).sum(-1)/valid.sum(-1).clamp_min(1)
    total = gold + cfg['lambda_guide']*guide + cfg['lambda_side']*side + cfg['lambda_kd']*kd
    return total, {'gold': gold, 'guide': guide, 'side': side, 'kd': kd}


def device_batch(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def forward_batch(model, batch, device):
    with torch.autocast(device_type=device.type, dtype=torch.float16):
        return model(**{k: batch[k] for k in ('input_ids', 'attention_mask', 'query_positions', 'review_mask')})


@torch.inference_mode()
def evaluate_v93(model, views, rows, cfg, device, rank, world, root, name, privileged=False):
    model.eval()
    collate = SpanCollator(cfg['pad_token_id'])
    local = []
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    batch_size = cfg['eval']['batch_size']
    # Bucket by the longer orientation to reduce padding cost on T4, then shard whole pairs.
    ordered = sorted(range(len(rows)), key=lambda i: max(len(v[i]['input_ids']) for v in views))
    indices = ordered[rank::world]
    for begin in range(0, len(indices), batch_size):
        ii = indices[begin:begin+batch_size]
        directional = []
        for view in views:
            batch = device_batch(collate([view[i] for i in ii]), device)
            directional.append(forward_batch(model, batch, device)['logits'].float())
        # Head's normalized log probabilities are valid logits; this is a geometric, not arithmetic, ensemble.
        logits = 0.5*(directional[0] + directional[1][..., [1, 0, 2, 3]])
        pred = logits.argmax(-1).cpu().tolist()
        for j, i in enumerate(ii):
            local.append({'index': i, 'id': rows[i]['id'], 'reviewer': rows[i]['reviewer'],
                'prediction': prediction_line(pred[j]), 'logits': logits[j].cpu().tolist(),
                'forward_logits': directional[0][j].cpu().tolist(),
                'reverse_logits_aligned': directional[1][j][..., [1, 0, 2, 3]].cpu().tolist()})
    records = sorted([e for part in gather(local) for e in part], key=lambda e: e['index'])
    if [r['index'] for r in records] != list(range(len(rows))):
        raise ValueError('Distributed evaluation omitted/duplicated pairs.')
    torch.cuda.synchronize(device)
    elapsed = max(gather(time.perf_counter()-started))
    metric = score_predictions(rows, [e['prediction'] for e in records])
    metric.update(seconds=elapsed, pairs=len(rows), privileged=privileged, tta='raw_logit_average',
                  test_under_60_seconds_observed=(elapsed < 60) if name == 'test' else None)
    def save():
        dump_json(root/f'{name}_metrics.json', metric)
        dump_jsonl(root/f'{name}_predictions.jsonl', records)
        print(name, 'Macro-Class F1=', round(metric['f1_macro_class'], 6), '| sec=', round(elapsed, 2), flush=True)
    rank0_call(save)
    return metric


def checkpoint_v93(model, cfg, root, tag, epoch, step, key, metric=None):
    path = root/'checkpoints'/tag
    def write():
        core = unwrapped(model)
        path.mkdir(parents=True, exist_ok=True)
        core.backbone.save_pretrained(path, safe_serialization=True)
        torch.save({k: v.detach().cpu().float() for k, v in core.head.state_dict().items()}, path/'head.pt')
        dump_json(path/'checkpoint_metadata.json', {'schema': ARTIFACT_SCHEMA, 'training_key': key,
            'reader': cfg.get('reader', False), 'epoch': epoch, 'global_step': step,
            'class_order': CLASS_NAMES, 'aspect_order': ASPECT_ORDER, 'dimension': 256,
            'student_model': cfg['student_model'], 'model_revision': cfg['model_revision'],
            'base_resolution': cfg['base_resolution'], 'metric': metric, 'sources': cfg['sources']})
        return str(path)
    return rank0_call(write)


def train_v93(cfg, train_views, train_rows, dev_views, dev_rows, device, rank, world, cache=None):
    from torch.nn.parallel import DistributedDataParallel
    from tqdm.auto import tqdm
    root = Path(cfg['output_dir'])/('reader_B2' if cfg['reader'] else 'student')
    key = digest({'run': cfg['run_key'], 'reader': cfg['reader'], 'train': cfg['train'],
                  'train_ids': [r['id'] for r in train_rows], 'dev_ids': [r['id'] for r in dev_rows],
                  'cache': cache['fingerprint'] if cache is not None else None})
    def check_stage():
        completed, started = root/'completed.json', root/'training_started.json'
        finished = completed if cfg['reader'] else root/'training_finished.json'
        if finished.exists():
            saved = json.loads(finished.read_text())
            if saved['training_key'] != key:
                raise ValueError(f'Different training key at {root}; choose a fresh OUTPUT_DIR.')
            return saved
        if started.exists():
            raise RuntimeError(f'Incomplete stage at {root}; preserve it and use a fresh OUTPUT_DIR.')
        return None
    completed = rank0_call(check_stage)
    if completed:
        return completed
    rank0_call(lambda: dump_json(root/'training_started.json', {'training_key': key, 'schema': ARTIFACT_SCHEMA}))
    model = load_model_v93(cfg, device, reader=cfg['reader'])
    # Force identical initialization across ranks (seeded loader); DDP broadcasts module state once.
    if world > 1:
        model = DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False,
                                         find_unused_parameters=False)
    core = unwrapped(model)
    t = cfg['train']
    parameters = list(p for p in model.parameters() if p.requires_grad)
    head = [p for n, p in core.named_parameters() if p.requires_grad and n.startswith('head.')]
    lora = [p for n, p in core.named_parameters() if p.requires_grad and not n.startswith('head.')]
    optimizer = torch.optim.AdamW([{'params': lora, 'lr': t['learning_rate']},
                                   {'params': head, 'lr': t['head_learning_rate']}], weight_decay=t['weight_decay'])
    accum, bs = t['gradient_accumulation'], t['batch_size']
    n_batches = math.ceil(len(train_rows)/(world*bs))
    steps_epoch = math.ceil(n_batches/accum)
    total_steps = steps_epoch*t['epochs']
    warm = max(1, round(total_steps*t['warmup_ratio']))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer,
        lambda step: min((step+1)/warm, max(0.0, (total_steps-step)/max(1, total_steps-warm))))
    scaler = torch.amp.GradScaler('cuda')
    collate = SpanCollator(cfg['pad_token_id'], training=True)
    history, candidates, best, global_step = [], [], None, 0
    rank0_call(lambda: dump_json(root/'run_setup.json', {'training_key': key, 'config': cfg,
        'head_parameters': sum(p.numel() for p in core.head.parameters()),
        'trainable_parameters': sum(p.numel() for p in parameters), 'effective_pair_batch': world*bs*accum,
        'optimizer_steps_per_epoch': steps_epoch, 'precision': 'FP16 backbone + GradScaler / FP32 head'}))
    for epoch in range(1, t['epochs']+1):
        model.train()
        slots = epoch_slots(len(train_rows), world, rank, bs, cfg['seed'], epoch)
        windows = accumulation_windows(len(train_rows), world, bs, accum)
        # Exactly half of real pairs use the swapped view, with deterministic resampling each epoch.
        chosen = list(range(len(train_rows)))
        random.Random(cfg['seed']+1009*epoch).shuffle(chosen)
        swaps = set(chosen[:len(chosen)//2])
        sums = torch.zeros(6, device=device, dtype=torch.float64)
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        half_snapshot_taken = False
        skipped_updates = 0
        mid_step = math.ceil(steps_epoch/2)
        iterator = tqdm(range(n_batches), disable=rank != 0, desc=f'{"Reader" if cfg["reader"] else "Student"} e{epoch}')
        for bi in iterator:
            slot_batch = slots[bi*bs:(bi+1)*bs]
            examples, target_z, target_logits = [], [], []
            for index in slot_batch:
                actual = 0 if index is None else index
                view = int(actual in swaps)
                e = dict(train_views[view][actual])
                if index is None:
                    e['dummy'] = True
                examples.append(e)
                if cache is not None:
                    target_z.append(cache['z'][view, actual])
                    target_logits.append(cache['logits'][view, actual])
            batch = device_batch(collate(examples), device)
            target = ((torch.stack(target_z).to(device), torch.stack(target_logits).to(device))
                      if cache is not None else None)
            boundary = (bi+1) % accum == 0 or bi+1 == n_batches
            ctx = contextlib.nullcontext() if boundary or world == 1 else model.no_sync()
            with ctx:
                result = forward_batch(model, batch, device)
                values, parts = loss_v93(result, batch, cfg, target)
                # Keep every trainable head branch in the graph even with KD disabled; always sum in FP32.
                keep = sum(p.float().sum()*0.0 for p in core.head.parameters())
                loss = (values*batch['pair_weight']).sum()*world/windows[bi//accum] + keep
                if not torch.isfinite(loss).all():
                    raise FloatingPointError('Non-finite FP32 training loss.')
                scaler.scale(loss).backward()
            pw = batch['pair_weight']
            sums[0] += pw.sum().detach()
            for j, name in enumerate(('gold', 'guide', 'side', 'kd'), 1):
                sums[j] += (parts[name].detach()*pw).sum()
            sums[5] += (values.detach()*pw).sum()
            if boundary:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters, t['max_grad_norm'])
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    schedule.step()
                else:
                    skipped_updates += 1
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if rank == 0 and global_step % t['logging_steps'] == 0:
                    iterator.set_postfix(loss=f'{float(sums[5]/sums[0].clamp_min(1)):.4f}')
                if not cfg['reader'] and epoch == 3 and not half_snapshot_taken and (bi+1)//accum >= mid_step:
                    # 415 updates/epoch: 2.5 is the first update boundary at or after the midpoint.
                    candidates.append({'tag': 'e2_5', 'epoch': 2.5,
                        'actual_epoch': 2+(bi+1)/n_batches,
                        'checkpoint': checkpoint_v93(model, cfg, root, 'e2_5', 2+(bi+1)/n_batches,
                                                     global_step, key)})
                    half_snapshot_taken = True
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(sums)
        elapsed = max(gather(time.perf_counter()-started))
        row = {'epoch': epoch, 'global_step': global_step, 'real_pairs': int(sums[0].item()),
               'attempted_optimizer_updates': steps_epoch, 'grad_scaler_skipped_updates': skipped_updates,
               'seconds': elapsed, 'swap_pairs': len(swaps),
               'peak_vram_gib_by_rank': gather(torch.cuda.max_memory_allocated(device)/2**30),
               **{n: float(sums[j]/sums[0].clamp_min(1)) for j, n in enumerate(('gold', 'guide', 'side', 'kd', 'total'), 1)}}
        if row['real_pairs'] != len(train_rows):
            raise ValueError('DDP Gold exposure differs from exactly once per original pair.')
        if cfg['reader']:
            metric = evaluate_v93(core, dev_views, dev_rows, cfg, device, rank, world, root,
                                  f'internal_privileged_dev_e{epoch}', privileged=True)
            row['dev_macro_class_f1'] = metric['f1_macro_class']
            path = checkpoint_v93(model, cfg, root, f'e{epoch}', epoch, global_step, key, metric)
            if best is None or metric['f1_macro_class'] > best['f1_macro_class']:
                best = {'checkpoint': path, 'epoch': epoch, 'f1_macro_class': metric['f1_macro_class']}
        elif epoch in (2, 3):
            tag = f'e{epoch}_0'
            candidates.append({'tag': tag, 'epoch': float(epoch), 'actual_epoch': float(epoch),
                               'checkpoint': checkpoint_v93(model, cfg, root, tag, epoch, global_step, key)})
        history.append(row)
        rank0_call(lambda: dump_json(root/'history.json', history))
    # Destroy NF4 AND optimizer references before FP16 candidate evaluation on either rank.
    del result, values, parts, loss, keep, optimizer, schedule, scaler, parameters, head, lora, core, model
    gc.collect()
    torch.cuda.empty_cache()
    sync()
    completed = {'schema': ARTIFACT_SCHEMA, 'training_key': key, 'reader': cfg['reader'],
                 'best': best, 'candidates': candidates, 'history': history}
    if cfg['reader']:
        rank0_call(lambda: dump_json(root/'completed.json', completed))
    else:
        rank0_call(lambda: dump_json(root/'training_finished.json', completed))
    return completed


def checkpoint_fingerprint(path):
    path = Path(path)
    return digest({p.name: file_sha(p) for p in sorted(path.iterdir())
                   if p.name in ('adapter_model.safetensors', 'adapter_config.json', 'head.pt', 'checkpoint_metadata.json')})


@torch.inference_mode()
def reader_cache_v93(cfg, checkpoint, tokenizer, rows, supervision, device, rank, world):
    # Cache only selected IDs; no evidence/teacher cache is ever created for validation or test.
    selected_rows = [r for r in rows if r['id'] in supervision]
    fingerprint = digest({'run_key': cfg['run_key'], 'checkpoint': checkpoint_fingerprint(checkpoint),
                          'ids': [r['id'] for r in selected_rows], 'policy': 'active_only',
                          'directions': ['forward', 'reverse'], 'supervision': cfg['supervision_hash']})
    path = Path(cfg['output_dir'])/'reader_cache'/f'{fingerprint}.pt'
    def lookup():
        if not path.exists():
            return False
        value = torch.load(path, map_location='cpu', weights_only=True)
        if value['fingerprint'] != fingerprint or value['ids'] != [r['id'] for r in rows]:
            raise ValueError('Reader cache provenance/IDs mismatch.')
        return True
    exists = rank0_call(lookup)
    if not exists:
        views = encode_views(cfg, tokenizer, selected_rows, supervision, reader=True, name='reader_cache')
        model = load_model_v93(cfg, device, reader=True, checkpoint=checkpoint)
        model.eval().requires_grad_(False)
        collate = SpanCollator(cfg['pad_token_id'])
        local = []
        for i in range(rank, len(selected_rows), world):
            values = []
            for view in views:
                batch = device_batch(collate([view[i]]), device)
                result = forward_batch(model, batch, device)
                values.append((result['z'][0].float().cpu(), result['logits'][0].float().cpu()))
            local.append((selected_rows[i]['id'], values))
        records = [r for part in gather(local) for r in part]
        def save():
            lookup_ids = {r['id']: i for i, r in enumerate(rows)}
            z = torch.zeros(2, len(rows), 4, 256, dtype=torch.float32)
            logits = torch.zeros(2, len(rows), 4, 4, dtype=torch.float32)
            if len(records) != len(selected_rows) or len({p for p, _ in records}) != len(records):
                raise ValueError('Missing/duplicate Reader cache records.')
            for pid, values in records:
                for view, (feature, logit) in enumerate(values):
                    z[view, lookup_ids[pid]] = feature
                    logits[view, lookup_ids[pid]] = logit
            if not torch.isfinite(z).all() or not torch.isfinite(logits).all():
                raise ValueError('Non-finite frozen Reader targets.')
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {'schema': ARTIFACT_SCHEMA, 'fingerprint': fingerprint, 'ids': [r['id'] for r in rows],
                       'selected_ids': [r['id'] for r in selected_rows], 'z': z, 'logits': logits,
                       'reader_checkpoint': checkpoint, 'checkpoint_fingerprint': checkpoint_fingerprint(checkpoint)}
            tmp = path.with_suffix('.tmp')
            torch.save(payload, tmp)
            tmp.replace(path)
            dump_json(path.with_suffix('.json'), {k: v for k, v in payload.items() if k not in ('z', 'logits')})
        rank0_call(save)
        del model, result, values, records, local, views
        gc.collect()
        torch.cuda.empty_cache()
        sync()
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if tuple(payload['z'].shape) != (2, len(rows), 4, 256) or tuple(payload['logits'].shape) != (2, len(rows), 4, 4):
        raise ValueError('Reader cache tensor shapes differ from the current contract.')
    return payload


def read_adapter(path, cfg):
    from safetensors.torch import load_file
    path = Path(path)
    config = json.loads((path/'adapter_config.json').read_text())
    meta = json.loads((path/'checkpoint_metadata.json').read_text())
    if meta['schema'] != ARTIFACT_SCHEMA or meta['reader'] or meta['model_revision'] != cfg['model_revision']:
        raise ValueError('Incompatible Student checkpoint for exact FP16 merge.')
    if config.get('use_dora') or config.get('use_rslora') or config.get('fan_in_fan_out'):
        raise ValueError('Exact merge supports only the specified ordinary Linear LoRA.')
    if config.get('rank_pattern') or config.get('alpha_pattern') or config.get('modules_to_save'):
        raise ValueError('Unexpected per-module LoRA configuration.')
    state = load_file(str(path/'adapter_model.safetensors'), device='cpu')
    return config, state


@torch.no_grad()
def merge_exact_fp16(cfg, device, checkpoints):
    """W_fp16 <- cast_fp16(W0_fp16 + mean_k[(alpha_k/r_k) B_k@A_k]), FP32 accumulation.

    Merges one Linear at a time; never average A/B factors and never re-quantize candidates.
    """
    model = load_model_v93(cfg, device, fp16=True)
    loaded = [read_adapter(p, cfg) for p in checkpoints]
    modules = dict(model.backbone.named_modules())
    expected = {n for n, m in modules.items() if isinstance(m, nn.Linear) and n.rsplit('.', 1)[-1] in cfg['train']['lora_targets']}
    seen = set()
    first_keys = {k for k in loaded[0][1] if k.endswith('.lora_A.weight')}
    for _, state in loaded:
        if {k for k in state if k.endswith('.lora_A.weight')} != first_keys:
            raise ValueError('Adapter module sets differ across soup checkpoints.')
    for key in sorted(first_keys):
        name = key.removeprefix('base_model.model.').removesuffix('.lora_A.weight')
        if name not in expected:
            raise ValueError(f'Unexpected adapter Linear mapping: {key} -> {name}.')
        module = modules[name]
        merged = module.weight.detach().float().clone()
        for config, state in loaded:
            a = state[key].to(device=device, dtype=torch.float32)
            b = state[key.replace('.lora_A.weight', '.lora_B.weight')].to(device=device, dtype=torch.float32)
            # FP32 GEMM, add into FP32 W0, one final FP16 cast: no factor-space soup or double rounding.
            merged.addmm_(b, a, beta=1.0, alpha=float(config['lora_alpha'])/int(config['r'])/len(loaded))
        module.weight.copy_(merged.to(torch.float16))
        seen.add(name)
    if seen != expected:
        raise ValueError(f'Incomplete exact merge: missing {sorted(expected-seen)[:10]}.')
    states = [torch.load(Path(p)/'head.pt', map_location='cpu', weights_only=True) for p in checkpoints]
    if any(set(s) != set(states[0]) for s in states):
        raise ValueError('Head state keys differ between checkpoints.')
    model.head.load_state_dict({k: torch.stack([s[k].float() for s in states]).mean(0) for k in states[0]})
    model.eval().requires_grad_(False)
    return model


def clustered_bootstrap(cfg, rows, root, candidates, winner):
    """Paired reviewer-cluster bootstrap using precomputed per-reviewer 3-class confusion counts."""
    labels = np.asarray([[CLASS_NAMES.index(r['gold_labels'][a]) for a in ASPECT_ORDER] for r in rows])
    reviewers = sorted({r['reviewer'] for r in rows})
    group_index = {r: i for i, r in enumerate(reviewers)}
    counts = {}
    for candidate in candidates:
        records = [json.loads(s) for s in (root/f'validation_{candidate["tag"]}_predictions.jsonl').read_text().splitlines()]
        if [e['id'] for e in records] != [r['id'] for r in rows]:
            raise ValueError('Paired bootstrap candidate IDs mismatch.')
        parsed = [parse_labels(e['prediction']) for e in records]
        prediction = np.asarray([[CLASS_TO_NUMERIC.index(e[a]) for a in ASPECT_ORDER] for e in parsed])
        value = np.zeros((len(reviewers), 3, 3), dtype=np.int64)  # [group, class, TP/FP/FN]
        for i, row in enumerate(rows):
            g = group_index[row['reviewer']]
            for c in range(3):
                value[g, c] += [(np.logical_and(labels[i] == c, prediction[i] == c)).sum(),
                               (np.logical_and(labels[i] != c, prediction[i] == c)).sum(),
                               (np.logical_and(labels[i] == c, prediction[i] != c)).sum()]
        counts[candidate['tag']] = value
    rng = np.random.default_rng(cfg['seed'])
    draws = rng.integers(0, len(reviewers), size=(cfg['bootstrap_b'], len(reviewers)))
    def scores(count):
        total = count[draws].sum(1)
        tp, fp, fn = total[..., 0], total[..., 1], total[..., 2]
        return np.divide(2*tp, 2*tp+fp+fn, out=np.zeros_like(tp, dtype=float), where=(2*tp+fp+fn) != 0).mean(-1)
    win = scores(counts[winner['tag']])
    report = {'B': cfg['bootstrap_b'], 'reviewer_clusters': len(reviewers), 'paired': True,
              'winner': winner['tag'], 'comparisons': []}
    for c in candidates:
        if c['tag'] == winner['tag']:
            continue
        delta = win-scores(counts[c['tag']])
        rec = {'against': c['tag'], 'delta_f1_observed': winner['f1_macro_class']-c['f1_macro_class'],
               'delta_f1_95pct_ci': np.quantile(delta, [.025, .975]).tolist(),
               'bootstrap_fraction_delta_gt_zero': float((delta > 0).mean())}
        report['comparisons'].append(rec)
        print('PAIRED REVIEWER BOOTSTRAP:', json.dumps(rec), flush=True)
    report['interpretation'] = 'Descriptive validation uncertainty after model selection; no test tuning or confirmatory p-value.'
    dump_json(root/'reviewer_clustered_paired_bootstrap.json', report)
    return report


def select_and_test(cfg, trained, val_views, val_rows, test_views, test_rows, device, rank, world):
    root = Path(cfg['output_dir'])/'student'
    candidates = sorted(trained['candidates'], key=lambda r: r['epoch'])
    if [r['epoch'] for r in candidates] != [2.0, 2.5, 3.0]:
        raise ValueError('Exact soup requires all three e2.0/e2.5/e3.0 checkpoints.')
    soup = {'tag': 'soup_fp16', 'epoch': 'soup', 'checkpoints': [r['checkpoint'] for r in candidates]}
    candidates.append(soup)
    history = trained['history']
    best = None
    for c in candidates:
        sources = c.get('checkpoints') or [c['checkpoint']]
        model = merge_exact_fp16(cfg, device, sources)
        metric = evaluate_v93(model, val_views, val_rows, cfg, device, rank, world, root, f'validation_{c["tag"]}')
        c['f1_macro_class'] = metric['f1_macro_class']
        if best is None or c['f1_macro_class'] > best['f1_macro_class']:
            best = copy.deepcopy(c)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        sync()
    def finish_selection():
        dump_json(root/'candidate_metrics.json', candidates)
        clustered_bootstrap(cfg, val_rows, root, candidates, best)
        dump_json(root/'selection.json', {'best': best, 'selection_metric': 'validation_macro_class_f1',
                                        'all_candidates_fp16_exact_merge': True})
        dump_json(root/'history.json', history + [{'selection_candidates': candidates, 'best': best}])
    rank0_call(finish_selection)
    model = merge_exact_fp16(cfg, device, best.get('checkpoints') or [best['checkpoint']])
    def save_best():
        path = root/'best_merged_fp16'
        path.mkdir(parents=True, exist_ok=True)
        model.backbone.save_pretrained(path/'backbone', safe_serialization=True)
        torch.save({k: v.detach().cpu().float() for k, v in model.head.state_dict().items()}, path/'head.pt')
        dump_json(path/'manifest.json', {'schema': ARTIFACT_SCHEMA, 'best': best, 'class_order': CLASS_NAMES,
            'aspect_order': ASPECT_ORDER, 'training_key': trained['training_key'], 'sources': cfg['sources'],
            'recipe': 'W0_fp16 + mean((alpha/r)*(B@A)), FP32 accumulation; mean head state',
            'model_revision': cfg['model_revision'], 'teacher_used_at_inference': False})
        return str(path)
    merged_path = rank0_call(save_best)
    test_metric = None
    if cfg['run_test']:
        test_metric = evaluate_v93(model, test_views, test_rows, cfg, device, rank, world, root, 'test')
    del model
    gc.collect()
    torch.cuda.empty_cache()
    completed = {**trained, 'best': best, 'best_merged_fp16': merged_path,
                 'candidates': candidates, 'test_metrics': test_metric}
    rank0_call(lambda: dump_json(root/'completed.json', completed))
    return completed


def worker_v93(cfg, reference):
    from transformers import AutoTokenizer, AutoConfig
    from importlib.metadata import version
    rank, world, device = distributed_context(cfg['num_gpus'])
    if torch.cuda.get_device_capability(device) < (7, 5):
        raise RuntimeError('This notebook targets T4/SM75 or later GPUs.')
    cfg = copy.deepcopy(cfg)
    # This key uses the configured revision, never a newly resolved dynamic Hub commit.
    cfg.update(teacher_sha256=file_sha(cfg['teacher_path']),
               sources={'captured_cells': V93_SOURCE_HASHES, 'schema': ARTIFACT_SCHEMA})
    key_fields = {k: v for k, v in cfg.items() if k not in ('run_test', 'eval', 'output_dir')}
    cfg['run_key'] = digest({'settings': key_fields, 'fixed_ids': reference, 'system': CLASSIFIER_SYSTEM})
    root = Path(cfg['output_dir'])
    def check_run():
        completed, started = root/'completed.json', root/'training_started.json'
        if completed.exists():
            saved = json.loads(completed.read_text())
            if saved['run_key'] != cfg['run_key']:
                raise ValueError('Completed output uses a different run_key; choose a fresh OUTPUT_DIR.')
            return saved
        if started.exists():
            prior = json.loads(started.read_text())
            if prior.get('run_key') != cfg['run_key']:
                raise ValueError('Incomplete run has a different key; choose a fresh OUTPUT_DIR.')
            # Completed Reader/cache/Student-training stages are reusable. The
            # per-stage guard still rejects genuinely partial training; this
            # does not restart an interrupted optimizer from scratch.
        return None
    saved = rank0_call(check_run)
    if saved is not None:
        if cfg['run_test'] and saved.get('student', {}).get('test_metrics') is None:
            tokenizer = AutoTokenizer.from_pretrained(cfg['student_model'], use_fast=True, revision=cfg['model_revision'])
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            cfg['pad_token_id'] = tokenizer.pad_token_id
            rows, _, _, _ = load_data_v93(cfg, reference)
            student_cfg = {**cfg, 'reader': False, 'train': cfg['student_train']}
            best = saved['student']['best']
            sources = best.get('checkpoints') or [best['checkpoint']]
            model = merge_exact_fp16(student_cfg, device, sources)
            test_views = encode_views(cfg, tokenizer, rows['test'], {}, name='test_posthoc')
            metric = evaluate_v93(model, test_views, rows['test'], student_cfg, device, rank, world, root/'student', 'test')
            def finish_test():
                saved['student']['test_metrics'] = metric
                dump_json(root/'student'/'completed.json', saved['student'])
                dump_json(root/'completed.json', saved)
            rank0_call(finish_test)
            del model
        if rank == 0:
            print('Completed run reused:', cfg['output_dir'], flush=True)
    else:
        # Broadcast the read-only decision and barrier before creating markers/provenance.
        def mark_started():
            dump_json(root/'training_started.json', {'run_key': cfg['run_key'], 'schema': ARTIFACT_SCHEMA})
            (root/'student_worker.py').write_text(Path(__file__).read_text())
        rank0_call(mark_started)
        model_config = AutoConfig.from_pretrained(cfg['student_model'], revision=cfg['model_revision'])
        cfg['base_resolution'] = getattr(model_config, '_commit_hash', None)
        tokenizer = AutoTokenizer.from_pretrained(cfg['student_model'], use_fast=True, revision=cfg['model_revision'])
        if not tokenizer.is_fast:
            raise ValueError('Fast tokenizer offsets required.')
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        cfg.update(pad_token_id=tokenizer.pad_token_id,
                   tokenizer_hash=digest({'backend': tokenizer.backend_tokenizer.to_str(), 'template': tokenizer.chat_template}))
        rank0_call(lambda: dump_json(root/'provenance.json', {**cfg,
            'packages': {p: version(p) for p in ('torch', 'transformers', 'peft', 'bitsandbytes', 'accelerate', 'datasets')},
            'devices': gather_device_names_v93(), 'fp16_only': True, 'label_smoothing': 0.0}))
        rows, supervision, reader_fit, reader_dev = load_data_v93(cfg, reference)
        ordinary = {split: encode_views(cfg, tokenizer, cohort, supervision if split == 'train' else {},
                                         name=split) for split, cohort in rows.items()}
        cache = None
        if cfg['use_reader_kd']:
            reader_cfg = {**cfg, 'reader': True, 'train': cfg['reader_train'],
                          'lambda_guide': 0.0, 'lambda_side': 0.0, 'lambda_kd': 0.0}
            reader_fit_views = encode_views(cfg, tokenizer, reader_fit, supervision, True, 'reader_fit')
            reader_dev_views = encode_views(cfg, tokenizer, reader_dev, supervision, True, 'reader_internal_dev')
            trained_reader = train_v93(reader_cfg, reader_fit_views, reader_fit, reader_dev_views, reader_dev,
                                       device, rank, world)
            cache = reader_cache_v93(reader_cfg, trained_reader['best']['checkpoint'], tokenizer,
                                     rows['train'], supervision, device, rank, world)
            del reader_fit_views, reader_dev_views
        student_cfg = {**cfg, 'reader': False, 'train': cfg['student_train'],
                       'lambda_kd': cfg['lambda_kd'] if cfg['use_reader_kd'] else 0.0}
        trained = train_v93(student_cfg, ordinary['train'], rows['train'], ordinary['val'], rows['val'],
                            device, rank, world, cache)
        del cache
        completed = select_and_test(student_cfg, trained, ordinary['val'], rows['val'],
                                    ordinary['test'], rows['test'], device, rank, world)
        rank0_call(lambda: dump_json(root/'completed.json', {'schema': ARTIFACT_SCHEMA,
            'run_key': cfg['run_key'], 'student': completed, 'use_reader_kd': cfg['use_reader_kd']}))
    sync()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def gather_device_names_v93():
    # Called on rank 0 only; no collectives inside rank0_call callbacks.
    return [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
