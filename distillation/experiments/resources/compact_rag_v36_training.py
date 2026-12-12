"""Standalone Label-First fixed-pair V3.6 runtime (embedded by build_rag_v36.py).

Utilities for full-sequence masking, K5 gating, pair windows and source spans are
extracted from rationale_localization.py. No localization/ordinal head is trained.
Four existing atomic LM codes represent the four semantic labels; every saved
prediction is mapped back to the unchanged benchmark serialization and scorer.
"""
from contextlib import nullcontext
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

V36_LABELS = ('R1', 'R2', 'SAME', 'MISSING')
V36_CODES = ('A', 'B', 'C', 'D')


def v36_attach_reviewers(api):
    for split, rows in api['prepared'].items():
        for row, raw in zip(rows, api['data'][split]):
            reviewer = str(raw.get('profileName') or raw.get('reviewer') or '').strip()
            if reviewer in ('', 'nan', 'None'):
                raise ValueError('Real reviewer identity is required for retrieval and clustered bootstrap.')
            row['reviewer'] = reviewer
            row['profileName'] = reviewer


def v36_selection(api, teacher):
    """Allow only the two known GPT0611 artifacts, never select/backfill IDs."""
    ref = api['REFERENCE_SELECTION'].get('fixed_pair_budget', api['REFERENCE_SELECTION'])
    allowed = api['V36_TEACHER_ARTIFACTS']
    sha = file_hash(api['TEACHER_FULL_PATH'])
    if sha not in allowed:
        raise ValueError('Teacher bytes differ from original GPT0611 or the recorded legacy k5gated artifact.')
    if signature([r['sample_hash'] for r in api['prepared']['train']]) != ref['data_hash']:
        raise ValueError('Gold training data differs from the frozen manifest.')
    ids = ref['selected_high_ids']
    if len(ids) != 1660 or len(set(ids)) != 1660 or ref['selected_low_ids']:
        raise ValueError('Expected exactly the fixed 1660 High IDs.')
    if any(i not in teacher or teacher[i]['priority'] != 'high' for i in ids):
        raise ValueError('A frozen High ID is no longer eligible; no backfill is allowed.')
    return sorted(ids), allowed[sha]


def v36_rag_index(api, output, retriever_revision):
    """Build BGE in an isolated process so no encoder CUDA state survives training."""
    import subprocess
    import sys
    path = output / 'sudo-rag-v36-index.json'
    expected = v36_train_identity(api['prepared']['train'])
    if path.exists():
        payload = json.loads(path.read_text())
        if (payload.get('schema') != RAG_V36_SCHEMA or payload.get('train_identity') != expected
                or payload.get('revision') != retriever_revision or payload.get('retriever') != api['RAG']['retriever_model']
                or payload.get('top_k') != api['RAG']['top_k']):
            raise ValueError('Existing RAG index differs; use a new OUTPUT_DIR.')
        return payload
    spec = {'splits': api['prepared'], 'retriever': api['RAG']['retriever_model'],
            'revision': retriever_revision, 'top_k': api['RAG']['top_k']}
    spec_path = output / 'rag_build_spec.json'
    write_json(spec_path, spec)
    runner = output / 'rag_v36_builder.py'
    runner.write_text(api['WORKER_CELLS']['source_spans'] + '\n\n' + api['WORKER_CELLS']['rag_v36'] + '\n\n'
        'if __name__ == "__main__":\n'
        '    import sys\n'
        '    spec = json.loads(Path(sys.argv[1]).read_text())\n'
        '    payload = build_v36_index(**spec)\n'
        '    Path(sys.argv[2]).write_text(json.dumps(payload, ensure_ascii=False))\n')
    subprocess.run([sys.executable, '-u', str(runner), str(spec_path), str(path)], check=True)
    return json.loads(path.read_text())


def v36_semantic_classes(row):
    values = dict(re.findall(r'(appearance|aroma|palate|taste)=(R1|R2|SAME|MISSING)', row['gold']))
    return [V36_LABELS.index(values[a]) for a in ASPECT_ORDER]


def v36_atomic_ids(tok):
    result = [tok.encode(code, add_special_tokens=False) for code in V36_CODES]
    if any(len(ids) != 1 for ids in result) or len({ids[0] for ids in result}) != 4:
        raise ValueError('A/B/C/D must be four distinct existing atomic Qwen tokens.')
    return [ids[0] for ids in result]


def encode_v36_pair(tok, rag, row, sidecar, supervision, api, split='train'):
    prompt = rag.prompt(tok, api['LABEL_FIRST_SYSTEM'], row, split)
    target = v36_code_target(row['gold'])
    if supervision is not None:
        target += '\n<EVIDENCE>\n' + format_evidence_lines(supervision['supervision'])
    # Reuse the original single-full-sequence offset/mask contract, including
    # BPE boundary validation; demos and the full query remain masked from loss.
    encoded = full_sequence_encoding(tok, '', '', target, lambda *_: prompt,
                                    api['MAX_INPUT_TOKENS'], api['MAX_TRAIN_TOKENS'], 1)
    ids = v36_atomic_ids(tok)
    boundary = len(prompt)
    positions, weights = [], [1.0] * len(encoded['input_ids'])
    for aspect, cls in zip(ASPECT_ORDER, v36_semantic_classes(row)):
        match = re.search(rf'{aspect}:\n([ABCD])(?:\n|$)', target)
        start, end = boundary + match.start(1), boundary + match.end(1)
        matches = [i for i, (s, e) in enumerate(encoded['offsets']) if s == start and e == end]
        if len(matches) != 1 or encoded['input_ids'][matches[0]] != ids[cls]:
            raise ValueError('Class code is not atomic in its actual full-sequence context.')
        positions.append(matches[0] - 1)  # causal logits immediately before the answer
        encoded['group_ids'][matches[0]] = -2  # Decision loss only; exclude vocabulary CE.
    # Match the cached inference path against full-string tokenization.
    running = prompt + 'appearance:\n'
    incremental = tok.encode(running, add_special_tokens=False)
    classes = v36_semantic_classes(row)
    for ai, cls in enumerate(classes):
        suffix = V36_CODES[cls] + (f'\n{ASPECT_ORDER[ai + 1]}:\n' if ai < 3 else '')
        incremental += tok.encode(suffix, add_special_tokens=False)
        running += suffix
        if tok.encode(running, add_special_tokens=False) != incremental:
            raise ValueError('RAG cached/full BPE boundary mismatch.')
    evidence_start = target.find('\n<EVIDENCE>')
    if evidence_start >= 0:
        char = boundary + evidence_start
        resp_start = encoded['prefix_end_index'] + 1
        for i in range(resp_start, len(encoded['offsets'])):
            s, e = encoded['offsets'][i]
            if s >= char or (e == s and i > resp_start and encoded['group_ids'][i - 1] == 2):
                encoded['group_ids'][i] = 2
        # Each evidence line (its syntax and NONE values included) receives the
        # same aspect reliability multiplier; denominator stays unweighted.
        for aspect in ASPECT_ORDER:
            match = re.search(rf'(?m)^{aspect}: Review 1: .*$', target)
            start, end = boundary + match.start(), boundary + match.end()
            for i, (s, e) in enumerate(encoded['offsets']):
                if s < end and e > start:
                    weights[i] = api['ASPECT_AUX_WEIGHTS'][aspect]
        mask_false_none_in_auxiliary(encoded, target, sidecar)
    return {k: encoded[k] for k in ('input_ids', 'labels', 'group_ids')} | {
        'weights': weights, 'positions': positions, 'classes': v36_semantic_classes(row),
        'pair_id': row['id'], 'prompt_tokens': encoded['prefix_end_index'] + 1,
        'selected_for_auxiliary': supervision is not None}


def prepare_v36(api):
    v36_attach_reviewers(api)
    if {s: len(r) for s, r in api['prepared'].items()} != {'train': 3320, 'val': 420, 'test': 410}:
        raise ValueError('V3.6 requires the exact 3320/420/410 benchmark splits.')
    if (api['STUDENT_MODEL'] != 'Qwen/Qwen3-1.7B' or api['NUM_GPUS'] != 2 or not api['QUANT_4BIT']
            or api['LABEL_SMOOTHING'] != 0.0 or api['MAX_REVIEW_CHARS'] is not None):
        raise ValueError('V3.6 benchmark/model/precision contract was changed.')
    expected = {'batch_size': 1, 'gradient_accumulation': 4, 'learning_rate': 2e-4,
                'epochs': {'rationale': 3}, 'lora_r': 16, 'lora_alpha': 32, 'lora_dropout': .05,
                'gradient_checkpointing': True}
    if any(api['TRAIN'][k] != value for k, value in expected.items()) or api['SEED'] != 42 or not api['SWAP_AUGMENTATION']:
        raise ValueError('V3.6 requires the declared seed42/3epoch/LoRA/DDP fixed-pair contract.')
    if (api['RAG']['min_similarity'] != MIN_SIMILARITY or api['RAG']['top_k'] != 32
            or api['RAG']['n_fewshot'] not in (1, 2) or api['RAG']['max_demo_words'] > 120
            or not 0 < api['RAG']['target_prompt_tokens'] <= api['RAG']['max_prompt_tokens'] or api['RAG']['max_prompt_tokens'] > api['MAX_INPUT_TOKENS']):
        raise ValueError('V3.6 retrieval threshold, role count and prompt caps must retain the specified contract.')
    output = Path(api['OUTPUT_DIR']) / 'semantic' / 'label_first'
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'provenance.json').exists():
        prior = json.loads((output / 'provenance.json').read_text())
    elif (output / 'preflight.json').exists():
        prior = json.loads((output / 'preflight.json').read_text())['config']
    else:
        prior = {}
    # Resolve once and reuse the prior immutable SHA for both retriever and Qwen.
    requested_revision = api['MODEL_REVISION']
    revision = resolve_model_revision(api['STUDENT_MODEL'],
        prior.get('model_revision', requested_revision) if requested_revision == 'main' else requested_revision)
    retriever_revision = resolve_model_revision(api['RAG']['retriever_model'], prior.get('retriever_revision', 'main'))
    api['RESOLVED_MODEL_REVISION'] = revision
    teacher = api['import_full_rationales']()
    selected, teacher_kind = v36_selection(api, teacher)
    # Fixed manifest IDs ONLY, for target supervision and demo compression alike.
    teacher = {i: teacher[i] for i in selected}
    rows = api['prepared']['train']
    snapshots = teacher_source_snapshots(api, rows, api['TEACHER_FULL_PATH'], teacher)
    spans, span_meta = build_source_spans(rows, teacher, selected, file_hash(api['TEACHER_FULL_PATH']),
                                         api['REFERENCE_SELECTION'], snapshots)
    mentions, graph = infer_gold_k5_review_mentions(rows)
    teacher, sidecars, gating = apply_gold_k5_gating_track_a(rows, teacher,
        {r['pair_id']: r for r in spans}, set(selected), mentions)
    print(f'K5 UNKNOWN clusters: {graph["unknown_cluster_count"]}; Teacher source: {teacher_kind}', flush=True)
    if teacher_kind == 'legacy_k5gated':
        print('WARNING: legacy k5gated input may already have erased UNKNOWN evidence; '
              'those spans cannot be restored. Original GPT0611 is preferred. '
              f'UNKNOWN clusters={graph["unknown_cluster_count"]}', flush=True)
    payload = v36_rag_index(api, output, retriever_revision)
    rag = CompactRAGV36(payload, rows, teacher, api['RAG'])
    for split, records in api['prepared'].items():
        for row in records:
            rag.register(row, split)
    tok = api['AutoTokenizer'].from_pretrained(api['STUDENT_MODEL'], revision=revision, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    encoded, swapped = [], []
    for row in rows:
        sc, sup = sidecars[row['id']], teacher.get(row['id'])
        encoded.append(encode_v36_pair(tok, rag, row, sc, sup, api))
        sr, ss, ssc = swap_track_a_pair(row, sup, sc)
        sr['_query_swapped'] = True
        swapped.append(encode_v36_pair(tok, rag, sr, ssc, ss, api))
    # Preflight BOTH inference orientations with pair text only. No held-out
    # Teacher, query labels, evidence, or reviewer graph enter prompt generation.
    for split in ('val', 'test'):
        for row in api['prepared'][split]:
            rag.prompt(tok, api['LABEL_FIRST_SYSTEM'], row, split)
            sr = v36_swap_query(row)
            rag.prompt(tok, api['LABEL_FIRST_SYSTEM'], sr, split)
    cfg = {'version': '3.6', 'model': api['STUDENT_MODEL'], 'model_revision': revision,
           'retriever_revision': retriever_revision, 'tokenizer': tokenizer_identity(tok),
           'train': api['TRAIN'], 'rag': api['RAG'], 'seed': api['SEED'], 'num_gpus': 2,
           'teacher_sha256': file_hash(api['TEACHER_FULL_PATH']), 'teacher_kind': teacher_kind,
           'selected_ids': selected, 'source_hashes': api['V36_SOURCE_HASHES'],
           'data_hashes': {s: content_hash(r) for s, r in api['prepared'].items()},
           'encoded_hash': content_hash(encoded), 'swapped_hash': content_hash(swapped),
           'index_hash': content_hash(payload), 'label_smoothing': 0.0,
           'aspect_aux_weights': api['ASPECT_AUX_WEIGHTS'], 'metric_loss': api['METRIC_LOSS'],
           'label_decision_weight': api['LABEL_DECISION_WEIGHT'],
           'format_loss_weight': api['FORMAT_LOSS_WEIGHT'],
           'evidence_loss_weight': api['EVIDENCE_LOSS_WEIGHT'], 'label_codes': dict(zip(V36_CODES, V36_LABELS)),
           'swap_augmentation': True, 'soup_epochs': [2.0, 2.5, 3.0],
           'soup': 'exact_merged_fp16_delta_BA', 'eval': 'step_synchronized_raw_logit_avg_sym_tta'}
    cfg['training_key'] = content_hash(cfg)
    # Guard ownership before replacing any provenance or encoded artifacts.
    for name in ('completed.json', 'training_started.json', 'provenance.json'):
        path = output / name
        if path.exists() and json.loads(path.read_text()).get('training_key') != cfg['training_key']:
            raise ValueError(f'{name} belongs to a different run; choose a new OUTPUT_DIR.')
    if (output / 'training_started.json').exists() and not (output / 'completed.json').exists():
        raise ValueError('Interrupted V3.6 run: preserve artifacts and use a fresh OUTPUT_DIR (resume is not implemented).')
    audit = list(rag.audit.values())
    prompt_lengths = [a['prompt_tokens'] for a in audit]
    write_json(output / 'preflight.json', {'config': cfg, 'k5_graph': graph, 'k5_gating': gating,
        'embedding': payload['embedding_audit'], 'retrieval_coverage': payload['coverage'],
        'prompt_tokens': {'max': max(prompt_lengths), 'p50': float(np.median(prompt_lengths)),
                          'p95': float(np.percentile(prompt_lengths, 95)),
                          'hard_cap': api['RAG']['max_prompt_tokens'],
                          'max_train_total': max(len(x['input_ids']) for x in encoded + swapped)},
        'shots_used': {str(n): sum(a['shots_used'] == n for a in audit) for n in (0, 1, 2)},
        'fixed_pairs': 3320, 'auxiliary_pairs': 1660, 'effective_pair_batch': 8,
        'updates_per_epoch': 415, 'planned_updates': 1245,
        'query_demos_alignment_count': len(audit),
        'prompt_reduction_over_55_percent_measured': all(n < 2711 * .45 for n in prompt_lengths)})
    write_json(output / 'rag_manifest.json', {'policy': RAG_V36_SCHEMA, 'queries': audit})
    write_json(output / 'teacher_priority_selection.json', {'fixed_pair_budget': api['REFERENCE_SELECTION'],
        'active_teacher_sha256': cfg['teacher_sha256'], 'active_teacher_kind': teacher_kind,
        'selected_high_ids': selected, 'selected_low_ids': [], 'no_reselection_or_backfill': True})
    write_json(output / 'gold_k5_audit.json', {'graph': graph, 'gating': gating, 'teacher_kind': teacher_kind})
    write_json(output / 'encoded.json', encoded)
    write_json(output / 'encoded_swapped.json', swapped)
    write_json(output / 'demo_teacher_gated.json', teacher)
    write_json(output / 'source_spans.json', list(sidecars.values()))
    write_json(output / 'source_spans.meta.json', span_meta | {'gated_content_hash': content_hash(list(sidecars.values()))})
    write_json(output / 'job.json', {'output': str(output), 'config': cfg, 'run_test': api['RUN_TEST']})
    print('V3.6 PREFLIGHT:', output / 'preflight.json', '| max prompt tokens:', max(prompt_lengths), flush=True)
    return {'output': str(output), 'config': cfg, 'run_test': api['RUN_TEST']}


def v36_swap_query(row):
    # Does not inspect Gold labels or Teacher supervision during inference.
    return dict(row, reviewText_1=row['reviewText_2'], reviewText_2=row['reviewText_1'],
                _query_swapped=not row.get('_query_swapped', False))


def v36_metric_loss(z, y, cfg):
    z = z.float()
    active_logit = torch.logsumexp(z[..., :3], dim=-1) - z[..., 3]
    active = y.ne(3)
    presence = F.binary_cross_entropy_with_logits(active_logit, active.float(),
        pos_weight=z.new_tensor(cfg['pos_weight']), reduction='none')
    targets = z.new_tensor([[.94, .01, .05], [.01, .94, .05], [.03, .03, .94]])
    smooth = -(targets[y.clamp_max(2)] * F.log_softmax(z[..., :3], dim=-1)).sum(-1)
    ordinal = smooth * active
    same = y.eq(2)
    # log(1 + exp(delta_R1/tau) + exp(delta_R2/tau)), stable in FP32.
    delta = (z[..., :2] - z[..., 2:3]) / cfg['tau']
    margin = torch.logsumexp(torch.cat([torch.zeros_like(delta[..., :1]), delta], dim=-1), dim=-1)
    confidence = margin * same
    return (presence + ordinal + cfg['lambda_conf'] * confidence).mean()


def v36_decoder(lm):
    base = lm.get_base_model() if hasattr(lm, 'get_base_model') else lm
    return base.model, base.lm_head


class CompactLabelFirstModel(nn.Module):
    """Compute vocab CE only at supervised target positions, in small chunks."""
    def __init__(self, lm, label_ids, config):
        super().__init__()
        self.lm, self.label_ids, self.config = lm, label_ids, config

    def forward(self, item):
        device = next(self.lm.parameters()).device
        ids = torch.tensor([item['input_ids']], device=device)
        decoder, head = v36_decoder(self.lm)
        hidden = decoder(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                         return_dict=True).last_hidden_state[0]
        labels = torch.tensor(item['labels'], device=device)
        groups = torch.tensor(item['group_ids'], device=device)
        weights = torch.tensor(item['weights'], device=device)
        pos = torch.nonzero(labels[1:].ne(-100), as_tuple=False).flatten() + 1
        # Checkpoint small LM-head CE chunks as well: otherwise backward retains
        # every [target_tokens, 151936] softmax, defeating chunked forward memory.
        ce_parts = []
        from torch.utils.checkpoint import checkpoint
        for chunk in pos.split(24):
            h, target = hidden[chunk - 1], labels[chunk]
            def chunk_ce(values, targets):
                return F.cross_entropy(head(values).float(), targets, reduction='none', label_smoothing=0.0)
            ce_parts.append(checkpoint(chunk_ce, h, target, use_reentrant=False))
        ce = torch.cat(ce_parts)
        gp = groups[pos]
        label_ce = (ce * gp.eq(1)).sum() / gp.eq(1).sum().clamp_min(1)
        evidence_ce = (ce * weights[pos] * gp.eq(2)).sum() / gp.eq(2).sum().clamp_min(1)
        readout = hidden[torch.tensor(item['positions'], device=device)]
        # Selecting LM-head rows before the matrix product yields the exact same
        # four raw logits, without materializing another full vocabulary tensor.
        with torch.autocast('cuda', enabled=False):
            z = F.linear(readout.float(), head.weight[self.label_ids].float())
        y = torch.tensor(item['classes'], device=device)
        metric = v36_metric_loss(z, y, self.config['metric_loss'])
        return (self.config['format_loss_weight'] * label_ce
                + self.config['evidence_loss_weight'] * evidence_ce
                + self.config['label_decision_weight'] * metric)


@torch.inference_mode()
def predict_v36_pair(lm, tok, rag, system, row, split):
    """Two cached directions share the fused decision at EVERY aspect step."""
    device = next(lm.parameters()).device
    decoder, head = v36_decoder(lm)
    label_ids = v36_atomic_ids(tok)
    prompts = [rag.prompt(tok, system, q, split) for q in (row, v36_swap_query(row))]
    directions = []
    for prompt in prompts:
        ids = tok.encode(prompt + 'appearance:\n', add_special_tokens=False)
        out = decoder(input_ids=torch.tensor([ids], device=device), use_cache=True, return_dict=True)
        with torch.autocast('cuda', enabled=False):
            z = F.linear(out.last_hidden_state[:, -1].float(), head.weight[label_ids].float())[0]
        directions.append([out.past_key_values, z])
    predictions, trace = [], []
    perm = [1, 0, 2, 3]
    for step, aspect in enumerate(ASPECT_ORDER):
        z12, z21 = directions[0][1], directions[1][1]
        fused = .5 * (z12.float() + z21[perm].float())
        cls = int(fused.argmax())
        predictions.append(f'{aspect}={V36_LABELS[cls]}')
        trace.append({'aspect': aspect, 'z12': z12.cpu().tolist(), 'z21_aligned': z21[perm].cpu().tolist(),
                      'z_avg': fused.cpu().tolist(), 'prediction': V36_LABELS[cls]})
        if step == 3:
            break
        for direction in (0, 1):
            local_cls = cls if direction == 0 else perm[cls]
            # Full and incremental tokenizations must agree exactly. The newline
            # around a code prevents '=R' style BPE merges and label leakage.
            suffix = V36_CODES[local_cls] + f'\n{ASPECT_ORDER[step + 1]}:\n'
            tokens = tok.encode(suffix, add_special_tokens=False)
            out = decoder(input_ids=torch.tensor([tokens], device=device), past_key_values=directions[direction][0],
                          use_cache=True, return_dict=True)
            with torch.autocast('cuda', enabled=False):
                z = F.linear(out.last_hidden_state[:, -1].float(), head.weight[label_ids].float())[0]
            directions[direction] = [out.past_key_values, z]
    return ' '.join(predictions), trace


def v36_evaluate(api, lm, tok, rag, split, tag, output):
    rank, world = torch.distributed.get_rank(), torch.distributed.get_world_size()
    rows = api['prepared'][split]
    lm.eval()
    results = []
    with torch.autocast('cuda', dtype=torch.float16):
        for i in range(rank, len(rows), world):
            prediction, trace = predict_v36_pair(lm, tok, rag, api['LABEL_FIRST_SYSTEM'], rows[i], split)
            results.append({'index': i, 'id': rows[i]['id'], 'prediction': prediction, 'logits': trace})
    gathered = [None] * world
    torch.distributed.all_gather_object(gathered, results)
    records = sorted([r for part in gathered for r in part], key=lambda r: r['index'])
    if [r['index'] for r in records] != list(range(len(rows))):
        raise ValueError('Distributed evaluation omitted/duplicated a benchmark pair.')
    score = api['score_predictions'](rows, [r['prediction'] for r in records])
    if rank == 0:
        path = output / f'{split}_{tag}_predictions.jsonl'
        path.write_text(''.join(json.dumps(r | {'gold': rows[r['index']]['gold'],
            'sample_hash': rows[r['index']]['sample_hash'], 'reviewer': rows[r['index']]['reviewer']},
            ensure_ascii=False) + '\n' for r in records))
        write_json(output / f'{split}_{tag}_metrics.json', score)
        print(f'{split} {tag}: Macro-Class F1={score["f1_macro_class"]:.6f}', flush=True)
    return {'tag': str(tag), 'metrics': score}, records


def v36_save_adapter(lm, tok, path, cfg, epoch, step):
    if torch.distributed.get_rank() == 0:
        path.mkdir(parents=True, exist_ok=True)
        lm.save_pretrained(path, safe_serialization=True)
        tok.save_pretrained(path)
        write_json(path / 'checkpoint_metadata.json', {'training_key': cfg['training_key'],
                   'model_revision': cfg['model_revision'], 'epoch': epoch, 'global_step': step,
                   'actual_epoch_fraction': step / 415.0})
    torch.distributed.barrier()


def load_v36_merged(cfg, checkpoints, weights, device):
    """W0_fp16 + sum(w_k * alpha_k/r_k * B_k@A_k), FP32 BA per module.

    Load exactly one base per GPU after releasing NF4 + optimizer. Never average
    A/B independently; all individual candidates use this SAME merged-FP16 path.
    """
    from peft import PeftConfig
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(cfg['model'], revision=cfg['model_revision'],
        dtype=torch.float16, device_map={'': device.index})
    if getattr(model.config, '_commit_hash', None) != cfg['model_revision']:
        raise ValueError('Merged FP16 base revision differs from the pinned training model.')
    modules = dict(model.named_modules())
    expected = {name for name in modules if name.split('.')[-1] in cfg['train']['lora_targets']}
    if not expected or len(weights) != len(checkpoints) or not math.isclose(sum(weights), 1.0):
        raise ValueError('Invalid exact-merge checkpoints/weights/target modules.')
    for path, weight in zip(checkpoints, weights):
        config = PeftConfig.from_pretrained(path)
        if config.use_rslora or config.use_dora or config.rank_pattern or config.alpha_pattern or config.fan_in_fan_out:
            raise ValueError('Exact V3.6 merge supports the declared plain LoRA linear configuration only.')
        if set(config.target_modules) != set(cfg['train']['lora_targets']) or config.bias != 'none' or config.modules_to_save:
            raise ValueError('Adapter targets/bias/modules-to-save differ from the V3.6 merge contract.')
        metadata = json.loads((Path(path) / 'checkpoint_metadata.json').read_text())
        if metadata['training_key'] != cfg['training_key'] or metadata['model_revision'] != cfg['model_revision']:
            raise ValueError('Adapter belongs to another training key/base revision.')
        state = load_file(str(Path(path) / 'adapter_model.safetensors'), device='cpu')
        merged = set()
        for key, A in state.items():
            if not key.endswith('.lora_A.weight'):
                continue
            prefix = key[:-len('.lora_A.weight')]
            B = state[prefix + '.lora_B.weight']
            name = prefix.removeprefix('base_model.model.')
            if name not in modules:
                raise ValueError(f'Unknown exact-merge module: {name}')
            merged.add(name)
            layer = modules[name]
            delta = B.float().to(device) @ A.float().to(device)
            delta.mul_(float(weight) * float(config.lora_alpha) / float(config.r))
            # Accumulate small deltas in FP32; cast the resulting weight once per
            # candidate below (avoid rounding away small changes at every add).
            if not hasattr(layer, '_v36_delta'):
                layer._v36_delta = delta
            else:
                layer._v36_delta.add_(delta)
        if merged != expected or len(state) != 2 * len(merged):
            raise ValueError('Adapter is incomplete or contains unexpected non-LoRA tensors.')
        del state
    for layer in modules.values():
        if hasattr(layer, '_v36_delta'):
            with torch.no_grad():
                layer.weight.copy_((layer.weight.float() + layer._v36_delta).half())
            del layer._v36_delta
    return model.eval()


def v36_bootstrap(rows, predictions, best, replicates=1000, seed=42):
    """Paired reviewer-cluster bootstrap using unchanged scorer and same draws."""
    clusters = {}
    for i, row in enumerate(rows):
        clusters.setdefault(row['reviewer'], []).append(i)
    if len(clusters) != 42:
        raise ValueError(f'Expected 42 validation reviewers, got {len(clusters)}.')
    keys, rng = sorted(clusters), np.random.default_rng(seed)
    # Precompute each reviewer's 3-class TP/FP/FN exactly as prf; resampling
    # these sufficient counts avoids 1000 slow Python parser/scorer traversals.
    gold = [parse_labels(r['gold']) for r in rows]
    counts = {}
    for name, preds in predictions.items():
        parsed = [parse_labels(p) for p in preds]
        tensor = np.zeros((len(keys), 3, 3), dtype=np.int64)
        for k, reviewer in enumerate(keys):
            for i in clusters[reviewer]:
                for aspect in ASPECT_ORDER:
                    y, p = gold[i][aspect], parsed[i][aspect]
                    for c, value in enumerate((1, -1, 0)):
                        tensor[k, c, 0] += int(y == value and p == value)
                        tensor[k, c, 1] += int(y != value and p == value)
                        tensor[k, c, 2] += int(y == value and p != value)
        counts[name] = tensor
    draws = rng.integers(0, len(keys), size=(replicates, len(keys)))
    scores = {}
    for name, tensor in counts.items():
        tp, fp, fn = tensor[draws].sum(axis=1).transpose(2, 0, 1)
        denominator = 2 * tp + fp + fn
        scores[name] = np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator > 0).mean(axis=1)
    return {'reviewers': len(keys), 'B': replicates, 'selected': best, 'seed': seed,
            'selection_adjustment': False,
            'paired_delta_selected_minus_candidate': {
                name: {'mean': float((scores[best] - values).mean()),
                       'ci95': np.quantile(scores[best] - values, [.025, .975]).tolist()}
                for name, values in scores.items() if name != best}}


def v36_rank0_state(output, key):
    """Only rank 0 reads ownership markers; broadcast BEFORE any writes/barrier."""
    result = [None]
    if torch.distributed.get_rank() == 0:
        try:
            completed = output / 'completed.json'
            started = output / 'training_started.json'
            done = json.loads(completed.read_text()) if completed.exists() else None
            begun = json.loads(started.read_text()) if started.exists() else None
            if done and done.get('training_key') == key:
                result[0] = {'state': 'complete', 'completed': done,
                             'test_needed': not (output / 'test_best_metrics.json').exists()}
            elif done or begun:
                result[0] = {'state': 'error', 'reason': 'OUTPUT_DIR is completed under another key or contains an interrupted run.'}
            else:
                result[0] = {'state': 'fresh'}
        except Exception as error:
            result[0] = {'state': 'error', 'reason': f'Cannot read run ownership: {error}'}
    torch.distributed.broadcast_object_list(result, src=0)
    if result[0]['state'] == 'error':
        raise ValueError(result[0]['reason'])
    torch.distributed.barrier()
    return result[0]


def run_v36_worker(api, job):
    from torch.nn.parallel import DistributedDataParallel as DDP
    from transformers import get_cosine_schedule_with_warmup
    cfg, output = job['config'], Path(job['output'])
    rank, local = int(os.environ['RANK']), int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    torch.distributed.init_process_group('nccl')
    device = torch.device('cuda', local)
    if torch.distributed.get_world_size() != 2:
        raise ValueError('V3.6 requires torchrun with two T4 ranks.')
    state = v36_rank0_state(output, cfg['training_key'])
    v36_attach_reviewers(api)
    if {s: content_hash(r) for s, r in api['prepared'].items()} != cfg['data_hashes']:
        raise ValueError('Worker benchmark data changed after preflight.')
    api['RESOLVED_MODEL_REVISION'] = cfg['model_revision']
    api['configure_reproducibility'](cfg['seed'])
    payload = json.loads((output / 'sudo-rag-v36-index.json').read_text())
    if content_hash(payload) != cfg['index_hash']:
        raise ValueError('RAG index changed after preflight.')
    teacher = {int(k): v for k, v in json.loads((output / 'demo_teacher_gated.json').read_text()).items()}
    rag = CompactRAGV36(payload, api['prepared']['train'], teacher, cfg['rag'])
    for split, rows in api['prepared'].items():
        for row in rows:
            rag.register(row, split)
    tok = api['AutoTokenizer'].from_pretrained(cfg['model'], revision=cfg['model_revision'], use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    checkpoints = [output / 'checkpoints' / f'epoch_{epoch:.1f}' for epoch in (2., 2.5, 3.)]
    if state['state'] == 'complete':
        winner = state['completed']['best_candidate']
        candidates = [output / 'checkpoints' / f'epoch_{winner}'] if winner != 'soup' else checkpoints
        if job['run_test'] and state['test_needed']:
            lm = load_v36_merged(cfg, candidates, [1 / len(candidates)] * len(candidates), device)
            v36_evaluate(api, lm, tok, rag, 'test', 'best', output)
        torch.distributed.barrier()
        return
    if rank == 0:
        write_json(output / 'training_started.json', {'training_key': cfg['training_key']})
        write_json(output / 'provenance.json', cfg)
        write_json(output / 'manifest.json', cfg | {'status': 'training'})
    torch.distributed.barrier()
    encoded = json.loads((output / 'encoded.json').read_text())
    swapped = json.loads((output / 'encoded_swapped.json').read_text())
    if content_hash(encoded) != cfg['encoded_hash'] or content_hash(swapped) != cfg['swapped_hash']:
        raise ValueError('Encoded train data changed after preflight.')
    lm, tok = api['load_student'](train=True)
    verify_loaded_identity(lm, tok, cfg)
    if native_compute_dtype() != torch.float16 or not lm.is_gradient_checkpointing:
        raise ValueError('Expected FP16 NF4 model with gradient checkpointing.')
    lm.config.use_cache = False
    wrapper = CompactLabelFirstModel(lm, v36_atomic_ids(tok), cfg)
    model = DDP(wrapper, device_ids=[local], broadcast_buffers=False, find_unused_parameters=False)
    import bitsandbytes as bnb
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.PagedAdamW8bit(params, lr=2e-4, weight_decay=cfg['train']['weight_decay'])
    windows = pair_windows(len(encoded), 2, 1, 4, cfg['seed'], 0)
    per_epoch = len(windows)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(math.ceil(per_epoch * 3 * .03)), per_epoch * 3)
    scaler = torch.amp.GradScaler('cuda')
    step, successful, history = 0, 0, []
    started = time.perf_counter()
    for epoch in range(3):
        model.train()
        # Exactly half the query IDs swap each epoch; all labels/evidence and
        # precomputed demo alignments come from that same orientation.
        swap_ids = list(range(len(encoded)))
        random.Random(cfg['seed'] + 36000 + epoch).shuffle(swap_ids)
        swap_ids = set(swap_ids[:len(encoded) // 2])
        total_loss = 0.0
        windows = pair_windows(len(encoded), 2, 1, 4, cfg['seed'], epoch)
        for wi, window in enumerate(windows):
            optimizer.zero_grad(set_to_none=True)
            denominator = sum(len(micro) for micro in window)
            for mi, micro in enumerate(window):
                idx = micro[rank]  # 3320 is divisible by both two ranks and batch eight
                item = (swapped if idx in swap_ids else encoded)[idx]
                context = model.no_sync() if mi < len(window) - 1 else nullcontext()
                with context:
                    with torch.autocast('cuda', dtype=torch.float16):
                        loss = model(item) * (2.0 / denominator)
                    scaler.scale(loss).backward()
                total_loss += float(loss.detach())
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
                successful += 1
            step += 1
            if rank == 0 and step % cfg['train']['logging_steps'] == 0:
                print(json.dumps({'epoch': epoch + (wi + 1) / per_epoch, 'step': step,
                                  'successful_updates': successful, 'lr': scheduler.get_last_lr()[0]}), flush=True)
            if epoch == 2 and wi + 1 == math.ceil(per_epoch / 2):
                v36_save_adapter(lm, tok, checkpoints[1], cfg, 2.5, step)
        if epoch in (1, 2):
            v36_save_adapter(lm, tok, checkpoints[0 if epoch == 1 else 2], cfg, epoch + 1., step)
        reduced = torch.tensor(total_loss, device=device)
        torch.distributed.all_reduce(reduced)
        history.append({'epoch': epoch + 1, 'loss': float(reduced) / (2 * per_epoch),
                        'swapped_query_count': len(swap_ids), 'attempted_updates': step,
                        'successful_updates': successful, 'scaler_skipped_updates': step - successful})
        if rank == 0:
            write_json(output / 'history.json', {'training': history, 'validation': []})
    # Release ALL owners of NF4/optimizer tensors before loading unquantized FP16.
    del model, wrapper, optimizer, scheduler, scaler, params, lm, loss
    gc.collect()
    torch.cuda.empty_cache()
    torch.distributed.barrier()
    validations, predictions, scores = [], {}, {}
    for tag, paths in [('2.0', [checkpoints[0]]), ('2.5', [checkpoints[1]]), ('3.0', [checkpoints[2]]), ('soup', checkpoints)]:
        lm = load_v36_merged(cfg, paths, [1 / len(paths)] * len(paths), device)
        validation, records = v36_evaluate(api, lm, tok, rag, 'val', tag, output)
        validations.append(validation)
        scores[tag] = validation['metrics']['f1_macro_class']
        predictions[tag] = [r['prediction'] for r in records]
        del lm
        gc.collect()
        torch.cuda.empty_cache()
        torch.distributed.barrier()
    best = max(scores, key=scores.get)  # deterministic individual-before-soup tie break
    if rank == 0:
        bootstrap = v36_bootstrap(api['prepared']['val'], predictions, best, replicates=1000, seed=cfg['seed'])
        write_json(output / 'val_reviewer_clustered_paired_bootstrap.json', bootstrap)
        write_json(output / 'history.json', {'training': history, 'validation': validations})
        print('PAIRED BOOTSTRAP:', json.dumps(bootstrap), flush=True)
        write_json(output / 'best_candidate.json', {'training_key': cfg['training_key'], 'candidate': best,
            'validation_macro_class_f1': scores[best], 'all_validation_scores': scores,
            'weights': [1/3] * 3 if best == 'soup' else [1.0], 'model_revision': cfg['model_revision']})
    torch.distributed.barrier()
    if job['run_test']:
        paths = checkpoints if best == 'soup' else [output / 'checkpoints' / f'epoch_{best}']
        lm = load_v36_merged(cfg, paths, [1 / len(paths)] * len(paths), device)
        v36_evaluate(api, lm, tok, rag, 'test', 'best', output)
        del lm
    if rank == 0:
        completed = {'training_key': cfg['training_key'], 'best_candidate': best,
            'validation_macro_class_f1': scores[best], 'attempted_updates': step,
            'successful_updates': successful, 'scaler_skipped_updates': step - successful,
            'training_and_eval_seconds': time.perf_counter() - started}
        write_json(output / 'manifest.json', cfg | completed | {'status': 'complete'})
        write_json(output / 'completed.json', completed)
    torch.distributed.barrier()


def launch_v36(api):
    import subprocess
    import sys
    sources = api['WORKER_CELLS']
    roles = ('settings', 'prompts', 'setup', 'data', 'metrics', 'baseline_helpers',
             'source_spans', 'localization_utilities', 'rag_v36', 'compact_training')
    if any(role not in sources for role in roles):
        raise ValueError('Run All from settings to capture every standalone worker cell.')
    api['V36_SOURCE_HASHES'] = {role: hashlib.sha256(sources[role].encode()).hexdigest()
                               for role in roles if role != 'settings'}
    job = prepare_v36(api)
    if api['PREPARE_ONLY']:
        return job
    output = Path(job['output'])
    worker = output / 'compact_v36_worker.py'
    worker.write_text('\n\n'.join(sources[role] for role in roles) + '''
if __name__ == '__main__':
    import sys
    job = json.loads(Path(sys.argv[1]).read_text())
    try:
        run_v36_worker(globals(), job)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
''')
    env = os.environ.copy()
    for key in ('LOCAL_RANK', 'RANK', 'WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT'):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES='0,1', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='1')
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
               str(worker), str(output / 'job.json')]
    with (output / 'train.log').open('a') as log:
        process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        for line in process.stdout:
            print(line, end='', flush=True)
            log.write(line)
            log.flush()
        code = process.wait()
    if code:
        raise RuntimeError(f'V3.6 worker exit={code}; see {output / "train.log"}')
    return job
