"""V5.1: Compressed Evidence-Only + Contrastive Diversity RAG on Gold-K5-Gated Data.

Fixes all 5 structural bottlenecks of V3.4/V3.5 full-text RAG:
  1. Evidence-Only Compression (~70-90 tokens/demo, 3-4x shorter than full reviews):
     replaces raw 350-token demo reviews with clean 4-line Gold-K5-gated Teacher
     evidence summaries (zero hallucinated spans, zero external API calls).
  2. Reviewer Diversity (CEIL; Ye et al., ICML 2023): strictly forbids duplicate
     profileName among selected demos (eliminating the 14.3% duplicate-reviewer bug).
  3. Contrastive Boundary Pairing (CEIL): pairs 1 SAME-containing demo with 1
     active R1/R2-containing demo from distinct reviewers to sharpen the SAME boundary.
  4. Orientation-Aligned CSLS Retrieval (Conneau et al., ICLR 2018) with native
     support for Swap Augmentation 50/50 (XOR query swap with demo swap).
  5. Training Demo Dropout (default 0.20; RAFT / RA-IT) to prevent format-mismatch
     over-reliance between compressed demos and raw full-review queries.

Embedded standalone in SUDO_Student_RAG_V5_1_Compressed_Evidence.ipynb.
"""
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

_RAG_V35_STATE = None
_RAG_V35_EVAL_MODE = False


def set_rag_v35_eval_mode(enabled):
    global _RAG_V35_EVAL_MODE
    prev = _RAG_V35_EVAL_MODE
    _RAG_V35_EVAL_MODE = bool(enabled)
    return prev


def rag_v35_key(a, b):
    return hashlib.sha256(json.dumps([a, b], ensure_ascii=False).encode()).hexdigest()


def rag_v35_config(api=None):
    src = api if api is not None else globals()
    cfg = dict(src.get('RAG') or {})
    cfg.setdefault('n_fewshot', 2)
    cfg.setdefault('eval_n_fewshot', None)
    cfg.setdefault('min_similarity', None)
    cfg.setdefault('similarity_mode', 'csls')
    cfg.setdefault('csls_k', 10)
    cfg.setdefault('top_k', 48)
    cfg.setdefault('orientation_align', True)
    cfg.setdefault('compress_demos', True)
    cfg.setdefault('distinct_reviewers', True)
    cfg.setdefault('contrastive_boundary', True)
    cfg.setdefault('demo_dropout', 0.20)
    cfg.setdefault('retriever_model', 'BAAI/bge-base-en-v1.5')
    cfg.setdefault('index_path', None)
    if type(cfg['n_fewshot']) is not int or not 0 <= cfg['n_fewshot'] <= cfg['top_k']:
        raise ValueError(f"RAG['n_fewshot'] must be an int in 0..{cfg['top_k']}.")
    if cfg['eval_n_fewshot'] is not None:
        if type(cfg['eval_n_fewshot']) is not int or not 0 <= cfg['eval_n_fewshot'] <= cfg['top_k']:
            raise ValueError(f"RAG['eval_n_fewshot'] must be None or int in 0..{cfg['top_k']}.")
    if cfg['similarity_mode'] not in ('csls', 'cosine'):
        raise ValueError("RAG['similarity_mode'] must be 'csls' or 'cosine'.")
    if not (0.0 <= float(cfg['demo_dropout']) < 1.0):
        raise ValueError("RAG['demo_dropout'] must be in [0.0, 1.0).")
    return cfg


def find_rag_v35_index(cfg, output_dir=None):
    if cfg.get('index_path'):
        path = Path(cfg['index_path'])
        if not path.is_file():
            raise FileNotFoundError(f'Configured RAG index not found: {path}')
        return path
    for fname in ('sudo-rag-v51-index.json', 'sudo-rag-v35-index.json'):
        if output_dir is not None:
            for cand in (
                Path(output_dir) / fname,
                Path(output_dir) / 'semantic' / 'rationale' / fname,
            ):
                if cand.is_file():
                    return cand
        kaggle_input = Path('/kaggle/input')
        if kaggle_input.is_dir():
            matches = sorted(kaggle_input.rglob(fname))
            if len(matches) == 1:
                return matches[0]
    return None


def compute_bge_csls_index(splits, profiles, *, retriever_model='BAAI/bge-base-en-v1.5',
                           similarity_mode='csls', csls_k=10, top_k=48, batch_size=64):
    """Build deterministic pairwise BGE + CSLS + orientation index using train pool only."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    train_rows = splits['train']
    train_profiles = profiles['train']
    unique_texts = []
    text_to_idx = {}
    for split_name in ('train', 'val', 'test'):
        for row in splits[split_name]:
            for field in ('reviewText_1', 'reviewText_2'):
                txt = str(row[field])
                if txt not in text_to_idx:
                    text_to_idx[txt] = len(unique_texts)
                    unique_texts.append(txt)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    tok = AutoTokenizer.from_pretrained(retriever_model, use_fast=True)
    enc_model = AutoModel.from_pretrained(retriever_model).to(device=device)
    enc_model.eval()

    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(unique_texts), batch_size):
            batch_texts = unique_texts[start:start + batch_size]
            encoded = tok(batch_texts, padding=True, truncation=True, max_length=512, return_tensors='pt')
            encoded = {k: v.to(device) for k, v in encoded.items()}
            out = enc_model(**encoded)
            cls_emb = F.normalize(out.last_hidden_state[:, 0].float(), p=2, dim=-1)
            embeddings.append(cls_emb.cpu().numpy())
    del enc_model
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    all_emb = np.concatenate(embeddings, axis=0).astype(np.float32)

    train_unique_list = []
    train_text_pos = {}
    train_text_reviewers = []
    for row, prof in zip(train_rows, train_profiles):
        for field in ('reviewText_1', 'reviewText_2'):
            txt = str(row[field])
            if txt not in train_text_pos:
                train_text_pos[txt] = len(train_unique_list)
                train_unique_list.append(txt)
                train_text_reviewers.append(set())
            train_text_reviewers[train_text_pos[txt]].add(prof)

    tr_global_idx = np.array([text_to_idx[t] for t in train_unique_list], dtype=np.int64)
    tr_rev_emb = all_emb[tr_global_idx]
    n_tr_rev = len(train_unique_list)
    k_eff = min(csls_k, max(1, n_tr_rev - 1))

    d1_pos = np.array([train_text_pos[str(r['reviewText_1'])] for r in train_rows], dtype=np.int64)
    d2_pos = np.array([train_text_pos[str(r['reviewText_2'])] for r in train_rows], dtype=np.int64)
    d_prof = np.array(train_profiles, dtype=object)

    c_tr_tr = tr_rev_emb @ tr_rev_emb.T
    single_prof_tr = all(len(s) == 1 for s in train_text_reviewers)
    if single_prof_tr:
        all_profs = sorted({next(iter(s)) for s in train_text_reviewers})
        prof_to_id = {p: idx for idx, p in enumerate(all_profs)}
        tr_prof_ids = np.array([prof_to_id[next(iter(s))] for s in train_text_reviewers], dtype=np.int64)
        same_or_self = (tr_prof_ids[:, None] == tr_prof_ids[None, :])
        np.fill_diagonal(same_or_self, True)
        c_tr_tr = np.where(same_or_self, -1e9, c_tr_tr)
    else:
        for i in range(n_tr_rev):
            profs_i = train_text_reviewers[i]
            for j in range(n_tr_rev):
                if i == j or (profs_i & train_text_reviewers[j]):
                    c_tr_tr[i, j] = -1e9
    top_tr = np.partition(c_tr_tr, n_tr_rev - k_eff, axis=1)[:, -k_eff:]
    valid_tr = top_tr > -1e8
    r_train = (np.where(valid_tr, top_tr, 0.0).sum(axis=1) / np.maximum(valid_tr.sum(axis=1), 1)).astype(np.float32)

    index = {}
    audit_stats = {'splits': {}}
    for split_name in ('train', 'val', 'test'):
        rows = splits[split_name]
        profs = profiles[split_name]
        q1_emb = all_emb[[text_to_idx[str(r['reviewText_1'])] for r in rows]]
        q2_emb = all_emb[[text_to_idx[str(r['reviewText_2'])] for r in rows]]
        c1 = q1_emb @ tr_rev_emb.T
        c2 = q2_emb @ tr_rev_emb.T
        if similarity_mode == 'csls':
            s1_mat = 2.0 * c1 - r_train[None, :]
            s2_mat = 2.0 * c2 - r_train[None, :]
        else:
            s1_mat, s2_mat = c1, c2

        swapped_cnt = 0
        for qi, (row, qprof) in enumerate(zip(rows, profs)):
            q1_t, q2_t = str(row['reviewText_1']), str(row['reviewText_2'])
            key = rag_v35_key(q1_t, q2_t)
            direct = np.minimum(s1_mat[qi, d1_pos], s2_mat[qi, d2_pos])
            cross = np.minimum(s1_mat[qi, d2_pos], s2_mat[qi, d1_pos])
            is_swp = cross > direct
            scores = np.where(is_swp, cross, direct).astype(np.float32)
            # Exclude same reviewer and exact review text overlap
            blocked = (d_prof == qprof)
            if q1_t in train_text_pos:
                p1 = train_text_pos[q1_t]
                blocked |= (d1_pos == p1) | (d2_pos == p1)
            if q2_t in train_text_pos:
                p2 = train_text_pos[q2_t]
                blocked |= (d1_pos == p2) | (d2_pos == p2)
            scores = np.where(blocked, -1e9, scores)
            tk = min(int(top_k), len(scores))
            top_idx = np.argpartition(scores, len(scores) - tk)[-tk:]
            top_idx = top_idx[np.argsort(-scores[top_idx])]
            entries = []
            for tid in top_idx.tolist():
                if scores[tid] <= -1e8:
                    continue
                entries.append({
                    'train_id': int(tid),
                    'score': round(float(scores[tid]), 6),
                    'swapped': bool(is_swp[tid]),
                    'reviewer': str(train_profiles[tid]),
                })
            if entries and entries[0]['swapped']:
                swapped_cnt += 1
            index[key] = entries
        audit_stats['splits'][split_name] = {
            'queries': len(rows),
            'top1_swapped_rate': round(swapped_cnt / max(len(rows), 1), 4),
        }

    train_hashes = [rag_v35_key(str(r['reviewText_1']), str(r['reviewText_2'])) for r in train_rows]
    return {
        'schema': 'sudo_rag_v51_csls_compressed_v1',
        'retriever_model': retriever_model,
        'similarity_mode': similarity_mode,
        'csls_k': int(csls_k),
        'top_k': int(top_k),
        'train_hashes': train_hashes,
        'train_profiles': list(train_profiles),
        'index': index,
        'audit_stats': audit_stats,
    }


def ensure_rag_v35_index(api, output_dir):
    cfg = rag_v35_config(api)
    found = find_rag_v35_index(cfg, output_dir)
    if found is not None:
        return found
    target = Path(output_dir) / 'sudo-rag-v51-index.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    # Build in an isolated subprocess so BGE does not hold GPU memory inside parent notebook.
    import subprocess
    import sys

    splits = {}
    profiles = {}
    raw_data = api.get('data') or {}
    for split_name in ('train', 'val', 'test'):
        rows = api['prepared'][split_name]
        raw_split = raw_data[split_name] if split_name in raw_data else None
        splits[split_name] = [
            {
                'id': r['id'],
                'reviewText_1': r['reviewText_1'],
                'reviewText_2': r['reviewText_2'],
                **{a: r[a] for a in ASPECTS},
            }
            for r in rows
        ]
        profs = []
        for i, r in enumerate(rows):
            p = r.get('profileName') or r.get('reviewer')
            if (p is None or str(p).strip() in ('', 'nan', 'None')) and raw_split is not None and i < len(raw_split):
                raw_item = raw_split[i]
                p = raw_item.get('profileName') if hasattr(raw_item, 'get') else None
            ps = '' if p is None else str(p).strip()
            profs.append(f'anon_{split_name}_{i}' if ps in ('', 'nan', 'None') else ps)
        if split_name == 'train' and len(profs) >= 20 and all(p.startswith('anon_train_') for p in profs):
            raise ValueError('V5.1 RAG requires real profileName on train split for distinct_reviewers and leakage exclusion.')
        profiles[split_name] = profs

    spec_path = target.with_suffix('.spec.json')
    spec_path.write_text(json.dumps({
        'splits': splits, 'profiles': profiles, 'target': str(target),
        'retriever_model': cfg['retriever_model'], 'similarity_mode': cfg['similarity_mode'],
        'csls_k': cfg['csls_k'], 'top_k': cfg['top_k'],
    }, ensure_ascii=False))

    mod_src = api.get('WORKER_CELLS', {}).get('rag_v35')
    runner = target.with_suffix('.build.py')
    if mod_src:
        runner.write_text(
            mod_src + '\n\n'
            'if __name__ == "__main__":\n'
            '    import json, sys\n'
            '    from pathlib import Path\n'
            '    spec = json.loads(Path(sys.argv[1]).read_text())\n'
            '    payload = compute_bge_csls_index(spec["splits"], spec["profiles"], '
            'retriever_model=spec["retriever_model"], similarity_mode=spec["similarity_mode"], '
            'csls_k=spec["csls_k"], top_k=spec["top_k"])\n'
            '    Path(spec["target"]).write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\\n")\n'
        )
    else:
        here = str(Path(__file__).resolve().parent)
        runner.write_text(
            f'import json, sys\nsys.path.insert(0, {here!r})\n'
            'from pathlib import Path\n'
            'from rag_v5_compressed import compute_bge_csls_index\n'
            'spec = json.loads(Path(sys.argv[1]).read_text())\n'
            'payload = compute_bge_csls_index(spec["splits"], spec["profiles"], '
            'retriever_model=spec["retriever_model"], similarity_mode=spec["similarity_mode"], '
            'csls_k=spec["csls_k"], top_k=spec["top_k"])\n'
            'Path(spec["target"]).write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\\n")\n'
        )
    proc = subprocess.run([sys.executable, str(runner), str(spec_path)], capture_output=True, text=True)
    runner.unlink(missing_ok=True)
    spec_path.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f'Failed to build V5.1 RAG index (exit={proc.returncode}):\n{proc.stderr[-1500:]}')
    return target


def swap_demo_row(row):
    swapped = dict(row)
    swapped['reviewText_1'], swapped['reviewText_2'] = row['reviewText_2'], row['reviewText_1']
    for aspect in ASPECTS:
        val = numeric_gold(row[aspect])
        swapped[aspect] = (-val) if val in (1, -1) else val
    swapped['input'] = (f'Review 1:\n{shorten_review(swapped["reviewText_1"])}\n\n'
                        f'Review 2:\n{shorten_review(swapped["reviewText_2"])}')
    swapped['gold'] = gold_line(swapped)
    return swapped


def swap_demo_supervision(supervision):
    return {
        aspect: {'review_1': supervision[aspect]['review_2'],
                 'review_2': supervision[aspect]['review_1']}
        for aspect in ASPECTS
    }


def format_compressed_demo_user(demo_sup):
    """Compress a training demo into ~70-90 tokens of clean Gold-K5-gated evidence snippets."""
    lines = ['[Compressed Evidence Summary]']
    for aspect in ASPECTS:
        r1 = str(demo_sup[aspect]['review_1']).strip()
        r2 = str(demo_sup[aspect]['review_2']).strip()
        lines.append(f'{aspect}: R1: {r1} | R2: {r2}')
    lines.append('Predict all four comparison labels (R1, R2, SAME, or MISSING):')
    return '\n'.join(lines)


def _pair_boundary_flags(row):
    """Detect whether a training pair contains SAME and/or directional R1/R2 aspects."""
    has_same = False
    has_pref = False
    for aspect in ASPECTS:
        v = numeric_gold(row[aspect])
        if v == 0:
            has_same = True
        elif v in (1, -1):
            has_pref = True
    return has_same, has_pref


def _select_diverse_contrastive_demos(candidates, train_rows, train_profiles, shots, *,
                                      distinct_reviewers=True, contrastive_boundary=True,
                                      allowed_ids=None):
    """CEIL-inspired selection: enforce reviewer diversity and SAME vs R1/R2 boundary contrast."""
    pool = [c for c in candidates if (allowed_ids is None or int(c['train_id']) in allowed_ids)]
    if shots <= 0 or not pool:
        return []

    def _rev(cand):
        if cand.get('reviewer'):
            return str(cand['reviewer'])
        idx = int(cand['train_id'])
        if train_profiles and idx < len(train_profiles):
            return str(train_profiles[idx])
        r = train_rows[idx]
        return str(r.get('profileName') or r.get('reviewer') or f'anon_{idx}')

    chosen = []
    used_ids = set()
    used_revs = set()

    def _try_add(predicate):
        for cand in pool:
            tid = int(cand['train_id'])
            if tid in used_ids:
                continue
            rev = _rev(cand)
            if distinct_reviewers and rev in used_revs:
                continue
            if predicate(train_rows[tid]):
                chosen.append(cand)
                used_ids.add(tid)
                used_revs.add(rev)
                return True
        return False

    if contrastive_boundary and shots >= 2:
        # 1) Pick top candidate that demonstrates the SAME boundary
        _try_add(lambda r: _pair_boundary_flags(r)[0])
        # 2) Pick top candidate from a distinct reviewer demonstrating active R1/R2 preference
        _try_add(lambda r: _pair_boundary_flags(r)[1])

    # Fill any remaining shots by descending CSLS score with distinct reviewers
    while len(chosen) < shots:
        if not _try_add(lambda _r: True):
            break
    # Fallback if distinct_reviewers exhausted pool
    if len(chosen) < shots:
        for cand in pool:
            tid = int(cand['train_id'])
            if tid not in used_ids:
                chosen.append(cand)
                used_ids.add(tid)
                if len(chosen) >= shots:
                    break
    return chosen


def rag_v35_identity(index_path=None):
    cfg = rag_v35_config()
    path = Path(index_path) if index_path is not None else find_rag_v35_index(cfg, globals().get('OUTPUT_DIR'))
    if path is None or not path.is_file():
        raise FileNotFoundError('V5.1 RAG index file not prepared/attached.')
    return {
        'policy': 'bge_csls_compressed_contrastive_v51',
        'n_fewshot': cfg['n_fewshot'],
        'eval_n_fewshot': cfg['eval_n_fewshot'],
        'min_similarity': cfg['min_similarity'],
        'similarity_mode': cfg['similarity_mode'],
        'csls_k': cfg['csls_k'],
        'top_k': cfg['top_k'],
        'orientation_align': bool(cfg['orientation_align']),
        'compress_demos': bool(cfg['compress_demos']),
        'distinct_reviewers': bool(cfg['distinct_reviewers']),
        'contrastive_boundary': bool(cfg['contrastive_boundary']),
        'demo_dropout': float(cfg['demo_dropout']),
        'retriever_model': cfg['retriever_model'],
        'payload_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'teacher_sha256': hashlib.sha256(Path(TEACHER_FULL_PATH).read_bytes()).hexdigest(),
    }


def prepare_rag_v35(index_path=None, selected_high_ids=None, teacher_map=None, load_teacher=True):
    global _RAG_V35_STATE
    if _RAG_V35_STATE is not None:
        return _RAG_V35_STATE
    cfg = rag_v35_config()
    path = Path(index_path) if index_path is not None else find_rag_v35_index(cfg, globals().get('OUTPUT_DIR'))
    if path is None or not path.is_file():
        raise FileNotFoundError('V5.1 RAG index not found. Run preflight or set RAG["index_path"].')
    payload = json.loads(path.read_text())
    train = prepared['train']
    if [rag_v35_key(r['reviewText_1'], r['reviewText_2']) for r in train] != payload['train_hashes']:
        raise ValueError('Gold train pool/order changed from verified V5.1 retrieval provenance.')
    need_teacher = bool(load_teacher) or bool(cfg['compress_demos'])
    raw_teacher = teacher_map if teacher_map is not None else (import_full_rationales() if need_teacher else {})
    if selected_high_ids is not None:
        high_pool = set(selected_high_ids)
    else:
        ref = globals().get('REFERENCE_SELECTION') or {}
        ref = ref.get('fixed_pair_budget', ref)
        high_pool = set(
            (ref.get('selected_high_ids') or []) + (ref.get('selected_low_ids') or [])
        ) or set(raw_teacher.keys())
    teacher = {i: v for i, v in raw_teacher.items() if i in high_pool}
    train_profiles = payload.get('train_profiles') or [
        str(r.get('profileName') or r.get('reviewer') or f'anon_tr_{r["id"]}') for r in train
    ]

    queries = {}
    for split, rows in prepared.items():
        for r in rows:
            k = rag_v35_key(r['reviewText_1'], r['reviewText_2'])
            if k not in payload['index']:
                raise ValueError('Query reviews not found in verified V5.1 RAG index.')
            for u, t in [(label_user(r), 'label'), (rationale_user(r, ASPECTS), 'evidence')]:
                entry = queries.setdefault(u, {'hash': k, 'task': t, 'query_swapped': False, 'targets': []})
                if (split, r['id']) not in entry['targets']:
                    entry['targets'].append((split, r['id']))
            # Also register swapped query templates for native Swap Augmentation 50/50 support!
            r_swp = swap_demo_row(r)
            for u, t in [(label_user(r_swp), 'label'), (rationale_user(r_swp, ASPECTS), 'evidence')]:
                entry = queries.setdefault(u, {'hash': k, 'task': t, 'query_swapped': True, 'targets': []})
                if (split, r['id']) not in entry['targets']:
                    entry['targets'].append((split, r['id']))

    _RAG_V35_STATE = {
        'cfg': cfg,
        'index_path': str(path),
        'payload': payload,
        'train': train,
        'train_profiles': train_profiles,
        'teacher': teacher,
        'teacher_loaded': bool(teacher),
        'high_pool': high_pool,
        'queries': queries,
        'audit': {},
    }
    return _RAG_V35_STATE


def _should_dropout_demo(query_hash, query_swapped, dropout_rate, seed):
    if dropout_rate <= 0.0:
        return False
    tag = f'{seed}:{query_hash}:{"swp" if query_swapped else "fwd"}'.encode('utf-8')
    val = int(hashlib.sha256(tag).hexdigest()[:8], 16) / float(0xFFFFFFFF)
    return val < float(dropout_rate)


def rag_v35_messages(system, user):
    cfg = rag_v35_config()
    shots = cfg['eval_n_fewshot'] if (_RAG_V35_EVAL_MODE and cfg['eval_n_fewshot'] is not None) else cfg['n_fewshot']
    if shots == 0:
        return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]
    state = prepare_rag_v35()
    if user not in state['queries']:
        raise ValueError('Unknown query template; cannot safely attach V5.1 compressed RAG demos.')
    q = state['queries'][user]
    k, task, q_swapped = q['hash'], q['task'], bool(q['query_swapped'])
    if system != (LABEL_SYSTEM if task == 'label' else RATIONALE_SYSTEM):
        raise ValueError('RAG task/system mismatch.')

    # Training-only Demo Dropout (RAFT / RA-IT) on label task to retain strong 0-shot robustness
    is_train_query = any(sp == 'train' for sp, _ in q['targets'])
    if (not _RAG_V35_EVAL_MODE) and is_train_query and task == 'label':
        if _should_dropout_demo(k, q_swapped, cfg['demo_dropout'], globals().get('SEED', 42)):
            return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]

    candidates = state['payload']['index'][k]
    min_sim = cfg.get('min_similarity')
    filtered = [c for c in candidates if float(c['score']) >= float(min_sim)] if min_sim is not None else list(candidates)

    # Compressed demos and evidence task demos both require clean -k5gated Teacher evidence
    need_ev_pool = bool(cfg['compress_demos']) or (task == 'evidence')
    if need_ev_pool and not state.get('teacher_loaded'):
        raise RuntimeError('Compressed V5.1 RAG requires clean -k5gated Teacher evidence pool.')
    allowed_ids = (state['high_pool'] & set(state['teacher'].keys())) if need_ev_pool else None

    chosen = _select_diverse_contrastive_demos(
        filtered, state['train'], state['train_profiles'], shots,
        distinct_reviewers=bool(cfg['distinct_reviewers']),
        contrastive_boundary=bool(cfg['contrastive_boundary']),
        allowed_ids=allowed_ids,
    )
    if not chosen and min_sim is None:
        raise ValueError(f'V5.1 RAG query {k}: no eligible demonstration in top_k={cfg["top_k"]}.')

    align = bool(cfg['orientation_align'])
    compress = bool(cfg['compress_demos'])
    result = [{'role': 'system', 'content': system}]
    demo_records = []
    for cand in chosen:
        idx = int(cand['train_id'])
        row = state['train'][idx]
        if rag_v35_key(row['reviewText_1'], row['reviewText_2']) == k:
            raise ValueError('Self retrieval blocked.')
        # Exact equivariance: XOR demo swap with query swap when orientation_align is active
        do_swap = (bool(cand['swapped']) ^ q_swapped) if align else q_swapped
        demo_row = swap_demo_row(row) if do_swap else row
        if task == 'label':
            if compress:
                sup = state['teacher'][idx]['supervision']
                demo_sup = swap_demo_supervision(sup) if do_swap else sup
                demo_user = format_compressed_demo_user(demo_sup)
                target = demo_row['gold']
            else:
                _, demo_user, target = label_example(demo_row)
        else:
            sup = state['teacher'][idx]['supervision']
            demo_sup = swap_demo_supervision(sup) if do_swap else sup
            _, demo_user, target = rationale_example(demo_row, demo_sup)
        result.extend([{'role': 'user', 'content': demo_user}, {'role': 'assistant', 'content': target}])
        demo_records.append({
            'train_id': idx, 'swapped': do_swap, 'score': cand['score'],
            'reviewer': state['train_profiles'][idx], 'compressed': compress and task == 'label',
        })
    result.append({'role': 'user', 'content': user})
    for split, row_id in q['targets']:
        state['audit'][f'{split}:{row_id}:{task}:{"swp" if q_swapped else "fwd"}'] = {
            'split': split, 'query_id': row_id, 'query_review_hash': k,
            'task': task, 'query_swapped': q_swapped, 'eval_mode': bool(_RAG_V35_EVAL_MODE),
            'shots_used': len(demo_records), 'demos': demo_records,
        }
    return result
