"""V3.5: CSLS hubness-normalized + orientation-aligned pairwise retrieval for SUDO RA-IT.

Grounded in:
  - Xie et al. (COLING 2025): Retrieval Augmented Instruction Tuning (RA-IT) & On-Demand eval.
  - Conneau et al. (ICLR 2018) & Sakhawat et al. (2026): CSLS hubness mitigation.
  - Wang et al. (2023) & Liusie et al. (EACL 2024): Pairwise order equivariance.

Embedded verbatim in SUDO_Student_Rationale_V3_5.ipynb and usable as a standalone builder.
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
    cfg.setdefault('similarity_mode', 'csls')  # 'csls' or 'cosine'
    cfg.setdefault('csls_k', 10)
    cfg.setdefault('top_k', 32)
    cfg.setdefault('orientation_align', True)
    cfg.setdefault('retriever_model', 'BAAI/bge-base-en-v1.5')
    cfg.setdefault('index_path', None)
    if type(cfg['n_fewshot']) is not int or not 0 <= cfg['n_fewshot'] <= cfg['top_k']:
        raise ValueError(f"RAG['n_fewshot'] must be an int in 0..{cfg['top_k']}.")
    if cfg['eval_n_fewshot'] is not None:
        if type(cfg['eval_n_fewshot']) is not int or not 0 <= cfg['eval_n_fewshot'] <= cfg['top_k']:
            raise ValueError(f"RAG['eval_n_fewshot'] must be None or int in 0..{cfg['top_k']}.")
    if cfg['similarity_mode'] not in ('csls', 'cosine'):
        raise ValueError("RAG['similarity_mode'] must be 'csls' or 'cosine'.")
    if type(cfg['csls_k']) is not int or cfg['csls_k'] < 1:
        raise ValueError("RAG['csls_k'] must be a positive integer.")
    if type(cfg['top_k']) is not int or cfg['top_k'] < 1:
        raise ValueError("RAG['top_k'] must be a positive integer.")
    return cfg


def find_rag_v35_index(cfg, output_dir=None):
    if cfg.get('index_path'):
        path = Path(cfg['index_path'])
        if not path.is_file():
            raise FileNotFoundError(f'Configured RAG index not found: {path}')
        return path
    if output_dir is not None:
        for cand in (
            Path(output_dir) / 'sudo-rag-v35-index.json',
            Path(output_dir) / 'semantic' / 'rationale' / 'sudo-rag-v35-index.json',
        ):
            if cand.is_file():
                return cand
    kaggle_input = Path('/kaggle/input')
    if kaggle_input.is_dir():
        matches = sorted(kaggle_input.rglob('sudo-rag-v35-index.json'))
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f'Multiple sudo-rag-v35-index.json found; set RAG["index_path"] explicitly: {matches}')
    return None


def compute_bge_csls_index(splits, profiles, *, retriever_model='BAAI/bge-base-en-v1.5',
                           similarity_mode='csls', csls_k=10, top_k=32, batch_size=64):
    """Build deterministic pairwise BGE + CSLS + orientation index using train pool only.

    Strictly train-only hubness neighborhood r_K(d) (zero val/test leakage) and strict
    reviewer/text disjointness between query and candidate demos.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    train_rows = splits['train']
    train_profiles = profiles['train']
    # Deduplicate all review texts across splits for fast single-pass encoding.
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
    # Keep BGE-base (110M) in FP32 to avoid pure-FP16 LayerNorm drift (~4s on T4 in isolated subprocess).
    enc_model = AutoModel.from_pretrained(retriever_model).to(device=device)
    enc_model.eval()

    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(unique_texts), batch_size):
            batch_texts = unique_texts[start:start + batch_size]
            encoded = tok(batch_texts, padding=True, truncation=True, max_length=512, return_tensors='pt')
            encoded = {k: v.to(device) for k, v in encoded.items()}
            out = enc_model(**encoded)
            # Official BGE-v1.5 pooling: CLS representation + L2 normalization.
            cls_emb = F.normalize(out.last_hidden_state[:, 0].float(), p=2, dim=-1)
            embeddings.append(cls_emb.cpu().numpy())
    del enc_model
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    all_emb = np.concatenate(embeddings, axis=0).astype(np.float32)  # [U, D]

    # Collect unique train reviews and their reviewer sets for strict train-only CSLS hubness.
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
    tr_rev_emb = all_emb[tr_global_idx]  # [U_tr, D]
    n_tr_rev = len(train_unique_list)
    k_eff = min(csls_k, max(1, n_tr_rev - 1))

    # Pair-level lookup tables into tr_rev_emb
    d1_pos = np.array([train_text_pos[str(r['reviewText_1'])] for r in train_rows], dtype=np.int64)
    d2_pos = np.array([train_text_pos[str(r['reviewText_2'])] for r in train_rows], dtype=np.int64)
    d_prof = np.array(train_profiles, dtype=object)

    # Train-only local neighborhood density r_K(d) excluding same-reviewer reviews.
    c_tr_tr = tr_rev_emb @ tr_rev_emb.T  # [U_tr, U_tr]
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

    # Precompute missing counts per train pair for hubness/MISSING audit.
    def pair_missing_count(row):
        cnt = 0
        for a in ('appearance', 'aroma', 'palate', 'taste'):
            v = row[a]
            if v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() in ('', 'nan', 'None', '2', 'MISSING'):
                cnt += 1
        return cnt
    train_missing_counts = np.array([pair_missing_count(r) for r in train_rows], dtype=np.int32)

    index = {}
    audit_stats = {}
    for split_name in ('train', 'val', 'test'):
        rows = splits[split_name]
        profs = profiles[split_name]
        # Compute unique query review embeddings for this split
        q_texts = []
        q_map = {}
        for row in rows:
            for field in ('reviewText_1', 'reviewText_2'):
                txt = str(row[field])
                if txt not in q_map:
                    q_map[txt] = len(q_texts)
                    q_texts.append(txt)
        q_emb = all_emb[np.array([text_to_idx[t] for t in q_texts], dtype=np.int64)]  # [U_q, D]
        cos_q_tr = q_emb @ tr_rev_emb.T  # [U_q, U_tr]

        # Precompute r_K(q) against train reviews (masking same reviewer/exact text)
        q_prof_by_idx = [set() for _ in range(len(q_texts))]
        for row, prof in zip(rows, profs):
            q_prof_by_idx[q_map[str(row['reviewText_1'])]].add(prof)
            q_prof_by_idx[q_map[str(row['reviewText_2'])]].add(prof)

        if single_prof_tr and all(len(s) == 1 for s in q_prof_by_idx):
            q_prof_ids = np.array([prof_to_id.get(next(iter(s)), -1) for s in q_prof_by_idx], dtype=np.int64)
            mask_invalid_mat = (q_prof_ids[:, None] >= 0) & (q_prof_ids[:, None] == tr_prof_ids[None, :])
            for qi, q_txt in enumerate(q_texts):
                tj = train_text_pos.get(q_txt)
                if tj is not None:
                    mask_invalid_mat[qi, tj] = True
            masked_cos_mat = np.where(mask_invalid_mat, -1e9, cos_q_tr)
            if similarity_mode == 'csls':
                top_q = np.partition(masked_cos_mat, n_tr_rev - k_eff, axis=1)[:, -k_eff:]
                valid_q = top_q > -1e8
                r_q_vec = (np.where(valid_q, top_q, 0.0).sum(axis=1, keepdims=True) / np.maximum(valid_q.sum(axis=1, keepdims=True), 1))
                sim_q_tr = (2.0 * cos_q_tr - r_q_vec - r_train[None, :]).astype(np.float32)
            else:
                sim_q_tr = cos_q_tr.astype(np.float32)
        else:
            sim_q_tr = np.empty_like(cos_q_tr)
            for qi in range(len(q_texts)):
                row_cos = cos_q_tr[qi].copy()
                q_txt = q_texts[qi]
                q_ps = q_prof_by_idx[qi]
                mask_invalid = np.array([
                    (train_unique_list[j] == q_txt) or bool(q_ps & train_text_reviewers[j])
                    for j in range(n_tr_rev)
                ], dtype=bool)
                masked_cos = np.where(mask_invalid, -1e9, row_cos)
                if similarity_mode == 'csls':
                    top_qi = np.partition(masked_cos, n_tr_rev - k_eff)[-k_eff:]
                    valid_qi = top_qi > -1e8
                    r_q = float(np.where(valid_qi, top_qi, 0.0).sum() / max(int(valid_qi.sum()), 1))
                    sim_q_tr[qi] = 2.0 * row_cos - r_q - r_train
                else:
                    sim_q_tr[qi] = row_cos

        demo_counter = Counter()
        swapped_top2 = 0
        total_top2 = 0
        demo_missing_slots = 0
        top2_scores = []
        top2_orient_margins = []
        for row, prof in zip(rows, profs):
            k = rag_v35_key(row['reviewText_1'], row['reviewText_2'])
            q1i = q_map[str(row['reviewText_1'])]
            q2i = q_map[str(row['reviewText_2'])]
            s11 = sim_q_tr[q1i, d1_pos]
            s22 = sim_q_tr[q2i, d2_pos]
            s12 = sim_q_tr[q1i, d2_pos]
            s21 = sim_q_tr[q2i, d1_pos]
            s_dir = np.minimum(s11, s22)
            s_cross = np.minimum(s12, s21)
            scores = np.maximum(s_dir, s_cross)
            # Enforce strict reviewer & text disjointness
            q_set = {str(row['reviewText_1']), str(row['reviewText_2'])}
            invalid = (d_prof == prof)
            if str(row['reviewText_1']) in train_text_pos:
                p1 = train_text_pos[str(row['reviewText_1'])]
                invalid |= (d1_pos == p1) | (d2_pos == p1)
            if str(row['reviewText_2']) in train_text_pos:
                p2 = train_text_pos[str(row['reviewText_2'])]
                invalid |= (d1_pos == p2) | (d2_pos == p2)
            scores = np.where(invalid, -1e9, scores)
            # Deterministic tie-breaking by ascending train_id
            order = np.lexsort((np.arange(len(train_rows)), -scores))
            chosen = []
            for idx in order[:top_k]:
                idx = int(idx)
                if scores[idx] <= -1e8:
                    continue
                demo = train_rows[idx]
                if demo['reviewText_1'] in q_set or demo['reviewText_2'] in q_set:
                    continue
                swapped = bool(s_cross[idx] > s_dir[idx])
                chosen.append({
                    'train_id': idx,
                    'swapped': swapped,
                    'score': round(float(scores[idx]), 6),
                    's_dir': round(float(s_dir[idx]), 6),
                    's_cross': round(float(s_cross[idx]), 6),
                })
            if not chosen:
                raise ValueError(f'No valid disjoint retrieval candidates for {split_name} id={row["id"]}.')
            index[k] = chosen
            for cand in chosen[:2]:
                demo_counter[cand['train_id']] += 1
                swapped_top2 += int(cand['swapped'])
                total_top2 += 1
                demo_missing_slots += int(train_missing_counts[cand['train_id']])
                top2_scores.append(float(cand['score']))
                top2_orient_margins.append(abs(float(cand['s_dir']) - float(cand['s_cross'])))

        probs = np.array(list(demo_counter.values()), dtype=np.float64)
        probs = probs / max(probs.sum(), 1.0)
        demo_perplexity = float(np.exp(-(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum())) if len(probs) else 0.0
        sc_arr = np.array(top2_scores, dtype=np.float64) if top2_scores else np.zeros(1)
        audit_stats[split_name] = {
            'queries': len(rows),
            'unique_top2_demos': len(demo_counter),
            'top2_demo_perplexity': round(demo_perplexity, 2),
            'max_top2_demo_freq': max(demo_counter.values()) if demo_counter else 0,
            'top5_most_frequent_demos': demo_counter.most_common(5),
            'top2_swapped_fraction': round(swapped_top2 / max(total_top2, 1), 4),
            'top2_mean_abs_orient_margin': round(float(np.mean(top2_orient_margins)) if top2_orient_margins else 0.0, 5),
            'top2_score_quantiles': {
                'min': round(float(sc_arr.min()), 4),
                'p25': round(float(np.percentile(sc_arr, 25)), 4),
                'median': round(float(np.median(sc_arr)), 4),
                'p95': round(float(np.percentile(sc_arr, 95)), 4),
                'max': round(float(sc_arr.max()), 4),
            },
            'top2_demo_missing_rate': round(demo_missing_slots / max(4 * total_top2, 1), 4),
            'train_pool_missing_rate': round(float(train_missing_counts.sum()) / (4 * len(train_rows)), 4),
        }

    return {
        'schema': 'sudo-rag-v35-csls-oriented-v1',
        'retriever': retriever_model,
        'similarity_mode': similarity_mode,
        'csls_k': int(csls_k),
        'top_k': int(top_k),
        'train_hashes': [rag_v35_key(r['reviewText_1'], r['reviewText_2']) for r in train_rows],
        'audit_stats': audit_stats,
        'index': index,
    }


def ensure_rag_v35_index(api, output_dir):
    """Locate precomputed V3.5 index or build it cleanly in an isolated subprocess (zero parent CUDA memory)."""
    import subprocess
    import sys

    cfg = rag_v35_config(api)
    existing = find_rag_v35_index(cfg, output_dir=output_dir)
    if existing is not None:
        payload = json.loads(existing.read_text())
        expected_hashes = [rag_v35_key(r['reviewText_1'], r['reviewText_2']) for r in api['prepared']['train']]
        if payload.get('train_hashes') == expected_hashes and payload.get('similarity_mode') == cfg['similarity_mode']:
            if (payload.get('csls_k') == cfg['csls_k'] and payload.get('retriever') == cfg['retriever_model']
                    and int(payload.get('top_k', 0)) >= int(cfg['top_k'])):
                print('REUSE verified V3.5 RAG index:', existing, '| stats:', payload.get('audit_stats'), flush=True)
                return existing

    target = Path(output_dir) / 'sudo-rag-v35-index.json'
    if existing == target and (Path(output_dir) / 'manifest.json').exists():
        raise ValueError(
            f'Refusing to overwrite existing {target} in completed run directory {output_dir}; '
            'choose a new OUTPUT_DIR when changing RAG retrieval settings.'
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    if 'WORKER_CELLS' in api and 'rag_v35' in api['WORKER_CELLS']:
        helper_src = api['WORKER_CELLS']['rag_v35']
    else:
        helper_src = Path(__file__).read_text()

    runner = target.parent / '_build_rag_v35_index_runner.py'
    runner_code = (
        helper_src + '\n\n'
        'if __name__ == "__main__":\n'
        '    import json, sys\n'
        '    from pathlib import Path\n'
        '    from datasets import load_dataset\n'
        '    spec = json.loads(Path(sys.argv[1]).read_text())\n'
        '    raw = load_dataset(spec["dataset_path"])\n'
        '    limits = spec.get("data_limits") or {}\n'
        '    splits, profiles = {}, {}\n'
        '    for s, src in [("train", "train"), ("val", "validation"), ("test", "test")]:\n'
        '        ds = raw[src]\n'
        '        cap = limits.get(s)\n'
        '        if cap is not None: ds = ds.select(range(min(int(cap), len(ds))))\n'
        '        splits[s] = [{k: row[k] for k in ("reviewText_1", "reviewText_2", "appearance", "aroma", "palate", "taste")}\n'
        '                     for row in ds]\n'
        '        for i, row in enumerate(splits[s]): row["id"] = i\n'
        '        profs = []\n'
        '        for i, row in enumerate(ds):\n'
        '            p = row.get("profileName")\n'
        '            ps = "" if p is None else str(p).strip()\n'
        '            profs.append(f"anon_{s}_{i}" if ps in ("", "nan", "None") else ps)\n'
        '        profiles[s] = profs\n'
        '    payload = compute_bge_csls_index(\n'
        '        splits, profiles,\n'
        '        retriever_model=spec["retriever_model"],\n'
        '        similarity_mode=spec["similarity_mode"],\n'
        '        csls_k=spec["csls_k"],\n'
        '        top_k=spec["top_k"],\n'
        '    )\n'
        '    out_p = Path(spec["output_path"])\n'
        '    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")\n'
        '    tmp_p.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\\n")\n'
        '    tmp_p.replace(out_p)\n'
        '    print("BUILT V3.5 RAG INDEX:", spec["output_path"], json.dumps(payload["audit_stats"]), flush=True)\n'
    )
    runner.write_text(runner_code)
    spec_path = target.parent / '_build_rag_v35_spec.json'
    spec_path.write_text(json.dumps({
        'dataset_path': str(api['DATASET_PATH']),
        'data_limits': dict(api.get('DATA_LIMITS') or {}),
        'retriever_model': cfg['retriever_model'],
        'similarity_mode': cfg['similarity_mode'],
        'csls_k': cfg['csls_k'],
        'top_k': cfg['top_k'],
        'output_path': str(target),
    }))
    print(f'Building V3.5 {cfg["similarity_mode"].upper()} BGE index in isolated subprocess...', flush=True)
    sub_env = dict(os.environ, PYTHONUNBUFFERED='1')
    sub_env.setdefault('CUDA_VISIBLE_DEVICES', '0')
    tail_lines = []
    with subprocess.Popen(
        [sys.executable, '-u', str(runner), str(spec_path)],
        env=sub_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    ) as proc:
        for line in proc.stdout:
            print(line, end='', flush=True)
            tail_lines.append(line.rstrip())
            if len(tail_lines) > 30:
                tail_lines.pop(0)
        rc = proc.wait()
    if rc != 0 or not target.is_file():
        tail = '\n'.join(tail_lines)
        raise RuntimeError(f'Failed to build V3.5 RAG index (exit={rc}). Subprocess output:\n{tail}')
    runner.unlink(missing_ok=True)
    spec_path.unlink(missing_ok=True)
    return target


def swap_demo_row(row):
    """Align demo review ordering (R1 <-> R2) and dual gold labels (1 <-> -1) without mutating train data."""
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
    if TEACHER_SUPERVISION == 'explanation':
        return supervision
    return {aspect: {'review_1': supervision[aspect]['review_2'],
                     'review_2': supervision[aspect]['review_1']} for aspect in ASPECTS}


def rag_v35_identity(index_path=None):
    cfg = rag_v35_config()
    path = Path(index_path) if index_path is not None else find_rag_v35_index(cfg, globals().get('OUTPUT_DIR'))
    if path is None or not path.is_file():
        raise FileNotFoundError('V3.5 RAG index file not prepared/attached.')
    return {
        'policy': 'bge_csls_orientation_aligned_v35',
        'n_fewshot': cfg['n_fewshot'],
        'eval_n_fewshot': cfg['eval_n_fewshot'],
        'min_similarity': cfg['min_similarity'],
        'similarity_mode': cfg['similarity_mode'],
        'csls_k': cfg['csls_k'],
        'top_k': cfg['top_k'],
        'orientation_align': bool(cfg['orientation_align']),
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
        raise FileNotFoundError('V3.5 RAG index not found. Run preflight or set RAG["index_path"].')
    payload = json.loads(path.read_text())
    train = prepared['train']
    if [rag_v35_key(r['reviewText_1'], r['reviewText_2']) for r in train] != payload['train_hashes']:
        raise ValueError('Gold train pool/order changed from verified V3.5 retrieval provenance.')
    need_teacher = bool(load_teacher) and ((cfg['n_fewshot'] > 0) or (cfg['eval_n_fewshot'] or 0) > 0)
    raw_teacher = teacher_map if teacher_map is not None else (import_full_rationales() if need_teacher else {})
    if selected_high_ids is not None:
        high_pool = set(selected_high_ids)
    else:
        ref = globals().get('REFERENCE_SELECTION') or {}
        ref = ref.get('fixed_pair_budget', ref)
        high_pool = set(ref.get('selected_high_ids') or [i for i, item in raw_teacher.items() if item.get('priority') == 'high'])
    # Strictly lock Teacher pool to the fixed manifest IDs (1,660 pairs); never pull outside/low-priority evidence.
    teacher = {i: v for i, v in raw_teacher.items() if i in high_pool}
    queries = {}
    for split, rows in prepared.items():
        for r in rows:
            k = rag_v35_key(r['reviewText_1'], r['reviewText_2'])
            if k not in payload['index']:
                raise ValueError('Query reviews not found in verified V3.5 RAG index.')
            for u, t in [(label_user(r), 'label'), (rationale_user(r, ASPECTS), 'evidence')]:
                entry = queries.setdefault(u, {'hash': k, 'task': t, 'targets': []})
                if (split, r['id']) not in entry['targets']:
                    entry['targets'].append((split, r['id']))
    _RAG_V35_STATE = {
        'cfg': cfg,
        'index_path': str(path),
        'payload': payload,
        'train': train,
        'teacher': teacher,
        'teacher_loaded': bool(teacher_map is not None or need_teacher),
        'high_pool': high_pool,
        'queries': queries,
        'audit': {},
    }
    return _RAG_V35_STATE


def rag_v35_messages(system, user):
    cfg = rag_v35_config()
    shots = cfg['eval_n_fewshot'] if (_RAG_V35_EVAL_MODE and cfg['eval_n_fewshot'] is not None) else cfg['n_fewshot']
    if shots == 0:
        return [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]
    state = prepare_rag_v35()
    if user not in state['queries']:
        raise ValueError('Unknown query template; cannot safely attach V3.5 RAG demos.')
    q = state['queries'][user]
    k, task = q['hash'], q['task']
    if system != (LABEL_SYSTEM if task == 'label' else RATIONALE_SYSTEM):
        raise ValueError('RAG task/system mismatch.')
    candidates = state['payload']['index'][k]
    min_sim = cfg.get('min_similarity')
    if min_sim is not None:
        filtered = [c for c in candidates if float(c['score']) >= float(min_sim)]
    else:
        filtered = list(candidates)
    if task == 'label':
        chosen = filtered[:shots]
    else:
        if not state.get('teacher_loaded'):
            raise RuntimeError('Evidence RAG prompt requested but Teacher pool was not loaded (eval-only worker state).')
        chosen = [c for c in filtered if c['train_id'] in state['teacher'] and c['train_id'] in state['high_pool']][:shots]
        if not chosen and min_sim is None:
            raise ValueError(f'RAG query {k}: no valid manifest-selected evidence demonstration in top_k={cfg["top_k"]}.')
    align = bool(cfg['orientation_align'])
    result = [{'role': 'system', 'content': system}]
    demo_records = []
    for cand in chosen:
        idx = int(cand['train_id'])
        row = state['train'][idx]
        if rag_v35_key(row['reviewText_1'], row['reviewText_2']) == k:
            raise ValueError('Self retrieval blocked.')
        do_swap = align and bool(cand['swapped'])
        demo_row = swap_demo_row(row) if do_swap else row
        if task == 'label':
            _, demo_user, target = label_example(demo_row)
        else:
            sup = state['teacher'][idx]['supervision']
            demo_sup = swap_demo_supervision(sup) if do_swap else sup
            _, demo_user, target = rationale_example(demo_row, demo_sup)
        result.extend([{'role': 'user', 'content': demo_user}, {'role': 'assistant', 'content': target}])
        demo_records.append({'train_id': idx, 'swapped': do_swap, 'score': cand['score']})
    result.append({'role': 'user', 'content': user})
    for split, row_id in q['targets']:
        state['audit'][f'{split}:{row_id}:{task}'] = {
            'split': split, 'query_id': row_id, 'query_review_hash': k,
            'task': task, 'eval_mode': bool(_RAG_V35_EVAL_MODE),
            'shots_used': len(demo_records), 'demos': demo_records,
        }
    return result


if __name__ == '__main__':
    import argparse
    import pandas as pd

    parser = argparse.ArgumentParser(description='Precompute sudo-rag-v35-index.json with BGE + CSLS + orientation.')
    parser.add_argument('--data-dir', default=str(Path(__file__).resolve().parents[3] / 'data/sudo/data/reviews'))
    parser.add_argument('--output', default=str(Path(__file__).with_name('sudo-rag-v35-index.json')))
    parser.add_argument('--model', default='BAAI/bge-base-en-v1.5')
    parser.add_argument('--mode', choices=('csls', 'cosine'), default='csls')
    parser.add_argument('--csls-k', type=int, default=10)
    parser.add_argument('--top-k', type=int, default=32)
    args = parser.parse_args()

    splits, profiles = {}, {}
    for split, fname in [('train', 'train'), ('val', 'validation'), ('test', 'test')]:
        df = pd.read_csv(Path(args.data_dir) / f'beer-com-reviews_{fname}.csv')
        recs = df.to_dict('records')
        for i, r in enumerate(recs):
            r['id'] = i
        splits[split] = recs
        profs = []
        for i, r in enumerate(recs):
            p = r.get('profileName')
            ps = '' if p is None else str(p).strip()
            profs.append(f'anon_{split}_{i}' if ps in ('', 'nan', 'None') else ps)
        profiles[split] = profs
    payload = compute_bge_csls_index(splits, profiles, retriever_model=args.model,
                                     similarity_mode=args.mode, csls_k=args.csls_k, top_k=args.top_k)
    Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, separators=(',', ':')) + '\n')
    print('Wrote:', args.output)
    print(json.dumps(payload['audit_stats'], indent=2))
