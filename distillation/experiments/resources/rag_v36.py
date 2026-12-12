"""V3.6 compact, relation-balanced BGE cosine retrieval; embedded in the notebook.

Query lookup depends only on review text. Labels and optional gated evidence belong
to TRAIN demonstrations. Reversing a query reverses each demo's alignment decision.
"""
import hashlib
import json
from pathlib import Path
import re

if 'align_chunk' not in globals():
    try:
        from .evidence_source_spans import align_chunk
    except ImportError:
        from evidence_source_spans import align_chunk

MIN_SIMILARITY = 0.55
RAG_V36_SCHEMA = 'bge_cosine_mean_pair_compact_relation_v1'


def v36_pair_key(first, second):
    return hashlib.sha256(json.dumps([first, second], ensure_ascii=False).encode()).hexdigest()


def build_v36_index(splits, retriever, revision, top_k=32):
    """CLS BGE, normalized FP32 cosine; chunk long reviews without losing tokens."""
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    texts = sorted({str(r[f'reviewText_{s}']) for rows in splits.values() for r in rows for s in (1, 2)})
    tok = AutoTokenizer.from_pretrained(retriever, revision=revision, use_fast=True)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    model = AutoModel.from_pretrained(retriever, revision=revision).float().to(device).eval()
    width = min(int(tok.model_max_length), 512) - tok.num_special_tokens_to_add(pair=False)
    chunks, owners, weights, lengths = [], [], [], []
    for owner, txt in enumerate(texts):
        ids = tok(txt, add_special_tokens=False, truncation=False)['input_ids']
        if not ids:
            raise ValueError('Empty review cannot have a cosine embedding.')
        lengths.append(len(ids))
        for start in range(0, len(ids), width):
            part = ids[start:start + width]
            chunks.append(tok.prepare_for_model(part, add_special_tokens=True, return_attention_mask=True))
            owners.append(owner)
            weights.append(len(part))
    if sum(weights) != sum(lengths):
        raise ValueError('BGE token coverage must be exactly 100%.')
    vectors = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(chunks), 64):
            batch = tok.pad(chunks[start:start + 64], padding=True, return_tensors='pt').to(device)
            cls = torch.nn.functional.normalize(model(**batch).last_hidden_state[:, 0].float(), dim=-1)
            for i, value in enumerate(cls.cpu().numpy(), start):
                vectors[owners[i]] += value * weights[i]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or (norms <= 0).any():
        raise ValueError('Invalid/zero BGE embeddings.')
    vectors /= norms
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    lookup = {txt: i for i, txt in enumerate(texts)}
    train = splits['train']
    d1 = vectors[[lookup[r['reviewText_1']] for r in train]]
    d2 = vectors[[lookup[r['reviewText_2']] for r in train]]
    index, coverage = {}, {}
    for split, rows in splits.items():
        counts = []
        for q in rows:
            q1, q2 = (vectors[lookup[q[f'reviewText_{s}']]] for s in (1, 2))
            direct = .5 * (d1 @ q1 + d2 @ q2)
            cross = .5 * (d2 @ q1 + d1 @ q2)
            scores = np.maximum(direct, cross)
            valid = [i for i, d in enumerate(train)
                     if q['reviewer'] != d['reviewer']
                     and not ({q['reviewText_1'], q['reviewText_2']} & {d['reviewText_1'], d['reviewText_2']})]
            ranked = sorted(valid, key=lambda i: (-float(scores[i]), train[i]['id']))[:top_k]
            key = v36_pair_key(q['reviewText_1'], q['reviewText_2'])
            values = [{'demo_id': train[i]['id'], 'similarity': float(scores[i]),
                       'direct': float(direct[i]), 'cross': float(cross[i])} for i in ranked]
            if key in index and index[key] != values:
                raise ValueError('Duplicate review pair has inconsistent reviewer exclusions.')
            index[key] = values
            counts.append(sum(x['similarity'] >= MIN_SIMILARITY for x in values))
        coverage[split] = {'queries': len(rows), 'zero_above_threshold': counts.count(0),
                           'one_above_threshold': counts.count(1), 'two_or_more': sum(n >= 2 for n in counts)}
    return {'schema': RAG_V36_SCHEMA, 'retriever': retriever, 'revision': revision,
            'top_k': top_k, 'index': index,
            'train_identity': v36_train_identity(train),
            'embedding_audit': {'reviews': len(texts), 'chunks': len(chunks), 'token_coverage': 1.0,
                                'chunked_reviews': sum(n > width for n in lengths), 'pooling': 'length_weighted_normalized_CLS'},
            'coverage': coverage}


def v36_train_identity(rows):
    return hashlib.sha256(json.dumps([(r['id'], r['reviewer'], r['reviewText_1'], r['reviewText_2'], r['gold'])
                                      for r in rows], ensure_ascii=False).encode()).hexdigest()


def compact_v36_side(text, evidence, budget=60):
    """Preserve ALL available aspect chunks or reject the compressed demo.

    Repeated occurrences are grounded for text compression, even when they
    cannot define a unique localization target. Never substitute a blind head
    crop while retaining labels for evidence that was removed.
    """
    sentences = [(m.start(), m.end(), m.group().strip())
                 for m in re.finditer(r'.+?(?:[.!?](?=\s|$)|\n|$)', text, re.S) if m.group().strip()]
    chunks = [c.strip() for value in evidence if isinstance(value, str) and value.strip().upper() != 'NONE'
              for c in value.split(';') if c.strip()]
    if not chunks:
        return '', 'no_grounded_aspect_evidence'
    spans = []
    for chunk in chunks:
        aligned = align_chunk(text, chunk)
        hit = aligned if aligned['status'] == 'valid' else (
            aligned['candidates'][0] if aligned['status'] == 'ambiguous' and aligned['candidates'] else None)
        if hit is None:
            return '', 'required_chunk_not_contiguous'
        spans.append((hit['start'], hit['end']))
    priority = [i for i, (s, e, _) in enumerate(sentences)
                if any(s < right and e > left for left, right in spans)]
    selected = list(priority)
    used = sum(len(sentences[i][2].split()) for i in selected) + max(0, len(selected) - 1)
    if selected and used <= budget:
        for i in range(len(sentences)):
            cost = len(sentences[i][2].split()) + 1
            if i not in selected and used + cost <= budget:
                selected.append(i)
                used += cost
        return ' […] '.join(sentences[i][2] for i in sorted(selected)), 'complete_sentences_all_chunks'
    merged = []
    for left, right in sorted(set(spans)):
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], right))
        else:
            merged.append((left, right))
    excerpts = ' […] '.join(text[left:right] for left, right in merged)
    if len(excerpts.split()) > budget:
        return '', 'required_evidence_exceeds_budget'
    return excerpts, 'grounded_excerpts_all_chunks'


class CompactRAGV36:
    def __init__(self, payload, train, teacher, config):
        if payload['schema'] != RAG_V36_SCHEMA or payload['train_identity'] != v36_train_identity(train):
            raise ValueError('V3.6 index schema/train identity mismatch.')
        self.payload, self.train, self.teacher, self.config = payload, {r['id']: r for r in train}, teacher, config
        self.queries = {}
        self.audit = {}

    def register(self, row, split):
        # Pair text is not a unique row identity in SUDO; self-text and reversed
        # pairs must have separate forward/reverse audit records.
        self.queries[(split, row['id'])] = (v36_pair_key(row['reviewText_1'], row['reviewText_2']), row['reviewer'])

    def select(self, row, split='train'):
        base, reviewer = self.queries[(split, row['id'])]
        query_swap = bool(row.get('_query_swapped', False))
        candidates = [c for c in self.payload['index'][base]
                      if c['similarity'] >= float(self.config['min_similarity']) and c['demo_id'] in self.teacher]
        # Role 1 maximizes similarity among decisive pairs. Role 2 prefers the
        # palate/taste-active subset of SAME-rich pairs, then maximizes similarity.
        decisive = [c for c in candidates if len(re.findall(r'=(?:R1|R2)\b', self.train[c['demo_id']]['gold'])) >= 2]
        same = [c for c in candidates if self.train[c['demo_id']]['gold'].count('=SAME') >= 2]
        preferred = [c for c in same if any(f'{a}=MISSING' not in self.train[c['demo_id']]['gold'] for a in ('palate', 'taste'))]
        role_pools = [(decisive, 'decisive'),
                      (preferred + [c for c in same if c not in preferred], 'same_rich')]
        result = []
        used = set()
        for pool, role in role_pools[:int(self.config['n_fewshot'])]:
            for c in pool:
                if c['demo_id'] in used:
                    continue
                demo = self.train[c['demo_id']]
                if reviewer == demo['reviewer'] or {row['reviewText_1'], row['reviewText_2']} & {demo['reviewText_1'], demo['reviewText_2']}:
                    raise ValueError('Reviewer/shared-review leakage blocked.')
                # Recompute the strict comparison, including ties: XOR would swap a
                # tied demo for a reversed query even though the crossed branch did not win.
                swapped = (c['direct'] > c['cross']) if query_swap else (c['cross'] > c['direct'])
                sup = self.teacher.get(demo['id'], {}).get('supervision', {})
                # An active demo label must not survive after Teacher compression
                # has removed either side's aspect evidence. No inferred cue labels.
                if any(f'{a}=MISSING' not in demo['gold'] and any(
                        str(sup.get(a, {}).get(f'review_{side}', 'NONE')).strip().upper() == 'NONE'
                        for side in (1, 2)) for a in ('appearance', 'aroma', 'palate', 'taste')):
                    continue
                overhead = len(v36_review_user('', '').split()) + len(v36_code_target(demo['gold']).split())
                side_budget = (int(self.config['max_demo_words']) - overhead) // 2
                sides, methods = [], []
                for side in ((2, 1) if swapped else (1, 2)):
                    text, method = compact_v36_side(demo[f'reviewText_{side}'],
                        [sup.get(a, {}).get(f'review_{side}') for a in ('appearance', 'aroma', 'palate', 'taste')],
                        budget=side_budget)
                    sides.append(text)
                    methods.append(method)
                if not all(sides):
                    continue  # Never invent/truncate a sentence to fill a demo slot.
                gold = demo['gold']
                if swapped:
                    gold = re.sub(r'\bR[12]\b', lambda m: 'R2' if m.group() == 'R1' else 'R1', gold)
                words = len(v36_review_user(*sides).split()) + len(v36_code_target(gold).split())
                if words > int(self.config['max_demo_words']):
                    raise ValueError('Compact demonstration exceeds its complete 120-word budget.')
                result.append({'demo_id': demo['id'], 'similarity': c['similarity'], 'swapped_flag': swapped,
                               'role': role, 'reviews': sides, 'gold': gold, 'compression': methods,
                               'direct': c['cross'] if query_swap else c['direct'],
                               'cross': c['direct'] if query_swap else c['cross'],
                               'evidence_sides_swapped': swapped, 'words': words})
                used.add(c['demo_id'])
                break  # First renderable candidate for this role, not merely top-1.
        return result

    def prompt(self, tok, system, row, split):
        selected = self.select(row, split)
        def render(demos):
            messages = [{'role': 'system', 'content': system}]
            for demo in demos:
                messages.extend([{'role': 'user', 'content': v36_review_user(*demo['reviews'])},
                                 {'role': 'assistant', 'content': v36_code_target(demo['gold'])}])
            messages.append({'role': 'user', 'content': v36_review_user(row['reviewText_1'], row['reviewText_2'])})
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        original_shots = len(selected)
        prompt = render(selected)
        # Prefer two shots. Keep the last eligible demo beyond the soft ceiling
        # when it still fits the hard cap; never truncate demo/query text.
        while len(selected) > 1 and len(tok(prompt, add_special_tokens=False)['input_ids']) > self.config['target_prompt_tokens']:
            selected.pop()
            prompt = render(selected)
        while selected and len(tok(prompt, add_special_tokens=False)['input_ids']) > self.config['max_prompt_tokens']:
            selected.pop()
            prompt = render(selected)
        tokens = len(tok(prompt, add_special_tokens=False)['input_ids'])
        if tokens > self.config['max_prompt_tokens']:
            raise ValueError(f'Query {split}:{row["id"]} alone has {tokens} tokens > hard prompt cap; reviews are never truncated.')
        query_swap = bool(row.get('_query_swapped', False))
        key = f'{split}:{row["id"]}:{"swp" if query_swap else "fwd"}'
        self.audit[key] = {'split': split, 'query_id': row['id'], 'query_hash': v36_pair_key(row['reviewText_1'], row['reviewText_2']),
                           'query_swapped': query_swap,
                           'demo_ids': [d['demo_id'] for d in selected],
                           'similarity': [d['similarity'] for d in selected],
                           'swapped_flag': [d['swapped_flag'] for d in selected],
                           'demos': selected, 'shots_used': len(selected), 'budget_dropped': original_shots - len(selected),
                           'prompt_tokens': tokens}
        return prompt


def v36_review_user(first, second):
    return f'Review 1:\n{first}\n\nReview 2:\n{second}\n\nClassify all four aspects.'


def v36_code_target(gold):
    codes = {'R1': 'A', 'R2': 'B', 'SAME': 'C', 'MISSING': 'D'}
    values = dict(re.findall(r'(appearance|aroma|palate|taste)=(R1|R2|SAME|MISSING)', gold))
    return '\n'.join(f'{aspect}:\n{codes[values[aspect]]}' for aspect in ('appearance', 'aroma', 'palate', 'taste'))
