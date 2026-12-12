"""V5.0: Latent-Space kNN-RAG (0h train, 0 extra prompt tokens) for SUDO Track B models.

Grounded in:
  - Khandelwal et al. (ICLR 2020): kNN-LM (latent-space datastore interpolation).
  - Shi et al. (EMNLP 2022): kNN-Prompt (zero-training probability interpolation).
  - Conneau et al. (ICLR 2018): CSLS hubness mitigation on train-only neighborhood.

Architecture & Validation Discipline:
  - Supports ALL Track B checkpoints: query (V9), query_ordinal (V9.1),
    query_raokupper (V9.2), pooling (V8), pooling_nullsink (V8.1).
  - Builds a symmetric 6,640-entry Train datastore (3,320 fwd + 3,320 swp) of
    per-aspect 128-d latent vectors z_{i,a} and exact Gold labels (no ratings,
    no sentence CSVs, no Teacher evidence at inference).
  - Evaluates Symmetric TTA-kNN strictly via 5-Fold Reviewer-Grouped OOF-CV on
    Validation (420 pairs / 42 reviewers) + 1,000x Reviewer-Clustered Bootstrap.
  - EVAL_TEST = False by default (strictly Val-only iteration).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ASPECT_ORDER = ['appearance', 'aroma', 'palate', 'taste']
CLASS_NAMES = ['R1', 'R2', 'SAME', 'MISSING']
CLASS_TO_ID = {c: i for i, c in enumerate(CLASS_NAMES)}
NUM_TO_SEM = {1: 'R1', -1: 'R2', 0: 'SAME', None: 'MISSING'}
SWAP_CLASS_PERM = np.array([1, 0, 2, 3], dtype=np.int64)

CLASSIFIER_SYSTEM = (
    "You are an expert beer-review analyst comparing two reviews written by the same person.\n"
    "Appearance: color, clarity, head/foam, lacing.\n"
    "Aroma: smell, nose, aroma notes.\n"
    "Palate: mouthfeel, body, carbonation, smoothness, texture.\n"
    "Taste: flavor, sweetness, bitterness, aftertaste, finish.\n"
    "R1: Review 1 is preferred. R2: Review 2 is preferred.\n"
    "SAME: both contain aspect evidence without a clear preference.\n"
    "MISSING: at least one review lacks sufficient aspect evidence.\n"
    "Use explicit aspect-specific information; do not invent information or external beer knowledge.\n"
    "Decide all four aspects using the four queries at the end."
)


# ---------------------------------------------------------------------------
# Data loading & official 3-class Macro-F1 evaluator
# ---------------------------------------------------------------------------
def numeric_gold(value):
    if value is None:
        return None
    s = str(value).strip()
    if s in ('', 'nan', 'None', 'null', 'MISSING'):
        return None
    if s == 'R1':
        return 1
    if s == 'R2':
        return -1
    if s == 'SAME':
        return 0
    val = int(float(s))
    if val == 2:
        return None
    if val not in (1, -1, 0):
        raise ValueError(f'Invalid gold value: {value!r}')
    return val


def gold_ids_from_row(row):
    return [CLASS_TO_ID[NUM_TO_SEM[numeric_gold(row[a])]] for a in ASPECT_ORDER]


def swap_row(row):
    out = dict(row)
    out['reviewText_1'], out['reviewText_2'] = row['reviewText_2'], row['reviewText_1']
    if 'beerId_1' in row and 'beerId_2' in row:
        out['beerId_1'], out['beerId_2'] = row['beerId_2'], row['beerId_1']
    for a in ASPECT_ORDER:
        v = numeric_gold(row[a])
        out[a] = (-v) if v in (1, -1) else v
    return out


def load_split_rows(data_root=None):
    """Load train/val/test review pairs from CSVs or HF dataset_dict under /kaggle/input or local."""
    import pandas as pd

    roots = []
    if data_root and Path(data_root).exists():
        roots.append(Path(data_root))
    for cand in (
        Path('/kaggle/input'),
        Path('distillation/track_1_data_upload/data'),
        Path('data/sudo/data/reviews'),
    ):
        if cand.exists():
            roots.append(cand)

    def _find(fname):
        for r in roots:
            direct = r / fname
            if direct.is_file():
                return direct
            hits = sorted(r.rglob(fname))
            if hits:
                return hits[0]
        return None

    csv_map = {}
    for split, fname in (
        ('train', 'beer-com-reviews_train.csv'),
        ('val', 'beer-com-reviews_validation.csv'),
        ('test', 'beer-com-reviews_test.csv'),
    ):
        p = _find(fname)
        if p is not None:
            csv_map[split] = p

    splits = {}
    if 'train' in csv_map and 'val' in csv_map:
        for split, p in csv_map.items():
            df = pd.read_csv(p)
            rows = []
            for idx, r in enumerate(df.to_dict('records')):
                r = dict(r)
                r['id'] = idx
                prof = r.get('profileName')
                ps = '' if prof is None else str(prof).strip()
                r['reviewer'] = f'anon_{split}_{idx}' if ps in ('', 'nan', 'None') else ps
                rows.append(r)
            splits[split] = rows
        return splits

    dd = _find('dataset_dict.json')
    if dd is not None:
        from datasets import load_from_disk
        ds = load_from_disk(str(dd.parent))
        for split, src in (('train', 'train'), ('val', 'validation'), ('test', 'test')):
            if src not in ds:
                continue
            rows = []
            for idx, item in enumerate(ds[src]):
                r = dict(item)
                r['id'] = idx
                prof = r.get('profileName')
                ps = '' if prof is None else str(prof).strip()
                r['reviewer'] = f'anon_{split}_{idx}' if ps in ('', 'nan', 'None') else ps
                rows.append(r)
            splits[split] = rows
        return splits

    raise FileNotFoundError(f'Could not locate SUDO review splits under {roots}.')


def discover_track_b_checkpoints(extra_paths=None):
    """Discover all Track B checkpoints (adapter_config.json + head.pt) on Kaggle or local."""
    found = {}
    roots = []
    for p in (extra_paths or ()):
        if p and Path(p).exists():
            roots.append(Path(p))
    for cand in (
        Path('/kaggle/input'),
        Path('/kaggle/working'),
        Path('distillation/track_1_data_upload/checkpoints'),
    ):
        if cand.exists():
            roots.append(cand)

    for root in roots:
        if (root / 'head.pt').is_file() and (root / 'adapter_config.json').is_file():
            cands = [root / 'head.pt']
        else:
            cands = sorted(root.rglob('head.pt'))
        for hp in cands:
            cdir = hp.parent
            if not (cdir / 'adapter_config.json').is_file():
                continue
            meta_p = cdir / 'checkpoint_metadata.json'
            meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {}
            arch = meta.get('architecture')
            if not arch:
                # Infer from folder name if metadata absent
                lname = cdir.name.lower()
                if ('v82' in lname or 'v8_2' in lname) or ('nullsink' in lname and 'raokupper' in lname):
                    arch = 'pooling_nullsink_raokupper'
                elif 'raokupper' in lname or 'v92' in lname or 'v9_2' in lname:
                    arch = 'query_raokupper'
                elif 'ord' in lname or 'v91' in lname or 'v9_1' in lname:
                    arch = 'query_ordinal'
                elif 'v81' in lname or 'v8_1' in lname or 'nullsink' in lname:
                    arch = 'pooling_nullsink'
                elif 'v8' in lname:
                    arch = 'pooling'
                else:
                    arch = 'query'
            key = cdir.name
            if key in found:
                continue
            found[key] = {
                'key': key,
                'path': str(cdir),
                'architecture': arch,
                'dimension': int(meta.get('dimension', 128)),
                'student_model': meta.get('student_model', 'Qwen/Qwen3-1.7B'),
                'model_revision': meta.get('model_revision'),
                'epoch': meta.get('epoch'),
                'run_name': meta.get('run_name', key),
            }
    return found


def score_predictions_array(gold_ids, pred_ids):
    """Exact SUDO official 3-class Macro-F1 (excluding MISSING/MISSING) + error taxonomy."""
    g = np.asarray(gold_ids, dtype=np.int64)
    p = np.asarray(pred_ids, dtype=np.int64)
    assert g.shape == p.shape and g.ndim == 2 and g.shape[1] == 4

    def _f1_3class(gf, pf):
        f1s = {}
        for cid, cname in enumerate(('R1', 'R2', 'SAME')):
            tp = int(((gf == cid) & (pf == cid)).sum())
            fp = int(((gf != cid) & (pf == cid)).sum())
            fn = int(((gf == cid) & (pf != cid)).sum())
            denom = 2 * tp + fp + fn
            f1s[cname] = (2.0 * tp / denom) if denom > 0 else 0.0
        return float(np.mean(list(f1s.values()))), f1s

    macro_f1, per_class = _f1_3class(g.reshape(-1), p.reshape(-1))
    per_aspect = {}
    for ai, a in enumerate(ASPECT_ORDER):
        af1, _ = _f1_3class(g[:, ai], p[:, ai])
        per_aspect[a] = round(af1, 4)

    exact = float((g == p).all(axis=1).mean())
    err_mask = g != p
    total_err = int(err_mask.sum())
    r_to_s = int((((g == 0) | (g == 1)) & (p == 2)).sum())
    s_to_r = int(((g == 2) & ((p == 0) | (p == 1))).sum())
    flips = int((((g == 0) & (p == 1)) | ((g == 1) & (p == 0))).sum())
    m_to_r = int(((g == 3) & (p != 3)).sum())
    r_to_m = int(((g != 3) & (p == 3)).sum())

    return {
        'f1_macro_class': round(macro_f1, 6),
        'pair_exact_match_accuracy': round(exact, 6),
        'per_class_f1': {k: round(v, 4) for k, v in per_class.items()},
        'same_gap': round(0.5 * (per_class['R1'] + per_class['R2']) - per_class['SAME'], 4),
        'per_aspect_f1': per_aspect,
        'errors': {
            'total': total_err,
            'same_vs_pref': r_to_s + s_to_r,
            'pref_to_same': r_to_s,
            'same_to_pref': s_to_r,
            'flips': flips,
            'm_to_r_fp': m_to_r,
            'r_to_m_fn': r_to_m,
        },
    }


def make_reviewer_folds(reviewers, n_folds=5, seed=42):
    """Deterministic reviewer-grouped K-fold split (zero reviewer overlap across folds)."""
    uniq = sorted(set(reviewers))
    rng = np.random.default_rng(seed)
    perm = list(uniq)
    rng.shuffle(perm)
    rev_to_fold = {r: idx % n_folds for idx, r in enumerate(perm)}
    return np.array([rev_to_fold[r] for r in reviewers], dtype=np.int64)


def paired_reviewer_bootstrap(gold_ids, base_preds, cand_preds, reviewers, n_boot=1000, seed=42):
    """Paired reviewer-clustered bootstrap (resampling whole reviewers with replacement)."""
    rev_to_idx = {}
    for i, r in enumerate(reviewers):
        rev_to_idx.setdefault(r, []).append(i)
    rev_list = sorted(rev_to_idx.keys())
    idx_groups = [np.array(rev_to_idx[r], dtype=np.int64) for r in rev_list]
    n_rev = len(idx_groups)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, n_rev, size=n_rev)
        idxs = np.concatenate([idx_groups[c] for c in chosen])
        f_base = score_predictions_array(gold_ids[idxs], base_preds[idxs])['f1_macro_class']
        f_cand = score_predictions_array(gold_ids[idxs], cand_preds[idxs])['f1_macro_class']
        deltas[b] = f_cand - f_base
    return {
        'delta_mean': round(float(deltas.mean()), 6),
        'ci95_low': round(float(np.quantile(deltas, 0.025)), 6),
        'ci95_high': round(float(np.quantile(deltas, 0.975)), 6),
        'p_better': round(float((deltas > 0).mean()), 4),
        'n_boot': int(n_boot),
        'n_reviewers': int(n_rev),
    }


# ---------------------------------------------------------------------------
# Track B Head Definitions (self-contained for standalone Kaggle execution)
# ---------------------------------------------------------------------------
def _build_track_b_head(architecture, hidden_size, dim=128, use_pool_norm=True):
    import torch
    from torch import nn
    from torch.nn import functional as F

    def _log1mexp(x):
        x = x.clamp(max=-1e-6)
        return torch.where(
            x < -math.log(2.0),
            torch.log1p(-torch.exp(x)),
            torch.log((-torch.expm1(x)).clamp_min(1e-12)),
        )

    class _QueryHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Sequential(nn.Linear(hidden_size, dim), nn.GELU(), nn.LayerNorm(dim))
            self.classifier = nn.Linear(dim, 4)
            self.verbalizer = nn.Linear(hidden_size, 4, bias=False)

        def forward(self, hidden, attention_mask, review_mask, query_positions):
            batch = torch.arange(len(hidden), device=hidden.device)[:, None]
            qh = hidden[batch, query_positions].float()
            z = self.projection(qh)
            cls_l = self.classifier(z)
            verb_l = self.verbalizer(qh)
            return {'logits': cls_l + verb_l, 'classifier_logits': cls_l, 'verbalizer_logits': verb_l, 'z': z}

    class _OrdinalQueryHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Sequential(nn.Linear(hidden_size, dim), nn.GELU(), nn.LayerNorm(dim))
            self.presence = nn.Linear(dim, 1)
            self.score = nn.Linear(dim, 1, bias=False)
            self.center = nn.Parameter(torch.zeros(4))
            self.half_gap_raw = nn.Parameter(torch.zeros(4))
            self.verbalizer = nn.Linear(hidden_size, 4, bias=False)

        def forward(self, hidden, attention_mask, review_mask, query_positions):
            batch = torch.arange(len(hidden), device=hidden.device)[:, None]
            qh = hidden[batch, query_positions].float()
            z = self.projection(qh)
            with torch.autocast(device_type=hidden.device.type, enabled=False):
                z_f = z.float()
                pres = self.presence(z_f).squeeze(-1)
                log_act, log_miss = F.logsigmoid(pres), F.logsigmoid(-pres)
                s = self.score(z_f).squeeze(-1)
                hg = F.softplus(self.half_gap_raw)[None].clamp_min(1e-4)
                a1 = s + self.center[None] + hg
                a2 = s + self.center[None] - hg
                cls_l = torch.stack((
                    log_act + F.logsigmoid(a2),
                    log_act + F.logsigmoid(-a1),
                    log_act + F.logsigmoid(a1) + F.logsigmoid(-a2) + _log1mexp(-(2.0 * hg)),
                    log_miss,
                ), dim=-1)
            verb_l = self.verbalizer(qh)
            return {'logits': cls_l + verb_l, 'classifier_logits': cls_l, 'verbalizer_logits': verb_l, 'z': z}

    class _RaoKupperBTDQueryHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Sequential(nn.Linear(hidden_size, dim), nn.GELU(), nn.LayerNorm(dim))
            self.side_presence = nn.Linear(dim, 2)
            self.pres_offset = nn.Parameter(torch.full((4,), 0.40))
            self.score = nn.Linear(dim, 1, bias=False)
            self.center = nn.Parameter(torch.zeros(4))
            self.half_gap_raw = nn.Parameter(torch.full((4,), math.log(math.expm1(1.15))))
            self.tie_delta = nn.Linear(dim, 1, bias=False)
            self.tie_alpha = 0.35
            self.verbalizer = nn.Linear(hidden_size, 4, bias=False)

        def forward(self, hidden, attention_mask, review_mask, query_positions):
            batch = torch.arange(len(hidden), device=hidden.device)[:, None]
            qh = hidden[batch, query_positions].float()
            z = self.projection(qh)
            with torch.autocast(device_type=hidden.device.type, enabled=False):
                z_f = z.float()
                sp = self.side_presence(z_f)
                lp = (F.logsigmoid(sp[..., 0]) + F.logsigmoid(sp[..., 1])).clamp(max=-1e-6)
                pres = lp - _log1mexp(lp) + self.pres_offset[None]
                log_act, log_miss = F.logsigmoid(pres), F.logsigmoid(-pres)
                s = self.score(z_f).squeeze(-1)
                hg = (F.softplus(self.half_gap_raw)[None].clamp_min(1e-4)
                      + self.tie_alpha * torch.tanh(self.tie_delta(z_f).squeeze(-1))).clamp_min(0.15)
                a1 = s + self.center[None] + hg
                a2 = s + self.center[None] - hg
                cls_l = torch.stack((
                    log_act + F.logsigmoid(a2),
                    log_act + F.logsigmoid(-a1),
                    log_act + F.logsigmoid(a1) + F.logsigmoid(-a2) + _log1mexp(-(2.0 * hg)),
                    log_miss,
                ), dim=-1)
            verb_l = self.verbalizer(qh)
            return {'logits': cls_l + verb_l, 'classifier_logits': cls_l, 'verbalizer_logits': verb_l, 'z': z}

    class _EvidencePoolHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(hidden_size, dim)
            self.key_projection = nn.Linear(hidden_size, dim)
            self.query_projection = nn.Linear(hidden_size, dim)
            self.queries = nn.Parameter(torch.randn(4, dim) / math.sqrt(dim))
            self.side_embeddings = nn.Parameter(torch.zeros(2, dim))
            self.pool_norm = nn.LayerNorm(dim) if use_pool_norm else nn.Identity()
            self.pair_projection = nn.Sequential(nn.Linear(6 * dim, dim), nn.GELU(), nn.LayerNorm(dim))
            self.classifier = nn.Linear(dim, 4)
            self.verbalizer = nn.Linear(hidden_size, 4, bias=False)

        def forward(self, hidden, attention_mask, review_mask, query_positions):
            hf = hidden.float()
            tokens, keys = self.projection(hf), self.key_projection(hf)
            bidx = torch.arange(len(tokens), device=tokens.device)
            qh = hf[bidx[:, None], query_positions]
            g = self.query_projection(qh)
            q = self.queries[None].expand(len(tokens), -1, -1) + g
            q_side = q[:, :, None, :] + self.side_embeddings[None, None, :, :]
            allowed = review_mask[:, None] & attention_mask[:, None, None].bool()
            with torch.autocast(device_type=tokens.device.type, enabled=False):
                scores = torch.einsum('btd,basd->bast', keys.float(), q_side.float()) / math.sqrt(dim)
                weights = torch.softmax(scores.masked_fill(~allowed, -torch.inf), dim=-1)
            pooled = torch.einsum('bast,btd->basd', weights.to(tokens.dtype), tokens)
            u1, u2 = self.pool_norm(pooled[:, :, 0]), self.pool_norm(pooled[:, :, 1])
            z = self.pair_projection(torch.cat((u1, u2, u1 - u2, u1 * u2, g, q), -1))
            cls_l = self.classifier(z)
            verb_l = self.verbalizer(qh)
            return {'logits': cls_l + verb_l, 'classifier_logits': cls_l, 'verbalizer_logits': verb_l, 'z': z}

    class _NullSinkPoolHead(nn.Module):
        def __init__(self):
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

        def forward(self, hidden, attention_mask, review_mask, query_positions):
            hf = hidden.float()
            tokens, keys = self.projection(hf), self.key_projection(hf)
            bidx = torch.arange(len(tokens), device=tokens.device)
            qh = hf[bidx[:, None], query_positions]
            g = self.query_projection(qh)
            q = self.queries[None].expand(len(tokens), -1, -1) + g
            q_side = q[:, :, None, :] + self.side_embeddings[None, None, :, :]
            allowed = review_mask[:, None] & attention_mask[:, None, None].bool()
            with torch.autocast(device_type=tokens.device.type, enabled=False):
                scores = torch.einsum('btd,basd->bast', keys.float(), q_side.float()) / math.sqrt(dim)
                sm = scores.masked_fill(~allowed, -torch.inf)
                rlen = allowed.sum(-1).float().clamp_min(1.0)
                ns = ((self.null_keys[None].float() * q_side.float()).sum(-1) / math.sqrt(dim)
                      + torch.log(rlen) + self.null_bias[None].float())
                delta = torch.logsumexp(sm, dim=-1) - ns
                lp, ln = F.logsigmoid(delta), F.logsigmoid(-delta)
                pp = torch.sigmoid(delta)
                cw = F.softmax(sm, dim=-1)
            pooled = torch.einsum('bast,btd->basd', cw.to(tokens.dtype), tokens)
            u1 = self.pool_norm(pooled[:, :, 0]) * pp[:, :, 0:1].to(tokens.dtype)
            u2 = self.pool_norm(pooled[:, :, 1]) * pp[:, :, 1:2].to(tokens.dtype)
            z = self.pair_projection(torch.cat((u1, u2, u1 - u2, u1 * u2, g, q), -1))
            al = self.active_classifier(z)
            with torch.autocast(device_type=tokens.device.type, enabled=False):
                lpa = F.log_softmax(al.float(), dim=-1)
                lpc = lp[:, :, 0] + lp[:, :, 1]
                lpm = torch.logaddexp(ln[:, :, 0], lp[:, :, 0] + ln[:, :, 1])
                cls_l = torch.cat((lpa + lpc.unsqueeze(-1), lpm.unsqueeze(-1)), dim=-1)
            verb_l = self.verbalizer(qh)
            return {'logits': cls_l + verb_l, 'classifier_logits': cls_l, 'verbalizer_logits': verb_l, 'z': z}

    class _NullSinkRaoKupperPoolHead(nn.Module):
        def __init__(self):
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
            self.half_gap_raw = nn.Parameter(torch.full((4,), math.log(math.expm1(1.15))))
            self.tie_delta = nn.Linear(dim, 1, bias=False)
            self.tie_alpha = 0.35
            self.verbalizer = nn.Linear(hidden_size, 4, bias=False)

        def forward(self, hidden, attention_mask, review_mask, query_positions):
            hf = hidden.float()
            tokens, keys = self.projection(hf), self.key_projection(hf)
            bidx = torch.arange(len(tokens), device=tokens.device)
            qh = hf[bidx[:, None], query_positions]
            g = self.query_projection(qh)
            q = self.queries[None].expand(len(tokens), -1, -1) + g
            q_side = q[:, :, None, :] + self.side_embeddings[None, None, :, :]
            allowed = review_mask[:, None] & attention_mask[:, None, None].bool()
            with torch.autocast(device_type=tokens.device.type, enabled=False):
                scores = torch.einsum('btd,basd->bast', keys.float(), q_side.float()) / math.sqrt(dim)
                sm = scores.masked_fill(~allowed, -torch.inf)
                rlen = allowed.sum(-1).float().clamp_min(1.0)
                ns = ((self.null_keys[None].float() * q_side.float()).sum(-1) / math.sqrt(dim)
                      + torch.log(rlen) + self.null_bias[None].float())
                delta = torch.logsumexp(sm, dim=-1) - ns
                lp, ln = F.logsigmoid(delta), F.logsigmoid(-delta)
                pp = torch.sigmoid(delta)
                cw = F.softmax(sm, dim=-1)
            pooled = torch.einsum('bast,btd->basd', cw.to(tokens.dtype), tokens)
            u1 = self.pool_norm(pooled[:, :, 0]) * pp[:, :, 0:1].to(tokens.dtype)
            u2 = self.pool_norm(pooled[:, :, 1]) * pp[:, :, 1:2].to(tokens.dtype)
            z = self.pair_projection(torch.cat((u1, u2, u1 - u2, u1 * u2, g, q), -1))
            with torch.autocast(device_type=tokens.device.type, enabled=False):
                z_f = z.float()
                s = self.score(z_f).squeeze(-1)
                hg = (F.softplus(self.half_gap_raw)[None].clamp_min(1e-4)
                      + self.tie_alpha * torch.tanh(self.tie_delta(z_f).squeeze(-1))).clamp_min(0.15)
                a1 = s + self.center[None] + hg
                a2 = s + self.center[None] - hg
                lpc = lp[:, :, 0] + lp[:, :, 1]
                lpm = torch.logaddexp(ln[:, :, 0], lp[:, :, 0] + ln[:, :, 1])
                cls_l = torch.stack((
                    lpc + F.logsigmoid(a2),
                    lpc + F.logsigmoid(-a1),
                    lpc + F.logsigmoid(a1) + F.logsigmoid(-a2) + _log1mexp(-(2.0 * hg)),
                    lpm,
                ), dim=-1)
            verb_l = self.verbalizer(qh)
            return {'logits': cls_l + verb_l, 'classifier_logits': cls_l, 'verbalizer_logits': verb_l, 'z': z}

    mapping = {
        'query': _QueryHead,
        'query_ordinal': _OrdinalQueryHead,
        'query_raokupper': _RaoKupperBTDQueryHead,
        'pooling': _EvidencePoolHead,
        'pooling_nullsink': _NullSinkPoolHead,
        'pooling_nullsink_raokupper': _NullSinkRaoKupperPoolHead,
    }
    if architecture not in mapping:
        raise ValueError(f'Unsupported Track B architecture: {architecture!r}')
    return mapping[architecture]()


def _render_track_b_prompt(tokenizer, row):
    user, regions = '', []
    for side in (1, 2):
        user += f'Review {side}:\n'
        start = len(user)
        user += str(row[f'reviewText_{side}'])
        regions.append((start, len(user)))
        user += '\n\n'
    qchars = []
    for a in ASPECT_ORDER:
        user += a + ': '
        qchars.append(len(user))
        user += '?\n'
    prompt = tokenizer.apply_chat_template(
        [{'role': 'system', 'content': CLASSIFIER_SYSTEM}, {'role': 'user', 'content': user}],
        tokenize=False, add_generation_prompt=False, enable_thinking=False,
    )
    shift = prompt.index(user)
    return prompt, [(a + shift, b + shift) for a, b in regions], [p + shift for p in qchars]


def _extract_shard_features(ckpt_info, rows, swapped, out_npz, batch_size=4):
    """Run frozen Track B forward on a shard of rows, saving z [N, 4, D] and logits [N, 4, 4]."""
    import torch
    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    dtype = (torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
                                and torch.cuda.is_bf16_supported()) else torch.float16)
    ckpt_dir = ckpt_info['path']
    arch = ckpt_info['architecture']
    dim = int(ckpt_info.get('dimension', 128))
    is_pool = arch in ('pooling', 'pooling_nullsink', 'pooling_nullsink_raokupper')

    tok = AutoTokenizer.from_pretrained(ckpt_dir, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    quant = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
             if torch.cuda.is_available() else None)
    base = AutoModel.from_pretrained(
        ckpt_info['student_model'],
        revision=ckpt_info.get('model_revision'),
        quantization_config=quant,
        torch_dtype=dtype,
        device_map={'': 0} if torch.cuda.is_available() else None,
        attn_implementation='sdpa',
    )
    base.config.use_cache = False
    backbone = PeftModel.from_pretrained(base, ckpt_dir, is_trainable=False)
    backbone.eval()
    head_sd = torch.load(Path(ckpt_dir) / 'head.pt', map_location=device, weights_only=True)
    head = _build_track_b_head(
        arch, base.config.hidden_size, dim=dim,
        use_pool_norm=('pool_norm.weight' in head_sd),
    ).to(device=device, dtype=torch.float32)
    head.load_state_dict(head_sd)
    head.eval()

    encoded = []
    for raw_r in rows:
        r = swap_row(raw_r) if swapped else raw_r
        prompt, regions, qchars = _render_track_b_prompt(tok, r)
        out = tok(prompt, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
        offsets = out['offset_mapping']
        qpos = [next(i for i, (a, b) in enumerate(offsets) if a <= ch < b) for ch in qchars]
        rmask = None
        if is_pool:
            rmask = np.zeros((2, len(offsets)), dtype=bool)
            for si, (rs, re_) in enumerate(regions):
                for ti, (a, b) in enumerate(offsets):
                    if b > a and rs <= a and b <= re_:
                        rmask[si, ti] = True
        encoded.append((out['input_ids'], qpos, rmask))

    zs, logits_all, cls_all = [], [], []
    pad_id = tok.pad_token_id
    with torch.inference_mode():
        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start:start + batch_size]
            max_l = max(len(x[0]) for x in chunk)
            bsz = len(chunk)
            ids = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=device)
            am = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
            qp = torch.zeros((bsz, 4), dtype=torch.long, device=device)
            rm = torch.zeros((bsz, 2, max_l), dtype=torch.bool, device=device) if is_pool else None
            for i, (inp, qpos, rmask) in enumerate(chunk):
                L = len(inp)
                ids[i, :L] = torch.tensor(inp, dtype=torch.long, device=device)
                am[i, :L] = 1
                qp[i] = torch.tensor(qpos, dtype=torch.long, device=device)
                if is_pool:
                    rm[i, :, :L] = torch.as_tensor(rmask, device=device)
            pos = am.cumsum(-1) - 1
            pos = pos.masked_fill(~am.bool(), 0)
            amp = torch.autocast('cuda', dtype=dtype) if device.type == 'cuda' else torch.no_grad()
            with amp:
                hid = backbone(input_ids=ids, attention_mask=am, position_ids=pos,
                               use_cache=False, output_hidden_states=False,
                               output_attentions=False, return_dict=True).last_hidden_state
                res = head(hid, am, rm, qp)
            zs.append(res['z'].detach().cpu().float().numpy().astype(np.float16))
            logits_all.append(res['logits'].detach().cpu().float().numpy().astype(np.float32))
            cls_all.append(res['classifier_logits'].detach().cpu().float().numpy().astype(np.float32))

    np.savez_compressed(
        out_npz,
        z=np.concatenate(zs, axis=0),
        logits=np.concatenate(logits_all, axis=0),
        cls_logits=np.concatenate(cls_all, axis=0),
    )


def extract_features_parallel(ckpt_info, rows, swapped, cache_npz, num_gpus=2, batch_size=4):
    """Extract z and logits across 1 or 2 GPUs in isolated subprocesses with disk caching."""
    cache_npz = Path(cache_npz)
    if cache_npz.is_file():
        data = np.load(cache_npz)
        return data['z'].astype(np.float32), data['logits'].astype(np.float32), data['cls_logits'].astype(np.float32)

    import torch
    n_gpu = min(int(num_gpus), torch.cuda.device_count()) if torch.cuda.is_available() else 0
    if n_gpu <= 1:
        _extract_shard_features(ckpt_info, rows, swapped, str(cache_npz), batch_size=batch_size)
        data = np.load(cache_npz)
        return data['z'].astype(np.float32), data['logits'].astype(np.float32), data['cls_logits'].astype(np.float32)

    # Split rows across 2 GPUs in isolated worker subprocesses (avoids CUDA fork issues)
    mod_file = Path(__file__).resolve() if '__file__' in globals() and Path(__file__).is_file() else None
    tmp_dir = Path(tempfile.mkdtemp(prefix='v50_knn_'))
    if mod_file is None:
        # Standalone notebook mode: write captured module source to tmp
        src = globals().get('V50_MODULE_SOURCE')
        if not src:
            # Fallback to single GPU inside current process
            _extract_shard_features(ckpt_info, rows, swapped, str(cache_npz), batch_size=batch_size)
            data = np.load(cache_npz)
            return data['z'].astype(np.float32), data['logits'].astype(np.float32), data['cls_logits'].astype(np.float32)
        mod_file = tmp_dir / 'rag_v5_latent_knn.py'
        mod_file.write_text(src)

    procs = []
    shard_paths = []
    shard_indices = []
    for g in range(n_gpu):
        idxs = list(range(g, len(rows), n_gpu))
        shard_indices.append(idxs)
        spec_p = tmp_dir / f'spec_gpu{g}.json'
        out_p = tmp_dir / f'out_gpu{g}.npz'
        shard_paths.append(out_p)
        spec_p.write_text(json.dumps({
            'ckpt_info': ckpt_info, 'rows': [rows[i] for i in idxs],
            'swapped': bool(swapped), 'out_npz': str(out_p), 'batch_size': int(batch_size),
        }))
        runner = (
            f"import json, sys; sys.path.insert(0, {str(mod_file.parent)!r}); "
            f"import {mod_file.stem} as m; s = json.load(open({str(spec_p)!r})); "
            f"m._extract_shard_features(s['ckpt_info'], s['rows'], s['swapped'], s['out_npz'], s['batch_size'])"
        )
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED='1')
        procs.append(subprocess.Popen([sys.executable, '-c', runner], env=env))

    for g, proc in enumerate(procs):
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f'GPU {g} feature extraction failed (exit={rc}).')

    parts = [np.load(p) for p in shard_paths]
    D = parts[0]['z'].shape[-1]
    z_full = np.empty((len(rows), 4, D), dtype=np.float16)
    l_full = np.empty((len(rows), 4, 4), dtype=np.float32)
    c_full = np.empty((len(rows), 4, 4), dtype=np.float32)
    for idxs, part in zip(shard_indices, parts):
        z_full[idxs] = part['z']
        l_full[idxs] = part['logits']
        c_full[idxs] = part['cls_logits']

    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_npz, z=z_full, logits=l_full, cls_logits=c_full)
    return z_full.astype(np.float32), l_full, c_full


# ---------------------------------------------------------------------------
# Latent-Space kNN Engine (Cosine & CSLS + Symmetric TTA + 5-Fold OOF-CV)
# ---------------------------------------------------------------------------
def _softmax_np(logits, axis=-1):
    x = logits - np.max(logits, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def fit_temperature_1dof(logits, gold_ids):
    """Fit 1-DOF temperature T > 0 minimizing NLL on given split."""
    l_flat = logits.reshape(-1, 4).astype(np.float64)
    y_flat = gold_ids.reshape(-1)
    best_t, best_nll = 1.0, float('inf')
    for t in np.linspace(0.4, 3.0, 53):
        p = _softmax_np(l_flat / t, axis=-1)
        nll = -float(np.mean(np.log(np.clip(p[np.arange(len(y_flat)), y_flat], 1e-12, 1.0))))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t


def compute_symmetric_knn_probs(
    z_train_fwd, z_train_swp, gold_train_fwd,
    z_query_fwd, z_query_swp,
    *, k=32, tau=0.07, similarity_mode='cosine', csls_k=10,
):
    """Per-aspect order-symmetric kNN probabilities over 6,640 Train datastore entries."""
    n_tr = len(z_train_fwd)
    n_q = len(z_query_fwd)
    gold_tr_swp = SWAP_CLASS_PERM[gold_train_fwd]  # flip R1 <-> R2 for swapped datastore entries
    gold_ds = np.concatenate([gold_train_fwd, gold_tr_swp], axis=0)  # [2*N_tr, 4]
    z_ds = np.concatenate([z_train_fwd, z_train_swp], axis=0)  # [2*N_tr, 4, D]
    n_ds = len(z_ds)
    k_eff = min(int(k), n_ds)

    probs_sym = np.zeros((n_q, 4, 4), dtype=np.float64)
    for ai in range(4):
        K_mat = z_ds[:, ai, :].astype(np.float32)
        K_mat = K_mat / np.clip(np.linalg.norm(K_mat, axis=-1, keepdims=True), 1e-8, None)

        r_ds = None
        if similarity_mode == 'csls':
            # Strictly train-only hubness density r_K(d) on datastore
            s_dd = K_mat @ K_mat.T
            np.fill_diagonal(s_dd, -1e9)
            ck = min(int(csls_k), max(1, n_ds - 1))
            top_d = np.partition(s_dd, n_ds - ck, axis=1)[:, -ck:]
            r_ds = top_d.mean(axis=1).astype(np.float32)

        y_one_hot = np.eye(4, dtype=np.float64)[gold_ds[:, ai]]  # [n_ds, 4]

        def _lookup(Q_raw):
            Q = Q_raw[:, ai, :].astype(np.float32)
            Q = Q / np.clip(np.linalg.norm(Q, axis=-1, keepdims=True), 1e-8, None)
            S = Q @ K_mat.T  # [n_q, n_ds]
            if r_ds is not None:
                S = 2.0 * S - r_ds[None, :]
            top_idx = np.argpartition(S, n_ds - k_eff, axis=1)[:, -k_eff:]
            top_sim = np.take_along_axis(S, top_idx, axis=1).astype(np.float64)
            w = _softmax_np(top_sim / float(tau), axis=1)  # [n_q, k_eff]
            # Weighted vote over top-k neighbor gold labels
            p_out = np.einsum('qk,qkc->qc', w, y_one_hot[top_idx])
            return p_out

        p_fwd = _lookup(z_query_fwd)
        p_swp = _lookup(z_query_swp)[:, SWAP_CLASS_PERM]
        probs_sym[:, ai, :] = 0.5 * (p_fwd + p_swp)

    return probs_sym


def evaluate_latent_knn_oof(
    z_train_fwd, z_train_swp, gold_train_fwd,
    z_val_fwd, z_val_swp, logits_val_fwd, logits_val_swp,
    gold_val, val_reviewers,
    *,
    k_grid=(8, 16, 32, 64),
    tau_grid=(0.05, 0.07, 0.10, 0.15),
    sim_modes=('cosine', 'csls'),
    lambda_grid=(0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40),
    n_folds=5,
    n_boot=1000,
    seed=42,
):
    """Strict 5-Fold Reviewer-Grouped OOF-CV evaluation of Latent-Space kNN on Validation."""
    logits_tta = 0.5 * (logits_val_fwd + logits_val_swp[:, :, SWAP_CLASS_PERM])
    base_fwd_preds = logits_val_fwd.argmax(-1)
    base_tta_preds = logits_tta.argmax(-1)

    base_fwd_res = score_predictions_array(gold_val, base_fwd_preds)
    base_tta_res = score_predictions_array(gold_val, base_tta_preds)

    # Precompute kNN probability tables for all (mode, k, tau) configs (fast on CPU: <2s total)
    knn_cache = {}
    for mode in sim_modes:
        for k in k_grid:
            for tau in tau_grid:
                knn_cache[(mode, int(k), float(tau))] = compute_symmetric_knn_probs(
                    z_train_fwd, z_train_swp, gold_train_fwd,
                    z_val_fwd, z_val_swp,
                    k=k, tau=tau, similarity_mode=mode,
                )

    folds = make_reviewer_folds(val_reviewers, n_folds=n_folds, seed=seed)
    n_val = len(gold_val)
    oof_probs = np.zeros((n_val, 4, 4), dtype=np.float64)
    oof_knn_only = np.zeros((n_val, 4, 4), dtype=np.float64)
    fold_choices = []

    for f in range(n_folds):
        tr_m = folds != f
        va_m = folds == f
        # 1. Fit 1-DOF temperature on inner training folds only
        T_f = fit_temperature_1dof(logits_tta[tr_m], gold_val[tr_m])
        p_model_tr = _softmax_np(logits_tta[tr_m] / T_f, axis=-1)
        p_model_va = _softmax_np(logits_tta[va_m] / T_f, axis=-1)

        # 2. Pick best (mode, k, tau) + shared lambda, then coordinate-ascent per-aspect lambda_a on inner folds
        best_cfg = None
        best_score = -1.0
        best_lambdas = [0.0, 0.0, 0.0, 0.0]
        for cfg_key, p_knn_all in knn_cache.items():
            p_knn_tr = p_knn_all[tr_m]
            # Fast global lambda sweep first
            best_g_lam, best_g_sc = 0.0, -1.0
            for lam in lambda_grid:
                blend = (1.0 - lam) * p_model_tr + lam * p_knn_tr
                sc = score_predictions_array(gold_val[tr_m], blend.argmax(-1))['f1_macro_class']
                if sc > best_g_sc:
                    best_g_sc, best_g_lam = sc, float(lam)
            # Per-aspect refinement (1 pass)
            lams = [best_g_lam] * 4
            for ai in range(4):
                best_a_lam, best_a_sc = lams[ai], -1.0
                for lam in lambda_grid:
                    cand_lams = list(lams)
                    cand_lams[ai] = float(lam)
                    blend = np.empty_like(p_model_tr)
                    for j in range(4):
                        blend[:, j, :] = (1.0 - cand_lams[j]) * p_model_tr[:, j, :] + cand_lams[j] * p_knn_tr[:, j, :]
                    sc = score_predictions_array(gold_val[tr_m], blend.argmax(-1))['f1_macro_class']
                    if sc > best_a_sc:
                        best_a_sc, best_a_lam = sc, float(lam)
                lams[ai] = best_a_lam
            # Final inner score for this cfg_key
            blend = np.empty_like(p_model_tr)
            for j in range(4):
                blend[:, j, :] = (1.0 - lams[j]) * p_model_tr[:, j, :] + lams[j] * p_knn_tr[:, j, :]
            sc = score_predictions_array(gold_val[tr_m], blend.argmax(-1))['f1_macro_class']
            if sc > best_score:
                best_score = sc
                best_cfg = cfg_key
                best_lambdas = lams

        # 3. Apply strictly out-of-fold to held-out reviewers
        p_knn_va = knn_cache[best_cfg][va_m]
        oof_knn_only[va_m] = p_knn_va
        for j in range(4):
            oof_probs[va_m, j, :] = (1.0 - best_lambdas[j]) * p_model_va[:, j, :] + best_lambdas[j] * p_knn_va[:, j, :]
        fold_choices.append({
            'fold': f, 'temperature': round(T_f, 3),
            'mode': best_cfg[0], 'k': best_cfg[1], 'tau': best_cfg[2],
            'lambdas': {a: round(best_lambdas[i], 3) for i, a in enumerate(ASPECT_ORDER)},
            'inner_val_f1': round(best_score, 5),
        })

    oof_preds = oof_probs.argmax(-1)
    knn_only_preds = oof_knn_only.argmax(-1)
    oof_res = score_predictions_array(gold_val, oof_preds)
    knn_only_res = score_predictions_array(gold_val, knn_only_preds)
    boot = paired_reviewer_bootstrap(gold_val, base_tta_preds, oof_preds, val_reviewers, n_boot=n_boot, seed=seed)

    # Also fit one Val-selected policy (no Test leakage) for optional Test evaluation
    T_full = fit_temperature_1dof(logits_tta, gold_val)
    p_model_full = _softmax_np(logits_tta / T_full, axis=-1)
    best_full_cfg, best_full_score, best_full_lambdas = None, -1.0, [0.0, 0.0, 0.0, 0.0]
    for cfg_key, p_knn_all in knn_cache.items():
        best_g_lam, best_g_sc = 0.0, -1.0
        for lam in lambda_grid:
            blend = (1.0 - lam) * p_model_full + lam * p_knn_all
            sc = score_predictions_array(gold_val, blend.argmax(-1))['f1_macro_class']
            if sc > best_g_sc:
                best_g_sc, best_g_lam = sc, float(lam)
        lams = [best_g_lam] * 4
        for ai in range(4):
            best_a_lam, best_a_sc = lams[ai], -1.0
            for lam in lambda_grid:
                cand_lams = list(lams)
                cand_lams[ai] = float(lam)
                blend = np.empty_like(p_model_full)
                for j in range(4):
                    blend[:, j, :] = (1.0 - cand_lams[j]) * p_model_full[:, j, :] + cand_lams[j] * p_knn_all[:, j, :]
                sc = score_predictions_array(gold_val, blend.argmax(-1))['f1_macro_class']
                if sc > best_a_sc:
                    best_a_sc, best_a_lam = sc, float(lam)
            lams[ai] = best_a_lam
        blend = np.empty_like(p_model_full)
        for j in range(4):
            blend[:, j, :] = (1.0 - lams[j]) * p_model_full[:, j, :] + lams[j] * p_knn_all[:, j, :]
        sc = score_predictions_array(gold_val, blend.argmax(-1))['f1_macro_class']
        if sc > best_full_score:
            best_full_score = sc
            best_full_cfg = cfg_key
            best_full_lambdas = lams

    val_selected_policy = {
        'temperature': round(T_full, 4),
        'mode': best_full_cfg[0],
        'k': int(best_full_cfg[1]),
        'tau': float(best_full_cfg[2]),
        'lambdas': {a: round(best_full_lambdas[i], 4) for i, a in enumerate(ASPECT_ORDER)},
        'val_fit_f1': round(best_full_score, 5),
    }

    return {
        'base_fwd': base_fwd_res,
        'base_tta_geo': base_tta_res,
        'knn_only_oof': knn_only_res,
        'tta_plus_knn_oof': oof_res,
        'delta_vs_tta_geo': round(oof_res['f1_macro_class'] - base_tta_res['f1_macro_class'], 6),
        'bootstrap_vs_tta_geo': boot,
        'fold_choices': fold_choices,
        'val_selected_policy': val_selected_policy,
    }


def run_v50_latent_knn_suite(
    *,
    output_dir='/kaggle/working/student_v5_0_latent_knn_rag',
    data_root=None,
    extra_checkpoint_paths=None,
    selected_checkpoints=None,
    num_gpus=2,
    batch_size=4,
    eval_test=False,
    n_folds=5,
    n_boot=1000,
    seed=42,
):
    """Run V5.0 Latent-Space kNN-RAG evaluation across all discovered Track B checkpoints."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    splits = load_split_rows(data_root)
    ckpts = discover_track_b_checkpoints(extra_checkpoint_paths)
    if not ckpts:
        raise FileNotFoundError('No Track B checkpoints (head.pt + adapter_config.json) discovered.')
    if selected_checkpoints:
        ckpts = {k: v for k, v in ckpts.items() if k in selected_checkpoints}
        if not ckpts:
            raise ValueError(f'None of selected_checkpoints={selected_checkpoints} were found.')

    train_rows, val_rows = splits['train'], splits['val']
    gold_train = np.array([gold_ids_from_row(r) for r in train_rows], dtype=np.int64)
    gold_val = np.array([gold_ids_from_row(r) for r in val_rows], dtype=np.int64)
    val_reviewers = [r['reviewer'] for r in val_rows]

    print(f'V5.0 Latent-Space kNN-RAG | Train={len(train_rows)} (6,640 symmetric DS) | Val={len(val_rows)} ({len(set(val_reviewers))} reviewers) | EVAL_TEST={eval_test}')
    print('Discovered Track B checkpoints:', list(ckpts.keys()), flush=True)

    summary = {'eval_test': bool(eval_test), 'models': {}}
    for key, info in ckpts.items():
        t0 = time.perf_counter()
        mdir = out / key
        mdir.mkdir(parents=True, exist_ok=True)
        print(f'\n=== [{key}] arch={info["architecture"]} | {info["path"]} ===', flush=True)
        z_tr_f, _, _ = extract_features_parallel(info, train_rows, False, mdir / 'train_fwd.npz', num_gpus, batch_size)
        z_tr_s, _, _ = extract_features_parallel(info, train_rows, True, mdir / 'train_swp.npz', num_gpus, batch_size)
        z_va_f, l_va_f, _ = extract_features_parallel(info, val_rows, False, mdir / 'val_fwd.npz', num_gpus, batch_size)
        z_va_s, l_va_s, _ = extract_features_parallel(info, val_rows, True, mdir / 'val_swp.npz', num_gpus, batch_size)

        res = evaluate_latent_knn_oof(
            z_tr_f, z_tr_s, gold_train,
            z_va_f, z_va_s, l_va_f, l_va_s,
            gold_val, val_reviewers,
            n_folds=n_folds, n_boot=n_boot, seed=seed,
        )
        if eval_test and 'test' in splits:
            test_rows = splits['test']
            gold_test = np.array([gold_ids_from_row(r) for r in test_rows], dtype=np.int64)
            test_reviewers = [r['reviewer'] for r in test_rows]
            z_te_f, l_te_f, _ = extract_features_parallel(info, test_rows, False, mdir / 'test_fwd.npz', num_gpus, batch_size)
            z_te_s, l_te_s, _ = extract_features_parallel(info, test_rows, True, mdir / 'test_swp.npz', num_gpus, batch_size)
            pol = res['val_selected_policy']
            l_te_tta = 0.5 * (l_te_f + l_te_s[:, :, SWAP_CLASS_PERM])
            p_te_model = _softmax_np(l_te_tta / float(pol['temperature']), axis=-1)
            p_te_knn = compute_symmetric_knn_probs(
                z_tr_f, z_tr_s, gold_train, z_te_f, z_te_s,
                k=pol['k'], tau=pol['tau'], similarity_mode=pol['mode'],
            )
            p_te_blend = np.empty_like(p_te_model)
            for j, asp in enumerate(ASPECT_ORDER):
                lam_j = float(pol['lambdas'][asp])
                p_te_blend[:, j, :] = (1.0 - lam_j) * p_te_model[:, j, :] + lam_j * p_te_knn[:, j, :]
            te_base_fwd = score_predictions_array(gold_test, l_te_f.argmax(-1))
            te_base_tta = score_predictions_array(gold_test, l_te_tta.argmax(-1))
            te_knn_only = score_predictions_array(gold_test, p_te_knn.argmax(-1))
            te_blend = score_predictions_array(gold_test, p_te_blend.argmax(-1))
            te_boot = paired_reviewer_bootstrap(
                gold_test, l_te_tta.argmax(-1), p_te_blend.argmax(-1), test_reviewers, n_boot=n_boot, seed=seed
            )
            res['test_eval'] = {
                'policy_used': pol,
                'base_fwd': te_base_fwd,
                'base_tta_geo': te_base_tta,
                'knn_only': te_knn_only,
                'tta_plus_knn': te_blend,
                'delta_vs_tta_geo': round(te_blend['f1_macro_class'] - te_base_tta['f1_macro_class'], 6),
                'bootstrap_vs_tta_geo': te_boot,
            }
        res['checkpoint_info'] = info
        res['elapsed_seconds'] = round(time.perf_counter() - t0, 1)
        (mdir / 'v50_knn_val_report.json').write_text(json.dumps(res, indent=2, ensure_ascii=False))
        summary['models'][key] = res

        b = res['bootstrap_vs_tta_geo']
        print(
            f'RESULT-VAL[{key}] BaseFwd={res["base_fwd"]["f1_macro_class"]:.4f} | '
            f'TTA-Geo={res["base_tta_geo"]["f1_macro_class"]:.4f} | '
            f'kNN-only={res["knn_only_oof"]["f1_macro_class"]:.4f} | '
            f'TTA+kNN(OOF)={res["tta_plus_knn_oof"]["f1_macro_class"]:.4f} '
            f'(delta={res["delta_vs_tta_geo"]:+.4f}, 95%CI=[{b["ci95_low"]:+.4f},{b["ci95_high"]:+.4f}], P>0={b["p_better"]:.3f}) | '
            f'SAME={res["tta_plus_knn_oof"]["per_class_f1"]["SAME"]:.4f} | {res["elapsed_seconds"]}s',
            flush=True,
        )
        if 'test_eval' in res:
            te = res['test_eval']
            tb = te['bootstrap_vs_tta_geo']
            print(
                f'RESULT-TEST[{key}] BaseFwd={te["base_fwd"]["f1_macro_class"]:.4f} | '
                f'TTA-Geo={te["base_tta_geo"]["f1_macro_class"]:.4f} | '
                f'kNN-only={te["knn_only"]["f1_macro_class"]:.4f} | '
                f'TTA+kNN={te["tta_plus_knn"]["f1_macro_class"]:.4f} '
                f'(delta={te["delta_vs_tta_geo"]:+.4f}, 95%CI=[{tb["ci95_low"]:+.4f},{tb["ci95_high"]:+.4f}], P>0={tb["p_better"]:.3f}) | '
                f'SAME={te["tta_plus_knn"]["per_class_f1"]["SAME"]:.4f}',
                flush=True,
            )

    (out / 'v50_latent_knn_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary
