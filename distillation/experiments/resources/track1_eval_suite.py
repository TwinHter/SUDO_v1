"""SUDO Track 1 (Eval-Only & Inference-Time) Suite.

Zero retraining required. Operates directly on curated Qwen3-1.7B NF4 QLoRA
checkpoints packaged in Kaggle dataset `nguyentwinhter/track_1_data` (or local).

Covers the 4 reviews-only Group-1 experiments + Priority-1 evaluation upgrades:
  - Stage 0: Exact probability extraction on Val (420) & Test (410) in both
    Forward (R1, R2) and Swapped (R2, R1) orientations for Track A (KV-cached
    BPE-exact conditional log-probs) and Track B (single-forward classifier
    + verbalizer + branch/CORAL/null-sink diagnostics), using multi-GPU
    subprocess sharding with zero NCCL dependency and disk caching.
  - Exp #1: Order-Equivariant Inference (Symmetric R1 <-> R2 TTA: linear &
    geometric mean) + Flip Consistency Rate + Reviewer-Clustered Bootstrap CI.
  - Exp #2: Bayes-Optimal Macro-F1 Thresholding (Lipton et al., 2014) via
    strict 5-fold reviewer-grouped CV on Val (0 test leakage), plus Track B
    branch-scale calibration (V8.1/V9.1) and CORAL threshold repair (V9.1).
  - Exp #3: Track A + Track B Probability Ensemble (Hard Vote vs Soft Avg vs
    Sym TTA Soft Avg vs Sym TTA + Val-CV Bayes F1 + Val-CV Simplex Weights).
  - Exp #4: On-Demand RA-IT Inference (Xie et al., COLING 2025) on V3.4_RAG2:
    0-shot vs 1-shot vs 2-shot + BGE similarity-gated dynamic shot selection.
"""
from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ASPECT_ORDER = ("appearance", "aroma", "palate", "taste")
CLASS_NAMES = ("R1", "R2", "SAME", "MISSING")
CLASS_TO_ID = {c: i for i, c in enumerate(CLASS_NAMES)}
NUM_TO_SEM = {1: "R1", -1: "R2", 0: "SAME", None: "MISSING"}
SWAP_CLASS_PERM = [1, 0, 2, 3]  # R1 <-> R2, SAME -> SAME, MISSING -> MISSING

DEFAULT_BASE_MODEL = "Qwen/Qwen3-1.7B"
DEFAULT_MODEL_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"

# ---------------------------------------------------------------------------
# Verbatim prompts matching training notebooks byte-for-byte
# ---------------------------------------------------------------------------
_ASPECT_DEFS = (
    "appearance: color, clarity, head/foam, lacing\n"
    "aroma: smell, nose, and aroma notes\n"
    "palate: mouthfeel, body, carbonation, smoothness, texture\n"
    "taste: flavor, sweetness, bitterness, aftertaste, finish"
)
_LABEL_DEFS = (
    "R1 = Review 1 is preferred for the aspect.\n"
    "R2 = Review 2 is preferred for the aspect.\n"
    "SAME = both reviews contain evidence without clear preference.\n"
    "MISSING = at least one review lacks sufficient evidence."
)
_LABEL_LINE = (
    "appearance=<R1|R2|SAME|MISSING> aroma=<R1|R2|SAME|MISSING> "
    "palate=<R1|R2|SAME|MISSING> taste=<R1|R2|SAME|MISSING>"
)

# Rationale family (V3.1_Rat, V3.3_4ch, V3.3_Ord, V3.1_Ord, V3.4_RAG2)
RATIONALE_LABEL_SYSTEM = (
    "You are an expert beer-review analyst comparing two reviews written by the same person.\n"
    "### ASPECTS\n" + _ASPECT_DEFS + "\n### LABELS\n" + _LABEL_DEFS + "\n### RULES\n"
    "Use only explicit, aspect-specific evidence. If either review lacks sufficient evidence, choose "
    "the missing label. Do not infer details or use external beer knowledge.\n"
    "### OUTPUT FORMAT\nReturn exactly one line, without explanation:\n" + _LABEL_LINE
)
RATIONALE_LABEL_INSTRUCTION = "Classify appearance, aroma, palate, and taste."

# Label-First family (V3.1_LF: TEACHER_DATA_VERSION=4, MAX_EVIDENCE_WORDS=14)
_LF_EVIDENCE_RULES = (
    "When auxiliary evidence follows, write <EVIDENCE> on its own line, then exactly four aspect lines. "
    "For each review, select one or more source-word evidence chunks; every word must occur in that review "
    "and preserve meaning; separate chunks with semicolons and use NONE only "
    "when that review lacks sufficient aspect evidence. Do not paraphrase, output a verdict, or repeat labels. "
    "Use at most 14 total evidence words per review/aspect.\n"
    "Evidence line format: aspect: Review 1: <chunks or NONE> | Review 2: <chunks or NONE>"
)
LABEL_FIRST_SYSTEM = (
    "You are an expert beer-review analyst comparing two reviews written by the same person.\n"
    "### ASPECTS\n" + _ASPECT_DEFS + "\n### LABELS\n" + _LABEL_DEFS + "\n### RULES\n"
    "Use only explicit, aspect-specific evidence. If either review lacks sufficient aspect evidence, "
    "choose the missing label. Do not infer details or use external beer knowledge.\n"
    "### OUTPUT FORMAT\nReturn the four labels as the first line, exactly in this order:\n"
    + _LABEL_LINE + "\n" + _LF_EVIDENCE_RULES
)
LABEL_FIRST_INSTRUCTION = (
    "Classify appearance, aroma, palate, and taste. Return the complete label line first."
)

# Track B Classifier family (V8, V8.1, V9, V9.1)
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

# Canonical model registry (keys match checkpoints/<key>/ inside track_1_data)
MODEL_REGISTRY = {
    "v31_lf": {
        "track": "A",
        "prompt_style": "label_first",
        "has_loc": False,
        "rag_v34": False,
        "recorded_val_f1": 0.6889,
        "recorded_test_f1": 0.6965,
        "display": "V3.1 Label-First (k900)",
    },
    "v31_rat": {
        "track": "A",
        "prompt_style": "rationale",
        "has_loc": False,
        "rag_v34": False,
        "recorded_val_f1": 0.6975,
        "recorded_test_f1": 0.6931,
        "display": "V3.1 Rationale (k1660)",
    },
    "v33_4ch": {
        "track": "A",
        "prompt_style": "rationale",
        "has_loc": True,
        "rag_v34": False,
        "recorded_val_f1": 0.6890,
        "recorded_test_f1": 0.6929,
        "display": "V3.3 Run D (4-ch loc)",
    },
    "v33_ord": {
        "track": "A",
        "prompt_style": "rationale",
        "has_loc": True,
        "rag_v34": False,
        "recorded_val_f1": 0.6793,
        "recorded_test_f1": 0.6862,
        "display": "V3.3_Ordinal (4-ch + CORAL)",
    },
    "v31_ord": {
        "track": "A",
        "prompt_style": "rationale",
        "has_loc": False,
        "rag_v34": False,
        "recorded_val_f1": 0.6882,
        "recorded_test_f1": 0.6843,
        "display": "V3.1_Ordinal (CORAL)",
    },
    "v34_rag2": {
        "track": "A",
        "prompt_style": "rationale",
        "has_loc": False,
        "rag_v34": True,
        "recorded_val_f1": 0.6804,
        "recorded_test_f1": 0.6897,
        "display": "V3.4 RAG-2 (k1660)",
    },
    "v9_b2": {
        "track": "B",
        "head_kind": "query",
        "recorded_val_f1": 0.6720,
        "recorded_test_f1": 0.6842,
        "display": "V9 B2 (Reader KD, FP16)",
    },
    "v91_ord": {
        "track": "B",
        "head_kind": "query_ordinal",
        "recorded_val_f1": 0.6886,
        "recorded_test_f1": 0.6741,
        "display": "V9.1_Ordinal B2 (CORAL KD)",
    },
    "v81_a1": {
        "track": "B",
        "head_kind": "pooling_nullsink",
        "recorded_val_f1": 0.6574,
        "recorded_test_f1": 0.6727,
        "display": "V8.1 A1 (Null-Sink)",
    },
    "v8_a1": {
        "track": "B",
        "head_kind": "pooling",
        "recorded_val_f1": 0.6770,
        "recorded_test_f1": 0.6719,
        "display": "V8 A1 (Evidence Pool)",
    },
}


# ---------------------------------------------------------------------------
# Data loading, hashing, and auto-discovery
# ---------------------------------------------------------------------------
def numeric_gold(value):
    if value is None:
        return None
    s = str(value).strip()
    if s in ("", "nan", "None", "null", "MISSING"):
        return None
    if s == "R1":
        return 1
    if s == "R2":
        return -1
    if s == "SAME":
        return 0
    val = int(float(s))
    if val == 2:
        return None
    if val not in (1, -1, 0):
        raise ValueError(f"Invalid gold value: {value!r}")
    return val


def gold_line(row):
    return " ".join(f"{a}={NUM_TO_SEM[numeric_gold(row[a])]}" for a in ASPECT_ORDER)


def gold_ids_from_row(row):
    return [CLASS_TO_ID[NUM_TO_SEM[numeric_gold(row[a])]] for a in ASPECT_ORDER]


def rag_key(a, b):
    return hashlib.sha256(json.dumps([str(a), str(b)], ensure_ascii=False).encode()).hexdigest()


def swap_row(row):
    out = dict(row)
    out["reviewText_1"], out["reviewText_2"] = row["reviewText_2"], row["reviewText_1"]
    if "beerId_1" in row and "beerId_2" in row:
        out["beerId_1"], out["beerId_2"] = row["beerId_2"], row["beerId_1"]
    for a in ASPECT_ORDER:
        v = numeric_gold(row[a])
        out[a] = (-v) if v in (1, -1) else v
    out["gold"] = gold_line(out)
    return out


def discover_inputs(track1_data_dir=None, sudo_data_dir=None):
    """Auto-resolve `nguyentwinhter/track_1_data` and SUDO CSVs on Kaggle or local."""
    search_roots = []
    for cand in (track1_data_dir, sudo_data_dir):
        if cand and Path(cand).exists():
            search_roots.append(Path(cand))
    for default in (
        Path("/kaggle/input"),
        Path("distillation/track_1_data_upload"),
        Path("distillation/track_1_data"),
        Path("data/sudo"),
        Path("distillation/experiments/resources"),
    ):
        if default.exists():
            search_roots.append(default)

    def find_first(filename):
        for root in search_roots:
            direct = root / filename
            if direct.is_file():
                return direct
            hits = sorted(root.rglob(filename))
            if hits:
                return hits[0]
        return None

    manifest_path = find_first("track1_manifest.json")
    ckpts_root = manifest_path.parent / "checkpoints" if manifest_path else None
    if ckpts_root is None or not ckpts_root.is_dir():
        for root in search_roots:
            for cand in sorted(root.rglob("adapter_config.json")):
                if cand.parent.name in MODEL_REGISTRY:
                    ckpts_root = cand.parent.parent
                    break
            if ckpts_root is not None:
                break

    found_ckpts = {}
    if ckpts_root is not None and ckpts_root.is_dir():
        for key in MODEL_REGISTRY:
            d = ckpts_root / key
            if (d / "adapter_config.json").is_file():
                found_ckpts[key] = str(d)

    reviews = {}
    for split, fname in (
        ("train", "beer-com-reviews_train.csv"),
        ("val", "beer-com-reviews_validation.csv"),
        ("test", "beer-com-reviews_test.csv"),
    ):
        p = find_first(fname)
        if p is not None:
            reviews[split] = str(p)

    # Fallback: HuggingFace load_from_disk dataset_dict.json (nhphuoc/data-training)
    hf_dataset_dir = None
    if len(reviews) < 3:
        dd = find_first("dataset_dict.json")
        if dd is not None:
            hf_dataset_dir = str(dd.parent)

    rag_v34_index = find_first("sudo-rag-v34-index.json")

    return {
        "track1_root": str(manifest_path.parent) if manifest_path else (str(ckpts_root.parent) if ckpts_root else None),
        "checkpoints": found_ckpts,
        "reviews_csv": reviews,
        "hf_dataset_dir": hf_dataset_dir,
        "rag_v34_index": str(rag_v34_index) if rag_v34_index else None,
    }


def load_sudo_splits(inputs):
    """Load train/val/test review pair rows with deterministic IDs & gold labels."""
    splits = {}
    if len(inputs.get("reviews_csv", {})) == 3:
        for split in ("train", "val", "test"):
            rows = []
            with open(inputs["reviews_csv"][split], newline="", encoding="utf-8") as f:
                for idx, raw in enumerate(csv.DictReader(f)):
                    row = dict(raw)
                    row["id"] = idx
                    row["gold"] = gold_line(row)
                    row["gold_ids"] = gold_ids_from_row(row)
                    rows.append(row)
            splits[split] = rows
        return splits
    if inputs.get("hf_dataset_dir"):
        from datasets import load_from_disk
        ds = load_from_disk(inputs["hf_dataset_dir"])
        for split, ds_key in (("train", "train"), ("val", "val"), ("test", "test")):
            key = ds_key if ds_key in ds else ("validation" if "validation" in ds else ds_key)
            rows = []
            for idx, raw in enumerate(ds[key]):
                row = dict(raw)
                row["id"] = idx
                row["gold"] = gold_line(row)
                row["gold_ids"] = gold_ids_from_row(row)
                rows.append(row)
            splits[split] = rows
        return splits
    raise FileNotFoundError(
        "Could not locate SUDO train/val/test CSVs or HF dataset_dict.json. "
        "Include beer-com-reviews_*.csv in track_1_data or attach nhphuoc/data-training."
    )


# ---------------------------------------------------------------------------
# Exact Official SUDO Evaluator + Reviewer-Clustered Paired Bootstrap
# ---------------------------------------------------------------------------
def evaluate_predictions(preds_ids, gold_ids):
    """Exact SUDO official 3-class Macro-Class F1 + MISSING semantics.

    preds_ids, gold_ids: int arrays [N, 4] with values in {0:R1, 1:R2, 2:SAME, 3:MISSING}
    (-1 treated as invalid: never TP, counts as FN when gold != MISSING).
    """
    preds = np.asarray(preds_ids, dtype=np.int64)
    gold = np.asarray(gold_ids, dtype=np.int64)
    assert preds.shape == gold.shape and preds.shape[1] == 4

    def _cls_stats(p_arr, g_arr):
        f1s = {}
        tp_sum = fp_sum = fn_sum = 0
        for cid, cname in enumerate(("R1", "R2", "SAME")):
            tp = int(((p_arr == cid) & (g_arr == cid)).sum())
            fp = int(((p_arr == cid) & (g_arr != cid)).sum())
            fn = int(((p_arr != cid) & (g_arr == cid)).sum())
            denom = 2 * tp + fp + fn
            f1s[cname] = (2.0 * tp / denom) if denom > 0 else 0.0
            tp_sum += tp
            fp_sum += fp
            fn_sum += fn
        micro_d = 2 * tp_sum + fp_sum + fn_sum
        return float(np.mean(list(f1s.values()))), (2.0 * tp_sum / micro_d if micro_d else 0.0), f1s

    macro_f1, micro_f1, per_class = _cls_stats(preds, gold)
    per_aspect = {}
    for ai, aname in enumerate(ASPECT_ORDER):
        af1, _, _ = _cls_stats(preds[:, ai : ai + 1], gold[:, ai : ai + 1])
        per_aspect[aname] = round(af1, 4)

    exact = float((preds == gold).all(axis=1).mean())
    flips = int((((preds == 0) & (gold == 1)) | ((preds == 1) & (gold == 0))).sum())
    s_vs_r = int((((preds == 2) & ((gold == 0) | (gold == 1))) | (((preds == 0) | (preds == 1)) & (gold == 2))).sum())
    m_to_r = int(((preds >= 0) & (preds != 3) & (gold == 3)).sum())
    r_to_m = int(((preds == 3) & (gold != 3)).sum())
    total_err = int((preds != gold).sum())
    same_gap = 0.5 * (per_class["R1"] + per_class["R2"]) - per_class["SAME"]

    return {
        "f1_macro_class": round(macro_f1, 6),
        "f1_macro_aspect": round(float(np.mean(list(per_aspect.values()))), 6),
        "f1_micro": round(micro_f1, 6),
        "pair_exact": round(exact, 6),
        "per_class": {k: round(v, 4) for k, v in per_class.items()},
        "per_aspect": per_aspect,
        "same_gap": round(float(same_gap), 4),
        "total_errors": total_err,
        "same_vs_pref": s_vs_r,
        "polarity_flips": flips,
        "missing_to_active_fp": m_to_r,
        "active_to_missing_fn": r_to_m,
    }


def reviewer_clustered_bootstrap(preds_a, preds_b, gold, profiles, n_boot=5000, seed=42):
    """Paired bootstrap resampling reviewer clusters (41 test reviewers) with replacement."""
    pa = np.asarray(preds_a, dtype=np.int64)
    pb = np.asarray(preds_b, dtype=np.int64)
    g = np.asarray(gold, dtype=np.int64)

    groups = defaultdict(list)
    for i, prof in enumerate(profiles):
        groups[str(prof)].append(i)
    group_list = [np.array(idxs, dtype=np.int64) for _, idxs in sorted(groups.items())]
    n_groups = len(group_list)

    # Precompute per-reviewer TP/FP/FN [G, 3] for O(G) vectorized bootstrap!
    def _group_counts(p):
        tp = np.zeros((n_groups, 3), dtype=np.float64)
        fp = np.zeros((n_groups, 3), dtype=np.float64)
        fn = np.zeros((n_groups, 3), dtype=np.float64)
        for gi, idxs in enumerate(group_list):
            pg, gg = p[idxs], g[idxs]
            for c in range(3):
                tp[gi, c] = ((pg == c) & (gg == c)).sum()
                fp[gi, c] = ((pg == c) & (gg != c)).sum()
                fn[gi, c] = ((pg != c) & (gg == c)).sum()
        return tp, fp, fn

    tpa, fpa, fna = _group_counts(pa)
    tpb, fpb, fnb = _group_counts(pb)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_groups, size=(n_boot, n_groups))
    # Build multinomial weights [n_boot, n_groups]
    weights = np.zeros((n_boot, n_groups), dtype=np.float64)
    np.add.at(weights, (np.arange(n_boot)[:, None], draws), 1.0)

    def _f1_from_w(tp, fp, fn):
        tp_s = weights @ tp
        fp_s = weights @ fp
        fn_s = weights @ fn
        denom = 2.0 * tp_s + fp_s + fn_s
        f1 = np.where(denom > 0, 2.0 * tp_s / denom, 0.0)
        return f1.mean(axis=1)

    fa = _f1_from_w(tpa, fpa, fna)
    fb = _f1_from_w(tpb, fpb, fnb)
    diffs = fa - fb
    point_a = evaluate_predictions(pa, g)["f1_macro_class"]
    point_b = evaluate_predictions(pb, g)["f1_macro_class"]
    return {
        "n_reviewers": n_groups,
        "n_boot": n_boot,
        "point_diff": round(float(point_a - point_b), 6),
        "ci95_low": round(float(np.percentile(diffs, 2.5)), 6),
        "ci95_high": round(float(np.percentile(diffs, 97.5)), 6),
        "prob_gt_zero": round(float((diffs > 0).mean()), 4),
    }


# ---------------------------------------------------------------------------
# GPU Model Heads (verbatim from Track A localization & Track B classifier)
# ---------------------------------------------------------------------------
def _build_torch_classes():
    import torch
    from torch import nn
    from torch.nn import functional as F

    def log1mexp(x):
        x = x.clamp(max=-1e-6)
        return torch.where(
            x < -math.log(2.0),
            torch.log1p(-torch.exp(x)),
            torch.log((-torch.expm1(x)).clamp_min(1e-12)),
        )

    class EvidencePoolHead(nn.Module):
        def __init__(self, hidden_size, dim=128, use_pool_norm=True):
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

        def forward(self, hidden, attention_mask, review_mask, query_positions=None):
            hidden_f = hidden.float()
            tokens = self.projection(hidden_f)
            keys = self.key_projection(hidden_f)
            batch_idx = torch.arange(len(tokens), device=tokens.device)
            query_hidden = hidden_f[batch_idx[:, None], query_positions]
            g = self.query_projection(query_hidden)
            q = self.queries[None].expand(len(tokens), -1, -1) + g
            q_side = q[:, :, None, :] + self.side_embeddings[None, None, :, :]
            allowed = review_mask[:, None] & attention_mask[:, None, None].bool()
            with torch.autocast(device_type=tokens.device.type, enabled=False):
                scores = torch.einsum("btd,basd->bast", keys.float(), q_side.float()) / math.sqrt(tokens.shape[-1])
                weights = torch.softmax(scores.masked_fill(~allowed, -torch.inf), dim=-1)
            pooled = torch.einsum("bast,btd->basd", weights.to(tokens.dtype), tokens)
            u1, u2 = self.pool_norm(pooled[:, :, 0]), self.pool_norm(pooled[:, :, 1])
            z = self.pair_projection(torch.cat((u1, u2, u1 - u2, u1 * u2, g, q), -1))
            cls_logits = self.classifier(z)
            verb_logits = self.verbalizer(query_hidden)
            return {
                "logits": cls_logits + verb_logits,
                "classifier_logits": cls_logits,
                "verbalizer_logits": verb_logits,
                "token_weights": weights,
            }

    class NullSinkEvidencePoolHead(nn.Module):
        def __init__(self, hidden_size, dim=128):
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

        def forward(self, hidden, attention_mask, review_mask, query_positions=None):
            hidden_f = hidden.float()
            tokens = self.projection(hidden_f)
            keys = self.key_projection(hidden_f)
            batch_idx = torch.arange(len(tokens), device=tokens.device)
            query_hidden = hidden_f[batch_idx[:, None], query_positions]
            g = self.query_projection(query_hidden)
            q = self.queries[None].expand(len(tokens), -1, -1) + g
            q_side = q[:, :, None, :] + self.side_embeddings[None, None, :, :]
            allowed = review_mask[:, None] & attention_mask[:, None, None].bool()
            with torch.autocast(device_type=tokens.device.type, enabled=False):
                dim = tokens.shape[-1]
                scores = torch.einsum("btd,basd->bast", keys.float(), q_side.float()) / math.sqrt(dim)
                scores_masked = scores.masked_fill(~allowed, -torch.inf)
                review_len = allowed.sum(-1).float().clamp_min(1.0)
                null_score = (
                    (self.null_keys[None].float() * q_side.float()).sum(-1) / math.sqrt(dim)
                    + torch.log(review_len)
                    + self.null_bias[None].float()
                )
                tok_lse = torch.logsumexp(scores_masked, dim=-1)
                delta = tok_lse - null_score
                log_present = F.logsigmoid(delta)
                log_null = F.logsigmoid(-delta)
                present_prob = torch.sigmoid(delta)
                null_mass = torch.sigmoid(-delta)
                cond_weights = F.softmax(scores_masked, dim=-1)
                token_weights = cond_weights * present_prob.unsqueeze(-1)
            pooled_cond = torch.einsum("bast,btd->basd", cond_weights.to(tokens.dtype), tokens)
            u1 = self.pool_norm(pooled_cond[:, :, 0]) * present_prob[:, :, 0:1].to(tokens.dtype)
            u2 = self.pool_norm(pooled_cond[:, :, 1]) * present_prob[:, :, 1:2].to(tokens.dtype)
            z = self.pair_projection(torch.cat((u1, u2, u1 - u2, u1 * u2, g, q), -1))
            active_logits = self.active_classifier(z)
            with torch.autocast(device_type=tokens.device.type, enabled=False):
                log_p_active_cond = F.log_softmax(active_logits.float(), dim=-1)
                log_p_comp = log_present[:, :, 0] + log_present[:, :, 1]
                log_p_miss = torch.logaddexp(log_null[:, :, 0], log_present[:, :, 0] + log_null[:, :, 1])
                cls_logits = torch.cat(
                    (log_p_active_cond + log_p_comp.unsqueeze(-1), log_p_miss.unsqueeze(-1)), dim=-1
                )
            verb_logits = self.verbalizer(query_hidden)
            return {
                "logits": cls_logits + verb_logits,
                "classifier_logits": cls_logits,
                "verbalizer_logits": verb_logits,
                "token_weights": token_weights,
                "null_mass": null_mass,
            }

    class QueryHead(nn.Module):
        def __init__(self, hidden_size, dim=128):
            super().__init__()
            self.projection = nn.Sequential(nn.Linear(hidden_size, dim), nn.GELU(), nn.LayerNorm(dim))
            self.classifier = nn.Linear(dim, 4)
            self.verbalizer = nn.Linear(hidden_size, 4, bias=False)

        def forward(self, hidden, attention_mask, review_mask, query_positions):
            batch = torch.arange(len(hidden), device=hidden.device)[:, None]
            query_hidden = hidden[batch, query_positions].float()
            z = self.projection(query_hidden)
            cls_logits = self.classifier(z)
            verb_logits = self.verbalizer(query_hidden)
            return {
                "logits": cls_logits + verb_logits,
                "classifier_logits": cls_logits,
                "verbalizer_logits": verb_logits,
            }

    class OrdinalQueryHead(nn.Module):
        def __init__(self, hidden_size, dim=128):
            super().__init__()
            self.projection = nn.Sequential(nn.Linear(hidden_size, dim), nn.GELU(), nn.LayerNorm(dim))
            self.presence = nn.Linear(dim, 1)
            self.score = nn.Linear(dim, 1, bias=False)
            self.center = nn.Parameter(torch.zeros(4))
            self.half_gap_raw = nn.Parameter(torch.zeros(4))
            self.verbalizer = nn.Linear(hidden_size, 4, bias=False)

        def forward(self, hidden, attention_mask, review_mask, query_positions):
            batch = torch.arange(len(hidden), device=hidden.device)[:, None]
            query_hidden = hidden[batch, query_positions].float()
            z = self.projection(query_hidden)
            with torch.autocast(device_type=hidden.device.type, enabled=False):
                z_f = z.float()
                pres_logit = self.presence(z_f).squeeze(-1)
                log_p_act = F.logsigmoid(pres_logit)
                log_p_miss = F.logsigmoid(-pres_logit)
                s = self.score(z_f).squeeze(-1)
                half_gap = F.softplus(self.half_gap_raw)[None].clamp_min(1e-4)
                a1 = s + self.center[None] + half_gap
                a2 = s + self.center[None] - half_gap
                log_p_r1 = F.logsigmoid(a2)
                log_p_r2 = F.logsigmoid(-a1)
                log_p_same = F.logsigmoid(a1) + F.logsigmoid(-a2) + log1mexp(-(2.0 * half_gap))
                cls_logits = torch.stack(
                    (log_p_act + log_p_r1, log_p_act + log_p_r2, log_p_act + log_p_same, log_p_miss), dim=-1
                )
            verb_logits = self.verbalizer(query_hidden)
            return {
                "logits": cls_logits + verb_logits,
                "classifier_logits": cls_logits,
                "verbalizer_logits": verb_logits,
                "coral_score": s,
                "ordinal_missing_prob": torch.exp(log_p_miss),
            }

    return {
        "EvidencePoolHead": EvidencePoolHead,
        "NullSinkEvidencePoolHead": NullSinkEvidencePoolHead,
        "QueryHead": QueryHead,
        "OrdinalQueryHead": OrdinalQueryHead,
    }


# ---------------------------------------------------------------------------
# Prompt builders for Track A and Track B
# ---------------------------------------------------------------------------
def build_track_a_messages(row, prompt_style, rag_demos=None):
    user_body = f"Review 1:\n{row['reviewText_1']}\n\nReview 2:\n{row['reviewText_2']}"
    if prompt_style == "label_first":
        system = LABEL_FIRST_SYSTEM
        user = user_body + "\n\n" + LABEL_FIRST_INSTRUCTION
    else:
        system = RATIONALE_LABEL_SYSTEM
        user = "[LABEL]\n" + user_body + "\n\n" + RATIONALE_LABEL_INSTRUCTION

    msgs = [{"role": "system", "content": system}]
    if rag_demos:
        for demo_row in rag_demos:
            d_body = f"Review 1:\n{demo_row['reviewText_1']}\n\nReview 2:\n{demo_row['reviewText_2']}"
            d_user = "[LABEL]\n" + d_body + "\n\n" + RATIONALE_LABEL_INSTRUCTION
            msgs.append({"role": "user", "content": d_user})
            msgs.append({"role": "assistant", "content": demo_row["gold"]})
    msgs.append({"role": "user", "content": user})
    return msgs


def render_track_b_prompt(tokenizer, row):
    user, regions = "", []
    for side in (1, 2):
        user += f"Review {side}:\n"
        start = len(user)
        user += str(row[f"reviewText_{side}"])
        regions.append((start, len(user)))
        user += "\n\n"
    query_chars = []
    for aspect in ASPECT_ORDER:
        user += aspect + ": "
        query_chars.append(len(user))
        user += "?\n"
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": CLASSIFIER_SYSTEM}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    if prompt.count(user) != 1:
        raise ValueError("Cannot uniquely locate Track B user content in chat template.")
    shift = prompt.index(user)
    return prompt, [(a + shift, b + shift) for a, b in regions], [p + shift for p in query_chars]


# ---------------------------------------------------------------------------
# GPU Extraction Worker (runs inside isolated subprocess per GPU)
# ---------------------------------------------------------------------------
def _crop_kv_cache(kv, target_len):
    if hasattr(kv, "crop"):
        kv.crop(target_len)
        return kv
    # Legacy tuple-of-tuples fallback
    return tuple((k[:, :, :target_len, :], v[:, :, :target_len, :]) for k, v in kv)


def _native_dtype():
    import torch
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _extract_track_a_shard(
    ckpt_dir,
    meta,
    rows,
    train_rows,
    rag_payload,
    n_fewshot,
    swapped,
    out_jsonl,
    base_model,
    model_revision,
):
    import torch
    from torch.nn import functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = _native_dtype()
    tok = AutoTokenizer.from_pretrained(ckpt_dir, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    quant = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        if torch.cuda.is_available()
        else None
    )
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        revision=model_revision,
        quantization_config=quant,
        torch_dtype=dtype,
        device_map={"": 0} if torch.cuda.is_available() else None,
    )
    model = PeftModel.from_pretrained(base, ckpt_dir)
    model.eval()
    model.config.use_cache = True

    out_records = []
    sanity_checked = False
    t0 = time.perf_counter()

    with torch.inference_mode():
        for raw_row in rows:
            # Build RAG demos from canonical key, swapping demo rows when query is swapped
            demos = None
            if meta.get("rag_v34") and n_fewshot > 0 and rag_payload is not None:
                ck = rag_key(raw_row["reviewText_1"], raw_row["reviewText_2"])
                demo_ids = rag_payload["index"][ck][:n_fewshot]
                demos = [swap_row(train_rows[i]) if swapped else train_rows[i] for i in demo_ids]

            row = swap_row(raw_row) if swapped else raw_row
            msgs = build_track_a_messages(row, meta["prompt_style"], rag_demos=demos)
            prompt_str = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
            cur_ids = list(prompt_ids)
            cur_len = len(cur_ids)
            cur_text = ""

            in_t = torch.tensor([cur_ids], dtype=torch.long, device=device)
            am_t = torch.ones_like(in_t)
            cp_t = torch.arange(0, cur_len, dtype=torch.long, device=device)
            out = model(
                input_ids=in_t,
                attention_mask=am_t,
                cache_position=cp_t,
                use_cache=True,
                return_dict=True,
            )

            kv = out.past_key_values
            last_logit = out.logits[:, -1, :].float()  # [1, V] predicts token at cur_len

            aspect_log_probs = np.zeros((4, 4), dtype=np.float64)
            chosen_ids = []
            for ai, aspect in enumerate(ASPECT_ORDER):
                sep = "" if ai == 0 else " "
                cand_suffixes = []
                for ci, cname in enumerate(CLASS_NAMES):
                    full_ids = tok.encode(prompt_str + cur_text + f"{sep}{aspect}={cname}", add_special_tokens=False)
                    if full_ids[:cur_len] != cur_ids:
                        raise RuntimeError(
                            f"BPE boundary merge detected at aspect={aspect}, cls={cname} on pair {raw_row['id']}"
                        )
                    cand_suffixes.append(full_ids[cur_len:])

                first_logp = F.log_softmax(last_logit[0], dim=-1)
                for ci, sfx in enumerate(cand_suffixes):
                    lp = float(first_logp[sfx[0]].item())
                    if len(sfx) > 1:
                        step_in = torch.tensor([sfx[:-1]], dtype=torch.long, device=device)
                        step_am = torch.ones((1, cur_len + len(sfx) - 1), dtype=torch.long, device=device)
                        step_cp = torch.arange(cur_len, cur_len + len(sfx) - 1, dtype=torch.long, device=device)
                        step_out = model(
                            input_ids=step_in,
                            attention_mask=step_am,
                            past_key_values=kv,
                            cache_position=step_cp,
                            use_cache=True,
                            return_dict=True,
                        )
                        step_lp = F.log_softmax(step_out.logits[0].float(), dim=-1)
                        for j in range(len(sfx) - 1):
                            lp += float(step_lp[j, sfx[j + 1]].item())
                        kv = _crop_kv_cache(step_out.past_key_values, cur_len)
                    aspect_log_probs[ai, ci] = lp

                best_ci = int(np.argmax(aspect_log_probs[ai]))
                chosen_ids.append(best_ci)
                best_sfx = cand_suffixes[best_ci]

                # Advance KV cache cleanly for next aspect
                if ai < 3:
                    adv_in = torch.tensor([best_sfx], dtype=torch.long, device=device)
                    adv_am = torch.ones((1, cur_len + len(best_sfx)), dtype=torch.long, device=device)
                    adv_cp = torch.arange(cur_len, cur_len + len(best_sfx), dtype=torch.long, device=device)
                    adv_out = model(
                        input_ids=adv_in,
                        attention_mask=adv_am,
                        past_key_values=kv,
                        cache_position=adv_cp,
                        use_cache=True,
                        return_dict=True,
                    )
                    kv = adv_out.past_key_values
                    last_logit = adv_out.logits[:, -1, :].float()
                    cur_ids.extend(best_sfx)
                    cur_len = len(cur_ids)
                    cur_text += f"{sep}{aspect}={CLASS_NAMES[best_ci]}"

            # First-pair KV cache sanity gate against uncached full forward
            if not sanity_checked:
                full_chosen_str = prompt_str + " ".join(
                    f"{a}={CLASS_NAMES[c]}" for a, c in zip(ASPECT_ORDER, chosen_ids)
                )
                full_ids = tok.encode(full_chosen_str, add_special_tokens=False)
                unc = model(input_ids=torch.tensor([full_ids], dtype=torch.long, device=device), use_cache=False)
                unc_lp = F.log_softmax(unc.logits[0, :-1].float(), dim=-1)
                p0 = len(prompt_ids)
                unc_sum = sum(float(unc_lp[pos - 1, full_ids[pos]].item()) for pos in range(p0, len(full_ids)))
                kv_sum = sum(float(aspect_log_probs[ai, chosen_ids[ai]]) for ai in range(4))
                if abs(unc_sum - kv_sum) > 0.15:
                    raise RuntimeError(
                        f"KV-cache sanity check failed on pair {raw_row['id']}: kv_sum={kv_sum:.4f} vs uncached={unc_sum:.4f}"
                    )
                sanity_checked = True

            # Convert sequence log-probs to canonical (R1, R2) orientation
            lp_norm = aspect_log_probs - aspect_log_probs.max(axis=-1, keepdims=True)
            probs = np.exp(lp_norm)
            probs = probs / probs.sum(axis=-1, keepdims=True)
            if swapped:
                aspect_log_probs = aspect_log_probs[:, SWAP_CLASS_PERM]
                probs = probs[:, SWAP_CLASS_PERM]

            out_records.append(
                {
                    "id": int(raw_row["id"]),
                    "profileName": str(raw_row.get("profileName", "")),
                    "gold_ids": raw_row["gold_ids"],
                    "log_probs": np.round(aspect_log_probs, 6).tolist(),
                    "probs": np.round(probs, 6).tolist(),
                    "pred_ids": probs.argmax(axis=-1).tolist(),
                }
            )

    elapsed = time.perf_counter() - t0
    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for rec in out_records:
            f.write(json.dumps(rec) + "\n")
    print(f"[TrackA worker] {len(out_records)} pairs -> {Path(out_jsonl).name} in {elapsed:.1f}s", flush=True)


def _extract_track_b_shard(
    ckpt_dir,
    meta,
    rows,
    swapped,
    out_jsonl,
    base_model,
    model_revision,
):
    import torch
    from torch.nn import functional as F
    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = _native_dtype()
    tok = AutoTokenizer.from_pretrained(ckpt_dir, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    quant = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        if torch.cuda.is_available()
        else None
    )
    base = AutoModel.from_pretrained(
        base_model,
        revision=model_revision,
        quantization_config=quant,
        torch_dtype=dtype,
        device_map={"": 0} if torch.cuda.is_available() else None,
    )
    backbone = PeftModel.from_pretrained(base, ckpt_dir)
    backbone.eval()

    head_sd = torch.load(Path(ckpt_dir) / "head.pt", map_location="cpu")
    classes = _build_torch_classes()
    hidden_size = backbone.config.hidden_size
    if "null_keys" in head_sd:
        head = classes["NullSinkEvidencePoolHead"](hidden_size, 128)
    elif "half_gap_raw" in head_sd:
        head = classes["OrdinalQueryHead"](hidden_size, 128)
    elif "pair_projection.0.weight" in head_sd:
        head = classes["EvidencePoolHead"](hidden_size, 128, use_pool_norm=("pool_norm.weight" in head_sd))
    else:
        head = classes["QueryHead"](hidden_size, 128)
    head.load_state_dict(head_sd)
    head.to(device=device, dtype=torch.float32).eval()

    out_records = []
    t0 = time.perf_counter()

    with torch.inference_mode():
        for raw_row in rows:
            row = swap_row(raw_row) if swapped else raw_row
            prompt_str, regions, query_chars = render_track_b_prompt(tok, row)
            enc = tok(prompt_str, return_offsets_mapping=True, add_special_tokens=False)
            input_ids = enc["input_ids"]
            offsets = enc["offset_mapping"]
            L = len(input_ids)

            # Query token positions (the '?' token after each aspect)
            q_pos = []
            for qc in query_chars:
                idx = next((i for i, (a, b) in enumerate(offsets) if b > a and a <= qc < b), None)
                if idx is None:
                    raise RuntimeError(f"Cannot locate query position char={qc} on pair {raw_row['id']}")
                q_pos.append(idx)

            rev_mask = np.zeros((2, L), dtype=bool)
            for s, (st, en) in enumerate(regions):
                rev_mask[s] = [b > a and st <= a and b <= en for a, b in offsets]

            in_t = torch.tensor([input_ids], dtype=torch.long, device=device)
            am_t = torch.ones_like(in_t)
            pos_t = torch.arange(0, L, dtype=torch.long, device=device)[None]
            qp_t = torch.tensor([q_pos], dtype=torch.long, device=device)
            rm_t = torch.tensor(rev_mask[None], dtype=torch.bool, device=device)

            hidden = backbone(
                input_ids=in_t,
                attention_mask=am_t,
                position_ids=pos_t,
                use_cache=False,
                output_hidden_states=False,
                output_attentions=False,
                return_dict=True,
            ).last_hidden_state
            hout = head(hidden, am_t, rm_t, qp_t)

            logits = hout["logits"][0].float().cpu().numpy()
            cls_l = hout["classifier_logits"][0].float().cpu().numpy()
            vrb_l = hout["verbalizer_logits"][0].float().cpu().numpy()
            probs = F.softmax(hout["logits"][0].float(), dim=-1).cpu().numpy()

            extra = {}
            if "coral_score" in hout:
                cs = hout["coral_score"][0].float().cpu().numpy()
                extra["coral_score"] = np.round(-cs if swapped else cs, 6).tolist()
                extra["ordinal_missing_prob"] = np.round(
                    hout["ordinal_missing_prob"][0].float().cpu().numpy(), 6
                ).tolist()
            if "null_mass" in hout:
                nm_np = hout["null_mass"][0].float().cpu().numpy()  # [4, 2]
                if swapped:
                    nm_np = nm_np[:, [1, 0]]
                extra["null_mass"] = np.round(nm_np, 6).tolist()

            if swapped:
                logits = logits[:, SWAP_CLASS_PERM]
                cls_l = cls_l[:, SWAP_CLASS_PERM]
                vrb_l = vrb_l[:, SWAP_CLASS_PERM]
                probs = probs[:, SWAP_CLASS_PERM]

            out_records.append(
                {
                    "id": int(raw_row["id"]),
                    "profileName": str(raw_row.get("profileName", "")),
                    "gold_ids": raw_row["gold_ids"],
                    "logits": np.round(logits, 6).tolist(),
                    "classifier_logits": np.round(cls_l, 6).tolist(),
                    "verbalizer_logits": np.round(vrb_l, 6).tolist(),
                    "probs": np.round(probs, 6).tolist(),
                    "pred_ids": probs.argmax(axis=-1).tolist(),
                    **extra,
                }
            )

    elapsed = time.perf_counter() - t0
    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for rec in out_records:
            f.write(json.dumps(rec) + "\n")
    print(f"[TrackB worker] {len(out_records)} pairs -> {Path(out_jsonl).name} in {elapsed:.1f}s", flush=True)


def run_worker_from_spec(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    inputs = spec["inputs"]
    splits = load_sudo_splits(inputs)
    all_rows = splits[spec["split"]]
    shard_rows = all_rows[spec["rank"] :: spec["world_size"]]
    meta = MODEL_REGISTRY[spec["model_key"]]
    if meta["track"] == "A":
        rag_payload = json.loads(Path(inputs["rag_v34_index"]).read_text()) if (meta.get("rag_v34") and inputs.get("rag_v34_index")) else None
        _extract_track_a_shard(
            ckpt_dir=inputs["checkpoints"][spec["model_key"]],
            meta=meta,
            rows=shard_rows,
            train_rows=splits["train"],
            rag_payload=rag_payload,
            n_fewshot=int(spec.get("n_fewshot", 2)),
            swapped=bool(spec["swapped"]),
            out_jsonl=spec["out_jsonl"],
            base_model=spec["base_model"],
            model_revision=spec["model_revision"],
        )
    else:
        _extract_track_b_shard(
            ckpt_dir=inputs["checkpoints"][spec["model_key"]],
            meta=meta,
            rows=shard_rows,
            swapped=bool(spec["swapped"]),
            out_jsonl=spec["out_jsonl"],
            base_model=spec["base_model"],
            model_revision=spec["model_revision"],
        )


def extract_model_predictions(
    model_key,
    split,
    swapped,
    inputs,
    output_dir,
    worker_script_path,
    *,
    num_gpus=2,
    n_fewshot=2,
    tag_suffix="",
    base_model=DEFAULT_BASE_MODEL,
    model_revision=DEFAULT_MODEL_REVISION,
):
    """Run parallel multi-GPU subprocess extraction with automatic disk cache."""
    orient = "swp" if swapped else "fwd"
    cache_dir = Path(output_dir) / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    merged_path = cache_dir / f"{model_key}{tag_suffix}_{split}_{orient}.jsonl"

    if merged_path.is_file():
        print(f"  [CACHE HIT] {merged_path.name}", flush=True)
        return str(merged_path)

    import torch
    avail = torch.cuda.device_count() if torch.cuda.is_available() else 0
    world = max(1, min(int(num_gpus), avail)) if avail > 0 else 1

    procs = []
    shard_paths = []
    t0 = time.perf_counter()
    for rank in range(world):
        sp = cache_dir / f".tmp_{model_key}{tag_suffix}_{split}_{orient}_r{rank}.jsonl"
        spec_p = cache_dir / f".tmp_spec_{model_key}{tag_suffix}_{split}_{orient}_r{rank}.json"
        spec_p.write_text(
            json.dumps(
                {
                    "model_key": model_key,
                    "split": split,
                    "swapped": swapped,
                    "n_fewshot": n_fewshot,
                    "rank": rank,
                    "world_size": world,
                    "inputs": inputs,
                    "out_jsonl": str(sp),
                    "base_model": base_model,
                    "model_revision": model_revision,
                }
            )
        )
        shard_paths.append((sp, spec_p))
        env = dict(os.environ)
        if avail > 0:
            env["CUDA_VISIBLE_DEVICES"] = str(rank)
        cmd = [sys.executable, str(worker_script_path), "--worker-spec", str(spec_p)]
        procs.append((rank, subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))

    errors = []
    for rank, proc in procs:
        out_txt, _ = proc.communicate()
        if proc.returncode != 0:
            errors.append(f"rank {rank} rc={proc.returncode}:\n{out_txt[-2000:]}")
        else:
            for line in out_txt.strip().splitlines()[-3:]:
                print(f"    [GPU{rank}] {line}", flush=True)
    if errors:
        raise RuntimeError("Worker extraction failed:\n" + "\n".join(errors))

    # Merge deterministically by pair id
    all_recs = []
    for sp, spec_p in shard_paths:
        with sp.open(encoding="utf-8") as f:
            all_recs.extend(json.loads(l) for l in f)
        sp.unlink(missing_ok=True)
        spec_p.unlink(missing_ok=True)
    all_recs.sort(key=lambda r: int(r["id"]))
    tmp_m = merged_path.with_suffix(".jsonl.tmp")
    with tmp_m.open("w", encoding="utf-8") as f:
        for r in all_recs:
            f.write(json.dumps(r) + "\n")
    tmp_m.replace(merged_path)

    print(
        f"  [DONE] {merged_path.name} ({len(all_recs)} pairs, {world} GPU(s), {time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return str(merged_path)


# ---------------------------------------------------------------------------
# Analysis Suite (Experiments #1 through #4 — Pure CPU, Instant & Deterministic)
# ---------------------------------------------------------------------------
def load_cached_probs(jsonl_path):
    rows = [json.loads(l) for l in Path(jsonl_path).open(encoding="utf-8")]
    rows.sort(key=lambda r: int(r["id"]))
    probs = np.array([r["probs"] for r in rows], dtype=np.float64)
    gold = np.array([r["gold_ids"] for r in rows], dtype=np.int64)
    profiles = [str(r.get("profileName", "")) for r in rows]
    extra = {}
    for k in ("logits", "classifier_logits", "verbalizer_logits", "log_probs", "coral_score", "ordinal_missing_prob", "null_mass"):
        if k in rows[0]:
            extra[k] = np.array([r[k] for r in rows], dtype=np.float64)
    return probs, gold, profiles, extra


def combine_tta(p_fwd, p_swp, mode="linear"):
    if mode == "linear":
        p = 0.5 * (p_fwd + p_swp)
        return p / np.clip(p.sum(axis=-1, keepdims=True), 1e-12, None)
    lp = 0.5 * (np.log(np.clip(p_fwd, 1e-12, 1.0)) + np.log(np.clip(p_swp, 1e-12, 1.0)))
    lp = lp - lp.max(axis=-1, keepdims=True)
    p = np.exp(lp)
    return p / p.sum(axis=-1, keepdims=True)


def run_exp1_symmetry_tta(cache_map):
    """Exp #1: Order-Equivariant Inference (Forward vs Swapped vs Linear/Geometric TTA).

    Val-first by design: always computes complete Validation metrics + 42-reviewer
    paired bootstrap; evaluates Test only when `test_fwd`/`test_swp` are present.
    """
    results = {}
    for mkey, paths in cache_map.items():
        vf_p, vg, vprof, _ = load_cached_probs(paths["val_fwd"])
        vs_p, _, _, _ = load_cached_probs(paths["val_swp"])

        v_lin = combine_tta(vf_p, vs_p, "linear")
        v_geo = combine_tta(vf_p, vs_p, "geo")

        val_disagree = float((vf_p.argmax(-1) != vs_p.argmax(-1)).mean())
        val_swap_r1r2_flip = int(
            (((vf_p.argmax(-1) == 0) & (vs_p.argmax(-1) == 1)) | ((vf_p.argmax(-1) == 1) & (vs_p.argmax(-1) == 0))).sum()
        )

        val_m_fwd = evaluate_predictions(vf_p.argmax(-1), vg)
        val_m_swp = evaluate_predictions(vs_p.argmax(-1), vg)
        val_m_lin = evaluate_predictions(v_lin.argmax(-1), vg)
        val_m_geo = evaluate_predictions(v_geo.argmax(-1), vg)
        best_tta_mode = "geo" if val_m_geo["f1_macro_class"] >= val_m_lin["f1_macro_class"] else "linear"
        v_best = v_geo if best_tta_mode == "geo" else v_lin

        val_bs_geo = reviewer_clustered_bootstrap(v_geo.argmax(-1), vf_p.argmax(-1), vg, vprof)
        val_bs_best = reviewer_clustered_bootstrap(v_best.argmax(-1), vf_p.argmax(-1), vg, vprof)

        rec = {
            "display": MODEL_REGISTRY[mkey]["display"],
            "recorded_val_f1": MODEL_REGISTRY[mkey]["recorded_val_f1"],
            "recorded_test_f1": MODEL_REGISTRY[mkey]["recorded_test_f1"],
            "val_fwd": val_m_fwd,
            "val_swp": val_m_swp,
            "val_tta_lin": val_m_lin,
            "val_tta_geo": val_m_geo,
            "val_fwd_f1": val_m_fwd["f1_macro_class"],
            "val_swp_f1": val_m_swp["f1_macro_class"],
            "val_tta_lin_f1": val_m_lin["f1_macro_class"],
            "val_tta_geo_f1": val_m_geo["f1_macro_class"],
            "val_selected_tta_mode": best_tta_mode,
            "order_disagreement_val": round(val_disagree, 4),
            "val_swap_r1r2_inconsistency_slots": val_swap_r1r2_flip,
            "val_bootstrap_tta_geo_vs_fwd": val_bs_geo,
            "val_bootstrap_tta_vs_fwd": val_bs_best,
        }

        if "test_fwd" in paths and "test_swp" in paths:
            tf_p, tg, tprof, _ = load_cached_probs(paths["test_fwd"])
            ts_p, _, _, _ = load_cached_probs(paths["test_swp"])
            t_lin = combine_tta(tf_p, ts_p, "linear")
            t_geo = combine_tta(tf_p, ts_p, "geo")
            test_disagree = float((tf_p.argmax(-1) != ts_p.argmax(-1)).mean())
            test_swap_r1r2_flip = int(
                (((tf_p.argmax(-1) == 0) & (ts_p.argmax(-1) == 1)) | ((tf_p.argmax(-1) == 1) & (ts_p.argmax(-1) == 0))).sum()
            )
            t_best = t_geo if best_tta_mode == "geo" else t_lin
            rec.update(
                {
                    "test_fwd": evaluate_predictions(tf_p.argmax(-1), tg),
                    "test_swp": evaluate_predictions(ts_p.argmax(-1), tg),
                    "test_tta_lin": evaluate_predictions(t_lin.argmax(-1), tg),
                    "test_tta_geo": evaluate_predictions(t_geo.argmax(-1), tg),
                    "order_disagreement_test": round(test_disagree, 4),
                    "test_swap_r1r2_inconsistency_slots": test_swap_r1r2_flip,
                    "bootstrap_tta_vs_fwd": reviewer_clustered_bootstrap(t_best.argmax(-1), tf_p.argmax(-1), tg, tprof),
                }
            )
        results[mkey] = rec
    return results


def _make_reviewer_folds(profiles, n_folds=5):
    uniq = sorted(set(str(p) for p in profiles))
    fold_of_prof = {p: i % n_folds for i, p in enumerate(uniq)}
    return np.array([fold_of_prof[str(p)] for p in profiles], dtype=np.int64)


def _scale_probs_by_temp(probs, T=1.0):
    """Apply 1-DOF temperature scaling T > 0 to probability tensor [..., 4]."""
    lp = np.log(np.clip(probs, 1e-12, 1.0)) / float(T)
    lp = lp - lp.max(axis=-1, keepdims=True)
    p = np.exp(lp)
    return p / p.sum(axis=-1, keepdims=True)


def _compute_nll(probs, gold):
    n_idx = np.arange(len(gold))[:, None]
    a_idx = np.arange(gold.shape[1])[None, :]
    p_gold = np.clip(probs[n_idx, a_idx, gold], 1e-12, 1.0)
    return float(-np.log(p_gold).mean())


def fit_temperature_1dof(probs, gold):
    """Fit single scalar temperature T > 0 minimizing NLL on given (probs, gold)."""
    best_T = 1.0
    best_nll = _compute_nll(probs, gold)
    for T in np.linspace(0.35, 3.0, 107):
        nll = _compute_nll(_scale_probs_by_temp(probs, T), gold)
        if nll < best_nll - 1e-8:
            best_nll = nll
            best_T = float(T)
    for T in np.linspace(max(0.25, best_T - 0.05), min(3.5, best_T + 0.05), 21):
        nll = _compute_nll(_scale_probs_by_temp(probs, T), gold)
        if nll < best_nll - 1e-8:
            best_nll = nll
            best_T = float(T)
    return best_T, best_nll


def fit_bayes_plugin_params(probs_scaled, gold=None, n_iter=25):
    """Fixed-point iteration for 3-class Macro-F1 Bayes Plug-in (Narasimhan et al., 2015).

    Solves U(c | x) = (2 * p_c(x) - F_c^*) / (pi_c + q_c) for c in {R1, R2, SAME}.
    Predicts active class argmax_c U(c | x) when max_c U(c | x) > 0, else MISSING (3).
    If `gold` is provided (from training folds only), uses training-fold gold priors
    and empirical TP rates; otherwise uses unsupervised expected probabilities.
    """
    if gold is not None:
        pi = np.array([(gold == c).mean() for c in range(3)], dtype=np.float64)
    else:
        pi = probs_scaled[..., :3].reshape(-1, 3).mean(axis=0)
    F_star = np.array([0.68, 0.68, 0.62], dtype=np.float64)
    q = pi.copy()
    for _ in range(n_iter):
        denom = np.clip(pi + q, 1e-6, None)[None, None, :]
        U = (2.0 * probs_scaled[..., :3] - F_star[None, None, :]) / denom
        max_u = U.max(axis=-1)
        best_c = U.argmax(axis=-1)
        preds = np.where(max_u <= 0.0, 3, best_c)
        q_new = np.array([(preds == c).mean() for c in range(3)], dtype=np.float64)
        if gold is not None:
            tp = np.array([((preds == c) & (gold == c)).mean() for c in range(3)], dtype=np.float64)
        else:
            tp = np.array([(probs_scaled[..., c] * (preds == c)).mean() for c in range(3)], dtype=np.float64)
        F_new = np.clip(2.0 * tp / np.clip(pi + q_new, 1e-6, None), 0.05, 0.99)
        if np.max(np.abs(F_new - F_star)) < 1e-6 and np.max(np.abs(q_new - q)) < 1e-6:
            F_star, q = F_new, q_new
            break
        F_star = 0.5 * F_star + 0.5 * F_new
        q = 0.5 * q + 0.5 * q_new
    return {"F_star": F_star, "pi": pi, "q": q}


def apply_bayes_plugin(probs_scaled, plugin_params):
    F_star = np.asarray(plugin_params["F_star"], dtype=np.float64)
    pi = np.asarray(plugin_params["pi"], dtype=np.float64)
    q = np.asarray(plugin_params["q"], dtype=np.float64)
    denom = np.clip(pi + q, 1e-6, None)[None, None, :]
    U = (2.0 * probs_scaled[..., :3] - F_star[None, None, :]) / denom
    max_u = U.max(axis=-1)
    best_c = U.argmax(axis=-1)
    return np.where(max_u <= 0.0, 3, best_c)


def fit_bayes_bias_2param(probs, gold, reg_l2=0.015):
    """Find regularized symmetric 2-param log-prob bias (b_SAME, b_MISSING) for Macro-Class F1.

    Uses mild L2 shrinkage toward (0, 0) and conservative range [-0.45, +0.45] to avoid
    overfitting step-function F1 cliffs on 42 validation reviewers.
    """
    lp = np.log(np.clip(probs, 1e-12, 1.0))

    def _obj(bs, bm):
        adj = lp.copy()
        adj[:, :, 2] += bs
        adj[:, :, 3] += bm
        f1 = evaluate_predictions(adj.argmax(-1), gold)["f1_macro_class"]
        return f1 - reg_l2 * (bs * bs + bm * bm)

    best_obj = _obj(0.0, 0.0)
    best_pair = (0.0, 0.0)
    for b_same in np.linspace(-0.45, 0.45, 19):
        for b_miss in np.linspace(-0.45, 0.45, 19):
            sc = _obj(float(b_same), float(b_miss))
            if sc > best_obj + 1e-7:
                best_obj = sc
                best_pair = (float(b_same), float(b_miss))
    b0, m0 = best_pair
    for b_same in np.linspace(max(-0.45, b0 - 0.06), min(0.45, b0 + 0.06), 13):
        for b_miss in np.linspace(max(-0.45, m0 - 0.06), min(0.45, m0 + 0.06), 13):
            sc = _obj(float(b_same), float(b_miss))
            if sc > best_obj + 1e-7:
                best_obj = sc
                best_pair = (float(b_same), float(b_miss))
    adj = lp.copy()
    adj[:, :, 2] += best_pair[0]
    adj[:, :, 3] += best_pair[1]
    return best_pair, evaluate_predictions(adj.argmax(-1), gold)["f1_macro_class"]


def fit_bayes_bias_per_aspect(probs, gold, init_pair=(0.0, 0.0), reg_l2=0.0):
    """Coordinate-ascent per-aspect (b_SAME, b_MISSING) initialized at global optimum."""
    lp = np.log(np.clip(probs, 1e-12, 1.0))
    biases = np.zeros((4, 4), dtype=np.float64)
    biases[:, 2] = init_pair[0]
    biases[:, 3] = init_pair[1]

    def _obj(b):
        f1 = evaluate_predictions((lp + b[None]).argmax(-1), gold)["f1_macro_class"]
        if reg_l2 > 0:
            pen = reg_l2 * float(((b[:, 2] - init_pair[0]) ** 2 + (b[:, 3] - init_pair[1]) ** 2).sum())
            return f1 - pen
        return f1

    cur_score = _obj(biases)
    for _ in range(2):
        for ai in range(4):
            for c_idx, base_val in ((2, init_pair[0]), (3, init_pair[1])):
                best_v = biases[ai, c_idx]
                for cand in np.linspace(base_val - 0.5, base_val + 0.5, 21):
                    biases[ai, c_idx] = cand
                    sc = _obj(biases)
                    if sc > cur_score + 1e-7:
                        cur_score = sc
                        best_v = float(cand)
                biases[ai, c_idx] = best_v
    return biases, evaluate_predictions((lp + biases[None]).argmax(-1), gold)["f1_macro_class"]


def apply_bayes_bias(probs, biases):
    lp = np.log(np.clip(probs, 1e-12, 1.0))
    if np.ndim(biases) == 1:
        b = np.array([0.0, 0.0, biases[0], biases[1]], dtype=np.float64)[None, None, :]
    else:
        b = np.asarray(biases, dtype=np.float64)[None, :, :]
    return (lp + b).argmax(-1)


def evaluate_bayes_f1_with_val_cv(
    val_probs,
    val_gold,
    val_profiles,
    test_probs=None,
    test_gold=None,
    test_profiles=None,
):
    """Strict 5-fold reviewer-grouped OOF-CV on Val for:
      1) 1-DOF Temperature Scaling + Bayes Plug-in (Unsupervised & Fold-Gold-Supervised)
      2) 2-Param L2-Regularized Log-Prob Bias (b_SAME, b_MISSING)
      3) 8-Param L2-Regularized Per-Aspect Log-Prob Bias
    """
    folds = _make_reviewer_folds(val_profiles, n_folds=5)
    oof_plug_unsup = np.zeros_like(val_gold)
    oof_plug_gold = np.zeros_like(val_gold)
    oof_2p = np.zeros_like(val_gold)
    oof_8p = np.zeros_like(val_gold)
    oof_temp_probs = np.zeros_like(val_probs)
    fold_temps = []

    for f_id in range(5):
        tr = folds != f_id
        va = folds == f_id

        # 1. 1-DOF Temperature Scaling fit on training fold -> Bayes Plug-in
        T_tr, _ = fit_temperature_1dof(val_probs[tr], val_gold[tr])
        fold_temps.append(round(T_tr, 4))
        p_tr_scaled = _scale_probs_by_temp(val_probs[tr], T_tr)
        p_va_scaled = _scale_probs_by_temp(val_probs[va], T_tr)
        oof_temp_probs[va] = p_va_scaled

        plug_u_tr = fit_bayes_plugin_params(p_tr_scaled, gold=None)
        oof_plug_unsup[va] = apply_bayes_plugin(p_va_scaled, plug_u_tr)

        plug_g_tr = fit_bayes_plugin_params(p_tr_scaled, gold=val_gold[tr])
        oof_plug_gold[va] = apply_bayes_plugin(p_va_scaled, plug_g_tr)

        # 2. 2-Param & 8-Param Regularized Bayes Thresholding
        pair_tr, _ = fit_bayes_bias_2param(val_probs[tr], val_gold[tr])
        oof_2p[va] = apply_bayes_bias(val_probs[va], pair_tr)
        b8_tr, _ = fit_bayes_bias_per_aspect(val_probs[tr], val_gold[tr], init_pair=pair_tr, reg_l2=0.002)
        oof_8p[va] = apply_bayes_bias(val_probs[va], b8_tr)

    base_val = evaluate_predictions(val_probs.argmax(-1), val_gold)
    oof_plug_unsup_m = evaluate_predictions(oof_plug_unsup, val_gold)
    oof_plug_gold_m = evaluate_predictions(oof_plug_gold, val_gold)
    oof_2p_m = evaluate_predictions(oof_2p, val_gold)
    oof_8p_m = evaluate_predictions(oof_8p, val_gold)

    val_base_nll = _compute_nll(val_probs, val_gold)
    val_oof_temp_nll = _compute_nll(oof_temp_probs, val_gold)

    # Full-Val parameters (recorded for inspection / locked final application)
    full_T, _ = fit_temperature_1dof(val_probs, val_gold)
    full_p_scaled = _scale_probs_by_temp(val_probs, full_T)
    full_plug_u = fit_bayes_plugin_params(full_p_scaled, gold=None)
    full_plug_g = fit_bayes_plugin_params(full_p_scaled, gold=val_gold)
    full_2p, _ = fit_bayes_bias_2param(val_probs, val_gold)
    full_8p, _ = fit_bayes_bias_per_aspect(val_probs, val_gold, init_pair=full_2p, reg_l2=0.002)

    # Honest CV selection rule: adopt tuned rule ONLY if OOF Val improves >= +0.0020 over uncalibrated!
    best_rule = "none"
    best_oof = base_val["f1_macro_class"]
    best_oof_preds = val_probs.argmax(-1)
    for rname, rm, rpreds in (
        ("plugin_1dof_unsup", oof_plug_unsup_m, oof_plug_unsup),
        ("plugin_1dof_gold", oof_plug_gold_m, oof_plug_gold),
        ("bayes_2param", oof_2p_m, oof_2p),
        ("bayes_8param_reg", oof_8p_m, oof_8p),
    ):
        if rm["f1_macro_class"] > best_oof + 0.0020:
            best_rule = rname
            best_oof = rm["f1_macro_class"]
            best_oof_preds = rpreds

    res = {
        "val_base": base_val,
        "val_base_f1": base_val["f1_macro_class"],
        "val_base_nll": round(val_base_nll, 5),
        "val_oof_temp_nll": round(val_oof_temp_nll, 5),
        "fold_temps_oof": fold_temps,
        "mean_temp_oof": round(float(np.mean(fold_temps)), 4),
        "val_oof_plugin_unsup": oof_plug_unsup_m,
        "val_oof_plugin_unsup_f1": oof_plug_unsup_m["f1_macro_class"],
        "val_oof_plugin_gold": oof_plug_gold_m,
        "val_oof_plugin_gold_f1": oof_plug_gold_m["f1_macro_class"],
        "val_oof_2param": oof_2p_m,
        "val_oof_2param_f1": oof_2p_m["f1_macro_class"],
        "val_oof_8param_f1": oof_8p_m["f1_macro_class"],
        "cv_selected_rule": best_rule,
        "val_oof_cv_selected": evaluate_predictions(best_oof_preds, val_gold),
        "full_val_temp": round(full_T, 4),
        "full_val_plugin_F_star": [round(float(x), 4) for x in full_plug_g["F_star"]],
        "full_val_2param": [round(x, 4) for x in full_2p],
        "full_val_8param": np.round(full_8p[:, 2:], 4).tolist(),
        "val_bootstrap_plugin_gold_vs_base": reviewer_clustered_bootstrap(
            oof_plug_gold, val_probs.argmax(-1), val_gold, val_profiles
        ),
        "val_bootstrap_2param_vs_base": reviewer_clustered_bootstrap(
            oof_2p, val_probs.argmax(-1), val_gold, val_profiles
        ),
    }

    if test_probs is not None and test_gold is not None and test_profiles is not None:
        base_test = evaluate_predictions(test_probs.argmax(-1), test_gold)
        t_scaled = _scale_probs_by_temp(test_probs, full_T)
        test_plug_u_preds = apply_bayes_plugin(t_scaled, full_plug_u)
        test_plug_g_preds = apply_bayes_plugin(t_scaled, full_plug_g)
        test_2p_preds = apply_bayes_bias(test_probs, full_2p)
        test_8p_preds = apply_bayes_bias(test_probs, full_8p)
        rule_map = {
            "none": test_probs.argmax(-1),
            "plugin_1dof_unsup": test_plug_u_preds,
            "plugin_1dof_gold": test_plug_g_preds,
            "bayes_2param": test_2p_preds,
            "bayes_8param_reg": test_8p_preds,
        }
        sel_test_preds = rule_map[best_rule]
        res.update(
            {
                "test_base": base_test,
                "test_plugin_unsup": evaluate_predictions(test_plug_u_preds, test_gold),
                "test_plugin_gold": evaluate_predictions(test_plug_g_preds, test_gold),
                "test_2param": evaluate_predictions(test_2p_preds, test_gold),
                "test_8param": evaluate_predictions(test_8p_preds, test_gold),
                "test_cv_selected": evaluate_predictions(sel_test_preds, test_gold),
                "bootstrap_2param_vs_base": reviewer_clustered_bootstrap(
                    test_2p_preds, test_probs.argmax(-1), test_gold, test_profiles
                ),
            }
        )
    return res


def _rao_kupper_cls_logits(cs_arr, mp_arr, delta):
    """Build exact 1D Rao-Kupper [N, 4, 4] classifier log-probs for tie threshold delta > 0."""
    mp_c = np.clip(mp_arr, 1e-7, 1.0 - 1e-7)
    log_p_act = np.log(1.0 - mp_c)
    log_p_miss = np.log(mp_c)
    a1 = cs_arr + float(delta)
    a2 = cs_arr - float(delta)
    p_r1 = 1.0 / (1.0 + np.exp(-np.clip(a2, -40.0, 40.0)))
    p_r2 = 1.0 / (1.0 + np.exp(np.clip(a1, -40.0, 40.0)))
    p_same = np.clip(1.0 - p_r1 - p_r2, 1e-12, 1.0)
    return np.stack(
        [
            log_p_act + np.log(np.clip(p_r1, 1e-12, 1.0)),
            log_p_act + np.log(np.clip(p_r2, 1e-12, 1.0)),
            log_p_act + np.log(p_same),
            log_p_miss,
        ],
        axis=-1,
    )


def _evaluate_rao_kupper_1d_oof(cs_val, mp_val, orig_cls_val, vrb_val, vg, vprof, cs_test=None, mp_test=None, vrb_test=None, tg=None):
    """Strict 5-Fold Reviewer-Grouped OOF-CV for 1D Rao-Kupper tie-threshold delta on V9.1_Ordinal."""
    folds = _make_reviewer_folds(vprof, n_folds=5)

    def _pred_hard(cs_a, mp_a, d, m_th=0.5):
        return np.where(mp_a > m_th, 3, np.where(cs_a >= d, 0, np.where(cs_a <= -d, 1, 2)))

    def _lsm(x, tau=1.0):
        z = x / float(tau)
        z = z - z.max(axis=-1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))

    oof_cls_preds = np.zeros_like(vg)
    oof_comb_preds = np.zeros_like(vg)
    oof_comb_probs = np.zeros((len(vg), 4, 4), dtype=np.float64)
    fold_deltas = []
    fold_w_verb = []

    delta_grid = np.linspace(0.50, 2.50, 81)
    for fid in range(5):
        tr, va = (folds != fid), (folds == fid)
        best_d, best_f1 = 1.10, -1.0
        for d in delta_grid:
            f1 = evaluate_predictions(_pred_hard(cs_val[tr], mp_val[tr], d), vg[tr])["f1_macro_class"]
            if f1 > best_f1 + 1e-7:
                best_f1, best_d = f1, float(d)
        fold_deltas.append(round(best_d, 4))
        oof_cls_preds[va] = _pred_hard(cs_val[va], mp_val[va], best_d)

        # Also tune 1-DOF verbalizer mixing weight w_v on training fold with repaired 1D Rao-Kupper logits
        rk_tr = _rao_kupper_cls_logits(cs_val[tr], mp_val[tr], best_d)
        rk_va = _rao_kupper_cls_logits(cs_val[va], mp_val[va], best_d)
        vrb_tr_lsm = _lsm(vrb_val[tr], 1.0)
        vrb_va_lsm = _lsm(vrb_val[va], 1.0)
        best_w, best_cf1 = 0.0, -1.0
        for w_v in np.linspace(0.0, 1.5, 16):
            cf1 = evaluate_predictions((rk_tr + w_v * vrb_tr_lsm).argmax(-1), vg[tr])["f1_macro_class"]
            if cf1 > best_cf1 + 1e-7:
                best_cf1, best_w = cf1, float(w_v)
        fold_w_verb.append(round(best_w, 3))
        comb_va = rk_va + best_w * vrb_va_lsm
        oof_comb_preds[va] = comb_va.argmax(-1)
        comb_va_norm = comb_va - comb_va.max(axis=-1, keepdims=True)
        p_va = np.exp(comb_va_norm)
        oof_comb_probs[va] = p_va / p_va.sum(axis=-1, keepdims=True)

    # Full-Val fit for reference
    best_d_full, best_f1_full = 1.10, -1.0
    for d in delta_grid:
        f1 = evaluate_predictions(_pred_hard(cs_val, mp_val, d), vg)["f1_macro_class"]
        if f1 > best_f1_full + 1e-7:
            best_f1_full, best_d_full = f1, float(d)

    orig_cls_m = evaluate_predictions(orig_cls_val.argmax(-1), vg)
    oof_cls_m = evaluate_predictions(oof_cls_preds, vg)
    oof_comb_m = evaluate_predictions(oof_comb_preds, vg)
    insample_cls_m = evaluate_predictions(_pred_hard(cs_val, mp_val, best_d_full), vg)

    out = {
        "cls_orig_val": orig_cls_m,
        "cls_orig_val_f1": orig_cls_m["f1_macro_class"],
        "cls_orig_same_f1": orig_cls_m["per_class"]["SAME"],
        "cls_rk_oof_val": oof_cls_m,
        "cls_rk_oof_val_f1": oof_cls_m["f1_macro_class"],
        "cls_rk_oof_same_f1": oof_cls_m["per_class"]["SAME"],
        "comb_rk_oof_val": oof_comb_m,
        "comb_rk_oof_val_f1": oof_comb_m["f1_macro_class"],
        "fold_deltas_oof": fold_deltas,
        "mean_delta_oof": round(float(np.mean(fold_deltas)), 4),
        "fold_w_verb_oof": fold_w_verb,
        "delta_full_val": round(best_d_full, 4),
        "cls_rk_insample_val_f1": insample_cls_m["f1_macro_class"],
        "val_bootstrap_cls_rk_oof_vs_orig": reviewer_clustered_bootstrap(
            oof_cls_preds, orig_cls_val.argmax(-1), vg, vprof
        ),
        "_oof_repaired_probs": oof_comb_probs,
    }
    if cs_test is not None and mp_test is not None and tg is not None:
        tp_cls = _pred_hard(cs_test, mp_test, float(np.mean(fold_deltas)))
        out["test_cls_rk"] = evaluate_predictions(tp_cls, tg)
        if vrb_test is not None:
            rk_t = _rao_kupper_cls_logits(cs_test, mp_test, float(np.mean(fold_deltas)))
            comb_t = rk_t + float(np.mean(fold_w_verb)) * _lsm(vrb_test, 1.0)
            out["test_comb_rk"] = evaluate_predictions(comb_t.argmax(-1), tg)
    return out


def run_exp2_bayes_and_trackb_repair(cache_map):
    """Exp #2: 5-Fold Reviewer-Grouped OOF-CV for 1-DOF Temp+Bayes Plug-in, 2-Param Bayes,
    1D Rao-Kupper Threshold Repair (V9.1), and Track B Branch Scale Repair (V8.1/V9).
    """
    out = {}
    for mkey, paths in cache_map.items():
        vf, vg, vprof, vext_f = load_cached_probs(paths["val_fwd"])
        vs, _, _, vext_s = load_cached_probs(paths["val_swp"])
        has_test = "test_fwd" in paths and "test_swp" in paths
        if has_test:
            tf, tg, tprof, text_f = load_cached_probs(paths["test_fwd"])
            ts, _, _, text_s = load_cached_probs(paths["test_swp"])
        else:
            tf = tg = tprof = text_f = text_s = None

        # Canonical Symmetric TTA uses geometric (logit/log-prob average) per Section 1.3 & 6.3
        v_tta = combine_tta(vf, vs, "geo")
        t_tta = combine_tta(tf, ts, "geo") if has_test else None
        rec = {
            "fwd": evaluate_bayes_f1_with_val_cv(vf, vg, vprof, tf, tg, tprof),
            "tta": evaluate_bayes_f1_with_val_cv(v_tta, vg, vprof, t_tta, tg, tprof),
        }

        # Track B branch-scale calibration via strict 5-Fold Reviewer-Grouped OOF-CV on Val
        if "classifier_logits" in vext_f and "verbalizer_logits" in vext_f:
            def _lsm(x, tau):
                z = x / float(tau)
                z = z - z.max(axis=-1, keepdims=True)
                return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))

            vc = 0.5 * (vext_f["classifier_logits"] + vext_s["classifier_logits"])
            vv = 0.5 * (vext_f["verbalizer_logits"] + vext_s["verbalizer_logits"])
            folds = _make_reviewer_folds(vprof, n_folds=5)

            oof_br_preds = np.zeros_like(vg)
            oof_br_probs = np.zeros_like(vf)
            fold_cfgs = []
            for fid in range(5):
                tr, va = (folds != fid), (folds == fid)
                best_f = (-1.0, 1.0, 1.0, 1.0)
                for tc_val in (0.5, 1.0, 2.0, 4.0):
                    lc_tr = _lsm(vc[tr], tc_val)
                    for tv_val in (0.25, 0.5, 1.0, 2.0):
                        lv_tr = _lsm(vv[tr], tv_val)
                        for w_v in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0):
                            f1_tr = evaluate_predictions((lc_tr + w_v * lv_tr).argmax(-1), vg[tr])["f1_macro_class"]
                            if f1_tr > best_f[0] + 1e-7:
                                best_f = (f1_tr, tc_val, tv_val, w_v)
                _, tc_o, tv_o, wv_o = best_f
                fold_cfgs.append((tc_o, tv_o, wv_o))
                comb_va = _lsm(vc[va], tc_o) + wv_o * _lsm(vv[va], tv_o)
                oof_br_preds[va] = comb_va.argmax(-1)
                c_norm = comb_va - comb_va.max(axis=-1, keepdims=True)
                p_va = np.exp(c_norm)
                oof_br_probs[va] = p_va / p_va.sum(axis=-1, keepdims=True)

            # Full-Val reference fit
            best_cfg = (-1.0, 1.0, 1.0, 1.0)
            for tc_val in (0.5, 1.0, 2.0, 4.0):
                lc_v = _lsm(vc, tc_val)
                for tv_val in (0.25, 0.5, 1.0, 2.0):
                    lv_v = _lsm(vv, tv_val)
                    for w_v in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0):
                        f1_v = evaluate_predictions((lc_v + w_v * lv_v).argmax(-1), vg)["f1_macro_class"]
                        if f1_v > best_cfg[0] + 1e-7:
                            best_cfg = (f1_v, tc_val, tv_val, w_v)
            _, tc_val, tv_val, w_v = best_cfg
            oof_br_m = evaluate_predictions(oof_br_preds, vg)
            br_info = {
                "tau_cls": tc_val,
                "tau_verb": tv_val,
                "w_verb": w_v,
                "val_oof": oof_br_m,
                "val_oof_f1": oof_br_m["f1_macro_class"],
                "val_insample_f1": round(best_cfg[0], 6),
                "val_bootstrap_oof_vs_tta_base": reviewer_clustered_bootstrap(
                    oof_br_preds, v_tta.argmax(-1), vg, vprof
                ),
            }
            if has_test:
                tc = 0.5 * (text_f["classifier_logits"] + text_s["classifier_logits"])
                tv = 0.5 * (text_f["verbalizer_logits"] + text_s["verbalizer_logits"])
                comb_t = _lsm(tc, tc_val) + w_v * _lsm(tv, tv_val)
                br_info["test"] = evaluate_predictions(comb_t.argmax(-1), tg)
            rec["branch_norm_repair_tta"] = br_info

        # 1D Rao-Kupper OOF threshold repair for V9.1_Ordinal (Fwd & Sym TTA)
        if "coral_score" in vext_f and "ordinal_missing_prob" in vext_f:
            rk_fwd = _evaluate_rao_kupper_1d_oof(
                vext_f["coral_score"],
                vext_f["ordinal_missing_prob"],
                vext_f["classifier_logits"],
                vext_f["verbalizer_logits"],
                vg,
                vprof,
                cs_test=text_f["coral_score"] if has_test else None,
                mp_test=text_f["ordinal_missing_prob"] if has_test else None,
                vrb_test=text_f["verbalizer_logits"] if has_test else None,
                tg=tg,
            )
            vs_c = 0.5 * (vext_f["coral_score"] + vext_s["coral_score"])
            vm_c = 0.5 * (vext_f["ordinal_missing_prob"] + vext_s["ordinal_missing_prob"])
            vc_l = 0.5 * (vext_f["classifier_logits"] + vext_s["classifier_logits"])
            vv_l = 0.5 * (vext_f["verbalizer_logits"] + vext_s["verbalizer_logits"])
            rk_tta = _evaluate_rao_kupper_1d_oof(
                vs_c,
                vm_c,
                vc_l,
                vv_l,
                vg,
                vprof,
                cs_test=0.5 * (text_f["coral_score"] + text_s["coral_score"]) if has_test else None,
                mp_test=0.5 * (text_f["ordinal_missing_prob"] + text_s["ordinal_missing_prob"]) if has_test else None,
                vrb_test=0.5 * (text_f["verbalizer_logits"] + text_s["verbalizer_logits"]) if has_test else None,
                tg=tg,
            )
            # Strip internal numpy cache before JSON serialization
            rk_fwd.pop("_oof_repaired_probs", None)
            rk_tta.pop("_oof_repaired_probs", None)
            rec["rao_kupper_1d_oof_fwd"] = rk_fwd
            rec["rao_kupper_1d_oof_tta"] = rk_tta
        out[mkey] = rec
    return out


def run_exp3_ensembles(cache_map):
    """Exp #3: Track A + Track B Probability Ensembles (Fwd, Sym TTA-Lin, Sym TTA-Geo, OOF Bayes F1).

    Strictly Val-anchored: selects best single reference model on Validation and
    computes 42-reviewer paired bootstrap on Validation (evaluates Test only if present).
    """
    avail = set(cache_map.keys())
    presets = {
        "Ens_Top3_Diverse": [m for m in ("v31_rat", "v33_4ch", "v91_ord") if m in avail],
        "Ens_Top4_Diverse": [m for m in ("v31_rat", "v31_lf", "v33_4ch", "v91_ord") if m in avail],
        "Ens_TrackA_Only": [m for m in ("v31_lf", "v31_rat", "v33_4ch", "v34_rag2") if m in avail],
        "Ens_TrackB_Only": [m for m in ("v9_b2", "v81_a1", "v91_ord", "v8_a1") if m in avail],
        "Ens_All_Core": [m for m in ("v31_lf", "v31_rat", "v33_4ch", "v33_ord", "v31_ord", "v34_rag2", "v9_b2", "v91_ord", "v81_a1") if m in avail],
        "Ens_All_10": [m for m in MODEL_REGISTRY if m in avail],
    }

    loaded = {}
    vg = tg = vprof = tprof = None
    has_test = all("test_fwd" in paths and "test_swp" in paths for paths in cache_map.values())
    for mkey, paths in cache_map.items():
        vf, g1, p1, vext_f = load_cached_probs(paths["val_fwd"])
        vs, _, _, vext_s = load_cached_probs(paths["val_swp"])
        if vg is None:
            vg, vprof = g1, p1
        entry = {
            "vf": vf,
            "v_tta_lin": combine_tta(vf, vs, "linear"),
            "v_tta_geo": combine_tta(vf, vs, "geo"),
        }
        if has_test:
            tf, g2, p2, text_f = load_cached_probs(paths["test_fwd"])
            ts, _, _, text_s = load_cached_probs(paths["test_swp"])
            if tg is None:
                tg, tprof = g2, p2
            entry["tf"] = tf
            entry["t_tta_lin"] = combine_tta(tf, ts, "linear")
            entry["t_tta_geo"] = combine_tta(tf, ts, "geo")
        else:
            text_f = text_s = None
        loaded[mkey] = entry

        # Register 5-Fold OOF 1D Rao-Kupper repaired V9.1_Ordinal as virtual member `v91_ord_rk`
        if mkey == "v91_ord" and "coral_score" in vext_f and "ordinal_missing_prob" in vext_f:
            rk_f = _evaluate_rao_kupper_1d_oof(
                vext_f["coral_score"], vext_f["ordinal_missing_prob"],
                vext_f["classifier_logits"], vext_f["verbalizer_logits"], vg, vprof
            )
            rk_t = _evaluate_rao_kupper_1d_oof(
                0.5 * (vext_f["coral_score"] + vext_s["coral_score"]),
                0.5 * (vext_f["ordinal_missing_prob"] + vext_s["ordinal_missing_prob"]),
                0.5 * (vext_f["classifier_logits"] + vext_s["classifier_logits"]),
                0.5 * (vext_f["verbalizer_logits"] + vext_s["verbalizer_logits"]),
                vg, vprof,
            )
            rk_entry = {
                "vf": rk_f["_oof_repaired_probs"],
                "v_tta_lin": rk_t["_oof_repaired_probs"],
                "v_tta_geo": rk_t["_oof_repaired_probs"],
            }
            if has_test:
                rk_entry["tf"] = entry["tf"]
                rk_entry["t_tta_lin"] = entry["t_tta_lin"]
                rk_entry["t_tta_geo"] = entry["t_tta_geo"]
            loaded["v91_ord_rk"] = rk_entry

    if "v91_ord_rk" in loaded:
        presets["Ens_All_Core_RK_Repaired"] = [
            ("v91_ord_rk" if m == "v91_ord" else m) for m in presets["Ens_All_Core"]
        ]

    # Reference best single model selected strictly on Validation!
    best_single_key = max(
        avail, key=lambda k: evaluate_predictions(loaded[k]["vf"].argmax(-1), vg)["f1_macro_class"]
    )
    best_single_val_fwd_preds = loaded[best_single_key]["vf"].argmax(-1)
    best_single_val_tta_preds = loaded[best_single_key]["v_tta_geo"].argmax(-1)
    best_single_test_preds = loaded[best_single_key]["tf"].argmax(-1) if has_test else None

    results = {
        "best_single_ref": best_single_key,
        "best_single_val_fwd_f1": evaluate_predictions(best_single_val_fwd_preds, vg)["f1_macro_class"],
        "best_single_val_tta_geo_f1": evaluate_predictions(best_single_val_tta_preds, vg)["f1_macro_class"],
    }
    folds = _make_reviewer_folds(vprof, n_folds=5)

    for ename, members in presets.items():
        if len(members) < 2:
            continue
        # 1. Hard Majority Vote (Fwd on Val)
        votes_v = np.zeros((len(vg), 4, 4), dtype=np.int64)
        for idx, m in enumerate(members):
            pm = loaded[m]["vf"].argmax(-1)
            for c in range(4):
                votes_v[:, :, c] += (pm == c).astype(np.int64) * (1000 + len(members) - idx)
        hard_v_preds = votes_v.argmax(-1)

        # 2. Equal-weight Soft Prob Avg & Logit/Geo Avg (Fwd, TTA-Lin, TTA-Geo)
        v_fwd_avg = np.mean([loaded[m]["vf"] for m in members], axis=0)
        v_tta_lin_avg = np.mean([loaded[m]["v_tta_lin"] for m in members], axis=0)
        v_tta_geo_avg = np.mean([np.log(np.clip(loaded[m]["v_tta_geo"], 1e-12, 1.0)) for m in members], axis=0)
        v_tta_geo_avg = np.exp(v_tta_geo_avg - v_tta_geo_avg.max(-1, keepdims=True))
        v_tta_geo_avg /= v_tta_geo_avg.sum(-1, keepdims=True)

        t_tta_geo_avg = None
        if has_test:
            t_tta_geo_avg = np.mean([np.log(np.clip(loaded[m]["t_tta_geo"], 1e-12, 1.0)) for m in members], axis=0)
            t_tta_geo_avg = np.exp(t_tta_geo_avg - t_tta_geo_avg.max(-1, keepdims=True))
            t_tta_geo_avg /= t_tta_geo_avg.sum(-1, keepdims=True)

        # 3. 5-Fold Val OOF-CV Bayes Plug-in & 2-Param on Sym TTA-Geo Ensemble
        bayes_res = evaluate_bayes_f1_with_val_cv(
            v_tta_geo_avg, vg, vprof, t_tta_geo_avg if has_test else None, tg, tprof
        )

        # 4. 5-Fold Reviewer-Grouped OOF-CV Track A vs Track B weight alpha in [0, 1]
        track_a_m = [m for m in members if MODEL_REGISTRY.get(m, {"track": "B"})["track"] == "A"]
        track_b_m = [m for m in members if MODEL_REGISTRY.get(m, {"track": "B"})["track"] == "B"]
        ab_sweep = None
        if track_a_m and track_b_m:
            va_p = np.mean([loaded[m]["v_tta_geo"] for m in track_a_m], axis=0)
            vb_p = np.mean([loaded[m]["v_tta_geo"] for m in track_b_m], axis=0)
            oof_ab_preds = np.zeros_like(vg)
            fold_alphas = []
            for fid in range(5):
                tr, va = (folds != fid), (folds == fid)
                best_a_tr = (-1.0, 0.5)
                for alpha in np.linspace(0.0, 1.0, 21):
                    vp_tr = alpha * va_p[tr] + (1.0 - alpha) * vb_p[tr]
                    vf1_tr = evaluate_predictions(vp_tr.argmax(-1), vg[tr])["f1_macro_class"]
                    if vf1_tr > best_a_tr[0] + 1e-7:
                        best_a_tr = (vf1_tr, float(alpha))
                fold_alphas.append(round(best_a_tr[1], 2))
                oof_ab_preds[va] = (best_a_tr[1] * va_p[va] + (1.0 - best_a_tr[1]) * vb_p[va]).argmax(-1)

            best_a_full = (-1.0, 0.5)
            for alpha in np.linspace(0.0, 1.0, 21):
                vp = alpha * va_p + (1.0 - alpha) * vb_p
                vf1 = evaluate_predictions(vp.argmax(-1), vg)["f1_macro_class"]
                if vf1 > best_a_full[0] + 1e-7:
                    best_a_full = (vf1, float(alpha))

            oof_ab_m = evaluate_predictions(oof_ab_preds, vg)
            ab_sweep = {
                "fold_alphas_oof": fold_alphas,
                "mean_alpha_trackA_oof": round(float(np.mean(fold_alphas)), 3),
                "alpha_trackA_val_insample": round(best_a_full[1], 2),
                "val_oof": oof_ab_m,
                "val_oof_f1": oof_ab_m["f1_macro_class"],
                "val_insample_f1": round(best_a_full[0], 6),
                "val_bootstrap_oof_vs_best_single": reviewer_clustered_bootstrap(
                    oof_ab_preds, best_single_val_fwd_preds, vg, vprof
                ),
            }
            if has_test:
                ta_p = np.mean([loaded[m]["t_tta_geo"] for m in track_a_m], axis=0)
                tb_p = np.mean([loaded[m]["t_tta_geo"] for m in track_b_m], axis=0)
                a_use = float(np.mean(fold_alphas))
                tp = a_use * ta_p + (1.0 - a_use) * tb_p
                ab_sweep["test"] = evaluate_predictions(tp.argmax(-1), tg)

        val_hard_m = evaluate_predictions(hard_v_preds, vg)
        val_soft_fwd_m = evaluate_predictions(v_fwd_avg.argmax(-1), vg)
        val_soft_lin_m = evaluate_predictions(v_tta_lin_avg.argmax(-1), vg)
        val_geo_tta_m = evaluate_predictions(v_tta_geo_avg.argmax(-1), vg)

        rec = {
            "members": members,
            "val_hard_vote_fwd": val_hard_m,
            "val_soft_fwd": val_soft_fwd_m,
            "val_soft_tta_lin": val_soft_lin_m,
            "val_geo_tta": val_geo_tta_m,
            "val_hard_vote_fwd_f1": val_hard_m["f1_macro_class"],
            "val_soft_fwd_f1": val_soft_fwd_m["f1_macro_class"],
            "val_soft_tta_f1": val_soft_lin_m["f1_macro_class"],
            "val_geo_tta_f1": val_geo_tta_m["f1_macro_class"],
            "bayes_on_soft_tta": bayes_res,
            "trackA_vs_trackB_weighted_tta": ab_sweep,
            "val_bootstrap_geo_tta_vs_best_single_fwd": reviewer_clustered_bootstrap(
                v_tta_geo_avg.argmax(-1), best_single_val_fwd_preds, vg, vprof
            ),
            "val_bootstrap_geo_tta_vs_best_single_tta": reviewer_clustered_bootstrap(
                v_tta_geo_avg.argmax(-1), best_single_val_tta_preds, vg, vprof
            ),
        }
        if has_test:
            votes_t = np.zeros((len(tg), 4, 4), dtype=np.int64)
            for idx, m in enumerate(members):
                pm = loaded[m]["tf"].argmax(-1)
                for c in range(4):
                    votes_t[:, :, c] += (pm == c).astype(np.int64) * (1000 + len(members) - idx)
            hard_t_preds = votes_t.argmax(-1)
            t_fwd_avg = np.mean([loaded[m]["tf"] for m in members], axis=0)
            t_tta_lin_avg = np.mean([loaded[m]["t_tta_lin"] for m in members], axis=0)
            rec.update(
                {
                    "test_hard_vote_fwd": evaluate_predictions(hard_t_preds, tg),
                    "test_soft_fwd": evaluate_predictions(t_fwd_avg.argmax(-1), tg),
                    "test_soft_tta": evaluate_predictions(t_tta_lin_avg.argmax(-1), tg),
                    "test_geo_tta": evaluate_predictions(t_tta_geo_avg.argmax(-1), tg),
                    "bootstrap_soft_tta_vs_best_single": reviewer_clustered_bootstrap(
                        t_tta_geo_avg.argmax(-1), best_single_test_preds, tg, tprof
                    ),
                }
            )
        results[ename] = rec
    return results


def compute_v34_demo_similarities(splits, rag_v34_path, retriever_model="BAAI/bge-base-en-v1.5", eval_test=False):
    """Compute BGE cosine similarity for each V3.4 query's top-2 demos (for Exp #4 gating)."""
    import torch
    from torch.nn import functional as F
    from transformers import AutoModel, AutoTokenizer

    payload = json.loads(Path(rag_v34_path).read_text())
    train_rows = splits["train"]
    active_splits = ("train", "val", "test") if eval_test else ("train", "val")
    unique_texts = []
    t2i = {}
    for s in active_splits:
        for r in splits[s]:
            for fld in ("reviewText_1", "reviewText_2"):
                t = str(r[fld])
                if t not in t2i:
                    t2i[t] = len(unique_texts)
                    unique_texts.append(t)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(retriever_model, use_fast=True)
    enc_m = AutoModel.from_pretrained(retriever_model).to(device).eval()
    embs = []
    with torch.inference_mode():
        for st in range(0, len(unique_texts), 64):
            batch = tok(unique_texts[st : st + 64], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            out = enc_m(**batch)
            embs.append(F.normalize(out.last_hidden_state[:, 0].float(), p=2, dim=-1).cpu().numpy())
    del enc_m
    if device.type == "cuda":
        torch.cuda.empty_cache()
    E = np.concatenate(embs, axis=0)

    sims = {}
    eval_splits = ("val", "test") if eval_test else ("val",)
    for split in eval_splits:
        split_sims = []
        for r in splits[split]:
            k = rag_key(r["reviewText_1"], r["reviewText_2"])
            q1, q2 = E[t2i[str(r["reviewText_1"])]], E[t2i[str(r["reviewText_2"])]]
            demo_scores = []
            for did in payload["index"][k][:2]:
                dr = train_rows[did]
                d1, d2 = E[t2i[str(dr["reviewText_1"])]], E[t2i[str(dr["reviewText_2"])]]
                s_dir = min(float(q1 @ d1), float(q2 @ d2))
                s_crs = min(float(q1 @ d2), float(q2 @ d1))
                demo_scores.append(max(s_dir, s_crs))
            split_sims.append(demo_scores)
        sims[split] = np.array(split_sims, dtype=np.float64)  # [N, 2]
    return sims


def run_exp4_rait_v34(rait_paths, demo_sims):
    """Exp #4: On-Demand RA-IT (0-shot vs 1-shot vs 2-shot + 5-Fold Val OOF-CV similarity gate)."""
    v_probs, t_probs = {}, {}
    vg = tg = vprof = tprof = None
    has_test = all(f"k{k}_test_fwd" in rait_paths and f"k{k}_test_swp" in rait_paths for k in (0, 1, 2))
    for k in (0, 1, 2):
        vf, g1, p1, _ = load_cached_probs(rait_paths[f"k{k}_val_fwd"])
        vs, _, _, _ = load_cached_probs(rait_paths[f"k{k}_val_swp"])
        if vg is None:
            vg, vprof = g1, p1
        v_probs[k] = {"fwd": vf, "tta": combine_tta(vf, vs, "geo")}
        if has_test:
            tf, g2, p2, _ = load_cached_probs(rait_paths[f"k{k}_test_fwd"])
            ts, _, _, _ = load_cached_probs(rait_paths[f"k{k}_test_swp"])
            if tg is None:
                tg, tprof = g2, p2
            t_probs[k] = {"fwd": tf, "tta": combine_tta(tf, ts, "geo")}

    out = {}
    for k in (0, 1, 2):
        vf_m = evaluate_predictions(v_probs[k]["fwd"].argmax(-1), vg)
        vt_m = evaluate_predictions(v_probs[k]["tta"].argmax(-1), vg)
        rec = {
            "val_fwd": vf_m,
            "val_tta": vt_m,
            "val_fwd_f1": vf_m["f1_macro_class"],
            "val_tta_f1": vt_m["f1_macro_class"],
        }
        if has_test:
            rec["test_fwd"] = evaluate_predictions(t_probs[k]["fwd"].argmax(-1), tg)
            rec["test_tta"] = evaluate_predictions(t_probs[k]["tta"].argmax(-1), tg)
        out[f"{k}_shot"] = rec

    # Similarity-gated RA-IT evaluated via strict 5-Fold Reviewer-Grouped OOF-CV on Val
    if demo_sims is not None and "val" in demo_sims:
        vs1, vs2 = demo_sims["val"][:, 0], demo_sims["val"][:, 1]
        grid = np.quantile(np.concatenate([vs1, vs2]), np.linspace(0.05, 0.95, 19))
        folds = _make_reviewer_folds(vprof, n_folds=5)
        for mode in ("fwd", "tta"):
            oof_preds = np.zeros_like(vg)
            oof_shots = np.zeros(len(vg), dtype=np.int64)
            fold_taus = []
            for fid in range(5):
                tr, va = (folds != fid), (folds == fid)
                best_tr = (-1.0, float(grid[0]))
                for tau in grid:
                    vp_tr = np.where(
                        (vs1[tr] < tau)[:, None, None],
                        v_probs[0][mode][tr],
                        np.where((vs2[tr] < tau)[:, None, None], v_probs[1][mode][tr], v_probs[2][mode][tr]),
                    )
                    f1_tr = evaluate_predictions(vp_tr.argmax(-1), vg[tr])["f1_macro_class"]
                    if f1_tr > best_tr[0] + 1e-7:
                        best_tr = (f1_tr, float(tau))
                tau_f = best_tr[1]
                fold_taus.append(round(tau_f, 5))
                vp_va = np.where(
                    (vs1[va] < tau_f)[:, None, None],
                    v_probs[0][mode][va],
                    np.where((vs2[va] < tau_f)[:, None, None], v_probs[1][mode][va], v_probs[2][mode][va]),
                )
                oof_preds[va] = vp_va.argmax(-1)
                oof_shots[va] = np.where(vs1[va] < tau_f, 0, np.where(vs2[va] < tau_f, 1, 2))

            best_full = (-1.0, float(grid[0]))
            for tau in grid:
                vp = np.where(
                    (vs1 < tau)[:, None, None],
                    v_probs[0][mode],
                    np.where((vs2 < tau)[:, None, None], v_probs[1][mode], v_probs[2][mode]),
                )
                f1 = evaluate_predictions(vp.argmax(-1), vg)["f1_macro_class"]
                if f1 > best_full[0] + 1e-7:
                    best_full = (f1, float(tau))

            oof_m = evaluate_predictions(oof_preds, vg)
            g_rec = {
                "fold_taus_oof": fold_taus,
                "tau_sim_val_opt": round(best_full[1], 5),
                "val_oof": oof_m,
                "val_oof_f1": oof_m["f1_macro_class"],
                "val_insample_f1": round(best_full[0], 6),
                "val_shot_distribution": {str(s): int((oof_shots == s).sum()) for s in (0, 1, 2)},
                "val_avg_shots": round(float(oof_shots.mean()), 3),
                "val_bootstrap_oof_vs_2shot": reviewer_clustered_bootstrap(
                    oof_preds, v_probs[2][mode].argmax(-1), vg, vprof
                ),
            }
            if has_test and "test" in demo_sims:
                ts1, ts2 = demo_sims["test"][:, 0], demo_sims["test"][:, 1]
                tau_t = float(np.mean(fold_taus))
                tp = np.where(
                    (ts1 < tau_t)[:, None, None],
                    t_probs[0][mode],
                    np.where((ts2 < tau_t)[:, None, None], t_probs[1][mode], t_probs[2][mode]),
                )
                shots_used = np.where(ts1 < tau_t, 0, np.where(ts2 < tau_t, 1, 2))
                g_rec.update(
                    {
                        "test_shot_distribution": {str(s): int((shots_used == s).sum()) for s in (0, 1, 2)},
                        "test_avg_shots": round(float(shots_used.mean()), 3),
                        "test": evaluate_predictions(tp.argmax(-1), tg),
                        "bootstrap_vs_2shot": reviewer_clustered_bootstrap(
                            tp.argmax(-1), t_probs[2][mode].argmax(-1), tg, tprof
                        ),
                    }
                )
            out[f"sim_gated_{mode}"] = g_rec
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-spec", required=True)
    args = parser.parse_args()
    run_worker_from_spec(args.worker_spec)
