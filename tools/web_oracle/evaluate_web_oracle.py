#!/usr/bin/env python3
"""Parse, validate, optionally symmetrically merge, and evaluate manual Web LLM outputs
(ChatGPT Web / Gemini Web) on the 420 SUDO Validation pairs.

Uses the exact official SUDO evaluator (parse_labels, prf, score_predictions).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ASPECTS = ["appearance", "aroma", "palate", "taste"]
CLASSES = [1, -1, 0]
NUM_TO_SEM = {1: "R1", -1: "R2", 0: "SAME", None: "MISSING"}
SEM_TO_NUM = {"R1": 1, "R2": -1, "SAME": 0, "MISSING": None}
VALID_SEM_LABELS = set(SEM_TO_NUM.keys())

SEM_RE = r"(R1|R2|SAME|MISSING)"
LABEL_PATTERN = re.compile(
    r"(appearance|aroma|palate|taste)\s*(?:=|:|\s)\s*" + SEM_RE + r"(?=\s|$)",
    re.I,
)

# Line matcher for Web LLM outputs:
# Accepts e.g. "ID=12 | appearance=R1 aroma=SAME palate=MISSING taste=R2"
# Also tolerates optional list bullets, backticks, ":" or "|" separator, and case differences.
ID_LINE_START_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:`+)?\s*ID\s*[:=]\s*(\d+)\b(.*)$",
    re.I,
)
ASPECT_PAIR_LOOSE_RE = re.compile(
    r"\b(appearance|aroma|palate|taste)\s*[:=]\s*([A-Za-z0-9_+-]+)\b",
    re.I,
)
COUNT_LINE_RE = re.compile(r"^\s*(?:`+)?\s*COUNT\s*[:=]\s*\d+\s*(?:`+)?\s*$", re.I)


# ---------------------------------------------------------------------------
# Exact official SUDO evaluator (matches clean_label_first_worker.py 100%)
# ---------------------------------------------------------------------------
def render_label(value: int | None) -> str:
    return NUM_TO_SEM[value]


def parse_labels(text: str) -> dict[str, Any]:
    first = (
        str(text).split("<WHY>", 1)[0].splitlines()[0].strip()
        if str(text).strip()
        else ""
    )
    pairs = LABEL_PATTERN.findall(first)
    if len(pairs) != 4 or [a.lower() for a, _ in pairs] != ASPECTS:
        return {a: "INVALID" for a in ASPECTS}
    return {a.lower(): SEM_TO_NUM[value.upper()] for a, value in pairs}


def prf(true: list[int | None], pred: list[Any]) -> dict[str, Any]:
    """Exact SUDO PRF: 3 classes 1/-1/0; MISSING (None) is no-label state."""
    assert len(true) == len(pred), "Gold/prediction length mismatch."
    tp: dict[int, int] = defaultdict(int)
    fp: dict[int, int] = defaultdict(int)
    fn: dict[int, int] = defaultdict(int)
    excluded_missing_matches = 0
    gold_missing_predicted_class = 0
    raw_correct = 0
    invalid_label_count = sum(p not in CLASSES and p is not None for p in pred)

    for y, raw_p in zip(true, pred):
        if raw_p == y:
            raw_correct += 1
        p = raw_p if raw_p in CLASSES or raw_p is None else None
        if y is None and p is None:
            excluded_missing_matches += 1
            continue
        if y == p:
            tp[y] += 1
        elif y in CLASSES and p is None:
            fn[y] += 1
        elif y is None and p in CLASSES:
            fp[p] += 1
            gold_missing_predicted_class += 1
        elif y in CLASSES and p in CLASSES:
            fn[y] += 1
            fp[p] += 1

    T = sum(tp[c] for c in CLASSES)
    F = sum(fp[c] for c in CLASSES)
    N = sum(fn[c] for c in CLASSES)
    p_micro = T / (T + F) if T + F else 0.0
    r_micro = T / (T + N) if T + N else 0.0
    f_micro = 2 * p_micro * r_micro / (p_micro + r_micro) if p_micro + r_micro else 0.0

    by_class = []
    total_items = len(true)
    for cls in CLASSES:
        p = tp[cls] / (tp[cls] + fp[cls]) if tp[cls] + fp[cls] else 0.0
        r = tp[cls] / (tp[cls] + fn[cls]) if tp[cls] + fn[cls] else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        tn = total_items - tp[cls] - fp[cls] - fn[cls]
        by_class.append(
            {
                "label": render_label(cls),
                "support": tp[cls] + fn[cls],
                "tp": tp[cls],
                "fp": fp[cls],
                "fn": fn[cls],
                "tn": tn,
                "accuracy_ovr": (tp[cls] + tn) / total_items if total_items else 0.0,
                "precision": p,
                "recall": r,
                "f1": f,
            }
        )

    gold_support = sum(m["support"] for m in by_class)
    mean = lambda vals: float(sum(vals) / len(vals)) if vals else 0.0

    result: dict[str, Any] = {
        "accuracy": T / gold_support if gold_support else 0.0,
        "accuracy_including_missing": raw_correct / total_items if total_items else 0.0,
        "correct_count": T,
        "raw_correct_count": raw_correct,
        "support": gold_support,
        "total_label_count": total_items,
        "gold_non_missing_count": gold_support,
        "excluded_missing_match_count": excluded_missing_matches,
        "gold_missing_predicted_class_count": gold_missing_predicted_class,
        "true_positive_count": T,
        "false_positive_count": F,
        "false_negative_count": N,
        "invalid_label_count": invalid_label_count,
        "precision_micro": p_micro,
        "recall_micro": r_micro,
        "f1_micro": f_micro,
        "precision_macro_class": mean([m["precision"] for m in by_class]),
        "recall_macro_class": mean([m["recall"] for m in by_class]),
        "f1_macro_class": mean([m["f1"] for m in by_class]),
        "per_class": by_class,
    }
    for key in ["precision", "recall", "f1"]:
        result[f"{key}_weighted"] = (
            sum(m[key] * m["support"] for m in by_class) / gold_support
            if gold_support
            else 0.0
        )
    return result


def score_predictions(rows: list[dict[str, Any]], predictions: list[str]) -> dict[str, Any]:
    assert len(rows) == len(predictions)
    gold = [parse_labels(r["gold"]) for r in rows]
    pred = [parse_labels(p) for p in predictions]
    assert all(all(v != "INVALID" for v in g.values()) for g in gold)
    overall = prf(
        [g[a] for g in gold for a in ASPECTS],
        [p[a] for p in pred for a in ASPECTS],
    )
    by_aspect = {
        a: prf([g[a] for g in gold], [p[a] for p in pred]) for a in ASPECTS
    }
    for metric in ["precision", "recall", "f1"]:
        vals = [m[f"{metric}_macro_class"] for m in by_aspect.values()]
        overall[f"{metric}_macro_aspect"] = float(sum(vals) / len(vals)) if vals else 0.0
    overall["per_aspect"] = by_aspect
    overall["pair_count"] = len(rows)
    overall["pair_exact_match_accuracy"] = (
        sum(g == p for g, p in zip(gold, pred)) / len(rows) if rows else 0.0
    )
    overall["invalid_count"] = sum(
        any(v == "INVALID" for v in p.values()) for p in pred
    )
    return overall


# ---------------------------------------------------------------------------
# Fault-tolerant Web LLM output parser
# ---------------------------------------------------------------------------
def format_canonical_line(labels: dict[str, str]) -> str:
    return " ".join(f"{a}={labels[a]}" for a in ASPECTS)


def parse_output_directory(
    out_dir: Path,
    valid_ids: set[int],
) -> dict[str, Any]:
    """Scan all .txt/.md files in out_dir and extract ID -> canonical label dict."""
    if not out_dir.exists() or not out_dir.is_dir():
        raise FileNotFoundError(f"Output directory not found: {out_dir}")

    files = sorted(
        p for p in out_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".md"}
    )
    if not files:
        raise FileNotFoundError(f"No .txt or .md files found in {out_dir}")

    parsed: dict[int, dict[str, str]] = {}
    sources: dict[int, str] = {}
    exact_duplicates: list[dict[str, Any]] = []
    conflicting_duplicates: list[dict[str, Any]] = []
    malformed_lines: list[dict[str, Any]] = []
    unknown_ids: list[dict[str, Any]] = []

    for fpath in files:
        rel_name = str(fpath.relative_to(out_dir))
        text = fpath.read_text(encoding="utf-8", errors="replace")
        for line_no, raw_line in enumerate(text.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("```") or COUNT_LINE_RE.match(stripped):
                continue

            m = ID_LINE_START_RE.match(stripped)
            if not m:
                continue

            pair_id = int(m.group(1))
            rest = m.group(2).strip().rstrip("`").strip()

            if pair_id not in valid_ids:
                unknown_ids.append(
                    {"id": pair_id, "file": rel_name, "line": line_no, "raw": stripped}
                )
                continue

            pairs = ASPECT_PAIR_LOOSE_RE.findall(rest)
            if len(pairs) != 4:
                malformed_lines.append(
                    {
                        "id": pair_id,
                        "file": rel_name,
                        "line": line_no,
                        "reason": f"expected 4 aspect=label pairs, found {len(pairs)}",
                        "raw": stripped,
                    }
                )
                continue

            aspect_map: dict[str, str] = {}
            bad_tokens: list[str] = []
            for asp, val in pairs:
                asp_l = asp.lower()
                val_u = val.upper()
                if val_u not in VALID_SEM_LABELS:
                    bad_tokens.append(f"{asp_l}={val}")
                aspect_map[asp_l] = val_u

            if set(aspect_map.keys()) != set(ASPECTS) or bad_tokens:
                malformed_lines.append(
                    {
                        "id": pair_id,
                        "file": rel_name,
                        "line": line_no,
                        "reason": (
                            f"invalid labels {bad_tokens}"
                            if bad_tokens
                            else f"missing/duplicate aspects {sorted(aspect_map.keys())}"
                        ),
                        "raw": stripped,
                    }
                )
                continue

            if pair_id in parsed:
                if parsed[pair_id] == aspect_map:
                    exact_duplicates.append(
                        {"id": pair_id, "file": rel_name, "line": line_no}
                    )
                else:
                    conflicting_duplicates.append(
                        {
                            "id": pair_id,
                            "first_file": sources[pair_id],
                            "first_labels": parsed[pair_id],
                            "second_file": f"{rel_name}:{line_no}",
                            "second_labels": aspect_map,
                        }
                    )
            else:
                parsed[pair_id] = aspect_map
                sources[pair_id] = f"{rel_name}:{line_no}"

    missing_ids = sorted(valid_ids - set(parsed.keys()))
    conflicting_ids = sorted({c["id"] for c in conflicting_duplicates})
    malformed_ids = sorted({m["id"] for m in malformed_lines if m["id"] not in parsed})

    return {
        "files_scanned": [str(f.relative_to(out_dir)) for f in files],
        "parsed": parsed,
        "missing_ids": missing_ids,
        "conflicting_duplicates": conflicting_duplicates,
        "conflicting_ids": conflicting_ids,
        "exact_duplicates": exact_duplicates,
        "malformed_lines": malformed_lines,
        "malformed_ids": malformed_ids,
        "unknown_ids": unknown_ids,
    }


def write_retry_file(
    out_path: Path,
    manifest_by_id: dict[int, dict[str, Any]],
    problem_ids: list[int],
    direction: str = "FWD",
) -> None:
    count = len(problem_ids)
    header = (
        f"# SUDO Val Retry Batch ({direction}) — {count} pairs "
        f"(IDs: {', '.join(str(i) for i in problem_ids)})\n"
        f"Return exactly {count} lines in a single code block using the exact format from the instructions.\n\n"
    )
    blocks = []
    for pid in problem_ids:
        row = manifest_by_id[pid]
        r1 = row["reviewText_1"] if direction == "FWD" else row["reviewText_2"]
        r2 = row["reviewText_2"] if direction == "FWD" else row["reviewText_1"]
        blocks.append(
            f"=== PAIR ID={pid} ===\n"
            f"Review 1:\n{r1}\n\n"
            f"Review 2:\n{r2}\n"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header + "\n".join(blocks), encoding="utf-8")


def check_completeness_and_report(
    parse_result: dict[str, Any],
    manifest_by_id: dict[int, dict[str, Any]],
    direction: str,
    retry_path: Path,
) -> bool:
    missing = parse_result["missing_ids"]
    conflicts = parse_result["conflicting_duplicates"]
    malformed = parse_result["malformed_lines"]
    unknown = parse_result["unknown_ids"]

    problem_ids = sorted(
        set(missing) | set(parse_result["conflicting_ids"]) | set(parse_result["malformed_ids"])
    )

    if unknown:
        print(f"[WARN][{direction}] Ignored {len(unknown)} unknown IDs not in manifest.")
    if parse_result["exact_duplicates"]:
        print(
            f"[INFO][{direction}] Found {len(parse_result['exact_duplicates'])} identical duplicate lines (kept once)."
        )

    if not problem_ids:
        return True

    print(f"\n[ERROR][{direction}] Incomplete or conflicting predictions detected!")
    by_batch: dict[int, list[int]] = defaultdict(list)
    for pid in problem_ids:
        by_batch[int(manifest_by_id[pid]["batch_id"])].append(pid)

    for b_id in sorted(by_batch):
        print(f"  Batch {b_id:02d}: problem IDs = {by_batch[b_id]}")

    if missing:
        print(f"  - Missing IDs ({len(missing)}): {missing}")
    if conflicts:
        print(f"  - Conflicting duplicate IDs ({len(conflicts)}):")
        for c in conflicts[:20]:
            print(
                f"      ID={c['id']} | {c['first_file']} -> {format_canonical_line(c['first_labels'])} "
                f"VS {c['second_file']} -> {format_canonical_line(c['second_labels'])}"
            )
    if malformed:
        print(f"  - Malformed lines ({len(malformed)}):")
        for m in malformed[:20]:
            print(f"      ID={m['id']} ({m['file']}:{m['line']}): {m['reason']} | {m['raw']}")

    write_retry_file(retry_path, manifest_by_id, problem_ids, direction=direction)
    print(f"  -> Wrote retry batch for {len(problem_ids)} pairs to: {retry_path}\n")
    return False


# ---------------------------------------------------------------------------
# Symmetric 2-way merge (FWD + unswapped SWP)
# ---------------------------------------------------------------------------
def unswap_label(label: str) -> str:
    if label == "R1":
        return "R2"
    if label == "R2":
        return "R1"
    return label


def symmetric_merge(
    fwd_parsed: dict[int, dict[str, str]],
    swp_parsed: dict[int, dict[str, str]],
    ids: list[int],
) -> dict[str, Any]:
    merged_missing: dict[int, dict[str, str]] = {}
    merged_prefer_fwd: dict[int, dict[str, str]] = {}
    swp_unswapped: dict[int, dict[str, str]] = {}

    polarity_flip_disagree = 0
    same_pref_disagree = 0
    presence_disagree = 0
    exact_agree = 0

    for pid in ids:
        f_map = fwd_parsed[pid]
        s_map = {a: unswap_label(swp_parsed[pid][a]) for a in ASPECTS}
        swp_unswapped[pid] = s_map

        m_miss: dict[str, str] = {}
        m_fwd: dict[str, str] = {}
        for a in ASPECTS:
            fl = f_map[a]
            sl = s_map[a]
            if fl == sl:
                exact_agree += 1
                m_miss[a] = fl
                m_fwd[a] = fl
            elif {fl, sl} == {"R1", "R2"}:
                polarity_flip_disagree += 1
                m_miss[a] = "SAME"
                m_fwd[a] = "SAME"
            elif "MISSING" in {fl, sl}:
                presence_disagree += 1
                m_miss[a] = "MISSING"
                m_fwd[a] = fl
            else:
                # One is R1/R2, the other is SAME
                same_pref_disagree += 1
                m_miss[a] = "SAME"
                m_fwd[a] = "SAME"

        merged_missing[pid] = m_miss
        merged_prefer_fwd[pid] = m_fwd

    total_slots = len(ids) * len(ASPECTS)
    return {
        "merged_default_missing": merged_missing,
        "merged_prefer_fwd": merged_prefer_fwd,
        "swp_unswapped": swp_unswapped,
        "stats": {
            "total_slots": total_slots,
            "exact_agree_count": exact_agree,
            "exact_agree_rate": exact_agree / total_slots if total_slots else 0.0,
            "polarity_flip_disagree_count": polarity_flip_disagree,
            "same_pref_disagree_count": same_pref_disagree,
            "presence_disagree_count": presence_disagree,
        },
    }


# ---------------------------------------------------------------------------
# Error decomposition & 1.7B student comparison
# ---------------------------------------------------------------------------
def compute_error_decomposition(
    rows: list[dict[str, Any]],
    pred_maps: list[dict[str, str]],
) -> dict[str, Any]:
    total_slots = 0
    total_errors = 0
    m_to_r_fp = 0
    r_to_m_fn = 0
    same_vs_pref = 0
    polarity_flips = 0
    invalid_slots = 0

    for row, p_map in zip(rows, pred_maps):
        g_map = row["gold_labels"]
        for a in ASPECTS:
            total_slots += 1
            g = g_map[a]
            p = p_map.get(a, "INVALID")
            if p not in VALID_SEM_LABELS:
                invalid_slots += 1
                total_errors += 1
                continue
            if g == p:
                continue
            total_errors += 1
            if g == "MISSING" and p != "MISSING":
                m_to_r_fp += 1
            elif g != "MISSING" and p == "MISSING":
                r_to_m_fn += 1
            elif {g, p} == {"R1", "R2"}:
                polarity_flips += 1
            elif "SAME" in {g, p} and ({"R1", "R2"} & {g, p}):
                same_vs_pref += 1

    return {
        "total_slots": total_slots,
        "total_errors": total_errors,
        "m_to_r_fp": m_to_r_fp,
        "r_to_m_fn": r_to_m_fn,
        "same_vs_r1_r2_errors": same_vs_pref,
        "same_vs_r1_r2_share_of_errors": (
            same_vs_pref / total_errors if total_errors else 0.0
        ),
        "polarity_flips": polarity_flips,
        "invalid_slots": invalid_slots,
    }


def load_student_predictions(
    jsonl_path: Path,
    manifest_rows: list[dict[str, Any]],
) -> dict[int, dict[str, str]]:
    """Load 1.7B validation predictions jsonl and map id -> {aspect: SEM_LABEL}."""
    by_id: dict[int, dict[str, str]] = {}
    manifest_by_id = {int(r["id"]): r for r in manifest_rows}

    with jsonl_path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            pid = int(rec["id"]) if "id" in rec else int(rec.get("index", idx))
            if pid not in manifest_by_id:
                continue
            if "sample_hash" in rec and rec["sample_hash"] != manifest_by_id[pid]["sample_hash"]:
                raise ValueError(
                    f"sample_hash mismatch for id={pid} in {jsonl_path}: "
                    f"{rec['sample_hash']} != {manifest_by_id[pid]['sample_hash']}"
                )
            if "prediction" in rec and isinstance(rec["prediction"], str):
                parsed_num = parse_labels(rec["prediction"])
                by_id[pid] = {
                    a: ("INVALID" if parsed_num[a] == "INVALID" else NUM_TO_SEM[parsed_num[a]])
                    for a in ASPECTS
                }
            elif "pred_labels" in rec and isinstance(rec["pred_labels"], dict):
                by_id[pid] = {a: str(rec["pred_labels"][a]).upper() for a in ASPECTS}
            else:
                raise ValueError(f"Unsupported prediction record schema at line {idx + 1} in {jsonl_path}")

    missing = set(manifest_by_id.keys()) - set(by_id.keys())
    if missing:
        raise ValueError(
            f"Student predictions file {jsonl_path} is missing {len(missing)} validation IDs: {sorted(missing)[:10]}"
        )
    return by_id


def compare_with_student(
    manifest_rows: list[dict[str, Any]],
    oracle_by_id: dict[int, dict[str, str]],
    student_by_id: dict[int, dict[str, str]],
    out_md_path: Path,
    seed: int = 42,
    sample_size: int = 30,
) -> dict[str, Any]:
    both_correct = 0
    oracle_only = 0
    student_only = 0
    both_wrong = 0

    shared_error_pairs: list[dict[str, Any]] = []

    for row in manifest_rows:
        pid = int(row["id"])
        g_map = row["gold_labels"]
        o_map = oracle_by_id[pid]
        s_map = student_by_id[pid]

        pair_shared_aspects: list[str] = []
        for a in ASPECTS:
            o_ok = o_map[a] == g_map[a]
            s_ok = s_map[a] == g_map[a]
            if o_ok and s_ok:
                both_correct += 1
            elif o_ok and not s_ok:
                oracle_only += 1
            elif not o_ok and s_ok:
                student_only += 1
            else:
                both_wrong += 1
                pair_shared_aspects.append(a)

        if pair_shared_aspects:
            shared_error_pairs.append(
                {
                    "row": row,
                    "oracle": o_map,
                    "student": s_map,
                    "shared_error_aspects": pair_shared_aspects,
                }
            )

    rng = random.Random(seed)
    sampled = (
        rng.sample(shared_error_pairs, k=min(sample_size, len(shared_error_pairs)))
        if shared_error_pairs
        else []
    )
    sampled.sort(key=lambda x: int(x["row"]["id"]))

    lines = [
        f"# Shared Errors Sample (Oracle & 1.7B Both Wrong) — {len(sampled)} pairs (seed={seed})",
        "",
        f"- Total Val slots: `1680` (`420` pairs × 4 aspects)",
        f"- Both correct: **{both_correct}** | Oracle only: **{oracle_only}** | 1.7B only: **{student_only}** | Both wrong: **{both_wrong}** (across **{len(shared_error_pairs)}** pairs)",
        "",
    ]
    for rank, item in enumerate(sampled, start=1):
        row = item["row"]
        pid = row["id"]
        o_map = item["oracle"]
        s_map = item["student"]
        shared_str = ", ".join(item["shared_error_aspects"])
        lines.extend(
            [
                f"---",
                f"## {rank}. PAIR ID={pid} (Batch {row['batch_id']:02d} | Shared-error aspects: `{shared_str}`)",
                "",
                f"- **Gold**: `{row['gold']}`",
                f"- **Oracle**: `{format_canonical_line(o_map)}`",
                f"- **1.7B**: `{format_canonical_line(s_map)}`",
                "",
                "### Review 1",
                row["reviewText_1"],
                "",
                "### Review 2",
                row["reviewText_2"],
                "",
            ]
        )

    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    out_md_path.write_text("\n".join(lines), encoding="utf-8")

    # Also score the student on the same 420 rows for quick reference
    student_pred_strs = [format_canonical_line(student_by_id[int(r["id"])]) for r in manifest_rows]
    student_metrics = score_predictions(manifest_rows, student_pred_strs)

    return {
        "total_slots": both_correct + oracle_only + student_only + both_wrong,
        "both_correct": both_correct,
        "oracle_correct_student_wrong": oracle_only,
        "student_correct_oracle_wrong": student_only,
        "both_wrong": both_wrong,
        "shared_error_pair_count": len(shared_error_pairs),
        "shared_errors_md": str(out_md_path),
        "student_val_macro_f1": student_metrics["f1_macro_class"],
        "student_val_exact_match": student_metrics["pair_exact_match_accuracy"],
    }


def extract_summary_block(metrics: dict[str, Any], err: dict[str, Any]) -> dict[str, Any]:
    per_class = {c["label"]: c["f1"] for c in metrics["per_class"]}
    per_aspect = {a: metrics["per_aspect"][a]["f1_macro_class"] for a in ASPECTS}
    return {
        "f1_macro_class": metrics["f1_macro_class"],
        "pair_exact_match_accuracy": metrics["pair_exact_match_accuracy"],
        "invalid_count": metrics["invalid_count"],
        "per_class_f1": per_class,
        "r1_minus_r2_f1": per_class["R1"] - per_class["R2"],
        "per_aspect_f1": per_aspect,
        "error_decomposition": err,
    }


def print_metrics_summary(title: str, summary: dict[str, Any]) -> None:
    pc = summary["per_class_f1"]
    pa = summary["per_aspect_f1"]
    ed = summary["error_decomposition"]
    print(f"\n=== {title} ===")
    print(
        f"  Macro-Class F1 : {summary['f1_macro_class']:.4f} | "
        f"Pair Exact: {summary['pair_exact_match_accuracy']:.4f} | "
        f"Invalid: {summary['invalid_count']}"
    )
    print(
        f"  Per-Class F1   : R1={pc['R1']:.4f} | R2={pc['R2']:.4f} | "
        f"SAME={pc['SAME']:.4f} | (R1-R2={summary['r1_minus_r2_f1']:+.4f})"
    )
    print(
        f"  Per-Aspect F1  : App={pa['appearance']:.4f} | Aro={pa['aroma']:.4f} | "
        f"Pal={pa['palate']:.4f} | Tas={pa['taste']:.4f}"
    )
    print(
        f"  Error Audit    : Total={ed['total_errors']}/{ed['total_slots']} | "
        f"M->R FP={ed['m_to_r_fp']} | R->M FN={ed['r_to_m_fn']} | "
        f"SAME<->R1/R2={ed['same_vs_r1_r2_errors']} ({ed['same_vs_r1_r2_share_of_errors']*100:.1f}%) | "
        f"Polarity Flips={ed['polarity_flips']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate manual Web LLM outputs on the 420 SUDO Validation pairs."
    )
    parser.add_argument(
        "--fwd-dir",
        type=str,
        required=True,
        help="Directory containing forward-direction Web LLM output .txt/.md files.",
    )
    parser.add_argument(
        "--swp-dir",
        type=str,
        default=None,
        help="Optional directory containing swapped-direction Web LLM output .txt/.md files for Symmetric Merge.",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default="tools/web_oracle/batches/val_manifest.json",
        help="Path to val_manifest.json generated by prepare_web_oracle_batches.py.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="tools/web_oracle/eval_out",
        help="Directory to write oracle_eval_report.json, oracle_val_predictions.jsonl, and optional retry/audit files.",
    )
    parser.add_argument(
        "--student-preds",
        type=str,
        default=None,
        help="Optional path to a 1.7B student validation predictions .jsonl file for agreement matrix & shared_errors_30.md.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling 30 shared-error pairs (default: 42).",
    )
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("split") != "validation":
        raise ValueError(f"Refusing non-validation manifest: split={manifest.get('split')!r}")

    manifest_rows: list[dict[str, Any]] = manifest["rows"]
    ids = [int(r["id"]) for r in manifest_rows]
    valid_ids = set(ids)
    manifest_by_id = {int(r["id"]): r for r in manifest_rows}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Parse FWD
    fwd_parse = parse_output_directory(Path(args.fwd_dir), valid_ids)
    fwd_ok = check_completeness_and_report(
        fwd_parse, manifest_by_id, "FWD", out_dir / "retry_missing.txt"
    )

    swp_parse = None
    swp_ok = True
    if args.swp_dir:
        swp_parse = parse_output_directory(Path(args.swp_dir), valid_ids)
        swp_ok = check_completeness_and_report(
            swp_parse, manifest_by_id, "SWP", out_dir / "retry_missing_swp.txt"
        )

    if not (fwd_ok and swp_ok):
        sys.exit(2)

    fwd_by_id: dict[int, dict[str, str]] = fwd_parse["parsed"]
    fwd_pred_strs = [format_canonical_line(fwd_by_id[pid]) for pid in ids]
    fwd_metrics = score_predictions(manifest_rows, fwd_pred_strs)
    fwd_err = compute_error_decomposition(manifest_rows, [fwd_by_id[pid] for pid in ids])
    fwd_summary = extract_summary_block(fwd_metrics, fwd_err)

    report: dict[str, Any] = {
        "split": "validation",
        "pair_count": len(manifest_rows),
        "fwd_dir": str(args.fwd_dir),
        "swp_dir": str(args.swp_dir) if args.swp_dir else None,
        "fwd_files_scanned": fwd_parse["files_scanned"],
        "fwd_summary": fwd_summary,
        "fwd_full_metrics": fwd_metrics,
    }

    active_by_id = fwd_by_id
    active_title = "Oracle Validation Results (FWD only)"
    active_summary = fwd_summary
    active_full_metrics = fwd_metrics

    print_metrics_summary("FWD Only (420 Val pairs)", fwd_summary)

    # 2. Optional Symmetric Merge
    swp_unswapped_by_id: dict[int, dict[str, str]] | None = None
    if swp_parse is not None:
        merge = symmetric_merge(fwd_by_id, swp_parse["parsed"], ids)
        swp_unswapped_by_id = merge["swp_unswapped"]
        stats = merge["stats"]

        swp_strs = [format_canonical_line(swp_unswapped_by_id[pid]) for pid in ids]
        swp_metrics = score_predictions(manifest_rows, swp_strs)
        swp_err = compute_error_decomposition(manifest_rows, [swp_unswapped_by_id[pid] for pid in ids])
        swp_summary = extract_summary_block(swp_metrics, swp_err)

        merged_miss = merge["merged_default_missing"]
        merged_miss_strs = [format_canonical_line(merged_miss[pid]) for pid in ids]
        merged_miss_metrics = score_predictions(manifest_rows, merged_miss_strs)
        merged_miss_err = compute_error_decomposition(manifest_rows, [merged_miss[pid] for pid in ids])
        merged_miss_summary = extract_summary_block(merged_miss_metrics, merged_miss_err)

        merged_fwd = merge["merged_prefer_fwd"]
        merged_fwd_strs = [format_canonical_line(merged_fwd[pid]) for pid in ids]
        merged_fwd_metrics = score_predictions(manifest_rows, merged_fwd_strs)
        merged_fwd_err = compute_error_decomposition(manifest_rows, [merged_fwd[pid] for pid in ids])
        merged_fwd_summary = extract_summary_block(merged_fwd_metrics, merged_fwd_err)

        print(f"\n=== Symmetric 2-Way Disagreement Stats (1,680 slots) ===")
        print(
            f"  Exact Agree: {stats['exact_agree_count']}/{stats['total_slots']} ({stats['exact_agree_rate']*100:.2f}%) | "
            f"polarity_flip_disagree_count={stats['polarity_flip_disagree_count']} | "
            f"same_pref_disagree_count={stats['same_pref_disagree_count']} | "
            f"presence_disagree_count={stats['presence_disagree_count']}"
        )
        print_metrics_summary("SWP Unswapped Only (420 Val pairs)", swp_summary)
        print_metrics_summary("Symmetric Merged — Default MISSING on Presence Conflict", merged_miss_summary)
        print(
            f"  [Alt: Prefer FWD on Presence Conflict] "
            f"Macro-Class F1={merged_fwd_summary['f1_macro_class']:.4f} | "
            f"Exact={merged_fwd_summary['pair_exact_match_accuracy']:.4f} | "
            f"SAME={merged_fwd_summary['per_class_f1']['SAME']:.4f} | "
            f"M->R FP={merged_fwd_err['m_to_r_fp']} | R->M FN={merged_fwd_err['r_to_m_fn']}"
        )

        report["swp_files_scanned"] = swp_parse["files_scanned"]
        report["symmetric_merge_stats"] = stats
        report["swp_unswapped_summary"] = swp_summary
        report["merged_default_missing_summary"] = merged_miss_summary
        report["merged_default_missing_full_metrics"] = merged_miss_metrics
        report["merged_prefer_fwd_summary"] = merged_fwd_summary

        active_by_id = merged_miss
        active_title = "Symmetric Merged (Default MISSING)"
        active_summary = merged_miss_summary
        active_full_metrics = merged_miss_metrics

    report["primary_mode"] = active_title
    report["primary_summary"] = active_summary
    report["primary_full_metrics"] = active_full_metrics

    # 3. Optional comparison with 1.7B student predictions
    if args.student_preds:
        student_by_id = load_student_predictions(Path(args.student_preds), manifest_rows)
        comp = compare_with_student(
            manifest_rows=manifest_rows,
            oracle_by_id=active_by_id,
            student_by_id=student_by_id,
            out_md_path=out_dir / "shared_errors_30.md",
            seed=args.seed,
            sample_size=30,
        )
        report["student_comparison"] = comp
        print(f"\n=== Oracle vs 1.7B Student Agreement (1,680 Val slots) ===")
        print(
            f"  Oracle Val F1={active_summary['f1_macro_class']:.4f} vs "
            f"1.7B Val F1={comp['student_val_macro_f1']:.4f} "
            f"(Δ={active_summary['f1_macro_class'] - comp['student_val_macro_f1']:+.4f})"
        )
        print(
            f"  Both Correct : {comp['both_correct']:4d} | "
            f"Oracle OK / 1.7B Wrong: {comp['oracle_correct_student_wrong']:4d} | "
            f"1.7B OK / Oracle Wrong: {comp['student_correct_oracle_wrong']:4d} | "
            f"Both Wrong: {comp['both_wrong']:4d}"
        )
        print(f"  -> Wrote 30 sampled shared-error pairs to: {comp['shared_errors_md']}")

    # 4. Write normalized predictions & JSON report
    preds_jsonl_path = out_dir / "oracle_val_predictions.jsonl"
    with preds_jsonl_path.open("w", encoding="utf-8") as handle:
        for idx, row in enumerate(manifest_rows):
            pid = int(row["id"])
            rec: dict[str, Any] = {
                "index": idx,
                "id": pid,
                "sample_hash": row["sample_hash"],
                "prediction": format_canonical_line(active_by_id[pid]),
                "gold": row["gold"],
                "split": "val",
                "mode": active_title,
            }
            if swp_unswapped_by_id is not None:
                rec["fwd_prediction"] = format_canonical_line(fwd_by_id[pid])
                rec["swp_unswapped_prediction"] = format_canonical_line(swp_unswapped_by_id[pid])
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

    report_path = out_dir / "oracle_eval_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[OK] Saved report to: {report_path}")
    print(f"[OK] Saved normalized predictions to: {preds_jsonl_path}")


if __name__ == "__main__":
    main()
