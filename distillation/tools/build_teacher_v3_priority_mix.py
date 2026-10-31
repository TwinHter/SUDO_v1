#!/usr/bin/env python3
"""Build a reproducible V3 Teacher file with strict-high then selected-low evidence.

Low-priority rows are recovered from quality-review output only when every evidence
word occurs in the corresponding review.  The default selector keeps rows with
exactly one non-contiguous chunk of at most three words, then uses deterministic
multi-start local search to make the four per-aspect label marginals as even as
the candidate pool permits.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import re


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "revalidate_teacher_v4", HERE / "revalidate_teacher_v4.py"
)
REVALIDATE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(REVALIDATE)

ASPECTS = ("appearance", "aroma", "palate", "taste")
LABELS = ("R1", "R2", "SAME", "MISSING")
LOW_POLICY = "token_grounded_noncontiguous_balanced_v1"
PRIORITY_POLICY = "high_then_low_v1"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--accepted", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-total", type=int, default=1423)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-evidence-words", type=int, default=12)
    parser.add_argument("--max-noncontiguous-words", type=int, default=3)
    parser.add_argument("--search-restarts", type=int, default=250)
    return parser.parse_args()


def read_jsonl(path):
    return list(REVALIDATE.read_jsonl(path))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parsed_gold(value):
    found = dict(re.findall(
        r"(appearance|aroma|palate|taste)=(R1|R2|SAME|MISSING)", str(value)
    ))
    if set(found) != set(ASPECTS):
        raise ValueError(f"Cannot parse semantic gold labels: {value!r}")
    return found


def noncontiguous_chunks(record, rationale):
    review_1, review_2 = REVALIDATE.reviews_from_prompt(record.get("prompt", ""))
    result = []
    for aspect in ASPECTS:
        for side, source in (("review_1", review_1), ("review_2", review_2)):
            value = rationale[aspect][side]
            if value == "NONE":
                continue
            for chunk in re.split(r"\s*;\s*", value):
                if not REVALIDATE.contiguous_grounded(chunk, source):
                    result.append({
                        "aspect": aspect,
                        "side": side,
                        "chunk": chunk,
                        "word_count": len(chunk.split()),
                    })
    return result


def marginal_counts(rows):
    result = {aspect: Counter() for aspect in ASPECTS}
    for row in rows:
        gold = parsed_gold(row["gold"])
        for aspect in ASPECTS:
            result[aspect][gold[aspect]] += 1
    return result


def serial_counts(counts):
    return {
        aspect: {label: counts[aspect][label] for label in LABELS}
        for aspect in ASPECTS
    }


def balance_score(rows):
    target = len(rows) / len(LABELS)
    counts = marginal_counts(rows)
    return sum(
        (counts[aspect][label] - target) ** 2
        for aspect in ASPECTS for label in LABELS
    )


def select_balanced(candidates, count, seed, restarts):
    if count > len(candidates):
        raise ValueError(f"Need {count} low rows but only {len(candidates)} are eligible")
    if count == len(candidates):
        return list(candidates)
    rng = random.Random(seed)
    gold_by_id = {row["id"]: parsed_gold(row["gold"]) for row in candidates}
    target = count / len(LABELS)

    def swap_score(counts, old, new, current):
        score = current
        old_gold, new_gold = gold_by_id[old["id"]], gold_by_id[new["id"]]
        for aspect in ASPECTS:
            old_label, new_label = old_gold[aspect], new_gold[aspect]
            if old_label == new_label:
                continue
            score -= (counts[aspect][old_label] - target) ** 2
            score -= (counts[aspect][new_label] - target) ** 2
            score += (counts[aspect][old_label] - 1 - target) ** 2
            score += (counts[aspect][new_label] + 1 - target) ** 2
        return score

    best = None
    for _ in range(restarts):
        selected = rng.sample(candidates, count)
        selected_ids = {row["id"] for row in selected}
        remaining = [row for row in candidates if row["id"] not in selected_ids]
        counts = marginal_counts(selected)
        current_score = balance_score(selected)
        current_severity = sum(row["selection_noncontiguous_words"] for row in selected)
        improved = True
        while improved:
            improved = False
            best_swap = None
            for out_index, old in enumerate(selected):
                for new in remaining:
                    score = swap_score(counts, old, new, current_score)
                    severity = (current_severity - old["selection_noncontiguous_words"]
                                + new["selection_noncontiguous_words"])
                    key = (score, severity, new["id"], old["id"])
                    if (score < current_score or
                            (score == current_score and severity < current_severity)) and (
                            best_swap is None or key < best_swap[0]):
                        best_swap = (key, out_index, old, new)
            if best_swap is not None:
                key, out_index, old, new = best_swap
                selected[out_index] = new
                remaining.remove(new)
                remaining.append(old)
                old_gold, new_gold = gold_by_id[old["id"]], gold_by_id[new["id"]]
                for aspect in ASPECTS:
                    counts[aspect][old_gold[aspect]] -= 1
                    counts[aspect][new_gold[aspect]] += 1
                current_score, current_severity = key[:2]
                improved = True
        key = (current_score, current_severity,
               tuple(sorted(r["id"] for r in selected)))
        if best is None or key < best[0]:
            best = (key, list(selected))
    return sorted(best[1], key=lambda row: row["id"])


def main():
    args = parse_args()
    if args.target_total < 1 or args.max_evidence_words < 1:
        raise ValueError("Counts and word limits must be positive")
    high_source = read_jsonl(args.accepted)
    review_source = read_jsonl(args.review)
    high = []
    identities = set()
    for record in high_source:
        identities.add((record.get("teacher_model"), record.get("label_format"),
                        record.get("teacher_condition"), record.get("teacher_supervision"),
                        record.get("rationale_contract"), record.get("quality_check")))
        rationale, error = REVALIDATE.validate_rationale(
            record.get("rationale"), record, args.max_evidence_words
        )
        if (record.get("quality_status"), record.get("finish_reason"), error) != (
            "accepted", "eos", None
        ):
            raise ValueError(f"Strict input contains invalid row {record.get('id')}: {error}")
        reasons = REVALIDATE.v3_priority_reasons(record, rationale)
        if reasons:
            raise ValueError(f"Strict input row {record.get('id')} is not high: {reasons}")
        item = dict(record)
        item.update({
            "quality_priority": "high",
            "priority_policy": PRIORITY_POLICY,
            "priority_reasons": ["passes_v3_strict"],
        })
        high.append(item)
    if len(identities) != 1:
        raise ValueError(f"Strict input has mixed identity: {identities}")
    identity = next(iter(identities))
    low_needed = max(0, args.target_total - len(high))
    candidates = []
    high_ids = {row["id"] for row in high}
    for record in review_source:
        if record.get("id") in high_ids:
            continue
        current = (record.get("teacher_model"), record.get("label_format"),
                   record.get("teacher_condition"), record.get("teacher_supervision"),
                   record.get("rationale_contract"), record.get("quality_check"))
        if current != identity:
            raise ValueError(f"Review row {record.get('id')} identity mismatch: {current}")
        rationale, error = REVALIDATE.parse_raw(record, args.max_evidence_words)
        if error:
            continue
        bad = noncontiguous_chunks(record, rationale)
        if len(bad) != 1 or bad[0]["word_count"] > args.max_noncontiguous_words:
            continue
        item = REVALIDATE.convert(
            record, rationale, args.review.name, recovered_from_review=True
        )
        # Preserve the V3 training contract while recording the relaxed validator explicitly.
        item.update({
            "rationale_contract": identity[4],
            "quality_check": identity[5],
            "prompt_hash": record.get("prompt_hash"),
            "quality_priority": "low",
            "priority_policy": PRIORITY_POLICY,
            "priority_reasons": ["token_grounded_noncontiguous"],
            "low_priority_validation_policy": LOW_POLICY,
            "selection_noncontiguous_chunk_count": 1,
            "selection_noncontiguous_words": bad[0]["word_count"],
            "selection_noncontiguous_location": {
                "aspect": bad[0]["aspect"], "side": bad[0]["side"]
            },
            "recovered_from_quality_review": args.review.name,
        })
        candidates.append(item)
    selected_low = select_balanced(
        candidates, low_needed, args.seed, args.search_restarts
    )
    combined = sorted(high + selected_low, key=lambda row: row["id"])
    if len({row["id"] for row in combined}) != len(combined):
        raise AssertionError("Duplicate IDs in final priority mix")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in combined:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "artifact_type": "teacher_training_data_priority_mix",
        "status": "train_ready",
        "teacher_model": identity[0],
        "label_format": identity[1],
        "teacher_condition": identity[2],
        "teacher_supervision": identity[3],
        "rationale_contract": identity[4],
        "quality_check": identity[5],
        "priority_policy": PRIORITY_POLICY,
        "low_priority_validation_policy": LOW_POLICY,
        "selection": {
            "seed": args.seed,
            "target_total": args.target_total,
            "high_count": len(high),
            "eligible_low_count": len(candidates),
            "selected_low_count": len(selected_low),
            "max_evidence_words": args.max_evidence_words,
            "required_noncontiguous_chunk_count": 1,
            "max_noncontiguous_words": args.max_noncontiguous_words,
            "balance_objective": "minimize squared distance from uniform labels per aspect",
            "selected_low_ids": [row["id"] for row in selected_low],
            "selected_low_noncontiguous_words": dict(Counter(
                str(row["selection_noncontiguous_words"]) for row in selected_low
            )),
        },
        "label_distribution": {
            "high": serial_counts(marginal_counts(high)),
            "selected_low": serial_counts(marginal_counts(selected_low)),
            "combined": serial_counts(marginal_counts(combined)),
        },
        "sources": {
            "accepted": str(args.accepted),
            "accepted_sha256": sha256(args.accepted),
            "review": str(args.review),
            "review_sha256": sha256(args.review),
        },
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest["output"] = str(args.output)
    manifest["output_sha256"] = sha256(args.output)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Teacher mix: {len(high)} high + {len(selected_low)} low = {len(combined)}")
    print("Eligible low:", len(candidates))
    print("Selected-low label distribution:", manifest["label_distribution"]["selected_low"])
    print("Output:", args.output)
    print("Manifest:", manifest_path)


if __name__ == "__main__":
    main()
