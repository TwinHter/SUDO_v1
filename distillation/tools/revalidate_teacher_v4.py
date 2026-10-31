#!/usr/bin/env python3
"""Convert Teacher V3 accepted/review outputs to the V4 token-grounded contract.

Every non-NONE evidence word must occur somewhere in its corresponding review
(case/punctuation insensitive). The tool never edits inputs and writes retry IDs
only for records that remain invalid after safe line-layout normalization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

ASPECTS = ("appearance", "aroma", "palate", "taste")
LINE_RE = re.compile(
    r"\s*(appearance|aroma|palate|taste)\s*:\s*Review\s*1\s*:\s*(.*?)"
    r"\s*\|\s*Review\s*2\s*:\s*(.*?)\s*", re.I
)
LABEL_RE = re.compile(r"(?<![A-Za-z0-9_])(R1|R2|SAME|MISSING)(?![A-Za-z0-9_])", re.I)
NUMERIC_TARGET_RE = re.compile(
    r"\b(?:appearance|aroma|palate|taste)\b\s*(?:=|:|\bis\b)\s*(?:-1|0|1|null)\b", re.I
)
POLICY = "format_eos_multispan_token_grounded_v5"
PRIORITY_POLICY = "v3_strict_first_v1"
V3_MAX_EVIDENCE_WORDS = 12


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--accepted", type=Path, required=True, help="Teacher V3 accepted JSONL")
    parser.add_argument("--review", type=Path, required=True, help="Teacher V3 quality-review JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Teacher V4 accepted JSONL")
    parser.add_argument("--max-evidence-words", type=int, default=14)
    parser.add_argument(
        "--expected-count", type=int, default=None,
        help="Nếu đặt, retry list cũng gồm các ID chưa được xử lý trong range(0, expected_count).",
    )
    return parser.parse_args()


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc


def normalize(value):
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    value = "".join(" " if unicodedata.category(char).startswith("P") else char for char in value)
    return " ".join(value.split())


def word_grounded(value, source):
    words = normalize(value).split()
    source_words = set(normalize(source).split())
    return bool(words and source_words and all(word in source_words for word in words))


def contiguous_grounded(value, source):
    value_norm = normalize(value)
    source_norm = normalize(source)
    return bool(value_norm and source_norm and f" {value_norm} " in f" {source_norm} ")


def reviews_from_prompt(prompt):
    remainder = str(prompt).split("Review 1:\n", 1)[1]
    review_1, remainder = remainder.split("\n\nReview 2:\n", 1)
    if "\n\nGold labels:" in remainder:
        review_2 = remainder.split("\n\nGold labels:", 1)[0]
    else:
        review_2 = remainder.split("\n\nProvide ", 1)[0]
    return review_1, review_2


def gold_relation(gold, aspect):
    match = re.search(
        rf"(?<![A-Za-z0-9_]){re.escape(aspect)}\s*=\s*"
        rf"(R1|R2|SAME|MISSING|-1|0|1|null)(?![A-Za-z0-9_])",
        str(gold), re.I,
    )
    return match.group(1).upper() if match else None


def normalize_lines(text):
    raw = [line.strip() for line in str(text).strip().splitlines()
           if line.strip() and not line.strip().startswith("```")]
    merged = []
    for line in raw:
        side_only = re.fullmatch(
            r"(?:(appearance|aroma|palate|taste)\s*:\s*)?Review\s*2\s*:\s*(.+)", line, re.I
        )
        if side_only and merged:
            previous = merged[-1]
            previous_aspect = re.match(r"\s*(appearance|aroma|palate|taste)\s*:", previous, re.I)
            side_aspect = side_only.group(1).lower() if side_only.group(1) else None
            has_review_2 = re.search(r"\|\s*Review\s*2\s*:", previous, re.I)
            if previous_aspect and not has_review_2 and (
                side_aspect is None or side_aspect == previous_aspect.group(1).lower()
            ):
                merged[-1] = previous + " | Review 2: " + side_only.group(2).strip()
                continue
        merged.append(line)
    by_aspect = {}
    extras = []
    for line in merged:
        match = re.match(r"\s*(appearance|aroma|palate|taste)\s*:", line, re.I)
        if not match:
            extras.append(line)
            continue
        aspect = match.group(1).lower()
        if aspect in by_aspect:
            old_complete = bool(re.search(r"\|\s*Review\s*2\s*:", by_aspect[aspect], re.I))
            new_complete = bool(re.search(r"\|\s*Review\s*2\s*:", line, re.I))
            if new_complete and not old_complete:
                by_aspect[aspect] = line
            elif not new_complete and old_complete:
                continue
            else:
                extras.append(line)
        else:
            by_aspect[aspect] = line
    if extras or set(by_aspect) != set(ASPECTS):
        return None
    return [by_aspect[aspect] for aspect in ASPECTS]


def validate_side(value, source, max_words):
    value = str(value).strip()
    if not value:
        return None, "empty_side"
    if value.upper() == "NONE":
        return "NONE", None
    chunks = [chunk.strip() for chunk in re.split(r"\s*;\s*", value)]
    if not chunks or any(not chunk for chunk in chunks):
        return None, "empty_chunk"
    if any(chunk.upper() == "NONE" for chunk in chunks):
        return None, "mixed_none"
    if sum(len(chunk.split()) for chunk in chunks) > max_words:
        return None, "too_long"
    for chunk in chunks:
        if LABEL_RE.search(chunk) or NUMERIC_TARGET_RE.search(chunk):
            return None, "target_leakage"
        if not word_grounded(chunk, source):
            return None, "word_not_in_review"
    return " ; ".join(chunks), None


def validate_rationale(rationale, record, max_words):
    try:
        review_1, review_2 = reviews_from_prompt(record.get("prompt", ""))
    except (IndexError, ValueError):
        return None, "prompt_parse"
    if not isinstance(rationale, dict) or set(rationale) != set(ASPECTS):
        return None, "aspect_structure"
    result = {}
    for aspect in ASPECTS:
        value = rationale[aspect]
        if not isinstance(value, dict) or set(value) != {"review_1", "review_2"}:
            return None, "evidence_structure"
        side_1, error = validate_side(value["review_1"], review_1, max_words)
        if error:
            return None, f"{aspect}/review_1:{error}"
        side_2, error = validate_side(value["review_2"], review_2, max_words)
        if error:
            return None, f"{aspect}/review_2:{error}"
        relation = gold_relation(record.get("gold", ""), aspect)
        none_flags = [side_1 == "NONE", side_2 == "NONE"]
        if relation in {"MISSING", "NULL"} and not any(none_flags):
            return None, f"{aspect}:missing_without_none"
        if relation not in {None, "MISSING", "NULL"} and any(none_flags):
            return None, f"{aspect}:nonmissing_with_none"
        result[aspect] = {"review_1": side_1, "review_2": side_2}
    return result, None


def parse_raw(record, max_words):
    generation = record.get("generation") or {}
    if generation.get("finish_reason") != "eos":
        return None, "not_eos"
    lines = normalize_lines(record.get("raw_output", ""))
    if lines is None:
        return None, "line_structure"
    rationale = {}
    for expected, line in zip(ASPECTS, lines):
        match = LINE_RE.fullmatch(line)
        if not match or match.group(1).lower() != expected:
            return None, "format_or_order"
        rationale[expected] = {"review_1": match.group(2).strip(), "review_2": match.group(3).strip()}
    return validate_rationale(rationale, record, max_words)


def canonical_raw(rationale):
    return "\n".join(
        f'{aspect}: Review 1: {rationale[aspect]["review_1"]} | Review 2: {rationale[aspect]["review_2"]}'
        for aspect in ASPECTS
    )


def v3_priority_reasons(record, rationale, *, recovered_from_review=False):
    """Return why an accepted V4 row does not qualify as strict V3/high priority."""
    reasons = []
    if recovered_from_review:
        reasons.append("recovered_from_quality_review")
    raw_lines = str(record.get("raw_output", "")).strip().splitlines()
    if len(raw_lines) != len(ASPECTS):
        reasons.append("safe_layout_repair")
    else:
        for expected, line in zip(ASPECTS, raw_lines):
            match = LINE_RE.fullmatch(line)
            if not match or match.group(1).lower() != expected:
                reasons.append("safe_layout_repair")
                break
    try:
        review_1, review_2 = reviews_from_prompt(record.get("prompt", ""))
    except (IndexError, ValueError):
        return sorted(set(reasons + ["prompt_parse_for_priority"]))
    for aspect in ASPECTS:
        for side, source in (("review_1", review_1), ("review_2", review_2)):
            value = rationale[aspect][side]
            if value == "NONE":
                continue
            chunks = [chunk.strip() for chunk in re.split(r"\s*;\s*", value)]
            if sum(len(chunk.split()) for chunk in chunks) > V3_MAX_EVIDENCE_WORDS:
                reasons.append("evidence_words_over_v3_limit")
            if any(not contiguous_grounded(chunk, source) for chunk in chunks):
                reasons.append("token_grounded_noncontiguous")
    return sorted(set(reasons))


def convert(record, rationale, source_name, *, recovered_from_review=False):
    result = dict(record)
    generation = result.pop("generation", None) or {}
    result.pop("problems", None)
    source_contract = result.get("rationale_contract")
    source_policy = result.get("quality_check")
    source_hash = result.get("prompt_hash")
    contract = f'sudo_{result.get("teacher_condition", "gold")}_evidence_v4'
    converted_hash = hashlib.sha256(json.dumps({
        "source_prompt_hash": source_hash,
        "contract": contract,
        "policy": POLICY,
    }, sort_keys=True).encode()).hexdigest()[:16]
    priority_reasons = v3_priority_reasons(
        record, rationale, recovered_from_review=recovered_from_review
    )
    result.update({
        "rationale_contract": contract,
        "quality_check": POLICY,
        "quality_status": "accepted",
        "finish_reason": "eos",
        "rationale": rationale,
        "raw_output": canonical_raw(rationale),
        "prompt_hash": converted_hash,
        "converted_from": source_name,
        "source_rationale_contract": source_contract,
        "source_quality_check": source_policy,
        "source_prompt_hash": source_hash,
        "quality_priority": "low" if priority_reasons else "high",
        "priority_policy": PRIORITY_POLICY,
        "priority_reasons": priority_reasons or ["passes_v3_strict"],
        "recovered_from_review": bool(recovered_from_review),
    })
    if "input_tokens" not in result and generation.get("input_tokens") is not None:
        result["input_tokens"] = generation["input_tokens"]
    if "output_tokens" not in result and generation.get("output_tokens") is not None:
        result["output_tokens"] = generation["output_tokens"]
    return result


def main():
    args = parse_args()
    if args.max_evidence_words < 1:
        raise SystemExit("--max-evidence-words must be positive")
    for path in (args.accepted, args.review):
        if not path.is_file():
            raise SystemExit(f"Input not found: {path}")
    records = {}
    reasons = Counter()
    converted_accepted = converted_review = 0
    identities = None
    for source, is_review in ((args.accepted, False), (args.review, True)):
        for record in read_jsonl(source):
            identity = (record.get("teacher_model"), record.get("label_format"),
                        record.get("teacher_condition"), record.get("teacher_supervision"))
            if identities is None:
                identities = identity
            elif identity != identities:
                raise ValueError(f"Mixed experiment identity in {source}: {identity} != {identities}")
            row_id = record.get("id")
            if row_id in records:
                continue
            if is_review:
                rationale, error = parse_raw(record, args.max_evidence_words)
            else:
                if record.get("quality_status") != "accepted" or record.get("finish_reason") != "eos":
                    rationale, error = None, "source_not_accepted"
                else:
                    rationale, error = validate_rationale(record.get("rationale"), record, args.max_evidence_words)
            if error:
                reasons[error] += 1
                continue
            records[row_id] = convert(
                record, rationale, source.name, recovered_from_review=is_review
            )
            if is_review:
                converted_review += 1
            else:
                converted_accepted += 1
    observed_ids = {record.get("id") for path in (args.accepted, args.review) for record in read_jsonl(path)}
    if args.expected_count is not None:
        if args.expected_count < 1:
            raise ValueError("--expected-count must be positive")
        expected_ids = set(range(args.expected_count))
        unexpected = sorted(observed_ids - expected_ids)
        if unexpected:
            raise ValueError(f"Observed IDs outside expected range: {unexpected[:20]}")
    else:
        expected_ids = observed_ids
    retry_ids = sorted(expected_ids - set(records))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row_id in sorted(records):
            handle.write(json.dumps(records[row_id], ensure_ascii=False) + "\n")
    retry_path = args.output.with_suffix(".retry-ids.json")
    output_contract = f"sudo_{identities[2]}_evidence_v4"
    priority_counts = Counter(record["quality_priority"] for record in records.values())
    retry_path.write_text(json.dumps({
        "rationale_contract": output_contract,
        "quality_check": POLICY,
        "max_evidence_words": args.max_evidence_words,
        "accepted_input": str(args.accepted),
        "review_input": str(args.review),
        "converted_existing_accepted": converted_accepted,
        "recovered_from_review": converted_review,
        "accepted_total": len(records),
        "priority_policy": PRIORITY_POLICY,
        "priority_counts": dict(sorted(priority_counts.items())),
        "expected_count": args.expected_count,
        "unprocessed_count": len(expected_ids - observed_ids),
        "retry_count": len(retry_ids),
        "retry_ids": retry_ids,
        "remaining_reasons": dict(sorted(reasons.items())),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"V4 accepted: {len(records)} | recovered review: {converted_review} | retry: {len(retry_ids)}")
    print("Output:", args.output)
    print("Retry IDs:", retry_path)


if __name__ == "__main__":
    main()
