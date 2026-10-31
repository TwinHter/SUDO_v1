#!/usr/bin/env python3
"""Recover valid grounded Teacher evidence rejected by older validators.

The original files are never modified. Existing accepted rows are copied, and a
    needs-review row is promoted only when it passes the current deterministic
    format, EOS, target-leakage, word-limit, grounding, and gold-aware
    NONE|NONE checks. Source-grounded wording such as "better" is allowed.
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
    r"\s*\|\s*Review\s*2\s*:\s*(.*?)\s*",
    re.I,
)
LABEL_RE = re.compile(
    r"(?<![A-Za-z0-9_])(R1|R2|SAME|MISSING)(?![A-Za-z0-9_])", re.I
)
VERDICT_RE = re.compile(
    r"\b(?:better|best|worse|preferred|preferable|winner|superior|inferior|equal|same)\b",
    re.I,
)
NUMERIC_TARGET_RE = re.compile(
    r"\b(?:appearance|aroma|palate|taste)\b\s*(?:=|:|\bis\b)\s*"
    r"(?:-1|0|1|null)\b",
    re.I,
)


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc


def normalize_grounding_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    value = "".join(
        " " if unicodedata.category(char).startswith("P") else char for char in value
    )
    return " ".join(value.split())


def is_grounded(span: str, source: str) -> bool:
    span_norm = normalize_grounding_text(span)
    source_norm = normalize_grounding_text(source)
    return bool(span_norm and source_norm and f" {span_norm} " in f" {source_norm} ")


def reviews_from_prompt(prompt: str) -> tuple[str, str]:
    try:
        remainder = prompt.split("Review 1:\n", 1)[1]
        review_1, remainder = remainder.split("\n\nReview 2:\n", 1)
        if "\n\nGold labels:" in remainder:
            review_2 = remainder.split("\n\nGold labels:", 1)[0]
        else:
            review_2 = remainder.split("\n\nProvide ", 1)[0]
    except (IndexError, ValueError) as exc:
        raise ValueError("cannot parse reviews from prompt") from exc
    return review_1, review_2


def gold_relation(gold: str, aspect: str) -> str | None:
    match = re.search(
        rf"(?<![A-Za-z0-9_]){re.escape(aspect)}\s*=\s*"
        rf"(R1|R2|SAME|MISSING|-1|0|1|null)(?![A-Za-z0-9_])",
        str(gold),
        re.I,
    )
    return match.group(1).upper() if match else None


def parse_and_validate(record: dict, max_words: int) -> tuple[dict | None, str]:
    generation = record.get("generation") or {}
    if generation.get("finish_reason") != "eos":
        return None, "not_eos"
    lines = str(record.get("raw_output", "")).strip().splitlines()
    if len(lines) != len(ASPECTS):
        return None, "line_count"
    try:
        review_1, review_2 = reviews_from_prompt(record.get("prompt", ""))
    except ValueError:
        return None, "prompt_parse"

    parsed = {}
    for expected, line in zip(ASPECTS, lines):
        match = LINE_RE.fullmatch(line)
        if not match or match.group(1).lower() != expected:
            return None, "format_or_order"
        sides = {
            "review_1": match.group(2).strip(),
            "review_2": match.group(3).strip(),
        }
        for side, source in (("review_1", review_1), ("review_2", review_2)):
            value = sides[side]
            if not value:
                return None, "empty_span"
            if value.upper() == "NONE":
                continue
            if len(value.split()) > max_words:
                return None, "too_long"
            if LABEL_RE.search(value):
                return None, "label_leakage"
            if NUMERIC_TARGET_RE.search(value):
                return None, "numeric_target_leakage"
            if not is_grounded(value, source):
                return None, "ungrounded"

        both_none = all(value.upper() == "NONE" for value in sides.values())
        if both_none and gold_relation(record.get("gold", ""), expected) not in {
            "MISSING",
            "NULL",
        }:
            return None, "none_none_without_missing_gold"
        parsed[expected] = sides
    return parsed, "accepted"


def accepted_candidates(folder: Path):
    for path in sorted(folder.glob("*.jsonl")):
        name = path.name
        if name.startswith("quality_review_") or "_requests" in name or "recovered" in name:
            continue
        for record in read_jsonl(path):
            if record.get("quality_status") == "accepted":
                yield path, record


def review_candidates(folder: Path):
    for path in sorted(folder.glob("quality_review_*.jsonl")):
        for record in read_jsonl(path):
            yield path, record


def record_key(record: dict):
    return record.get("id"), record.get("prompt_hash")


def promote(record: dict, rationale: dict, source: Path) -> dict:
    generation = record.get("generation") or {}
    promoted = dict(record)
    promoted.update(
        {
            "aspects": list(ASPECTS),
            "rationale": rationale,
            "quality_status": "accepted",
            "quality_check": "format_eos_evidence_grounded_v3",
            "finish_reason": generation.get("finish_reason"),
            "input_tokens": generation.get("input_tokens"),
            "output_tokens": generation.get("output_tokens"),
            "recovered_from": source.name,
            "recovery_policy": "gold_aware_grounded_quotes_v2",
            "quality_priority": "low",
            "priority_policy": "v3_strict_first_v1",
            "priority_reasons": ["recovered_from_quality_review"],
        }
    )
    promoted.pop("problems", None)
    promoted.pop("generation", None)
    return promoted


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-evidence-words", type=int, default=10)
    args = parser.parse_args()
    folder = args.input_folder.resolve()
    output = args.output.resolve()
    if not folder.is_dir():
        raise SystemExit(f"Input folder not found: {folder}")
    if args.max_evidence_words < 1:
        raise SystemExit("--max-evidence-words must be positive")
    output.parent.mkdir(parents=True, exist_ok=True)

    records = {}
    accepted_sources = Counter()
    for source, record in accepted_candidates(folder):
        key = record_key(record)
        if key not in records:
            record = dict(record)
            record.setdefault("quality_priority", "high")
            record.setdefault("priority_policy", "v3_strict_first_v1")
            record.setdefault("priority_reasons", ["passes_native_validator"])
            records[key] = record
            accepted_sources[source.name] += 1

    original_accepted = len(records)
    rejected_reasons = Counter()
    promoted_count = 0
    review_files = set()
    for source, record in review_candidates(folder):
        review_files.add(source.name)
        key = record_key(record)
        if key in records:
            rejected_reasons["already_accepted"] += 1
            continue
        rationale, reason = parse_and_validate(record, args.max_evidence_words)
        if rationale is None:
            rejected_reasons[reason] += 1
            continue
        records[key] = promote(record, rationale, source)
        promoted_count += 1

    ordered = sorted(records.values(), key=lambda item: (int(item["id"]), item.get("prompt_hash", "")))
    with output.open("w", encoding="utf-8") as handle:
        for record in ordered:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    manifest = {
        "policy": "gold_aware_grounded_quotes_v2",
        "input_folder": str(folder),
        "output": str(output),
        "max_evidence_words": args.max_evidence_words,
        "original_accepted": original_accepted,
        "promoted_from_quality_review": promoted_count,
        "final_records": len(ordered),
        "priority_policy": "v3_strict_first_v1",
        "priority_counts": dict(sorted(Counter(
            record.get("quality_priority", "high") for record in ordered
        ).items())),
        "unique_ids": len({record["id"] for record in ordered}),
        "remaining_rejection_reasons": dict(sorted(rejected_reasons.items())),
        "accepted_sources": dict(sorted(accepted_sources.items())),
        "quality_review_files": sorted(review_files),
        "output_sha256": sha256(output),
    }
    manifest_path = output.with_suffix(".recovery.json")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"Recovered JSONL: {output}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
