#!/usr/bin/env python3
"""Gộp Teacher JSONL và shard từ một thư mục chứa các phần của cùng experiment.

Cách dùng:
    python merge_teacher_outputs.py INPUT_FOLDER
    python merge_teacher_outputs.py INPUT_FOLDER --output merged/file.jsonl

File không có hậu tố _from-* được đọc trước và được ưu tiên khi ID trùng.
Request JSONL, log, status, metrics và thư mục kết quả mặc định bị bỏ qua.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


REQUIRED_FIELDS = {
    "id",
    "sample_hash",
    "mode",
    "teacher_model",
    "label_format",
    "prompt_hash",
    "rationale_contract",
    "aspects",
    "rationale",
}
EXPERIMENT_FIELDS = (
    "mode",
    "teacher_model",
    "label_format",
    "quant_4bit",
    "rationale_contract",
)

RATIONALE_LABEL_RE = re.compile(
    r"(?<![A-Za-z0-9_])(R1|R2|SAME|MISSING)(?![A-Za-z0-9_])", re.IGNORECASE
)
RATIONALE_CONCLUSION_RE = re.compile(
    r"\b(?:better|best|preferred|preferable|preference|equal|equally|same|superior|inferior|"
    r"wins?|winner|advantage|outperforms?|stronger|weaker)\b",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge Teacher output parts from one folder."
    )
    parser.add_argument("folder", type=Path, help="Thư mục chứa output cũ và các phần chạy tiếp")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="File JSONL kết quả; mặc định: INPUT_FOLDER/merged_teacher_output/<tên canonical>.jsonl",
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=None,
        help="Tổng số record mong đợi, ví dụ 3320. Nếu bỏ qua, script dùng request JSONL khi có.",
    )
    return parser.parse_args()


def teacher_output_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise NotADirectoryError(f"Không tìm thấy thư mục: {folder}")
    files = []
    for path in folder.rglob("teacher_*.jsonl"):
        if "merged_teacher_output" in path.relative_to(folder).parts[:-1]:
            continue
        name = path.name
        if name.endswith("_requests.jsonl") or name.startswith("teacher_requests"):
            continue
        files.append(path)
    return sorted(files, key=lambda path: ("_from-" in path.name, str(path)))


def request_files(folder: Path) -> list[Path]:
    return sorted(folder.rglob("teacher_*_requests.jsonl"))


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield line_number, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSON lỗi tại {path}:{line_number}: {exc}") from exc


def validate_record(record: dict[str, Any], path: Path, line_number: int) -> None:
    missing = REQUIRED_FIELDS - set(record)
    if missing:
        raise ValueError(f"Thiếu field {sorted(missing)} tại {path}:{line_number}")
    if not isinstance(record["id"], int) or isinstance(record["id"], bool):
        raise ValueError(f"ID không hợp lệ tại {path}:{line_number}: {record['id']!r}")
    aspects = record["aspects"]
    rationale = record["rationale"]
    if not isinstance(aspects, list) or not aspects:
        raise ValueError(f"aspects không hợp lệ tại {path}:{line_number}")
    if not isinstance(rationale, dict) or set(rationale) != set(aspects):
        raise ValueError(f"rationale không khớp aspects tại {path}:{line_number}")
    contract = record["rationale_contract"]
    if contract in {"aspect_specific_v3", "aspect_specific_v4"}:
        expected_quality = (
            "format_eos_evidence_v2"
            if contract == "aspect_specific_v4"
            else "format_eos_v1"
        )
        max_words = 14 if contract == "aspect_specific_v4" else 35
        if (record.get('quality_status') != 'accepted' or
                record.get('quality_check') != expected_quality or
                record.get('finish_reason') != 'eos'):
            raise ValueError(
                f"Record {contract} chưa đạt kiểm tra quality/EOS tại {path}:{line_number}"
            )
        if record['mode'] == 'full' and aspects != ['appearance', 'aroma', 'palate', 'taste']:
            raise ValueError(f"Record full thiếu/sai thứ tự aspect tại {path}:{line_number}")
        for sentence in rationale.values():
            if (not isinstance(sentence, str) or not sentence.strip() or
                    sentence.strip().upper().startswith('UNSUPPORTED:') or
                    len(sentence.split()) > max_words or
                    not sentence.rstrip().rstrip('\"\'”’').endswith(('.', '!', '?'))):
                raise ValueError(f"Rationale {contract} không hợp lệ tại {path}:{line_number}")
            if contract == "aspect_specific_v4" and (
                RATIONALE_LABEL_RE.search(sentence)
                or RATIONALE_CONCLUSION_RE.search(sentence)
            ):
                raise ValueError(
                    f"Rationale v4 chứa label/kết luận tại {path}:{line_number}"
                )


def identity(record: dict[str, Any]):
    request_key = record.get("request_key")
    if record["mode"] == "hard" and request_key:
        return ("request_key", request_key)
    return ("id", record["id"])


def experiment_signature(record: dict[str, Any]):
    return tuple(record.get(field) for field in EXPERIMENT_FIELDS)


def quality_priority(record: dict[str, Any]) -> str:
    declared = record.get("quality_priority")
    if declared not in {None, "high", "low"}:
        raise ValueError(f"quality_priority không hợp lệ: {declared!r}")
    if declared:
        return declared
    return "low" if record.get("recovered_from") or record.get("recovery_policy") else "high"


def canonical_name(first_file: Path) -> str:
    stem = first_file.stem
    stem = re.sub(r"_gpu\d+$", "", stem)
    stem = re.sub(r"_from-(?:\d+|ids)$", "", stem)
    return stem + ".jsonl"


def expected_identities(folder: Path, mode: str) -> set[tuple[str, Any]]:
    expected = set()
    for path in request_files(folder):
        for _, request in read_jsonl(path):
            if mode == "hard" and request.get("request_key"):
                expected.add(("request_key", request["request_key"]))
            elif "id" in request:
                expected.add(("id", request["id"]))
    return expected


def main() -> None:
    args = parse_args()
    folder = args.folder.resolve()
    files = teacher_output_files(folder)
    if args.output:
        destination = args.output.resolve()
        if destination.exists() and destination in files:
            raise ValueError('Output đã tồn tại trong input; chọn đường dẫn riêng để giữ nguyên dữ liệu nguồn.')
    if not files:
        raise ValueError(f"Không có Teacher output JSONL trong {folder}")

    records: dict[tuple[str, Any], dict[str, Any]] = {}
    file_counts: Counter[str] = Counter()
    duplicate_count = 0
    differing_duplicate_count = 0
    duplicate_replaced_by_high = 0
    record_sources: dict[tuple[str, Any], str] = {}
    signature = None

    # Output gốc được đọc trước và thắng khi phần anchor tạo record trùng.
    for path in files:
        for line_number, record in read_jsonl(path):
            validate_record(record, path, line_number)
            current_signature = experiment_signature(record)
            if signature is None:
                signature = current_signature
            elif current_signature != signature:
                expected = dict(zip(EXPERIMENT_FIELDS, signature))
                actual = dict(zip(EXPERIMENT_FIELDS, current_signature))
                raise ValueError(
                    f"Các file không cùng experiment. Mong đợi {expected}, "
                    f"nhưng {path}:{line_number} có {actual}"
                )

            key = identity(record)
            if key in records:
                duplicate_count += 1
                old = records[key]
                if old["sample_hash"] != record["sample_hash"]:
                    raise ValueError(f"Trùng {key} nhưng sample_hash khác nhau")
                if old["prompt_hash"] != record["prompt_hash"]:
                    raise ValueError(
                        f"Trùng {key} nhưng prompt_hash khác nhau; không được trộn hai cấu hình prompt/model."
                    )
                if old != record:
                    differing_duplicate_count += 1
                if quality_priority(old) == "low" and quality_priority(record) == "high":
                    old_source = record_sources[key]
                    file_counts[old_source] -= 1
                    if file_counts[old_source] == 0:
                        del file_counts[old_source]
                    records[key] = record
                    record_sources[key] = str(path)
                    file_counts[str(path)] += 1
                    duplicate_replaced_by_high += 1
                continue

            records[key] = record
            record_sources[key] = str(path)
            file_counts[str(path)] += 1

    assert signature is not None
    mode = signature[EXPERIMENT_FIELDS.index("mode")]
    expected = expected_identities(folder, mode)
    if args.expected_count is not None:
        if args.expected_count < 0:
            raise ValueError("--expected-count phải là số không âm")
        if mode != "full":
            raise ValueError("--expected-count theo dãy ID chỉ dùng cho MODE=full")
        expected = {("id", row_id) for row_id in range(args.expected_count)}

    ordered = sorted(
        records.values(), key=lambda record: (record["id"], str(record.get("request_key") or ""))
    )
    default_output = folder / "merged_teacher_output" / canonical_name(files[0])
    output = (args.output or default_output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in ordered:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(output)

    found = set(records)
    missing = sorted(expected - found) if expected else []
    unexpected = sorted(found - expected) if expected else []
    review_records = [record for path in folder.rglob('quality_review_teacher_*.jsonl')
                      for _, record in read_jsonl(path)
                      if record.get('mode') == mode and
                      record.get('teacher_model') == ordered[0]['teacher_model'] and
                      record.get('label_format') == ordered[0]['label_format'] and
                      record.get('rationale_contract') == ordered[0]['rationale_contract']]
    review_keys = {identity(record) for record in review_records}
    unresolved = sorted(expected - found - review_keys) if expected else []
    report = {
        "output": str(output),
        "experiment": dict(zip(EXPERIMENT_FIELDS, signature)),
        "input_folder": str(folder),
        "input_files": [str(path) for path in files],
        "unique_records_written": len(ordered),
        "duplicates_ignored_from_later_input": duplicate_count,
        "duplicates_with_different_non_key_fields": differing_duplicate_count,
        "duplicates_replaced_by_high_priority": duplicate_replaced_by_high,
        "priority_policy": "v3_strict_first_v1",
        "priority_counts": dict(Counter(quality_priority(record) for record in ordered)),
        "expected_records": len(expected) if expected else None,
        "missing_count": len(missing) if expected else None,
        "missing_first_100": [value for _, value in missing[:100]],
        "unexpected_count": len(unexpected) if expected else None,
        "records_kept_per_file": dict(file_counts),
        "quality_review_unique_records": len(review_keys),
        "quality_review_overlapping_accepted": len(review_keys & found),
        "unprocessed_count": len(unresolved) if expected else None,
        "unprocessed_first_100": [value for _, value in unresolved[:100]],
        "quality_scope": (
            "Format/EOS plus deterministic length/label/conclusion rules; semantic evidence correctness has not been verified."
            if signature[EXPERIMENT_FIELDS.index("rationale_contract")] == "aspect_specific_v4"
            else "Format/EOS only; rationale correctness has not been verified."
        ),
    }
    report_path = output.with_suffix(".merge_report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Đã ghi {len(ordered)} unique records: {output}")
    print(f"Đã bỏ {duplicate_count} record trùng từ input đọc sau.")
    if expected:
        print(f"Expected: {len(expected)} | missing: {len(missing)} | unexpected: {len(unexpected)}")
        if missing:
            print("Missing IDs/request keys đầu tiên:", [value for _, value in missing[:30]])
        print(f"Quality review: {len(review_keys)} | chưa có accepted/review: {len(unresolved)}")
    else:
        print("Không tìm thấy request JSONL; dùng --expected-count để kiểm tra số lượng mong đợi.")
    print("Merge report:", report_path)


if __name__ == "__main__":
    main()
