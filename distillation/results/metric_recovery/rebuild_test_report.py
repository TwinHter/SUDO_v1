#!/usr/bin/env python3
"""Tính lại báo cáo test Student theo metric baseline ba lớp SUDO."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable


ASPECTS = ["appearance", "aroma", "palate", "taste"]
CLASSES = [1, -1, 0]
SEMANTIC = {"R1": 1, "R2": -1, "SAME": 0, "MISSING": None}
DISPLAY = {1: "R1 / 1", -1: "R2 / -1", 0: "SAME / 0", None: "MISSING / null"}
INVALID = "INVALID"


def numeric_label(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "nan", "none", "null", "missing"}:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Gold label không hợp lệ: {value!r}") from exc
    if math.isnan(number) or number == 2:
        return None
    if not number.is_integer() or int(number) not in CLASSES:
        raise ValueError(f"Gold label không hợp lệ: {value!r}")
    return int(number)


def convert_output_label(value: Any, label_format: str) -> int | None | str:
    if value is None:
        return None
    text = str(value).strip()
    if label_format == "semantic":
        return SEMANTIC.get(text.upper(), INVALID)
    if text.lower() in {"null", "none", "missing", "2"}:
        return None
    try:
        value_int = int(text)
    except ValueError:
        return INVALID
    return value_int if value_int in CLASSES else INVALID


def parse_output(value: Any, label_format: str) -> dict[str, int | None | str]:
    """Parser giống Student cũ: đủ bốn aspect, đúng thứ tự, ở dòng đầu."""
    if isinstance(value, dict):
        if list(value) != ASPECTS and set(value) != set(ASPECTS):
            return {aspect: INVALID for aspect in ASPECTS}
        parsed = {aspect: convert_output_label(value.get(aspect), label_format) for aspect in ASPECTS}
        if any(item == INVALID for item in parsed.values()):
            return {aspect: INVALID for aspect in ASPECTS}
        return parsed

    raw = str(value or "")
    first = raw.split("<WHY>", 1)[0].splitlines()[0].strip() if raw.strip() else ""
    token = r"(R1|R2|SAME|MISSING)" if label_format == "semantic" else r"(-1|1|0|null|none|2)"
    pattern = re.compile(
        r"(appearance|aroma|palate|taste)\s*(?:=|:|\s)\s*" + token + r"(?=\s|$)",
        re.IGNORECASE,
    )
    pairs = pattern.findall(first)
    if len(pairs) != 4 or [aspect.lower() for aspect, _ in pairs] != ASPECTS:
        return {aspect: INVALID for aspect in ASPECTS}
    parsed = {aspect.lower(): convert_output_label(label, label_format) for aspect, label in pairs}
    if any(item == INVALID for item in parsed.values()):
        return {aspect: INVALID for aspect in ASPECTS}
    return parsed


def baseline_prf(true: list[int | None], pred: list[int | None | str]) -> dict[str, Any]:
    """Metric chính của baseline: MISSING không phải một class."""
    if len(true) != len(pred):
        raise ValueError("Số gold và prediction không bằng nhau.")
    tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)
    missing_matches = missing_false_positives = raw_correct = 0
    invalid_count = sum(value == INVALID for value in pred)

    for gold, raw_prediction in zip(true, pred):
        if raw_prediction == gold:
            raw_correct += 1
        prediction = None if raw_prediction == INVALID else raw_prediction
        if gold is None and prediction is None:
            missing_matches += 1
        elif gold == prediction:
            tp[gold] += 1
        elif gold in CLASSES and prediction is None:
            fn[gold] += 1
        elif gold is None and prediction in CLASSES:
            fp[prediction] += 1
            missing_false_positives += 1
        elif gold in CLASSES and prediction in CLASSES:
            fn[gold] += 1
            fp[prediction] += 1

    total = len(true)
    total_tp = sum(tp[label] for label in CLASSES)
    total_fp = sum(fp[label] for label in CLASSES)
    total_fn = sum(fn[label] for label in CLASSES)
    micro_precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    micro_recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall
        else 0.0
    )

    per_class = []
    for label in CLASSES:
        precision = tp[label] / (tp[label] + fp[label]) if tp[label] + fp[label] else 0.0
        recall = tp[label] / (tp[label] + fn[label]) if tp[label] + fn[label] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        tn = total - tp[label] - fp[label] - fn[label]
        per_class.append(
            {
                "label": DISPLAY[label],
                "support": tp[label] + fn[label],
                "tp": tp[label],
                "fp": fp[label],
                "fn": fn[label],
                "tn": tn,
                "accuracy_ovr": (tp[label] + tn) / total if total else 0.0,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )

    gold_support = sum(item["support"] for item in per_class)
    return {
        "accuracy": total_tp / gold_support if gold_support else 0.0,
        "accuracy_including_missing": raw_correct / total if total else 0.0,
        "correct_count": total_tp,
        "raw_correct_count": raw_correct,
        "support": gold_support,
        "total_label_count": total,
        "excluded_missing_match_count": missing_matches,
        "gold_missing_predicted_class_count": missing_false_positives,
        "true_positive_count": total_tp,
        "false_positive_count": total_fp,
        "false_negative_count": total_fn,
        "invalid_label_count": invalid_count,
        "precision_micro": micro_precision,
        "recall_micro": micro_recall,
        "f1_micro": micro_f1,
        "precision_macro_class": sum(item["precision"] for item in per_class) / len(CLASSES),
        "recall_macro_class": sum(item["recall"] for item in per_class) / len(CLASSES),
        "f1_macro_class": sum(item["f1"] for item in per_class) / len(CLASSES),
        "precision_weighted": (
            sum(item["precision"] * item["support"] for item in per_class) / gold_support
            if gold_support
            else 0.0
        ),
        "recall_weighted": (
            sum(item["recall"] * item["support"] for item in per_class) / gold_support
            if gold_support
            else 0.0
        ),
        "f1_weighted": (
            sum(item["f1"] * item["support"] for item in per_class) / gold_support
            if gold_support
            else 0.0
        ),
        "per_class": per_class,
    }


def score(gold: list[dict[str, int | None]], pred: list[dict[str, int | None | str]]) -> dict[str, Any]:
    if len(gold) != len(pred):
        raise ValueError(f"Số pair không khớp: gold={len(gold)}, prediction={len(pred)}")
    overall = baseline_prf(
        [row[aspect] for row in gold for aspect in ASPECTS],
        [row[aspect] for row in pred for aspect in ASPECTS],
    )
    per_aspect = {
        aspect: baseline_prf(
            [row[aspect] for row in gold],
            [row[aspect] for row in pred],
        )
        for aspect in ASPECTS
    }
    for metric in ["precision", "recall", "f1"]:
        overall[f"{metric}_macro_aspect"] = sum(
            result[f"{metric}_macro_class"] for result in per_aspect.values()
        ) / len(ASPECTS)
    overall["per_aspect"] = per_aspect
    overall["pair_count"] = len(gold)
    overall["pair_exact_match_accuracy"] = (
        sum(gold_row == pred_row for gold_row, pred_row in zip(gold, pred)) / len(gold) if gold else 0.0
    )
    overall["invalid_count"] = sum(
        any(value == INVALID for value in row.values()) for row in pred
    )
    return overall


def sample_hash(row: dict[str, Any]) -> str:
    value = {
        "r1": str(row.get("reviewText_1") or ""),
        "r2": str(row.get("reviewText_2") or ""),
        "labels": [numeric_label(row.get(aspect)) for aspect in ASPECTS],
    }
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:16]


def find_csv(path: Path) -> Path | None:
    if path.is_file() and path.suffix.lower() == ".csv":
        return path
    if not path.is_dir():
        return None
    preferred = [
        path / "beer-com-reviews_test.csv",
        path / "reviews" / "beer-com-reviews_test.csv",
        path / "data" / "reviews" / "beer-com-reviews_test.csv",
    ]
    for candidate in preferred:
        if candidate.is_file():
            return candidate
    matches = list(path.rglob("*reviews*test*.csv"))
    return matches[0] if len(matches) == 1 else None


def load_test_rows(dataset: str | None) -> tuple[list[dict[str, Any]], str]:
    local_default = Path(__file__).resolve().parents[2] / "data/sudo/data/reviews/beer-com-reviews_test.csv"
    candidate = Path(dataset).expanduser() if dataset else local_default
    csv_path = find_csv(candidate) if candidate.exists() else None
    if csv_path:
        with csv_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        return rows, str(csv_path)

    if not dataset:
        raise FileNotFoundError(
            "Không tìm thấy test CSV mặc định. Hãy truyền --dataset tới CSV hoặc dataset SUDO."
        )
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Đường dẫn không phải CSV. Cài `datasets` hoặc truyền trực tiếp test CSV bằng --dataset."
        ) from exc
    loaded = load_dataset(dataset)
    if "test" not in loaded:
        raise KeyError(f"Dataset không có split test: {list(loaded)}")
    return [dict(row) for row in loaded["test"]], dataset


def infer_label_format(payload: Any, predictions: list[Any], requested: str) -> str:
    if requested != "auto":
        return requested
    if isinstance(payload, dict) and payload.get("label_format") in {"semantic", "numeric"}:
        return payload["label_format"]
    sample = " ".join(str(value) for value in predictions[:20]).upper()
    if re.search(r"\b(R1|R2|SAME|MISSING)\b", sample):
        return "semantic"
    if re.search(r"(?:^|[=:\s])(?:-1|0|1|null|none|2)(?=\s|$)", sample, re.IGNORECASE):
        return "numeric"
    raise ValueError("Không suy ra được label format; dùng --label-format semantic hoặc numeric.")


def unpack_payload(payload: Any) -> tuple[list[Any], list[Any] | None, list[str] | None]:
    if isinstance(payload, list):
        if payload and all(isinstance(item, dict) and "prediction" in item for item in payload):
            predictions = [item["prediction"] for item in payload]
            gold = [item.get("gold") for item in payload]
            return predictions, gold if all(item is not None for item in gold) else None, None
        return payload, None, None
    if not isinstance(payload, dict):
        raise TypeError("JSON phải là object hoặc list.")
    if isinstance(payload.get("records"), list):
        records = payload["records"]
        predictions = [item["prediction"] for item in records]
        gold = [item.get("gold") for item in records]
        return predictions, gold if all(item is not None for item in gold) else None, payload.get("sample_hashes")
    predictions = payload.get("predictions")
    if not isinstance(predictions, list):
        raise KeyError("Không tìm thấy list `predictions` trong JSON.")
    gold = next(
        (payload[key] for key in ["gold", "golds", "gold_labels", "targets"] if isinstance(payload.get(key), list)),
        None,
    )
    hashes = payload.get("sample_hashes") if isinstance(payload.get("sample_hashes"), list) else None
    return predictions, gold, hashes


def prepare_data(
    input_path: Path,
    dataset: str | None,
    requested_format: str,
    skip_hash_check: bool,
) -> tuple[list[dict[str, int | None]], list[dict[str, int | None | str]], str, dict[str, Any]]:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    predictions_raw, embedded_gold, expected_hashes = unpack_payload(payload)
    label_format = infer_label_format(payload, predictions_raw, requested_format)
    predictions = [parse_output(value, label_format) for value in predictions_raw]

    metadata = {"dataset_source": "gold embedded in prediction JSON", "hash_status": "not applicable"}
    if embedded_gold is not None:
        gold = [parse_output(value, label_format) for value in embedded_gold]
        if any(any(value == INVALID for value in row.values()) for row in gold):
            raise ValueError("Có gold label trong JSON không parse được.")
    else:
        rows, source = load_test_rows(dataset)
        gold = [{aspect: numeric_label(row.get(aspect)) for aspect in ASPECTS} for row in rows]
        metadata["dataset_source"] = source
        if expected_hashes is not None:
            actual_hashes = [sample_hash(row) for row in rows]
            if len(expected_hashes) != len(actual_hashes):
                raise ValueError(
                    f"Số sample_hash khác dataset: JSON={len(expected_hashes)}, dataset={len(actual_hashes)}"
                )
            mismatches = [i for i, (left, right) in enumerate(zip(expected_hashes, actual_hashes)) if left != right]
            metadata["hash_status"] = f"matched {len(actual_hashes)}/{len(actual_hashes)}"
            if mismatches:
                metadata["hash_status"] = f"mismatch {len(mismatches)}/{len(actual_hashes)}"
                if not skip_hash_check:
                    raise ValueError(
                        f"Dataset hoặc thứ tự test không khớp sample_hash tại indices {mismatches[:10]}. "
                        "Chỉ dùng --skip-hash-check nếu đã tự xác minh dữ liệu."
                    )
        else:
            metadata["hash_status"] = "prediction JSON không có sample_hashes"

    if len(gold) != len(predictions):
        raise ValueError(f"Số pair không khớp: gold={len(gold)}, prediction={len(predictions)}")
    metadata.update(
        {
            "input": str(input_path),
            "label_format": label_format,
            "pair_count": len(gold),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "metric_policy": "baseline_three_class_v1",
        }
    )
    return gold, predictions, label_format, metadata


def format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return html.escape(str(value))


def table(headers: list[str], rows: Iterable[Iterable[Any]], css_class: str = "") -> str:
    head = "".join(f"<th>{html.escape(header)}</th>" for header in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{format_value(value)}</td>" for value in row) + "</tr>" for row in rows
    )
    return f'<div class="table-wrap"><table class="{css_class}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def label_text(value: int | None | str) -> str:
    return "INVALID" if value == INVALID else DISPLAY[value]


def confusion_rows(
    gold: list[dict[str, int | None]], pred: list[dict[str, int | None | str]], aspect: str | None = None
) -> tuple[list[str], list[list[Any]]]:
    labels: list[int | None | str] = [1, -1, 0, None, INVALID]
    count = defaultdict(int)
    aspects = [aspect] if aspect else ASPECTS
    for gold_row, pred_row in zip(gold, pred):
        for name in aspects:
            count[(gold_row[name], pred_row[name])] += 1
    headers = ["Gold \\ Prediction"] + [label_text(value) for value in labels]
    rows = [[label_text(gold_label)] + [count[(gold_label, pred_label)] for pred_label in labels] for gold_label in labels[:-1]]
    return headers, rows


def render_report(
    metric: dict[str, Any],
    gold: list[dict[str, int | None]],
    pred: list[dict[str, int | None | str]],
    metadata: dict[str, Any],
    title: str,
) -> str:
    scopes = [("Overall", metric)] + [(aspect, metric["per_aspect"][aspect]) for aspect in ASPECTS]
    score_headers = [
        "Scope", "Gold scored", "All labels", "Accuracy (gold non-missing)", "Accuracy incl. missing",
        "Micro P", "Micro R", "Micro F1", "Macro P", "Macro R", "Macro F1",
        "Missing–missing", "Missing FP", "Invalid labels",
    ]
    score_rows = [
        [
            name, result["support"], result["total_label_count"], result["accuracy"],
            result["accuracy_including_missing"], result["precision_micro"], result["recall_micro"],
            result["f1_micro"], result["precision_macro_class"], result["recall_macro_class"],
            result["f1_macro_class"], result["excluded_missing_match_count"],
            result["gold_missing_predicted_class_count"], result["invalid_label_count"],
        ]
        for name, result in scopes
    ]
    class_headers = ["Scope", "Class", "Support", "TP", "FP", "FN", "TN", "OVR accuracy", "Precision", "Recall", "F1"]
    class_rows = [
        [name, item["label"], item["support"], item["tp"], item["fp"], item["fn"], item["tn"],
         item["accuracy_ovr"], item["precision"], item["recall"], item["f1"]]
        for name, result in scopes for item in result["per_class"]
    ]
    average_rows = [
        ["Micro", metric["precision_micro"], metric["recall_micro"], metric["f1_micro"]],
        ["Macro class", metric["precision_macro_class"], metric["recall_macro_class"], metric["f1_macro_class"]],
        ["Macro aspect", metric["precision_macro_aspect"], metric["recall_macro_aspect"], metric["f1_macro_aspect"]],
        ["Weighted", metric["precision_weighted"], metric["recall_weighted"], metric["f1_weighted"]],
    ]
    invalid_indices = [i for i, row in enumerate(pred) if any(value == INVALID for value in row.values())]
    error_rows = []
    for i, (gold_row, pred_row) in enumerate(zip(gold, pred)):
        wrong = [aspect for aspect in ASPECTS if gold_row[aspect] != pred_row[aspect]]
        if wrong:
            error_rows.append([
                i,
                ", ".join(wrong),
                " | ".join(f"{a}={label_text(gold_row[a])}" for a in ASPECTS),
                " | ".join(f"{a}={label_text(pred_row[a])}" for a in ASPECTS),
            ])
        if len(error_rows) >= 30:
            break

    overall_confusion = table(*confusion_rows(gold, pred), css_class="matrix")
    aspect_confusions = "".join(
        f"<details><summary>{html.escape(aspect)}</summary>{table(*confusion_rows(gold, pred, aspect), css_class='matrix')}</details>"
        for aspect in ASPECTS
    )
    source_rows = [[key, value] for key, value in metadata.items()]
    cards = [
        ("Macro-class F1", metric["f1_macro_class"]),
        ("Micro F1", metric["f1_micro"]),
        ("Accuracy", metric["accuracy"]),
        ("Pair exact match", metric["pair_exact_match_accuracy"]),
        ("Invalid pairs", metric["invalid_count"]),
        ("Pairs", metric["pair_count"]),
    ]
    cards_html = "".join(
        f'<div class="card"><span>{html.escape(name)}</span><strong>{format_value(value)}</strong></div>'
        for name, value in cards
    )
    return f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root{{--bg:#f5f7fb;--panel:#fff;--ink:#172033;--muted:#61708a;--line:#dfe5ef;--accent:#1f6feb}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,-apple-system,sans-serif}}
main{{max-width:1500px;margin:auto;padding:28px}}h1{{margin:0 0 6px;font-size:28px}}h2{{margin-top:30px}}p.note{{color:var(--muted);max-width:1050px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:22px 0}}.card{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:15px}}.card span{{display:block;color:var(--muted)}}.card strong{{font-size:24px}}
.panel{{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:18px;margin:16px 0}}.table-wrap{{overflow:auto}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{border-bottom:1px solid var(--line);padding:8px 10px;text-align:right;white-space:nowrap}}th:first-child,td:first-child{{text-align:left}}th{{background:#f0f4fa;position:sticky;top:0}}.matrix td,.matrix th{{text-align:center}}details{{margin:10px 0}}summary{{cursor:pointer;font-weight:650;color:var(--accent)}}code{{background:#eef2f7;padding:2px 5px;border-radius:4px}}
</style></head><body><main>
<h1>{html.escape(title)}</h1>
<p class="note">Báo cáo được tính lại từ prediction đã lưu, không chạy inference. Metric chính theo baseline chỉ có ba lớp R1/R2/SAME. MISSING không phải class; gold thật → prediction missing tạo FN, gold missing → prediction thật tạo FP, và missing–missing không tạo TP. TP/FP/FN/TN bên dưới dùng one-vs-rest, trong đó MISSING là negative.</p>
<div class="cards">{cards_html}</div>
<section class="panel"><h2>Overall và từng aspect</h2>{table(score_headers, score_rows)}</section>
<section class="panel"><h2>TP / FP / FN / TN theo từng lớp</h2>{table(class_headers, class_rows)}</section>
<section class="panel"><h2>Các kiểu trung bình</h2>{table(["Average", "Precision", "Recall", "F1"], average_rows)}</section>
<section class="panel"><h2>Confusion matrix tổng</h2>{overall_confusion}<h3>Theo aspect</h3>{aspect_confusions}</section>
<section class="panel"><h2>Tối đa 30 pair sai đầu tiên</h2>{table(["Index", "Wrong aspects", "Gold", "Prediction"], error_rows) if error_rows else '<p>Không có pair sai.</p>'}<p>Invalid indices: {html.escape(str(invalid_indices[:100]))}{' …' if len(invalid_indices)>100 else ''}</p></section>
<section class="panel"><h2>Nguồn và kiểm tra dữ liệu</h2>{table(["Field", "Value"], source_rows)}</section>
</main></body></html>"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Tính lại HTML test report theo metric baseline ba lớp từ test_predictions.json cũ."
    )
    parser.add_argument("input", type=Path, help="File test_predictions.json")
    parser.add_argument("-o", "--output", type=Path, help="HTML output; mặc định nằm cạnh input")
    parser.add_argument(
        "--dataset",
        help="Test CSV, thư mục chứa CSV, hoặc dataset path cho datasets.load_dataset().",
    )
    parser.add_argument("--label-format", choices=["auto", "semantic", "numeric"], default="auto")
    parser.add_argument("--skip-hash-check", action="store_true", help="Bỏ chặn khi sample_hash không khớp.")
    parser.add_argument("--title", default="SUDO Student — Corrected Test Report")
    args = parser.parse_args(argv)

    input_path = args.input.expanduser().resolve()
    if not input_path.is_file():
        parser.error(f"Không tìm thấy input: {input_path}")
    output_path = (
        args.output.expanduser().resolve()
        if args.output
        else input_path.with_name(input_path.stem + "_corrected_baseline_metrics.html")
    )
    gold, predictions, _, metadata = prepare_data(
        input_path, args.dataset, args.label_format, args.skip_hash_check
    )
    metric = score(gold, predictions)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        render_report(metric, gold, predictions, metadata, args.title), encoding="utf-8"
    )
    print(f"Pairs: {metric['pair_count']} | invalid: {metric['invalid_count']}")
    print(
        f"micro F1={metric['f1_micro']:.4f} | macro-class F1={metric['f1_macro_class']:.4f} "
        f"| macro-aspect F1={metric['f1_macro_aspect']:.4f}"
    )
    print(f"Đã tạo: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
