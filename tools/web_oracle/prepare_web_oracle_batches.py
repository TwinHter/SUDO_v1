#!/usr/bin/env python3
"""Prepare 420 SUDO Validation pairs into manual Web LLM batches (ChatGPT Web / Gemini Web).

Strictly uses ONLY the Validation split (420 pairs, 42 reviewers) for batch files,
and 2 fixed Train pairs for the few-shot prompt. Never exports Test data, Gold labels,
reviewer IDs, rating columns, or Teacher evidence into batch input files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

ASPECTS = ["appearance", "aroma", "palate", "taste"]
NUM_TO_SEM = {1: "R1", -1: "R2", 0: "SAME", None: "MISSING"}
FORBIDDEN_FILE_TOKEN = "beer-com-sentences"


def signature(obj: Any) -> str:
    """Exact SUDO sample_hash helper (matches student workers 100%)."""
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:16]


def numeric_gold(value: Any) -> int | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        fval = float(value)
        if math.isnan(fval):
            return None
        ival = int(fval)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid gold label value: {value!r}") from exc
    if ival == 2:
        return None
    if ival not in (1, -1, 0):
        raise ValueError(f"Invalid gold label value: {value!r}")
    return ival


def render_gold_line(row: dict[str, Any]) -> str:
    return " ".join(f"{a}={NUM_TO_SEM[numeric_gold(row[a])]}" for a in ASPECTS)


def compute_sample_hash(row: dict[str, Any]) -> str:
    return signature(
        {
            "r1": row["reviewText_1"],
            "r2": row["reviewText_2"],
            "labels": [numeric_gold(row[a]) for a in ASPECTS],
        }
    )


def find_dataset_dir(explicit_path: str | None) -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    candidates: list[Path] = []
    if explicit_path:
        p = Path(explicit_path)
        if FORBIDDEN_FILE_TOKEN in str(p):
            raise ValueError(f"Forbidden dataset path: {p}")
        candidates.append(p)
    else:
        candidates.extend(
            [
                repo_root / "data-training",
                repo_root / "data" / "sudo" / "data" / "reviews",
                repo_root / "distillation" / "track_1_data_upload" / "data",
            ]
        )

    for cand in candidates:
        if not cand.exists():
            continue
        if cand.is_dir():
            val_csv = cand / "beer-com-reviews_validation.csv"
            train_csv = cand / "beer-com-reviews_train.csv"
            if val_csv.exists() and train_csv.exists():
                return cand
            # Search one level deeper if user passed a parent directory
            for sub in sorted(cand.rglob("beer-com-reviews_validation.csv")):
                if FORBIDDEN_FILE_TOKEN in str(sub):
                    continue
                if (sub.parent / "beer-com-reviews_train.csv").exists():
                    return sub.parent

    raise FileNotFoundError(
        "Could not locate beer-com-reviews_validation.csv and beer-com-reviews_train.csv. "
        "Pass --dataset-path pointing to the directory containing them."
    )


def load_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    if FORBIDDEN_FILE_TOKEN in str(csv_path):
        raise ValueError(f"Refusing to read forbidden file: {csv_path}")
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"profileName", "reviewText_1", "reviewText_2", *ASPECTS}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required columns in {csv_path}: {sorted(missing)}")
        return list(reader)


def _trim_fewshot_text(text: str, max_chars: int = 420) -> str:
    clean = " ".join(str(text or "").split())
    if len(clean) <= max_chars:
        return clean
    # Trim cleanly at sentence boundary if possible
    cut = clean[:max_chars]
    last_dot = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if last_dot >= int(max_chars * 0.65):
        return cut[: last_dot + 1]
    return cut.rsplit(" ", 1)[0] + "..."


# Curated text-consistent, Teacher-GPT0611 high-priority Train pairs:
# - train_id=45: appearance=SAME aroma=R1 palate=MISSING taste=R1
# - train_id=95: appearance=R2 aroma=SAME palate=R2 taste=R1
DEFAULT_CLEAN_FEWSHOT_TRAIN_IDS = (45, 95)


def select_fixed_fewshot_pairs(
    train_rows: list[dict[str, str]],
    seed: int = 42,
    explicit_train_ids: tuple[int, int] | None = DEFAULT_CLEAN_FEWSHOT_TRAIN_IDS,
) -> list[dict[str, Any]]:
    """Select 2 clean, text-consistent Train pairs covering R1, R2, SAME, and MISSING (palate=MISSING)."""
    if explicit_train_ids is not None and all(0 <= i < len(train_rows) for i in explicit_train_ids):
        chosen = []
        all_vals: set[str] = set()
        revs: set[str] = set()
        for idx in explicit_train_ids:
            row = train_rows[idx]
            labs = {a: NUM_TO_SEM[numeric_gold(row[a])] for a in ASPECTS}
            all_vals.update(labs.values())
            revs.add(row["profileName"].strip())
            chosen.append((idx, row, labs))
        if {"R1", "R2", "SAME", "MISSING"}.issubset(all_vals) and len(revs) == len(explicit_train_ids):
            return [
                {
                    "demo_num": demo_num,
                    "train_id": train_idx,
                    "reviewText_1": " ".join(str(row["reviewText_1"]).split()),
                    "reviewText_2": " ".join(str(row["reviewText_2"]).split()),
                    "labels": labs,
                    "label_line": " ".join(f"{a}={labs[a]}" for a in ASPECTS),
                }
                for demo_num, (train_idx, row, labs) in enumerate(chosen, start=1)
            ]

    rng = random.Random(seed)
    pool_pal_miss: list[tuple[int, dict[str, str], dict[str, str]]] = []
    pool_rich: list[tuple[int, dict[str, str], dict[str, str]]] = []

    for idx, row in enumerate(train_rows):
        labs = {a: NUM_TO_SEM[numeric_gold(row[a])] for a in ASPECTS}
        r1_len = len(row["reviewText_1"])
        r2_len = len(row["reviewText_2"])
        if not (100 <= r1_len <= 560 and 100 <= r2_len <= 560):
            continue
        vals = set(labs.values())
        if labs["palate"] == "MISSING" and "SAME" in vals and ("R1" in vals or "R2" in vals):
            pool_pal_miss.append((idx, row, labs))
        if {"R1", "R2", "SAME"}.issubset(vals):
            pool_rich.append((idx, row, labs))

    if not pool_pal_miss or not pool_rich:
        raise RuntimeError("Failed to find suitable Train few-shot pairs covering all 4 labels.")

    rng.shuffle(pool_pal_miss)
    rng.shuffle(pool_rich)
    pool_pal_miss.sort(key=lambda x: len(x[1]["reviewText_1"]) + len(x[1]["reviewText_2"]))
    pool_rich.sort(key=lambda x: len(x[1]["reviewText_1"]) + len(x[1]["reviewText_2"]))

    ex1 = pool_pal_miss[0]
    ex1_rev = ex1[1]["profileName"].strip()
    ex1_vals = set(ex1[2].values())

    ex2 = None
    for cand in pool_rich:
        if cand[0] == ex1[0] or cand[1]["profileName"].strip() == ex1_rev:
            continue
        if {"R1", "R2", "SAME", "MISSING"}.issubset(ex1_vals | set(cand[2].values())):
            ex2 = cand
            break

    if ex2 is None:
        raise RuntimeError("Could not select 2 complementary Train few-shot pairs.")

    return [
        {
            "demo_num": demo_num,
            "train_id": train_idx,
            "reviewText_1": _trim_fewshot_text(row["reviewText_1"]),
            "reviewText_2": _trim_fewshot_text(row["reviewText_2"]),
            "labels": labs,
            "label_line": " ".join(f"{a}={labs[a]}" for a in ASPECTS),
        }
        for demo_num, (train_idx, row, labs) in enumerate([ex1, ex2], start=1)
    ]


def build_system_prompt(fewshot_pairs: list[dict[str, Any]], batch_size: int) -> str:
    ex1, ex2 = fewshot_pairs
    return f"""You are an expert annotator for the SUDO implicit comparative opinion mining benchmark (same-user beer review pairs).

For each pair (Review 1 vs Review 2), judge the reviewer's implicit preference on 4 aspects:
- appearance: color, clarity, head/foam, retention, lacing
- aroma: smell, nose, scent
- palate: mouthfeel, body, carbonation, texture, finish feel
- taste: flavor, sweetness, bitterness, balance, aftertaste

Label definitions (strictly use ONLY these 4 tokens):
- R1: Review 1 is clearly preferred over Review 2 on this aspect.
- R2: Review 2 is clearly preferred over Review 1 on this aspect.
- SAME: BOTH reviews contain explicit information on this aspect, AND their evaluation is comparable OR there is no clear basis to establish a preference (e.g., neutral/purely descriptive notes or different styles without a winner).
- MISSING: At least ONE review lacks explicit information about this aspect.

Important rules:
- Do NOT infer palate from taste/aroma, and do NOT treat general overall/drinkability comments (e.g., "easy to drink", "great beer") as evidence for appearance, aroma, or palate.
- A longer review or stronger aroma/flavor intensity does NOT imply preference.
- Judge strictly from evaluative cues in the two texts.
- Do NOT search the web or use external knowledge/ratings.

Fixed Examples:

Example 1:
Review 1:
{ex1['reviewText_1']}

Review 2:
{ex1['reviewText_2']}

Output:
ID=EX1 | {ex1['label_line']}

Example 2:
Review 1:
{ex2['reviewText_1']}

Review 2:
{ex2['reviewText_2']}

Output:
ID=EX2 | {ex2['label_line']}

STRICT OUTPUT FORMAT (anti-truncation):
- Return ONLY ONE plain-text code block (```text ... ```), with NO commentary before or after it.
- Output EXACTLY one line per input pair in the exact input ID order, with NO skipped pairs:
ID=<id> | appearance=<R1|R2|SAME|MISSING> aroma=<R1|R2|SAME|MISSING> palate=<R1|R2|SAME|MISSING> taste=<R1|R2|SAME|MISSING>
- On the final line inside the code block, output:
COUNT=<total number of pair lines output>
"""


def build_quick_paste_instruction(system_prompt: str, batch_size: int) -> str:
    return (
        system_prompt.rstrip()
        + "\n\n"
        + "Read ALL pairs in the attached file and output one line for every pair inside a single code block following the exact format above.\n"
    )


def format_pair_block(pair_id: int, review_1: str, review_2: str) -> str:
    return (
        f"=== PAIR ID={pair_id} ===\n"
        f"Review 1:\n{review_1}\n\n"
        f"Review 2:\n{review_2}\n"
    )


def format_batch_text(
    batch_idx: int,
    total_batches: int,
    direction: str,
    pairs: list[tuple[int, str, str]],
) -> str:
    start_id = pairs[0][0]
    end_id = pairs[-1][0]
    count = len(pairs)
    header = (
        f"# SUDO Val Batch {batch_idx:02d}/{total_batches:02d} ({direction}) — "
        f"{count} pairs (IDs: {start_id}..{end_id})\n"
        f"Return exactly {count} lines in a single code block using the exact format from the instructions.\n\n"
    )
    body = "\n".join(format_pair_block(pid, r1, r2) for pid, r1, r2 in pairs)
    return header + body


def write_docx_file(text: str, out_path: Path) -> None:
    import docx  # type: ignore

    doc = docx.Document()
    for block in text.split("\n\n"):
        doc.add_paragraph(block)
    doc.save(str(out_path))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare 420 SUDO Validation pairs into Web LLM batches."
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=None,
        help="Path to directory containing beer-com-reviews_validation.csv and beer-com-reviews_train.csv.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="tools/web_oracle/batches",
        help="Output directory for prompts, batches, and val_manifest.json.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=30,
        help="Number of validation pairs per batch file (default: 30 -> 14 batches).",
    )
    parser.add_argument(
        "--export-docx",
        action="store_true",
        help="Optionally also export .docx batch files if python-docx is installed.",
    )
    parser.add_argument(
        "--fewshot-seed",
        type=int,
        default=42,
        help="Deterministic seed for selecting 2 Train few-shot pairs (default: 42).",
    )
    args = parser.parse_args()

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")

    dataset_dir = find_dataset_dir(args.dataset_path)
    val_csv = dataset_dir / "beer-com-reviews_validation.csv"
    train_csv = dataset_dir / "beer-com-reviews_train.csv"

    val_rows = load_csv_rows(val_csv)
    train_rows = load_csv_rows(train_csv)

    if len(val_rows) != 420:
        raise ValueError(f"Expected 420 validation pairs, found {len(val_rows)} in {val_csv}")

    reviewers = {r["profileName"].strip() for r in val_rows}
    if len(reviewers) != 42:
        raise ValueError(f"Expected 42 validation reviewers, found {len(reviewers)}")

    # Verify zero reviewer overlap with train
    train_reviewers = {r["profileName"].strip() for r in train_rows}
    overlap = reviewers & train_reviewers
    if overlap:
        raise ValueError(f"Reviewer leakage detected between train and val: {sorted(overlap)[:5]}")

    fewshot_pairs = select_fixed_fewshot_pairs(train_rows, seed=args.fewshot_seed)

    out_dir = Path(args.out_dir)
    fwd_dir = out_dir / "batches_fwd"
    swp_dir = out_dir / "batches_swp"
    fwd_dir.mkdir(parents=True, exist_ok=True)
    swp_dir.mkdir(parents=True, exist_ok=True)

    can_export_docx = False
    if args.export_docx:
        try:
            import docx  # noqa: F401

            can_export_docx = True
            (out_dir / "batches_fwd_docx").mkdir(parents=True, exist_ok=True)
            (out_dir / "batches_swp_docx").mkdir(parents=True, exist_ok=True)
        except ImportError:
            print("[WARN] --export-docx requested, but python-docx is not installed. Skipping .docx export.")

    system_prompt = build_system_prompt(fewshot_pairs, batch_size=args.batch_size)
    (out_dir / "WEB_SYSTEM_PROMPT.txt").write_text(system_prompt, encoding="utf-8")

    quick_paste = build_quick_paste_instruction(system_prompt, batch_size=args.batch_size)
    (out_dir / "QUICK_PASTE_INSTRUCTION.txt").write_text(quick_paste, encoding="utf-8")

    total_batches = math.ceil(len(val_rows) / args.batch_size)
    manifest_rows: list[dict[str, Any]] = []

    for b_idx in range(1, total_batches + 1):
        start = (b_idx - 1) * args.batch_size
        end = min(start + args.batch_size, len(val_rows))
        chunk = val_rows[start:end]

        fwd_pairs: list[tuple[int, str, str]] = []
        swp_pairs: list[tuple[int, str, str]] = []
        fwd_filename = f"val_fwd_batch_{b_idx:02d}.txt"
        swp_filename = f"val_swp_batch_{b_idx:02d}.txt"

        for offset, raw in enumerate(chunk):
            pair_id = start + offset
            r1 = raw["reviewText_1"]
            r2 = raw["reviewText_2"]
            fwd_pairs.append((pair_id, r1, r2))
            swp_pairs.append((pair_id, r2, r1))

            gold_str = render_gold_line(raw)
            manifest_rows.append(
                {
                    "id": pair_id,
                    "sample_hash": compute_sample_hash(raw),
                    "reviewer": raw["profileName"].strip(),
                    "gold": gold_str,
                    "gold_labels": {a: NUM_TO_SEM[numeric_gold(raw[a])] for a in ASPECTS},
                    "batch_id": b_idx,
                    "batch_file_fwd": f"batches_fwd/{fwd_filename}",
                    "batch_file_swp": f"batches_swp/{swp_filename}",
                    "reviewText_1": r1,
                    "reviewText_2": r2,
                }
            )

        fwd_text = format_batch_text(b_idx, total_batches, "FWD", fwd_pairs)
        swp_text = format_batch_text(b_idx, total_batches, "SWP", swp_pairs)

        (fwd_dir / fwd_filename).write_text(fwd_text, encoding="utf-8")
        (swp_dir / swp_filename).write_text(swp_text, encoding="utf-8")

        if can_export_docx:
            write_docx_file(fwd_text, out_dir / "batches_fwd_docx" / f"val_fwd_batch_{b_idx:02d}.docx")
            write_docx_file(swp_text, out_dir / "batches_swp_docx" / f"val_swp_batch_{b_idx:02d}.docx")

    manifest = {
        "split": "validation",
        "dataset_dir": str(dataset_dir),
        "pair_count": len(manifest_rows),
        "reviewer_count": len(reviewers),
        "batch_size": args.batch_size,
        "num_batches": total_batches,
        "fewshot_train_ids": [ex["train_id"] for ex in fewshot_pairs],
        "rows": manifest_rows,
    }
    (out_dir / "val_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        f"[OK] Prepared {len(manifest_rows)} Validation pairs ({len(reviewers)} reviewers) "
        f"into {total_batches} FWD + {total_batches} SWP batches under {out_dir}"
    )
    print(f"     Few-shot Train IDs: {[ex['train_id'] for ex in fewshot_pairs]}")
    print(f"     Prompt: {out_dir / 'WEB_SYSTEM_PROMPT.txt'}")
    print(f"     Quick-paste: {out_dir / 'QUICK_PASTE_INSTRUCTION.txt'}")
    print(f"     Manifest: {out_dir / 'val_manifest.json'}")


if __name__ == "__main__":
    main()
