"""Build the versioned Gold-K5 Mention-Gated Teacher dataset for Kaggle upload.

Materializes Step 2.0 (Side-Level Gold-K5 Mention Gating) into a standalone,
versioned Public Kaggle Dataset:
  nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated

Outputs in `distillation/experiments/chatgpt_teacher_enhanced_2026-11-05/k5gated_upload/`:
  1. teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl
  2. teacher_priority_selection_k5gated.json
  3. gold_k5_review_mentions.json
  4. k5_gating_audit.json
  5. dataset-metadata.json

Strictly uses Train Gold K5 graphs only (zero Validation/Test access, zero Rate columns).
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pandas as pd

from evidence_source_spans import (
    ASPECT_ORDER,
    _is_pair_aspect_missing,
    infer_gold_k5_review_mentions,
)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
TRAIN_CSV = REPO_ROOT / 'data/sudo/data/reviews/beer-com-reviews_train.csv'
RAW_TEACHER = (
    REPO_ROOT
    / 'distillation/experiments/chatgpt_teacher_enhanced_2026-11-05'
    / 'teacher-chatgpt-evidence-semantic-3320-2026-11-06.jsonl'
)
BASE_SELECTION = (
    REPO_ROOT
    / 'distillation/results/student'
    / 'student-qwen3-1.7b-v3.1.0-rationale-teacher-gpt0611-semantic-2026-11-14-complete-k1660-w1'
    / 'teacher_priority_selection.json'
)
OUT_DIR = (
    REPO_ROOT
    / 'distillation/experiments/chatgpt_teacher_enhanced_2026-11-05'
    / 'k5gated_upload'
)
KAGGLE_SLUG = 'nguyentwinhter/sudo-teacher-gpt-evidence-semantic-061126-k5gated'
K5_TEACHER_FILENAME = 'teacher-chatgpt-evidence-semantic-3320-2026-11-06-k5gated.jsonl'
K5_SELECTION_FILENAME = 'teacher_priority_selection_k5gated.json'


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode('utf-8')).hexdigest()


def format_raw_output(rationale: dict) -> str:
    return '\n'.join(
        f"{aspect}: Review 1: {rationale[aspect]['review_1']} | Review 2: {rationale[aspect]['review_2']}"
        for aspect in ASPECT_ORDER
    )


def build_k5gated_dataset(out_dir: Path = OUT_DIR) -> dict:
    if not TRAIN_CSV.is_file():
        raise FileNotFoundError(f'Missing train CSV: {TRAIN_CSV}')
    if not RAW_TEACHER.is_file():
        raise FileNotFoundError(f'Missing raw Teacher JSONL: {RAW_TEACHER}')
    if not BASE_SELECTION.is_file():
        raise FileNotFoundError(f'Missing base selection manifest: {BASE_SELECTION}')

    df = pd.read_csv(TRAIN_CSV)
    train_rows = []
    for idx, row in enumerate(df.to_dict('records')):
        row = dict(row)
        row['id'] = idx
        train_rows.append(row)

    mention_map, graph_audit = infer_gold_k5_review_mentions(train_rows)

    base_selection = json.loads(BASE_SELECTION.read_text())
    selected_ids = set(base_selection['selected_high_ids'] + base_selection['selected_low_ids'])
    base_teacher_sha = sha256_file(RAW_TEACHER)

    def _empty_counters():
        return {
            'total_records': 0,
            'records_modified': 0,
            'hallucinated_cleared_total': 0,
            'hallucinated_cleared_by_aspect': {a: 0 for a in ASPECT_ORDER},
            'hallucinated_skipped_active_gold': 0,
            'false_none_flagged_total': 0,
            'false_none_flagged_by_aspect': {a: 0 for a in ASPECT_ORDER},
            'false_none_in_missing_pair': 0,
            'false_none_in_active_pair': 0,
        }

    stats_all = _empty_counters()
    stats_k1660 = _empty_counters()

    out_records = []
    with RAW_TEACHER.open('r', encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            rec = json.loads(line)
            rid = int(rec['id'])
            row = train_rows[rid]
            prof = str(row.get('profileName', ''))
            r1 = str(row.get('reviewText_1', ''))
            r2 = str(row.get('reviewText_2', ''))
            if r1 != str(rec.get('reviewText_1', '')) or r2 != str(rec.get('reviewText_2', '')):
                raise ValueError(f'Review text mismatch at id={rid} between train CSV and Teacher JSONL.')

            rationale = copy.deepcopy(rec['rationale'])
            k5_mentions = {}
            cleared_sides = []
            false_none_sides = []
            in_k1660 = rid in selected_ids
            targets = [stats_all, stats_k1660] if in_k1660 else [stats_all]
            for st in targets:
                st['total_records'] += 1

            for aspect in ASPECT_ORDER:
                m1 = mention_map.get((prof, r1, aspect), -1)
                m2 = mention_map.get((prof, r2, aspect), -1)
                k5_mentions[aspect] = {'review_1': int(m1), 'review_2': int(m2)}
                gold_is_missing = _is_pair_aspect_missing(row, aspect)

                for side, is_mentioned in (('review_1', m1), ('review_2', m2)):
                    if is_mentioned == -1:
                        continue
                    span = str(rationale[aspect][side]).strip()
                    is_none = span.upper() == 'NONE'
                    if not is_mentioned and not is_none:
                        if gold_is_missing:
                            rationale[aspect][side] = 'NONE'
                            cleared_sides.append(f'{aspect}:{side}')
                            for st in targets:
                                st['hallucinated_cleared_total'] += 1
                                st['hallucinated_cleared_by_aspect'][aspect] += 1
                        else:
                            # Rare 0.02% K5 graph-fit edge case where Gold says active:
                            # keep valid span so active-pair validator contract stays intact.
                            for st in targets:
                                st['hallucinated_skipped_active_gold'] += 1
                    elif is_mentioned and is_none:
                        false_none_sides.append(f'{aspect}:{side}')
                        for st in targets:
                            st['false_none_flagged_total'] += 1
                            st['false_none_flagged_by_aspect'][aspect] += 1
                            if gold_is_missing:
                                st['false_none_in_missing_pair'] += 1
                            else:
                                st['false_none_in_active_pair'] += 1

            if cleared_sides:
                for st in targets:
                    st['records_modified'] += 1

            rec_out = copy.deepcopy(rec)
            rec_out['rationale'] = rationale
            rec_out['raw_output'] = format_raw_output(rationale)
            rec_out['gold_k5_version'] = 'k5gated_v1'
            rec_out['gold_k5_mentions'] = k5_mentions
            rec_out['gold_k5_hallucinated_cleared_sides'] = cleared_sides
            rec_out['gold_k5_false_none_sides'] = false_none_sides
            out_records.append(rec_out)

    out_dir.mkdir(parents=True, exist_ok=True)
    teacher_out_path = out_dir / K5_TEACHER_FILENAME
    with teacher_out_path.open('w', encoding='utf-8') as handle:
        for rec in out_records:
            handle.write(json.dumps(rec, ensure_ascii=False) + '\n')

    k5_teacher_sha = sha256_file(teacher_out_path)

    # Selection manifest preserving the EXACT 1,660 IDs with updated teacher_sha256
    k5_selection = copy.deepcopy(base_selection)
    k5_selection['base_teacher_sha256'] = base_teacher_sha
    k5_selection['teacher_sha256'] = k5_teacher_sha
    k5_selection['teacher_filename'] = K5_TEACHER_FILENAME
    k5_selection['gold_k5_version'] = 'k5gated_v1'
    selection_out_path = out_dir / K5_SELECTION_FILENAME
    selection_out_path.write_text(
        json.dumps(k5_selection, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )

    # Review-level Gold-K5 mention table (Train-only, for Step 2.1 presence supervision)
    review_table = {}
    for (prof, txt, aspect), is_m in mention_map.items():
        r_hash = sha256_text(txt)
        key = f'{prof}::{r_hash}'
        entry = review_table.setdefault(
            key,
            {'profileName': prof, 'review_sha256': r_hash, 'mentions': {}},
        )
        entry['mentions'][aspect] = int(bool(is_m))
    mentions_out_path = out_dir / 'gold_k5_review_mentions.json'
    mentions_out_path.write_text(
        json.dumps(
            {
                'gold_k5_version': 'k5gated_v1',
                'split': 'train_only',
                'unique_reviews': len(review_table),
                'graph_audit': graph_audit,
                'reviews': review_table,
            },
            ensure_ascii=False,
            indent=2,
        )
        + '\n',
        encoding='utf-8',
    )

    audit = {
        'kaggle_slug': KAGGLE_SLUG,
        'gold_k5_version': 'k5gated_v1',
        'base_teacher_file': RAW_TEACHER.name,
        'base_teacher_sha256': base_teacher_sha,
        'k5gated_teacher_file': K5_TEACHER_FILENAME,
        'k5gated_teacher_sha256': k5_teacher_sha,
        'k5gated_selection_file': K5_SELECTION_FILENAME,
        'k5gated_selection_sha256': sha256_file(selection_out_path),
        'train_graph_audit': graph_audit,
        'all_3320_stats': stats_all,
        'selected_k1660_stats': stats_k1660,
    }
    audit_out_path = out_dir / 'k5_gating_audit.json'
    audit_out_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )

    metadata = {
        'title': 'SUDO Teacher GPT0611 Evidence Semantic K5-Gated',
        'id': KAGGLE_SLUG,
        'licenses': [{'name': 'CC0-1.0'}],
    }
    (out_dir / 'dataset-metadata.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )

    # Verify compatibility with V3.1 validator + checked_selection
    from build_localization_notebooks import baseline_namespace, load_gold_csv

    ns = baseline_namespace()
    gold_rows = load_gold_csv(ns, TRAIN_CSV)
    ns['prepared'] = {'train': gold_rows}
    ns['TEACHER_FULL_PATH'] = str(teacher_out_path)
    supervision = ns['import_full_rationales']()
    checked_ids = ns['checked_selection'](k5_selection, gold_rows, teacher_out_path, supervision)
    if len(checked_ids) != len(selected_ids):
        raise RuntimeError(
            f'checked_selection count mismatch: {len(checked_ids)} vs {len(selected_ids)}'
        )
    audit['checked_selection_verified_ids'] = len(checked_ids)
    audit_out_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    return audit


if __name__ == '__main__':
    result = build_k5gated_dataset()
    print(json.dumps(result, ensure_ascii=False, indent=2))
