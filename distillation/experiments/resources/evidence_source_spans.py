"""Conservative offline alignment of selected Teacher chunks to original reviews.

Offsets are Unicode character offsets, [start, end), never byte/token offsets.
This module does not call a model, repair evidence, or change Teacher selection.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import random
import re
import unicodedata

ASPECT_ORDER = ('appearance', 'aroma', 'palate', 'taste')
SPAN_SCHEMA = 'sudo_source_spans_v1'
ALIGNMENT_POLICY = 'exact_then_nfkc_casefold_punctuation_contiguous_words_v1'


def _is_pair_aspect_missing(row, aspect):
    """Determine whether a Gold pair row has MISSING for `aspect` across CSV/HF/dict formats."""
    if 'gold_labels' in row and isinstance(row['gold_labels'], dict):
        return row['gold_labels'].get(aspect) == 'MISSING'
    if aspect in row:
        val = row.get(aspect)
        if val is None:
            return True
        if isinstance(val, float) and val != val:  # NaN
            return True
        s = str(val).strip()
        if s in ('', 'nan', 'None', 'null', 'MISSING', '2', '2.0'):
            return True
        return False
    if 'gold' in row and isinstance(row['gold'], str):
        return f'{aspect}=MISSING' in row['gold']
    return False


def infer_gold_k5_review_mentions(rows):
    """Infer review mentions in {1, 0, -1 (UNKNOWN)} from Gold reviewer cliques.

    Uses ONLY the Gold pairwise labels (3,320 train pairs; zero external sentence labels or
    ratings). Every observed pair row is retained, including repeated/reversed
    text pairs and self-text pairs; conflicting observations cannot be resolved
    by last-row-wins overwrites.
    """
    by_prof = defaultdict(list)
    for r in rows:
        prof = str(r.get('profileName') or r.get('reviewer') or f"__row_{r.get('id', 0)}")
        by_prof[prof].append(r)

    mention_map = {}  # Never bool(value): bool(-1) is True.
    total_pairs = 0
    total_fit_errors = 0
    mention_counts = {a: {'mentioned': 0, 'unmentioned': 0, 'unknown': 0} for a in ASPECT_ORDER}
    unknown_clusters = []

    for prof, group in sorted(by_prof.items()):
        revs = sorted({str(r['reviewText_1']) for r in group} | {str(r['reviewText_2']) for r in group})
        r_to_idx = {txt: idx for idx, txt in enumerate(revs)}
        n = len(revs)
        for aspect in ASPECT_ORDER:
            pairs = []
            for r in group:
                i = r_to_idx[str(r['reviewText_1'])]
                j = r_to_idx[str(r['reviewText_2'])]
                pairs.append((i, j, _is_pair_aspect_missing(r, aspect)))
            total_pairs += len(pairs)
            if n <= 10 and pairs:
                best_u, min_err, n_best = None, len(pairs) + 1, 0
                for k in range(n + 1):
                    for values in itertools.combinations(range(n), k):
                        u = set(values)
                        err = sum(missing != ((i in u) or (j in u)) for i, j, missing in pairs)
                        if err < min_err:
                            best_u, min_err, n_best = u, err, 1
                        elif err == min_err:
                            n_best += 1
                total_fit_errors += min_err
                if n_best > 1:
                    best_u = None
                    unknown_clusters.append({'reviewer': prof, 'aspect': aspect,
                                             'min_err': min_err, 'n_minimizers': n_best,
                                             'reason': 'tied_minimum'})
            else:
                # Do not invent certainty for an unsupported/incomplete inference.
                best_u = None
                unknown_clusters.append({'reviewer': prof, 'aspect': aspect,
                                         'reason': 'no_pairs_or_more_than_10_reviews'})
            for txt, idx in r_to_idx.items():
                is_m = -1 if best_u is None else int(idx not in best_u)
                mention_map[(prof, txt, aspect)] = is_m
                mention_counts[aspect]['unknown' if is_m == -1 else 'mentioned' if is_m else 'unmentioned'] += 1

    audit = {
        'total_pair_aspect_slots': total_pairs,
        'graph_fit_error_slots': total_fit_errors,
        'graph_fit_accuracy': round(1.0 - total_fit_errors / max(total_pairs, 1), 6),
        'unknown_cluster_count': len(unknown_clusters),
        'unknown_clusters': unknown_clusters,
        'unknown_value': -1,
        'review_mention_counts_by_aspect': mention_counts,
        'review_mention_rates_by_aspect': {
            a: round(
                mention_counts[a]['mentioned']
                / max(mention_counts[a]['mentioned'] + mention_counts[a]['unmentioned'], 1),
                4,
            )
            for a in ASPECT_ORDER
        },
    }
    return mention_map, audit


def content_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':'), default=str).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def review_hash(review):
    return hashlib.sha256(review.encode('utf-8')).hexdigest()


def decomposed_with_offsets(text):
    """NFKD including canonical ordering, with source character provenance."""
    output, group = [], []
    def flush():
        if not group:
            return
        if unicodedata.combining(group[0][0]) == 0:
            output.append(group[0])
            output.extend(sorted(group[1:], key=lambda x: unicodedata.combining(x[0])))
        else:
            output.extend(sorted(group, key=lambda x: unicodedata.combining(x[0])))
        group.clear()
    for index, char in enumerate(text):
        for unit in unicodedata.normalize('NFKD', char):
            if unicodedata.combining(unit) == 0:
                flush()
            group.append((unit, (index, index + 1)))
    flush()
    return output


@lru_cache(maxsize=8192)
def normalized_word_offsets(text):
    """Same NFKC/casefold/punctuation normalization as V3.1; map back exactly."""
    normalized = unicodedata.normalize('NFKC', text)
    source = decomposed_with_offsets(text)
    destination = decomposed_with_offsets(normalized)
    if [x[0] for x in source] != [x[0] for x in destination]:
        raise ValueError('Cannot map Unicode normalization to original characters.')
    intervals = [[len(text), 0] for _ in normalized]
    for (_, original), (_, target) in zip(source, destination):
        index = target[0]
        intervals[index][0] = min(intervals[index][0], original[0])
        intervals[index][1] = max(intervals[index][1], original[1])
    characters, mapping = [], []
    for char, span in zip(normalized, intervals):
        for part in char.casefold():
            characters.append(' ' if unicodedata.category(part).startswith('P') else part)
            mapping.append(span)
    result = []
    for match in re.finditer(r'\S+', ''.join(characters)):
        group = mapping[match.start():match.end()]
        result.append((match.group(), min(x[0] for x in group), max(x[1] for x in group)))
    return result


def align_chunk(source, chunk):
    if not isinstance(chunk, str) or not chunk.strip():
        return {'status': 'invalid', 'reason': 'empty_chunk', 'candidates': []}
    chunk = chunk.strip()
    words = normalized_word_offsets(source)
    target = [x[0] for x in normalized_word_offsets(chunk)]
    if not target:
        return {'status': 'invalid', 'reason': 'no_word_in_chunk', 'candidates': []}
    # Exact matches must also respect normalized word boundaries. A unique exact
    # copy is preferred over case/punctuation variants elsewhere in the source.
    starts = {start for _, start, _ in words}
    ends = {end for _, _, end in words}
    exact = [(m.start(), m.start() + len(chunk))
             for m in re.finditer('(?=' + re.escape(chunk) + ')', source)
             if m.start() in starts and m.start() + len(chunk) in ends]
    candidates = exact or sorted(set(
        (words[i][1], words[i + len(target) - 1][2])
        for i in range(len(words) - len(target) + 1)
        if [x[0] for x in words[i:i + len(target)]] == target))
    # Reject partial expansions (e.g. one s of a casefolded ß).
    candidates = [(start, end) for start, end in candidates
                  if [x[0] for x in normalized_word_offsets(source[start:end])] == target]
    if len(candidates) != 1:
        return {'status': 'ambiguous' if candidates else 'unmatched',
                'reason': 'multiple_source_occurrences' if candidates else 'no_contiguous_source_match',
                'candidates': [{'start': s, 'end': e, 'quote': source[s:e]} for s, e in candidates]}
    start, end = candidates[0]
    return {'status': 'valid', 'reason': None,
            'match_method': 'exact' if exact else 'normalized_contiguous',
            'start': start, 'end': end, 'quote': source[start:end], 'candidates': []}


def align_side(source, evidence):
    result = {'evidence': evidence, 'alignment_status': 'invalid', 'ignore_reason': None,
              'chunks': [], 'spans': [], 'merged_spans': []}
    if not isinstance(evidence, str) or not evidence.strip():
        result['ignore_reason'] = 'missing_or_empty_evidence'
        return result
    if evidence.strip().upper() == 'NONE':
        result.update(alignment_status='NONE', ignore_reason='no_selected_source_span_NOT_a_negative')
        return result
    parts = re.split(r'\s*;\s*', evidence.strip())
    if any(not part or part.upper() == 'NONE' for part in parts):
        result['ignore_reason'] = 'empty_chunk_or_NONE_mixed_with_evidence'
        return result
    for index, chunk in enumerate(parts):
        result['chunks'].append({'chunk_index': index, 'text': chunk, **align_chunk(source, chunk)})
    bad = [x for x in result['chunks'] if x['status'] != 'valid']
    if bad:
        # Keep successful chunk provenance, but NO positive spans for this group.
        result.update(alignment_status=('invalid' if any(x['status'] == 'invalid' for x in bad)
                                        else 'ambiguous' if any(x['status'] == 'ambiguous' for x in bad)
                                        else 'unmatched'),
                      ignore_reason='whole_review_aspect_ignored: ' + ', '.join(
                          f"chunk_{x['chunk_index']}:{x['reason']}" for x in bad))
        return result
    unique = {}
    for chunk in result['chunks']:
        key = chunk['start'], chunk['end']
        if key not in unique:
            unique[key] = {'chunk_index': chunk['chunk_index'], 'start': key[0], 'end': key[1],
                           'quote': source[key[0]:key[1]], 'chunk_indices': []}
        unique[key]['chunk_indices'].append(chunk['chunk_index'])
    result['spans'] = list(unique.values())
    for span in sorted(result['spans'], key=lambda x: (x['start'], x['end'])):
        merged = result['merged_spans']
        if merged and span['start'] < merged[-1]['end']:
            merged[-1]['end'] = max(merged[-1]['end'], span['end'])
            merged[-1]['chunk_indices'].extend(span['chunk_indices'])
            merged[-1]['quote'] = source[merged[-1]['start']:merged[-1]['end']]
        else:
            merged.append({k: (list(v) if isinstance(v, list) else v)
                           for k, v in span.items() if k != 'chunk_index'})
    result['alignment_status'] = 'valid'
    return result


def validate_span_record(record, row):
    if record['schema_version'] != SPAN_SCHEMA or record['pair_id'] != row['id']:
        raise ValueError('Sidecar schema/pair ID mismatch.')
    for side in (1, 2):
        source = row[f'reviewText_{side}']
        if record['review_hashes'][str(side)] != review_hash(source):
            raise ValueError(f"Review hash mismatch for pair {row['id']}, side {side}.")
        for aspect in ASPECT_ORDER:
            group = record['aspects'][aspect][f'review_{side}']
            if group['alignment_status'] != 'valid' and (group['spans'] or group['merged_spans']):
                raise ValueError('Ignored group must not contain positive spans.')
            for span in group['spans'] + group['merged_spans']:
                if not (0 <= span['start'] < span['end'] <= len(source)):
                    raise ValueError('Invalid source character range.')
                if span['quote'] != source[span['start']:span['end']]:
                    raise ValueError('Quote differs from original review slice.')


def teacher_source_snapshots(api, rows, teacher_path, supervision):
    """Join to the actual importer winner, not raw JSONL last-record-wins."""
    by_id = {row['id']: row for row in rows}
    snapshots = {}
    with Path(teacher_path).open(encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            raw = json.loads(line)
            pair_id = raw.get('id')
            if pair_id not in supervision or pair_id in snapshots:
                continue
            row = by_id[pair_id]
            normalized, problem = api['validated_supervision'](raw, row)
            if problem:
                continue
            priority, reasons, problem = api['teacher_priority'](raw, row, normalized)
            if problem:
                continue
            candidate = {'supervision': normalized, 'priority': priority, 'priority_reasons': reasons,
                         'teacher_model': raw.get('teacher_model'),
                         'source_contract': raw.get('source_rationale_contract', raw.get('rationale_contract')),
                         'prompt_revision': raw.get('prompt_revision')}
            if candidate == supervision[pair_id]:
                snapshots[pair_id] = {'line_number': line_number, 'raw_record_hash': content_hash(raw),
                    'raw_evidence': raw.get('rationale') or raw.get('supervision')}
    if set(snapshots) != set(supervision):
        raise ValueError('Cannot map importer winners to their exact Teacher source records.')
    return snapshots


def build_source_spans(rows, supervision, selected_ids, teacher_sha256, selection_metadata=None,
                       source_snapshots=None):
    by_id = {row['id']: row for row in rows}
    selected = set(selected_ids)
    if len(by_id) != len(rows) or len(selected) != len(selected_ids) or not selected.issubset(by_id):
        raise ValueError('Duplicate/unknown Gold or selected IDs.')
    if not selected.issubset(supervision):
        raise ValueError('Selected Teacher IDs must still be importer-eligible; never backfill.')
    records = []
    for row in rows:
        pair_id = row['id']
        candidate = supervision.get(pair_id)
        evidence = candidate['supervision'] if candidate else {}
        snapshot = (source_snapshots or {}).get(pair_id, {})
        raw_evidence = snapshot.get('raw_evidence', evidence)
        record = {'schema_version': SPAN_SCHEMA, 'pair_id': pair_id,
                  'sample_hash': row['sample_hash'], 'selected_for_auxiliary': pair_id in selected,
                  'teacher_sha256': teacher_sha256,
                  'teacher_record_hash': content_hash(candidate) if candidate else None,
                  'teacher_source_record_hash': snapshot.get('raw_record_hash'),
                  'teacher_source_line': snapshot.get('line_number'),
                  'review_hashes': {str(s): review_hash(row[f'reviewText_{s}']) for s in (1, 2)},
                  'effective_priority': candidate.get('priority') if candidate else None,
                  'aspects': {a: {f'review_{s}': align_side(row[f'reviewText_{s}'],
                               raw_evidence.get(a, {}).get(f'review_{s}')) for s in (1, 2)}
                              for a in ASPECT_ORDER}}
        for aspect in ASPECT_ORDER:
            for side in (1, 2):
                record['aspects'][aspect][f'review_{side}']['canonical_evidence'] = evidence.get(aspect, {}).get(f'review_{side}')
        validate_span_record(record, row)
        records.append(record)
    report = span_coverage(records)
    metadata = {'schema_version': SPAN_SCHEMA, 'alignment_policy': ALIGNMENT_POLICY,
                'teacher_sha256': teacher_sha256,
                'gold_rows_hash': content_hash([(r['id'], r['sample_hash']) for r in rows]),
                'review_hashes_hash': content_hash([r['review_hashes'] for r in records]),
                'selection_hash': content_hash(sorted(selected)), 'selected_ids': sorted(selected),
                'selection_provenance': selection_metadata or {},
                'sidecar_content_hash': content_hash(records), 'coverage': report}
    return records, metadata


def span_coverage(records):
    totals, cells = defaultdict(Counter), defaultdict(Counter)
    guided = set()
    for record in records:
        scope = 'selected' if record['selected_for_auxiliary'] else 'non_selected'
        totals[scope]['pairs'] += 1
        for aspect, sides in record['aspects'].items():
            for side, group in sides.items():
                status = group['alignment_status']
                for bucket in (totals[scope], cells[f'{scope}/{aspect}/{side}']):
                    bucket[status] += 1
                    bucket['chunks'] += len(group['chunks'])
                    bucket['spans'] += len(group['spans'])
                    bucket['merged_spans'] += len(group['merged_spans'])
                if scope == 'selected' and status == 'valid':
                    guided.add(record['pair_id'])
    statuses = ('valid', 'NONE', 'ambiguous', 'unmatched', 'invalid')
    return {'by_selection': {k: {**{s: 0 for s in statuses}, **dict(v)} for k, v in totals.items()},
            'by_aspect_side': {k: {**{s: 0 for s in statuses}, **dict(v)} for k, v in cells.items()},
            'actual_guided_pairs': len(guided),
            'actual_guided_groups': sum(v.get('valid', 0) for k, v in totals.items() if k == 'selected'),
            'interpretation': 'Teacher-selected span alignment; NONE/unmatched is not aspect absence.'}


def audit_examples(rows, records, count=30, seed=42):
    by_id = {row['id']: row for row in rows}
    buckets = defaultdict(list)
    for record in records:
        if not record['selected_for_auxiliary']:
            continue
        for aspect, sides in record['aspects'].items():
            for side, group in sides.items():
                source = by_id[record['pair_id']][f"reviewText_{side[-1]}"]
                chunks = group['chunks'] or [{'chunk_index': None, 'text': group['evidence']}]
                contexts = []
                for chunk in chunks:
                    spans = [chunk] if 'start' in chunk else chunk.get('candidates', [])
                    contexts.extend({'start': s['start'], 'end': s['end'], 'quote': s['quote'],
                                     'source_context': source[max(0, s['start'] - 100):s['end'] + 100]}
                                    for s in spans[:3])
                buckets[group['alignment_status']].append({
                    'pair_id': record['pair_id'], 'aspect': aspect, 'review_side': side,
                    **group, 'contexts': contexts,
                    'source_excerpt_if_unmatched': source[:500] if not contexts else None})
    rng = random.Random(seed)
    for values in buckets.values():
        rng.shuffle(values)
    chosen = []
    while len(chosen) < count and any(buckets.values()):
        for status in sorted(buckets):
            if buckets[status] and len(chosen) < count:
                chosen.append(buckets[status].pop())
    return chosen


def write_span_artifacts(output_dir, rows, records, metadata):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sidecar = output_dir / 'source_spans.jsonl'
    sidecar.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records), encoding='utf-8')
    metadata = {**metadata, 'sidecar_sha256': file_hash(sidecar)}
    (output_dir / 'source_spans.meta.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
    (output_dir / 'alignment_audit_30.jsonl').write_text(''.join(
        json.dumps(x, ensure_ascii=False) + '\n' for x in audit_examples(rows, records)), encoding='utf-8')
    return sidecar, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher', required=True)
    parser.add_argument('--gold-train', required=True, help='Original train CSV, unchanged row order/IDs.')
    parser.add_argument('--selection', required=True, help='Actual V3.1 Teacher priority selection manifest.')
    parser.add_argument('--output', required=True)
    parser.add_argument('--validate-only', action='store_true', help='Validate saved sidecar, joins, hashes and quote slices without rebuilding.')
    args = parser.parse_args()
    # AST-loaded baseline definitions only: no dependency installation, model load,
    # notebook driver, data download, or Teacher/API calls.
    from build_localization_notebooks import baseline_namespace, load_gold_csv, checked_selection, embedded_source, HERE
    ns = baseline_namespace()
    rows = load_gold_csv(ns, args.gold_train)
    ns.update(prepared={'train': rows}, TEACHER_FULL_PATH=args.teacher)
    supervision = ns['import_full_rationales']()
    selection = json.loads(Path(args.selection).read_text())
    selected = checked_selection(selection, rows, args.teacher, supervision)
    if args.validate_only:
        output = Path(args.output)
        records = [json.loads(line) for line in (output / 'source_spans.jsonl').read_text().splitlines()]
        meta = json.loads((output / 'source_spans.meta.json').read_text())
        if (meta['sidecar_sha256'] != file_hash(output / 'source_spans.jsonl')
                or meta['sidecar_content_hash'] != content_hash(records)
                or meta['teacher_sha256'] != file_hash(args.teacher)
                or meta['selection_hash'] != content_hash(selected)
                or meta['gold_rows_hash'] != content_hash([(r['id'], r['sample_hash']) for r in rows])):
            raise ValueError('Saved sidecar provenance mismatch.')
        by_id = {r['id']: r for r in rows}
        if len(records) != len(rows) or {r['pair_id'] for r in records} != set(by_id):
            raise ValueError('Sidecar must retain every original Gold pair exactly once.')
        for record in records:
            validate_span_record(record, by_id[record['pair_id']])
            if record['selected_for_auxiliary'] != (record['pair_id'] in set(selected)):
                raise ValueError('Saved sidecar selection changed.')
        print('PASS: hashes, original Gold/selected IDs, review hashes and quote offsets.')
        return
    snapshots = teacher_source_snapshots(ns, rows, args.teacher, supervision)
    records, metadata = build_source_spans(rows, supervision, selected, file_hash(args.teacher), selection, snapshots)
    metadata['alignment_source_hash'] = hashlib.sha256(embedded_source(HERE / 'evidence_source_spans.py').encode()).hexdigest()
    _, metadata = write_span_artifacts(args.output, rows, records, metadata)
    print(json.dumps(metadata['coverage'], indent=2))


if __name__ == '__main__':
    main()
