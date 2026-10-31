"""Deterministic selection by four Gold marginals, not uniform-class balancing.

This source is embedded in the two standalone V3.1 notebooks.
"""


def balanced_evidence_ids(rows, candidates, quota, seed, max_gap=0.03, allow_smaller_quota=True):
    import hashlib
    import json
    import math
    import random
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    import scipy

    aspects = ('appearance', 'aroma', 'palate', 'taste')
    labels = ('R1', 'R2', 'SAME', 'MISSING')
    if not 0 <= max_gap <= 1 or type(quota) is not int or quota < 0:
        raise ValueError('Invalid balance tolerance/quota.')
    by_id = {r['id']: r for r in rows}
    if len(by_id) != len(rows) or not set(candidates).issubset(by_id):
        raise ValueError('Duplicate train IDs or unknown Teacher IDs.')
    ids = sorted(candidates)
    if any(candidates[i]['priority'] not in {'high', 'low'} for i in ids):
        raise ValueError('Unknown Teacher priority.')
    gold = {i: dict(part.split('=', 1) for part in r['gold'].split()) for i, r in by_id.items()}
    if any(set(gold[i]) != set(aspects) or any(v not in labels for v in gold[i].values()) for i in gold):
        raise ValueError('Expected four semantic Gold labels.')
    n = len(rows)
    cells = [(a, label) for a in aspects for label in labels]
    totals = np.array([sum(gold[i][a] == label for i in by_id) for a, label in cells])
    matrix = np.array([[gold[i][a] == label for i in ids] for a, label in cells], dtype=float)
    if not ids:
        matrix = np.zeros((16, 0), dtype=float)

    def distribution(selected):
        selected = set(selected)
        result = []
        for (aspect, label), total in zip(cells, totals):
            count = sum(gold[i][aspect] == label for i in selected)
            with_rate = count / len(selected) if selected else None
            without_rate = (int(total) - count) / (n - len(selected)) if n > len(selected) else None
            result.append({'aspect': aspect, 'label': label, 'all_count': int(total),
                           'with_evidence_count': count, 'without_evidence_count': int(total) - count,
                           'with_evidence_fraction': with_rate, 'without_evidence_fraction': without_rate,
                           'absolute_gap': abs(with_rate - without_rate)
                           if with_rate is not None and without_rate is not None else None})
        return result

    # Reference reproduces old high-first policy, for an honest before/after audit.
    rng = random.Random(seed)
    high = [i for i in ids if candidates[i]['priority'] == 'high']
    low = [i for i in ids if candidates[i]['priority'] == 'low']
    rng.shuffle(high)
    rng.shuffle(low)
    requested = min(quota, n, len(ids))
    before = distribution((high + low)[:requested])
    if requested == 0 or requested == n:
        selected = ids[:requested]
        status = 'no_two_nonempty_groups'
        attempts = []
    else:
        # One low example costs more than all tie-break terms combined. Quality is
        # preferred *subject to* the marginal constraints, not ahead of balance.
        rng = random.Random(seed)
        costs = np.array([(n + 1 if candidates[i]['priority'] == 'low' else 0) + rng.random()
                          for i in ids])
        available = matrix.sum(axis=1)
        selected = None
        attempts = []
        k = requested
        while k > 0:
            center = totals * k / n
            # Exact bounds for |s/k - (total-s)/(n-k)| <= max_gap.
            slack = max_gap * k * (n - k) / n
            lower = np.maximum(0, np.ceil(center - slack - 1e-9))
            upper = np.minimum(available, np.floor(center + slack + 1e-9))
            impossible = bool(np.any(lower > upper) or np.any(lower > available))
            if impossible:
                attempts.append({'quota': k, 'status': 'marginal_capacity_infeasible'})
            else:
                constraint = LinearConstraint(np.vstack([np.ones(len(ids)), matrix]),
                                              np.r_[k, lower], np.r_[k, upper])
                result = milp(costs, integrality=np.ones(len(ids)), bounds=Bounds(0, 1),
                              constraints=constraint,
                              options={'presolve': True, 'mip_rel_gap': 0.0, 'node_limit': 2000})
                attempts.append({'quota': k, 'status': int(result.status), 'message': result.message})
                # Accept an integral feasible incumbent even if quality minimization
                # reaches its deterministic node budget. Validate all constraints.
                if result.x is not None and np.max(np.abs(result.x - np.rint(result.x))) < 1e-6:
                    chosen = [i for i, x in zip(ids, result.x) if x > 0.5]
                    measured = distribution(chosen)
                    if len(chosen) == k and max(r['absolute_gap'] for r in measured) <= max_gap + 1e-9:
                        selected = chosen
                        status = 'optimal_quality_within_tolerance' if result.success else 'feasible_node_budget'
                        break
                elif result.status != 2:
                    raise ValueError('Balance solver found no feasible incumbent; do not silently change quota: '
                                     + result.message)
            if not allow_smaller_quota:
                raise ValueError(f'Evidence quota {requested} cannot satisfy max_gap={max_gap}; '
                                 'add compatible valid Teacher data or explicitly allow a smaller quota.')
            # Capacity checks are cheap: retain the largest quota passing those.
            # If joint constraints fail, shrink deterministically by 5%; no claim
            # that the resulting quota is the mathematically largest feasible one.
            k = k - 1 if impossible else max(0, math.floor(k * .95))
        if selected is None:
            raise ValueError('No nonempty balanced evidence subset; more compatible Teacher data required.')
    after = distribution(selected)
    valid_gaps = [r['absolute_gap'] for r in after if r['absolute_gap'] is not None]
    if valid_gaps and max(valid_gaps) > max_gap + 1e-9:
        raise AssertionError('Selected evidence composition exceeds tolerance.')
    audit = {'policy': 'four_aspect_gold_marginals_v1', 'seed': seed, 'scipy_version': scipy.__version__,
             'requested_quota': quota, 'available_candidates': len(ids), 'selected_quota': len(selected),
             'quota_reduced': len(selected) < min(quota, n), 'max_gap_allowed': max_gap,
             'max_gap_before': max((r['absolute_gap'] or 0) for r in before),
             'max_gap_after': max(valid_gaps, default=None), 'status': status,
             'quality_preference': 'minimize_low_subject_to_balance',
             'attempt_count': len(attempts), 'solver_attempts': [a for a in attempts if isinstance(a['status'], int)],
             'before': before, 'after': after,
             'selected_ids_sha256': hashlib.sha256(json.dumps(sorted(selected)).encode()).hexdigest()}
    return sorted(selected), audit
