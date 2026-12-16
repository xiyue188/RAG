"""Shared budget, score and filtering facts for one ordered retrieval pool."""

import math

from config import RETRIEVAL_MIN_RELEVANCE, TOP_K_RESULTS
from .evidence_location import MAX_REPLAY_CANDIDATES
from .scoring import compute_relevance


def _number(value):
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Invalid retrieval signal')
    return float(value)


def select_candidates(pool, ranked, *, top_k=TOP_K_RESULTS, min_relevance=RETRIEVAL_MIN_RELEVANCE):
    """Apply the production threshold before top-k. Ranked covers a whole prefix of pool."""
    if (type(top_k) is not int or top_k < 1 or len(ranked) > MAX_REPLAY_CANDIDATES
            or (min_relevance is not None and not 0 <= _number(min_relevance) <= 1)):
        raise ValueError('Invalid retrieval budget or threshold')
    ids = [r['id'] for r in pool[:len(ranked)]]
    order = [r['id'] for r in ranked]
    if (len(set(ids)) != len(ids) or len(set(order)) != len(order) or bool(pool) != bool(order)
            or set(order) != set(ids)):
        raise ValueError('Ranking must cover a unique candidate prefix')
    logits = [_number(r.get('rerank_logit')) for r in ranked]
    count = sum(logit is not None for logit in logits)
    if count:
        if count != len(order) or logits != sorted(logits, reverse=True):
            raise ValueError('Incomplete or unordered rerank scores')
    elif order != ids[:len(order)]:
        raise ValueError('Coarse ranking changed without reranking')

    rows = {}
    originals = {}
    # Keep a contiguous prefix. Invalid observations past the budget must not break generation.
    for i, item in enumerate(pool[:MAX_REPLAY_CANDIDATES]):
        try:
            key = item.get('id')
            # Standalone ranking also accepts integer IDs. Chat persistence requires strings.
            if not (type(key) is int or isinstance(key, str) and 0 < len(key) <= 128) or key in rows:
                raise ValueError('Invalid candidate ID')
            distance = _number(item.get('cosine_distance'))
        except (ValueError, OverflowError):
            if i < len(ranked):
                raise
            break
        originals[key] = item
        rows[key] = dict(chunk_id=key, cosine_distance=distance, rerank_logit=None, rank=None,
                         relevance=None if distance is None else compute_relevance({'cosine_distance': distance}),
                         reason='outside_budget')

    final = []
    for rank, (key, logit) in enumerate(zip(order, logits), 1):
        fact = rows[key]
        fact.update(rank=rank, rerank_logit=logit)
        if logit is not None:
            fact['relevance'] = compute_relevance(fact)
        score = fact['relevance']
        # A lexical-only hit has no comparable score. Keep the existing zero-floor behavior.
        effective = 0.0 if score is None else score
        if min_relevance is not None and effective < min_relevance:
            fact['reason'] = 'no_signal' if score is None else 'below_threshold'
        elif len(final) >= top_k:
            fact['reason'] = 'top_k'
        else:
            fact['reason'] = 'selected'
            hit = dict(originals[key], relevance=effective)
            if logit is not None:
                hit['rerank_logit'] = logit
            final.append(hit)

    return final, dict(schema_version=1, top_k=top_k, min_relevance=min_relevance,
                       ranked_count=len(order), rerank_candidates=count, pool=list(rows.values()),
                       omitted_tail=len(pool) - len(rows))


def shadow_input(selection: dict) -> tuple[list[float], str]:
    """Separate scored rerank rows from untouched cosine rows outside the budget."""
    rows = selection['pool']
    if selection['rerank_candidates']:
        return [r['relevance'] for r in rows if r['rerank_logit'] is not None], 'rerank'
    if selection['omitted_tail'] and len(rows) < 20:
        return [], 'none'
    scored = [r['relevance'] for r in rows[:20] if r['cosine_distance'] is not None]
    return scored, 'cosine' if scored or not rows else 'none'
