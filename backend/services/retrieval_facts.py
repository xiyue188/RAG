"""Bounded selection facts. Never persist query expansions, paths or chunk text here."""

from hashlib import sha256
import math
import re

from config import RERANK_MODEL, RRF_K
from rag.evidence_location import MAX_REPLAY_CANDIDATES
from rag.llm import context_thresholds, select_context_v1
from rag.selection import select_candidates, shadow_input
from rag.shadow import assess_band, assess_shadow


def _fingerprint(name):
    return sha256(name.encode()).hexdigest() if isinstance(name, str) and name else None


def capture(retrieved, embedder):
    selection = retrieved.get('selection')
    if selection is None:  # Earlier retriever adapters have no pre-filter observations.
        return None
    stats = retrieved['stats']
    method = stats['retrieval_method']
    return {
        'method': method,
        'rrf_k': RRF_K if method == 'hybrid' else None,
        'embedding_id': _fingerprint(getattr(embedder, 'model_name', None)),
        'rerank_id': _fingerprint(RERANK_MODEL) if stats['rerank_executed'] else None,
        'rerank_requested': stats['rerank_enabled'],
        'rerank_limit': stats['rerank_limit'],
        **context_thresholds(),
        'selection': selection,
        'shadow': assess_shadow(*shadow_input(selection)),
    }


def valid_record(snapshot, evidence, *, versions=None):
    """Check the v1 stored ranking against persisted facts, without a new search or current cutoffs."""
    try:
        record = snapshot['retrieval']
        if not isinstance(record, dict) or record.keys() != {
            'method', 'rrf_k', 'embedding_id', 'rerank_id', 'rerank_requested', 'selection', 'shadow',
            'rerank_limit', 'answerable_min', 'context_min'
        }:
            return False
        if any(type(record[k]) not in (int, float) or not 0 <= record[k] <= 1
               for k in ('answerable_min', 'context_min')):
            return False
        if record['method'] not in ('hybrid', 'vector_only', 'multi_query'):
            return False
        if record['method'] == 'hybrid':
            if type(record['rrf_k']) is not int or record['rrf_k'] <= 0:
                return False
        elif record['rrf_k'] is not None:
            return False
        for key in ('embedding_id', 'rerank_id'):
            if record[key] is not None and not re.fullmatch('[0-9a-f]{64}', record[key]):
                return False
        saved = record['selection']
        rows = saved['pool']
        if not isinstance(rows, list) or len(rows) > MAX_REPLAY_CANDIDATES:
            return False
        if (any(type(saved[k]) is not int for k in ('schema_version', 'ranked_count', 'rerank_candidates',
                                                   'omitted_tail', 'top_k')) or saved['omitted_tail'] < 0
                or type(record['rerank_requested']) is not bool
                or bool(saved['rerank_candidates']) != (record['rerank_requested'] and bool(rows))
                or bool(saved['rerank_candidates']) != (record['rerank_id'] is not None)):
            return False
        window = min(len(rows) + saved['omitted_tail'], 2 * saved['top_k'])
        limit = record['rerank_limit']
        if record['rerank_requested']:
            if type(limit) is not int or limit <= 0:
                return False
            window = min(window, limit)
        elif limit is not None:
            return False
        if saved['ranked_count'] != window:
            return False
        pool, ranked = [], []
        for row in rows:
            key = row['chunk_id']
            if not isinstance(key, str) or not 0 < len(key) <= 128 or isinstance(row['relevance'], bool):
                return False
            if versions is not None:
                version, _, seq = key.rpartition('_chunk_')
                if (not re.fullmatch(r'0|[1-9][0-9]*', seq)
                        or int(seq) >= versions.get(version, 0)):
                    return False
            pool.append({'id': key, 'cosine_distance': row['cosine_distance']})
            if row['rank'] is not None:
                if type(row['rank']) is not int:
                    return False
                ranked.append(dict(id=key, rank=row['rank'], rerank_logit=row['rerank_logit']))
        ranked.sort(key=lambda r: r['rank'])
        final, canonical = select_candidates(pool, ranked, top_k=saved['top_k'],
                                              min_relevance=saved['min_relevance'])
        canonical['omitted_tail'] = saved['omitted_tail']
        if saved != canonical or len(final) != len(evidence):
            return False
        for i, (hit, item) in enumerate(zip(final, evidence)):
            # Evidence.relevance is NUMERIC(6,4); the selection retains full precision.
            if (item['rank'] != i or item['chunk_id'] != hit['id']
                    or not math.isclose(item['relevance'], hit['relevance'], abs_tol=.000050001)):
                return False
        decision = select_context_v1(final, record['answerable_min'], record['context_min'])
        policy = snapshot['source_policy']
        source = 'documents' if decision.answerable else ('insufficient' if policy == 'strict' else 'general')
        return (policy in ('strict', 'smart') and snapshot['source'] == source
                and snapshot['top_relevance'] == decision.top_relevance
                and snapshot['score_basis'] == decision.score_basis
                and snapshot['selection_reason'] == decision.reason
                and snapshot['context_chunk_ids'] == [r['id'] for r in decision.selected_documents]
                and _valid_shadow(record['shadow'], *shadow_input(saved)))
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def _valid_shadow(shadow, scores, basis):
    # The v1 width is frozen. Later policies must retain this validator for old rows.
    if not isinstance(shadow, dict) or shadow.get('policy_version') != 'shadow-v1':
        return False
    return (shadow == assess_band(scores, basis, width_factor=1.0)
            and type(shadow['n_scored']) is int and not isinstance(shadow['value'], bool)
            and not isinstance(shadow['thresholds'].get('min_scores'), bool))
