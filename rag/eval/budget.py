"""Offline M3C-13 paired candidate budgets on frozen T2Ranking results."""

import hashlib
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter_ns

from rag.eval.artifacts import finite, read_results
from rag.eval.metrics import latency_percentiles, mrr_at_k
from rag.llm import select_context_results
from rag.scoring import compute_relevance, rrf_fuse
from rag.selection import select_candidates


ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'docs/eval/runs'
MODEL = 'BAAI/bge-reranker-base'
REVISION = '2cfc18c9415c912f9d8155881c133215df768a70'
BUDGETS = ('off', '5', '6', '10', '20', 'all')
ANSWERABLE_MIN = 0.75
CONTEXT_MIN = 0.35
INPUTS = {
    'vector_bge': RUNS / 'vector_bge.jsonl',
    'bm25': RUNS / 'bm25.jsonl',
    'corpus': ROOT / 'data/eval/t2ranking_corpus.jsonl',
}


def rebuild_pool(vector, lexical, corpus):
    for row, variant in ((vector, 'vector_bge'), (lexical, 'bm25')):
        ids = row['retrieved_ids']
        scores = row['relevances']
        if (row['variant'] != variant or row['error'] is not None or not ids
                or len(set(ids)) != len(ids) or len(ids) != len(scores)
                or not all(finite(s) and 0 <= s <= 1 for s in scores)
                or (variant == 'bm25' and any(scores))):
            raise ValueError(f'invalid {variant} source')
    if any(vector[k] != lexical[k] for k in ('qid', 'query', 'gold_doc_ids')):
        raise ValueError('mismatched query or labels')
    v, b = vector['retrieved_ids'], lexical['retrieved_ids']
    if not vector['gold_doc_ids'] or not all(corpus.get(i) for i in v + b + vector['gold_doc_ids']):
        raise ValueError('missing corpus document or labels')

    # The old vector runner kept only rounded relevance. BM25 has no cosine.
    distances = {i: 2 * (1 - s) for i, s in zip(v, vector['relevances'], strict=True)}
    pool = []
    for i, score in rrf_fuse(v, b, k=60):
        row = dict(id=i, document=corpus[i], metadata={}, rrf_score=score,
                   cosine_distance=distances.get(i), distance=distances.get(i),
                   retrieved_by=[name for name, ids in [('vector', v), ('bm25', b)] if i in ids])
        row['relevance'] = compute_relevance(row)
        pool.append(row)
    return pool


def _ranking(variant):
    rows = read_results(RUNS / f'{variant}.jsonl', expected_variant=variant)
    return {r.qid: vars(r) for r in rows}


def _corpus(path):
    rows = {}
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            ident = row['doc_id']
            if not isinstance(ident, str) or not ident.isdecimal() or ident in rows:
                raise ValueError(f'invalid or duplicate doc_id in {path.name}')
            rows[ident] = row['text']
    return rows


def load_cases(*, full=False):
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in INPUTS.items()}
    vector = _ranking('vector_bge')
    lexical = _ranking('bm25')
    corpus = _corpus(INPUTS['corpus'])
    if len(vector) != 300 or vector.keys() != lexical.keys() or len(corpus) != 13536:
        raise ValueError('unexpected T2Ranking coverage')
    order = sorted(vector.keys() - {'7086'}, key=lambda q: hashlib.sha256(q.encode()).digest())
    split = {q: 'dev' if n < 4 else 'holdout' for n, q in enumerate(order[:8])}
    split['7086'] = 'probe'
    cases = {}
    for q, v in vector.items():
        if len(v['retrieved_ids']) != 20 or len(lexical[q]['retrieved_ids']) != 20:
            raise ValueError('expected 20 hits per source')
        cases[q] = dict(split=split.get(q), pool=rebuild_pool(v, lexical[q], corpus),
                        query=v['query'], gold=set(v['gold_doc_ids']))
    return hashes, cases if full else {q: cases[q] for q in split}


def historical_summary(cases, fused, old):
    """M1 only saved the first 20 ranks. Never infer raw logits or smaller-budget rankings."""
    if not cases or cases.keys() != fused.keys() or cases.keys() != old.keys():
        raise ValueError('historical qid mismatch')
    before, after, times = [], [], []
    hits = {k: 0 for k in (5, 6, 10, 20)}
    for q, case in cases.items():
        pool = [r['id'] for r in case['pool']]
        gold = case['gold']
        for row in (fused[q], old[q]):
            ids = row['retrieved_ids']
            if (row['error'] is not None or row['query'] != case['query'] or row['qid'] != q
                    or set(row['gold_doc_ids']) != gold or len(ids) != 20 or not set(ids) <= set(pool)):
                raise ValueError(f'inconsistent historical ranking {q}')
        if fused[q]['retrieved_ids'] != pool[:20]:
            raise ValueError(f'RRF order mismatch {q}')
        for k in hits:
            hits[k] += bool(gold.intersection(pool[:k]))
        before.append(mrr_at_k(pool, gold, 10))
        after.append(mrr_at_k(old[q]['retrieved_ids'], gold, 10))
        times.append(old[q]['stage_ms']['rerank'])
    timing = latency_percentiles(times)
    return dict(n=len(cases), rrf_mrr10=fmean(before), legacy_mrr10=fmean(after),
                legacy_p50_ms=timing['p50'], legacy_p95_ms=timing['p95'],
                **{f'rrf{k}_hits': count for k, count in hits.items()})


def history():
    _, cases = load_cases(full=True)
    return historical_summary(cases, _ranking('rrf'), _ranking('rrf_rerank'))


def window_size(pool, budget):
    if budget not in BUDGETS:
        raise ValueError('unknown budget')
    if budget == 'all':
        return len(pool)
    return min(len(pool), 6 if budget == 'off' else int(budget))


def _check_ranking(prefix, ids, logits, budget):
    if (len(ids) != len(prefix) or set(ids) != set(prefix)
            or len(logits) != (0 if budget == 'off' else len(ids))
            or not all(map(finite, logits)) or logits != sorted(logits, reverse=True)):
        raise ValueError('mismatched budget, candidates or logits')


def measure(retriever, query, pool, budget, *, clock=perf_counter_ns):
    n = window_size(pool, budget)
    start = clock()
    try:
        ranked = pool[:n]
        if budget != 'off':
            ranked = retriever._rerank_results(query, ranked, top_k=len(ranked))
    except Exception as exc:
        return dict(budget=budget, ms=(clock() - start) / 1e6, error=type(exc).__name__, ids=[], logits=[])
    elapsed = (clock() - start) / 1e6
    try:
        ids = [r['id'] for r in ranked]
        logits = [] if budget == 'off' else [r['rerank_logit'] for r in ranked]
        _check_ranking([r['id'] for r in pool[:n]], ids, logits, budget)
    except (KeyError, TypeError, ValueError):
        return dict(budget=budget, ms=elapsed, error='InvalidRanking', ids=[], logits=[])
    return dict(budget=budget, ms=elapsed, error=None, ids=ids, logits=logits)


def _select(pool, ranked):
    final, snapshot = select_candidates(pool, ranked, top_k=3, min_relevance=CONTEXT_MIN)
    decision = select_context_results(final, answerable_min=ANSWERABLE_MIN, context_min=CONTEXT_MIN)
    return [r['id'] for r in final], snapshot, decision


def evaluate(case, record):
    """Replay one actual ranked prefix. A failed attempt has no ranking metrics."""
    pool, gold = case['pool'], case['gold']
    ids, logits = record['ids'], record['logits']
    budget = record['budget']
    size = window_size(pool, budget)
    if (record['split'] != case['split'] or record['pool_n'] != len(pool)
            or not finite(record['ms']) or record['ms'] < 0):
        raise ValueError('inconsistent split, pool or timing')
    result = {k: record[k] for k in ('qid', 'split', 'budget', 'pool_n', 'ms', 'error')}
    result['window'] = size
    if record['error'] is not None:
        if ids or logits or not isinstance(record['error'], str) or not record['error']:
            raise ValueError('invalid failure record')
        return result

    prefix = {r['id']: r for r in pool[:size]}
    _check_ranking(prefix, ids, logits, budget)
    if budget == 'off':
        ranked = [prefix[i] for i in ids]
    else:
        ranked = [dict(prefix[i], rerank_logit=s) for i, s in zip(ids, logits, strict=True)]
    final, snapshot, assessment = _select(pool, ranked)
    context = [r['id'] for r in assessment.selected_documents]

    # Synthetic paired probe: remove gold only, never refill from unscored rows.
    residual = [r for r in ranked if r['id'] not in gold]
    rejected = None
    if 0 < len(residual) < len(ranked):
        reduced = [r for r in pool if r['id'] not in gold]
        _, _, probe = _select(reduced, residual)
        rejected = not probe.answerable
    return dict(result, ranked=snapshot['ranked_count'], scored=snapshot['rerank_candidates'],
                rr10=mrr_at_k(ids, gold, 10), first_hit=ids[0] in gold,
                final=final, final_hit=bool(gold.intersection(final)),
                context=context, context_hit=bool(gold.intersection(context)),
                reason=assessment.reason, proxy_reject=rejected)


def replay(meta, records, hashes, cases):
    """Reject a truncated run, incompatible provenance or an unpaired budget."""
    expected = dict(schema='m3c-budget-v1', model=MODEL, revision=REVISION, device='cpu',
                    activation='Identity', inputs=hashes, threads=5, interop=1)
    if any(meta.get(k) != v for k, v in expected.items()) or not meta.get('versions'):
        raise ValueError('incompatible run or inputs')
    paired = {}
    for row in records:
        key = (row['qid'], row['budget'])
        if key in paired or key[0] not in cases:
            raise ValueError('duplicate or unknown case')
        paired[key] = evaluate(cases[key[0]], row)
    if len(paired) != len(cases) * len(BUDGETS):
        raise ValueError('incomplete budget run')
    return [paired[q, b] for q in cases for b in BUDGETS]


def summarize(rows):
    ok = [row for row in rows if row['error'] is None]
    timing = latency_percentiles([r['ms'] for r in rows])
    probes = [r['proxy_reject'] for r in ok if r['proxy_reject'] is not None]
    return dict(attempts=len(rows), success=len(ok), failed=len(rows) - len(ok),
                scored=sum(r['scored'] for r in ok), first_hits=sum(r['first_hit'] for r in ok),
                final_hits=sum(r['final_hit'] for r in ok), context_hits=sum(r['context_hit'] for r in ok),
                rejects=sum(not r['context'] for r in ok), proxy_n=len(probes), proxy_rejects=sum(probes),
                mrr10=fmean(r['rr10'] for r in ok) if ok else None,
                p50_ms=timing['p50'], p95_ms=timing['p95'])
