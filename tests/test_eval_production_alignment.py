"""Replay the two historical branches through both pipelines without loading a model."""

from collections import Counter

import pytest

from rag.eval import budget
from rag.llm import select_context_results
from rag.retriever import Retriever


@pytest.mark.skipif(not all(p.is_file() for p in budget.INPUTS.values()), reason='optional M1 data')
def test_three_hundred_frozen_pairs_match_production(monkeypatch):
    monkeypatch.setattr('rag.retriever.RRF_K', 60)
    monkeypatch.setattr('rag.retriever.HYBRID_TOP_K', 20)
    monkeypatch.setattr('rag.retriever.RETRIEVAL_MIN_RELEVANCE', .35)
    _, cases = budget.load_cases(full=True)
    vectors, terms = budget._ranking('vector_bge'), budget._ranking('bm25')
    summary = Counter()
    for qid, case in cases.items():
        pool = case['pool']
        by_id = {item['id']: item for item in pool}
        vector = [by_id[i] for i in vectors[qid]['retrieved_ids']]
        terms_only = [dict(id=i, document=by_id[i]['document']) for i in terms[qid]['retrieved_ids']]
        engine = Retriever.__new__(Retriever)
        engine.retrieve = lambda *a, **kw: vector[:kw['top_k']]
        engine._bm25_search = lambda *a, **kw: terms_only[:kw['top_k']]
        actual = engine.retrieve_advanced(case['query'], top_k=3, mode='global', enable_hybrid=True,
                                          enable_multi_query=False, enable_rerank=False, enable_threshold=True)
        expected, selection, decision = budget._select(pool, pool[:6])
        assert actual['selection'] == selection, qid
        assert [r['id'] for r in actual['results']] == expected, qid
        context = select_context_results(actual['results'], .75, .35)
        assert context.context == decision.context and decision.reason == context.reason, qid
        summary['pairs'] += 1
        summary['changed_from_first_three'] += expected != [r['id'] for r in pool[:3]]
        summary['pool_rows'] += len(pool)
        summary['context_hits'] += bool(case['gold'].intersection(r['id'] for r in context.selected_documents))
        summary['empty_context'] += not context.answerable
    assert summary['pairs'] == 300
    print(dict(summary))
