import json

import pytest

from rag.llm import select_context_results
from rag.retriever import Retriever


def row(key, distance=None):
    return {'id': key, 'cosine_distance': distance, 'document': 'private text ' + key,
            'metadata': {'file': 'private.md'}}


def search(monkeypatch, *, rerank=False, threshold=True):
    retriever = Retriever.__new__(Retriever)
    vector = [row(k, d) for k, d in zip('abcdex', (.2, .6, 1.6, .3, .4, .5))]
    lexical = [row(k) for k in 'bzcdy']
    retriever.retrieve = lambda *args, **kwargs: vector
    retriever._bm25_search = lambda *args, **kwargs: lexical
    if rerank:
        class Encoder:
            def predict(self, pairs, activation_fn):
                assert len(pairs) == 5
                return [0., -1., 1., 2., 3.]

        monkeypatch.setattr('rag.retriever.RERANK_TOP_K', 5)
        retriever._reranker = Encoder()
    return retriever.retrieve_advanced('q', mode='all', top_k=3, enable_hybrid=True,
        enable_multi_query=False, enable_rerank=rerank, enable_threshold=threshold)


def test_window_and_rank_are_not_the_highest_score(monkeypatch):
    output = search(monkeypatch)
    assert [r['id'] for r in output['results']] == ['b', 'd', 'a']
    assert output['stats']['top_relevance'] == pytest.approx(.9)
    snap = output['selection']
    assert [r['chunk_id'] for r in snap['pool']] == list('bcdazeyx')
    assert [r['reason'] for r in snap['pool']] == [
        'selected', 'below_threshold', 'selected', 'selected', 'no_signal', 'top_k',
        'outside_budget', 'outside_budget']
    assert snap['pool'][4]['relevance'] is None
    assert 'private' not in json.dumps(snap)


def test_exact_same_offline_and_online_reranked_selection(monkeypatch):
    result = search(monkeypatch, rerank=True)
    assert result['stats']['rerank_candidates'] == 5
    assert [r['id'] for r in result['results']] == ['z', 'a', 'd']
    assert select_context_results(result['results']).score_basis == 'rerank'
    from rag.selection import select_candidates
    pool = [row(k, d) for k, d in zip('bcdazeyx', (.6, 1.6, .3, .2, None, .4, None, .5))]
    ranked = [dict(pool[i], rerank_logit=s) for i, s in [(4, 3.), (3, 2.), (2, 1.), (0, 0.), (1, -1.)]]
    final, snap = select_candidates(pool, ranked, top_k=3, min_relevance=.35)
    assert [r['id'] for r in final] == ['z', 'a', 'd']
    assert snap['pool'][0]['relevance'] == .5
    assert snap['pool'][1]['reason'] == 'below_threshold'
    assert snap['pool'][5]['reason'] == 'outside_budget'
    assert snap == result['selection']
    assert select_context_results(final).selected_documents == tuple(final)


def test_threshold_off_preserves_original_ranking(monkeypatch):
    result = search(monkeypatch, threshold=False)
    assert [r['id'] for r in result['results']] == list('bcd')
    assert [r['id'] for r in select_context_results(result['results']).selected_documents] == ['b', 'd']
    assert result['selection']['min_relevance'] is None


@pytest.mark.parametrize('bad', ['foreign', 'duplicate', 'partial', 'not-finite', 'skip'])
def test_invalid_ranking_cannot_be_reported_as_a_complete_batch(bad):
    from rag.selection import select_candidates
    pool = [row('a', .4), row('b', .1)]
    ranked = {'foreign': [row('new')], 'duplicate': [pool[0]] * 2,
              'partial': [dict(pool[0], rerank_logit=0.), pool[1]],
              'not-finite': [dict(pool[0], rerank_logit=float('nan'))], 'skip': [pool[1]]}
    with pytest.raises(ValueError):
        select_candidates(pool, ranked[bad])


def test_shadow_uses_only_scored_items_from_the_first_twenty_ranks():
    from rag.selection import select_candidates, shadow_input
    pool = [row(str(i), None if i == 1 else 2. if i == 0 else .5) for i in range(21)]
    pool[-1]['cosine_distance'] = 0.
    _, snapshot = select_candidates(pool, pool[:6])
    assert shadow_input(snapshot) == ([0.] + [.75] * 18, 'cosine')
    _, snapshot = select_candidates(pool, [dict(pool[0], rerank_logit=0.)])
    assert shadow_input(snapshot) == ([.5], 'rerank')
    assert shadow_input(select_candidates([], [])[1]) == ([], 'cosine')
    assert shadow_input(select_candidates(pool[1:2], pool[1:2])[1]) == ([], 'none')


def test_invalid_replay_is_not_silently_accepted():
    from backend.services.run_replay import _validate_snapshot
    state = dict(schema_version=1, answer_offset_unit='utf16_code_unit', context_chunk_ids=[],
                 cited_chunk_ids=[], citation_occurrences=[])
    assert _validate_snapshot(state, 'answer', []) is not None
    state['retrieval'] = {'selection': {'pool': [{'document': 'do not send'}]}}
    assert _validate_snapshot(state, 'answer', []) is None


@pytest.mark.parametrize('tamper', ['threshold', 'decision', 'score', 'extra_field', 'rank', 'foreign', 'top',
                                    'order', 'empty', 'basis', 'reason', 'source', 'limit', 'context_min'])
def test_replay_checks_recorded_selection_and_shadow(monkeypatch, tamper):
    from backend.services.retrieval_facts import capture
    from backend.services.run_replay import _validate_snapshot
    output = search(monkeypatch, rerank=True)
    facts = capture(output, None)
    candidates = [dict(chunk_id=hit['id'], rank=i, file=None, retrieved_by=None,
                       used_in_answer=False, relevance=round(hit['relevance'], 4))
                  for i, hit in enumerate(output['results'])]
    state = dict(schema_version=1, answer_offset_unit='utf16_code_unit', context_chunk_ids=list('zad'),
                 cited_chunk_ids=[], citation_occurrences=[], retrieval=facts, source='documents', source_policy='strict',
                 top_relevance=output['stats']['top_relevance'], score_basis='rerank', selection_reason='selected')
    assert _validate_snapshot(state, 'answer', candidates) is not None
    if tamper == 'threshold':
        facts['shadow']['thresholds']['lower'] = .3
    elif tamper == 'decision':
        facts['shadow'].update(reason='below_threshold', classification='unanswerable')
    elif tamper == 'score':
        facts['shadow']['value'] = .1
    elif tamper == 'extra_field':
        facts['selection']['pool'][0]['document'] = 'private'
    elif tamper == 'rank':
        facts['selection']['pool'][0]['rank'] = 99
    elif tamper == 'foreign':
        candidates[0]['chunk_id'] = 'other'
    elif tamper == 'order':
        state['context_chunk_ids'].reverse()
    elif tamper == 'empty':
        state['context_chunk_ids'].clear()
    elif tamper == 'basis':
        state['score_basis'] = 'cosine'
    elif tamper == 'reason':
        state['selection_reason'] = 'no_results'
    elif tamper == 'source':
        state['source'] = 'general'
    elif tamper == 'limit':
        facts['rerank_limit'] = 6
    elif tamper == 'context_min':
        facts['context_min'] = .99
    else:
        state['top_relevance'] = .52
    assert _validate_snapshot(state, 'answer', candidates) is None


@pytest.mark.parametrize('size', [3, 6, 7])
def test_replay_checks_production_window(monkeypatch, size):
    from backend.services.retrieval_facts import capture
    from backend.services.run_replay import _validate_snapshot
    from rag.selection import select_candidates
    pool = [row(str(i), d) for i, d in enumerate([None, 1.7, .1, .2, .3, .4, .5])]
    output = search(monkeypatch)
    hits, output['selection'] = select_candidates(pool, pool[:size], top_k=3, min_relevance=.35)
    candidates = [dict(chunk_id=r['id'], rank=i, file=None, retrieved_by=None,
                       used_in_answer=False, relevance=r['relevance']) for i, r in enumerate(hits)]
    state = dict(schema_version=1, answer_offset_unit='utf16_code_unit', context_chunk_ids=[r['id'] for r in hits],
                 cited_chunk_ids=[], citation_occurrences=[], retrieval=capture(output, None),
                 source='documents', source_policy='smart', top_relevance=.95, score_basis='cosine', selection_reason='selected')
    assert (_validate_snapshot(state, 'answer', candidates) is not None) == (size == 6)


@pytest.mark.parametrize('tail', [row('7', float('nan')), row('a' * 129, .1)])
def test_bad_unobserved_tail_cannot_change_generation(tail):
    from rag.selection import select_candidates, shadow_input
    prefix = [row(str(i), .1) for i in range(6)]
    final, selection = select_candidates(prefix + [tail], prefix, top_k=3)
    assert final == select_candidates(prefix, prefix, top_k=3)[0]
    assert selection['omitted_tail'] == 1
    assert shadow_input(selection) == ([], 'none')
    json.dumps(selection, allow_nan=False)
    with pytest.raises(ValueError):
        select_candidates([tail], [tail])
