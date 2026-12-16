import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rag.eval.runner import QueryResult
from rag.shadow import assess_shadow


@pytest.mark.asyncio
@pytest.mark.parametrize('scores,basis', [
    ([], 'cosine'), ([], 'none'), ([0.8], 'cosine'), ([0], 'rerank'),
    ([1], 'rerank'), ([float('nan')], 'rerank'),
])
async def test_only_a_scored_gray_band_may_trigger_a_check(scores, basis):
    from rag.eval.gray_zone import verify_gray

    async def unexpected(*args):
        pytest.fail('non-gray verification')

    result = await verify_gray(assess_shadow(scores, basis), 'q', ['text'], verifier=unexpected)
    assert result == {'calls': 0, 'status': 'skipped', 'verdict': 'unknown'}


@pytest.mark.asyncio
async def test_no_default_checker_and_no_empty_evidence_call():
    from rag.eval.gray_zone import verify_gray

    async def unexpected(*args):
        pytest.fail('missing input')

    shadow = assess_shadow([0.79], 'rerank')
    assert await verify_gray(shadow, 'q', ['text']) == {
        'calls': 0, 'status': 'disabled', 'verdict': 'unknown',
    }
    for q, docs in [('q', []), (' ', ['doc']), ('q', [' ']), ('q', 'not a list')]:
        assert await verify_gray(shadow, q, docs, verifier=unexpected) == {
            'calls': 0, 'status': 'invalid_input', 'verdict': 'unknown',
        }


@pytest.mark.asyncio
@pytest.mark.parametrize('label,code', [
    ('是', 'yes'), ('否', 'no'), ('部分', 'partial'), ('未知', 'unknown'),
])
async def test_single_bounded_check_retains_only_the_verdict(label, code):
    from rag.eval.gray_zone import verify_gray

    seen = []

    async def checker(instruction, payload):
        seen.append((instruction, json.loads(payload)))
        return json.dumps({'verdict': label})

    shadow = assess_shadow([0.79], 'rerank')
    result = await verify_gray(shadow, '题' * 500, ['原' * 999] * 10, verifier=checker)
    assert result == {'calls': 1, 'status': 'ok', 'verdict': code}
    assert len(seen) == 1
    instruction, data = seen[0]
    assert 'verdict' in instruction and '原' not in instruction
    assert data == {'question': '题' * 256, 'passages': ['原' * 512] * 3}
    assert shadow['classification'] == 'uncertain'


@pytest.mark.asyncio
@pytest.mark.parametrize('response', [
    '是', '{"verdict":"是"} extra', '```json\n{"verdict":"是"}\n```',
    '{"verdict":"是","reason":"private"}', '{"verdict":"否","verdict":"是"}',
    '{"verdict":true}', '{"verdict":["是"]}', '{"verdict":"是 "}', '[["verdict","是"]]',
    '{"verdict":"是"}' + ' ' * 1000, None, {'verdict': '是'},
])
async def test_no_repair_or_retry_on_invalid_structure(response):
    from rag.eval.gray_zone import verify_gray

    attempts = []

    async def checker(*args):
        attempts.append(True)
        return response

    result = await verify_gray(assess_shadow([0.79], 'rerank'), 'q', ['doc'], verifier=checker)
    assert attempts == [True]
    assert result == {'calls': 1, 'status': 'invalid_output', 'verdict': 'unknown'}


def _history():
    def row(qid, variant, ids, scores):
        ranked = variant == 'rrf_rerank'
        return QueryResult(qid, 'private question ' + qid, variant, ids, scores,
                           ['1'], 1.0, {'rerank': 1.0} if ranked else {}, schema_version=1,
                           score_basis='rerank' if ranked else 'cosine',
                           transform_version='double_sigmoid_v1' if ranked else 'cosine_v1')

    ids = [str(i) for i in range(20)]
    scores = [0.9, 0.83] + [0.8] * 17 + [0.0]
    vector = [row(q, 'vector_bge', ids.copy(), scores.copy()) for q in '12']
    fused = [row(q, 'rrf', ids[1:] + ['21'], scores[1:] + [0.0]) for q in '21']
    ranked = [row(q, 'rrf_rerank', ids.copy(), [0.7] + [0.5] * 19) for q in '12']
    return vector, fused, ranked


def test_legacy_signal_membership_by_id_and_known_double_sigmoid_only_once():
    from rag.eval.gray_zone import build_probes

    groups = build_probes(*_history())
    cosine = groups['cosine'][0]
    assert len(cosine.scores) == 19  # Vector zero kept, lexical-only zero omitted.
    assert cosine.scores[-1] == 0.0
    assert cosine.deleted == (0.8,) * 17 + (0.0,)
    assert (cosine.n_gold, cosine.hits) == (1, 1)
    assert groups['rerank'][0].scores == (0.847298,) + (0.0,) * 19
    assert 'private' not in repr(groups)


def test_rounded_m1_upper_endpoint_stays_in_unit_interval():
    from rag.eval.gray_zone import build_probes

    runs = _history()
    runs[2][0].relevances[0] = 0.7311
    assert build_probes(*runs)['rerank'][0].scores[0] == 1.0


def test_runner_v2_round_trip_does_not_invert_single_sigmoid(tmp_path, monkeypatch):
    from rag.eval import runner
    from rag.eval.gray_zone import build_probes
    from rag.eval.schema import EvalQuery
    from rag.eval.variants import get

    def init(self, variant):
        self.variant = variant
        self.vectordb = SimpleNamespace(count=lambda: 20, collection_name='eval-test')
        self.embedder = SimpleNamespace(model_name='fixture', model=None)
        self.retriever = SimpleNamespace(
            retrieve=lambda query, top_k: [dict(id=str(i), cosine_distance=0.4) for i in range(20)],
            _bm25_search=lambda query, top_k: [dict(id=str(i), bm25_score=1.) for i in range(20)],
            _rerank_results=lambda query, items, top_k: [dict(d, rerank_logit=0.) for d in items],
            _reranker=SimpleNamespace(),
        )

    monkeypatch.setattr(runner.EvalRetriever, '__init__', init)
    rows = []
    for name in ('vector_bge', 'rrf', 'rrf_rerank'):
        path = tmp_path / f'{name}.jsonl'
        runner.run_variant(get(name), [EvalQuery('1', 'q', {'1'})], path)
        rows.append(list(runner.read_results(path, expected_variant=name)))
    groups = build_probes(*rows)
    assert groups['rerank'][0].scores == (0.5,) * 20
    assert groups['cosine'][0].scores == (0.8,) * 20
    rows[2][0].run['corpus_size'] = 21
    with pytest.raises(ValueError):
        build_probes(*rows)


@pytest.mark.parametrize('problem', [
    'duplicate', 'missing', 'wrong_basis', 'question', 'gold', 'error', 'short', 'repeated_id',
    'nan', 'bool', 'rerank_scale', 'rerank_order', 'no_rerank', 'mismatched_score', 'transform',
])
def test_incompatible_history_stops_comparison(problem):
    from rag.eval.gray_zone import build_probes

    vector, fused, ranked = _history()
    if problem == 'duplicate':
        vector.append(vector[0])
    elif problem == 'missing':
        fused.pop()
    elif problem == 'wrong_basis':
        fused[0].variant = 'rrf_rerank'
    elif problem == 'question':
        fused[0].query = 'other'
    elif problem == 'gold':
        ranked[0].gold_doc_ids = ['2']
    elif problem == 'error':
        ranked[0].error = 'private details'
    elif problem == 'short':
        fused[0].relevances.pop()
    elif problem == 'repeated_id':
        vector[0].retrieved_ids[1] = '0'
    elif problem == 'nan':
        ranked[0].relevances[0] = float('nan')
    elif problem == 'bool':
        vector[0].relevances[0] = True
    elif problem == 'rerank_scale':
        ranked[0].relevances[0] = 0.95
    elif problem == 'rerank_order':
        ranked[0].relevances.reverse()
    elif problem == 'no_rerank':
        ranked[0].stage_ms.clear()
    elif problem == 'mismatched_score':
        fused[0].relevances[-1] = 0.8
    elif problem == 'transform':
        ranked[0].transform_version = 'sigmoid_v1'
    with pytest.raises(ValueError) as exc:
        build_probes(vector, fused, ranked)
    assert 'private' not in str(exc.value)


def test_excludes_unchanged_and_emptied_deletions_but_keeps_no_signal_unknown():
    from rag.eval.gray_zone import build_probes, measure

    records = _history()
    for rows in records:
        for row in rows:
            row.gold_doc_ids = ['100'] if row.qid == '1' else [str(i) for i in range(20)]
    probes = build_probes(*records)
    result = measure(probes['cosine'], 'cosine', width_factor=1)
    assert result['no_hits'] == 1
    assert result['deleted']['n'] == result['deleted']['no_signal'] == 1
    assert result['deleted']['reject_rate'] == 0
    assert result['deleted']['gray'] == 0
    assert result['single_gold']['original']['n'] == 1
    assert result['single_hit']['original']['n'] == 0
    ranked = measure(probes['rerank'], 'rerank', width_factor=1)
    assert ranked['emptied'] == 1
    assert ranked['deleted']['n'] == 0
    assert ranked['deleted']['reject_rate'] is None


def test_width_sweep_distinguishes_gray_from_rejection_and_keeps_pair_denominators():
    from rag.eval.gray_zone import Probe, measure

    probes = [
        Probe('1', 1, 1, (0.83, 0.8, 0.8, 0.8, 0.8), (0.8,) * 4),
        Probe('2', 3, 1, (0.87, 0.83, 0.8, 0.8, 0.8), (0.83, 0.8, 0.8, 0.8)),
        Probe('3', 2, 2, (0.8,) * 5, (0.8,) * 3),
    ]
    control = measure(probes, 'cosine', width_factor=0)
    assert control['original']['reject_rate'] == control['deleted']['reject_rate'] == 2 / 3
    assert control['original']['gray'] == 0
    sweep = measure(probes, 'cosine', width_factor=1)
    assert sweep['original']['reject_rate'] == sweep['deleted']['reject_rate'] == 1 / 3
    assert sweep['original']['gray_rate'] == sweep['deleted']['gray_rate'] == 1 / 3
    assert sweep['single_gold']['original']['gray_rate'] == 1
    assert sweep['single_hit']['deleted']['reject_rate'] == 0.5
    assert sweep['deleted']['insufficient_scores'] == 1
    assert sweep['original']['rejected_qids'] == ['3']
    assert sweep['deleted']['gray_qids'] == ['2']


def test_holdout_membership_is_order_independent_and_shared_across_widths():
    from rag.eval.gray_zone import Probe, experiment

    probes = [Probe(str(i), 1, 1, (0.79, 0.6), (0.6,)) for i in range(300)]
    rows = experiment(probes, 'rerank')
    assert rows == experiment(probes[::-1], 'rerank')
    assert len(rows) == 12
    for factor in (0, 0.5, 1, 2):
        by_split = {r['split']: r for r in rows if r['width_factor'] == factor}
        assert by_split['all']['original']['n'] == 300
        assert by_split['dev']['original']['n'] == 240
        assert by_split['holdout']['original']['n'] == 60
        holdout = set(by_split['holdout']['deleted']['rejected_qids'])
        assert holdout.isdisjoint(by_split['dev']['deleted']['rejected_qids'])
        if factor:
            assert set(by_split['holdout']['original']['gray_qids']) == holdout
        else:
            assert not by_split['holdout']['original']['gray_qids']
    with pytest.raises(ValueError):
        experiment(probes[1:], 'rerank')
    with pytest.raises(ValueError):
        experiment(probes[1:] + probes[1:2], 'rerank')


def test_cli_refuses_unknown_artifacts_before_converting_legacy_scores(monkeypatch):
    from scripts.eval_gray_zone import run

    row = json.loads(_history()[0][0].to_json())
    for field in ('schema_version', 'score_basis', 'transform_version'):
        row.pop(field)
    monkeypatch.setattr(Path, 'read_bytes', lambda _: json.dumps(row).encode())
    with pytest.raises(ValueError, match='legacy'):
        run()


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', ['timeout', 'error', 'cancel'])
async def test_failed_check_is_unknown_without_private_details_and_cancellation_propagates(failure):
    from rag.eval.gray_zone import verify_gray

    attempts = []

    async def checker(*args):
        attempts.append(True)
        if failure == 'timeout':
            await asyncio.Event().wait()
        if failure == 'cancel':
            raise asyncio.CancelledError
        raise RuntimeError('private details')

    check = verify_gray(assess_shadow([0.79], 'rerank'), 'q', ['doc'], verifier=checker, timeout_s=0.05)
    if failure == 'cancel':
        with pytest.raises(asyncio.CancelledError):
            await check
    else:
        assert await check == {'calls': 1, 'status': failure, 'verdict': 'unknown'}
    assert attempts == [True]


@pytest.mark.asyncio
async def test_late_response_after_cancellation_cannot_turn_a_timeout_into_yes():
    from rag.eval.gray_zone import verify_gray

    async def late(*args):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return '{"verdict":"是"}'

    check = await verify_gray(assess_shadow([0.79], 'rerank'), 'q', ['text'],
                              verifier=late, timeout_s=0.01)
    assert check == {'calls': 1, 'status': 'timeout', 'verdict': 'unknown'}
