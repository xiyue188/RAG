import json
import os
import sys
from pathlib import Path

import pytest


def source(variant, ids):
    return dict(qid='17', query='private query', variant=variant, gold_doc_ids=['b'],
                retrieved_ids=list(ids), relevances=[0.8, 0.0] if variant == 'vector_bge' else [0., 0.],
                error=None)


def test_rebuild_rrf_pairs_by_id_without_giving_bm25_fake_cosine():
    from rag.eval.budget import rebuild_pool

    rows = rebuild_pool(source('vector_bge', 'ab'), source('bm25', 'cb'),
                        {'c': 'C', 'b': 'B', 'a': 'A'})
    assert [r['id'] for r in rows] == ['b', 'a', 'c']
    assert rows[0]['cosine_distance'] == 2.0
    assert rows[1]['relevance'] == pytest.approx(.8)
    assert rows[2]['cosine_distance'] is None
    assert rows[2]['document'] == 'C'


@pytest.mark.parametrize('bad', [dict(qid='18'), dict(query='other'), dict(gold_doc_ids=['a']),
                                dict(variant='vector_bge'), dict(error='failed'),
                                dict(retrieved_ids=['c', 'c']), dict(relevances=[0.]),
                                dict(relevances=[float('nan'), 0.]), dict(retrieved_ids=['x', 'b'])])
def test_reject_misaligned_or_incomplete_sources(bad):
    from rag.eval.budget import rebuild_pool

    with pytest.raises(ValueError):
        rebuild_pool(source('vector_bge', 'ab'), source('bm25', 'cb') | bad,
                     {'a': 'A', 'b': 'B', 'c': 'C'})


def test_collect_each_window_independently_with_real_retriever_and_no_text():
    from rag.eval.budget import measure
    from rag.retriever import Retriever

    sizes = []

    class Encoder:
        def predict(self, pairs, activation_fn):
            sizes.append(len(pairs))
            assert pairs[0] == ['private query', 'private doc 0']
            assert type(activation_fn).__name__ == 'Identity'
            if len(pairs) == 10:
                raise RuntimeError('private details')
            return list(range(len(pairs)))

    retriever = Retriever.__new__(Retriever)
    retriever._reranker = Encoder()
    pool = [dict(id=str(i), document=f'private doc {i}') for i in range(23)]
    ticks = iter(range(0, 12_000_000, 1_000_000))
    records = [measure(retriever, 'private query', pool, budget, clock=lambda: next(ticks))
               for budget in ('off', '5', '6', '10', '20', 'all')]
    assert sizes == [5, 6, 10, 20, 23]
    assert all(r['ms'] == 1 for r in records)
    assert records[0]['ids'] == list('012345') and records[0]['logits'] == []
    assert records[1]['ids'] == list('43210') and records[1]['logits'] == [4, 3, 2, 1, 0]
    assert records[3]['error'] == 'RerankError' and records[3]['ids'] == []
    assert 'private' not in json.dumps(records)
    assert 'rerank_logit' not in pool[0]


def case_with_gold(*gold):
    return dict(split='holdout', gold=set(gold),
                pool=[dict(id=i, document='private', cosine_distance=.2) for i in 'abcdefg'])


def test_experiment_thresholds_are_independent_of_local_defaults(monkeypatch):
    from rag.eval.budget import _select

    monkeypatch.setattr('rag.llm.ANSWERABLE_MIN_RELEVANCE', .95)
    monkeypatch.setattr('rag.llm.RETRIEVAL_MIN_RELEVANCE', .85)
    pool = case_with_gold('a')['pool'][:3]
    pool[1]['cosine_distance'] = 1.2
    pool[2]['cosine_distance'] = 1.4
    final, _, context = _select(pool, pool)
    assert final == ['a', 'b']
    assert [r['id'] for r in context.selected_documents] == final
    pool[0]['cosine_distance'] = .6
    monkeypatch.setattr('rag.llm.ANSWERABLE_MIN_RELEVANCE', .5)
    assert not _select(pool, pool)[2].answerable


def recorded(**updates):
    return dict(qid='17', split='holdout', pool_n=7, budget='5', ms=10., error=None,
                ids=list('bacde'), logits=[3., 0., -1., -2., -3.]) | updates


def test_no_unscored_tail_in_mrr_or_synthetic_denominator():
    from rag.eval.budget import evaluate

    case = case_with_gold('f')
    five = evaluate(case, recorded())
    assert five['rr10'] == 0 and five['proxy_reject'] is None
    assert five['final'] == five['context'] == ['b', 'a']
    assert five['scored'] == 5 and five['ranked'] == 5
    off = evaluate(case, recorded(budget='off', ids=list('abcdef'), logits=[]))
    assert off['rr10'] == 1 / 6 and off['scored'] == 0 and off['ranked'] == 6
    assert off['context'] == list('abc') and not off['context_hit']
    assert not off['proxy_reject']
    assert 'private' not in json.dumps([five, off])


def test_selection_and_context_are_separate_and_proxy_never_promotes_a_tail_row():
    from rag.eval.budget import evaluate

    case = case_with_gold('b')
    rejected = evaluate(case, recorded(logits=[0., -1., -2., -3., -4.]))
    assert rejected['rr10'] == 1 and rejected['final_hit'] and not rejected['context_hit']
    assert rejected['context'] == [] and rejected['reason'] == 'below_answerable_min'
    assert evaluate(case, recorded())['proxy_reject'] is True
    assert evaluate(case_with_gold(*'abcde'), recorded())['proxy_reject'] is None


@pytest.mark.parametrize('updates', [dict(budget='6'), dict(pool_n=6), dict(split='dev'),
                                    dict(ids=list('bacdf')), dict(ids=list('bacdd')),
                                    dict(logits=[]), dict(logits=[True, 0, -1, -2, -3]),
                                    dict(logits=[0, 1, 2, 3, 4]), dict(ms=-1), dict(ms=float('inf')),
                                    dict(error='RerankError')])
def test_block_corrupt_budget_or_score_and_mislabeled_failure(updates):
    from rag.eval.budget import evaluate

    with pytest.raises(ValueError):
        evaluate(case_with_gold('b'), recorded(**updates))


def test_failures_remain_in_attempts_and_timing_but_are_not_zero_hits():
    from rag.eval.budget import evaluate, summarize

    case = case_with_gold('b')
    success = evaluate(case, recorded())
    failed = evaluate(case, recorded(qid='18', ids=[], logits=[], ms=110, error='RerankError'))
    summary = summarize([success, failed])
    assert (summary['attempts'], summary['failed'], summary['success']) == (2, 1, 1)
    assert summary['p50_ms'] == 60 and summary['p95_ms'] == pytest.approx(105)
    assert summary['context_hits'] == 1 and summary['mrr10'] == 1
    assert summary['proxy_n'] == 1 and summary['proxy_rejects'] == 1
    assert summarize([failed])['mrr10'] is None


def test_replay_rejects_incomplete_duplicate_or_incompatible_runs():
    from rag.eval.budget import MODEL, REVISION, replay

    cases = {'17': case_with_gold('f')}
    hashes = {'corpus': 'hash'}
    meta = dict(inputs=hashes, model=MODEL, revision=REVISION, device='cpu', threads=5,
                interop=1, schema='m3c-budget-v1', activation='Identity', versions={'torch': 'v'})
    rows = [recorded(budget='off', ids=list('abcdef'), logits=[]), recorded()]
    for budget, size in [('6', 6), ('10', 7), ('20', 7), ('all', 7)]:
        rows.append(recorded(budget=budget, ids=list('abcdefg'[:size]), logits=[0.] * size))
    result = replay(meta, rows, hashes, cases)
    assert len(result) == 6
    for bad in [rows[:-1], rows + [rows[0]], [recorded(qid='gone')] + rows[1:]]:
        with pytest.raises(ValueError):
            replay(meta, bad, hashes, cases)
    for change in [dict(inputs={}), dict(activation='sigmoid'), dict(schema='old'),
                   dict(revision='other'), dict(versions={})]:
        with pytest.raises(ValueError):
            replay(meta | change, rows, hashes, cases)


@pytest.mark.parametrize('legacy', [True, False], ids=['2.3.1', 'modern'])
def test_offline_cli_contract_both_encoder_versions(monkeypatch, tmp_path, legacy):
    import sentence_transformers
    import torch
    from rag.eval import budget
    from scripts import eval_budget

    snapshot = tmp_path / '.cache/huggingface/hub/models--BAAI--bge-reranker-base/snapshots' / budget.REVISION
    snapshot.mkdir(parents=True)
    calls = []

    def check_load(path, device):
        assert Path(path).is_absolute() and Path(path) == snapshot.resolve()
        assert device == 'cpu'
        assert os.environ['HF_HUB_OFFLINE'] == os.environ['TRANSFORMERS_OFFLINE'] == '1'
        calls.append('load')

    def scores(pairs, activation):
        assert isinstance(activation, torch.nn.Identity)
        calls.append(len(pairs))
        return activation(torch.arange(len(pairs), dtype=torch.float32))

    class Legacy:
        def __init__(self, model_name, device=None):
            check_load(model_name, device)
            self.model = torch.nn.Linear(1, 1, device=device)

        def predict(self, sentences, *, activation_fct=None):
            return scores(sentences, activation_fct)

    class Modern(torch.nn.Module):
        def __init__(self, model_name_or_path, *, device=None, local_files_only=False):
            super().__init__()
            check_load(model_name_or_path, device)
            assert local_files_only is True
            self.linear = torch.nn.Linear(1, 1, device=device)

        def predict(self, inputs, *, activation_fn=None):
            return scores(inputs, activation_fn)

    hashes = {'corpus': 'sha'}
    cases = {'17': dict(case_with_gold('f'), query='private query')}
    monkeypatch.setattr(budget, 'RUNS', tmp_path)
    monkeypatch.setattr(budget, 'load_cases', lambda: (hashes, cases))
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    monkeypatch.setattr(sys, 'argv', ['eval_budget.py', '--collect', '--run', 'm3c_budget_test.jsonl'])
    monkeypatch.setattr(sentence_transformers, 'CrossEncoder', Legacy if legacy else Modern)
    for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_HUB_DISABLE_TELEMETRY', 'TOKENIZERS_PARALLELISM'):
        monkeypatch.setenv(key, '0')
    for name, n in [('num_threads', 5), ('num_interop_threads', 1)]:
        monkeypatch.setattr(torch, 'set_' + name, lambda value, n=n: calls.append((value, n)))
        monkeypatch.setattr(torch, 'get_' + name, lambda n=n: n)
    assert eval_budget.main() == 0
    assert calls == [(5, 5), (1, 1), 'load', 1, 5, 6, 7, 7, 7]
    text = (tmp_path / 'm3c_budget_test.jsonl').read_text(encoding='utf-8')
    assert 'private' not in text
    meta, *rows = map(json.loads, text.splitlines())
    assert meta['device'] == 'cpu' and meta['torch_runtime'] == str(torch.__version__)
    assert meta['activation_arg'] == ('activation_fct' if legacy else 'activation_fn')
    assert len(budget.replay(meta, rows, hashes, cases)) == 6
    with pytest.raises(FileExistsError):
        eval_budget.main()


def test_missing_snapshot_never_falls_back_to_model_name(tmp_path):
    from scripts.eval_budget import load_encoder

    with pytest.raises(FileNotFoundError):
        load_encoder(lambda *a, **kw: pytest.fail('unexpected load'), tmp_path / 'missing')


def test_constructor_type_error_does_not_retry_without_offline_flag(tmp_path):
    from scripts.eval_budget import load_encoder

    calls = []

    def broken(path, *, device, local_files_only=False):
        calls.append(local_files_only)
        raise TypeError('inside model')

    with pytest.raises(TypeError, match='inside model'):
        load_encoder(broken, tmp_path)
    assert calls == [True]


def test_history_checks_order_and_never_uses_old_probabilities_as_logits():
    from rag.eval.budget import historical_summary

    ids = [str(i) for i in range(22)]
    cases = {'17': dict(query='q', gold={'7'}, pool=[dict(id=i) for i in ids])}
    fused = dict(qid='17', query='q', gold_doc_ids=['7'], retrieved_ids=ids[:20], error=None)
    old = dict(fused, retrieved_ids=ids[7:] + ids[:5], stage_ms={'rerank': 321.})
    stats = historical_summary(cases, {'17': fused}, {'17': old})
    assert stats['n'] == 1 and stats['rrf6_hits'] == 0 and stats['rrf10_hits'] == 1
    assert stats['rrf_mrr10'] == .125 and stats['legacy_mrr10'] == 1
    assert stats['legacy_p95_ms'] == 321.
    for changed in [dict(query='other'), dict(gold_doc_ids=['2']), dict(error='bad'),
                    dict(retrieved_ids=ids[1:21]), dict(retrieved_ids=ids[:19])]:
        with pytest.raises(ValueError):
            historical_summary(cases, {'17': fused | changed}, {'17': old})
    with pytest.raises(ValueError):
        historical_summary(cases, {'17': fused}, {})
    with pytest.raises(ValueError):
        historical_summary(cases, {'17': fused}, {'17': old | dict(retrieved_ids=ids[:19] + ['x'])})


def test_replay_can_recover_the_fixed_sample_and_holdout_without_model(monkeypatch):
    from rag.eval import budget
    from rag.retriever import Retriever

    path = budget.RUNS / 'm3c_budget_cpu.jsonl'
    if not path.exists() or not all(p.is_file() for p in budget.INPUTS.values()):
        pytest.skip('local measurement or frozen inputs not available')
    monkeypatch.setattr(Retriever, '_load_reranker', lambda self: pytest.fail('replay loaded a model'))
    hashes, cases = budget.load_cases()
    meta, *raw = map(json.loads, path.read_text(encoding='utf-8').splitlines())
    data = budget.replay(meta, raw, hashes, cases)
    assert len(data) == 54
    assert [q for q, c in cases.items() if c['split'] == 'holdout'] == ['15997', '10756', '13142', '19434']
    probe = {r['budget']: r for r in data if r['split'] == 'probe'}
    assert not probe['6']['context'] and probe['10']['context'][0] == '425653'
    assert [r['qid'] for r in data if r['budget'] == 'all' and r['final_hit'] and not r['context_hit']] == ['17735']
    assert all(set(r) == {'budget', 'ms', 'error', 'ids', 'logits', 'qid', 'split', 'pool_n'} for r in raw)


@pytest.mark.parametrize('bad', ['short', 'missing', 'wrong', 'nan'])
def test_incomplete_reranker_output_is_a_timed_failure(bad):
    from rag.eval.budget import measure

    class Broken:
        def _rerank_results(self, query, rows, top_k):
            if bad == 'missing':
                return rows
            scores = [dict(r, rerank_logit=0.) for r in rows]
            if bad == 'wrong':
                scores[0]['id'] = 'another'
            if bad == 'nan':
                scores[0]['rerank_logit'] = float('nan')
            return scores[:-1] if bad == 'short' else scores

    result = measure(Broken(), 'q', case_with_gold('b')['pool'], '5')
    assert result['error'] and result['ms'] >= 0
    assert result['ids'] == result['logits'] == []
