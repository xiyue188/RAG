'''A5 uses qid pairs. A broken or failed pair must never look like a tie.'''

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rag.eval.runner import QueryResult
from rag.eval.schema import EvalQuery


def runs():
    questions = [EvalQuery('a', 'P10大小', {'a1', 'a6'}), EvalQuery('b', '怎么走', {'b5'})]
    variants = {'vector_bge': [], 'bm25': [], 'rrf': []}
    for q in questions:
        ids = [f'{q.qid}{i}' for i in range(1, 21)]
        for name in variants:
            # The sixth vector candidate ends up fifth after fusion.
            order = ids.copy()
            if name == 'bm25':
                order[4:7] = [ids[5], ids[6], ids[4]]
            if name == 'rrf':
                order[4:7] = [ids[5], ids[4], ids[6]]
            variants[name].append(QueryResult(
                q.qid, q.query, name, order, [0.0] * 20, sorted(q.gold_doc_ids),
                0.0 if name == 'vector_bge' else 10.0, {},
            ))
    variants['rrf'].reverse()
    return questions, variants


def test_shuffled_qids_pair_by_id_and_use_macro_recall_not_hit_rate():
    from rag.eval.ablation import history, summarize

    questions, variants = runs()
    rows = history(questions, variants, expected=2)
    assert [(r.qid, r.group, r.before, r.after) for r in rows] == [
        ('a', 'keyword', .5, 1.0), ('b', 'other', 1.0, 0.0),
    ]
    stats = summarize(rows)
    assert (stats['wins'], stats['losses'], stats['ties']) == (1, 1, 0)
    assert (stats['before'], stats['after'], stats['delta']) == (.75, .5, -.25)
    assert stats['before_ms']['p50'] == 0.0
    assert stats['after_ms']['p95'] == 10.0
    assert stats['delta_ci'] == [-1, .5]
    assert summarize(rows[::-1]) == stats


def test_bootstrap_keeps_the_same_qid_on_both_sides():
    from rag.eval.ablation import history, summarize

    questions, variants = runs()
    rows = history(questions, variants, expected=2)
    ties = [replace(r, after=r.before) for r in rows]
    assert summarize(ties)['delta_ci'] == [0, 0]
    with pytest.raises(ValueError, match='qid'):
        summarize([rows[0], rows[0]])


@pytest.mark.parametrize('problem', [
    'missing', 'duplicate', 'extra', 'wrong_variant', 'text', 'gold', 'empty_gold',
    'short', 'duplicate_id', 'wrong_fusion', 'nan_latency', 'bad_relevance', 'wrong_count',
])
def test_incompatible_history_stops_before_scoring(problem):
    from rag.eval.ablation import history

    questions, variants = runs()
    bm = variants['bm25']
    if problem == 'missing':
        bm.pop()
    elif problem == 'duplicate':
        bm[1] = bm[0]
    elif problem == 'extra':
        bm.append(replace(bm[0], qid='extra'))
    elif problem == 'wrong_variant':
        bm[0].variant = 'vector_bge'
    elif problem == 'text':
        bm[0].query += '?'
    elif problem == 'gold':
        bm[0].gold_doc_ids = ['other']
    elif problem == 'empty_gold':
        questions[0].gold_doc_ids.clear()
    elif problem == 'short':
        bm[0].retrieved_ids.pop()
    elif problem == 'duplicate_id':
        bm[0].retrieved_ids[-1] = 'a1'
    elif problem == 'wrong_fusion':
        variants['rrf'][0].retrieved_ids.reverse()
    elif problem == 'nan_latency':
        bm[0].latency_ms = float('nan')
    elif problem == 'bad_relevance':
        bm[0].relevances[0] = float('inf')
    with pytest.raises(ValueError):
        history(questions, variants, expected=300 if problem == 'wrong_count' else 2)


def test_failed_arm_keeps_attempted_denominator_without_imputing_zero():
    from rag.eval.ablation import history, summarize

    questions, variants = runs()
    variants['rrf'][0] = replace(variants['rrf'][0], retrieved_ids=[], relevances=[],
                                 error='TimeoutError: private detail', latency_ms=999.0)
    rows = history(questions, variants, expected=2)
    stats = summarize(rows)
    assert (stats['attempted'], stats['paired'], stats['failed']) == (2, 1, 1)
    assert stats['delta'] == .5 and stats['after_ms']['p95'] == 10.0
    assert rows[1].after is None and 'private detail' not in str(rows[1])
    assert summarize(rows[1:])['delta'] is None
    assert summarize(rows[1:])['after_ms'] is None


def test_followup_resolves_first_and_applies_short_gate_and_fallback():
    from rag.eval.ablation import followup

    assert followup('北京', '怎么走', 'resolved') == '怎么走'
    assert followup('北京', '怎么走', 'entity') == '北京 怎么走'
    assert followup('北京怎么走', '票价多少', 'concat') == '北京怎么走 票价多少'
    assert followup('北京', '它在哪里', 'resolved') == '北京在哪里'
    assert followup('北京', '它' + '问' * 19, 'current') == '北京' + '问' * 19
    assert followup('北京', '问' * 20, 'current') == '北京 ' + '问' * 20
    assert followup('CSV', '怎么读', 'entity') == '怎么读'
    assert followup('CSV', '怎么读', 'current') == 'CSV 怎么读'
    assert followup('CSV', 'CSV', 'current') == 'CSV'


class Axes:
    def encode_query(self, text, to_list):
        if text == 'broken':
            raise TimeoutError('do not copy query or prompt')
        return {'original': [1, 0], 'alias': [0, 1], 'other': [0, -1]}[text]


def tiny_index():
    from rag.eval.ablation import MemoryIndex
    from rag.eval.schema import EvalDoc

    docs = [EvalDoc(str(i), str(i)) for i in range(10)]
    return MemoryIndex(docs, np.array([[.8, .6]] * 5 + [[0, 1]] + [[-.8, -.6]] * 4))


def test_real_retriever_runs_off_and_on_with_dedup_and_max_relevance():
    from rag.eval.ablation import search

    index = tiny_index()
    q = EvalQuery('1', 'original', {'5'})
    off = search(index, Axes(), q, 'off')
    on = search(index, Axes(), q, 'on', rewrites=('alias', 'other'))
    assert off.retrieved_ids == ['0', '1', '2', '3', '4']
    assert on.retrieved_ids == ['5', '0', '1', '2', '3']
    assert on.relevances == pytest.approx([1, .9, .9, .9, .9])
    assert off.latency_ms >= 0 and on.latency_ms >= 0
    assert (off.candidate_count, on.candidate_count) == (10, 10)


@pytest.mark.parametrize('rewrites', [('broken', 'alias'), ('alias', 'alias'), ('original',)])
def test_failed_or_silently_skipped_expansion_is_not_a_valid_result(rewrites):
    from rag.eval.ablation import search

    result = search(tiny_index(), Axes(), EvalQuery('1', 'original', {'5'}), 'on', rewrites=rewrites)
    assert result.error and 'prompt' not in result.error
    assert result.retrieved_ids == []


def test_memory_pool_includes_gold_and_both_top_fives_and_blocks_missing_docs():
    from rag.eval.ablation import pool
    from rag.eval.schema import EvalDoc

    questions, variants = runs()
    docs = [EvalDoc(f'a{i}', 'text') for i in range(7, 0, -1)]
    selected = pool({'a'}, questions, variants, docs)
    assert [doc.doc_id for doc in selected] == ['a1', 'a2', 'a3', 'a4', 'a5', 'a6']
    with pytest.raises(ValueError):
        pool({'a'}, questions, variants, docs[:-1])
    with pytest.raises(ValueError):
        pool({'a'}, questions, variants, docs + [docs[-1]])


def test_fixed_cases_do_not_cross_qids_or_duplicate_original():
    from rag.eval.ablation import load_cases

    cases = load_cases()
    assert len(cases) == len({case.qid for case in cases}) == 100
    assert all(len(set(case.rewrites)) == 2 for case in cases)
    assert {'switch', 'ellipsis'} <= {case.kind for case in cases}
    assert all(case.previous and len(case.short) <= 20 for case in cases if case.kind)


def test_local_history_integrity_when_available():
    from rag.eval.ablation import HISTORY, history, load_cases, summarize
    from rag.eval.runner import read_results
    from rag.eval.schema import read_queries

    root = Path(__file__).resolve().parents[1]
    source = root / 'data/eval/t2ranking_queries.jsonl'
    paths = {name: root / f'docs/eval/runs/{name}.jsonl' for name in HISTORY}
    if not all(path.is_file() for path in (source, *paths.values())):
        pytest.skip('M1 artifacts are local and gitignored')
    questions = read_queries(source)
    rows = history(questions, {name: list(read_results(path)) for name, path in paths.items()})
    stats = summarize(rows)
    assert (stats['paired'], stats['wins'], stats['losses']) == (300, 31, 40)
    assert stats['before'] == pytest.approx(.70699849)
    assert stats['after'] == pytest.approx(.70829222)
    texts = {q.qid: q.query for q in questions}
    for case in load_cases():
        assert texts[case.qid] not in case.rewrites


@pytest.mark.parametrize('modern', [False, True])
def test_snapshot_supports_legacy_and_modern_constructor_and_encode(tmp_path, modern):
    from config import BGE_ZH_QUERY_PREFIX
    from scripts.eval_ablation import load_embedder

    class Legacy:
        def __init__(self, model_name_or_path, device=None):
            assert Path(model_name_or_path) == tmp_path and device == 'cpu'

        def encode(self, sentences, batch_size, show_progress_bar, convert_to_numpy,
                   normalize_embeddings):
            assert convert_to_numpy and normalize_embeddings and batch_size > 0
            return np.array([[len(text)] for text in sentences])

    class Modern(Legacy):
        def __init__(self, model_name_or_path, *, device, local_files_only=False):
            assert local_files_only
            super().__init__(model_name_or_path, device=device)

    with pytest.raises(FileNotFoundError):
        load_embedder(tmp_path, Legacy)
    for name in ('modules.json', 'config.json', 'model.safetensors', 'tokenizer.json',
                 'tokenizer_config.json', 'vocab.txt', '1_Pooling/config.json'):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
    with pytest.raises(FileNotFoundError):
        load_embedder(tmp_path, Legacy)
    for name in ('config_sentence_transformers.json', 'sentence_bert_config.json', 'README.md'):
        (tmp_path / name).touch()
    embedder = load_embedder(tmp_path, Modern if modern else Legacy)
    assert embedder.encode_query('北京') == [len(BGE_ZH_QUERY_PREFIX) + 2]
    assert embedder.encode_documents(['北京'], batch_size=8) == [[2]]


def test_split_and_individual_gains_are_reported_even_when_aggregate_is_flat():
    from rag.eval.ablation import history, report

    questions, variants = runs()
    rows = history(questions, variants, expected=2)
    result = report(rows, details=True)
    assert [(row['qid'], row['delta']) for row in result['rows']] == [('a', .5), ('b', -1)]
    assert [(row['before_pool_n'], row['after_pool_n']) for row in result['rows']] == [(20, 20)] * 2
    assert result['all']['keyword']['wins'] == 1
    assert result['all']['other']['losses'] == 1
    assert sum(result[key]['all']['paired'] for key in ('dev', 'holdout')) == 2


def test_offline_experiment_shares_split_and_preserves_partial_failures():
    from rag.eval.ablation import Case, experiment

    cases = [Case('a', ('alias', 'other'), 'ellipsis', 'CSV', 'original'),
             Case('b', ('broken', 'other'), '', '', '')]
    questions = [EvalQuery('a', 'original', {'5'}), EvalQuery('b', 'original', {'5'})]
    results = experiment(tiny_index(), Axes(), questions, cases)
    first, second = results['multi_query']
    assert (first.before, first.after) == (0, 1)
    assert second.after is None and second.failures == ['on:TimeoutError']
    assert first.before_pool_n == first.after_pool_n == 10
    assert second.after_pool_n is None
    assert results['entity'][0].split == results['concat'][0].split == first.split
    assert results['entity'][0].after == 0
    assert results['current'][0].failures == ['current:KeyError']
    with pytest.raises(ValueError, match='qid'):
        experiment(tiny_index(), Axes(), questions[:1], cases)
