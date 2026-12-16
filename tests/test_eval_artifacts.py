'''Offline M1 compatibility and ranking-only runner contracts.'''

import json
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import pytest

from rag.eval import runner
from rag.eval.schema import EvalQuery
from rag.eval.variants import get


def legacy(**changes):
    row = dict(qid='1', query='q', variant='rrf_rerank', retrieved_ids=['a', 'b'],
               relevances=[0.6, 0.5], gold_doc_ids=['a'], latency_ms=3.0,
               stage_ms={'rerank': 1.5}, error=None)
    return {**row, **changes}


def write_rows(path, *rows):
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    return path


def test_same_filename_and_plausible_range_do_not_identify_double_sigmoid(tmp_path):
    path = write_rows(tmp_path / 'rrf_rerank.jsonl', legacy())
    with pytest.raises(ValueError, match='legacy'):
        list(runner.read_results(path))


@pytest.mark.parametrize('transform, scores, expected', [
    ('double_sigmoid_v1', [0.6, 0.5], [0.405465, 0.0]),
    ('sigmoid_v1', [0.6, 0.5], [0.6, 0.5]),
    ('sigmoid_v1', [0.9, 0.0], [0.9, 0.0]),
])
def test_explicit_old_layout_and_self_declared_v1(tmp_path, transform, scores, expected):
    from scripts.eval_answerability import load_variant

    path = write_rows(tmp_path / 'rrf_rerank.jsonl', legacy(relevances=scores))
    before = path.read_bytes()
    rows = load_variant(tmp_path, 'rrf_rerank', 'rerank', legacy_scores=transform)
    assert rows[0].relevances == pytest.approx(expected)
    assert path.read_bytes() == before
    write_rows(path, legacy(relevances=scores, schema_version=1, score_basis='rerank',
                            transform_version=transform))
    assert load_variant(tmp_path, 'rrf_rerank', 'rerank')[0].relevances == pytest.approx(expected)


@pytest.mark.parametrize('changes', [
    {'schema_version': 99}, {'transform_version': 'unknown'}, {'score_basis': 'cosine'},
    {'relevances': [0.9, 0.5]}, {'relevances': [0.6]}, {'relevances': [True, 0.5]},
    {'relevances': [float('nan'), 0.5]}, {'relevances': [float('inf'), 0.5]},
    {'retrieved_ids': ['a', 'a']}, {'extra': 'unknown'},
])
def test_invalid_version_or_score_is_blocked_before_comparison(tmp_path, changes):
    row = legacy(schema_version=1, score_basis='rerank', transform_version='double_sigmoid_v1')
    path = write_rows(tmp_path / 'results.jsonl', {**row, **changes})
    with pytest.raises(ValueError):
        list(runner.read_results(path))


def test_known_history_identified_by_bytes_and_never_overridden(tmp_path):
    path = Path(__file__).resolve().parents[1] / 'docs/eval/runs/rrf_rerank.jsonl'
    if not path.exists():
        pytest.skip('ignored M1 artifact unavailable')
    copied = tmp_path / 'renamed.jsonl'
    copied.write_bytes(path.read_bytes())
    rows = list(runner.read_results(copied))
    assert len(rows) == 300 and rows[0].transform_version == 'double_sigmoid_v1'
    assert rows[0].relevances[0] == 0.7301
    assert rows[0].rerank_scored_count is None
    with pytest.raises(ValueError):
        list(runner.read_results(copied, legacy_scores='sigmoid_v1'))
    copied.write_bytes(copied.read_bytes().replace(b'0.7301', b'0.7300', 1))
    with pytest.raises(ValueError):
        list(runner.read_results(copied))


class Encoder:
    config = SimpleNamespace(name_or_path='local/ranker', _commit_hash='rev-r')

    def predict(self, pairs, *, activation_fn):
        import torch

        assert len(pairs) == 3
        return activation_fn(torch.tensor([0., -2., 2.])).tolist()


@pytest.fixture
def engine(monkeypatch):
    def init(self, variant):
        self.variant = variant
        self.vectordb = SimpleNamespace(count=lambda: 8, collection_name='eval-test')
        config = SimpleNamespace(name_or_path='local/encoder', _commit_hash='rev-e')
        self.embedder = SimpleNamespace(model_name='local/encoder', model=SimpleNamespace(config=config))
        self.retriever = stub

    stub = runner.Retriever.__new__(runner.Retriever)
    stub._reranker = Encoder()
    stub.retrieve = lambda query, top_k: [
        {'id': 'a', 'document': 'A', 'cosine_distance': 0.2},
        {'id': 'b', 'document': 'B', 'cosine_distance': 0.8},
    ][:top_k]
    stub._bm25_search = lambda query, top_k: [
        {'id': 'a', 'document': 'A', 'bm25_score': 2.},
        {'id': 'c', 'document': 'C', 'bm25_score': 1.},
    ][:top_k]
    monkeypatch.setattr(runner.EvalRetriever, '__init__', init)
    return stub


def run(path, variant='rrf_rerank', count=1):
    queries = [EvalQuery(str(i), f'q{i}', {'c'}, source='fixture') for i in range(count)]
    return runner.run_variant(get(variant), queries, path, top_k=2)


def test_ranking_round_trip_records_full_union_and_actual_environment(engine, tmp_path):
    path = tmp_path / 'rrf_rerank.jsonl'
    written = run(path)
    row = json.loads(path.read_text(encoding='utf-8'))
    assert row['retrieved_ids'] == ['c', 'a']
    assert row['relevances'] == pytest.approx([0.880797078, 0.5])
    assert row['raw_scores'] == [2., 0.]
    assert row['schema_version'] == 2 and row['score_basis'] == 'rerank'
    assert row['transform_version'] == 'sigmoid_v1' and row['activation'] == 'identity'
    assert row['candidate_count'] == row['rerank_input_count'] == row['rerank_scored_count'] == 3
    assert row['vector_count'] == row['bm25_count'] == 2
    assert row['run']['purpose'] == 'ranking_only' and row['run']['top_k'] == 2
    assert row['run']['dependencies']['sentence-transformers'] == version('sentence-transformers')
    assert row['run']['dependencies']['torch'] == version('torch')
    assert row['run']['embedding_model'] == {'id': 'local/encoder', 'revision': 'rev-e'}
    assert row['rerank_model'] == {'id': 'local/ranker', 'revision': 'rev-r'}
    assert list(runner.read_results(path)) == written
    from scripts.eval_answerability import load_variant

    assert load_variant(tmp_path, 'rrf_rerank', 'rerank')[0].relevances == written[0].relevances
    with pytest.raises(ValueError):
        load_variant(tmp_path, 'rrf_rerank', 'rerank', legacy_scores='double_sigmoid_v1')


@pytest.mark.parametrize('bad', ['missing', 'short', 'nonfinite', 'wrong_id'])
def test_no_fallback_when_reranker_did_not_score_every_candidate(engine, tmp_path, bad):
    def broken(query, items, top_k):
        if bad == 'missing':
            return items
        rows = [dict(hit, rerank_logit=0.) for hit in items]
        if bad == 'short':
            return rows[:-1]
        if bad == 'nonfinite':
            rows[-1]['rerank_logit'] = float('inf')
        if bad == 'wrong_id':
            rows[-1]['id'] = 'unknown'
        return rows

    engine._rerank_results = broken
    path = tmp_path / 'rrf_rerank.jsonl'
    result, = run(path)
    assert result.error and not result.retrieved_ids
    saved, = runner.read_results(path)
    assert saved.failure_stage == 'rerank'
    assert saved.rerank_input_count == 3 and saved.rerank_scored_count == 0


def test_existing_artifact_is_never_overwritten(engine, tmp_path):
    path = write_rows(tmp_path / 'rrf_rerank.jsonl', legacy())
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        run(path)
    assert path.read_bytes() == before


@pytest.mark.parametrize('changes', [
    {'raw_scores': [None, 0.]}, {'raw_scores': [2., float('nan')]},
    {'activation': 'sigmoid'}, {'transform_version': 'double_sigmoid_v1'},
    {'rerank_scored_count': 2}, {'relevances': [0.6, 0.5]}, {'rerank_model': None},
    {'run': {'threshold_filter': True}}, {'run': {'dependencies': {}}},
    {'run': {'rerank_scope': 'production'}}, {'run': {'rrf_k': 0}},
])
def test_corrupt_current_record_cannot_be_compared(engine, tmp_path, changes):
    path = tmp_path / 'rrf_rerank.jsonl'
    run(path)
    row = json.loads(path.read_text(encoding='utf-8'))
    if 'run' in changes:
        row['run'].update(changes['run'])
    else:
        row.update(changes)
    write_rows(path, row)
    with pytest.raises(ValueError):
        list(runner.read_results(path))


def test_no_partial_comparison_after_interruption_or_mixed_files(engine, tmp_path):
    path = tmp_path / 'rrf_rerank.jsonl'
    rows = run(path, count=2)
    first, second = (json.loads(row.to_json()) for row in rows)
    for data in ([first], [first, first], [first, {**second, 'query': 'different'}],
                 [first, legacy(schema_version=1, score_basis='rerank', transform_version='sigmoid_v1')]):
        write_rows(path, *data)
        with pytest.raises(ValueError):
            next(runner.read_results(path))


def test_missing_vector_score_and_disabled_rerank_are_distinct(engine, tmp_path):
    engine.retrieve = lambda query, top_k: [{'id': 'a', 'cosine_distance': None}]
    failed, = run(tmp_path / 'vector_bge.jsonl', 'vector_bge')
    assert failed.failure_stage == 'vector' and failed.error
    bm25, = run(tmp_path / 'bm25.jsonl', 'bm25')
    assert bm25.score_basis == 'none' and bm25.raw_scores == [None, None]
    assert bm25.rerank_scored_count == 0 and bm25.rerank_model is None
    assert bm25.error is None


def test_failed_request_then_success_is_counted_in_score_and_saved_report(engine, tmp_path, monkeypatch):
    from scripts import run_eval

    rerank = engine._rerank_results

    def intermittent(query, hits, top_k):
        if query == 'q0':
            raise RuntimeError('sensitive backend detail')
        return rerank(query, hits, top_k)

    engine._rerank_results = intermittent
    path = tmp_path / 'rrf_rerank.jsonl'
    run(path, count=2)
    assert 'sensitive backend detail' not in path.read_text(encoding='utf-8')
    summary = run_eval.score_variant(path)
    assert summary['count'] == summary['failed'] == 1
    assert summary['rerank_input_count'] == 6 and summary['rerank_scored_count'] == 3
    report = tmp_path / 'report.md'
    monkeypatch.setattr('sys.argv', ['run_eval.py', 'score', '--runs-dir', str(tmp_path),
                                     '--out', str(report)])
    assert run_eval.main() != 0
    text = report.read_text(encoding='utf-8')
    assert 'failed' in text and 'sigmoid_v1' in text and '3/6' in text
    report.write_text('historical', encoding='utf-8')
    assert run_eval.main() != 0
    assert report.read_text(encoding='utf-8') == 'historical'


def test_cli_run_uses_isolated_directory_and_refuses_to_replace(engine, tmp_path, monkeypatch):
    from scripts import run_eval

    queries = write_rows(tmp_path / 'queries.jsonl', {'qid': '1', 'query': 'q', 'gold_doc_ids': ['a']})
    monkeypatch.setattr(run_eval, 'QUERIES_PATH', queries)
    monkeypatch.setattr('sys.argv', ['run_eval.py', 'run', '--variant', 'rrf', '--runs-dir',
                                     str(tmp_path / 'new')])
    assert run_eval.main() == 0
    path = tmp_path / 'new' / 'rrf.jsonl'
    before = path.read_bytes()
    assert run_eval.main() != 0
    assert path.read_bytes() == before
    row, = runner.read_results(path)
    assert row.raw_scores == [0.2, 0.8, None] and row.score_basis == 'cosine'


def test_legacy_override_does_not_accept_unknown_shapes_or_mixed_versions(tmp_path):
    path = tmp_path / 'rrf_rerank.jsonl'
    for row in (legacy(schema_version=99), legacy(extra=1), legacy(relevances=[0.7, -0.1])):
        write_rows(path, row)
        with pytest.raises(ValueError):
            list(runner.read_results(path, legacy_scores='double_sigmoid_v1'))
    write_rows(path, legacy(schema_version=1, score_basis='rerank', transform_version='sigmoid_v1'),
               legacy(qid='2', schema_version=1, score_basis='rerank', transform_version='double_sigmoid_v1'))
    with pytest.raises(ValueError):
        list(runner.read_results(path))


def test_conversion_is_labelled_and_cannot_repeat(tmp_path):
    from scripts.eval_answerability import load_variant

    path = tmp_path / 'rrf_rerank.jsonl'
    write_rows(path, legacy(relevances=[0.7311, 0.6]))
    converted, = load_variant(tmp_path, 'rrf_rerank', 'rerank', legacy_scores='double_sigmoid_v1')
    assert converted.relevances == pytest.approx([1., 0.405465])
    assert converted.transform_version == 'sigmoid_v1'
    assert converted.source_transform == 'double_sigmoid_v1'
    assert runner.QueryResult.from_json(converted.to_json()).relevances == converted.relevances


def test_new_answerability_keeps_true_cosine_zero_and_omits_lexical_only(engine, tmp_path):
    from scripts.eval_answerability import ranking_samples

    engine.retrieve = lambda query, top_k: [{'id': 'a', 'cosine_distance': 2.0}]
    rows = run(tmp_path / 'rrf.jsonl', 'rrf')
    assert rows[0].raw_scores == [2.0, None]
    positive, deleted = ranking_samples(rows, 3, 'cosine')
    assert positive.signals.n_scored == deleted.signals.n_scored == 1
    assert positive.signals.top1 == 0.


def test_legacy_rerank_without_rerank_stage_cannot_claim_success(tmp_path):
    path = write_rows(tmp_path / 'rrf_rerank.jsonl', legacy(stage_ms={'vector': 1.0}))
    with pytest.raises(ValueError):
        list(runner.read_results(path, legacy_scores='double_sigmoid_v1'))


def test_answerability_cli_rejects_unidentified_inputs_and_protects_reports(tmp_path, monkeypatch):
    from scripts import eval_answerability

    report = tmp_path / 'a1.md'
    write_rows(tmp_path / 'rrf.jsonl', legacy(variant='rrf'))
    monkeypatch.setattr('sys.argv', ['eval_answerability.py', '--runs-dir', str(tmp_path),
                                     '--out', str(report)])
    assert eval_answerability.main() == 1
    assert not report.exists()
    report.write_text('old', encoding='utf-8')
    assert eval_answerability.main() == 1
    assert report.read_text(encoding='utf-8') == 'old'


def test_cli_blocks_incompatible_query_groups(engine, tmp_path, monkeypatch):
    from scripts import run_eval

    run(tmp_path / 'rrf.jsonl', 'rrf')
    run(tmp_path / 'vector_bge.jsonl', 'vector_bge', count=2)
    output = tmp_path / 'result.md'
    monkeypatch.setattr('sys.argv', ['run_eval.py', 'score', '--runs-dir', str(tmp_path),
                                     '--out', str(output)])
    assert run_eval.main() == 1
    assert not output.exists()


def test_zero_rerank_experiment_is_not_a_completed_comparison(engine, tmp_path, monkeypatch):
    from scripts import run_eval

    engine.retrieve = engine._bm25_search = lambda query, top_k: []
    queries = write_rows(tmp_path / 'q.jsonl', {'qid': '1', 'query': 'q', 'gold_doc_ids': ['a']})
    monkeypatch.setattr(run_eval, 'QUERIES_PATH', queries)
    monkeypatch.setattr('sys.argv', ['run_eval.py', 'run', '--variant', 'rrf_rerank',
                                     '--runs-dir', str(tmp_path)])
    assert run_eval.main() == 1
    row, = runner.read_results(tmp_path / 'rrf_rerank.jsonl')
    assert row.candidate_count == row.rerank_scored_count == 0
    assert row.rerank_model is None and row.activation is None
    monkeypatch.setattr('sys.argv', ['run_eval.py', 'score', '--runs-dir', str(tmp_path)])
    assert run_eval.main() == 1


def test_unsorted_rerank_results_cannot_claim_valid_ranking(engine, tmp_path):
    path = tmp_path / 'rrf_rerank.jsonl'
    run(path)
    row = json.loads(path.read_text(encoding='utf-8'))
    for field in ('retrieved_ids', 'raw_scores', 'relevances'):
        row[field].reverse()
    write_rows(path, row)
    with pytest.raises(ValueError):
        list(runner.read_results(path))
