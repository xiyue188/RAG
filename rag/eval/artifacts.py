'''Versioned ranking JSONL. Reads preserve stored scores, including M1 rounding.'''

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, fields
from importlib import metadata
from pathlib import Path
from typing import Iterator

from ..answerability import BASIS_COSINE, BASIS_NONE, BASIS_RERANK
from ..scoring import RRF_K_DEFAULT, compute_relevance
from .variants import Variant, get

SCHEMA_VERSION = 2
DOUBLE_SIGMOID = 'double_sigmoid_v1'
SIGMOID = 'sigmoid_v1'
LEGACY_SCORES = (DOUBLE_SIGMOID, SIGMOID)
DEPENDENCIES = ('sentence-transformers', 'transformers', 'torch', 'numpy',
                'chromadb', 'rank-bm25', 'jieba')

# Exact M1 bytes, including line endings. See docs/reviews/2026-12-12-paired.md
# and the two local M1 baselines. A filename or a range cannot prove provenance.
_M1 = {
    'edb2f8cf900473faaae273207f5c91387834e1c4158b8ccdc2e91468c4320715': 'rrf_rerank',
    'caad87fe0f97b0f7432a4c4bf67b03442bc1b8b3bed563a15d48503842028fa1': 'rrf',
    '39357811246524f14a5877bd2fbd40a59dde17d95c828cc6a9ade60ffc41392d': 'vector_bge',
    'b80cfc2b4f56bff383ae6c6b9bbe990a955b34605c07565b17b8b1b6f47ff145': 'vector_minilm',
    'f2bff3f7094e24d1d369a681263b7afdf4d50de33de96479833f429de41ebcd0': 'bm25',
}


def dependency_versions() -> dict:
    versions = {}
    for package in DEPENDENCIES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def model_identity(model, requested: str) -> dict:
    '''Inspect only already loaded models. Older SentenceTransformer wraps auto_model.'''
    config = getattr(model, 'config', None)
    if config is None and hasattr(model, '_first_module'):
        config = getattr(getattr(model._first_module(), 'auto_model', None), 'config', None)
    return {'id': getattr(config, 'name_or_path', None) or requested,
            'revision': getattr(config, '_commit_hash', None)}


def query_digest(rows) -> str:
    data = sorted((r.qid, r.query, sorted(r.gold_doc_ids)) for r in rows)
    return hashlib.sha256(json.dumps(data, ensure_ascii=False).encode()).hexdigest()


def comparison_key(rows: list[QueryResult]) -> tuple:
    '''Check matched inputs before a cross-variant report. Unknown M1 metadata stays unknown.'''
    run = rows[0].run or {}
    return (rows[0].schema_version, query_digest(rows), run.get('top_k'),
            run.get('sources'), run.get('corpus_size'), run.get('dependencies'))


def write_report(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as output:
        output.write('\n'.join(lines) + '\n')


def score_contract(variant: Variant) -> tuple[str, str]:
    if variant.use_rerank:
        return BASIS_RERANK, SIGMOID
    if variant.use_vector:
        return BASIS_COSINE, 'cosine_v1'
    return BASIS_NONE, 'none'


@dataclass
class QueryResult:
    qid: str
    query: str
    variant: str
    retrieved_ids: list[str]
    relevances: list[float]
    gold_doc_ids: list[str]
    latency_ms: float
    stage_ms: dict[str, float]
    error: str | None = None
    schema_version: int | None = None
    score_basis: str | None = None
    transform_version: str | None = None
    # M1 did not measure these fields. Never infer counts from the truncated list.
    run: dict | None = None
    vector_count: int | None = None
    bm25_count: int | None = None
    candidate_count: int | None = None
    rerank_input_count: int | None = None
    rerank_scored_count: int | None = None
    rerank_model: dict | None = None
    activation: str | None = None
    raw_scores: list[float | None] | None = None
    failure_stage: str | None = None
    source_transform: str | None = None

    def to_json(self) -> str:
        payload = asdict(self)
        if self.schema_version == 1:
            payload = {key: value for key, value in payload.items() if key in _V1_FIELDS}
        if self.source_transform is None:
            payload.pop('source_transform', None)
        else:
            payload['source_transform'] = self.source_transform
        _parse(payload)
        return json.dumps(payload, ensure_ascii=False, allow_nan=False)

    @classmethod
    def from_json(cls, line: str, *, legacy_scores: str | None = None) -> QueryResult:
        return _parse(json.loads(line, object_pairs_hook=_unique_keys), legacy_scores)


_OLD_FIELDS = {'qid', 'query', 'variant', 'retrieved_ids', 'relevances', 'gold_doc_ids',
               'latency_ms', 'stage_ms', 'error'}
_V1_FIELDS = _OLD_FIELDS | {'schema_version', 'score_basis', 'transform_version'}
_V2_FIELDS = {field.name for field in fields(QueryResult)} - {'source_transform'}


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate JSON key')
    return result


def finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _parse(data: dict, legacy_scores: str | None = None, known: str | None = None) -> QueryResult:
    if not isinstance(data, dict) or not _text(data.get('variant')):
        raise ValueError('invalid ranking record')
    variant = get(data['variant'])
    basis, transform = score_contract(variant)
    if legacy_scores is not None and legacy_scores not in LEGACY_SCORES:
        raise ValueError('unknown legacy score transform')
    if data.keys() == _OLD_FIELDS:
        if known is None and legacy_scores is None:
            raise ValueError('unknown legacy file, verify provenance before using --legacy-scores')
        if known is not None and (known != variant.id or (
                variant.use_rerank and legacy_scores == SIGMOID)):
            raise ValueError('legacy declaration conflicts with M1 fingerprint')
        if variant.use_rerank:
            transform = DOUBLE_SIGMOID if known else legacy_scores
        data.update(schema_version=1, score_basis=basis, transform_version=transform)
    elif legacy_scores is not None:
        raise ValueError('--legacy-scores only applies to unversioned M1 records')

    schema = data.get('schema_version')
    if type(schema) is not int or schema not in (1, SCHEMA_VERSION):
        raise ValueError('unknown schema_version')
    expected = _V1_FIELDS if schema == 1 else _V2_FIELDS
    if 'source_transform' in data:
        if (schema != 1 or data.get('transform_version') != SIGMOID
                or data['source_transform'] != DOUBLE_SIGMOID):
            raise ValueError('invalid score conversion history')
        expected = expected | {'source_transform'}
    if data.keys() != expected:
        raise ValueError('unexpected or missing ranking fields')
    row = QueryResult(**data)
    transforms = LEGACY_SCORES if schema == 1 and variant.use_rerank else (transform,)
    if row.score_basis != basis or row.transform_version not in transforms:
        raise ValueError('score_basis or transform_version conflicts with variant/schema')
    if not _text(row.qid) or not _text(row.query):
        raise ValueError('empty qid or query')
    for ids in (row.retrieved_ids, row.gold_doc_ids):
        if not isinstance(ids, list) or not all(map(_text, ids)) or len(set(ids)) != len(ids):
            raise ValueError('invalid or duplicate document ID')
    if row.error is not None and (not _text(row.error) or row.retrieved_ids):
        raise ValueError('invalid failure record')
    if not isinstance(row.stage_ms, dict) or any(
            not finite(t) or t < 0 for t in [row.latency_ms, *row.stage_ms.values()]):
        raise ValueError('invalid timing')
    if row.retrieved_ids and ('rerank' in row.stage_ms) != variant.use_rerank:
        raise ValueError('rerank stage conflicts with variant')
    # M1 rounded to four decimal places, allowing sigmoid(1) to round up to 0.7311.
    low, high = (0.5, 0.7311) if row.transform_version == DOUBLE_SIGMOID else (0., 1.)
    if basis == BASIS_NONE:
        high = 0.
    if (not isinstance(row.relevances, list) or len(row.relevances) != len(row.retrieved_ids)
            or any(not finite(s) or not low <= s <= high for s in row.relevances)):
        raise ValueError('missing or invalid relevance for score transform')
    if variant.use_rerank and row.relevances != sorted(row.relevances, reverse=True):
        raise ValueError('rerank scores are not in descending order')
    if schema == SCHEMA_VERSION:
        _validate_ranking(row, variant)
    return row


def _valid_model(info) -> bool:
    return (isinstance(info, dict) and info.keys() == {'id', 'revision'} and _text(info['id'])
            and (info['revision'] is None or _text(info['revision'])))


def _validate_ranking(row: QueryResult, variant: Variant) -> None:
    run = row.run
    if (not isinstance(run, dict) or run.get('purpose') != 'ranking_only'
            or run.get('threshold_filter') is not False
            or run.get('rerank_scope') != ('full_union' if variant.use_rerank else 'disabled')
            or run.get('rrf_k') != (RRF_K_DEFAULT if variant.fusion == 'rrf' else None)
            or not isinstance(run.get('sources'), list) or not run['sources']
            or not all(map(_text, run['sources']))
            or (variant.use_rerank and not _text(run.get('requested_reranker')))
            or not _text(run.get('collection')) or not _text(run.get('query_sha256'))
            or type(run.get('top_k')) is not int or run['top_k'] <= 0
            or type(run.get('query_count')) is not int or run['query_count'] <= 0
            or type(run.get('corpus_size')) is not int or run['corpus_size'] < 0
            or not _valid_model(run.get('embedding_model'))
            or not isinstance(run.get('dependencies'), dict)
            or not set(DEPENDENCIES) <= run['dependencies'].keys()
            or any(v is not None and not _text(v) for v in run['dependencies'].values())):
        raise ValueError('incomplete ranking metadata')
    if (row.error is None) != (row.failure_stage is None) or (
            row.error and row.failure_stage not in ('vector', 'bm25', 'fuse', 'rerank', 'score')):
        raise ValueError('invalid failure stage')
    counts = (row.vector_count, row.bm25_count, row.candidate_count,
              row.rerank_input_count, row.rerank_scored_count)
    if any(type(n) is not int or n < 0 for n in counts):
        raise ValueError('invalid candidate count')
    vector, bm25, pool, sent, scored = counts
    if (vector > (run['top_k'] if variant.use_vector else 0)
            or bm25 > (run['top_k'] if variant.use_bm25 else 0)
            or pool > vector + bm25 or (not row.error and pool < max(vector, bm25))
            or (not row.error and len(row.retrieved_ids) != min(pool, run['top_k']))):
        raise ValueError('candidate count inconsistent with ranking')
    if (sent != (pool if variant.use_rerank else 0)
            or scored != (0 if row.failure_stage == 'rerank' else sent)
            or row.activation != ('identity' if scored else None)
            or (scored and not _valid_model(row.rerank_model))
            or (row.rerank_model is not None and (not sent or not _valid_model(row.rerank_model)))):
        raise ValueError('invalid rerank counts, model or activation')
    if not isinstance(row.raw_scores, list) or len(row.raw_scores) != len(row.relevances):
        raise ValueError('missing raw scores')
    for raw, score in zip(row.raw_scores, row.relevances):
        if raw is None:
            if variant.use_rerank or not variant.use_bm25 or score != 0:
                raise ValueError('missing raw score')
        else:
            key = 'rerank_logit' if variant.use_rerank else 'cosine_distance'
            if (not finite(raw) or row.score_basis == BASIS_NONE
                    or not math.isclose(compute_relevance({key: raw}), score, rel_tol=1e-12)):
                raise ValueError('raw score disagrees with relevance')


def read_results(path: Path, *, legacy_scores: str | None = None,
                 expected_variant: str | None = None) -> Iterator[QueryResult]:
    '''Validate the exact bytes identified by the digest before exposing any rows.'''
    contents = path.read_bytes()
    known = _M1.get(hashlib.sha256(contents).hexdigest())
    rows = []
    seen = set()
    model = None
    for number, line in enumerate(contents.splitlines(), 1):
        if not line.strip():
            continue
        try:
            data = json.loads(line.decode('utf-8'), object_pairs_hook=_unique_keys)
            row = _parse(data, legacy_scores, known)
            if expected_variant is not None and row.variant != expected_variant:
                raise ValueError('wrong variant')
            if row.qid in seen:
                raise ValueError('duplicate qid')
            if rows and (row.variant != rows[0].variant or row.run != rows[0].run
                         or row.schema_version != rows[0].schema_version
                         or row.source_transform != rows[0].source_transform
                         or row.transform_version != rows[0].transform_version):
                raise ValueError('mixed runs or score versions')
            if row.rerank_model is not None:
                if model is not None and model != row.rerank_model:
                    raise ValueError('mixed rerank models')
                model = row.rerank_model
            seen.add(row.qid)
            rows.append(row)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f'{path.name}:{number}: {exc}') from None
    if not rows:
        raise ValueError(f'{path.name}: empty ranking file')
    run = rows[0].run
    if run and (run['query_count'] != len(rows) or run['query_sha256'] != query_digest(rows)):
        raise ValueError(f'{path.name}: incomplete or mismatched query set')
    yield from rows
