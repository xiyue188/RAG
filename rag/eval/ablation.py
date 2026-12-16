'''M3C-13 A5. Paired offline retrieval experiments, without a persistent index.'''

from __future__ import annotations

import csv
import math
import re
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import jieba.posseg as posseg
import numpy as np

from ..conversation import ConversationManager, ReferenceResolver
from ..retriever import Retriever
from ..scoring import rrf_fuse
from .artifacts import QueryResult
from .metrics import latency_percentiles, recall_at_k
from .schema import EvalDoc, EvalQuery

HISTORY = ('vector_bge', 'bm25', 'rrf')
CASES = Path(__file__).with_name('ablation_cases.csv')


@dataclass(frozen=True)
class Pair:
    qid: str
    group: str
    split: str
    gold: list[str]
    before: float | None
    after: float | None
    before_ms: float
    after_ms: float
    before_ids: list[str]
    after_ids: list[str]
    before_pool_n: int | None
    after_pool_n: int | None
    failures: list[str]


def _pair(q: EvalQuery, group: str, before: QueryResult, after: QueryResult,
          failures: list[str]) -> Pair:
    def score(result):
        return None if result.error else recall_at_k(result.retrieved_ids, q.gold_doc_ids, 5)

    split = 'dev' if sha256(q.qid.encode()).digest()[0] < 128 else 'holdout'
    return Pair(q.qid, group, split, sorted(q.gold_doc_ids), score(before), score(after),
                before.latency_ms, after.latency_ms, before.retrieved_ids[:5],
                after.retrieved_ids[:5], before.candidate_count, after.candidate_count, failures)


def _by_qid(items):
    index = {}
    for item in items:
        if not isinstance(item.qid, str) or not item.qid.strip() or item.qid in index:
            raise ValueError(f'invalid or duplicate qid={item.qid!r}')
        index[item.qid] = item
    return index


def _group(query: str) -> str:
    if re.search(r'[a-zA-Z0-9]', query) or any(
        len(word) >= 2 and tag in {'nr', 'ns', 'nt', 'nz'} for word, tag in posseg.cut(query)
    ):
        return 'keyword'
    return 'other'


def _validate(q: EvalQuery, result: QueryResult, name: str) -> None:
    def valid_number(value):
        return type(value) in (int, float) and math.isfinite(value) and value >= 0

    gold = result.gold_doc_ids
    if (result.variant != name or result.query != q.query or not q.gold_doc_ids
            or not isinstance(gold, list) or sorted(gold) != sorted(q.gold_doc_ids)
            or not all(isinstance(doc, str) and doc.strip() for doc in gold)
            or not valid_number(result.latency_ms)):
        raise ValueError(f'incompatible {name} qid={q.qid}')
    if result.error is not None:
        if not isinstance(result.error, str) or not result.error.strip():
            raise ValueError(f'invalid error in {name} qid={q.qid}')
        return
    ids, scores = result.retrieved_ids, result.relevances
    if (not isinstance(ids, list) or len(ids) != 20
            or not all(isinstance(doc, str) and doc.strip() for doc in ids)
            or len(set(ids)) != 20 or not isinstance(scores, list) or len(scores) != len(ids)
            or not all(valid_number(score) and score <= 1 for score in scores)):
        raise ValueError(f'invalid top-20 in {name} qid={q.qid}')


def history(questions: list[EvalQuery], runs: dict[str, list[QueryResult]],
            expected: int = 300) -> list[Pair]:
    '''Check all three runs against the source labels, including the complete saved RRF order.'''
    source = _by_qid(questions)
    if len(source) != expected or set(runs) != set(HISTORY):
        raise ValueError(f'expected {expected} qids and {HISTORY}')
    indexes = {name: _by_qid(runs[name]) for name in HISTORY}
    for name, index in indexes.items():
        if index.keys() != source.keys():
            raise ValueError(f'{name} qid mismatch: {sorted(index.keys() ^ source.keys())}')
    rows = []
    for qid, q in sorted(source.items()):
        failed = []
        for name, index in indexes.items():
            _validate(q, index[qid], name)
            if index[qid].error:
                failed.append(name)
        vector, bm25, fused = (indexes[name][qid] for name in HISTORY)
        if not failed:
            ranking = rrf_fuse(vector.retrieved_ids, bm25.retrieved_ids, k=60)
            if [doc for doc, _ in ranking[:20]] != fused.retrieved_ids:
                raise ValueError(f'RRF mismatch qid={qid}')
            # The M1 fused file only saved a prefix. Count the reconstructed union.
            vector = replace(vector, candidate_count=len(vector.retrieved_ids))
            fused = replace(fused, candidate_count=len(ranking))
        rows.append(_pair(q, _group(q.query), vector, fused, failed))
    return rows


def summarize(rows: list[Pair]) -> dict:
    '''Within each stratum, resample the same qids for both arms and their difference.'''
    valid = [r for _, r in sorted(_by_qid(rows).items()) if not r.failures]
    n = len(valid)
    stats = dict(attempted=len(rows), paired=n, failed=len(rows) - n,
                 wins=0, losses=0, ties=0, before_ms=None, after_ms=None)
    if n:
        stats['before_ms'] = latency_percentiles([r.before_ms for r in valid])
        stats['after_ms'] = latency_percentiles([r.after_ms for r in valid])
        samples = np.random.default_rng(13).integers(n, size=(2000, n))
        before = np.array([r.before for r in valid])
        after = np.array([r.after for r in valid])
        stats.update(wins=int(sum(after > before)), losses=int(sum(after < before)),
                     ties=int(sum(after == before)))
        for key, values in [('before', before), ('after', after), ('delta', after - before)]:
            stats[key] = float(values.mean())
            stats[key + '_ci'] = np.percentile(values[samples].mean(axis=1), [2.5, 97.5]).tolist()
    else:
        for key in ('before', 'after', 'delta'):
            stats[key] = stats[key + '_ci'] = None
    return stats


def report(rows: list[Pair], details: bool = False) -> dict:
    groups = sorted({r.group for r in rows})
    result = {}
    for split in ('all', 'dev', 'holdout'):
        subset = [r for r in rows if split == 'all' or r.split == split]
        result[split] = {'all': summarize(subset)}
        for group in groups:
            result[split][group] = summarize([r for r in subset if r.group == group])
    if details:
        result['rows'] = [dict(asdict(r), delta=None if r.failures else r.after - r.before)
                          for r in rows]
    return result


@dataclass(frozen=True)
class Case:
    qid: str
    rewrites: tuple[str, str]
    kind: str
    previous: str
    short: str


def load_cases() -> list[Case]:
    with CASES.open(encoding='utf-8', newline='') as stream:
        cases = [Case(row['qid'], (row['rewrite1'], row['rewrite2']), row['kind'],
                      row['previous'], row['short']) for row in csv.DictReader(stream)]
    if len(_by_qid(cases)) != 100:
        raise ValueError('expected 100 unique cases')
    for c in cases:
        if (c.kind not in ('', 'switch', 'ellipsis') or len(set(c.rewrites)) != 2
                or not all(text.strip() for text in c.rewrites)
                or c.kind and (not c.previous.strip() or not 1 <= len(c.short.strip()) <= 20)):
            raise ValueError(f'invalid fixture qid={c.qid}')
    return cases


def pool(qids, questions, runs, docs) -> list[EvalDoc]:
    '''One shared collection for all local arms, including hard negatives from both ranks.'''
    source = _by_qid(questions)
    wanted = {doc for qid in qids for doc in source[qid].gold_doc_ids}
    for name in ('vector_bge', 'bm25'):
        index = _by_qid(runs[name])
        for qid in qids:
            row = index[qid]
            if row.error or len(row.retrieved_ids) < 5:
                raise ValueError(f'incomplete pool source qid={qid}')
            wanted.update(row.retrieved_ids[:5])
    selected = {}
    for doc in docs:
        if doc.doc_id in wanted:
            if doc.doc_id in selected or not doc.text.strip():
                raise ValueError(f'duplicate or empty document {doc.doc_id}')
            selected[doc.doc_id] = doc
    if selected.keys() != wanted:
        raise ValueError(f'missing documents: {sorted(wanted - selected.keys())}')
    return [selected[key] for key in sorted(selected)]


class MemoryIndex:
    '''Exact cosine over normalized BGE vectors. Only the two Retriever DB calls are needed.'''

    def __init__(self, docs: list[EvalDoc], vectors: np.ndarray):
        self.docs = docs
        self.vectors = np.asarray(vectors, dtype=np.float32)
        if (self.vectors.ndim != 2 or len(docs) != len(self.vectors)
                or not np.allclose(np.linalg.norm(self.vectors, axis=1), 1, atol=1e-5)):
            raise ValueError('invalid document vectors')

    def get_collection(self):
        return self

    def query(self, query_embeddings, n_results, where):
        vector = np.asarray(query_embeddings[0], dtype=np.float32)
        if where or len(query_embeddings) != 1 or not np.isclose(np.linalg.norm(vector), 1):
            raise ValueError('expected one normalized, unfiltered query')
        distances = 1 - self.vectors @ vector
        order = np.argsort(distances, kind='stable')[:n_results]
        return dict(ids=[[self.docs[i].doc_id for i in order]],
                    documents=[[self.docs[i].text for i in order]],
                    metadatas=[[self.docs[i].metadata for i in order]],
                    distances=[distances[order].tolist()])


def followup(previous: str, short: str, arm: str) -> str:
    '''Mirror the short-query branch of chat_service, keeping the resolver in all arms.'''
    conversation = ConversationManager()
    conversation.add_user_message(previous)
    conversation.add_assistant_message('好的。')
    resolved = ReferenceResolver(conversation).resolve(short).strip()
    if arm == 'resolved' or len(resolved) > 20:
        return resolved
    if arm in ('entity', 'current'):
        entities = conversation.extract_entities()
        if entities:
            return ' '.join([*entities[:3], resolved])
    if arm in ('concat', 'current') and previous.strip() != resolved:
        return f'{previous.strip()} {resolved}'
    return resolved


@dataclass(frozen=True)
class FixedRewrites:
    lines: tuple[str, ...]

    def generate(self, prompt: str, max_tokens: int) -> str:
        return '\n'.join(self.lines)


def search(index: MemoryIndex, embedder, q: EvalQuery, arm: str, *,
           rewrites=(), case: Case | None = None) -> QueryResult:
    '''Include query preparation, encoding, retrieval and merging. Never call an online LLM.'''
    multi = arm == 'on'
    engine = Retriever(index, embedder, llm=FixedRewrites(rewrites) if multi else None)
    text = q.query
    start = perf_counter()
    try:
        if case is not None:
            text = followup(case.previous, case.short, arm)
        result = engine.retrieve_advanced(text, top_k=5, mode='semantic',
                                           enable_multi_query=multi, enable_hybrid=False,
                                           enable_threshold=False, enable_rerank=False)
        method = 'multi_query' if multi else 'vector_only'
        if result['stats']['retrieval_method'] != method or (multi and (
            len(rewrites) != 2 or result['expanded_queries'] != [text, *rewrites]
        )):
            raise ValueError('unexpected retrieval path or skipped rewrite')
        ids = [hit['id'] for hit in result['results']]
        scores = [hit['relevance'] for hit in result['results']]
        if len(ids) != 5 or len(set(ids)) != 5 or not all(map(math.isfinite, scores)):
            raise ValueError('invalid top five')
        count = result['stats']['pool_count']
        error = None
    except Exception as exc:
        ids, scores, count, error = [], [], None, type(exc).__name__
    elapsed = (perf_counter() - start) * 1000
    return QueryResult(q.qid, text, arm, ids, scores, sorted(q.gold_doc_ids), elapsed, {},
                       error, candidate_count=count)


def experiment(index: MemoryIndex, embedder, questions: list[EvalQuery],
               cases: list[Case]) -> dict[str, list[Pair]]:
    source = _by_qid(questions)
    if not _by_qid(cases).keys() <= source.keys():
        raise ValueError('unknown fixture qid')
    arms = ('resolved', 'entity', 'concat', 'current')
    comparisons = {name: [] for name in ('multi_query', *arms[1:])}

    def compare(name, group, q, before, after):
        errors = [f'{r.variant}:{r.error}' for r in (before, after) if r.error]
        comparisons[name].append(_pair(q, group, before, after, errors))

    for i, case in enumerate(cases):
        q = source[case.qid]
        order = ('on', 'off') if i % 2 else ('off', 'on')
        results = {arm: search(index, embedder, q, arm, rewrites=case.rewrites) for arm in order}
        compare('multi_query', _group(q.query), q, results['off'], results['on'])
        if case.kind:
            offset = i % len(arms)
            followups = {arm: search(index, embedder, q, arm, case=case)
                         for arm in arms[offset:] + arms[:offset]}
            for arm in arms[1:]:
                compare(arm, case.kind, q, followups['resolved'], followups[arm])
    return comparisons
