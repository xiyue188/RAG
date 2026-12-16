"""
检索实验 runner

职责：对一个 variant 跑完全部评测 query，逐条记录检索结果与耗时，
落 JSONL。指标计算与报告生成不在这里 —— 分开的理由是可以事后重算指标
而不必重跑检索（检索是分钟级，重算是秒级）。

与生产检索路径的两点故意差异：

1. **不做相关性阈值过滤。** 生产要"宁缺毋滥"，评测要看原始排序质量。
   若先过滤，Recall@5 会被阈值间接决定，无法区分"检索差"和"阈值严"。
2. **检索 top_k 固定为较大值（默认 20）。** 指标按 k 截断在计算阶段做，
   一次检索可同时算 Recall@1/5/10，不必为每个 k 重跑。
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Sequence

from .. import retriever as retrieval
from ..embedder import Embedder
from ..retriever import Retriever
from ..scoring import RRF_K_DEFAULT, compute_relevance, rrf_fuse
from ..vectordb import VectorDB
from .artifacts import (
    SCHEMA_VERSION, QueryResult, dependency_versions, finite, model_identity,
    query_digest, read_results, score_contract,
)
from .schema import EvalQuery
from .variants import Variant, eval_collection_name

# 每条 query 召回多少候选。取 20 使 Recall@10 仍有意义，
# 同时控制 rerank 的耗时（cross-encoder 是逐对打分，代价随候选数线性增长）。
RETRIEVE_TOP_K = 20


@contextmanager
def _stage(row: QueryResult, name: str):
    started = time.perf_counter()
    try:
        yield
    except Exception:
        row.failure_stage = name
        raise
    finally:
        row.stage_ms[name] = (time.perf_counter() - started) * 1000


def _check_hits(hits, top_k: int, key: str) -> List[str]:
    ids = [hit['id'] for hit in hits]
    if (len(ids) > top_k or len(set(ids)) != len(ids)
            or any(not isinstance(doc_id, str) or not doc_id.strip() for doc_id in ids)):
        raise ValueError('invalid ranking IDs or count')
    if any(not finite(hit.get(key)) for hit in hits):
        raise ValueError(f'missing or invalid {key}')
    return ids


class EvalRetriever:
    """按 variant 配置执行检索，绕过生产路径的阈值过滤。

    复用 M0 的 Retriever 做底层召回（向量、BM25、rerank），
    但自己组织融合与排序，以便分阶段计时。
    """

    def __init__(self, variant: Variant):
        self.variant = variant
        collection = eval_collection_name(variant.embedding_model)

        self.vectordb = VectorDB(collection_name=collection)
        self.vectordb.get_collection()
        self.embedder = Embedder(model_name=variant.embedding_model)
        # 不传 llm：评测不需要 multi-query 扩展，那会引入 LLM 调用的方差
        self.retriever = Retriever(self.vectordb, self.embedder, llm=None)

    @property
    def corpus_size(self) -> int:
        return self.vectordb.count()

    def search(self, query: str, top_k: int = RETRIEVE_TOP_K, *,
               record: QueryResult | None = None) -> tuple:
        """保留生成评测使用的三元组，逐题记录不放在共享实例上。"""
        variant = self.variant
        if record is None:
            record = QueryResult('', query, variant.id, [], [], [], 0., {})
        record.vector_count = record.bm25_count = record.candidate_count = 0
        record.rerank_input_count = record.rerank_scored_count = 0
        record.raw_scores = []

        vector_ids: List[str] = []
        bm25_ids: List[str] = []
        by_id: Dict[str, Dict] = {}

        if variant.use_vector:
            with _stage(record, 'vector'):
                hits = self.retriever.retrieve(query, top_k=top_k)
                vector_ids = _check_hits(hits, top_k, 'cosine_distance')
                record.vector_count = len(vector_ids)
                by_id.update(zip(vector_ids, hits))

        if variant.use_bm25:
            with _stage(record, 'bm25'):
                hits = self.retriever._bm25_search(query, top_k=top_k)
                bm25_ids = _check_hits(hits, top_k, 'bm25_score')
                record.bm25_count = len(bm25_ids)
                for hit in hits:
                    by_id.setdefault(hit['id'], hit)

        with _stage(record, 'fuse'):
            if variant.fusion == 'rrf':
                ordered = [doc_id for doc_id, _ in rrf_fuse(vector_ids, bm25_ids)]
            else:
                ordered = vector_ids or bm25_ids
            candidates = [by_id[doc_id] for doc_id in ordered]
            record.candidate_count = len(candidates)

        if variant.use_rerank and candidates:
            with _stage(record, 'rerank'):
                record.rerank_input_count = len(candidates)
                try:
                    candidates = self.retriever._rerank_results(query, candidates, top_k=len(candidates))
                finally:
                    encoder = getattr(self.retriever, '_reranker', None)
                    if encoder is not None:
                        record.rerank_model = model_identity(encoder, retrieval.RERANK_MODEL)
                ids = _check_hits(candidates, len(ordered), 'rerank_logit')
                if set(ids) != set(ordered):
                    raise ValueError('rerank did not score the full union')
                logits = [hit['rerank_logit'] for hit in candidates]
                if logits != sorted(logits, reverse=True):
                    raise ValueError('rerank logits are not in descending order')
                record.rerank_scored_count = len(ids)
                record.activation = 'identity'

        with _stage(record, 'score'):
            selected = candidates[:top_k]
            key = 'rerank_logit' if variant.use_rerank else 'cosine_distance'
            scores = [compute_relevance({key: hit.get(key)}) for hit in selected]
            record.raw_scores = [hit.get(key) for hit in selected]
            return [hit['id'] for hit in selected], scores, record.stage_ms


def run_variant(
    variant: Variant,
    queries: Sequence[EvalQuery],
    out_path: Path,
    top_k: int = RETRIEVE_TOP_K,
    progress_every: int = 25,
) -> List[QueryResult]:
    """跑一个 variant 的全部 query，逐条写 JSONL。

    逐条写入以保留中断前的排查记录。仅完整的题集可以进入比较。

    单条 query 失败不中断整轮 —— 记 error 字段继续，
    否则一条脏数据会废掉整次实验。失败条数会在汇总时报出。
    """
    if top_k <= 0 or progress_every <= 0 or not queries:
        raise ValueError('positive top_k, progress_every and nonempty queries required')
    if len({query.qid for query in queries}) != len(queries):
        raise ValueError('duplicate qid')
    if out_path.exists():
        raise FileExistsError(out_path)
    engine = EvalRetriever(variant)
    basis, transform = score_contract(variant)
    run = {
        'purpose': 'ranking_only', 'top_k': top_k, 'threshold_filter': False,
        'rerank_scope': 'full_union' if variant.use_rerank else 'disabled',
        'rrf_k': RRF_K_DEFAULT if variant.fusion == 'rrf' else None,
        'query_count': len(queries), 'query_sha256': query_digest(queries),
        'sources': sorted({query.source for query in queries}),
        'corpus_size': engine.corpus_size, 'collection': engine.vectordb.collection_name,
        'dependencies': dependency_versions(),
        'embedding_model': model_identity(engine.embedder.model, engine.embedder.model_name),
        'requested_reranker': retrieval.RERANK_MODEL if variant.use_rerank else None,
    }
    print(f"[{variant.id}] {variant.describe()}")
    print(f"  collection 条目数: {run['corpus_size']:,}")

    results: List[QueryResult] = []
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open('x', encoding='utf-8') as fh:
        for index, item in enumerate(queries, start=1):
            result = QueryResult(
                qid=item.qid, query=item.query, variant=variant.id,
                retrieved_ids=[], relevances=[], gold_doc_ids=sorted(item.gold_doc_ids),
                latency_ms=0., stage_ms={}, schema_version=SCHEMA_VERSION, run=run,
                score_basis=basis, transform_version=transform,
            )
            started = time.perf_counter()
            try:
                result.retrieved_ids, result.relevances, _ = engine.search(
                    item.query, top_k=top_k, record=result,
                )
            except Exception as exc:  # noqa: BLE001 - 单条失败不应中断整轮
                result.error = type(exc).__name__
            result.latency_ms = (time.perf_counter() - started) * 1000
            fh.write(result.to_json() + "\n")
            fh.flush()
            results.append(result)

            if index % progress_every == 0 or index == len(queries):
                failed = sum(1 for item in results if item.error)
                print(
                    f"  {index}/{len(queries)} 条完成"
                    + (f"，失败 {failed}" if failed else ""),
                    flush=True,
                )

    return results
