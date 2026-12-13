"""
检索模块
负责语义检索逻辑
"""

import inspect
import math
import sys
from numbers import Real
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from .vectordb import VectorDB
from .embedder import Embedder
from .scoring import compute_relevance, rrf_fuse
from config import (
    TOP_K_RESULTS,
    RETRIEVAL_MIN_RELEVANCE,
    ENABLE_THRESHOLD_FILTERING,
    ENABLE_AUTO_CLASSIFICATION,
    CATEGORY_KEYWORDS,
    RETRIEVAL_MODE,
    ENABLE_MULTI_QUERY,
    NUM_EXPANDED_QUERIES,
    MULTI_QUERY_PROMPT,
    ENABLE_RERANK,
    RERANK_TOP_K,
    RERANK_MODEL,
    ENABLE_HYBRID,
    HYBRID_TOP_K,
    RRF_K,
)
from typing import List, Dict, Optional, TYPE_CHECKING
from .logger import get_logger

if TYPE_CHECKING:
    from .llm import LLMClient

logger = get_logger(__name__)


class RerankError(RuntimeError):
    """已请求精排，但无法为全部候选取得有效的原始分数。"""


def _predict_logits(predict, pairs: List[List[str]]) -> List[float]:
    import torch

    # 2.3.1 用 activation_fct，新版用 activation_fn。不能靠捕获 TypeError
    # 再试一次来探测签名，模型内部也可能抛出同一异常。
    params = inspect.signature(predict).parameters
    for name in ("activation_fn", "activation_fct"):
        if name in params and params[name].kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY,
        ):
            break
    else:
        raise RerankError("重排模型的 predict 签名不支持指定激活函数")

    # 单输出模型默认会套 Sigmoid；这里只取 logit，由 compute_relevance 统一转换。
    scores = predict(pairs, **{name: torch.nn.Identity()})
    if hasattr(scores, "tolist"):
        scores = scores.tolist()
    if not isinstance(scores, (list, tuple)) or len(scores) != len(pairs):
        raise RerankError("重排分数数量与候选不一致")
    if any(isinstance(s, bool) or not isinstance(s, Real) or not math.isfinite(s) for s in scores):
        raise RerankError("重排模型未为每个候选返回有限数值")
    return [float(score) for score in scores]


class Retriever:
    """
    检索器
    封装语义检索逻辑
    """

    def __init__(self, vectordb: Optional[VectorDB] = None,
                 embedder: Optional[Embedder] = None,
                 llm: Optional["LLMClient"] = None):
        """
        初始化检索器

        参数:
            vectordb: VectorDB - 向量数据库实例（可选，默认创建新实例）
            embedder: Embedder - 向量化器实例（可选，默认创建新实例）
            llm: LLMClient - LLM客户端实例（可选，用于阶段2高级检索功能）
        """
        self.vectordb = vectordb or VectorDB()
        self.embedder = embedder or Embedder()
        self.llm = llm  # 可选，用于 Query Rewrite 和 Multi-Query

        # 确保集合已加载
        self.vectordb.get_collection()

    def retrieve(self, query: str, top_k: int = None,
                 category_filter: Optional[str] = None) -> List[Dict]:
        """
        检索相关文档

        参数:
            query: str - 用户查询
            top_k: int - 返回结果数量
            category_filter: str - 类别过滤（可选）

        返回:
            List[Dict] - 检索结果列表，每个结果包含:
                - id: 文档ID
                - document: 文档内容
                - metadata: 元数据
                - distance: 相似度距离（可选）
        """
        if top_k is None:
            top_k = TOP_K_RESULTS

        # 1. 将查询转换为向量（查询侧编码，bge 中文模型会加指令前缀）
        query_embedding = self.embedder.encode_query(query, to_list=True)

        # 2. 构建过滤条件
        where = {"category": category_filter} if category_filter else None

        # 3. 查询向量数据库
        results = self.vectordb.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where
        )

        # 4. 格式化结果
        #    统一写入 cosine_distance 与 relevance 两个字段：
        #    - cosine_distance 是 Chroma 原始距离，可能缺失或为 None
        #    - relevance 由 rag.scoring 统一计算，恒在 [0,1]，越大越相关
        #    distance 保留为旧字段别名，供尚未迁移的调试脚本使用。
        formatted_results = []
        distances = results.get('distances') or []
        has_distances = bool(distances) and distances[0] is not None

        for i in range(len(results['ids'][0])):
            result = {
                'id': results['ids'][0][i],
                'document': results['documents'][0][i],
                'metadata': results['metadatas'][0][i],
            }

            if has_distances:
                raw = distances[0][i]
                # 不把缺失值伪造成 0.0（那等价于"完全匹配"），保持 None 让
                # compute_relevance 判定为"无相关性信息"。
                result['cosine_distance'] = raw if isinstance(raw, (int, float)) else None
            else:
                result['cosine_distance'] = None

            result['distance'] = result['cosine_distance']
            result['relevance'] = compute_relevance(result)
            formatted_results.append(result)

        return formatted_results

    def retrieve_with_context(self, query: str, top_k: int = None) -> str:
        """
        检索相关文档并组合为上下文字符串

        参数:
            query: str - 用户查询
            top_k: int - 返回结果数量

        返回:
            str - 组合的上下文字符串
        """
        results = self.retrieve(query, top_k)

        # 组合上下文
        context_parts = []
        for i, result in enumerate(results, 1):
            meta = result['metadata']
            doc = result['document']

            context_parts.append(
                f"[文档 {i}] 来源: {meta.get('category', 'unknown')}/{meta.get('file', 'unknown')}\n"
                f"内容: {doc}\n"
            )

        return "\n".join(context_parts)

    def _classify_query_by_keywords(self, query: str) -> Optional[str]:
        """
        基于关键词自动分类查询

        参数:
            query: str - 用户查询

        返回:
            str | None - 类别名称或 None（不过滤）
        """
        for category, keywords in CATEGORY_KEYWORDS.items():
            if any(kw in query for kw in keywords):
                logger.info(f"查询自动分类: '{query}' -> {category}")
                return category

        logger.info(f"查询未匹配任何类别: '{query}'")
        return None  # 不过滤

    def _extract_category_from_query(self, query: str) -> Optional[str]:
        """
        从查询中提取可能的类别名（metadata_only 模式）

        策略：检查查询中是否包含数据库已有的类别名

        参数:
            query: str - 用户查询

        返回:
            str | None - 类别名称或 None
        """
        try:
            # 获取数据库中所有已存在的类别（采样）
            sample = self.vectordb.get(limit=100)
            if not sample['metadatas']:
                return None

            existing_categories = set(
                m.get('category') for m in sample['metadatas']
                if m.get('category')
            )

            # 检查查询中是否包含类别名
            query_lower = query.lower()
            for category in existing_categories:
                if category.lower() in query_lower:
                    logger.info(f"查询包含类别名: '{query}' -> {category}")
                    return category

            return None
        except Exception as e:
            logger.warning(f"提取类别失败: {e}")
            return None

    def retrieve_with_threshold(
        self,
        query: str,
        top_k: int = None,
        min_relevance: float = None,
        category_filter: Optional[str] = None
    ) -> List[Dict]:
        """
        带相关性阈值过滤的检索

        参数:
            query: str - 用户查询
            top_k: int - 返回结果数量（默认使用 TOP_K_RESULTS）
            min_relevance: float - 最低相关性（默认 RETRIEVAL_MIN_RELEVANCE），
                                   口径为 relevance ∈ [0,1] 越大越好
            category_filter: str - 类别过滤（可选）

        返回:
            List[Dict] - 过滤后的检索结果列表
        """
        if top_k is None:
            top_k = TOP_K_RESULTS
        if min_relevance is None:
            min_relevance = RETRIEVAL_MIN_RELEVANCE

        # 1. 检索更多候选（2倍）以确保过滤后仍有足够结果
        candidate_k = top_k * 2
        results = self.retrieve(query, top_k=candidate_k, category_filter=category_filter)

        # 2. 过滤低相关结果
        filtered = [r for r in results if r.get('relevance', 0.0) >= min_relevance]

        logger.info(
            f"相关性过滤: {len(results)} -> {len(filtered)} "
            f"(min_relevance={min_relevance})"
        )

        # 3. 返回 top-k（宁缺毋滥，不放宽阈值）
        return filtered[:top_k]

    def retrieve_smart(
        self,
        query: str,
        top_k: int = None,
        auto_classify: bool = None,
        enable_threshold: bool = None,
        mode: Optional[str] = None
    ) -> List[Dict]:
        """
        智能检索（支持三种模式）

        参数:
            query: str - 用户查询
            top_k: int - 返回结果数量
            auto_classify: bool - 是否自动分类（已弃用，请使用 mode 参数）
            enable_threshold: bool - 是否启用阈值过滤（默认使用 ENABLE_THRESHOLD_FILTERING）
            mode: str - 检索模式（可选）
                - "universal": 不分类，全库搜索
                - "metadata_only": 从查询中提取类别名（基于文件夹）
                - "keyword": 使用 CATEGORY_KEYWORDS 分类
                - None: 使用配置文件中的 RETRIEVAL_MODE

        返回:
            List[Dict] - 检索结果列表
        """
        # 确定检索模式
        if mode is None:
            mode = RETRIEVAL_MODE

        # 兼容旧参数：如果显式传了 auto_classify=False，覆盖为 universal 模式
        if auto_classify is False:
            mode = "universal"

        # 使用配置的默认值
        if enable_threshold is None:
            enable_threshold = ENABLE_THRESHOLD_FILTERING

        # 根据模式确定类别过滤
        category = None

        if mode == "keyword":
            # 关键词分类模式
            category = self._classify_query_by_keywords(query)
            logger.info(f"使用关键词模式，分类结果: {category}")

        elif mode == "metadata_only":
            # 元数据模式：从查询中提取类别名
            category = self._extract_category_from_query(query)
            logger.info(f"使用元数据模式，提取类别: {category}")

        elif mode == "universal":
            # 通用模式：不分类
            category = None
            logger.info("使用通用模式，不进行分类")

        else:
            logger.warning(f"未知检索模式: {mode}，使用通用模式")
            category = None

        # 执行检索
        if enable_threshold:
            results = self.retrieve_with_threshold(query, top_k, category_filter=category)
        else:
            results = self.retrieve(query, top_k, category_filter=category)

        return results

    # ============================================================
     #  LLM增强检索方法
    # ============================================================

    # Query Rewrite 已删除（Phase 1 优化：实测导致检索退化）
    # 原因：LLM 重写查询会添加额外词汇，反而降低语义相似度
    # 最佳实践：让向量模型直接理解自然查询
   

    def _expand_queries(self, query: str, n: int = None) -> List[str]:
        """
        使用 LLM 生成多个查询变体

        参数:
            query: str - 原始查询
            n: int - 生成的变体数量（默认使用 NUM_EXPANDED_QUERIES）

        返回:
            List[str] - 查询变体列表（包含原始查询）
        """
        if n is None:
            n = NUM_EXPANDED_QUERIES

        if self.llm is None:
            logger.warning("LLM 未配置，跳过多查询扩展")
            return [query]

        try:
            prompt = MULTI_QUERY_PROMPT.format(query=query, n=n)
            result = self.llm.generate(prompt, max_tokens=200)

            # 解析结果：每行一个查询
            variants = [line.strip() for line in result.strip().split('\n') if line.strip()]

            # 去重并限制数量
            variants = list(dict.fromkeys(variants))[:n]

            # 确保原始查询也在列表中
            if query not in variants:
                variants.insert(0, query)

            logger.info(f"多查询扩展: '{query}' -> {len(variants)} 个变体")
            return variants

        except Exception as e:
            logger.error(f"多查询扩展失败: {e}")
            return [query]

    def _retrieve_multi_query(
        self,
        queries: List[str],
        top_k: int = None,
        category_filter: Optional[str] = None
    ) -> List[Dict]:
        """
        多查询检索并合并去重结果

        参数:
            queries: List[str] - 查询列表
            top_k: int - 每个查询返回的结果数量
            category_filter: str - 类别过滤（可选）

        返回:
            List[Dict] - 合并去重后的检索结果
        """
        if top_k is None:
            top_k = TOP_K_RESULTS

        all_results = {}  # 用 id 作为 key 去重

        for query in queries:
            results = self.retrieve(query, top_k=top_k, category_filter=category_filter)

            for result in results:
                doc_id = result['id']

                # 同一 chunk 被多个查询变体命中时，保留相关性更高的那次
                existing = all_results.get(doc_id)
                if existing is None:
                    all_results[doc_id] = result
                elif result.get('relevance', 0.0) > existing.get('relevance', 0.0):
                    all_results[doc_id] = result

        # 按相关性降序（统一口径：越大越相关）
        merged = sorted(
            all_results.values(),
            key=lambda x: x.get('relevance', 0.0),
            reverse=True,
        )

        logger.info(f"多查询合并: {len(queries)} 个查询 -> {len(merged)} 个去重结果")

        return merged[:top_k * 2]  # 返回更多结果供后续过滤

    # ============================================================
    # Rerank精排序方法（阶段3）
    # ============================================================

    def _load_reranker(self):
        """
        延迟加载 Rerank 模型

        返回:
            CrossEncoder - 重排序模型实例，如果加载失败返回 None
        """
        if not hasattr(self, '_reranker'):
            try:
                from sentence_transformers import CrossEncoder
                logger.info(f"加载 Rerank 模型: {RERANK_MODEL}")
                self._reranker = CrossEncoder(RERANK_MODEL)
                logger.info("Rerank 模型加载完成")
            except ImportError:
                logger.warning(
                    f"缺少依赖库 sentence-transformers，Rerank 重排序将不可用\n"
                    f"如需使用 Rerank 功能，请运行: pip install sentence-transformers"
                )
                self._reranker = None
            except Exception as exc:
                logger.error("Rerank 模型加载失败: %s", type(exc).__name__)
                self._reranker = None
        return self._reranker

    def _rerank_results(
        self,
        query: str,
        results: List[Dict],
        top_k: int = None
    ) -> List[Dict]:
        """
        使用 Cross-Encoder 重排序检索结果

        Cross-Encoder 与 Bi-Encoder 的区别：
        - Bi-Encoder: 查询和文档分别编码，快速但精度较低（用于粗排）
        - Cross-Encoder: 查询和文档一起编码，慢但精度高（用于精排）

        参数:
            query: str - 用户查询
            results: List[Dict] - 初步检索结果（粗排）
            top_k: int - 最终返回数量

        返回:
            List[Dict] - 重排序后的结果列表

        异常:
            RerankError - 有候选但重排失败，线上与离线均不得退回粗排冒充成功。
        """
        if not results:
            return results

        if top_k is None:
            top_k = TOP_K_RESULTS

        try:
            reranker = self._load_reranker()
            if reranker is None:
                raise RerankError("重排模型不可用")
            pairs = [[query, r['document']] for r in results]
            logits = _predict_logits(reranker.predict, pairs)
        except RerankError:
            raise
        except Exception as exc:
            logger.error("Rerank 打分失败: %s", type(exc).__name__)
            raise RerankError("重排打分失败") from None

        reranked = []
        for result, logit in zip(results, logits, strict=True):
            scored = dict(result, rerank_logit=logit)
            scored['relevance'] = compute_relevance(scored)
            reranked.append(scored)
        reranked.sort(key=lambda item: item['rerank_logit'], reverse=True)
        logger.info(f"Rerank: {len(results)} 个候选 -> Top-{top_k}")
        return reranked[:top_k]

    # ============================================================
    # Hybrid混合检索方法
    # ============================================================

    def invalidate_bm25_cache(self):
        """上传或删除文档后调用，强制下次检索时重建 BM25 索引。

        逐个属性判断存在性：索引构建失败的路径上 _bm25_index 被设为 None
        但 _bm25_docs 等可能未赋值，此前无条件 del 会抛 AttributeError，
        使上传接口的缓存刷新静默失败。
        """
        cleared = False
        for attr in ('_bm25_index', '_bm25_docs', '_bm25_metadatas',
                     '_bm25_ids', '_bm25_doc_count'):
            if hasattr(self, attr):
                delattr(self, attr)
                cleared = True
        if cleared:
            logger.info("BM25 索引缓存已清除，下次检索时重建")

    def _build_bm25_index(self):
        """
        构建 BM25 索引（延迟加载，文档数变化时自动重建）

        使用 jieba 进行中文分词，构建 BM25 索引用于关键词检索

        返回:
            BM25Okapi - BM25 索引实例
        """
        # 检查文档数是否变化，若变化则强制重建
        current_count = self.vectordb.count()
        cached_count = getattr(self, '_bm25_doc_count', -1)
        if hasattr(self, '_bm25_index') and current_count == cached_count:
            return self._bm25_index
        elif hasattr(self, '_bm25_index'):
            logger.info(f"文档数变化 ({cached_count} → {current_count})，重建 BM25 索引")
            del self._bm25_index

        if not hasattr(self, '_bm25_index'):
            try:
                import jieba
                from rank_bm25 import BM25Okapi

                logger.info("构建 BM25 索引...")

                # 获取所有文档
                all_docs = self.vectordb.collection.get()
                documents = all_docs['documents']

                if not documents:
                    logger.warning("没有文档可用于构建 BM25 索引")
                    self._bm25_index = None
                    self._bm25_docs = []
                    self._bm25_metadatas = []
                    self._bm25_ids = []
                    return None

                # 保存文档元数据（用于返回结果）
                self._bm25_docs = documents
                self._bm25_metadatas = all_docs.get('metadatas', [])
                self._bm25_ids = all_docs.get('ids', [])

                # 中文分词
                tokenized_docs = []
                for doc in documents:
                    # 使用 jieba 分词
                    tokens = list(jieba.cut_for_search(doc))
                    tokenized_docs.append(tokens)

                # 构建 BM25 索引
                self._bm25_index = BM25Okapi(tokenized_docs)
                self._bm25_doc_count = current_count

                logger.info(f"BM25 索引构建完成（{len(documents)} 个文档）")

            except ImportError as e:
                logger.warning(
                    f"缺少依赖库 rank-bm25，Hybrid 混合检索将不可用\n"
                    f"如需使用 Hybrid 检索，请运行: pip install rank-bm25"
                )
                self._bm25_index = None
            except Exception as e:
                logger.error(f"构建 BM25 索引失败: {e}")
                self._bm25_index = None
                self._bm25_docs = []
                self._bm25_metadatas = []
                self._bm25_ids = []

        return self._bm25_index

    def _bm25_search(self, query: str, top_k: int = None) -> List[Dict]:
        """
        使用 BM25 进行关键词检索

        参数:
            query: str - 用户查询
            top_k: int - 返回结果数量

        返回:
            List[Dict] - BM25 检索结果列表，每个结果包含：
                - document: str - 文档内容
                - metadata: Dict - 文档元数据
                - bm25_score: float - BM25 分数（分数越高越相关）
                - id: str - 文档ID
        """
        if top_k is None:
            top_k = TOP_K_RESULTS

        # 构建或获取 BM25 索引
        bm25_index = self._build_bm25_index()

        if bm25_index is None:
            logger.warning("BM25 索引不可用，返回空结果")
            return []

        try:
            import jieba

            # 查询分词
            query_tokens = list(jieba.cut_for_search(query))

            # BM25 检索
            scores = bm25_index.get_scores(query_tokens)

            # 获取 top_k 个结果的索引
            top_indices = scores.argsort()[-top_k:][::-1]

            # 构建结果
            results = []
            for idx in top_indices:
                if scores[idx] > 0:  # 只返回有分数的结果
                    result = {
                        'document': self._bm25_docs[idx],
                        'metadata': self._bm25_metadatas[idx] if idx < len(self._bm25_metadatas) else {},
                        'bm25_score': float(scores[idx]),
                        'id': self._bm25_ids[idx] if idx < len(self._bm25_ids) else f"doc_{idx}"
                    }
                    results.append(result)

            logger.info(f"BM25 检索: {len(results)} 个结果")

            return results

        except Exception as e:
            logger.error(f"BM25 检索失败: {e}")
            return []

    def _hybrid_search(
        self,
        query: str,
        top_k: int = None,
        mode: Optional[str] = None
    ) -> List[Dict]:
        """
        混合检索：向量召回 + BM25 召回，用 RRF 融合排名

        为什么用 RRF 而不是加权归一化：
          向量的余弦距离与 BM25 的 TF-IDF 得分量纲不同，加权相加没有物理意义。
          此前的实现里向量侧用绝对距离转换、BM25 侧用 score/max 相对归一化，
          后者使"本批最好的"恒为 1.0（即使完全不相关），因此 0.7/0.3 是无效参数。
          RRF 只用排名：score(d) = Σ 1/(k + rank_i(d))，BM25 原始分是 3.7 还是
          3700 都不影响结果，无需归一化也无需调权重。

        排序与展示分离：
          rrf_score 只用于排序，量级约 0.016~0.033，无相关性语义；
          relevance 由 rag.scoring.compute_relevance() 计算，用于展示与阈值判断。

        参数:
            query: str - 用户查询
            top_k: int - 最终返回数量
            mode: str - 检索模式

        返回:
            List[Dict] - 融合后的结果，含 rrf_score / relevance / bm25_score /
                         cosine_distance / retrieved_by
        """
        if top_k is None:
            top_k = TOP_K_RESULTS
        if mode is None:
            mode = RETRIEVAL_MODE

        # 每路召回的候选数
        candidate_k = max(HYBRID_TOP_K, top_k * 2)

        # Step 1: 向量召回
        category_filter = None
        if mode == "keyword":
            category_filter = self._classify_query_by_keywords(query)
        elif mode == "metadata_only":
            category_filter = self._extract_category_from_query(query)

        vector_results = self.retrieve(
            query,
            top_k=candidate_k,
            category_filter=category_filter
        )

        # Step 2: BM25 召回
        bm25_results = self._bm25_search(query, top_k=candidate_k)

        # Step 3: 建立 id → 结果的索引。
        # 两路都可能返回同一 chunk，向量侧的记录带 cosine_distance，优先保留；
        # 只在 BM25 独有的 id 上取 BM25 的记录。
        by_id: Dict[str, Dict] = {}
        for r in bm25_results:
            by_id[r['id']] = r
        for r in vector_results:
            existing = by_id.get(r['id'])
            merged = dict(r)
            if existing is not None and existing.get('bm25_score') is not None:
                merged['bm25_score'] = existing['bm25_score']
            by_id[r['id']] = merged

        vector_ids = [r['id'] for r in vector_results]
        bm25_ids = [r['id'] for r in bm25_results]
        vector_id_set = set(vector_ids)
        bm25_id_set = set(bm25_ids)

        # Step 4: RRF 融合（只用排名）
        fused = rrf_fuse(vector_ids, bm25_ids, k=RRF_K)

        hybrid_results = []
        for doc_id, rrf_score in fused:
            source = by_id.get(doc_id)
            if source is None:
                continue

            retrieved_by = []
            if doc_id in vector_id_set:
                retrieved_by.append('vector')
            if doc_id in bm25_id_set:
                retrieved_by.append('bm25')

            hybrid_results.append({
                'id': doc_id,
                'document': source['document'],
                'metadata': source.get('metadata', {}),
                'rrf_score': rrf_score,
                # relevance 只反映语义相关度，与融合排名无关，供展示与阈值使用
                'relevance': compute_relevance(source),
                'cosine_distance': source.get('cosine_distance'),
                'distance': source.get('cosine_distance'),
                'bm25_score': source.get('bm25_score'),
                'retrieved_by': retrieved_by,
            })

        both = len(vector_id_set & bm25_id_set)
        logger.info(
            f"Hybrid(RRF k={RRF_K}): 向量 {len(vector_results)} 路 + BM25 "
            f"{len(bm25_results)} 路 -> {len(hybrid_results)} 条（两路共同命中 {both} 条）"
        )

        return hybrid_results[:top_k]

    def retrieve_advanced(
        self,
        query: str,
        top_k: int = None,
        enable_multi_query: bool = None,
        enable_threshold: bool = None,
        enable_rerank: bool = None,
        enable_hybrid: bool = None,
        mode: Optional[str] = None,
        conversation_context: Optional[str] = None  # Phase 1: 保留用于指代消解
    ) -> Dict:
        """
        高级检索（优化版：已移除 Query Rewrite）

        集成以下功能：
        1. Multi-Query Expansion - 多查询变体扩展（提高召回率）
        2. 智能分类 - 基于模式的分类检索
        3. 阈值过滤 - 基于距离的质量过滤
        4. Rerank 精排序 - Cross-Encoder 重排序
        5. Hybrid 混合检索 - 向量 + BM25 融合

        ⚠️ Phase 1 优化说明：
        - 已删除 Query Rewrite（实测导致检索退化）
        - conversation_context 保留用于应用层的指代消解
        - 遵循 LangChain/LlamaIndex 最佳实践

        参数:
            query: str - 原始用户查询（应在调用前完成指代消解）
            top_k: int - 返回结果数量
            enable_multi_query: bool - 是否启用多查询扩展（默认使用配置）
            enable_threshold: bool - 是否启用阈值过滤（默认使用配置）
            enable_rerank: bool - 是否启用 Rerank 精排序（默认使用配置）
            enable_hybrid: bool - 是否启用 Hybrid 混合检索（默认使用配置）
            mode: str - 检索模式（默认使用配置）
            conversation_context: Optional[str] - 对话上下文（预留）

        返回:
            Dict - 包含以下字段：
                - results: List[Dict] - 检索结果列表
                - original_query: str - 原始查询
                - expanded_queries: List[str] | None - 扩展的查询列表
                - mode: str - 使用的检索模式
                - stats: Dict - 统计信息
        """
        if top_k is None:
            top_k = TOP_K_RESULTS
        if enable_multi_query is None:
            enable_multi_query = ENABLE_MULTI_QUERY
        if enable_threshold is None:
            enable_threshold = ENABLE_THRESHOLD_FILTERING
        if enable_rerank is None:
            enable_rerank = ENABLE_RERANK
        if enable_hybrid is None:
            enable_hybrid = ENABLE_HYBRID
        if mode is None:
            mode = RETRIEVAL_MODE

        # 统计信息
        stats = {
            "multi_query_enabled": enable_multi_query,
            "threshold_enabled": enable_threshold,
            "rerank_enabled": enable_rerank,
            "rerank_executed": False,
            "rerank_candidates": 0,
            "hybrid_enabled": enable_hybrid,
            "mode": mode
        }

        # Query Rewrite 已删除（Phase 1 优化）
        # 使用原始查询进行后续处理
        working_query = query

        # Step 1: Multi-Query Expansion
        # 注意：Hybrid 模式只支持单查询，multi_query 在此路径下无效，跳过以节省 LLM 调用
        expanded_queries = None
        queries_to_search = [working_query]

        if enable_multi_query and not enable_hybrid and self.llm is not None:
            expanded_queries = self._expand_queries(working_query)
            queries_to_search = expanded_queries
            stats["queries_expanded"] = len(expanded_queries)
        else:
            if enable_multi_query and enable_hybrid:
                logger.debug("Hybrid 模式已启用，跳过 Multi-Query 扩展（两者互斥）")
            stats["queries_expanded"] = 1

        # Step 3: 确定分类
        category = None
        if mode == "keyword":
            category = self._classify_query_by_keywords(query)  # 使用原始查询分类
        elif mode == "metadata_only":
            category = self._extract_category_from_query(query)

        stats["category_filter"] = category

        # Step 4: 执行检索（支持 Hybrid）
        if enable_hybrid:
            # 使用 Hybrid 混合检索（不支持multi-query，直接使用单查询）
            results = self._hybrid_search(
                working_query,  # 使用重写后的查询
                top_k=top_k * 2,  # 获取更多候选
                mode=mode
            )
            stats["retrieval_method"] = "hybrid"
        elif len(queries_to_search) > 1:
            # 多查询检索
            results = self._retrieve_multi_query(
                queries_to_search,
                top_k=top_k,
                category_filter=category
            )
            stats["retrieval_method"] = "multi_query"
        else:
            # 单查询检索
            results = self.retrieve(
                queries_to_search[0],
                top_k=top_k * 2,  # 获取更多以便过滤
                category_filter=category
            )
            stats["retrieval_method"] = "vector_only"

        stats["raw_results_count"] = len(results)

        # Step 5: Rerank 精排序
        # 顺序说明：rerank 必须在阈值过滤之前。
        # rerank 的价值就是修正粗排的错误顺序，若先按粗排分数过滤，
        # 被粗排低估的正确文档就没有机会被精排救回来。
        if enable_rerank and results:
            if RERANK_TOP_K <= 0:
                raise RerankError("重排候选上限必须大于零")
            candidates = results[:RERANK_TOP_K]
            # 仅在整批实际打分后计数，过滤与最终截断不改变此数。
            results = self._rerank_results(query, candidates, top_k=len(candidates))
            stats["rerank_candidates"] = len(results)
            stats["rerank_executed"] = True

        # Step 6: 相关性过滤（统一口径：relevance ∈ [0,1] 越大越好）
        # 不设"结果太少就放宽阈值"的兜底：那会让知识库中确实没有答案的问题
        # 也返回勉强凑数的结果，直接破坏无答案识别能力。宁缺毋滥。
        if enable_threshold:
            min_relevance = RETRIEVAL_MIN_RELEVANCE
            before = len(results)
            results = [
                r for r in results
                if r.get('relevance', compute_relevance(r)) >= min_relevance
            ]
            stats["min_relevance"] = min_relevance
            stats["filtered_results_count"] = len(results)
            logger.info(
                f"相关性过滤: {before} -> {len(results)} (min_relevance={min_relevance})"
            )

        # 限制返回数量
        final_results = results[:top_k]
        stats["final_results_count"] = len(final_results)
        stats["top_relevance"] = (
            final_results[0].get('relevance') if final_results else None
        )

        return {
            "results": final_results,
            "original_query": query,
            "expanded_queries": expanded_queries,
            "mode": mode,
            "stats": stats
        }

    def __repr__(self):
        doc_count = self.vectordb.count()
        return f"Retriever(documents={doc_count}, model={self.embedder.model_name})"


if __name__ == "__main__":
    # 测试代码
    print("=" * 70)
    print("Retriever 模块测试")
    print("=" * 70)

    # 初始化
    retriever = Retriever()
    print(f"\n{retriever}\n")

    # 添加测试数据（如果数据库为空）
    if retriever.vectordb.count() == 0:
        print("数据库为空，添加测试数据...\n")

        from .ingestion import DocumentIngestion

        test_docs = [
            {
                "content": "示例政策文档：这是一个用于测试的政策类文档。包含规定和制度相关内容。",
                "metadata": {"category": "policies", "file": "sample_policy.md"}
            },
            {
                "content": "示例工作文档：这是关于工作流程和规范的文档。包含日常工作指南。",
                "metadata": {"category": "work", "file": "sample_work.md"}
            },
            {
                "content": "示例福利文档：这是关于员工福利的文档。包含各种福利政策说明。",
                "metadata": {"category": "benefits", "file": "sample_benefits.md"}
            }
        ]

        ingestion = DocumentIngestion(retriever.vectordb, retriever.embedder)
        for i, doc in enumerate(test_docs):
            ingestion.ingest_text(
                text=doc["content"],
                doc_id=f"test_doc_{i}",
                metadata=doc["metadata"]
            )

        print(f"✓ 已添加 {len(test_docs)} 条测试数据\n")

    # 测试检索
    queries = [
        "关于政策的问题？",
        "工作流程是什么？",
        "有什么福利？"
    ]

    for query in queries:
        print("=" * 70)
        print(f"查询: {query}")
        print("=" * 70)

        results = retriever.retrieve(query, top_k=2)

        for i, result in enumerate(results, 1):
            meta = result['metadata']
            doc = result['document']
            distance = result.get('distance', 'N/A')

            print(f"\n结果 {i}:")
            print(f"  来源: {meta['category']}/{meta['file']}")
            print(f"  相似度: {distance}")
            print(f"  内容: {doc[:80]}...")

        print()

    # 测试上下文组合
    print("\n" + "=" * 70)
    print("测试上下文组合")
    print("=" * 70)

    query = "关于政策的问题？"
    context = retriever.retrieve_with_context(query, top_k=2)

    print(f"\n查询: {query}\n")
    print("组合的上下文:")
    print(context)

    print("\n✓ 测试完成")
