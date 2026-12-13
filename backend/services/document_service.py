"""SQL 决定活动版本；仅预览时在线程池按版本读取 Chroma 正文。"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

import config
from backend.services.publication import catalog, retire
from rag import DocumentIngestion, Embedder, VectorDB
from rag.logger import get_logger

logger = get_logger(__name__)

_vectordb: Optional[VectorDB] = None


def get_vectordb() -> VectorDB:
    """进程级单例。

    ChromaDB 客户端持有到磁盘的连接与内存索引，每请求新建会重复初始化。
    这与连接池必须复用是同一条理由。
    """
    global _vectordb
    if _vectordb is None:
        _vectordb = VectorDB(collection_name=config.PUBLISHED_COLLECTION)
    return _vectordb



class DocumentService:
    """文档的读写。所有 ChromaDB 调用都 offload 到线程池。"""

    def __init__(self, vectordb: Optional[VectorDB] = None) -> None:
        # 允许注入，便于测试；默认用单例
        self._vectordb = vectordb or get_vectordb()

    async def list_documents(self, include_chunks: bool = False) -> List[Dict[str, Any]]:
        rows = await catalog()
        result = []
        for name, version in rows:
            result.append(dict(file=name, category='uploaded', document_id=version.document_id,
                               version_id=version.id, chunk_count=version.chunk_count,
                               chunks=await self._chunks(version) if include_chunks else None))
        return result

    async def _chunks(self, version):
        def fetch():
            raw = self._vectordb.get_collection().get(
                where={'version_id': version.id}, include=['documents', 'metadatas'])
            rows = sorted(zip(raw['ids'], raw['documents'], raw['metadatas'], strict=True),
                          key=lambda row: row[2]['seq'])
            if len(rows) != version.chunk_count or any(
                meta['seq'] != i or key != f'{version.id}_chunk_{i}'
                or meta.get('version_id') != version.id or not text or not text.strip()
                for i, (key, text, meta) in enumerate(rows)
            ):
                raise RuntimeError('活动版本缺少切片，请检查索引')
            return [dict(id=key, content=text, index=meta['seq']) for key, text, meta in rows]
        return await asyncio.to_thread(fetch)

    async def get_chunks(self, file_name: str, expected_version: Optional[str] = None) -> List[Dict[str, Any]]:
        rows = await catalog(file_name)
        if expected_version is not None and (not rows or rows[0][1].id != expected_version):
            raise ValueError('文档版本已变更，请刷新后重试')
        return await self._chunks(rows[0][1]) if rows else []

    async def delete_document(self, file_name: str, expected_version: str) -> int:
        count = await retire(file_name, expected_version)
        if count:
            await invalidate_after_publish()
        return count

    async def stats(self) -> Dict[str, Any]:
        return {'total_chunks': sum(v.chunk_count for _, v in await catalog()),
                'vectordb_name': self._vectordb.collection_name}


async def invalidate_after_publish():
    # 检索按 SQL 快照读取。通知失败不能把已发布的版本改判为失败。
    from backend.cache import redis_client
    try:
        await redis_client.bump_kb_version()
    except Exception:
        logger.warning('发布已提交，缓存通知失败')


_document_service: Optional[DocumentService] = None


def get_document_service() -> DocumentService:
    """单例。与 `get_chat_service()` 一致的形状。"""
    global _document_service
    if _document_service is None:
        _document_service = DocumentService()
    return _document_service


# ============================================================
# 摄入器
# ============================================================

_ingestion: Optional[DocumentIngestion] = None


def get_ingestion() -> DocumentIngestion:
    """摄入器单例。

    **首次调用会加载 embedding 模型，是秒级阻塞操作** ——
    异步调用方必须走 `get_ingestion_async()`。
    """
    global _ingestion
    if _ingestion is None:
        logger.info("初始化 DocumentIngestion...")
        _ingestion = DocumentIngestion(get_vectordb(), Embedder())
        logger.info("DocumentIngestion 初始化完成")
    return _ingestion


async def get_ingestion_async() -> DocumentIngestion:
    """异步入口。首次加载模型不阻塞事件循环。"""
    return await asyncio.to_thread(get_ingestion)
