"""Publish immutable chunks by switching visibility in one short SQL transaction."""
import asyncio
from hashlib import sha256
from uuid import uuid4

import numpy as np
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

import config
from backend.db.models import Document, DocumentVersion, IngestTask
from backend.db.session import session_scope
from backend.repositories.ingest import IngestTaskRepository
from backend.services.library_ingest import recheck_writer

LIBRARY = 'local'


async def _check_model(session, kb_id):
    conflict = await session.scalar(
        select(DocumentVersion.id).join(Document)
        .where(Document.kb_id == kb_id, DocumentVersion.active.is_(True),
               DocumentVersion.collection_name != config.PUBLISHED_COLLECTION).limit(1))
    if conflict:
        raise ValueError('索引模型已变更，请先核对并迁移原版本')


async def catalog(filename=None, *, kb_id=LIBRARY):
    stmt = (select(Document.filename, DocumentVersion)
            .join(DocumentVersion, Document.id == DocumentVersion.document_id)
            .where(Document.kb_id == kb_id, DocumentVersion.active.is_(True))
            .order_by(Document.filename))
    if filename is not None:
        stmt = stmt.where(Document.filename == filename)
    async with session_scope() as session:
        rows = (await session.execute(stmt)).all()
    if any(v.collection_name != config.PUBLISHED_COLLECTION for _, v in rows):
        raise RuntimeError('索引模型已变更，请先核对并迁移原版本')
    return rows


async def active_versions():
    return {v.id: v.chunk_count for _, v in await catalog()}


async def _retire(session, doc_id, old):
    result = await session.execute(
        update(DocumentVersion).where(DocumentVersion.document_id == doc_id,
                                      DocumentVersion.id == old,
                                      DocumentVersion.active.is_(True)).values(active=False))
    if result.rowcount != 1:
        raise ValueError('文档版本已变更，请刷新后重试')


async def retire(filename, expected_version):
    rows = await catalog(filename)
    if not rows:
        return 0
    _, version = rows[0]
    if not expected_version or version.id != expected_version:
        raise ValueError('删除需要当前版本，请刷新后重试')
    async with session_scope() as session:
        await _retire(session, version.document_id, expected_version)
    return version.chunk_count


def _stage(store, source, filename, category, doc_id, version, pairs, vectors):
    if store.collection_name != config.PUBLISHED_COLLECTION:
        raise ValueError('发布集合不匹配')
    if not pairs or len(vectors) != len(pairs):
        raise ValueError('切片或向量不完整')
    digest = sha256(source).hexdigest()
    config.ORIGINALS_DIR.mkdir(parents=True, exist_ok=True)
    original = config.ORIGINALS_DIR / version
    with original.open('xb') as f:
        f.write(source)
    if sha256(original.read_bytes()).hexdigest() != digest:
        raise ValueError('原件校验失败')
    for offset in range(0, len(pairs), 256):
        batch = pairs[offset:offset + 256]
        ids = [f'{version}_chunk_{offset+i}' for i in range(len(batch))]
        texts = [text for text, _ in batch]
        metadata = [dict(meta, file=filename, category=category, document_id=doc_id,
                         doc_key=version, version_id=version, seq=offset+i, total_chunks=len(pairs))
                    for i, (_, meta) in enumerate(batch)]
        store.add(ids=ids, documents=texts, metadatas=metadata,
                  embeddings=vectors[offset:offset + len(batch)])
        # Chroma 的正文与向量由不同消费者写入，正文读回不代表向量已可用。
        readback = store.get_collection().get(ids=ids, include=['documents', 'metadatas', 'embeddings'])
        observed = dict(zip(readback['ids'], zip(readback['documents'], readback['metadatas'],
                                                readback['embeddings'], strict=True), strict=True))
        if len(observed) != len(ids) or observed.keys() != set(ids):
            raise ValueError('写入切片不完整，未发布新版本')
        for i, key in enumerate(ids):
            text, meta, vector = observed[key]
            expected = np.asarray(vectors[offset + i])
            if (text != texts[i] or meta != metadata[i] or expected.ndim != 1
                    or np.shape(vector) != expected.shape or not np.any(expected)
                    or not np.isfinite(expected).all()
                    or not np.allclose(vector, expected, atol=1e-6, rtol=1e-5)):
                raise ValueError('写入校验失败，未发布新版本')
    return digest


async def _destination(session, task_id, filename, document_id, expected_version, digest):
    if task_id is None:
        return LIBRARY
    task = await session.get(IngestTask, task_id)
    if task is None or task.status != 'running':
        raise ValueError('任务已过期，拒绝发布')
    if task.kb_id is None:
        return LIBRARY
    if (task.filename, task.document_id, task.expected_version, task.source_sha256) != (
            filename, document_id, expected_version, digest):
        raise ValueError('上传内容或目标已变更')
    await recheck_writer(session, task)
    return task.kb_id


async def publish(store, source, filename, category, pairs, vectors, *, document_id=None,
                  expected_version=None, task_id=None):
    if not filename or len(filename) > 512 or bool(document_id) != bool(expected_version):
        raise ValueError('替换时必须同时指定文档和预期版本')
    source_hash = await asyncio.to_thread(lambda: sha256(source).hexdigest()) if task_id else None
    async with session_scope() as session:
        kb_id = await _destination(session, task_id, filename, document_id, expected_version, source_hash)
        await _check_model(session, kb_id)
        known = await session.scalar(select(Document.id).where(
            Document.kb_id == kb_id, Document.filename == filename))
    rows = await catalog(filename, kb_id=kb_id)
    if document_id:
        if document_id != known or not rows or rows[0][1].id != expected_version:
            raise ValueError('文档版本已变更，请刷新后重试')
    elif rows:
        raise ValueError('已有同名文档，请明确选择替换或改名')
    doc_id = known or str(uuid4())
    version = str(uuid4())
    digest = await asyncio.to_thread(_stage, store, source, filename, category,
                                     doc_id, version, pairs, vectors)
    # Unpublished files and vectors stay unreachable, even if a commit outcome is unknown.
    try:
        async with session_scope() as session:
            if kb_id != await _destination(session, task_id, filename, document_id, expected_version, digest):
                raise ValueError('任务归属已变更')
            await _check_model(session, kb_id)
            if task_id is not None and not await IngestTaskRepository(session).mark_done(
                    task_id, chunk_count=len(pairs)):
                raise ValueError('任务已过期，拒绝发布')
            if expected_version:
                await _retire(session, doc_id, expected_version)
            elif not known:
                session.add(Document(id=doc_id, kb_id=kb_id, filename=filename))
                await session.flush()
            session.add(DocumentVersion(id=version, document_id=doc_id, active=True,
                                        source_sha256=digest, collection_name=store.collection_name,
                                        chunk_count=len(pairs), task_id=task_id))
    except IntegrityError as exc:
        raise ValueError('文档或任务已变更，请刷新后重试') from exc
    except ValueError:
        raise
    except Exception as exc:
        # COMMIT 的确认可能在传输中丢失。按本次不可复用的 ID 查证，不能按当前文件名推断。
        try:
            async with session_scope() as check:
                saved = await check.get(DocumentVersion, version)
        except Exception as check_error:
            raise ValueError('发布结果未知，请刷新核对后再操作') from check_error
        if saved is None or saved.document_id != doc_id or saved.source_sha256 != digest:
            raise ValueError('未确认发布，请刷新核对后再操作') from exc
    return {'document_id': doc_id, 'version_id': version, 'chunk_count': len(pairs)}
