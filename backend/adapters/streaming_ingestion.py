"""One publication workflow for immediate, streaming, and queued uploads."""
import asyncio
from hashlib import sha256
from pathlib import Path

from rag.chunker import chunk_with_metadata
from rag.ingestion import DocumentTextError, extract_document
from rag.logger import get_logger
from backend.services.publication import publish

logger = get_logger(__name__)


class StreamingIngestionAdapter:
    def __init__(self, ingestion):
        self.ingestion = ingestion

    async def ingest_file_stream(self, file_path, filename, category='uploaded', *,
                                 document_id=None, expected_version=None, task_id=None, expected_digest=None):
        from backend.services.document_service import invalidate_after_publish

        def event(kind, **data):
            return {'type': kind, 'data': dict(filename=filename, **data)}

        stage = 'file_access'
        try:
            path = Path(file_path)
            source = await asyncio.to_thread(path.read_bytes)
            if expected_digest is not None and (await asyncio.to_thread(sha256, source)).hexdigest() != expected_digest:
                raise ValueError('上传内容已变更，请重新选择文件')
            yield event('file_received', size=len(source), category=category)
            stage = 'parsing'
            yield event('parsing_start')
            content = await asyncio.to_thread(extract_document, source, path.suffix)
            yield event('parsing_done', chars=len(content))
            stage = 'chunking'
            yield event('chunking_start')
            pairs = await asyncio.to_thread(chunk_with_metadata, content)
            count = len(pairs)
            if not count:
                raise ValueError('文件没有可索引内容')
            yield event('chunking_done', chunk_count=count)
            stage = 'embedding'
            yield event('embedding_start', total_chunks=count)
            vectors = []
            for start in range(0, count, 32):
                texts = [p for p, _ in pairs[start:start + 32]]
                batch = await asyncio.to_thread(self.ingestion.embedder.encode_documents,
                                                texts, to_list=True)
                if len(batch) != len(texts):
                    raise ValueError('向量数量与切片不符')
                vectors.extend(batch)
                yield event('embedding_progress', current=len(vectors), total=count,
                            percentage=round(len(vectors) * 100 / count, 1))
            yield event('embedding_done', chunk_count=count)
            stage = 'storing'
            yield event('storing_start')
            result = await publish(self.ingestion.vectordb, source, filename, category,
                                   pairs, vectors, document_id=document_id,
                                   expected_version=expected_version, task_id=task_id)
        except Exception as exc:
            logger.warning('Ingestion failed at %s: %s', stage, type(exc).__name__)
            if isinstance(exc, DocumentTextError):
                message = str(exc)
            elif expected_digest is not None:
                message = {'file_access':'文件读取失败，请重新选择', 'parsing':'无法解析文件，请检查格式和编码',
                           'chunking':'无法提取有效文本', 'embedding':'向量化失败，请重试',
                           'storing':'发布失败，请核对当前版本'}.get(stage, '文档处理失败')
            else:
                message = str(exc) if type(exc) is ValueError else '文档处理失败，请核对后重试'
            yield event('error', stage=stage, message=message)
            return

        await invalidate_after_publish()
        yield event('storing_done', **result)
        yield event('indexing_done', **result)
        yield event('upload_complete', success=True, **result)
