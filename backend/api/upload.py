"""文档上传：同步与 SSE 消费同一条发布事件流，异步请求只负责交接。"""

import asyncio
import json
import logging
import uuid
from hashlib import sha256
from contextlib import aclosing, suppress
from dataclasses import dataclass
from pathlib import Path

from anyio import CancelScope
from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy import select

from backend.adapters import StreamingIngestionAdapter
from backend.cache import redis_client
from backend.db.models import DocumentVersion, IngestTask
from backend.db.session import session_scope
from backend.repositories import IngestTaskRepository
from backend.services import ingest_service
from backend.services.document_service import get_ingestion_async
from backend.services.temp_files import remove_temp_file, write_temp_file
from config import SUPPORTED_FILE_TYPES

logger = logging.getLogger(__name__)
router = APIRouter()
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024
SUPPORTED_UPLOAD_TYPES = {ext.lower() for ext in SUPPORTED_FILE_TYPES}


def _validate_target(files, document_id, expected_version):
    if document_id is None and expected_version is None:
        return
    if len(files) != 1 or not (document_id or "").strip() or not (expected_version or "").strip():
        raise HTTPException(400, "替换仅支持单个文件，须同时提供 document_id 和 expected_version")


@dataclass
class _StagedFile:
    filename: str
    size: int = 0
    path: str | None = None
    error: str | None = None
    skipped: bool = False
    digest: str | None = None

    async def cleanup(self):
        if self.path is None:
            return
        # Starlette 断流会取消整个发送作用域；清理仍需等到磁盘操作完成。
        with CancelScope(shield=True):
            try:
                await asyncio.to_thread(remove_temp_file, self.path)
                self.path = None
            except OSError as exc:
                logger.warning("上传暂存文件清理失败: %s", type(exc).__name__)


async def _stage(file: UploadFile, *, checksum=False) -> _StagedFile:
    item = _StagedFile(file.filename or "")
    ext = Path(item.filename).suffix.lower()
    if ext not in SUPPORTED_UPLOAD_TYPES:
        item.skipped = True
        item.error = f"不支持的文件格式：{ext}"
        return item

    try:
        content = await file.read(MAX_FILE_SIZE_BYTES + 1)
        item.size = len(content)
        if item.size > MAX_FILE_SIZE_BYTES:
            item.size = file.size or item.size
            item.error = "文件过大，上限 10MB"
            return item

        if checksum:
            item.digest = await asyncio.to_thread(lambda: sha256(content).hexdigest())
        # 取消等待不会中止写盘线程。保留任务，取回迟到的路径再传播取消。
        writer = asyncio.create_task(asyncio.to_thread(write_temp_file, content, ext))
        try:
            item.path = await asyncio.shield(writer)
        except asyncio.CancelledError:
            with CancelScope(shield=True), suppress(Exception):
                item.path = await writer
                await item.cleanup()
            raise
    except Exception as exc:
        logger.warning("上传暂存失败: %s", type(exc).__name__)
        item.error = "文件读取或暂存失败"
    return item


def _error(filename, stage, message):
    return {"type": "error", "data": {"filename": filename, "stage": stage, "message": message}}


async def _publish(item: _StagedFile, document_id, expected_version):
    """逐文件只认第一个终态。进度或 EOF 都不是发布成功的凭据。"""
    if item.skipped:
        yield {"type": "file_skipped", "data": {"filename": item.filename, "reason": item.error}}
        return
    if item.error:
        yield _error(item.filename, "file_read", item.error)
        return

    try:
        adapter = StreamingIngestionAdapter(await get_ingestion_async())
        stream = adapter.ingest_file_stream(
            item.path, item.filename, category="uploaded",
            document_id=document_id, expected_version=expected_version,
        )
        async with aclosing(stream):
            async for event in stream:
                kind = event["type"]
                data = event["data"]
                if kind == "error":
                    data.setdefault("filename", item.filename)
                    data.setdefault("stage", "ingestion")
                    data.setdefault("message", "文档处理失败")
                elif kind == "upload_complete":
                    if (not data.get("document_id") or not data.get("version_id")
                            or data.get("chunk_count", 0) <= 0 or data.get("success") is False):
                        yield _error(item.filename, "ingestion", "发布回执不完整，请核对文档版本")
                        return
                yield event
                if kind in ("upload_complete", "error"):
                    return
    except Exception as exc:
        logger.warning("上传发布异常: %s", type(exc).__name__)
        yield _error(item.filename, "ingestion", "文档处理失败，请核对后重试")
        return
    yield _error(item.filename, "ingestion", "未收到发布终态，请核对文档版本")


@router.post("/documents/upload", summary="上传文档（同步版本）")
async def upload_documents(
    files: list[UploadFile] = File(...),
    document_id: str | None = None,
    expected_version: str | None = None,
):
    _validate_target(files, document_id, expected_version)
    results = []
    for file in files:
        item = await _stage(file)
        result = {"filename": item.filename, "size": item.size, "chunks": 0,
                  "success": False, "error": item.error}
        try:
            async for event in _publish(item, document_id, expected_version):
                data = event["data"]
                if event["type"] == "upload_complete":
                    result.update(success=True, chunks=data["chunk_count"],
                                  document_id=data["document_id"], version_id=data["version_id"])
                elif event["type"] == "error":
                    result["error"] = data["message"]
        finally:
            await item.cleanup()
        results.append(result)

    processed = sum(row["success"] for row in results)
    return JSONResponse({
        "success": processed > 0,
        "files_processed": processed,
        "files_failed": len(files) - processed,
        "total_files": len(files),
        "total_chunks": sum(row["chunks"] for row in results),
        "files": results,
    })


def _sse(event):
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


async def _cleanup(staged):
    for item in staged:
        await item.cleanup()


class _UploadResponse(StreamingResponse):
    """发送响应头或帧时也可能断开，此时生成器未启动或仍停在 yield。"""

    def __init__(self, content, staged):
        super().__init__(content, media_type="text/event-stream", headers={
            "Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no",
        })
        self.staged = staged

    async def __call__(self, scope, receive, send):
        try:
            async with aclosing(self.body_iterator):
                await super().__call__(scope, receive, send)
        finally:
            await _cleanup(self.staged)


@router.post("/documents/upload/stream", summary="上传文档（SSE 流式版本）")
async def upload_documents_stream(
    files: list[UploadFile] = File(...),
    document_id: str | None = None,
    expected_version: str | None = None,
):
    _validate_target(files, document_id, expected_version)
    # 响应开始后 UploadFile 可能已关闭，提前逐份暂存，内存只保留路径。
    staged = []
    try:
        for file in files:
            staged.append(await _stage(file))
    except BaseException:
        await _cleanup(staged)
        raise

    async def event_generator():
        total = len(staged)
        processed = 0
        try:
            yield _sse({"type": "upload_start", "data": {"total_files": total}})
            for item in staged:
                async with aclosing(_publish(item, document_id, expected_version)) as stream:
                    async for event in stream:
                        if event["type"] == "upload_complete":
                            processed += 1
                        yield _sse(event)
                await item.cleanup()
        finally:
            await _cleanup(staged)

        yield _sse({"type": "all_complete", "data": {
            "total": total, "success": processed, "failed": total - processed,
        }})

    return _UploadResponse(event_generator(), staged)


@router.post("/documents/upload/async", summary="异步上传文档（立即返回 task_id）")
async def upload_documents_async(
    files: list[UploadFile] = File(...),
    document_id: str | None = None,
    expected_version: str | None = None,
):
    """202 只代表受理，按 task_id 查询最终发布结果。"""
    _validate_target(files, document_id, expected_version)
    results = []
    for file in files:
        item = await _stage(file)
        result = {"task_id": None, "filename": item.filename, "status": "error", "error": item.error}
        results.append(result)
        if item.error:
            continue

        task_id = str(uuid.uuid4())
        try:
            async with session_scope() as session:
                await IngestTaskRepository(session).create(
                    filename=item.filename, size_bytes=item.size, category="uploaded", task_id=task_id,
                )
            result["task_id"] = task_id
            await ingest_service.enqueue(
                task_id, item.path, item.filename, category="uploaded",
                document_id=document_id, expected_version=expected_version,
            )
            item.path = None  # 入队成功后仅 worker 负责清理。
            result["status"] = "pending"
        except (Exception, asyncio.CancelledError) as exc:
            logger.warning("异步上传失败 task_id=%s: %s", task_id, type(exc).__name__)
            if result["task_id"] is None:
                result["error"] = "创建摄入任务失败"
            else:
                result["error"] = "摄入任务入队失败，请重新上传"
                with CancelScope(shield=True):
                    async with session_scope() as session:
                        await IngestTaskRepository(session).mark_error(task_id, error=result["error"])
            if isinstance(exc, asyncio.CancelledError):
                raise
        finally:
            await item.cleanup()

    return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content={"tasks": results})


@router.get("/documents/tasks/{task_id}", summary="查询异步摄入任务状态")
async def get_ingest_task(task_id: str):
    """查询异步摄入任务的状态与进度。

    返回格式：
    ```json
    {
      "task_id": "...",
      "filename": "...",
      "status": "pending|running|done|error",
      "document_id": "...",
      "version_id": "...",
      "chunk_count": 42,
      "error": null,
      "progress": {"stage": "embedding", "progress": "42.0", "message": "..."}
    }
    ```

    `progress` 从 Redis 读取（高频更新），`status` 从 PG 读取（权威终态）。
    Redis 不可用时 `progress` 为空字典。
    """
    # 只认这次任务发布的版本，不按同名文档的当前活动版反推。
    statement = (
        select(IngestTask, DocumentVersion.document_id, DocumentVersion.id)
        .outerjoin(DocumentVersion, DocumentVersion.task_id == IngestTask.id)
        .where(IngestTask.id == task_id)
    )
    async with session_scope() as s:
        row = (await s.execute(statement)).one_or_none()

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"任务 {task_id} 不存在",
        )

    task, document_id, version_id = row
    # 读 Redis 进度（不可用时返回空字典，不报错）
    progress = await redis_client.hgetall(f"ingest:{task_id}")

    return {
        "task_id": task.id,
        "filename": task.filename,
        "size_bytes": task.size_bytes,
        "status": task.status,
        "document_id": document_id,
        "version_id": version_id,
        "chunk_count": task.chunk_count,
        "error": task.error,
        "created_at": task.created_at.isoformat(),
        "finished_at": task.finished_at.isoformat() if task.finished_at else None,
        "progress": progress,
    }

