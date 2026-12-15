"""Private library uploads, personal task receipts and version-bound previews."""
import asyncio
import logging
from contextlib import asynccontextmanager
from uuid import UUID

from anyio import CancelScope
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from backend.api.access import track_delivery
from backend.api.libraries import _operation
from backend.api.upload import MAX_FILE_SIZE_BYTES, _stage
from backend.db.session import session_scope
from backend.repositories.ingest import IngestTaskRepository
from backend.services import ingest_service, libraries, library_ingest, library_preview

router = APIRouter(prefix='/libraries/{kb_id}', tags=['Library documents'])
logger = logging.getLogger(__name__)


@asynccontextmanager
async def _access(request, kb_id, *, write=True, sending=True, exclusive=False):
    async with _operation(request) as (sql, actor):
        grant = await library_ingest.check_grant(sql, actor, kb_id, request.headers.get('x-library-member'),
                                                write=write, exclusive=exclusive)
        if sending and grant.member_id:
            track_delivery(request, grants=frozenset([grant.member_id])).sending = True
        yield sql, actor, grant


@router.post('/uploads', status_code=202)
async def upload(request: Request, kb_id: str, file: UploadFile = File(...), operation_id: UUID = Form(...),
                 document_id: str | None = Form(None, max_length=36),
                 expected_version: str | None = Form(None, max_length=36),
                 retry_of: str | None = Form(None, max_length=36)):
    fields = await request.form()
    name = file.filename or ''
    if (set(fields) - {'operation_id', 'document_id', 'expected_version', 'retry_of', 'file'}
            or len(fields) != len(fields.multi_items()) or bool(document_id) != bool(expected_version)
            or not name or len(name) > 512 or name.strip() != name
            or any(c in '/\\' or ord(c) < 32 or ord(c) == 127 for c in name)):
        raise HTTPException(422, 'invalid_upload')
    async with _access(request, kb_id, sending=False):
        pass
    item = await _stage(file, checksum=True)
    created = False
    try:
        if item.size > MAX_FILE_SIZE_BYTES:
            raise HTTPException(413, 'file_too_large')
        if item.skipped or (not item.error and not item.size):
            raise HTTPException(422, 'invalid_file')
        if item.error or not item.path:
            raise HTTPException(503, 'staging_failed')
        async with _access(request, kb_id, exclusive=True) as (sql, actor, grant):
            result, created = await library_ingest.accept(
                sql, actor, grant, filename=name, size_bytes=item.size, source_sha256=item.digest,
                operation_id=str(operation_id), document_id=document_id,
                expected_version=expected_version, retry_of=retry_of)
        if created:
            # Only the winner hands its temporary file to the worker, after SQL commit.
            await ingest_service.enqueue(result['task_id'], item.path, name,
                                         document_id=document_id, expected_version=expected_version)
            item.path = None
        return result
    except (Exception, asyncio.CancelledError) as exc:
        # The commit may have succeeded even if its acknowledgement was lost.
        # Only the newly generated task ID belongs to this attempted handoff.
        if created:
            with CancelScope(shield=True):
                try:
                    async with session_scope() as sql:
                        await IngestTaskRepository(sql).mark_error(result['task_id'], error='入队失败，请重试')
                except Exception as cleanup:
                    logger.warning('Upload handoff unconfirmed: %s', type(cleanup).__name__)
        if isinstance(exc, (HTTPException, asyncio.CancelledError)):
            raise
        raise HTTPException(503, 'queue_unavailable') from None
    finally:
        await item.cleanup()


@router.get('/tasks')
async def list_tasks(request: Request, kb_id: str, operation_id: UUID | None = None):
    async with _access(request, kb_id) as (sql, actor, grant):
        rows = await library_ingest.tasks(sql, actor, grant, operation_id=str(operation_id) if operation_id else None)
    await library_ingest.include_stages(rows)
    return {'tasks': rows}


@router.get('/tasks/{task_id}')
async def get_task(request: Request, kb_id: str, task_id: str):
    async with _access(request, kb_id) as (sql, actor, grant):
        rows = await library_ingest.tasks(sql, actor, grant, task_id=task_id)
        if not rows:
            raise libraries.Unavailable
    await library_ingest.include_stages(rows)
    return rows[0]


@router.get('/documents/{document_id}/versions/{version_id}/preview')
async def preview(request: Request, kb_id: str, document_id: str, version_id: str,
                  char_start: int | None = None, char_end: int | None = None):
    async with _access(request, kb_id, write=False, sending=False) as (sql, _, grant):
        source = await library_preview.current(sql, grant, document_id, version_id)
    try:
        result = await asyncio.to_thread(library_preview.read, source, char_start=char_start, char_end=char_end)
    except library_preview.InvalidRange:
        raise HTTPException(422, 'invalid_preview_range') from None
    except Exception as exc:
        logger.warning('Preview unavailable: %s', type(exc).__name__)
        raise HTTPException(503, 'preview_unavailable') from None
    async with _access(request, kb_id, write=False) as (sql, _, grant):
        if source != await library_preview.current(sql, grant, document_id, version_id):
            raise libraries.Unavailable
        return result
