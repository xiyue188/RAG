"""Bind each operation to its original writer, grant and replacement target."""
from uuid import uuid4

from sqlalchemy import select

from backend.cache import redis_client
from backend.db.models import Document, DocumentVersion, IngestTask, User
from backend.services import libraries


async def check_grant(sql, actor, kb_id, member_id, *, write=True, exclusive=False):
    grant = await libraries.authorize(sql, actor, kb_id, exclusive=exclusive)
    if grant.member_id != member_id:
        raise libraries.Unavailable
    if write and grant.role not in ('owner', 'editor'):
        raise libraries.Forbidden
    return grant


async def recheck_writer(sql, task):
    user = await sql.get(User, task.actor_id, with_for_update={'read': True})
    if user is None or not user.active:
        raise libraries.Unavailable
    return await check_grant(sql, task.actor_id, task.kb_id, task.member_id)


def receipt(task, version=None):
    if (task.status == 'done') != (version is not None):
        raise RuntimeError('Incomplete publication record')
    return dict(task_id=task.id, operation_id=task.operation_id, filename=task.filename,
                status=task.status, size_bytes=task.size_bytes, error=task.error,
                created_at=task.created_at.isoformat(), chunk_count=task.chunk_count,
                document_id=version.document_id if version else task.document_id,
                version_id=version.id if version else None, expected_version=task.expected_version,
                retry_of=task.retry_of)


def _owned(actor, grant):
    return (IngestTask.kb_id == grant.kb_id, IngestTask.actor_id == actor,
            IngestTask.member_id == grant.member_id)


async def include_stages(rows):
    # No network call inside a SQL transaction. The single worker runs at most one task.
    for row in rows:
        if row['status'] == 'running':
            progress = await redis_client.hgetall(f"ingest:{row['task_id']}")
            if progress.get('stage') in ('parsing', 'chunking', 'embedding', 'storing'):
                row['stage'] = progress['stage']


async def tasks(sql, actor, grant, *, operation_id=None, task_id=None):
    query = (select(IngestTask, DocumentVersion)
             .outerjoin(DocumentVersion, DocumentVersion.task_id == IngestTask.id)
             .where(*_owned(actor, grant)).order_by(IngestTask.created_at.desc(), IngestTask.id))
    if operation_id is not None:
        query = query.where(IngestTask.operation_id == operation_id)
    if task_id is not None:
        query = query.where(IngestTask.id == task_id)
    return [receipt(task, version) for task, version in await sql.execute(query)]


async def accept(sql, actor, grant, *, filename, size_bytes, source_sha256, operation_id,
                 document_id, expected_version, retry_of):
    # The caller holds the library write lock. Replays precede target checks:
    # a successful replacement has already made its own precondition false.
    prior = await sql.scalar(select(IngestTask).where(
        IngestTask.actor_id == actor, IngestTask.kb_id == grant.kb_id,
        IngestTask.operation_id == operation_id))
    target = (filename, document_id, expected_version)
    if prior is not None:
        if (prior.member_id != grant.member_id or prior.source_sha256 != source_sha256
                or prior.retry_of != retry_of or (prior.filename, prior.document_id, prior.expected_version) != target):
            raise libraries.Conflict
        return (await tasks(sql, actor, grant, task_id=prior.id))[0], False
    if retry_of:
        failed = await sql.scalar(select(IngestTask).where(*_owned(actor, grant), IngestTask.id == retry_of))
        if (failed is None or failed.status != 'error'
                or (failed.filename, failed.document_id, failed.expected_version) != target):
            raise libraries.Conflict
    current = await sql.scalar(select(DocumentVersion).join(Document).where(
        Document.kb_id == grant.kb_id, Document.filename == filename, DocumentVersion.active.is_(True)))
    if (current is None and document_id is not None) or (current and (
            current.id != expected_version or current.document_id != document_id)):
        raise libraries.Conflict
    task = IngestTask(id=str(uuid4()), status='pending', kb_id=grant.kb_id, actor_id=actor,
                      member_id=grant.member_id, operation_id=operation_id, filename=filename,
                      size_bytes=size_bytes, document_id=document_id, expected_version=expected_version,
                      retry_of=retry_of, source_sha256=source_sha256)
    sql.add(task)
    await sql.flush()
    return receipt(task), True
