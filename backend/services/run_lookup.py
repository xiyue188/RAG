'''Read only the registration and public status of an account's direct chat.'''
from contextlib import asynccontextmanager

from sqlalchemy import or_, select

from backend.db.models import Run, RunStep, Session
from backend.db.session import session_scope
from backend.services import libraries

_FAILURE_STAGES = {'registration', 'retrieval', 'generation', 'persistence', 'restart'}


def _stage(status, error):
    if status == 'running':
        return 'accepted'
    if status == 'ok':
        return 'complete'
    if status in ('error', 'unknown', 'cancelled') and isinstance(error, str):
        stage, _, code = error.partition(':')
        if stage in _FAILURE_STAGES and code:
            return stage
    raise libraries.Unavailable


def _valid_id(value, max_length=36):
    return (isinstance(value, str) and 0 < len(value) <= max_length
            and value.strip() == value and '\x00' not in value)


def _valid_scope(saved):
    return (isinstance(saved, dict) and saved.keys() == {'kb_id', 'member_id', 'all_documents', 'versions'}
            and _valid_id(saved['kb_id'])
            and (saved['member_id'] is None or _valid_id(saved['member_id']))
            and isinstance(saved['all_documents'], bool) and isinstance(saved['versions'], dict)
            and all(_valid_id(doc) and _valid_id(version) for doc, version in saved['versions'].items()))


async def _registration(sql, owner_id, trace_id):
    # Registration steps are immutable. Reject missing, misplaced or contradictory markers.
    query = (select(Run.id, RunStep.seq, RunStep.node, RunStep.state_snapshot)
             .join(RunStep).where(Run.trace_id == trace_id, Run.owner_id == owner_id,
                 or_(RunStep.seq.in_((0, 1)), RunStep.node.in_(('direct_chat', 'library_scope')))))
    steps = {(row.seq, row.node): row for row in await sql.execute(query)}
    marker = steps.pop((1, 'direct_chat'), None)
    if marker is None:
        raise libraries.Unavailable
    flags = marker.state_snapshot
    if (not isinstance(flags, dict) or flags.keys() != {'follow_up', 'library'}
            or not all(isinstance(value, bool) for value in flags.values())):
        raise libraries.Unavailable
    saved = None
    if flags['library']:
        scope = steps.pop((0, 'library_scope'), None)
        if scope is None or not _valid_scope(scope.state_snapshot):
            raise libraries.Unavailable
        saved = scope.state_snapshot
    if steps:
        raise libraries.Unavailable
    return marker.id, flags['follow_up'], saved


async def _check_session(sql, actor, sid, saved):
    if not _valid_id(sid, max_length=64):
        raise libraries.Unavailable
    meta = await sql.scalar(select(Session.meta).where(
        Session.id == sid, Session.owner_id == actor).with_for_update(read=True))
    if not isinstance(meta, dict) or ('library_scope' in meta) != (saved is not None):
        raise libraries.Unavailable
    if saved is not None and (not _valid_scope(meta['library_scope']) or meta['library_scope'] != saved):
        raise libraries.Unavailable


async def chat_status(sql, actor, trace_id, *, registration=None):
    if not actor or not _valid_id(trace_id):
        raise libraries.Unavailable
    if registration is None:
        registration = await _registration(sql, actor, trace_id)
    run_id, follow_up, saved = registration
    scope = await libraries.restore_scope(sql, actor, saved) if saved is not None else None
    row = (await sql.execute(select(Run.status, Run.error, Run.session_id).where(
        Run.id == run_id, Run.trace_id == trace_id, Run.owner_id == actor))).one_or_none()
    if row is None:
        raise libraries.Unavailable
    if row.session_id is not None:
        await _check_session(sql, actor, row.session_id, saved)
    elif follow_up or row.status == 'ok':
        # Clearing a session sets this FK to NULL, even on failed follow-ups.
        raise libraries.Unavailable
    return {'trace_id': trace_id, 'status': row.status, 'stage': _stage(row.status, row.error),
            'session_id': row.session_id}, scope


@asynccontextmanager
async def authorized_status(token, actor, trace_id):
    if not actor or not _valid_id(trace_id):
        raise libraries.Unavailable
    async with session_scope() as sql:
        registration = await _registration(sql, actor, trace_id)
    async with libraries.operation(token, actor) as sql:
        yield await chat_status(sql, actor, trace_id, registration=registration)
