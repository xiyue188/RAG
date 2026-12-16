"""Account-owned extractive research, with SQL as the authority on every transition."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict
from hashlib import sha256
from time import monotonic

import config
from backend.db.session import session_scope
from backend.db.models import utcnow
from backend.repositories.research import ResearchRepository
from backend.services import libraries, run_lookup
from backend.services.research_tools import ResearchTools
from backend.services.research_replay import reconcile
from rag.research.engine import Budget, run_research

logger = logging.getLogger(__name__)
LIMITS = Budget()


async def _restore(sql, actor, saved):
    if saved.get('schema') != 1 or not run_lookup._valid_scope(saved.get('scope')):
        raise libraries.Unavailable
    scope = await libraries.restore_scope(sql, actor, saved['scope'])
    if scope.versions != saved.get('chunk_counts'):
        raise libraries.Unavailable
    return scope


async def register(sql, actor, *, goal, mode, strategy, kb_id=None, document_ids=None, parent_trace_id=None):
    repo = ResearchRepository(sql)
    if parent_trace_id:
        parent = await repo.get(actor, parent_trace_id)
        if parent:
            run, saved = parent
            scope = await _restore(sql, actor, saved)
            if run.status == 'running':
                raise libraries.Conflict
        else:
            chat, scope = await run_lookup.chat_status(sql, actor, parent_trace_id)
            if scope is None or chat['status'] != 'ok':
                raise libraries.Unavailable
        if kb_id is not None and kb_id != scope.kb_id:
            raise libraries.Unavailable
        if document_ids is not None:
            if not set(document_ids).issubset(scope.snapshot()['versions']):
                raise libraries.Unavailable
            selected = set(document_ids)
            scope = libraries.LibraryScope(scope.kb_id, scope.member_id, False,
                                           tuple(row for row in scope.documents if row[0] in selected))
            await scope.recheck(sql, actor)
    else:
        scope = await libraries.select_scope(sql, actor, kb_id, document_ids)
    registration = {
        'schema': 1, 'mode': mode, 'strategy': strategy, 'parent_trace_id': parent_trace_id,
        'scope': scope.snapshot(), 'chunk_counts': scope.versions, 'budget': asdict(LIMITS),
        'policy': 'extractive-rules-v1', 'generation_model': None,
        'embedding_id': sha256(config.EMBEDDING_MODEL_NAME.encode()).hexdigest(),
    }
    run = await repo.register(actor, goal, registration)
    return run.trace_id, scope


def _summary(run, saved):
    return {'trace_id': run.trace_id, 'goal': run.query, 'status': run.status, 'created_at': run.created_at,
            **{key: saved[key] for key in ('mode', 'strategy', 'parent_trace_id', 'scope')}}


async def recent(sql, actor, before, limit):
    repo = ResearchRepository(sql)
    cursor = await repo.get(actor, before) if before else None
    if before and not cursor:
        raise libraries.Unavailable
    position = cursor[0].id if cursor else None
    entries, scopes = [], set()
    if cursor:
        scopes.add(await _restore(sql, actor, cursor[1]))
    while True:
        rows = await repo.recent(actor, before=position, limit=50)
        for run, saved in rows:
            try:
                scope = await _restore(sql, actor, saved)
            except libraries.Unavailable:
                continue
            if len(entries) == limit:
                return {'items': entries, 'next_before': entries[-1]['trace_id']}, scopes
            scopes.add(scope)
            entries.append(_summary(run, saved))
        if len(rows) < 50:
            return {'items': entries, 'next_before': None}, scopes
        position = rows[-1][0].id


async def detail(sql, actor, trace, *, cancel=False):
    repo = ResearchRepository(sql)
    row = await repo.get(actor, trace)
    if not row:
        raise libraries.Unavailable
    run, saved = row
    scope = await _restore(sql, actor, saved)
    if cancel and run.status == 'running':
        elapsed = max(0, round((utcnow() - run.created_at).total_seconds() * 1000))
        await repo.finish(actor, trace, 'cancelled', _interrupted('cancelled', elapsed))
    facts = await repo.read(actor, trace)
    if facts['status'] in ('unknown', 'error', 'cancelled'):
        if facts['report'] is None:
            facts['report'] = _interrupted('interrupted', run.total_ms)
    return {**_summary(run, saved), **saved, **reconcile(facts, scope)}, scope


def _interrupted(reason, elapsed):
    return {'reason': reason, 'complete': False, 'claims': [], 'evidence': [],
            'cost': {'ms': elapsed, 'generation_tokens': 0, 'fee': 0}}


async def abandon(actor, trace):
    """The registration commit may have succeeded even if its acknowledgement was lost."""
    async with session_scope() as sql:
        await ResearchRepository(sql).finish(actor, trace, 'unknown', _interrupted('interrupted', 0))


class _Stopped(Exception):
    """Another caller owns this step, or this run has already closed."""


async def _execute(token, actor, trace, scope, goal, strategy):
    start = monotonic()

    async def write(method, *args):
        async with libraries.operation(token, actor) as sql:
            await scope.recheck(sql, actor)
            if not await method(ResearchRepository(sql), actor, trace, *args):
                raise _Stopped

    async def reserve(seq, action):
        await write(ResearchRepository.reserve, seq, action)

    async def record(seq, step):
        await write(ResearchRepository.record, seq, step)

    try:
        report = await run_research(goal, ResearchTools(scope), strategy=strategy, budget=LIMITS,
                                    reserve=reserve, record=record)
        report.pop('steps')  # Recorded incrementally in the same run, never duplicated in the report.
        if report['reason'] in ('timeout', 'failed'):
            status = 'error'
        else:
            status = 'ok' if report['complete'] else 'no_answer'
        await write(ResearchRepository.finish, status, report)
        return
    except _Stopped:
        return
    except (libraries.NotSignedIn, libraries.Unavailable):
        reason = 'revoked'
    except asyncio.CancelledError:
        # Explicit cancellation commits before signalling the worker. Shutdown can race it.
        reason = 'interrupted'
    except Exception as exc:
        logger.error('Research %s interrupted: %s', trace, type(exc).__name__)
        reason = 'failed'
    async with session_scope() as sql:
        status = 'unknown' if reason == 'interrupted' else 'error'
        report = _interrupted(reason, round((monotonic() - start) * 1000))
        await ResearchRepository(sql).finish(actor, trace, status, report)


class ResearchTasks:
    """One event loop. A disconnect leaves the worker running, a committed cancel stops it."""

    def __init__(self):
        self.tasks = {}

    def start(self, token, actor, trace, scope, goal, strategy):
        task = asyncio.create_task(_execute(token, actor, trace, scope, goal, strategy))
        self.tasks[trace] = task

        def done(completed):
            self.tasks.pop(trace, None)
            if not completed.cancelled() and completed.exception():
                logger.error('Research %s needs recovery: %s', trace, type(completed.exception()).__name__)

        task.add_done_callback(done)

    def cancel(self, trace):
        task = self.tasks.get(trace)
        if task:
            task.cancel()

    async def stop(self):
        tasks = list(self.tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
