'''Research runs share the caller's short transaction with their steps and tool calls.'''
from __future__ import annotations

import hashlib
import json

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..db.models import Run, RunStep, User, utcnow
from .base import BaseRepository
from .runs import RunRepository
from .sessions import OwnershipError, owned_by


class StepConflict(ValueError):
    '''The same run and sequence already name another action.'''


def _research_rows(actor: str):
    return (select(Run, RunStep.seq, RunStep.node, RunStep.state_snapshot).join(RunStep)
            .where(Run.route == 'research', Run.owner_id.is_not(None), owned_by(Run.owner_id, actor))
            .execution_options(populate_existing=True))


def _marker():
    return (RunStep.seq == 0) & (RunStep.node == 'research')


def _key(run_id: int, seq: int, action: dict) -> str:
    args = action.copy()
    tool = args.pop('tool')
    encoded = json.dumps(args, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    return hashlib.sha1(f'{run_id}:{seq}:{tool}:{encoded}'.encode()).hexdigest()


class ResearchRepository(BaseRepository):
    def __init__(self, sql: AsyncSession) -> None:
        super().__init__(sql)
        self.runs = RunRepository(sql)

    async def register(self, actor: str, goal: str, registration: dict) -> Run:
        if not actor:
            raise OwnershipError('Research requires an account')
        if not isinstance(registration, dict):
            raise ValueError('Invalid research registration')
        run = await self.runs.create(goal, route='research', owner_id=actor)
        await self.runs.add_step(run.id, seq=0, node='research', state_snapshot=registration, owner_id=actor)
        return run

    async def get(self, actor: str, trace_id: str) -> tuple[Run, dict] | None:
        query = _research_rows(actor).where(_marker(), Run.trace_id == trace_id)
        row = (await self.session.execute(query)).one_or_none()
        if row is None or not isinstance(row.state_snapshot, dict):
            return None
        return row.Run, row.state_snapshot

    async def recent(self, actor: str, *, before: int | None = None, limit: int = 20) -> list[tuple[Run, dict]]:
        query = _research_rows(actor).where(_marker()).order_by(Run.id.desc()).limit(max(0, limit))
        if before is not None:
            query = query.where(Run.id < before)
        return [(row.Run, row.state_snapshot) for row in await self.session.execute(query)
                if isinstance(row.state_snapshot, dict)]

    async def _lock(self, actor: str, trace_id: str) -> tuple[int, bool] | None:
        # Same lock order as account operations. SQLite sessions already use BEGIN IMMEDIATE.
        active = await self.session.scalar(select(User.active).where(User.id == actor).with_for_update(read=True))
        if active is None:
            return None
        query = (select(Run.id, RunStep.state_snapshot).join(RunStep)
                 .where(Run.owner_id == actor, Run.trace_id == trace_id, Run.route == 'research',
                        Run.status == 'running', _marker()).with_for_update(of=Run))
        row = (await self.session.execute(query)).one_or_none()
        if row is None or not isinstance(row.state_snapshot, dict):
            return None
        return row.id, active

    async def _slot(self, run_id: int, seq: int, action: dict) -> RunStep | None:
        if type(seq) is not int or seq < 1:
            raise ValueError('Invalid research step number')
        query = (select(RunStep).where(RunStep.run_id == run_id, RunStep.seq == seq)
                 .execution_options(populate_existing=True))
        slot = await self.session.scalar(query)
        if slot is not None and (slot.node not in ('research_pending', 'research_step')
                                 or slot.state_snapshot['action'] != action):
            raise StepConflict('Research step already reserved for another action')
        return slot

    async def reserve(self, actor: str, trace_id: str, seq: int, action: dict) -> bool:
        locked = await self._lock(actor, trace_id)
        if locked is None or not locked[1]:
            return False
        run_id, _ = locked
        if await self._slot(run_id, seq, action) is not None:
            return False
        if seq > 1:
            previous = select(RunStep.id).where(RunStep.run_id == run_id, RunStep.seq == seq - 1,
                                                RunStep.node == 'research_step')
            if await self.session.scalar(previous) is None:
                return False
        await self.runs.add_step(run_id, seq=seq, node='research_pending', owner_id=actor,
                                 state_snapshot={'action': action})
        return True

    async def record(self, actor: str, trace_id: str, seq: int, step: dict) -> bool:
        locked = await self._lock(actor, trace_id)
        if locked is None or not locked[1]:
            return False
        run_id, _ = locked
        action = step['action']
        slot = await self._slot(run_id, seq, action)
        if slot is None or slot.node != 'research_pending':
            return False
        if not isinstance(step.get('ok'), bool):
            raise ValueError('Missing tool outcome')
        ms = round(step['ms'])
        key = _key(run_id, seq, action)
        args = {'query_chars': len(action.get('query', '')), 'has_anchor': bool(action.get('anchor'))}
        summary = 'added=' + str(len(step['added']))
        slot.node, slot.ms, slot.state_snapshot = 'research_step', ms, step
        if step.get('started') is False:
            await self.session.flush()
            return True
        await self.runs.add_tool_call(run_id, seq=seq, tool=action['tool'], args=args, result_summary=summary,
                                      ms=ms, ok=step['ok'], idempotency_key=key, owner_id=actor)
        return True

    async def finish(self, actor: str, trace_id: str, status: str, report: dict) -> bool:
        locked = await self._lock(actor, trace_id)
        if locked is None:
            return False
        run_id, active = locked
        if not active:
            if status not in ('error', 'unknown'):
                return False
            # RunRepository.finish requires an active owner. Never retain a disabled user's payload.
            result = await self.session.execute(update(Run).where(
                Run.id == run_id, Run.owner_id == actor, Run.trace_id == trace_id, Run.status == 'running',
            ).values(status=status, error='research:disabled', finished_at=utcnow(),
                     total_ms=round(report['cost']['ms'])))
            return result.rowcount == 1
        progress = select(func.max(RunStep.seq), func.count().filter(RunStep.node == 'research_pending'))
        last, pending = (await self.session.execute(progress.where(RunStep.run_id == run_id))).one()
        if pending and status in ('ok', 'no_answer'):
            return False
        error = 'research:' + report['reason'] if status in ('error', 'unknown') else None
        if not await self.runs.finish(run_id, status=status, total_ms=round(report['cost']['ms']),
                                      error=error, owner_id=actor, trace_id=trace_id):
            return False
        await self.runs.add_step(run_id, seq=last + 1, node='research_report', state_snapshot=report, owner_id=actor)
        return True

    async def read(self, actor: str, trace_id: str) -> dict:
        # One statement also refreshes a Run previously fetched for the caller's scope check.
        query = _research_rows(actor).where(Run.trace_id == trace_id).order_by(RunStep.seq)
        rows = (await self.session.execute(query)).all()
        if (not rows or rows[0].seq != 0 or rows[0].node != 'research'
                or not isinstance(rows[0].state_snapshot, dict)):
            raise OwnershipError('Research unavailable')
        status = rows[0].Run.status
        steps, report = [], None
        for row in rows[1:]:
            if row.node == 'research_step':
                steps.append(row.state_snapshot)
            elif row.node == 'research_pending':
                running = status == 'running'
                steps.append({'action': row.state_snapshot['action'], 'added': [], 'ms': None, 'ok': None,
                              'status': 'pending' if running else 'unknown',
                              'result': 'pending' if running else 'interrupted'})
            elif row.node == 'research_report' and status != 'running':
                report = row.state_snapshot
        return {'status': status, 'steps': steps, 'report': report}

    async def interrupt(self) -> int:
        registered = select(RunStep.run_id).where(_marker())
        result = await self.session.execute(update(Run).where(
            Run.route == 'research', Run.owner_id.is_not(None), Run.status == 'running', Run.id.in_(registered),
        ).values(status='unknown', finished_at=utcnow(), error='restart:interrupted')
          .execution_options(synchronize_session='fetch'))
        return result.rowcount
