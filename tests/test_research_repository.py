import asyncio
import hashlib

import pytest
import pytest_asyncio
from sqlalchemy import event, select, text, update
from sqlalchemy.exc import IntegrityError

from backend.db.models import Run, RunStep, ToolCall, User
from backend.repositories.research import ResearchRepository, StepConflict
from backend.repositories.runs import RunRepository
from backend.repositories.sessions import OwnershipError

pytestmark = pytest.mark.asyncio

REGISTRATION = {'strategy': 'adaptive', 'scope': {'versions': {'doc': 'v1'}}}
ACTION = {'tool': 'search', 'query': '补贴', 'anchor': ''}
STEP = {'action': ACTION, 'added': ['c1'], 'ms': 1.625, 'ok': True, 'observation': 'private text'}
REPORT = {'reason': 'sufficient', 'cost': {'ms': 12.75, 'calls': 1}, 'complete': True}
CANCEL = {'reason': 'cancelled', 'cost': {'ms': 0}, 'complete': False}


@pytest_asyncio.fixture
async def actors(db):
    async with db.session_scope() as sql:
        owner = User(username='owner', password_hash='x')
        admin = User(username='admin', password_hash='x', role='admin')
        sql.add_all([owner, admin])
        await sql.flush()
        return owner.id, admin.id


@pytest_asyncio.fixture
async def run(db, actors):
    async with db.session_scope() as sql:
        return await ResearchRepository(sql).register(actors[0], 'question', REGISTRATION)


async def attempt(db, run, method, *args):
    async with db.session_scope() as sql:
        return await method(ResearchRepository(sql), run.owner_id, run.trace_id, *args)


async def test_registration_is_private_and_recent_filters_before_paging(db, actors):
    actor, admin = actors
    async with db.session_scope() as sql:
        repo = ResearchRepository(sql)
        first = await repo.register(actor, 'first', REGISTRATION)
        last = await repo.register(actor, 'last', {'strategy': 'direct'})
        other = await repo.register(admin, 'other', REGISTRATION)
        runs = RunRepository(sql)
        unmarked = await runs.create('unmarked', route='research', owner_id=actor)
        await runs.add_step(unmarked.id, seq=1, node='research', owner_id=actor)
        direct = await runs.create('direct', route='direct', owner_id=actor)
        await runs.add_step(direct.id, seq=0, node='research', owner_id=actor)

    async with db.session_scope() as sql:
        repo = ResearchRepository(sql)
        run, saved = await repo.get(actor, first.trace_id)
        assert (run.query, run.route, run.owner_id, run.status) == ('first', 'research', actor, 'running')
        marker = (await sql.scalars(select(RunStep).where(RunStep.run_id == first.id))).one()
        assert (marker.seq, marker.node, marker.state_snapshot) == (0, 'research', REGISTRATION)
        assert saved == REGISTRATION
        assert [(r.id, reg) for r, reg in await repo.recent(actor, limit=1)] == [(last.id, {'strategy': 'direct'})]
        assert [(r.id, reg) for r, reg in await repo.recent(actor, before=last.id)] == [(first.id, REGISTRATION)]
        assert await repo.recent(actor, before=first.id) == []
        assert await repo.get(admin, first.trace_id) is None
        for hidden in (other, unmarked, direct):
            assert await repo.get(actor, hidden.trace_id) is None
            with pytest.raises(OwnershipError):
                await repo.read(actor, hidden.trace_id)
            assert not await repo.reserve(actor, hidden.trace_id, 1, ACTION)
            assert not await repo.record(actor, hidden.trace_id, 1, STEP)
            assert not await repo.finish(actor, hidden.trace_id, 'cancelled', CANCEL)


async def test_disabled_or_missing_owner_cannot_use_research(db, actors):
    actor, _ = actors
    async with db.session_scope() as sql:
        repo = ResearchRepository(sql)
        run = await repo.register(actor, 'question', REGISTRATION)
        await sql.execute(update(User).where(User.id == actor).values(active=False))
        for invalid in (None, actor):
            with pytest.raises(OwnershipError):
                await repo.register(invalid, 'question', REGISTRATION)
            assert await repo.get(invalid, run.trace_id) is None
            assert await repo.recent(invalid) == []
            assert not await repo.reserve(invalid, run.trace_id, 1, ACTION)


async def test_registration_respects_callers_rollback(db, actors):
    actor, _ = actors
    async with db.get_sessionmaker()() as sql:
        await ResearchRepository(sql).register(actor, 'rollback', REGISTRATION)
        await sql.rollback()
    async with db.session_scope() as sql:
        assert await sql.scalar(select(Run.id)) is None
        assert await sql.scalar(select(RunStep.id)) is None


@pytest.mark.parametrize('status', ['error', 'unknown'])
async def test_disabled_owner_only_allows_body_free_failure(db, actors, run, status):
    actor, admin = actors
    async with db.session_scope() as sql:
        repo = ResearchRepository(sql)
        assert await repo.reserve(actor, run.trace_id, 1, ACTION)
        await sql.execute(update(User).where(User.id == actor).values(active=False))
        report = {'reason': 'private text', 'claims': ['private text'], 'cost': {'ms': 3.8}}
        assert not await repo.record(actor, run.trace_id, 1, STEP)
        assert not await repo.finish(admin, run.trace_id, status, report)
        assert not await repo.finish(actor, run.trace_id, 'ok', REPORT)
        assert not await repo.finish(actor, run.trace_id, 'cancelled', CANCEL)
        assert await repo.finish(actor, run.trace_id, status, report)
        assert not await repo.finish(actor, run.trace_id, 'unknown', report)
        with pytest.raises(OwnershipError):
            await repo.read(actor, run.trace_id)
    async with db.session_scope() as sql:
        stored = await sql.get(Run, run.id)
        assert stored.status == status and stored.total_ms == 4 and stored.finished_at
        assert 'private text' not in str(stored.error)
        assert 'private text' not in str((await sql.scalars(select(RunStep.state_snapshot))).all())
        assert await sql.scalar(select(ToolCall.id)) is None


async def test_reserve_and_record_require_the_same_action_and_a_positive_sequence(db, run):
    actor, trace = run.owner_id, run.trace_id
    changed = dict(ACTION, query='other')
    async with db.session_scope() as sql:
        repo = ResearchRepository(sql)
        for seq in (-1, 0):
            with pytest.raises(ValueError):
                await repo.reserve(actor, trace, seq, ACTION)
        assert not await repo.reserve(actor, trace, 2, ACTION)
        assert not await repo.record(actor, trace, 1, STEP)
        assert await repo.reserve(actor, trace, 1, ACTION)
        assert not await repo.reserve(actor, trace, 3, ACTION)
        assert not await repo.reserve(actor, trace, 1, dict(reversed(ACTION.items())))
        with pytest.raises(StepConflict):
            await repo.reserve(actor, trace, 1, changed)
        with pytest.raises(StepConflict):
            await repo.record(actor, trace, 1, dict(STEP, action=changed))
        pending, = (await repo.read(actor, trace))['steps']
        assert pending['action'] == ACTION and pending['status'] == 'pending' and pending['ok'] is None
        assert await sql.scalar(select(ToolCall.id)) is None
        assert await repo.record(actor, trace, 1, STEP)
        assert not await repo.reserve(actor, trace, 1, ACTION)
        with pytest.raises(StepConflict):
            await repo.reserve(actor, trace, 1, changed)


async def test_concurrent_retries_have_one_winner_and_one_tool_summary(db, run):
    async def race(method, payload):
        outcomes = await asyncio.gather(*(attempt(db, run, method, 1, payload) for _ in range(3)))
        assert sorted(outcomes) == [False, False, True]

    await race(ResearchRepository.reserve, ACTION)
    await race(ResearchRepository.record, STEP)
    async with db.session_scope() as sql:
        call = (await sql.scalars(select(ToolCall))).one()
        assert (call.run_id, call.seq, call.tool, call.ok, call.ms) == (run.id, 1, 'search', True, 2)
        encoded = f'{run.id}:1:search:' + '{"anchor":"","query":"补贴"}'
        assert call.idempotency_key == hashlib.sha1(encoded.encode()).hexdigest()
        assert ACTION['query'] not in str(call.args)
        assert call.result_summary and 'private text' not in call.result_summary
        assert await sql.scalar(select(RunStep.ms).where(RunStep.seq == 1)) == 2
        assert await ResearchRepository(sql).finish(run.owner_id, run.trace_id, 'ok', REPORT)
    await db.dispose_engine()
    async with db.session_scope() as sql:
        row = await sql.get(Run, run.id)
        assert row.status == 'ok' and row.total_ms == 13
        snapshot = await ResearchRepository(sql).read(run.owner_id, run.trace_id)
        assert snapshot['status'] == 'ok' and snapshot['steps'] == [STEP] and snapshot['report'] == REPORT


async def test_concurrent_different_arguments_cannot_share_or_overwrite_a_slot(db, run):
    choices = [ACTION, dict(ACTION, query='other')]
    outcomes = await asyncio.gather(*(attempt(db, run, ResearchRepository.reserve, 1, action)
                                      for action in choices), return_exceptions=True)
    winner = outcomes.index(True)
    assert isinstance(outcomes[1 - winner], StepConflict)
    snapshot = await attempt(db, run, ResearchRepository.read)
    assert snapshot['steps'][0]['action'] == choices[winner]


async def test_missing_tool_outcome_never_becomes_a_success(db, run):
    assert await attempt(db, run, ResearchRepository.reserve, 1, ACTION)
    async with db.session_scope() as sql:
        repo = ResearchRepository(sql)
        with pytest.raises(ValueError):
            await repo.record(run.owner_id, run.trace_id, 1, dict(STEP, ok=None))
    async with db.session_scope() as sql:
        assert await sql.scalar(select(ToolCall.id)) is None
        snapshot = await ResearchRepository(sql).read(run.owner_id, run.trace_id)
        assert snapshot['steps'][0]['status'] == 'pending'


async def test_reserved_but_not_started_is_not_a_tool_call(db, run):
    async with db.session_scope() as sql:
        repo = ResearchRepository(sql)
        assert await repo.reserve(run.owner_id, run.trace_id, 1, ACTION)
        assert not await repo.reserve(run.owner_id, run.trace_id, 2, ACTION)
        skipped = dict(STEP, started=False, added=[], ok=False, result='budget')
        assert await repo.record(run.owner_id, run.trace_id, 1, skipped)
        assert (await repo.read(run.owner_id, run.trace_id))['steps'] == [skipped]
        assert await sql.scalar(select(ToolCall.id)) is None


@pytest.mark.parametrize('status', ['ok', 'no_answer'])
async def test_unresolved_step_cannot_be_closed_as_a_success(db, run, status):
    assert await attempt(db, run, ResearchRepository.reserve, 1, ACTION)
    assert not await attempt(db, run, ResearchRepository.finish, status, REPORT)
    assert await attempt(db, run, ResearchRepository.record, 1, STEP)
    assert await attempt(db, run, ResearchRepository.finish, 'ok', REPORT)


async def test_failure_retains_cost_and_keys_are_scoped_by_run_and_step(db, run):
    actor = run.owner_id
    failed = dict(STEP, ok=False, ms=0.25, result='timeout', added=[])
    report = {'reason': 'timeout', 'cost': {'ms': 15.5, 'calls': 2}}
    async with db.session_scope() as sql:
        repo = ResearchRepository(sql)
        other = await repo.register(actor, 'retry', REGISTRATION)
        for item, seq, step in [(run, 1, STEP), (run, 2, failed), (other, 1, STEP)]:
            assert await repo.reserve(actor, item.trace_id, seq, ACTION)
            assert await repo.record(actor, item.trace_id, seq, step)
        assert await repo.finish(actor, run.trace_id, 'error', report)
    async with db.session_scope() as sql:
        calls = (await sql.scalars(select(ToolCall).order_by(ToolCall.id))).all()
        assert len({call.idempotency_key for call in calls}) == 3
        assert not calls[1].ok and calls[1].ms == 0
        saved = await sql.get(Run, run.id)
        assert saved.total_ms == 16 and 'timeout' in saved.error
        data = await ResearchRepository(sql).read(actor, run.trace_id)
        assert data['steps'] == [STEP, failed] and data['report'] == report


async def test_completion_and_cancellation_cannot_split_status_and_report(db, run):
    cases = [('ok', REPORT), ('cancelled', CANCEL)]
    outcomes = await asyncio.gather(*(attempt(db, run, ResearchRepository.finish, *case) for case in cases))
    assert sorted(outcomes) == [False, True]
    status, report = cases[outcomes.index(True)]
    snapshot = await attempt(db, run, ResearchRepository.read)
    assert (snapshot['status'], snapshot['report']) == (status, report)
    async with db.session_scope() as sql:
        stored = await sql.get(Run, run.id)
        assert (stored.status, stored.total_ms) == (status, round(report['cost']['ms']))


@pytest.mark.parametrize('cancel', [True, False], ids=['cancel', 'restart'])
async def test_unresolved_call_stays_unknown_and_late_writes_are_rejected(db, run, cancel):
    actor, trace = run.owner_id, run.trace_id
    async with db.session_scope() as sql:
        repo = ResearchRepository(sql)
        assert await repo.reserve(actor, trace, 1, ACTION)
        assert await repo.record(actor, trace, 1, STEP)
        assert await repo.reserve(actor, trace, 2, ACTION)
        assert (await repo.read(actor, trace))['report'] is None
    await db.dispose_engine()
    async with db.session_scope() as sql:
        repo = ResearchRepository(sql)
        if cancel:
            assert await repo.finish(actor, trace, 'cancelled', CANCEL)
        else:
            assert await repo.interrupt() == 1
        assert await repo.interrupt() == 0
    assert not await attempt(db, run, ResearchRepository.reserve, 3, ACTION)
    assert not await attempt(db, run, ResearchRepository.record, 2, STEP)
    assert not await attempt(db, run, ResearchRepository.finish, 'ok', REPORT)
    snapshot = await attempt(db, run, ResearchRepository.read)
    assert snapshot['status'] == ('cancelled' if cancel else 'unknown')
    assert snapshot['report'] == (CANCEL if cancel else None)
    earlier, unresolved = snapshot['steps']
    assert earlier == STEP and unresolved['action'] == ACTION
    assert unresolved['status'] == 'unknown' and unresolved['result'] == 'interrupted'
    assert unresolved['ok'] is None and unresolved['ms'] is None
    async with db.session_scope() as sql:
        assert (await sql.scalars(select(ToolCall.seq))).all() == [1]
        stored = await sql.get(Run, run.id)
        assert stored.finished_at and stored.total_ms == (0 if cancel else None)


async def test_interrupt_only_matches_registered_research_including_disabled_owners(db, run):
    actor = run.owner_id
    async with db.session_scope() as sql:
        runs = RunRepository(sql)
        await runs.create('missing marker', route='research', owner_id=actor)
        direct = await runs.create('wrong route', route='direct', owner_id=actor)
        await runs.add_step(direct.id, seq=0, node='research', owner_id=actor)
        stray = await runs.create('wrong node', route='research', owner_id=actor)
        await runs.add_step(stray.id, seq=0, node='library_scope', owner_id=actor)
        await sql.execute(update(User).where(User.id == actor).values(active=False))
    async with db.session_scope() as sql:
        assert await ResearchRepository(sql).interrupt() == 1
    async with db.session_scope() as sql:
        assert (await sql.scalars(select(Run.id).where(Run.status != 'running'))).all() == [run.id]
        saved = await sql.get(Run, run.id)
        assert saved.status == 'unknown' and saved.error == 'restart:interrupted'


@pytest.mark.parametrize('table', ['tool_calls', 'run_steps'])
async def test_failed_insert_rolls_back_step_or_terminal_status(db, run, table):
    assert await attempt(db, run, ResearchRepository.reserve, 1, ACTION)
    if table == 'run_steps':
        assert await attempt(db, run, ResearchRepository.record, 1, STEP)
    async with db.session_scope() as sql:
        await sql.execute(text(f'''CREATE TRIGGER fail_insert BEFORE INSERT ON {table}
                                  BEGIN SELECT RAISE(ABORT, 'test write failure'); END'''))
    with pytest.raises(IntegrityError, match='test write failure'):
        if table == 'tool_calls':
            await attempt(db, run, ResearchRepository.record, 1, STEP)
        else:
            await attempt(db, run, ResearchRepository.finish, 'ok', REPORT)
    snapshot = await attempt(db, run, ResearchRepository.read)
    assert snapshot['status'] == 'running' and snapshot['report'] is None
    if table == 'tool_calls':
        assert snapshot['steps'][0]['status'] == 'pending'
        async with db.session_scope() as sql:
            assert await sql.scalar(select(ToolCall.id)) is None
    else:
        assert snapshot['steps'] == [STEP]


async def test_read_refreshes_cached_run_and_steps_in_one_statement(db, run):
    async with db.get_sessionmaker()() as sql:
        repo = ResearchRepository(sql)
        cached, _ = await repo.get(run.owner_id, run.trace_id)
        await sql.commit()
        assert await attempt(db, run, ResearchRepository.finish, 'cancelled', CANCEL)
        queries = []

        @event.listens_for(db.get_engine().sync_engine, 'before_cursor_execute')
        def capture(conn, cursor, statement, parameters, context, executemany):
            if statement.lstrip().upper().startswith('SELECT'):
                queries.append(statement)

        snapshot = await repo.read(run.owner_id, run.trace_id)
        assert snapshot['status'] == cached.status == 'cancelled'
        assert snapshot['report'] == CANCEL and snapshot['steps'] == []
        assert len(queries) == 1
