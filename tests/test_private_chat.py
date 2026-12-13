"""M3A-06.3: real temporary SQL, synthetic owners and an offline model."""
from datetime import timedelta
from unittest.mock import Mock

import pytest
import pytest_asyncio
from sqlalchemy import select

from backend.db.models import Run, Session, User, utcnow
from backend.repositories import RunRepository, SessionRepository
from backend.services import chat_service as chat

pytestmark = pytest.mark.asyncio
ALICE = '00000000-0000-0000-0000-000000000001'
BOB = '00000000-0000-0000-0000-000000000002'


@pytest_asyncio.fixture
async def service(db, monkeypatch):
    async with db.session_scope() as sql:
        sql.add_all([User(id=ALICE, username='alice', password_hash='unused'),
                     User(id=BOB, username='bob', password_hash='unused', role='admin')])
    model = Mock(spec=chat.LLMClient)
    model.answer_smart_stream.return_value = ['part1', 'part2']
    monkeypatch.setattr(chat, 'LLMClient', lambda: model)
    for name in ('get_vectordb', 'Embedder', 'Retriever'):
        monkeypatch.setattr(chat, name, Mock())
    return chat.ChatService()


async def allowed(transaction=None):
    return True


async def ask(service, owner=ALICE, *, check=allowed, retrieval=False, question='private'):
    return [event async for event in service.answer_stream(
        'same', question, use_retrieval=retrieval, owner_id=owner, still_authorized=check)]


def assert_revoked(events):
    assert [e['type'] for e in events if e['type'] in ('error', 'done')] == ['error']
    assert events[-1]['data']['code'] == 'access_revoked'


@pytest.mark.parametrize('retrieval, check', [(True, allowed), (False, None)])
async def test_private_chat_requires_check_and_explicitly_disabled_retrieval(service, db, retrieval, check):
    events = await ask(service, check=check, retrieval=retrieval)
    assert_revoked(events)
    assert len(events) == 1
    service.llm.answer_smart_stream.assert_not_called()
    chat.get_vectordb.assert_not_called()
    async with db.session_scope() as sql:
        assert await sql.get(Session, 'same') is None
        assert await sql.scalar(select(Run.id)) is None


async def test_unscoped_repositories_cannot_read_or_change_private_rows(service, db):
    async with db.session_scope() as sql:
        sql.add(Session(id='same', owner_id=ALICE))
        await sql.flush()
        run = Run(query='secret', session_id='same', owner_id=ALICE)
        sql.add(run)

    async with db.session_scope() as sql:
        sessions, runs = SessionRepository(sql), RunRepository(sql)
        assert await runs.get_by_trace(run.trace_id) is None
        assert not await runs.list_recent()
        assert not await runs.list_unfinished(utcnow() + timedelta(hours=1))
        assert not await runs.count_by_status()
        assert not await runs.finish(run.id)
        with pytest.raises(PermissionError):
            await runs.add_step(run.id, seq=1, node='wrong')
        with pytest.raises(PermissionError):
            await runs.add_tool_call(run.id, seq=1, tool='wrong')
        with pytest.raises(PermissionError):
            await runs.create(query='wrong', session_id='same')
        assert not await sessions.count_active()
        assert not await sessions.touch('same')
        assert not await sessions.cleanup_expired(timeout_seconds=0)
        with pytest.raises(PermissionError):
            await sessions.get_or_create('same')
        with pytest.raises(PermissionError):
            await sessions.append_message('same', role='user', content='wrong')
        with pytest.raises(PermissionError):
            await sessions.history('same')
        with pytest.raises(PermissionError):
            await sessions.clear('same')


async def test_collision_keeps_original_owner_and_run_links(service, db):
    async with db.session_scope() as sql:
        sessions, runs = SessionRepository(sql), RunRepository(sql)
        await sessions.get_or_create('same', owner_id=ALICE)
        await sessions.get_or_create('other', owner_id=BOB)
        run = await runs.create(query='only alice', session_id='same', owner_id=ALICE)
        with pytest.raises(PermissionError):
            await sessions.get_or_create('same', owner_id=BOB)
        with pytest.raises(PermissionError):
            await sessions.append_message('other', role='assistant', content='wrong',
                                          run_id=run.id, owner_id=BOB)
        with pytest.raises(PermissionError):
            await runs.create(query='wrong', session_id='same', owner_id=BOB)
        assert await runs.finish(run.id, owner_id=ALICE)
        assert await sessions.clear('same', owner_id=ALICE)
    async with db.session_scope() as sql:
        runs = RunRepository(sql)
        assert await runs.get_by_trace(run.trace_id, owner_id=BOB) is None
        assert await runs.get_by_trace(run.trace_id) is None
        got = await runs.get_by_trace(run.trace_id, owner_id=ALICE)
        assert (got.session_id, got.owner_id, got.status) == (None, ALICE, 'ok')
        assert [r.id for r in await runs.list_recent(owner_id=ALICE)] == [run.id]
        assert not await runs.list_recent(owner_id=BOB)


async def test_owned_turn_survives_restart_and_clear_keeps_trace(service, db):
    events = await ask(service)
    assert events[-1]['type'] == 'done', events
    trace = events[-1]['data']['trace_id']
    chat.get_vectordb.assert_not_called()
    await db.dispose_engine()
    fresh = chat.ChatService()
    history = await fresh.get_session_history('same', owner_id=ALICE)
    assert [m['content'] for m in history] == ['private', 'part1part2']
    assert history[-1]['metadata']['trace_id'] == trace
    assert (await ask(fresh, question='follow up'))[-1]['type'] == 'done'
    assert 'private' in fresh.llm.answer_smart_stream.call_args.kwargs['conversation_context']
    assert await fresh.clear_session('same', owner_id=ALICE, still_authorized=allowed)
    assert not await fresh.get_session_history('same', owner_id=ALICE)
    async with db.session_scope() as sql:
        run = await RunRepository(sql).get_by_trace(trace, owner_id=ALICE)
        assert run.owner_id == ALICE and run.session_id is None
        assert await RunRepository(sql).get_by_trace(trace, owner_id=BOB) is None


@pytest.mark.parametrize('owner, outsider', [(ALICE, BOB), (ALICE, None), (None, ALICE)])
async def test_warm_history_cannot_be_read_used_or_cleared_by_outsider(service, db, owner, outsider):
    assert (await ask(service, owner))[-1]['type'] == 'done'
    async with db.session_scope() as sql:
        assert (await sql.get(Session, 'same')).owner_id == owner
        assert (await sql.scalars(select(Run))).one().owner_id == owner
    for instance in (service, chat.ChatService()):
        with pytest.raises(PermissionError):
            await instance.get_session_history('same', owner_id=outsider)
        with pytest.raises(PermissionError):
            await instance.clear_session('same', owner_id=outsider, still_authorized=allowed)
        denied = await ask(instance, outsider, question='other')
        assert_revoked(denied)
        assert len(denied) == 1
    assert service.llm.answer_smart_stream.call_count == 1
    assert (await ask(service, owner, question='follow up'))[-1]['type'] == 'done'
    assert 'private' in service.llm.answer_smart_stream.call_args.kwargs['conversation_context']


async def test_disabled_or_unknown_user_denied_even_on_cache_hit(service, db):
    assert (await ask(service))[-1]['type'] == 'done'
    async with db.session_scope() as sql:
        (await sql.get(User, ALICE)).active = False
    with pytest.raises(PermissionError):
        await service.get_session_history('same', owner_id=ALICE)
    with pytest.raises(PermissionError):
        await service.clear_session('same', owner_id=ALICE, still_authorized=allowed)
    assert_revoked(await ask(service))
    denied = [e async for e in service.answer_stream('new', 'q', False, owner_id='unknown',
                                                     still_authorized=allowed)]
    assert_revoked(denied)
    assert service.llm.answer_smart_stream.call_count == 1


async def test_hot_context_and_resolver_recheck_reused_id(service, db, monkeypatch):
    assert (await ask(service))[-1]['type'] == 'done'
    other = chat.ChatService()
    assert await other.clear_session('same', owner_id=ALICE, still_authorized=allowed)
    monkeypatch.setattr(chat.ConversationManager, 'extract_entities',
                        lambda self: [self.history[0].content] if self.history else [])
    assert (await ask(service, BOB, question='它'))[-1]['type'] == 'done'
    call = service.llm.answer_smart_stream.call_args
    assert call.args[0] == '它' and call.kwargs['conversation_context'] == ''
    assert_revoked(await ask(service, ALICE))
    assert service.llm.answer_smart_stream.call_count == 2


async def test_other_instance_wins_new_id_during_generation(service, db):
    pending = service.answer_stream('same', 'late', False, owner_id=ALICE, still_authorized=allowed)
    async for event in pending:
        if event['type'] == 'answer_chunk':
            break
    # SQLite uses BEGIN IMMEDIATE. A second writer also proves no open model transaction.
    winner = chat.ChatService()
    assert (await ask(winner, BOB, question='winner'))[-1]['type'] == 'done'
    assert_revoked([event async for event in pending])
    history = await winner.get_session_history('same', owner_id=BOB)
    assert [m['content'] for m in history] == ['winner', 'part1part2']
    async with db.session_scope() as sql:
        assert (await sql.scalars(select(Run))).one().owner_id == BOB


@pytest.mark.parametrize('stop_after', [None, 'connected', 'resolved', 'generation_start', 'answer_chunk'])
async def test_revocation_between_events_stops_before_next_read(service, db, stop_after):
    valid = stop_after is not None
    consumed = []

    async def check(transaction=None):
        return valid

    def generate():
        for part in ('first', 'late'):
            consumed.append(part)
            yield part

    service.llm.answer_smart_stream.return_value = generate()
    events = []
    async for event in service.answer_stream('same', 'q', False, owner_id=ALICE, still_authorized=check):
        events.append(event)
        if event['type'] == stop_after:
            valid = False
    assert_revoked(events)
    assert [e['type'] for e in events[-2:-1]] == ([] if stop_after is None else [stop_after])
    assert consumed == (['first'] if stop_after == 'answer_chunk' else [])
    if not consumed:
        service.llm.answer_smart_stream.assert_not_called()
    async with db.session_scope() as sql:
        assert await sql.get(Session, 'same') is None
        assert await sql.scalar(select(Run.id)) is None


@pytest.mark.parametrize('during_read', [True, False])
async def test_revocation_during_model_read_or_eof_never_saves(service, db, during_read):
    valid = True

    async def check(transaction=None):
        return valid

    def generate():
        nonlocal valid
        yield 'visible'
        valid = False
        if during_read:
            yield 'late'

    service.llm.answer_smart_stream.return_value = generate()
    events = await ask(service, check=check)
    assert_revoked(events)
    assert [e['data']['content'] for e in events if e['type'] == 'answer_chunk'] == ['visible']
    assert not await service.get_session_history('same', owner_id=ALICE)
    assert not any(c.history for c in service.sessions.values())
    async with db.session_scope() as sql:
        assert await sql.scalar(select(Run.id)) is None


async def test_revoked_after_commit_suppresses_done_and_cache_fill(service, db, monkeypatch):
    persist = chat._persist_run_async
    valid = True

    async def check(transaction=None):
        return valid

    async def revoke_after_commit(**kwargs):
        nonlocal valid
        trace = await persist(**kwargs)
        valid = False
        return trace

    monkeypatch.setattr(chat, '_persist_run_async', revoke_after_commit)
    assert_revoked(await ask(service, check=check))
    assert not service.sessions and not service.resolvers
    assert len(await service.get_session_history('same', owner_id=ALICE)) == 2


async def test_authorization_outage_fails_closed_without_disclosing_error(service):
    async def unavailable(transaction=None):
        raise RuntimeError('sensitive detail')

    events = await ask(service, check=unavailable)
    assert [e['type'] for e in events] == ['error']
    assert events[0]['data']['code'] == 'identity_unavailable'
    assert 'sensitive detail' not in str(events)
    service.llm.answer_smart_stream.assert_not_called()


async def test_same_id_is_exclusive_and_busy_does_not_hide_owner_mismatch(service):
    stream = service.answer_stream('same', 'first', False, owner_id=ALICE, still_authorized=allowed)
    try:
        assert (await anext(stream))['type'] == 'connected'
        assert (await ask(service))[-1]['data']['code'] == 'busy'
        with pytest.raises(ValueError):
            await service.clear_session('same', owner_id=ALICE, still_authorized=allowed)
        for outsider in (BOB, None):
            assert_revoked(await ask(service, outsider))
            with pytest.raises(PermissionError):
                await service.clear_session('same', owner_id=outsider, still_authorized=allowed)
    finally:
        await stream.aclose()
    assert (await ask(service))[-1]['type'] == 'done'


async def test_disabled_user_cannot_touch_append_count_or_expire_private_chat(service, db):
    from backend.services.identity import disable_user
    assert (await ask(service))[-1]['type'] == 'done'
    await disable_user(ALICE)
    async with db.session_scope() as sql:
        repo = SessionRepository(sql)
        assert not await repo.touch('same', owner_id=ALICE)
        assert not await repo.count_active(owner_id=ALICE)
        with pytest.raises(PermissionError):
            await repo.append_message('same', role='user', content='late', owner_id=ALICE)
        assert not await repo.cleanup_expired(0, owner_id=ALICE)
        assert await sql.get(Session, 'same') is not None
