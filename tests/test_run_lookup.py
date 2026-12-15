'''Status recovery is bound to the original account, grant, versions and conversation.'''
from uuid import uuid4

import pytest
from sqlalchemy import event, select, update

from backend.db.models import DocumentVersion, Run, RunStep, Session, User
from backend.services import chat_service, identity
from library_support import LIBS, accounts, create, document, grant, profile
from test_identity_access import BASE, application, client, service, sign_in

pytestmark = pytest.mark.asyncio
RUNS = BASE + '/runs/'
CLEAR = BASE + '/chat/session/'


async def conversation(db, owner, scope=None):
    sid = str(uuid4())
    async with db.session_scope() as sql:
        sql.add(Session(id=sid, owner_id=owner, meta={} if scope is None else {'library_scope': scope}))
    return sid


async def record(db, owner, *, status='running', error=None, sid=None, follow_up=False, scope=None, steps=None):
    trace = str(uuid4())
    if steps is None:
        steps = [(1, 'direct_chat', {'follow_up': follow_up, 'library': scope is not None})]
        if scope is not None:
            steps.append((0, 'library_scope', scope))
    async with db.session_scope() as sql:
        run = Run(trace_id=trace, owner_id=owner, session_id=sid, status=status, error=error,
                  query='private question', route='private-route')
        run.steps = [RunStep(seq=seq, node=node, state_snapshot=snapshot) for seq, node, snapshot in steps]
        sql.add(run)
    return trace


async def shared_scope(db, owner, reader):
    kb = await create(owner)
    member = await grant(owner, kb, reader)
    doc, version = await document(db, kb)
    return {'kb_id': kb, 'member_id': member, 'all_documents': True, 'versions': {doc: version}}


async def hidden(http, trace):
    response = await http.get(RUNS + trace)
    assert response.status_code == 404, response.text
    assert response.json() == {'detail': 'resource_unavailable'}
    assert response.headers['cache-control'] == 'no-store'


async def test_status_is_passive_and_only_returns_public_fields(db):
    async with client(application()) as http:
        uid = await sign_in(http, 'alice')
        sid = await conversation(db, uid)
        cases = [
            ('running', None, 'accepted', None, False),
            ('ok', None, 'complete', sid, False),
            ('error', 'registration:failed', 'registration', None, False),
            ('error', 'retrieval:unavailable', 'retrieval', sid, True),
            ('unknown', 'generation:interrupted', 'generation', None, False),
            ('cancelled', 'persistence:cancelled', 'persistence', sid, True),
            ('unknown', 'restart:interrupted', 'restart', None, False),
        ]
        expected = []
        for status, error, stage, session_id, follow_up in cases:
            trace = await record(db, uid, status=status, error=error, sid=session_id, follow_up=follow_up)
            expected.append(dict(trace_id=trace, status=status, stage=stage, session_id=session_id))
        await db.dispose_engine()
        statements = []
        engine = db.get_engine().sync_engine

        def capture(conn, cursor, statement, params, context, many):
            statements.append(statement.strip().lower())

        event.listen(engine, 'before_cursor_execute', capture)
        try:
            for result in expected:
                response = await http.get(RUNS + result['trace_id'])
                assert response.status_code == 200, response.text
                assert response.json() == result
                assert response.headers['cache-control'] == 'no-store'
        finally:
            event.remove(engine, 'before_cursor_execute', capture)
        assert statements and all(s.startswith(('select ', 'begin ')) for s in statements)
        assert not any('runs.query' in s or 'messages.' in s or 'evidence.' in s for s in statements)


async def test_lookup_requires_same_account_even_for_admin_and_has_no_local_route(db):
    trace = str(uuid4())
    async with client(application(None)) as local, client(application()) as guest:
        assert (await local.get(RUNS + trace)).status_code == 404
        assert (await guest.get(RUNS + trace)).status_code == 401
    async with accounts() as (alice, bob):
        uid = (await profile(alice))['id']
        other = (await profile(bob))['id']
        async with db.session_scope() as sql:
            await sql.execute(update(User).where(User.id == other).values(role='admin'))
        owned = await record(db, uid)
        assert (await alice.get(RUNS + owned)).status_code == 200
        assert (await alice.get(RUNS + owned, headers={'X-Workspace-User': other})).status_code == 401
        await hidden(bob, owned)
        await hidden(alice, trace)
        await hidden(alice, await record(db, None))
        await hidden(alice, await record(db, uid, sid=await conversation(db, other), status='ok'))
        assert (await alice.post(RUNS + owned)).status_code in (403, 405)
        assert (await alice.get(RUNS + owned + '/steps')).status_code != 200


async def test_old_malformed_or_contradictory_snapshots_never_fall_back_to_private(db):
    async with accounts() as (owner, reader):
        uid = (await profile(reader))['id']
        scope = await shared_scope(db, owner, reader)
        private = {'follow_up': False, 'library': False}
        library = {**private, 'library': True}
        saved = (0, 'library_scope', scope)
        marker = (1, 'direct_chat', library)
        for steps in (
            [], [saved], [(2, 'direct_chat', private)], [(1, 'other', private)],
            [(1, 'direct_chat', [])], [(1, 'direct_chat', {'library': False})],
            [(1, 'direct_chat', dict(private, follow_up=0))], [(1, 'direct_chat', dict(private, library='false'))],
            [(1, 'direct_chat', private), saved], [marker], [marker, (0, 'other', scope)],
            [marker, (2, 'library_scope', scope)], [marker, saved, (2, 'direct_chat', private)],
        ):
            await hidden(reader, await record(db, uid, steps=steps))
        for bad in ([], {}, dict(scope, all_documents=1), dict(scope, versions=[]),
                    dict(scope, versions={'doc': None}), dict(scope, member_id=None),
                    dict(scope, kb_id=[]), dict(scope, extra=True)):
            await hidden(reader, await record(db, uid, scope=bad))
        for status, error in [('private-status', None), ('error', 'private text:exception'), ('unknown', None)]:
            await hidden(reader, await record(db, uid, status=status, error=error))


async def test_clearing_session_hides_success_and_unfinished_follow_up(db):
    async with client(application()) as http:
        uid = await sign_in(http, 'alice')
        sid = await conversation(db, uid)
        first = await record(db, uid, sid=sid, status='ok')
        next_run = await record(db, uid, sid=sid, follow_up=True)
        for trace in (first, next_run):
            assert (await http.get(RUNS + trace)).json()['session_id'] == sid
        assert (await http.delete(CLEAR + sid)).status_code == 200
        async with db.session_scope() as sql:
            assert (await sql.scalars(select(Run.session_id))).all() == [None, None]
        for trace in (first, next_run):
            await hidden(http, trace)


async def test_real_chat_receipt_recovers_the_same_run_without_generating_again(db, monkeypatch):
    service(monkeypatch)
    async with accounts() as (owner, reader):
        scope = await shared_scope(db, owner, reader)
        payload = {'question': 'private', 'kb_id': scope['kb_id'], 'document_ids': []}
        answer = (await reader.post(BASE + '/chat/message', json=payload)).raise_for_status().json()
        trace = answer['metadata']['trace_id']
        sid = answer['session_id']
        await db.dispose_engine()
        for _ in range(2):
            response = await reader.get(RUNS + trace)
            assert response.json() == dict(trace_id=trace, session_id=sid, status='ok', stage='complete')
        async with db.session_scope() as sql:
            assert (await sql.scalars(select(Run.trace_id))).all() == [trace]
        kb, member = scope['kb_id'], scope['member_id']
        assert (await owner.delete(f'{LIBS}/{kb}/members/{member}')).status_code == 204
        await hidden(reader, trace)


async def test_real_follow_up_cleared_during_persistence_hides_both_traces(db, monkeypatch):
    from backend.repositories import SessionRepository

    service(monkeypatch)
    async with client(application()) as http:
        uid = await sign_in(http, 'alice')
        payload = {'question': 'private', 'use_retrieval': False}
        answer = (await http.post(BASE + '/chat/message', json=payload)).raise_for_status().json()
        sid = answer['session_id']
        persist = chat_service._persist_run_async

        async def clear_before_commit(**kwargs):
            async with db.session_scope() as sql:
                assert await SessionRepository(sql).clear(sid, owner_id=uid)
            return await persist(**kwargs)

        monkeypatch.setattr(chat_service, '_persist_run_async', clear_before_commit)
        response = await http.post(BASE + '/chat/message', json=dict(payload, session_id=sid))
        assert response.status_code == 404 and 'private answer' not in response.text
        async with db.session_scope() as sql:
            rows = (await sql.execute(select(Run.trace_id, Run.status, Run.session_id).order_by(Run.id))).all()
        assert rows[0].trace_id == answer['metadata']['trace_id']
        assert [(row.status, row.session_id) for row in rows] == [('ok', None), ('error', None)]
        for row in rows:
            await hidden(http, row.trace_id)


async def test_empty_session_key_is_not_a_valid_conversation(db):
    async with client(application()) as http:
        uid = await sign_in(http, 'alice')
        async with db.session_scope() as sql:
            sql.add(Session(id='', owner_id=uid))
        await hidden(http, await record(db, uid, sid='', status='ok'))
        await hidden(http, await record(db, uid, sid='', follow_up=True))


async def test_original_scope_required_for_linked_and_unlinked_runs_after_regrant(db):
    async with accounts() as (owner, reader):
        uid = (await profile(reader))['id']
        scope = await shared_scope(db, owner, reader)
        kb, member = scope['kb_id'], scope['member_id']
        sid = await conversation(db, uid, scope)
        traces = [await record(db, uid, scope=scope, sid=sid, status='ok'),
                  await record(db, uid, scope=scope, error='generation:interrupted', status='error'),
                  await record(db, uid, scope=dict(scope, all_documents=False, versions={}))]
        await hidden(reader, await record(db, uid, status='ok', sid=sid))
        await hidden(reader, await record(db, uid, sid=sid, follow_up=True, scope=dict(scope, all_documents=False)))
        await hidden(reader, await record(db, uid, sid=await conversation(db, uid), status='ok', scope=scope))
        assert await grant(owner, kb, reader, 'editor', member_id=member) == member
        await document(db, kb, 'added-later.pdf')
        for trace in traces:
            assert (await reader.get(RUNS + trace)).status_code == 200
            await hidden(owner, trace)
        assert (await owner.delete(f'{LIBS}/{kb}/members/{member}')).status_code == 204
        for trace in traces:
            await hidden(reader, trace)
        assert await grant(owner, kb, reader, 'editor') != member
        for trace in traces:
            await hidden(reader, trace)


async def test_owner_lookup_checks_each_original_version_even_before_success(db):
    async with client(application()) as http:
        uid = await sign_in(http, 'alice')
        kb = await create(http)
        doc, version = await document(db, kb)
        scope = dict(kb_id=kb, member_id=None, all_documents=False, versions={doc: version})
        trace = await record(db, uid, scope=scope)
        assert (await http.get(RUNS + trace)).status_code == 200
        async with db.session_scope() as sql:
            old = await sql.get(DocumentVersion, version)
            old.active = False
            await sql.flush()
            sql.add(DocumentVersion(id=str(uuid4()), document_id=doc, active=True, chunk_count=1,
                                    collection_name=old.collection_name, source_sha256='1' * 64))
        await hidden(http, trace)


@pytest.mark.parametrize('point,action,expected', [
    ('runs', 'remove', 404), ('runs', 'clear', 404), ('runs', 'logout', 401), ('runs', 'disable', 401),
    ('runs', 'retire', 404), ('sessions', 'remove', 404), ('sessions', 'clear', 404), ('sessions', 'logout', 401),
])
async def test_change_after_run_read_prevents_stale_delivery(db, monkeypatch, point, action, expected):
    async with accounts() as (owner, reader):
        uid = (await profile(reader))['id']
        scope = await shared_scope(db, owner, reader)
        sid = await conversation(db, uid, scope)
        trace = await record(db, uid, status='ok', sid=sid, scope=scope)
        commit = db.AsyncSession.commit
        read = interrupted = False

        def observe(conn, cursor, statement, params, context, many):
            nonlocal read
            if f'FROM {point}' in statement:
                read = True

        async def after_read(sql):
            nonlocal interrupted
            await commit(sql)
            if not read or interrupted:
                return
            interrupted = True
            if action == 'remove':
                kb, member = scope['kb_id'], scope['member_id']
                assert (await owner.delete(f'{LIBS}/{kb}/members/{member}')).status_code == 204
            elif action == 'clear':
                assert (await reader.delete(CLEAR + sid)).status_code == 200
            elif action == 'logout':
                assert (await reader.post(BASE + '/auth/logout')).status_code == 204
            elif action == 'disable':
                await identity.disable_user(uid)
            else:
                async with db.session_scope() as other:
                    await other.execute(update(DocumentVersion).values(active=False))

        engine = db.get_engine().sync_engine
        event.listen(engine, 'before_cursor_execute', observe)
        monkeypatch.setattr(db.AsyncSession, 'commit', after_read)
        try:
            response = await reader.get(RUNS + trace)
        finally:
            event.remove(engine, 'before_cursor_execute', observe)
        assert interrupted and response.status_code == expected, response.text
        assert trace not in response.text and sid not in response.text


async def test_clear_that_already_passed_the_send_guard_blocks_only_its_chat(db, monkeypatch):
    async with client(application()) as http:
        uid = await sign_in(http, 'alice')
        sid = await conversation(db, uid)
        trace = await record(db, uid, sid=sid, status='ok')
        other = await record(db, uid, sid=await conversation(db, uid), status='ok')
        chat = chat_service.get_chat_service()
        clear = chat.clear_session
        results = []

        async def interleave(*args, **kwargs):
            for target in (trace, other):
                results.append((await http.get(RUNS + target)).status_code)
            return await clear(*args, **kwargs)

        monkeypatch.setattr(chat, 'clear_session', interleave)
        assert (await http.delete(CLEAR + sid)).status_code == 200
        assert results == [409, 200]
        await hidden(http, trace)


async def test_clear_and_removal_wait_until_actual_send_finishes(db):
    app = application()
    async with client(app) as owner, client(app) as reader:
        await sign_in(owner, 'alice')
        uid = await sign_in(reader, 'bob')
        scope = await shared_scope(db, owner, reader)
        sid = await conversation(db, uid, scope)
        trace = await record(db, uid, status='ok', sid=sid, scope=scope)
        kb, member = scope['kb_id'], scope['member_id']
        remove = f'{LIBS}/{kb}/members/{member}'
        attempts = []

        async def slow(scope, receive, send):
            async def blocked(message):
                if message.get('body'):
                    attempts.append((await reader.delete(CLEAR + sid)).status_code)
                    attempts.append((await owner.delete(remove)).status_code)
                await send(message)
            await app(scope, receive, blocked)

        async with client(slow) as delayed:
            delayed.cookies.update(reader.cookies)
            assert (await delayed.get(RUNS + trace)).status_code == 200
        assert attempts == [409, 409]
        assert (await reader.delete(CLEAR + sid)).status_code == 200
        assert (await owner.delete(remove)).status_code == 204


async def test_lookup_failure_is_not_a_missing_trace(db, monkeypatch, caplog):
    async with client(application()) as http:
        uid = await sign_in(http, 'alice')
        trace = await record(db, uid)
        original = identity.locked_user

        async def unavailable(sql, token, *, touch=False):
            if not touch:
                raise OSError('private-diagnostic')
            return await original(sql, token, touch=touch)

        monkeypatch.setattr(identity, 'locked_user', unavailable)
        response = await http.get(RUNS + trace)
        assert response.status_code == 503
        assert 'private-diagnostic' not in response.text + caplog.text
