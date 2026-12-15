"""Local ASGI boundary: use real login cookies and the real chat pipeline with a fixed model."""
import json
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import select

from backend.db.models import Message, Run, Session
from backend.services import chat_service as chat, identity

pytestmark = pytest.mark.asyncio
ORIGIN = 'https://brain.test'
BASE = '/api/v1'
SECRET = 'synthetic user password'
QUESTION = {'question': 'private question', 'use_retrieval': False}


def service(monkeypatch):
    class Model:
        def answer_smart_stream(self, *args, **kwargs):
            yield 'private answer'

    for attr in ('LLMClient', 'Embedder', 'get_vectordb', 'Retriever'):
        monkeypatch.setattr(chat, attr, lambda *args: Model())
    monkeypatch.setattr(chat, '_chat_service_instance', chat.ChatService())


def application(origin=ORIGIN):
    from backend.api.access import install_api
    app = FastAPI()
    install_api(app, origin)
    return app


def client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=ORIGIN,
                             headers={'Origin': ORIGIN})


async def sign_in(http, name):
    account = await identity.create_user(name, SECRET)
    login = await http.post(BASE + '/auth/login', json={'username': name, 'password': SECRET})
    assert login.status_code == 200
    return account.id


async def test_access_gate_exists():
    import importlib.util
    assert importlib.util.find_spec('backend.api.access'), 'Identity is not enforced at the service entry'


async def test_mode_requires_positive_confirmation(db):
    async with client(application(None)) as old, client(application()) as private:
        for http, mode in ((private, 'account'), (old, 'local')):
            response = await http.get(BASE + '/auth/mode')
            assert response.json() == {'mode': mode}
            assert response.headers['cache-control'] == 'no-store'
        await sign_in(private, 'alice')
        assert (await old.get(BASE + '/auth/mode')).status_code == 503
        assert (await private.get(BASE + '/auth/mode')).json() == {'mode': 'account'}


async def test_tab_owner_is_only_a_precondition(db, monkeypatch):
    service(monkeypatch)
    async with client(application()) as http:
        uid = await sign_in(http, 'alice')
        stale = {'X-Workspace-User': 'previous-user'}
        assert (await http.post(BASE + '/chat/stream', json=QUESTION, headers=stale)).status_code == 401
        assert (await http.post(BASE + '/auth/logout', headers=stale)).status_code == 409
        assert (await http.get(BASE + '/auth/me')).json()['id'] == uid
        assert (await http.post(BASE + '/auth/logout', headers={'X-Workspace-User': uid})).status_code == 204
        async with db.session_scope() as sql:
            assert await sql.scalar(select(Run.id)) is None


async def test_passive_me_does_not_extend_idle_time(db, monkeypatch):
    from datetime import timedelta
    async with client(application()) as http:
        await sign_in(http, 'alice')
        start = identity.utcnow()
        monkeypatch.setattr(identity, 'utcnow', lambda: start + timedelta(minutes=28))
        check = await http.get(BASE + '/auth/me')
        assert check.status_code == 200
        assert 0 < int(check.headers['x-session-remaining-ms']) <= 120000
        monkeypatch.setattr(identity, 'utcnow', lambda: start + timedelta(minutes=31))
        assert (await http.get(BASE + '/auth/me')).status_code == 401


async def test_no_users_mode_cannot_reopen_user_data(db):
    async with client(application(None)) as old:
        assert (await old.get(BASE + '/config/thresholds')).status_code == 200
        await identity.create_user('alice', SECRET)
        for path in ('/chat/history/prior', '/documents', '/stats', '/config/thresholds'):
            assert (await old.get(BASE + path)).status_code == 503


async def test_unavailable_database_is_not_anonymous_access(db, monkeypatch):
    monkeypatch.setattr(identity, 'has_accounts', AsyncMock(side_effect=RuntimeError('sensitive')))
    async with client(application(None)) as http:
        r = await http.get(BASE + '/config/thresholds')
        assert r.status_code == 503 and 'sensitive' not in r.text


async def test_no_library_or_legacy_access_in_identity_mode(db):
    async with db.session_scope() as s:
        s.add(Session(id='old'))
    async with client(application()) as http:
        assert (await http.post(BASE + '/chat/message', json={})).status_code == 401
        await sign_in(http, 'alice')
        assert (await http.get(BASE + '/chat/history/old')).status_code == 404
        assert (await http.delete(BASE + '/chat/session/old')).status_code == 404
        for path in ('/documents', '/documents/x/chunks', '/documents/tasks/x', '/stats'):
            assert (await http.get(BASE + path)).status_code == 403
        for path in ('/documents/upload','/documents/upload/async','/documents/upload/stream'):
            assert (await http.post(BASE + path, content=b'bad')).status_code == 403
        for suffix in ('/message','/stream'):
            for extra in ({}, {'session_id':'old','use_retrieval':False}):
                r = await http.post(BASE + '/chat' + suffix, json={'question':'hello', **extra})
                assert r.status_code == (404 if extra else 403)
        r = await http.post(BASE + '/chat/message', json=QUESTION, headers={'origin': 'https://other.test'})
        assert r.status_code == 403
    async with db.session_scope() as s:
        assert await s.get(Session, 'old')


async def test_two_identities_history_http_post_stream_and_clear(db, monkeypatch):
    service(monkeypatch)
    app = application()
    async with client(app) as alice, client(app) as bob:
        aid = await sign_in(alice, 'alice')
        await sign_in(bob, 'bob')
        answer = await alice.post(BASE + '/chat/message', json=QUESTION)
        assert answer.status_code == 200, answer.text
        assert answer.headers['cache-control'] == 'no-store'
        sid = answer.json()['session_id']
        payload = {**QUESTION, 'session_id':sid}
        for method, path, kwargs in [
            ('POST', '/chat/message', {'json':payload}),
            ('POST', '/chat/stream', {'json':payload}),
            ('GET', '/chat/stream-get', {'params':payload}),
            ('GET', '/chat/history/' + sid, {}),
            ('DELETE', '/chat/session/' + sid, {}),
        ]:
            r = await bob.request(method, BASE + path, **kwargs)
            assert r.status_code == (405 if path == '/chat/stream-get' else 404) and 'private' not in r.text
        assert (await alice.get(BASE + '/chat/stream-get', params=payload)).status_code == 405
        r = await alice.post(BASE + '/chat/stream', json=payload)
        assert r.status_code == 200
        frames = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith('data: ')]
        assert frames[-1]['type'] == 'done'
        await db.dispose_engine()
        service(monkeypatch)
        history = await alice.get(BASE + '/chat/history/' + sid)
        assert len(history.json()['history']) == 4
        assert (await bob.get(BASE + '/chat/history/' + sid)).status_code == 404
        assert (await alice.delete(BASE + '/chat/session/' + sid)).status_code == 200
        assert (await alice.post(BASE + '/auth/logout')).status_code == 204
        assert (await alice.get(BASE + '/chat/history/' + sid)).status_code == 401
        async with db.session_scope() as s:
            assert await s.get(Session, sid) is None
            rows = (await s.execute(select(Run.owner_id, Run.session_id))).all()
            assert rows == [(aid, None)] * 2


@pytest.mark.parametrize('action', ['logout', 'expire', 'outage'])
@pytest.mark.parametrize('operation', ['clear', 'persist'])
async def test_private_writes_recheck_inside_transaction(db, monkeypatch, operation, action):
    service(monkeypatch)
    async with client(application()) as http:
        owner = await sign_in(http, 'alice')
        async with db.session_scope() as sql:
            sql.add(Session(id='prior', owner_id=owner))
        target = chat.get_chat_service() if operation == 'clear' else chat
        method = 'clear_session' if operation == 'clear' else '_persist_run_async'
        write = getattr(target, method)

        async def interrupt(*args, **kwargs):
            if action == 'logout':
                await identity.logout(http.cookies['__Host-dbb'])
            elif action == 'expire':
                from datetime import timedelta
                future = identity.utcnow() + timedelta(hours=9)
                monkeypatch.setattr(identity, 'utcnow', lambda: future)
            else:
                def broken_clock():
                    raise RuntimeError('sensitive detail')
                monkeypatch.setattr(identity, 'utcnow', broken_clock)
            return await write(*args, **kwargs)

        monkeypatch.setattr(target, method, interrupt)
        if operation == 'clear':
            result = await http.delete(BASE + '/chat/session/prior')
        else:
            result = await http.post(BASE + '/chat/message', json={**QUESTION, 'session_id': 'prior'})
        async with db.session_scope() as sql:
            assert await sql.get(Session, 'prior') is not None
            attempts = (await sql.execute(select(Run.status, Run.session_id))).all()
            assert attempts == ([] if operation == 'clear' else [('error', 'prior')])
            assert await sql.scalar(select(Message.id)) is None
        assert result.status_code == (503 if action == 'outage' else 401)
        assert 'sensitive detail' not in result.text


async def test_pending_follow_up_cannot_recreate_a_cleared_chat(db, monkeypatch):
    service(monkeypatch)
    async with client(application()) as alice:
        await sign_in(alice, 'alice')
        sid = (await alice.post(BASE + '/chat/message', json=QUESTION)).json()['session_id']
        persist = chat._persist_run_async

        async def after_clear(**kwargs):
            from backend.repositories import SessionRepository
            async with db.session_scope() as other:
                assert await SessionRepository(other).clear(sid, owner_id=kwargs['owner_id'])
            return await persist(**kwargs)

        monkeypatch.setattr(chat, '_persist_run_async', after_clear)
        result = await alice.post(BASE + '/chat/message', json={**QUESTION, 'session_id': sid})
        async with db.session_scope() as sql:
            assert await sql.get(Session, sid) is None
            assert (await sql.execute(select(Run.status, Run.session_id).order_by(Run.id))).all() == [
                ('ok', None), ('error', None)]
        assert result.status_code == 404 and 'private answer' not in result.text
        assert (await alice.get(BASE + '/auth/me')).status_code == 200


async def test_private_context_is_not_in_conversation_logs(db, monkeypatch):
    from unittest.mock import Mock
    from rag import conversation
    service(monkeypatch)
    log = Mock()
    monkeypatch.setattr(conversation, 'logger', log)
    async with client(application()) as http:
        await sign_in(http, 'alice')
        first = await http.post(BASE + '/chat/message', json=QUESTION)
        assert first.status_code == 200
        monkeypatch.setattr(conversation.ConversationManager, 'extract_entities', lambda self: ['synthetic-name'])
        follow_up = {**QUESTION, 'session_id': first.json()['session_id'], 'question': '它还有哪些私人细节'}
        second = await http.post(BASE + '/chat/message', json=follow_up)
        assert second.json()['resolved_question'] == 'synthetic-name还有哪些私人细节'
        assert log.mock_calls
        for private in ('private answer', 'private question', 'synthetic-name', '私人细节'):
            assert private not in str(log.mock_calls)


@pytest.mark.parametrize('endpoint', ['message', 'stream'])
@pytest.mark.parametrize('outage', [False, True])
async def test_final_response_rechecks_after_generator_cleanup(db, monkeypatch, endpoint, outage):
    service(monkeypatch)
    async with client(application()) as http:
        await sign_in(http, 'alice')
        instance = chat.get_chat_service()
        answer = instance.answer_stream

        async def interrupted(**kwargs):
            async for event in answer(**kwargs):
                yield event
            if outage:
                monkeypatch.setattr(identity, 'current_user', AsyncMock(side_effect=RuntimeError('secret')))
            else:
                await identity.logout(http.cookies['__Host-dbb'])

        monkeypatch.setattr(instance, 'answer_stream', interrupted)
        result = await http.post(BASE + '/chat/' + endpoint, json=QUESTION)
        if endpoint == 'message':
            assert result.status_code == (503 if outage else 401)
            assert 'private answer' not in result.text
        else:
            frames = [json.loads(line[6:]) for line in result.text.splitlines() if line.startswith('data: ')]
            assert [e['type'] for e in frames if e['type'] in ('done', 'error')] == ['error']
            assert frames[-1]['data']['code'] == ('identity_unavailable' if outage else 'access_revoked')
        assert 'secret' not in result.text
        # This interruption came after commit. The owner must still be able to recover the answer.
        async with db.session_scope() as sql:
            assert (await sql.scalars(select(Run.status))).one() == 'ok'


async def test_private_questions_never_use_get_transport(db, monkeypatch):
    service(monkeypatch)
    private = application()
    assert BASE + '/chat/stream-get' not in private.openapi()['paths']
    assert BASE + '/chat/stream-get' in application(None).openapi()['paths']
    async with client(private) as http:
        await sign_in(http, 'alice')
        result = await http.get(BASE + '/chat/stream-get', params=QUESTION)
        assert result.status_code == 405
        assert 'private' not in result.text
        async with db.session_scope() as sql:
            assert await sql.scalar(select(Run.id)) is None


@pytest.mark.parametrize('endpoint', ['message', 'stream'])
async def test_after_commit_clear_prevents_late_success(db, monkeypatch, endpoint):
    service(monkeypatch)
    async with client(application()) as http:
        owner = await sign_in(http, 'alice')
        instance = chat.get_chat_service()
        answer = instance.answer_stream
        cleared = []

        async def clear_at_eof(**kwargs):
            async for event in answer(**kwargs):
                yield event
            deletion = await http.delete(BASE + '/chat/session/' + kwargs['session_id'])
            cleared.append(deletion.status_code)

        monkeypatch.setattr(instance, 'answer_stream', clear_at_eof)
        result = await http.post(BASE + '/chat/' + endpoint, json=QUESTION)
        assert cleared == [200]
        async with db.session_scope() as sql:
            assert (await sql.execute(select(Run.owner_id, Run.session_id))).one() == (owner, None)
        if endpoint == 'message':
            assert result.status_code == 404 and 'private answer' not in result.text
        else:
            events = [json.loads(line[6:]) for line in result.text.splitlines() if line.startswith('data: ')]
            assert [e['type'] for e in events if e['type'] in ('done', 'error')] == ['error']
            assert events[-1]['data']['code'] == 'conversation_unavailable'


async def test_clear_before_follow_up_skips_model_and_body(db, monkeypatch):
    service(monkeypatch)
    async with client(application()) as http:
        await sign_in(http, 'alice')
        sid = (await http.post(BASE + '/chat/message', json=QUESTION)).json()['session_id']
        instance = chat.get_chat_service()
        answer = instance.answer_stream
        from unittest.mock import Mock
        generate = Mock(return_value=['late text'])
        monkeypatch.setattr(instance.llm, 'answer_smart_stream', generate)

        async def cleared(**kwargs):
            deletion = await http.delete(BASE + '/chat/session/' + sid)
            assert deletion.status_code == 200
            async for event in answer(**kwargs):
                yield event

        monkeypatch.setattr(instance, 'answer_stream', cleared)
        result = await http.post(BASE + '/chat/stream', json={**QUESTION, 'session_id': sid})
        assert 'conversation_unavailable' in result.text and 'answer_chunk' not in result.text
        generate.assert_not_called()


@pytest.mark.parametrize('origin', [ORIGIN, None])
async def test_model_permission_error_is_not_a_logout(db, monkeypatch, origin):
    service(monkeypatch)
    async with client(application(origin)) as http:
        if origin:
            await sign_in(http, 'alice')

        def broken(*args, **kwargs):
            raise PermissionError('private path')

        monkeypatch.setattr(chat.get_chat_service().llm, 'answer_smart_stream', broken)
        result = await http.post(BASE + '/chat/message', json=QUESTION)
        assert result.status_code == 502 and result.json()['detail']['code'] == 'generation'
        assert 'private path' not in result.text
        if origin:
            assert (await http.get(BASE + '/auth/me')).status_code == 200


async def test_history_and_clear_do_not_need_a_working_model(db, monkeypatch):
    service(monkeypatch)
    async with client(application()) as http:
        await sign_in(http, 'alice')
        sid = (await http.post(BASE + '/chat/message', json=QUESTION)).json()['session_id']
        monkeypatch.setattr(chat, '_chat_service_instance', None)
        from unittest.mock import Mock
        constructor = Mock(side_effect=ValueError('configuration'))
        monkeypatch.setattr(chat, 'LLMClient', constructor)
        history = await http.get(BASE + '/chat/history/' + sid)
        clear = await http.delete(BASE + '/chat/session/' + sid)
        assert (history.status_code, clear.status_code) == (200, 200)
        constructor.assert_not_called()


async def test_clear_while_final_login_is_being_checked(db, monkeypatch):
    service(monkeypatch)
    async with client(application()) as http:
        await sign_in(http, 'alice')
        instance = chat.get_chat_service()
        answer = instance.answer_stream
        lookup = identity.current_user
        cleared = []

        async def interleave(**kwargs):
            async for event in answer(**kwargs):
                yield event

            async def before_final_check(*args, **options):
                monkeypatch.setattr(identity, 'current_user', lookup)
                result = await http.delete(BASE + '/chat/session/' + kwargs['session_id'])
                cleared.append(result.status_code)
                return await lookup(*args, **options)

            monkeypatch.setattr(identity, 'current_user', before_final_check)

        monkeypatch.setattr(instance, 'answer_stream', interleave)
        result = await http.post(BASE + '/chat/message', json=QUESTION)
        assert cleared == [200]
        assert result.status_code == 404 and 'private answer' not in result.text


@pytest.mark.parametrize('endpoint', ['message', 'stream'])
@pytest.mark.parametrize('operation', ['clear', 'logout'])
async def test_interruption_after_final_select_does_not_publish_success(db, monkeypatch, endpoint, operation):
    service(monkeypatch)
    async with client(application()) as http:
        await sign_in(http, 'alice')
        original = identity.current_user
        status = []

        async def after_lookup(*args, **kwargs):
            result = await original(*args, **kwargs)
            if kwargs.get('answer'):
                sid, _ = kwargs['answer']
                if operation == 'clear':
                    interruption = await http.delete(BASE + '/chat/session/' + sid)
                else:
                    interruption = await http.post(BASE + '/auth/logout')
                status.append(interruption.status_code)
            return result

        monkeypatch.setattr(identity, 'current_user', after_lookup)
        response = await http.post(BASE + '/chat/' + endpoint, json=QUESTION)
        assert status == [200 if operation == 'clear' else 204]
        if endpoint == 'message':
            assert response.status_code == (404 if operation == 'clear' else 401)
            assert 'private answer' not in response.text
        else:
            frames = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
            assert [e['type'] for e in frames if e['type'] in ('done', 'error')] == ['error']
            expected = 'conversation_unavailable' if operation == 'clear' else 'access_revoked'
            assert frames[-1]['data']['code'] == expected


@pytest.mark.parametrize('endpoint', ['message', 'stream'])
async def test_disconnect_during_delivery_releases_clear_guard(db, monkeypatch, endpoint):
    import asyncio
    service(monkeypatch)
    app = application()
    attempts = []
    async with client(app) as http:
        await sign_in(http, 'alice')
        sid = (await http.post(BASE + '/chat/message', json=QUESTION)).json()['session_id']

        async def disconnected(scope, receive, send):
            async def interrupted(message):
                body = message.get('body', b'')
                if body and (endpoint == 'message' or b'"done"' in body):
                    attempts.append((await http.delete(BASE + '/chat/session/' + sid)).status_code)
                    raise asyncio.CancelledError
                await send(message)
            await app(scope, receive, interrupted)

        async with client(disconnected) as other:
            other.cookies.update(http.cookies)
            try:
                await other.post(BASE + '/chat/' + endpoint, json={**QUESTION, 'session_id': sid})
            except (asyncio.CancelledError, AssertionError):
                # The ASGI transport may observe a cancelled task or an incomplete body.
                pass
        assert attempts == [409]
        assert (await http.delete(BASE + '/chat/session/' + sid)).status_code == 200
