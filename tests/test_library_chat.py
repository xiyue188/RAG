"""One fixed set of versions across HTTP, streaming and saved history, with live grants."""
import asyncio
import json
from contextlib import asynccontextmanager

import pytest
from sqlalchemy import select, update

from backend.db.models import DocumentVersion, Message, Run, RunStep, Session
from backend.services import chat_service as chat
from library_support import LIBS, accounts, create, document, grant
from test_identity_access import BASE, application, client, sign_in

pytestmark = pytest.mark.asyncio
CHAT = BASE + '/chat/'


def events(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]


@pytest.fixture
def pipeline(monkeypatch):
    seen = []

    class Model:
        def answer_smart_stream(self, question, results, **kwargs):
            assert results == []
            yield '通用回答'

        def answer_with_citations_stream(self, question, results, context):
            yield '已核对[doc_1]'

    class Scoped:
        def __init__(self, selection):
            self.selection = selection

        def retrieve_advanced(self, query, **options):
            return {'results': [{'id': f'{vid}_chunk_0', 'relevance':1.0, 'document': '内容' + vid,
                                 'metadata': {'file':'手记.pdf', 'version_id':vid}}
                                for vid in self.selection], 'expanded_queries': [query, '变体'],
                    'stats': {'rerank_candidates': 1}}

    async def snapshot(original, *, versions, check):
        assert callable(check)
        seen.append(versions)
        return Scoped(versions)

    monkeypatch.setattr(chat, 'retrieval_snapshot', snapshot)
    monkeypatch.setattr(chat, 'LLMClient', Model)
    monkeypatch.setattr(chat.ChatService, 'retriever', object())
    monkeypatch.setattr(chat, '_chat_service_instance', chat.ChatService())
    return seen


@pytest.mark.parametrize('selection', ['personal', 'all', 'subset', 'empty'])
async def test_history_scope_round_trips_into_stream_follow_up(db, pipeline, selection):
    async with accounts() as (alice, bob):
        kb = await create(alice)
        member = await grant(alice, kb, bob)
        doc, version = await document(db, kb)
        other, appendix = await document(db, kb, '附录.pdf')
        scope, versions = {
            'personal': (None, None),
            'all': ({'kb_id': kb}, {doc: version, other: appendix}),
            'subset': ({'kb_id': kb, 'document_ids': [doc]}, {doc: version}),
            'empty': ({'kb_id': kb, 'document_ids': []}, {}),
        }[selection]
        expected_searches = [dict.fromkeys(versions.values(), 1)] if versions else []
        first = await bob.post(CHAT + 'message', json={
            'question': '核对资料', 'use_retrieval': scope is not None, **(scope or {}),
        })
        assert first.status_code == 200, first.text
        sid = first.json()['session_id']
        path = CHAT + 'history/' + sid
        default = (await bob.get(path)).json()
        assert set(default) == {'session_id', 'history'}
        assert (await bob.get(path + '?include_scope=false')).json() == default
        restored = await bob.get(path + '?include_scope=true')
        assert restored.status_code == 200, restored.text
        assert restored.json() == {
            **default, 'scope': scope, 'scope_versions': versions,
            'scope_member_id': member if scope is not None else None,
        }
        assert pipeline == expected_searches

        saved = restored.json()['scope']
        follow_up = await bob.post(CHAT + 'stream', json={
            'session_id': sid, 'question': '继续核对', 'use_retrieval': saved is not None, **(saved or {}),
        })
        assert follow_up.status_code == 200, follow_up.text
        assert events(follow_up)[-1]['type'] == 'done'
        assert pipeline == expected_searches * 2
        assert len((await bob.get(path)).json()['history']) == 4


@pytest.mark.parametrize('initially_empty', [True, False])
async def test_history_scope_does_not_expand_all_documents_on_follow_up(db, pipeline, initially_empty):
    async with accounts() as (owner, _):
        kb = await create(owner)
        original = {}
        if not initially_empty:
            doc, version = await document(db, kb)
            original[doc] = version
        first = await owner.post(CHAT + 'message', json={'question': '资料', 'kb_id': kb})
        sid = first.json()['session_id']
        await document(db, kb, '新增.pdf')
        history = await owner.get(CHAT + 'history/' + sid + '?include_scope=true')
        assert history.status_code == 200, history.text
        assert history.json()['scope'] == {'kb_id': kb}
        assert history.json()['scope_versions'] == original
        assert history.json()['scope_member_id'] is None
        reply = await owner.post(CHAT + 'message', json={
            'session_id': sid, 'question': '继续', **history.json()['scope'],
        })
        assert reply.status_code == 409 and reply.json()['detail'] == 'new_conversation_required'
        assert pipeline == ([] if initially_empty else [{version: 1}])


async def test_history_scope_rechecks_versions_after_loading_messages(db, pipeline, monkeypatch):
    async with accounts() as (owner, _):
        kb = await create(owner)
        _, version = await document(db, kb)
        first = await owner.post(CHAT + 'message', json={'question': '资料', 'kb_id': kb})
        sid = first.json()['session_id']
        service = chat.get_chat_service()
        load = service.get_session_history

        async def retire_after_read(*args, **kwargs):
            messages = await load(*args, **kwargs)
            async with db.session_scope() as sql:
                await sql.execute(update(DocumentVersion).where(DocumentVersion.id == version).values(active=False))
            return messages

        monkeypatch.setattr(service, 'get_session_history', retire_after_read)
        denied = await owner.get(CHAT + 'history/' + sid + '?include_scope=true')
        assert denied.status_code == 404 and denied.json() == {'detail': 'conversation_unavailable'}


async def test_history_scope_is_account_only(db, pipeline):
    async with client(application(None)) as local:
        response = await local.get(CHAT + 'history/local-session?include_scope=true')
        assert response.status_code == 200, response.text
        assert response.json() == {'session_id': 'local-session', 'history': []}


async def test_document_selection_and_saved_scope(db, pipeline):
    async with accounts() as (alice, bob):
        first, second = await create(alice), await create(alice, '另一个库')
        doc, version = await document(db, first)
        _, appendix = await document(db, first, '附录.pdf')
        other, _ = await document(db, second)
        await grant(alice, first, bob)
        await grant(alice, second, bob)
        payload = {'kb_id': first, 'question':'核对资料'}
        for values, expected in (([doc, other],404), ([other],404), ([doc,doc],422), (None,422)):
            r = await bob.post(CHAT + 'message', json={**payload, 'document_ids':values})
            assert r.status_code == expected and '手记.pdf' not in r.text
        assert pipeline == []
        one = {**payload, 'document_ids':[doc]}
        r = await bob.post(CHAT + 'message', json=one)
        assert r.status_code == 200, r.text
        assert pipeline == [{version:1}]
        assert r.json()['citations'][0]['chunk_id'] == version + '_chunk_0'
        sid = r.json()['session_id']
        async with db.session_scope() as sql:
            scope = (await sql.get(Session, sid)).meta['library_scope']
            assert scope['versions'] == {doc:version} and scope['kb_id'] == first
            assert (await sql.scalar(select(RunStep).where(RunStep.node == 'library_scope'))).state_snapshot == scope
        for changed in (payload, {**payload, 'document_ids':[]}, {'question':'通用','use_retrieval':False}):
            r = await bob.post(CHAT + 'stream', json={**changed,'session_id':sid})
            assert r.status_code == 409
        r = await bob.post(CHAT + 'stream', json=payload)
        assert events(r)[-1]['type'] == 'done' and pipeline[-1] == {version:1, appendix:1}
        r = await bob.post(CHAT + 'message', json={**payload, 'document_ids':[]})
        assert r.json()['metadata']['source'] == 'general' and not r.json()['citations']
        assert len(pipeline) == 2
        assert (await alice.get(CHAT + 'history/' + sid)).status_code == 404
        path = CHAT + 'history/' + sid + '?include_scope=true'
        denied = await alice.get(path)
        assert denied.status_code == 404 and denied.json() == {'detail': 'conversation_unavailable'}
        async with db.session_scope() as sql:
            await sql.execute(update(DocumentVersion).where(DocumentVersion.id == version).values(active=False))
        assert (await bob.get(CHAT + 'history/' + sid)).status_code == 404
        expired = await bob.get(path)
        assert expired.status_code == 404 and expired.json() == {'detail': 'conversation_unavailable'}


async def test_incomplete_scope_inputs_do_not_expand_to_whole_library(db, pipeline):
    async with accounts() as (owner, _):
        kb = await create(owner)
        await document(db, kb)
        for extra in ({'document_id':[]}, {'documentIds':[]}, {'document_ids':[], 'use_retrieval':False}):
            r = await owner.post(CHAT + 'message', json={'kb_id':kb, 'question':'指定资料', **extra})
            assert r.status_code == 422, r.text
        assert pipeline == []


async def test_revocation_remains_effective_after_restart_and_rejoining(db, pipeline, monkeypatch):
    async with accounts() as (alice, bob):
        kb = await create(alice)
        member = await grant(alice, kb, bob)
        await document(db, kb)
        payload = {'kb_id':kb, 'question':'问答'}
        r = await bob.post(CHAT + 'message', json=payload)
        assert r.status_code == 200, r.text
        sid = r.json()['session_id']
        await grant(alice, kb, bob, 'editor', member_id=member)
        payload['session_id'] = sid
        assert (await bob.post(CHAT + 'message', json=payload)).status_code == 200
        await db.dispose_engine()
        monkeypatch.setattr(chat, '_chat_service_instance', chat.ChatService())
        history = CHAT + 'history/' + sid
        assert len((await bob.get(history)).json()['history']) == 4
        assert (await alice.delete(f'{LIBS}/{kb}/members/{member}')).status_code == 204
        from backend.services import libraries
        owner_id = (await bob.get(BASE + '/auth/me')).json()['id']
        with pytest.raises(libraries.Unavailable):
            await chat.get_chat_service().get_session_history(sid, owner_id=owner_id)
        for rejoin in (False, True):
            if rejoin:
                await grant(alice, kb, bob)
            assert (await bob.get(history)).status_code == 404
            denied = await bob.get(history + '?include_scope=true')
            assert denied.status_code == 404 and denied.json() == {'detail': 'conversation_unavailable'}
            for path in ('message', 'stream'):
                r = await bob.post(CHAT + path, json=payload)
                assert r.status_code == 404 and '已核对' not in r.text
        assert len(pipeline) == 2


@pytest.mark.parametrize('path', ['message', 'stream'])
async def test_grant_lost_before_final_delivery(db, pipeline, monkeypatch, path):
    async with accounts() as (alice, bob):
        kb = await create(alice)
        member = await grant(alice, kb, bob)
        await document(db, kb)
        service = chat.get_chat_service()
        original = service.answer_stream

        async def revoke_after_save(**kwargs):
            async for event in original(**kwargs):
                yield event
            assert (await alice.delete(f'{LIBS}/{kb}/members/{member}')).status_code == 204
        monkeypatch.setattr(service, 'answer_stream', revoke_after_save)
        r = await bob.post(CHAT + path, json={'kb_id':kb, 'question':'问题'})
        if path == 'message':
            assert r.status_code == 404 and '已核对' not in r.text
        else:
            assert [e['type'] for e in events(r) if e['type'] in ('error','done')] == ['error']
            assert events(r)[-1]['data']['code'] == 'library_access_revoked'
        async with db.session_scope() as sql:
            sid = (await sql.scalars(select(Session.id))).one()
        assert (await bob.get(CHAT + 'history/' + sid)).status_code == 404


@pytest.mark.parametrize('point', ['retrieval','persist'])
async def test_revoke_while_generating(db, pipeline, monkeypatch, point):
    async with accounts() as (alice, bob):
        kb = await create(alice)
        member = await grant(alice, kb, bob)
        await document(db, kb)
        method = 'retrieval_snapshot' if point == 'retrieval' else '_persist_run_async'
        original = getattr(chat, method)

        async def revoke(*args, **kwargs):
            assert (await alice.delete(f'{LIBS}/{kb}/members/{member}')).status_code == 204
            return await original(*args, **kwargs)
        monkeypatch.setattr(chat, method, revoke)
        r = await bob.post(CHAT + 'stream', json={'kb_id':kb, 'question':'问题'})
        assert r.status_code == 200, r.text
        frames = events(r)
        assert frames[-1]['data']['code'] == 'library_access_revoked'
        assert not any(e['type'] == 'done' for e in frames)
        if point == 'retrieval':
            assert '手记.pdf' not in r.text and '已核对' not in r.text
        async with db.session_scope() as sql:
            assert (await sql.execute(select(Run.status, Run.session_id))).one() == ('error', None)
            assert await sql.scalar(select(Message.id)) is None


@pytest.mark.parametrize('path', ['message', 'stream', 'history'])
async def test_removal_at_last_lookup_suppresses_delivery(db, pipeline, monkeypatch, path):
    from backend.api import access
    async with accounts() as (alice, bob):
        kb = await create(alice)
        member = await grant(alice, kb, bob)
        await document(db, kb)
        payload = {'kb_id': kb, 'question': '旧记录'}
        sid = (await bob.post(CHAT + 'message', json=payload)).json()['session_id']
        lookup = access.identity.current_user
        statuses = []

        async def remove():
            statuses.append((await alice.delete(f'{LIBS}/{kb}/members/{member}')).status_code)

        @asynccontextmanager
        async def last_read():
            async with db.session_scope() as sql:
                yield sql
            await remove()

        async def on_lookup(*args, **kwargs):
            actor = await lookup(*args, **kwargs)
            if path == 'history' and kwargs.get('touch') is False:
                await remove()
            elif kwargs.get('answer'):
                monkeypatch.setattr(access, 'session_scope', last_read)
            return actor

        monkeypatch.setattr(access.identity, 'current_user', on_lookup)
        if path == 'history':
            response = await bob.get(CHAT + 'history/' + sid)
        else:
            response = await bob.post(CHAT + path, json=payload)
        assert statuses == [204]
        if path == 'stream':
            assert events(response)[-1]['data'].get('code') == 'library_access_revoked'
            assert not any(e['type'] == 'done' for e in events(response))
        else:
            assert response.status_code == 404 and '已核对' not in response.text


@pytest.mark.parametrize('path', ['message', 'stream', 'history', 'documents', 'libraries'])
async def test_removal_during_send_can_retry_after_disconnect(db, pipeline, path):
    app = application()
    statuses = []
    async with client(app) as alice, client(app) as bob:
        await sign_in(alice, 'alice')
        await sign_in(bob, 'bob')
        kb = await create(alice)
        member = await grant(alice, kb, bob)
        await document(db, kb)
        payload = {'kb_id': kb, 'question': '旧记录'}
        sid = (await bob.post(CHAT + 'message', json=payload)).json()['session_id']
        deletion = f'{LIBS}/{kb}/members/{member}'

        async def disconnect(scope, receive, send):
            async def interrupt(message):
                body = message.get('body', b'')
                if body and (path != 'stream' or b'"done"' in body):
                    statuses.append((await alice.delete(deletion)).status_code)
                    raise asyncio.CancelledError
                await send(message)
            await app(scope, receive, interrupt)

        async with client(disconnect) as other:
            other.cookies.update(bob.cookies)
            routes = {'history': CHAT + 'history/' + sid, 'documents': f'{LIBS}/{kb}/documents', 'libraries': LIBS}
            try:
                if path in routes:
                    await other.get(routes[path])
                else:
                    await other.post(CHAT + path, json=payload)
            except (asyncio.CancelledError, AssertionError):
                pass  # ASGI transport can observe cancellation or an incomplete body.
        assert statuses == [409]
        assert (await alice.delete(deletion)).status_code == 204


@pytest.mark.parametrize('point', ['resolved', 'multi_query_done', 'rerank_start'])
async def test_stop_before_next_progress_event(db, pipeline, monkeypatch, point):
    async with accounts() as (alice, bob):
        kb = await create(alice)
        member = await grant(alice, kb, bob)
        await document(db, kb)
        data = {'kb_id': kb, 'question': '海岸笔记', 'enable_hybrid': False, 'enable_rerank': True}
        sid = (await bob.post(CHAT + 'message', json=data)).json()['session_id']
        service = chat.get_chat_service()
        original = service.answer_stream

        async def revoke(**kwargs):
            async for event in original(**kwargs):
                yield event
                if event['type'] == point:
                    assert (await alice.delete(f'{LIBS}/{kb}/members/{member}')).status_code == 204

        monkeypatch.setattr(service, 'answer_stream', revoke)
        r = await bob.post(CHAT + 'stream', json={**data, 'session_id': sid, 'question': '继续'})
        frames = events(r)
        kinds = [e['type'] for e in frames]
        assert kinds[kinds.index(point) + 1:] == ['error']
        assert frames[-1]['data']['code'] == 'library_access_revoked'


async def test_model_retry_requires_current_grant(db, pipeline):
    from rag.llm import LLMClient
    loop = asyncio.get_running_loop()
    async with accounts() as (alice, bob):
        kb = await create(alice)
        member = await grant(alice, kb, bob)
        await document(db, kb)
        calls = []

        def first_attempt(*args):
            calls.append(1)
            if len(calls) == 1:
                remove = alice.delete(f'{LIBS}/{kb}/members/{member}')
                assert asyncio.run_coroutine_threadsafe(remove, loop).result(10).status_code == 204
                raise TimeoutError
            yield '意外重试'

        model = LLMClient.__new__(LLMClient)
        model.provider = 'openai'
        model.client = object()
        model._RETRY_DELAY = 0
        model._stream_openai = first_attempt
        chat.get_chat_service().llm = model
        r = await bob.post(CHAT + 'stream', json={'kb_id': kb, 'question': '问题'})
        assert calls == [1]
        assert events(r)[-1]['data'].get('code') == 'library_access_revoked'
        async with db.session_scope() as sql:
            assert (await sql.execute(select(Run.status, Run.session_id))).one() == ('error', None)
            assert await sql.scalar(select(Message.id)) is None


async def test_direct_follow_up_requires_the_original_selection(db, pipeline):
    async with accounts() as (owner, _):
        kb = await create(owner)
        await document(db, kb)
        uid = (await owner.get(BASE + '/auth/me')).json()['id']
        sid = (await owner.post(CHAT + 'message', json={'kb_id': kb, 'question': '资料'})).json()['session_id']

        async def signed_in(transaction=None):
            return True

        service = chat.get_chat_service()
        frames = [e async for e in service.answer_stream(sid, '继续', use_retrieval=False,
                                                          owner_id=uid, still_authorized=signed_in)]
        assert [e['type'] for e in frames] == ['error']
        assert frames[0]['data']['code'] == 'conversation_unavailable'


async def test_remove_before_clear_transaction_preserves_chat(db, pipeline, monkeypatch):
    async with accounts() as (alice, bob):
        kb = await create(alice)
        member = await grant(alice, kb, bob)
        reply = await bob.post(CHAT + 'message', json={'kb_id': kb, 'question': '记录'})
        sid = reply.json()['session_id']
        instance = chat.get_chat_service()
        clear = instance.clear_session

        async def revoke(*args, **kwargs):
            assert (await alice.delete(f'{LIBS}/{kb}/members/{member}')).status_code == 204
            return await clear(*args, **kwargs)

        monkeypatch.setattr(instance, 'clear_session', revoke)
        response = await bob.delete(CHAT + 'session/' + sid)
        assert response.status_code == 404 and response.json()['detail'] == 'conversation_unavailable'
        async with db.session_scope() as sql:
            assert await sql.get(Session, sid) is not None


async def test_failed_removal_rechecks_authoritative_grant(db, pipeline, monkeypatch):
    from backend.services import libraries
    async with accounts() as (alice, bob):
        kb = await create(alice)
        member = await grant(alice, kb, bob)
        await document(db, kb)
        instance = chat.get_chat_service()
        original = instance.answer_stream
        operation = libraries.operation
        attempts = []

        @asynccontextmanager
        async def fail_commit(*args):
            async with operation(*args) as sql:
                yield sql
                await sql.flush()
                raise OSError('commit interrupted')

        async def interrupt(**kwargs):
            async for event in original(**kwargs):
                yield event
                if event['type'] == 'generation_start':
                    with monkeypatch.context() as patch:
                        patch.setattr(libraries, 'operation', fail_commit)
                        attempts.append((await alice.delete(f'{LIBS}/{kb}/members/{member}')).status_code)

        monkeypatch.setattr(instance, 'answer_stream', interrupt)
        response = await bob.post(CHAT + 'message', json={'kb_id': kb, 'question': '继续'})
        assert attempts == [503]
        assert (await bob.get(f'{LIBS}/{kb}/documents')).status_code == 200
        assert response.status_code == 200, response.text
        assert response.json()['answer'] == '已核对[1]'


async def test_cancel_while_provider_waits_blocks_late_retry(db, pipeline):
    from threading import Event
    from rag.llm import LLMClient
    async with accounts() as (owner, _):
        kb = await create(owner)
        await document(db, kb)
        started, resume, finished = Event(), Event(), Event()
        calls = []

        class Model(LLMClient):
            def _stream_openai(self, *args):
                calls.append(1)
                if len(calls) == 1:
                    started.set()
                    assert resume.wait(10)
                    raise TimeoutError
                yield '重复请求'

            def stream_generate(self, *args, **kwargs):
                try:
                    yield from super().stream_generate(*args, **kwargs)
                finally:
                    finished.set()

        model = Model.__new__(Model)
        model.provider = 'openai'
        model.client = object()
        model._RETRY_DELAY = 0
        chat.get_chat_service().llm = model
        task = asyncio.create_task(owner.post(CHAT + 'message', json={'kb_id': kb, 'question': '停止'}))
        try:
            assert await asyncio.to_thread(started.wait, 10)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            resume.set()
        assert await asyncio.to_thread(finished.wait, 10)
        assert calls == [1]
        async with db.session_scope() as sql:
            assert (await sql.execute(select(Run.status, Run.session_id))).one() == ('unknown', None)
            assert await sql.scalar(select(Message.id)) is None
