"""Account research tasks bound to the initiating user, grant and published versions."""
import asyncio
from contextlib import asynccontextmanager, contextmanager
from uuid import uuid4

import pytest
from sqlalchemy import event, select, update

from backend.db.models import DocumentVersion, Run, RunStep, ToolCall, User
from library_support import LIBS, accounts, create, document, grant, profile
from rag.research.types import Observation, Passage
from test_identity_access import BASE, application, client, sign_in
from test_library_chat import pipeline

pytestmark = pytest.mark.asyncio
RESEARCH = BASE + '/research'
GOAL = '每月网络补贴是多少？'
QUOTE = '网络补贴每月 100 元。'


@pytest.fixture(autouse=True)
def tools(monkeypatch):
    class FixedTools:
        entered = asyncio.Event()
        release = asyncio.Event()
        release.set()
        fail = False

        def __init__(self, scope):
            self.documents = scope.documents
            FixedTools.worker = asyncio.current_task()

        async def __call__(self, action):
            self.entered.set()
            await self.release.wait()
            if self.fail:
                raise RuntimeError('private tool failure')
            if action.tool != 'search':
                return Observation()
            return Observation(passages=tuple(
                Passage(version + '_chunk_0', version, 0, QUOTE, '手记.pdf', doc)
                for doc, version, _ in self.documents
            ))

    monkeypatch.setattr('backend.services.research.ResearchTools', FixedTools)
    return FixedTools


async def start(http, **options):
    response = await http.post(RESEARCH, json={'goal': GOAL, **options})
    assert response.status_code == 202, response.text
    body = response.json()
    trace = body['trace_id']
    assert isinstance(trace, str) and trace
    assert body == {'trace_id': trace, 'status': 'running'}
    return trace


@asynccontextmanager
async def in_flight(http, kb, tools):
    tools.release.clear()
    try:
        trace = await asyncio.wait_for(start(http, kb_id=kb, strategy='fixed'), timeout=10)
        await asyncio.wait_for(tools.entered.wait(), timeout=10)
        yield trace
    finally:
        tools.release.set()
        # Wait for the worker's last transaction before inspecting SQL or disposing the engine.
        if tools.entered.is_set():
            await asyncio.wait_for(asyncio.shield(tools.worker), timeout=10)


async def detail(http, trace):
    response = await http.get(f'{RESEARCH}/{trace}')
    assert response.status_code == 200, response.text
    assert response.headers['cache-control'] == 'no-store'
    body = response.json()
    assert body['trace_id'] == trace
    return body


async def finished(http, trace):
    async def poll():
        while (body := await detail(http, trace))['status'] == 'running':
            await asyncio.sleep(.02)
        return body

    return await asyncio.wait_for(poll(), timeout=10)


async def listing(http):
    response = await http.get(RESEARCH)
    assert response.status_code == 200, response.text
    assert response.headers['cache-control'] == 'no-store'
    body = response.json()
    assert 'next_before' in body
    return [item['trace_id'] for item in body['items']]


def unavailable(response):
    assert response.status_code == 404, response.text
    assert response.json() == {'detail': 'resource_unavailable'}


async def hidden(http, trace):
    assert trace not in await listing(http)
    unavailable(await http.get(f'{RESEARCH}/{trace}'))
    unavailable(await http.post(f'{RESEARCH}/{trace}/cancel'))
    unavailable(await http.post(RESEARCH, json={'goal': GOAL, 'parent_trace_id': trace}))


async def stored(db, trace):
    async with db.session_scope() as sql:
        return (await sql.execute(select(Run.owner_id, Run.query, Run.status, Run.finished_at)
                                  .where(Run.trace_id == trace))).one()


@contextmanager
def after_run_commit(db, monkeypatch, marker, interrupt):
    """Skip the login transaction and interrupt exactly once after the research commit."""
    engine = db.get_engine().sync_engine
    commit = db.AsyncSession.commit
    observed = interrupted = False

    def observe(conn, cursor, statement, params, context, many):
        nonlocal observed
        if marker in statement:
            observed = True

    async def after_commit(sql):
        nonlocal interrupted
        await commit(sql)
        if observed and not interrupted:
            interrupted = True
            await interrupt()

    with monkeypatch.context() as patch:
        patch.setattr(db.AsyncSession, 'commit', after_commit)
        event.listen(engine, 'before_cursor_execute', observe)
        try:
            yield
        finally:
            event.remove(engine, 'before_cursor_execute', observe)
    assert interrupted, f'No committed transaction matched {marker}'


async def test_research_requires_account_and_matching_workspace(db):
    trace = str(uuid4())
    requests = [('GET', RESEARCH, {}),
                ('POST', RESEARCH, {'json': {'goal': GOAL, 'kb_id': str(uuid4())}}),
                ('GET', f'{RESEARCH}/{trace}', {}),
                ('POST', f'{RESEARCH}/{trace}/cancel', {})]
    async with client(application(None)) as local, client(application()) as http:
        for method, path, options in requests:
            assert (await local.request(method, path, **options)).status_code == 404
            assert (await http.request(method, path, **options)).status_code == 401
        await sign_in(http, 'alice')
        for method, path, options in requests:
            stale = await http.request(method, path, headers={'X-Workspace-User': 'other'}, **options)
            assert stale.status_code == 401
        assert await listing(http) == []


@pytest.mark.parametrize('operation', ['detail', 'list', 'cancel', 'cancel_running'])
async def test_logout_after_commit_blocks_research_delivery(db, monkeypatch, tools, operation):
    async with accounts() as (owner, reader):
        kb = await create(owner)
        await grant(owner, kb, reader)
        _, version = await document(db, kb)
        logout_status = []

        async def logout():
            logout_status.append((await reader.post(BASE + '/auth/logout')).status_code)

        async def request(trace):
            with after_run_commit(db, monkeypatch, 'FROM runs', logout):
                if operation == 'list':
                    return await reader.get(RESEARCH)
                if operation == 'detail':
                    return await reader.get(f'{RESEARCH}/{trace}')
                return await reader.post(f'{RESEARCH}/{trace}/cancel')

        if operation == 'cancel_running':
            async with in_flight(reader, kb, tools) as trace:
                response = await request(trace)
            assert (await stored(db, trace)).status == 'cancelled'
        else:
            trace = await start(reader, kb_id=kb)
            assert (await finished(reader, trace))['status'] == 'ok'
            response = await request(trace)
        assert logout_status == [204]
        private = {'trace': trace, 'library': kb, 'version': version, 'goal': GOAL, 'quote': QUOTE}
        leaked = [field for field, value in private.items() if value in response.text]
        assert (response.status_code, leaked) == (401, [])


async def test_lost_registration_receipt_never_strands_a_running_task(db, monkeypatch):
    async def lose_receipt():
        raise ConnectionError('lost research commit acknowledgement')

    async with accounts() as (owner, _):
        kb = await create(owner)
        await document(db, kb)
        with after_run_commit(db, monkeypatch, 'INSERT INTO runs ', lose_receipt):
            response = await owner.post(RESEARCH, json={'goal': GOAL, 'kb_id': kb})
        assert response.status_code in (503, 202), response.text
        async with db.session_scope() as sql:
            trace = (await sql.scalars(select(Run.trace_id))).one()
        try:
            body = await finished(owner, trace)
        except asyncio.TimeoutError:
            status = (await stored(db, trace)).status
            pytest.fail(f'HTTP {response.status_code} left {trace} in {status} after 10s', pytrace=False)
        row = await stored(db, trace)
        assert row.finished_at is not None and row.status == body['status']
        if response.status_code == 503:
            assert row.status in ('unknown', 'error')
        else:
            assert response.json() == {'trace_id': trace, 'status': 'running'}
            assert row.status == 'ok' and body['report']['reason'] == 'sufficient'


async def test_invalid_or_foreign_scope_never_creates_a_run(db):
    async with accounts() as (owner, reader):
        kb = await create(owner)
        doc, _ = await document(db, kb)
        other, _ = await document(db, await create(reader))
        payload = {'goal': GOAL, 'kb_id': kb}
        unavailable(await reader.post(RESEARCH, json=payload))
        await grant(owner, kb, reader)
        for ids in ([doc, other], [str(uuid4())]):
            unavailable(await reader.post(RESEARCH, json=dict(payload, document_ids=ids)))
        for invalid in ({'mode': 'external'}, {'strategy': 'unknown'}, {'goal': '  '},
                        {'document_ids': None}, {'document_ids': [doc, doc]}, {'documentIds': []}):
            response = await reader.post(RESEARCH, json={**payload, **invalid})
            assert response.status_code == 422, response.text
        await hidden(reader, str(uuid4()))
        async with db.session_scope() as sql:
            assert await sql.scalar(select(Run.id)) is None


async def test_personal_or_cleared_chat_cannot_be_used_as_a_parent(db, pipeline):
    async with accounts() as (owner, _):
        kb = await create(owner)
        await document(db, kb)
        for options in ({'use_retrieval': False}, {'kb_id': kb}):
            answer = await owner.post(BASE + '/chat/message', json={'question': GOAL, **options})
            body = answer.raise_for_status().json()
            if 'kb_id' in options:
                cleared = await owner.delete(BASE + '/chat/session/' + body['session_id'])
                assert cleared.status_code == 200
            payload = {'goal': GOAL, 'kb_id': kb, 'parent_trace_id': body['metadata']['trace_id']}
            unavailable(await owner.post(RESEARCH, json=payload))
        assert await listing(owner) == []


async def test_viewer_report_is_private_even_from_library_owner_and_admin(db):
    async with accounts() as (owner, reader):
        kb = await create(owner)
        await grant(owner, kb, reader)
        doc, version = await document(db, kb)
        await document(db, kb, '附录.pdf')
        trace = await start(reader, kb_id=kb, document_ids=[doc], mode='strict', strategy='direct')
        body = await finished(reader, trace)
        assert body['status'] == 'ok' and body['goal'] == GOAL
        assert body['mode'] == 'strict' and body['strategy'] == 'direct'
        assert body['parent_trace_id'] is None
        assert body['scope']['kb_id'] == kb and body['scope']['versions'] == {doc: version}
        report = body['report']
        assert report['reason'] == 'sufficient' and report['complete'] is True
        assert len(body['steps']) == report['cost']['calls'] == 1
        chunk = version + '_chunk_0'
        assert body['steps'][0]['added'] == [chunk]
        assert [item['id'] for item in report['evidence']] == [chunk]
        claim, = report['claims']
        assert claim['state'] == 'found' and claim['text'] == QUOTE and claim['citations'] == [chunk]
        assert await listing(reader) == [trace]
        row = await stored(db, trace)
        assert (row.owner_id, row.query, row.status) == ((await profile(reader))['id'], GOAL, 'ok')
        assert row.finished_at is not None

        await hidden(owner, trace)
        owner_id = (await profile(owner))['id']
        async with db.session_scope() as sql:
            await sql.execute(update(User).where(User.id == owner_id).values(role='admin'))
        await hidden(owner, trace)
        unavailable(await reader.get(f'{BASE}/runs/{trace}'))
        assert (await reader.post(f'{RESEARCH}/{trace}/cancel')).status_code == 200
        assert await detail(reader, trace) == body
        assert await stored(db, trace) == row


@pytest.mark.parametrize('parent_kind', ['chat', 'research'])
async def test_supplement_inherits_only_the_parent_selection(db, pipeline, parent_kind):
    async with accounts() as (owner, reader):
        kb = await create(owner)
        await grant(owner, kb, reader)
        doc, version = await document(db, kb)
        other, _ = await document(db, kb, '附录.pdf')
        selection = {'kb_id': kb, 'document_ids': [doc]}
        if parent_kind == 'chat':
            answer = await reader.post(BASE + '/chat/message', json={'question': GOAL, **selection})
            assert answer.status_code == 200, answer.text
            parent = answer.json()['metadata']['trace_id']
            path = f'{BASE}/runs/{parent}/replay'
            unavailable(await reader.get(f'{RESEARCH}/{parent}'))
            unavailable(await reader.post(f'{RESEARCH}/{parent}/cancel'))
        else:
            parent = await start(reader, **selection)
            assert (await finished(reader, parent))['status'] == 'ok'
            path = f'{RESEARCH}/{parent}'
        before = (await reader.get(path)).raise_for_status().json()
        supplement = {'goal': '兼职是否适用？', 'parent_trace_id': parent}
        unavailable(await owner.post(RESEARCH, json=supplement))
        for change in ({'kb_id': kb, 'document_ids': [doc, other]}, {'kb_id': await create(reader)},
                       {'parent_trace_id': str(uuid4()), **selection}):
            unavailable(await reader.post(RESEARCH, json={**supplement, **change}))
        child = await start(reader, **supplement)
        assert child != parent
        body = await finished(reader, child)
        assert body['parent_trace_id'] == parent and body['goal'] == supplement['goal']
        assert body['scope']['kb_id'] == kb and body['scope']['versions'] == {doc: version}
        assert (await reader.get(path)).raise_for_status().json() == before
        assert await listing(reader) == ([child] if parent_kind == 'chat' else [child, parent])
        async with db.session_scope() as sql:
            assert set(await sql.scalars(select(Run.trace_id))) == {parent, child}


async def test_full_library_parent_keeps_its_original_versions_when_library_grows(db):
    async with accounts() as (owner, _):
        kb = await create(owner)
        doc, version = await document(db, kb)
        parent = await start(owner, kb_id=kb)
        original = await finished(owner, parent)
        await document(db, kb, '新增.pdf')
        child = await start(owner, goal='每月补贴是多少？', parent_trace_id=parent, strategy='fixed')
        body = await finished(owner, child)
        assert body['strategy'] == 'fixed' and body['scope']['versions'] == {doc: version}
        assert await detail(owner, parent) == original


async def test_empty_selection_does_not_fall_back_to_the_whole_library(db):
    async with accounts() as (owner, _):
        kb = await create(owner)
        await document(db, kb)
        trace = await start(owner, kb_id=kb, document_ids=[], mode='smart', strategy='adaptive')
        body = await finished(owner, trace)
        assert body['mode'] == 'smart' and body['strategy'] == 'adaptive'
        assert body['status'] == 'no_answer' and body['scope']['versions'] == {}
        assert body['report']['evidence'] == [] and not body['report']['complete']
        assert all(not claim['citations'] for claim in body['report']['claims'])


async def test_tool_failure_is_not_reported_as_missing_evidence(db, tools):
    async with accounts() as (owner, _):
        kb = await create(owner)
        await document(db, kb)
        tools.fail = True
        trace = await start(owner, kb_id=kb)
        body = await finished(owner, trace)
        assert body['status'] == 'error'
        report = body['report']
        assert report['reason'] == 'failed' and not report['complete']
        assert report['claims'] == [] and report['cost']['calls'] == 1
        assert body['steps'][0]['ok'] is False
        assert 'private tool failure' not in str(body)


async def test_cancel_wins_over_in_flight_tool_and_is_idempotent(db, tools):
    async with accounts() as (owner, reader):
        kb = await create(owner)
        await grant(owner, kb, reader)
        await document(db, kb)
        async with in_flight(reader, kb, tools) as trace:
            path = f'{RESEARCH}/{trace}/cancel'
            unavailable(await owner.post(path))
            running = await detail(reader, trace)
            assert running['status'] == 'running' and running['report'] is None
            assert (await stored(db, trace)).status == 'running'
            assert (await asyncio.wait_for(reader.post(path), timeout=10)).status_code == 200
            cancelled = await detail(reader, trace)
            assert cancelled['status'] == 'cancelled'
            assert cancelled['report']['reason'] == 'cancelled' and not cancelled['report']['complete']
            assert cancelled['report']['claims'] == []
            row = await stored(db, trace)
            assert row.status == 'cancelled' and row.finished_at is not None
        assert (await reader.post(path)).status_code == 200
        assert await detail(reader, trace) == cancelled
        assert await stored(db, trace) == row


@pytest.mark.parametrize('change', ['regrant', 'replace'])
async def test_scope_lost_during_search_discards_late_evidence(db, tools, change):
    async with accounts() as (owner, reader):
        kb = await create(owner)
        member = await grant(owner, kb, reader)
        _, version = await document(db, kb)
        async with in_flight(reader, kb, tools) as trace:
            if change == 'regrant':
                assert (await owner.delete(f'{LIBS}/{kb}/members/{member}')).status_code == 204
                assert await grant(owner, kb, reader) != member
            else:
                await replace_version(db, version)
            unavailable(await reader.get(f'{RESEARCH}/{trace}'))
            unavailable(await reader.post(f'{RESEARCH}/{trace}/cancel'))
            supplement = await reader.post(RESEARCH, json={'goal': GOAL, 'parent_trace_id': trace})
        await hidden(reader, trace)
        row = await stored(db, trace)
        assert row.status == 'error' and row.finished_at is not None
        async with db.session_scope() as sql:
            snapshots = (await sql.scalars(select(RunStep.state_snapshot))).all()
            assert QUOTE not in str(snapshots) and version + '_chunk_0' not in str(snapshots)
            assert await sql.scalar(select(ToolCall.id).where(ToolCall.ok.is_(True))) is None
        unavailable(supplement)


async def test_pagination_never_exposes_a_revoked_trace_as_the_cursor(db):
    async with accounts() as (owner, reader):
        personal = await create(reader)
        await document(db, personal)
        first = await start(reader, kb_id=personal)
        await finished(reader, first)
        shared = await create(owner)
        member = await grant(owner, shared, reader)
        await document(db, shared)
        latest = await start(reader, kb_id=shared)
        await finished(reader, latest)

        page = (await reader.get(RESEARCH, params={'limit': 1})).raise_for_status().json()
        assert [item['trace_id'] for item in page['items']] == [latest]
        assert page['next_before']
        params = {'limit': 1, 'before': page['next_before']}
        next_page = (await reader.get(RESEARCH, params=params)).raise_for_status().json()
        assert [item['trace_id'] for item in next_page['items']] == [first]
        assert next_page['next_before'] is None
        unavailable(await owner.get(RESEARCH, params=params))

        assert (await owner.delete(f'{LIBS}/{shared}/members/{member}')).status_code == 204
        assert await grant(owner, shared, reader) != member
        response = await reader.get(RESEARCH, params={'limit': 1})
        assert response.status_code == 200, response.text
        assert latest not in response.text
        assert await listing(reader) == [first]
        unavailable(await reader.get(RESEARCH, params=params))


async def test_clarification_creates_a_scoped_child_without_rewriting_the_parent(db, tools, monkeypatch):
    async with accounts() as (owner, _):
        kb = await create(owner)
        north, n = await document(db, kb, '北区.txt')
        south, s = await document(db, kb, '南区.txt')
        sources = {n: ('北区', 100), s: ('南区', 150)}

        async def observe(self, action):
            for doc, version, count in self.documents:
                region = sources[version][0]
                if action.tool == 'metadata' and action.anchor == version + '_chunk_0':
                    return Observation(metadata=(dict(version_id=version, document_id=doc,
                                                      filename=region + '.txt', chunk_count=count),))
            assert action.tool == 'search'
            return Observation(tuple(Passage(v + '_chunk_0', v, 0,
                                             f'{sources[v][0]}网络补贴每月 {sources[v][1]} 元。',
                                             sources[v][0] + '.txt', doc) for doc, v, _ in self.documents))

        monkeypatch.setattr(tools, '__call__', observe)
        parent = await start(owner, kb_id=kb)
        original = await finished(owner, parent)
        assert original['status'] == 'no_answer' and original['report']['reason'] == 'clarify'
        assert original['report']['cost']['calls'] == 3
        child = await start(owner, parent_trace_id=parent, goal='北区' + GOAL)
        result = await finished(owner, child)
        assert result['scope']['versions'] == {north: n, south: s}
        assert result['parent_trace_id'] == parent and result['status'] == 'ok'
        claim, = result['report']['claims']
        assert claim['text'] == '北区' + QUOTE and claim['citations'] == [n + '_chunk_0']
        assert await detail(owner, parent) == original


async def test_rejoining_cannot_restore_old_reports_or_parent_access(db):
    async with accounts() as (owner, reader):
        kb = await create(owner)
        member = await grant(owner, kb, reader)
        await document(db, kb)
        trace = await start(reader, kb_id=kb)
        original = await finished(reader, trace)
        assert await grant(owner, kb, reader, 'editor', member_id=member) == member
        assert await detail(reader, trace) == original
        assert (await owner.delete(f'{LIBS}/{kb}/members/{member}')).status_code == 204
        await hidden(reader, trace)
        assert await grant(owner, kb, reader) != member
        await hidden(reader, trace)
        fresh = await start(reader, kb_id=kb)
        assert (await finished(reader, fresh))['status'] == 'ok'
        assert await listing(reader) == [fresh]


async def replace_version(db, version):
    replacement = str(uuid4())
    async with db.session_scope() as sql:
        old = await sql.get(DocumentVersion, version)
        old.active = False
        await sql.flush()
        sql.add(DocumentVersion(id=replacement, document_id=old.document_id, active=True,
                                chunk_count=old.chunk_count, collection_name=old.collection_name,
                                source_sha256='1' * 64))
    return replacement


async def test_same_document_republished_invalidates_only_dependent_runs(db):
    async with accounts() as (owner, _):
        kb = await create(owner)
        doc, version = await document(db, kb)
        other, _ = await document(db, kb, '附录.pdf')
        keep = await start(owner, kb_id=kb, document_ids=[other])
        original = await finished(owner, keep)
        stale = await start(owner, kb_id=kb, document_ids=[doc])
        assert (await finished(owner, stale))['status'] == 'ok'
        replacement = await replace_version(db, version)
        await hidden(owner, stale)
        assert await listing(owner) == [keep]
        assert await detail(owner, keep) == original
        fresh = await start(owner, kb_id=kb, document_ids=[doc])
        assert (await finished(owner, fresh))['scope']['versions'] == {doc: replacement}
