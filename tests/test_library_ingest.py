"""Exercise the private upload boundary through the actual queue and publication adapter."""
import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
import pytest_asyncio

from backend.services import ingest_service as worker, library_ingest, publication
from library_support import LIBS, accounts, create, grant
from test_publication import Store, target

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def queue(monkeypatch, redis_disabled):
    encoder = SimpleNamespace(encode_documents=Mock(side_effect=lambda texts, to_list: [[1., 0.] for _ in texts]))
    ingestion = SimpleNamespace(vectordb=Store(), embedder=encoder)
    monkeypatch.setattr(worker, 'get_ingestion_async', AsyncMock(return_value=ingestion))
    try:
        yield worker._get_queue()
    finally:
        await worker.stop()


async def submit(client, kb, content=b'synthetic', *, name='notes.md', member=None, **fields):
    fields.setdefault('operation_id', str(uuid4()))
    return await client.post(f'{LIBS}/{kb}/uploads', data=fields, files={'file': (name, content)},
                             headers={'X-Library-Member': member} if member else {})


async def finish(queue):
    item = queue.get_nowait()
    try:
        await worker._run_task(*item)
        assert not Path(item.temp_path).exists()
    finally:
        queue.task_done()


async def test_once_per_operation_and_private_grant(db, queue):
    async with accounts() as (owner, other):
        kb = await create(owner)
        url = f'{LIBS}/{kb}/tasks'
        member = await grant(owner, kb, other)
        headers = {'X-Library-Member': member}
        assert (await submit(other, kb, member=member)).status_code == 403
        await grant(owner, kb, other, 'editor', member_id=member)
        assert (await submit(other, kb)).status_code == 404
        op = str(uuid4())
        async def upload():
            return await submit(other, kb, member=member, operation_id=op)
        a, b = await asyncio.gather(upload(), upload())
        assert a.status_code == b.status_code == 202
        pending = a.json()
        assert pending == b.json() and pending['status'] == 'pending' and queue.qsize() == 1
        changed = await submit(other, kb, b'different', member=member, operation_id=op)
        assert changed.status_code == 409
        assert (await owner.get(url)).json() == {'tasks': []}
        detail = url + '/' + pending['task_id']
        assert (await owner.get(detail)).status_code == 404
        await finish(queue)
        result = (await other.get(detail, headers=headers)).json()
        assert result['status'] == 'done' and result['version_id'] and result['chunk_count']
        assert (await upload()).json() == result and queue.empty()
        assert (await other.get(url + '?operation_id=' + op, headers=headers)).json() == {'tasks': [result]}
        assert (await owner.delete(f'{LIBS}/{kb}/members/{member}')).status_code == 204
        new = await grant(owner, kb, other, 'editor')
        assert (await other.get(detail, headers={'X-Library-Member': new})).status_code == 404
        assert (await upload()).status_code == 404


async def test_replace_failed_retry_restart_and_late_competitor(db, queue):
    async with accounts() as (owner, _):
        kb, another = await create(owner), await create(owner, 'second')
        base = f'{LIBS}/{kb}'
        for where in [kb, another]:
            assert (await submit(owner, where)).status_code == 202
            await finish(queue)
        assert not await publication.catalog()
        async def current():
            return (await owner.get(base + '/documents')).json()['documents'][0]
        old = await current()
        assert (await submit(owner, kb)).status_code == 409
        assert (await submit(owner, another, **target(old))).status_code == 409
        bad = (await submit(owner, kb, b'\xff', **target(old))).json()
        await finish(queue)
        assert await current() == old
        retry = dict(retry_of=bad['task_id'], **target(old))
        assert (await submit(owner, kb, name='other.md', **retry)).status_code == 409
        good = (await submit(owner, kb, b'updated', **retry)).json()
        late = (await submit(owner, kb, b'late', **target(old))).json()
        await finish(queue)
        await finish(queue)
        await db.dispose_engine()
        results = {row['task_id']:row for row in (await owner.get(base + '/tasks')).json()['tasks']}
        assert results[bad['task_id']]['status'] == results[late['task_id']]['status'] == 'error'
        assert results[good['task_id']]['retry_of'] == bad['task_id']
        assert results[good['task_id']]['version_id'] == (await current())['version_id'] != old['version_id']


@pytest.mark.parametrize('when', ['pending', 'publishing'])
async def test_loss_of_write_permission_prevents_publication(db, queue, when, monkeypatch):
    async with accounts() as (owner, other):
        kb = await create(owner)
        member = await grant(owner, kb, other, 'editor')
        assert (await submit(other, kb, member=member)).status_code == 202
        if when == 'pending':
            await owner.delete(f'{LIBS}/{kb}/members/{member}')
            await grant(owner, kb, other, 'editor')
        else:
            stage = publication._stage
            loop = asyncio.get_running_loop()
            def change_role(*args):
                digest = stage(*args)
                change = grant(owner, kb, other, 'viewer', member_id=member)
                assert asyncio.run_coroutine_threadsafe(change, loop).result(5) == member
                return digest
            monkeypatch.setattr(publication, '_stage', change_role)
        await finish(queue)
        assert (await owner.get(f'{LIBS}/{kb}/documents')).json()['documents'] == []
        if when == 'pending':
            worker.get_ingestion_async.assert_not_called()
        else:
            assert (await other.get(LIBS)).json()['libraries'][0]['role'] == 'viewer'


async def test_validation_queue_failure_and_restart(db, queue, monkeypatch):
    async with accounts() as (owner, _):
        kb = await create(owner)
        for content, name, code in [(b'', 'empty.txt', 422), (b'm', 'scan.jpg', 422),
                                    (b'x' * (10*1024*1024+1), 'big.txt', 413)]:
            assert (await submit(owner, kb, content, name=name)).status_code == code
        assert (await submit(owner, kb, actor_id='other')).status_code == 422
        assert queue.empty()
        with monkeypatch.context() as patch:
            patch.setattr(worker, 'enqueue', AsyncMock(side_effect=RuntimeError('private')))
            failed = await submit(owner, kb)
            assert failed.status_code == 503 and 'private' not in failed.text
        assert (await submit(owner, kb)).status_code == 202
        await worker.stop()
        await worker.start(account=True)
        tasks = (await owner.get(f'{LIBS}/{kb}/tasks')).json()['tasks']
        assert len(tasks) == 2 and all(row['status'] == 'error' for row in tasks)


async def test_logout_after_acceptance_does_not_cancel_publication(db, queue):
    async with accounts() as (owner, other):
        kb = await create(owner)
        member = await grant(owner, kb, other, 'editor')
        assert (await submit(other, kb, member=member)).status_code == 202
        assert (await other.post('/api/v1/auth/logout')).status_code == 204
        await finish(queue)
        assert len((await owner.get(f'{LIBS}/{kb}/documents')).json()['documents']) == 1
        assert (await other.get(f'{LIBS}/{kb}/tasks')).status_code == 401


async def test_changed_staging_file_never_publishes(db, queue):
    async with accounts() as (owner, _):
        kb = await create(owner)
        await submit(owner, kb)
        item = queue.get_nowait()
        Path(item.temp_path).write_bytes(b'changed')
        await worker._run_task(*item)
        queue.task_done()
        assert (await owner.get(f'{LIBS}/{kb}/documents')).json()['documents'] == []
        result = await owner.get(f'{LIBS}/{kb}/tasks/{item.task_id}')
        assert result.json()['status'] == 'error'
        worker.get_ingestion_async.return_value.embedder.encode_documents.assert_not_called()


async def test_downgrade_cancels_waiting_writes_even_after_repromotion(db, queue):
    async with accounts() as (owner, other):
        kb = await create(owner)
        member = await grant(owner, kb, other, 'editor')
        pending = (await submit(other, kb, member=member)).json()
        await grant(owner, kb, other, 'viewer', member_id=member)
        await grant(owner, kb, other, 'editor', member_id=member)
        await finish(queue)
        url = f"{LIBS}/{kb}/tasks/{pending['task_id']}"
        assert (await other.get(url, headers={'X-Library-Member': member})).json()['status'] == 'error'
        assert (await owner.get(f'{LIBS}/{kb}/documents')).json()['documents'] == []


async def test_lost_commit_confirmation_does_not_strand_pending_task(db, queue, monkeypatch):
    accept = library_ingest.accept
    async def lose_confirmation(sql, *args, **kwargs):
        response = await accept(sql, *args, **kwargs)
        commit = sql.commit
        async def lost():
            await commit()
            raise ConnectionError('lost confirmation')
        monkeypatch.setattr(sql, 'commit', lost)
        return response
    async with accounts() as (owner, _):
        kb = await create(owner)
        operation = str(uuid4())
        with monkeypatch.context() as patch:
            patch.setattr(library_ingest, 'accept', lose_confirmation)
            response = await submit(owner, kb, operation_id=operation)
        assert response.status_code == 503
        replay = await submit(owner, kb, operation_id=operation)
        assert replay.json()['status'] == 'error' and queue.empty()


@pytest.mark.parametrize('failure', ['claim', 'encoder', 'warmup'])
async def test_worker_failures_are_terminal_and_private(db, queue, monkeypatch, failure):
    async with accounts() as (owner, other):
        kb = await create(owner)
        member = await grant(owner, kb, other, 'editor')
        task = (await submit(other, kb, member=member)).json()
        model = worker.get_ingestion_async.return_value
        if failure == 'claim':
            monkeypatch.setattr(worker, 'recheck_writer', AsyncMock(side_effect=TimeoutError()))
        elif failure == 'encoder':
            model.embedder.encode_documents.side_effect = ValueError('internal-only-diagnostic')
        else:
            async def warmup():
                await grant(owner, kb, other, 'viewer', member_id=member)
                await grant(owner, kb, other, 'editor', member_id=member)
                return model
            monkeypatch.setattr(worker, 'get_ingestion_async', warmup)
        await finish(queue)
        result = await other.get(f"{LIBS}/{kb}/tasks/{task['task_id']}", headers={'X-Library-Member':member})
        assert result.json()['status'] == 'error' and 'internal-only' not in result.text
        if failure == 'warmup':
            model.embedder.encode_documents.assert_not_called()


async def test_only_running_reports_known_stage(db, queue, monkeypatch):
    from backend.repositories import IngestTaskRepository
    async with accounts() as (owner, _):
        kb = await create(owner)
        task = (await submit(owner, kb)).json()
        url = f"{LIBS}/{kb}/tasks/{task['task_id']}"
        async with db.session_scope() as sql:
            await IngestTaskRepository(sql).mark_running(task['task_id'])
        cache = AsyncMock(return_value={'stage':'embedding', 'message':'private'})
        monkeypatch.setattr(worker.redis_client, 'hgetall', cache)
        running = await owner.get(url)
        assert running.json().get('stage') == 'embedding' and 'private' not in running.text
        cache.return_value = {'stage':'unknown-private'}
        assert not (await owner.get(url)).json().get('stage')
        async with db.session_scope() as sql:
            await IngestTaskRepository(sql).mark_error(task['task_id'], error='结束')
        cache.return_value = {'stage':'embedding'}
        assert not (await owner.get(url)).json().get('stage')
