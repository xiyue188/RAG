"""Exercise the browser fixture through its CLI, real login cookies and loopback HTTP."""
from contextlib import closing, contextmanager, suppress
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import psutil
import pytest


ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / 'tests' / 'identity_browser_server.py'


@pytest.fixture
def folder(tmp_path):
    (tmp_path / 'index.html').write_text('fixture', encoding='utf-8')
    (ROOT / '.tmp').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / '.tmp', prefix='identity-e2e-') as name:
        yield Path(name)


def windows_workers(process):
    # On Windows the venv executable is a launcher. The interpreter owns the HNSW files.
    if sys.platform == 'win32' and process.poll() is None:
        with suppress(psutil.NoSuchProcess):
            return psutil.Process(process.pid).children(recursive=True)
    return []


def stop_server(process, workers):
    # Keep the original handles if the launcher exited early, and include late descendants.
    workers = list(dict.fromkeys([*workers, *windows_workers(process)]))
    try:
        if process.stdin is not None:
            process.stdin.close()
            assert process.wait(timeout=15) == 0
    finally:
        for worker in reversed(workers):
            with suppress(psutil.NoSuchProcess):
                worker.terminate()
        _, alive = psutil.wait_procs(workers, timeout=5)
        for worker in alive:
            with suppress(psutil.NoSuchProcess):
                worker.kill()
        if process.poll() is None:
            process.terminate()
        process.wait(timeout=15)
        _, alive = psutil.wait_procs(alive, timeout=10)
        assert not alive, f'Browser fixture workers still running: {alive}'


@contextmanager
def running(folder, assets, *flags, port=0):
    command = [sys.executable, '-u', SERVER, folder, str(port), assets, *flags]
    detached = '--keep-alive' in flags
    log = assets / 'server.log'
    with log.open('wb') as output, subprocess.Popen(
        command, stdin=subprocess.DEVNULL if detached else subprocess.PIPE,
        stdout=output, stderr=subprocess.STDOUT,
    ) as process:
        workers = []
        try:
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and process.poll() is None:
                lines = log.read_text(encoding='utf-8', errors='replace').splitlines()
                ready = next((line for line in lines if line.startswith('LOCAL_READY ')), None)
                if ready:
                    workers = windows_workers(process)
                    origin = ready.split()[1]
                    assert origin.startswith('http://127.0.0.1:')
                    if detached:
                        with pytest.raises(subprocess.TimeoutExpired):
                            process.wait(timeout=1)
                    yield origin
                    return
                time.sleep(.05)
            pytest.fail(log.read_text(encoding='utf-8', errors='replace'))
        finally:
            stop_server(process, workers)


@contextmanager
def login(origin, name):
    with httpx.Client(base_url=origin + '/api/v1/', headers={'Origin': origin},
                      trust_env=False, timeout=20) as client:
        client.post('auth/login', json={'username': name, 'password': 'only synthetic password'}).raise_for_status()
        yield client


def test_original_login_and_eof(folder, tmp_path):
    with running(folder, tmp_path) as origin, login(origin, 'alice') as alice:
        assert alice.get(origin).text == 'fixture'
        assert alice.get('libraries').json()['libraries'] == []
        result = alice.post('chat/message', json={'question': 'alpha', 'use_retrieval': False}).json()
        assert result['answer'] == 'fixed response alpha'
        assert result['metadata']['source'] == 'disabled' and result['citations'] == []


@pytest.mark.asyncio
async def test_worker_writes_to_browser_retriever(tmp_path, monkeypatch):
    from backend.services import document_service, ingest_service
    from identity_browser_library import ocean_retriever

    def unexpected_default(*args, **kwargs):
        pytest.fail('Browser ingestion tried to open the default store or load a model')

    monkeypatch.setattr(document_service, 'VectorDB', unexpected_default)
    monkeypatch.setattr(document_service, 'Embedder', unexpected_default)
    monkeypatch.setattr(document_service, '_ingestion', None)
    monkeypatch.setattr(document_service, '_vectordb', None)
    with ocean_retriever(tmp_path / 'chroma') as retriever:
        ingestion = await ingest_service.get_ingestion_async()
        assert ingestion.vectordb is retriever.vectordb
        assert ingestion.ingest_text('合成潮位记录', 'synthetic') == 1
        result = retriever.vectordb.get_collection().query(
            query_embeddings=[retriever.embedder.encode_query('潮位', to_list=True)], n_results=1)
        assert result['documents'] == [['合成潮位记录']]


def wait_for_task(client, url):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        task = client.get(url).raise_for_status().json()
        if task['status'] not in ('pending', 'running'):
            return task
        time.sleep(.1)
    pytest.fail(f"No terminal receipt for {url}: {task['status']}")


def preview_path(path, doc):
    return f"{path}/documents/{doc['document_id']}/versions/{doc['version_id']}/preview"


@pytest.mark.parametrize('flags', [(), ('--library',)])
def test_account_upload_through_browser_server(folder, tmp_path, flags):
    text = '网络补贴每月 100 元。' if flags else '潮位记录二十厘米。'
    with running(folder, tmp_path, *flags) as origin, login(origin, 'alice') as alice:
        kb = alice.post('libraries', json={'name': '潮位核对'}).raise_for_status().json()['kb_id']
        path = f'libraries/{kb}'
        operation = str(uuid4())
        receipt = alice.post(path + '/uploads', data={'operation_id': operation},
                             files={'file': ('潮位.txt', text.encode(), 'text/plain')})
        assert receipt.status_code == 202, receipt.text
        task_path = path + '/tasks/' + receipt.json()['task_id']
        task = wait_for_task(alice, task_path)
        assert task['status'] == 'done' and task['operation_id'] == operation, task
        doc, = alice.get(path + '/documents').raise_for_status().json()['documents']
        assert doc == {k: task[k] for k in ('filename', 'document_id', 'version_id', 'chunk_count')}
        assert (folder / 'originals' / doc['version_id']).read_bytes() == text.encode()
        assert (folder / 'chroma' / 'chroma.sqlite3').is_file()
        goal = '每月网络补贴是多少？' if flags else '潮位记录是多少？'
        question = {'question': goal, 'kb_id': kb, 'document_ids': [doc['document_id']]}
        result = alice.post('chat/message', json=question).raise_for_status().json()
        citation, = result['citations']
        assert citation['chunk_id'] == doc['version_id'] + '_chunk_0'
        assert citation['content'] == text and text + '[1]' in result['answer']
        opened = alice.post('research', json={'goal': goal, 'mode': 'strict',
                                             'parent_trace_id': result['metadata']['trace_id']})
        assert opened.status_code == 202, opened.text
        research_path = 'research/' + opened.json()['trace_id']
        research = wait_for_task(alice, research_path)
        assert research['status'] in ('ok', 'no_answer'), research
        if flags:
            assert research['status'] == 'ok' and research['report']['reason'] == 'sufficient'
            claim, = research['report']['claims']
            assert claim['text'] == text and claim['citations'] == [citation['chunk_id']]
            assert research['report']['cost']['calls'] == 1
        assert research['scope']['versions'] == {doc['document_id']: doc['version_id']}
        assert research['report']['evidence'][0]['id'] == citation['chunk_id']
        assert research['steps'][0]['retrieval']['selection']['pool'][0]['chunk_id'] == citation['chunk_id']
        assert research['report']['cost']['calls'] == len(research['steps'])

    with running(folder, tmp_path, *flags) as origin, login(origin, 'alice') as alice:
        assert alice.get(task_path).raise_for_status().json() == task
        assert alice.get(research_path).raise_for_status().json() == research
        preview = alice.get(preview_path(path, doc)).raise_for_status().json()
        assert [row['text'] for row in preview['sections']] == [text]
        assert alice.post('chat/message', json=question).raise_for_status().json()['citations'] == [citation]


def test_real_library_selection_membership_and_restart(folder, tmp_path):
    with (running(folder, tmp_path, '--library') as origin,
          login(origin, 'alice') as alice, login(origin, 'bob') as bob):
        libraries = alice.get('libraries').json()['libraries']
        assert [(lib['name'], lib['role']) for lib in libraries] == [('海洋科学', 'owner')]
        kb = libraries[0]['kb_id']
        path = f'libraries/{kb}'
        docs = alice.get(path + '/documents').json()['documents']
        carbon, vent = docs
        assert [d['filename'] for d in docs] == ['海洋碳汇.md', '深海热泉.md']
        question = {'kb_id': kb, 'question': '核对资料'}
        assert bob.get('libraries').json()['libraries'] == []
        assert bob.get(path + '/documents').status_code == 404
        assert bob.post('chat/message', json=question).status_code == 404
        created = alice.post('libraries', json={'name': '空库'})
        assert created.status_code == 201
        assert alice.get('libraries').json()['libraries'] == libraries + [created.json()]
        for scope, source in [({'kb_id': kb, 'document_ids': []}, 'general'),
                              ({'kb_id': created.json()['kb_id']}, 'general'),
                              ({'use_retrieval': False}, 'disabled')]:
            empty = alice.post('chat/message', json={'question': '核对资料', **scope}).raise_for_status().json()
            assert empty['metadata']['source'] == source and empty['citations'] == []
            assert '本地联测' in empty['answer'] and 'fixed response 核对资料' in empty['answer']

        whole = alice.post('chat/message', json=question).raise_for_status().json()
        assert {c['file'] for c in whole['citations']} == {'海洋碳汇.md', '深海热泉.md'}
        assert [c['number'] for c in whole['citations']] == [1, 2]
        for c in whole['citations']:
            assert f"{c['content']}[{c['number']}]" in whole['answer']
            doc = next(d for d in docs if d['filename'] == c['file'])
            preview = alice.get(preview_path(path, doc)).raise_for_status().json()
            assert [row['text'] for row in preview['sections']] == [c['content']]

        account = bob.get('auth/me').raise_for_status().json()
        body = {'username': account['username'], 'account_id': account['id'], 'role': 'viewer'}
        member = alice.put(path + '/members', json=body).raise_for_status().json()
        assert member == {'username': 'bob', 'member_id': member['member_id'], 'role': 'viewer'}
        assert bob.get(path + '/documents').json()['documents'] == docs
        payload = {**question, 'document_ids': [carbon['document_id']]}
        result = bob.post('chat/message', json=payload).raise_for_status().json()
        assert result['metadata']['source'] == 'documents'
        citation, = result['citations']
        assert citation['file'] == '海洋碳汇.md' and '海洋碳汇' in citation['content']
        assert citation['chunk_id'] == carbon['version_id'] + '_chunk_0'
        assert '本地联测' in result['answer'] and citation['content'] + '[1]' in result['answer']
        assert '深海热泉' not in result['answer']
        with closing(sqlite3.connect(folder / 'identity.db')) as db:
            rows = db.execute('SELECT chunk_id, used_in_answer FROM evidence JOIN runs ON runs.id = evidence.run_id '
                              'WHERE trace_id = ?', (result['metadata']['trace_id'],)).fetchall()
            assert rows == [(citation['chunk_id'], 1)]
        history = 'chat/history/' + result['session_id']
        assert alice.get(history).status_code == 404
        assert alice.delete(path + '/members/' + member['member_id']).status_code == 204
        assert bob.get(history).status_code == 404
        assert bob.post('chat/message', json=payload).status_code == 404
        stream = alice.post('chat/stream', json={**question, 'document_ids': [vent['document_id']]})
        events = [json.loads(line[6:]) for line in stream.text.splitlines() if line.startswith('data: ')]
        assert events[-1]['type'] == 'done' and events[-1]['data']['source'] == 'documents'
        source, = next(e['data']['citations'] for e in events if e['type'] == 'citations')
        assert source['file'] == '深海热泉.md' and source['chunk_id'] == vent['version_id'] + '_chunk_0'
        answer = ''.join(e['data']['content'] for e in events if e['type'] == 'answer_chunk')
        assert '深海热泉' in answer and '[1]' in answer and '海洋碳汇' not in answer
        replay_path = 'runs/' + events[-1]['data']['trace_id'] + '/replay'
        persisted = alice.get(replay_path).raise_for_status().json()
        assert persisted['replay_status'] == 'complete'
        retrieval = persisted['context_evidence']['retrieval']
        assert [r['chunk_id'] for r in retrieval['selection']['pool']] == [source['chunk_id']]
        assert retrieval['shadow']['reason'] == 'insufficient_scores'

    with running(folder, tmp_path, '--library', '--keep-alive', port=urlsplit(origin).port) as restarted:
        assert restarted == origin
        with login(origin, 'alice') as alice, login(origin, 'bob') as bob:
            assert alice.get('libraries').json()['libraries'] == libraries + [created.json()]
            assert alice.get(path + '/documents').json()['documents'] == docs
            assert bob.get(path + '/documents').status_code == 404
            saved = alice.get('chat/history/' + events[0]['data']['session_id']).json()['history'][-1]
            assert saved['content'] == answer and saved['metadata']['trace_id'] == events[-1]['data']['trace_id']
            assert alice.get(replay_path).raise_for_status().json() == persisted
            assert alice.post('chat/message', json=payload).json()['citations'] == [citation]


@pytest.mark.parametrize('port, flags', [
    ('0', ['--libr']), ('0', ['--keep-alive', '--keep-alive']),
    ('0', ['--keep-alive', '--hold-embedding']),
    ('0', ['--library', 'unexpected']), ('65536', []), ('-1', []),
])
def test_invalid_arguments_rejected_before_provisioning(folder, tmp_path, port, flags):
    run = subprocess.run([sys.executable, SERVER, folder, port, tmp_path, *flags],
                         stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    assert run.returncode == 2 and b'LOCAL_READY' not in run.stdout
    assert not (folder / 'identity.db').exists()
