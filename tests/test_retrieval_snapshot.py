"""Request-scoped retrieval against an isolated, explicitly embedded Chroma collection."""

import asyncio
import json
from threading import get_ident

import pytest
from chromadb.segment import SegmentManager, VectorReader
from chromadb.telemetry.product.posthog import Posthog

from backend.services.retrieval_snapshot import retrieval_snapshot
from rag import Retriever, VectorDB

pytestmark = pytest.mark.asyncio


class _Embedder:
    model_name = "tiny_2d"

    def encode_query(self, query, *, to_list):
        assert to_list is True
        return [1.0, 0.0]


@pytest.fixture
def versions(monkeypatch):
    current = {"new": 3}

    async def active_versions():
        return current

    monkeypatch.setattr("backend.services.publication.active_versions", active_versions)
    return current


@pytest.fixture
def retriever(tmp_path, monkeypatch):
    # VectorDB disables anonymized telemetry; Chroma 0.4.22 still calls capture.
    monkeypatch.setattr(Posthog, "capture", lambda self, event: None)
    db = VectorDB(db_path=str(tmp_path / "chroma"), collection_name="tiny_2d__published")
    db.get_collection()
    for version, keyword, x in [("old", "retired", 0.9), ("new", "current", 0.8)]:
        db.add(
            ids=[f"{version}_chunk_{i}" for i in range(3)],
            embeddings=[[x, 0.6], [0.0, 1.0], [-1.0, 0.0]],
            documents=[keyword, "middle", "appendix"],
            metadatas=[dict(version_id=version, doc_key=version, seq=i, total_chunks=3,
                            category="main" if i == 0 else "extra") for i in range(3)],
        )
    # Colliding doc_key makes a neighbor lookup without a version filter observable.
    db.add(ids=["staging_chunk_0"], embeddings=[[1.0, 0.0]], documents=["staged"],
           metadatas=[dict(version_id="staging", doc_key="new", seq=0, category="main")])
    yield Retriever(db, _Embedder(), llm=object())
    # Stopping Chroma 0.4.22 alone leaves the HNSW files locked on Windows.
    system = db.client._system
    system.instance(SegmentManager).get_segment(db.collection.id, VectorReader).close_persistent_index()
    system.stop()


async def test_explicit_scope_never_falls_back_to_local(retriever, versions):
    empty = await retrieval_snapshot(retriever, versions={})
    assert empty.vectordb.count() == 0
    restricted = await retrieval_snapshot(retriever, versions={'old': 3})
    assert restricted.retrieve('q', top_k=1)[0]['id'] == 'old_chunk_0'
    assert restricted.vectordb.get(ids=['new_chunk_0'])['ids'] == []
    assert restricted.vectordb.get()['documents'][0] == 'retired'


async def test_two_accounts_same_filename_real_chroma_and_saved_evidence(db, retriever, monkeypatch):
    from sqlalchemy import select
    import config
    from backend.db.models import Evidence, Run, RunStep
    from backend.services import chat_service as chat
    from library_support import LIBS, accounts, create, document, grant
    from test_identity_access import BASE

    sent = []

    class Model:
        def answer_with_citations_stream(self, question, results, context):
            sent.append([r['document'] for r in results])
            yield '核对结果[doc_1]'

    monkeypatch.setattr(config, 'PUBLISHED_COLLECTION', retriever.vectordb.collection_name)
    instance = chat.ChatService()
    instance.retriever = retriever
    instance.llm = Model()
    monkeypatch.setattr(chat, '_chat_service_instance', instance)
    async with accounts() as (alice, bob):
        kb = await create(alice)
        member = await grant(alice, kb, bob)
        for library, name, text in ((kb,'手记.pdf','selected coast'), (kb,'附录.pdf','unselected coast'),
                                    (await create(alice),'手记.pdf','unshared coast'), ('local','手记.pdf','local coast')):
            doc, vid = await document(db, library, name)
            if text == 'selected coast':
                chosen, version = doc, vid
            retriever.vectordb.add(ids=[f'{vid}_chunk_0'], embeddings=[[1.0, 0.0]], documents=[text],
                                   metadatas=[dict(document_id=doc, version_id=vid, file=name, doc_key=vid,
                                                   total_chunks=1, seq=0, category='main')])
        for hybrid in (False, True):
            response = await bob.post(BASE + '/chat/message', json={
                'question':'coast', 'kb_id':kb, 'document_ids':[chosen], 'enable_multi_query':False,
                'enable_hybrid':hybrid})
            assert response.status_code == 200, response.text
            result = response.json()
            assert result['answer'] == '核对结果[1]'
            assert result['citations'][0]['content'] == 'selected coast'
            assert sent[-1] == ['selected coast']
            async with db.session_scope() as sql:
                run = await sql.scalar(select(Run).where(Run.trace_id == result['metadata']['trace_id']))
                step = await sql.scalar(select(RunStep).where(RunStep.run_id == run.id, RunStep.node == 'library_scope'))
                evidence = (await sql.scalars(select(Evidence).where(Evidence.run_id == run.id))).one()
                assert step.state_snapshot['versions'] == {chosen:version}
                assert evidence.chunk_id == f'{version}_chunk_0' and evidence.used_in_answer

        with monkeypatch.context() as patch:
            def broken(*args, **kwargs):
                raise OSError('selected coast')
            patch.setattr('jieba.cut_for_search', broken)
            response = await bob.post(BASE + '/chat/message', json={
                'question': 'coast', 'kb_id': kb, 'document_ids': [chosen], 'enable_hybrid': True})
            assert response.status_code == 502 and response.json()['detail']['code'] == 'retrieval'
            assert 'selected coast' not in response.text and len(sent) == 2
        await db.dispose_engine()
        monkeypatch.setattr(chat, '_chat_service_instance', chat.ChatService())
        path = BASE + '/chat/history/' + result['session_id']
        saved = (await bob.get(path)).json()['history'][-1]
        assert saved['content'] == result['answer']
        assert saved['metadata']['trace_id'] == result['metadata']['trace_id']
        replay_path = BASE + '/runs/' + saved['metadata']['trace_id'] + '/replay'
        replay = (await bob.get(replay_path)).json()
        assert replay['replay_status'] == 'complete', replay
        assert replay['answer'] == saved['content']
        facts = replay['context_evidence']
        selection = facts['retrieval']['selection']
        assert [item['chunk_id'] for item in selection['pool']] == [f'{version}_chunk_0']
        assert selection['pool'][0]['reason'] == 'selected'
        assert selection['rerank_candidates'] == 0
        assert 'selected coast' not in json.dumps(facts['retrieval'])
        assert facts['retrieval']['method'] == 'hybrid'
        shadow = facts['retrieval']['shadow']
        assert shadow['basis'] == 'cosine' and shadow['n_scored'] == 1
        assert shadow['classification'] == 'uncertain'
        assert shadow['reason'] == 'insufficient_scores'
        assert facts['source'] == 'documents'
        assert facts['context']['chunk_ids'] == facts['cited']['chunk_ids'] == [f'{version}_chunk_0']
        assert facts['citations'][0]['occurrences'] == result['citations'][0]['occurrences']
        assert len(sent) == 2
        # A filtered hit from another version must not be exposed as an authorized observation.
        async with db.session_scope() as sql:
            step = await sql.scalar(select(RunStep).where(RunStep.run_id == run.id, RunStep.node == 'context_evidence'))
            damaged = json.loads(json.dumps(step.state_snapshot))
            saved = damaged['retrieval']['selection']
            saved['pool'].append(dict(chunk_id='other_chunk_0', cosine_distance=None, relevance=None,
                                      rerank_logit=None, rank=2, reason='no_signal'))
            saved['ranked_count'] += 1
            step.state_snapshot = damaged
        broken = (await bob.get(replay_path)).json()
        assert broken['replay_status'] == 'corrupt' and broken['context_evidence'] is None
        assert 'other_chunk_0' not in json.dumps(broken)
        assert (await alice.delete(f'{LIBS}/{kb}/members/{member}')).status_code == 204
        assert (await bob.get(path)).status_code == 404
        assert (await bob.get(replay_path)).status_code == 404


async def test_revoked_during_expansion_stops_before_vector_search(db, retriever, monkeypatch):
    from unittest.mock import Mock
    import config
    from backend.services import chat_service as chat
    from library_support import LIBS, accounts, create, document, grant
    from test_identity_access import BASE

    loop = asyncio.get_running_loop()
    monkeypatch.setattr(config, 'PUBLISHED_COLLECTION', retriever.vectordb.collection_name)
    async with accounts() as (alice, bob):
        kb = await create(alice)
        member = await grant(alice, kb, bob)
        doc, vid = await document(db, kb)
        retriever.vectordb.add(ids=[f'{vid}_chunk_0'], embeddings=[[1.0, 0.0]], documents=['coast'],
                               metadatas=[dict(document_id=doc, version_id=vid, doc_key=vid, seq=0)])

        class Model:
            def generate(self, *args, **kwargs):
                remove = alice.delete(f'{LIBS}/{kb}/members/{member}')
                assert asyncio.run_coroutine_threadsafe(remove, loop).result(10).status_code == 204
                return 'shore\nsea'

        instance = chat.ChatService()
        instance.retriever = retriever
        instance.llm = retriever.llm = Model()
        monkeypatch.setattr(chat, '_chat_service_instance', instance)
        encode = Mock(wraps=retriever.embedder.encode_query)
        monkeypatch.setattr(retriever.embedder, 'encode_query', encode)
        response = await bob.post(BASE + '/chat/stream', json={
            'question': 'coast', 'kb_id': kb, 'enable_hybrid': False, 'enable_multi_query': True})
        assert 'library_access_revoked' in response.text and 'retrieval_results' not in response.text
        encode.assert_not_called()


def _install_hybrid_chat(retriever, monkeypatch, sent):
    from backend.services import chat_service as chat

    class Model:
        def answer_with_citations_stream(self, question, results, context):
            sent.append([row['document'] for row in results])
            yield 'Verified[doc_1]'

    service = chat.ChatService()
    service.retriever = retriever
    service.llm = Model()
    monkeypatch.setattr(chat, '_chat_service_instance', service)


async def _start_hybrid_chat(db, retriever, monkeypatch, alice, bob):
    import config
    from library_support import LIBS, create, document, grant
    from test_identity_access import BASE

    monkeypatch.setattr(config, 'PUBLISHED_COLLECTION', retriever.vectordb.collection_name)
    sent = []
    _install_hybrid_chat(retriever, monkeypatch, sent)
    kb = await create(alice)
    member = await grant(alice, kb, bob)
    doc, vid = await document(db, kb)
    retriever.vectordb.add(
        ids=[f'{vid}_chunk_0'], embeddings=[[1.0, 0.0]], documents=['private coast paragraph'],
        metadatas=[dict(document_id=doc, version_id=vid, doc_key=vid, seq=0, file='coast.pdf')],
    )
    payload = {'kb_id': kb, 'document_ids': [doc], 'enable_hybrid': True,
               'enable_multi_query': False, 'enable_rerank': False}
    response = await bob.post(BASE + '/chat/message', json={**payload, 'question': 'coast'})
    assert response.status_code == 200, response.text
    first = response.json()
    assert sent == [['private coast paragraph']]
    follow_up = {**payload, 'session_id': first['session_id'],
                 'question': 'Please verify the coast paragraph again'}
    return first, follow_up, f'{LIBS}/{kb}/members/{member}', sent


def _stream_error(response):
    assert response.status_code == 200, response.text
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
    kinds = [event['type'] for event in events]
    assert 'retrieval_status' in kinds and kinds[-1] == 'error' and kinds.count('error') == 1
    assert not {'hybrid_search_start', 'retrieval_results', 'retrieval_done', 'generation_start',
                'answer_chunk', 'citations', 'done'}.intersection(kinds)
    return events[-1]['data']


async def _saved_rows(db):
    from sqlalchemy import select
    from backend.db.models import Evidence, Message, Run, RunStep

    # Compare the whole isolated database so a write under a new session also fails.
    async with db.session_scope() as sql:
        rows = {}
        for model in (Run, RunStep, Message, Evidence):
            result = await sql.execute(select(model.__table__).order_by(model.id))
            rows[model.__tablename__] = result.mappings().all()
        return rows


def _inject_bm25_failure(patch, stage, question):
    import jieba

    triggered = []

    def fail(*args, **kwargs):
        triggered.append(stage)
        raise OSError('private BM25 failure: private coast paragraph')

    if stage == 'index':
        patch.setattr('rank_bm25.BM25Okapi', fail)
    elif stage == 'scores':
        patch.setattr('rank_bm25.BM25Okapi.get_scores', fail)
    else:
        cut = jieba.cut_for_search
        target = question if stage == 'query_tokens' else 'private coast paragraph'

        def tokenize(text):
            if text == target:
                fail()
            return cut(text)

        patch.setattr(jieba, 'cut_for_search', tokenize)
    return triggered


async def _assert_failed_attempt(db, before, code, trace=None):
    after = await _saved_rows(db)
    for name in ('messages', 'evidence'):
        assert after[name] == before[name]
    assert after['runs'][:-1] == before['runs']
    assert after['run_steps'][:-2] == before['run_steps']
    run = after['runs'][-1]
    assert run['status'] == 'error' and run['error'] == 'retrieval:' + code
    assert run['session_id'] == before['runs'][0]['session_id']
    if trace is not None:
        assert run['trace_id'] == trace
    scope, registered = after['run_steps'][-2:]
    assert scope['run_id'] == registered['run_id'] == run['id']
    assert scope['state_snapshot'] == before['run_steps'][0]['state_snapshot']
    assert registered['state_snapshot'] == {'follow_up': True, 'library': True}
    return after


async def test_bm25_failures_preserve_existing_chat_across_restart_and_retry(db, retriever, monkeypatch):
    from library_support import accounts
    from test_identity_access import BASE

    async with accounts() as (alice, bob):
        first, follow_up, _, sent = await _start_hybrid_chat(db, retriever, monkeypatch, alice, bob)
        sid = first['session_id']
        history_path = BASE + '/chat/history/' + sid
        before = await _saved_rows(db)
        assert {name: len(rows) for name, rows in before.items()} == {
            'runs': 1, 'run_steps': 3, 'messages': 2, 'evidence': 1,
        }
        original_trace = first['metadata']['trace_id']
        assert before['runs'][0]['trace_id'] == original_trace

        for stage in ('index', 'document_tokens', 'query_tokens', 'scores'):
            with monkeypatch.context() as fault:
                triggered = _inject_bm25_failure(fault, stage, follow_up['question'])
                http = await bob.post(BASE + '/chat/message', json=follow_up)
                assert triggered == [stage]
                assert http.status_code == 502 and http.json()['detail']['code'] == 'retrieval'
                problem = http.json()['detail']
                before = await _assert_failed_attempt(db, before, 'retrieval', problem['trace_id'])
                stream = await bob.post(BASE + '/chat/stream', json=follow_up)
                assert triggered == [stage, stage]
                streamed = _stream_error(stream)
                assert streamed['trace_id'] != problem['trace_id']
                assert {**streamed, 'trace_id': problem['trace_id']} == problem
                before = await _assert_failed_attempt(db, before, 'retrieval', streamed['trace_id'])
                assert 'private coast paragraph' not in http.text + stream.text
                assert len(sent) == 1

        await db.dispose_engine()
        _install_hybrid_chat(retriever, monkeypatch, sent)
        response = await bob.get(history_path)
        assert response.status_code == 200, response.text
        history = response.json()['history']
        assert [(m['role'], m['content']) for m in history] == [
            ('user', 'coast'), ('assistant', first['answer']),
        ]
        assert history[1]['metadata']['trace_id'] == original_trace
        assert await _saved_rows(db) == before

        retry = await bob.post(BASE + '/chat/message', json=follow_up)
        assert retry.status_code == 200, retry.text
        second = retry.json()
        trace = second['metadata']['trace_id']
        assert second['session_id'] == sid and trace != original_trace
        assert sent == [['private coast paragraph'], ['private coast paragraph']]
        after = await _saved_rows(db)
        for name, old_rows in before.items():
            assert after[name][:len(old_rows)] == old_rows
            added = 3 if name == 'run_steps' else 2 if name == 'messages' else 1
            assert len(after[name]) == len(old_rows) + added, name
        run = after['runs'][-1]
        assert (run['session_id'], run['trace_id'], run['status']) == (sid, trace, 'ok')
        for name in ('run_steps', 'messages', 'evidence'):
            assert after[name][-1]['run_id'] == run['id'], name
        assert after['run_steps'][-3]['state_snapshot'] == before['run_steps'][0]['state_snapshot']
        assert after['run_steps'][-1]['node'] == 'context_evidence'
        assert after['run_steps'][-1]['state_snapshot']['context_chunk_ids'] == [
            before['evidence'][0]['chunk_id']
        ]
        assert after['evidence'][-1]['chunk_id'] == before['evidence'][0]['chunk_id']
        assert after['evidence'][-1]['used_in_answer']
        saved = (await bob.get(history_path)).json()['history']
        assert saved[:2] == history
        assert [(m['role'], m['content']) for m in saved[2:]] == [
            ('user', follow_up['question']), ('assistant', second['answer']),
        ]
        assert saved[-1]['metadata']['trace_id'] == trace


@pytest.mark.parametrize('path', ['message', 'stream'])
@pytest.mark.parametrize('code,status', [('library_access_revoked', 404), ('identity_unavailable', 503)])
async def test_bm25_snapshot_get_preserves_access_failure(db, retriever, monkeypatch, path, code, status):
    from backend.services import identity
    from backend.services.retrieval_snapshot import _PublishedView
    from library_support import accounts
    from test_identity_access import BASE

    loop = asyncio.get_running_loop()
    async with accounts() as (alice, bob):
        _, follow_up, removal, sent = await _start_hybrid_chat(db, retriever, monkeypatch, alice, bob)
        before = await _saved_rows(db)
        get = _PublishedView.get
        injected = []

        async def unavailable(*args, **kwargs):
            injected.append('identity_unavailable')
            raise OSError('private identity storage detail')

        def interrupt(view, *args, **kwargs):
            # Only BM25 reads the pinned rows through collection.get() without filters.
            if args or kwargs:
                return get(view, *args, **kwargs)
            if code == 'library_access_revoked':
                response = asyncio.run_coroutine_threadsafe(alice.delete(removal), loop).result(10)
                if response.status_code == 204:
                    injected.append('library_access_revoked')
                return get(view)
            with monkeypatch.context() as fault:
                fault.setattr(identity, 'current_user', unavailable)
                return get(view)

        monkeypatch.setattr(_PublishedView, 'get', interrupt)
        response = await bob.post(BASE + '/chat/' + path, json=follow_up)
        assert injected == [code] and len(sent) == 1
        await _assert_failed_attempt(db, before, code)
        assert 'private identity storage detail' not in response.text
        if path == 'stream':
            assert _stream_error(response)['code'] == code
        else:
            assert (response.status_code, response.json()['detail']) == (status, code)


async def test_vector_filters_before_top_k_and_intersects_category(retriever, versions):
    assert retriever.retrieve("q", top_k=1)[0]["id"] == "staging_chunk_0"
    snapshot = await retrieval_snapshot(retriever)
    assert snapshot.retrieve("q", top_k=1)[0]["id"] == "new_chunk_0"
    assert snapshot.retrieve("q", top_k=1, category_filter="extra")[0]["id"] == "new_chunk_1"
    assert snapshot.retrieve("q", top_k=1, category_filter="absent") == []
    assert retriever.retrieve("q", top_k=1)[0]["id"] == "staging_chunk_0"


async def test_all_read_paths_share_scope_and_expose_no_writes(retriever, versions):
    db = (await retrieval_snapshot(retriever)).vectordb
    assert db.count() == db.get_collection().count() == 3
    rows = db.collection.get()
    assert rows["ids"] == ["new_chunk_0", "new_chunk_1", "new_chunk_2"]
    rows["documents"][0] = "changed"
    rows["metadatas"][0]["version_id"] = "old"
    assert db.get()["documents"][0] == "current"
    assert db.get()["metadatas"][0]["version_id"] == "new"
    assert db.get(ids=[])["ids"] == []
    assert db.get(ids=["old_chunk_0", "new_chunk_1"])["ids"] == ["new_chunk_1"]
    assert db.get(where={"version_id": "old"})["ids"] == []
    assert db.get(where={"category": "extra"}, limit=1)["ids"] == ["new_chunk_1"]
    assert [n["id"] for n in db.get_neighbors("new", 1)] == ["new_chunk_0", "new_chunk_2"]
    assert db.get_neighbors("old", 1) == []
    for view in (db, db.collection, db.get_collection()):
        for name in ("add", "update", "upsert", "delete", "delete_by_file", "client"):
            assert not hasattr(view, name)


async def test_interleaved_equal_size_replacement_keeps_bm25_and_vectors_together(retriever, versions):
    versions.clear()
    versions["old"] = 3
    old = await retrieval_snapshot(retriever)
    assert [r["id"] for r in old._bm25_search("retired")] == ["old_chunk_0"]
    versions.clear()
    versions["new"] = 3
    new = await retrieval_snapshot(retriever)
    versions.clear()

    for snapshot, term, other, version in [(new, "current", "retired", "new"),
                                           (old, "retired", "current", "old")]:
        assert snapshot._bm25_search(other) == []
        hits = snapshot.retrieve_advanced(term, top_k=3, enable_hybrid=True, mode="global",
                                          enable_rerank=False, enable_threshold=False)["results"]
        assert {r["metadata"]["version_id"] for r in hits} == {version}
        assert hits[0]["retrieved_by"] == ["vector", "bm25"]
        assert hits[0]["document"] == term


async def test_empty_catalog_never_reads_chroma(retriever, versions, monkeypatch):
    versions.clear()

    def unexpected(*args, **kwargs):
        pytest.fail("empty version scope reached Chroma")

    for method in ("query", "get", "count"):
        monkeypatch.setattr(type(retriever.vectordb.collection), method, unexpected)
    snapshot = await retrieval_snapshot(retriever)
    db = snapshot.vectordb
    assert snapshot.retrieve("q") == snapshot._bm25_search("staged") == []
    assert db.count() == 0
    assert db.get(ids=["old_chunk_0"])["ids"] == []
    assert db.get_neighbors("new", 1) == []
    result = db.query([[1.0, 0.0], [0.0, 1.0]])
    for key in ("ids", "documents", "metadatas", "distances"):
        assert result[key] == [[], []]


@pytest.mark.parametrize("expected", [
    {"missing": 1}, {"new": 2, "old": 4}, {"new": 4}, {"new": 3, "missing": 0},
])
async def test_incomplete_version_fails_before_retrieval(retriever, versions, expected):
    versions.clear()
    versions.update(expected)
    with pytest.raises(RuntimeError):
        await retrieval_snapshot(retriever)


@pytest.mark.parametrize("damage", ["seq", "id", "text", "doc_key", "total_chunks"])
async def test_matching_count_does_not_hide_corruption(retriever, versions, damage):
    collection = retriever.vectordb.collection
    if damage == "id":
        collection.update(ids=["new_chunk_0"], metadatas=[{"version_id": "hidden"}])
        collection.update(ids=["staging_chunk_0"], metadatas=[{"version_id": "new", "total_chunks": 3}])
    elif damage == "text":
        collection.update(ids=["new_chunk_1"], documents=[" "], embeddings=[[0.0, 1.0]])
    else:
        wrong = {"seq": 0, "doc_key": "old", "total_chunks": 4}
        collection.update(ids=["new_chunk_1"], metadatas=[{damage: wrong[damage]}])
    with pytest.raises(RuntimeError):
        await retrieval_snapshot(retriever)


async def test_multiple_versions_checked_off_event_loop(retriever, versions, monkeypatch):
    versions["old"] = 3
    collection = type(retriever.vectordb.collection)
    get = collection.get
    threads = []

    def track_get(self, *args, **kwargs):
        threads.append(get_ident())
        return get(self, *args, **kwargs)

    monkeypatch.setattr(collection, "get", track_get)
    snapshot = await retrieval_snapshot(retriever)
    assert threads and get_ident() not in threads
    assert snapshot.vectordb.count() == 6
    assert {r["metadata"]["version_id"] for r in snapshot.retrieve("q", top_k=10)} == {"old", "new"}


async def test_models_shared_and_reranker_loaded_lazily_once(retriever, versions, monkeypatch):
    import sentence_transformers

    loaded = []

    def load(model):
        loaded.append(model)
        return object()

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", load)
    first, second = await asyncio.gather(retrieval_snapshot(retriever), retrieval_snapshot(retriever))
    assert first is not second and first is not retriever
    assert first.embedder is retriever.embedder and first.llm is retriever.llm
    assert not loaded
    a, b = await asyncio.gather(asyncio.to_thread(first._load_reranker),
                                asyncio.to_thread(second._load_reranker))
    assert a is b is retriever._load_reranker()
    assert len(loaded) == 1
