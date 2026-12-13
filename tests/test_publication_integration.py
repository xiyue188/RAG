"""Offline multipart publication through the real routers, queue, SQL and Chroma."""

import asyncio
import json
import tempfile
from hashlib import sha256

import httpx
import pytest
import pytest_asyncio
from chromadb.segment import SegmentManager, VectorReader
from chromadb.telemetry.product.posthog import Posthog
from fastapi import FastAPI
from sqlalchemy import select

import config
from backend.api import routes, sse, upload
from backend.db.models import DocumentVersion, IngestTask
from backend.services import document_service, ingest_service
from backend.services.retrieval_snapshot import retrieval_snapshot
from rag import Retriever, VectorDB


pytestmark = pytest.mark.asyncio
DOCS = "/api/v1/documents"
UPLOAD = DOCS + "/upload"
NAME = "policy.md"


class _Vectors:
    model_name = "tiny_2d"

    def encode_documents(self, texts, *, to_list):
        assert to_list is True
        # The retired seed always outranks its successors in an unscoped query.
        vectors = {"seed\n": [1.0, 0.0], "# middle\n": [0.0, 1.0], "# tail": [-1.0, 0.0]}
        return [vectors.get(text, [0.8, 0.6]) for text in texts]

    def encode_query(self, query, *, to_list):
        assert to_list is True
        return [1.0, 0.0]


def _vector_segment(store):
    manager = store.client._system.instance(SegmentManager)
    return manager.get_segment(store.collection.id, VectorReader)


@pytest.fixture
def retriever(tmp_path, monkeypatch):
    monkeypatch.setattr(Posthog, "capture", lambda self, event: None)
    monkeypatch.setattr(config, "PUBLISHED_COLLECTION", "tiny_2d__published")
    store = VectorDB(db_path=str(tmp_path / "chroma"), collection_name=config.PUBLISHED_COLLECTION)
    try:
        monkeypatch.setattr(document_service, "_vectordb", store)
        monkeypatch.setattr(document_service, "_document_service", None)
        monkeypatch.setattr(document_service, "_ingestion", None)
        monkeypatch.setattr(document_service, "Embedder", _Vectors)
        yield Retriever(store, _Vectors())
    finally:
        # Chroma 0.4.22 keeps the HNSW handles open on Windows after stop().
        try:
            if store.collection is not None:
                _vector_segment(store).close_persistent_index()
        finally:
            store.client._system.stop()


@pytest_asyncio.fixture
async def client(db, redis_disabled, retriever, tmp_path, monkeypatch):
    staging = tmp_path / "staging"
    staging.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(staging))
    for name in ("_queue", "_worker_task", "_sweeper_task"):
        monkeypatch.setattr(ingest_service, name, None)
    app = FastAPI()
    app.include_router(routes.router, prefix="/api/v1")
    app.include_router(upload.router, prefix="/api/v1")
    app.include_router(sse.router, prefix="/api/v1")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
        try:
            yield http
        finally:
            await ingest_service.stop()
    assert not list(staging.glob("*.md"))


def _files(word):
    # Three sections give a unique keyword a positive BM25 score even with one file.
    return {"files": (NAME, f"{word}\n# middle\n# tail".encode(), "text/markdown")}


def _target(receipt):
    return {"document_id": receipt["document_id"], "expected_version": receipt["version_id"]}


async def _sync(client, word, target=None):
    response = await client.post(UPLOAD, params=target, files=_files(word))
    assert response.status_code == 200
    body = response.json()
    item, = body["files"]
    assert body["success"] and item["success"], body
    assert item["filename"] == NAME and item["chunks"] == body["total_chunks"] == 3
    return item


async def _stream(client, word, target, *, success=True):
    async with client.stream("POST", UPLOAD + "/stream", params=target, files=_files(word)) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        lines = [line async for line in response.aiter_lines()]
    assert lines[1::2] == [""] * len(lines[::2])
    assert all(line.startswith("data:") for line in lines[::2])
    events = [json.loads(line.removeprefix("data:")) for line in lines[::2]]
    kinds = [event["type"] for event in events]
    assert kinds[0] == "upload_start" and kinds[-1] == "all_complete"
    assert kinds.count("all_complete") == 1
    assert events[-1]["data"] == {"total": 1, "success": int(success), "failed": int(not success)}
    terminal, = [event for event in events if event["type"] in ("upload_complete", "error")]
    assert terminal["type"] == ("upload_complete" if success else "error"), terminal
    receipt = terminal["data"]
    assert receipt["filename"] == NAME
    if success:
        assert receipt["chunk_count"] == 3
    else:
        assert receipt["message"]
    return receipt


async def _enqueue(client, word, target):
    response = await client.post(UPLOAD + "/async", params=target, files=_files(word))
    assert response.status_code == 202
    task, = response.json()["tasks"]
    assert task["status"] == "pending" and task["task_id"] and task["error"] is None, task
    pending = await client.get(f"{DOCS}/tasks/{task['task_id']}")
    assert pending.status_code == 200 and task.items() <= pending.json().items()
    assert pending.json()["document_id"] is pending.json()["version_id"] is None
    return task["task_id"]


async def _execute_and_reopen(client, db, task_id, status):
    await ingest_service.start()
    try:
        await asyncio.wait_for(ingest_service._get_queue().join(), timeout=10)
    finally:
        await ingest_service.stop()
    await db.dispose_engine()
    response = await client.get(f"{DOCS}/tasks/{task_id}")
    assert response.status_code == 200
    result = response.json()
    async with db.session_scope() as session:
        saved = await session.get(IngestTask, task_id)
    assert result["task_id"] == saved.id == task_id
    assert result["filename"] == saved.filename == NAME
    assert result["status"] == saved.status == status, result
    assert result["chunk_count"] == saved.chunk_count == (3 if status == "done" else None)
    assert result["error"] == saved.error
    assert saved.finished_at is not None
    assert result["finished_at"] == saved.finished_at.isoformat()
    return result


async def _visible(client, retriever, word, *, hidden=()):
    listing = await client.get(DOCS, params={"include_chunks": True})
    assert listing.status_code == 200 and listing.json()["total"] == 1
    doc, = listing.json()["documents"]
    assert doc["file"] == NAME and doc["chunk_count"] == 3
    version = doc["version_id"]
    preview = await client.get(f"{DOCS}/{NAME}/chunks", params={"expected_version": version})
    assert preview.status_code == 200
    chunks = doc["chunks"]
    assert preview.json() == chunks
    assert [c["content"] for c in chunks] == [word + "\n", "# middle\n", "# tail"]
    assert [(c["id"], c["index"]) for c in chunks] == [(f"{version}_chunk_{i}", i) for i in range(3)]

    snapshot = await retrieval_snapshot(retriever)
    vector, = snapshot.retrieve(word, top_k=1)
    keyword, = snapshot._bm25_search(word)
    for hit in (vector, keyword):
        assert hit["id"] == chunks[0]["id"] and hit["document"] == word + "\n"
        assert hit["metadata"]["document_id"] == doc["document_id"]
        assert hit["metadata"]["version_id"] == version
    for term in hidden:
        assert snapshot._bm25_search(term) == []
    return doc


async def test_same_name_replacements_keep_http_sql_and_retrieval_in_sync(client, db, retriever):
    seed = await _sync(client, "seed")
    assert _target(await _visible(client, retriever, "seed")) == _target(seed)
    direct = await _sync(client, "direct", _target(seed))
    assert _target(await _visible(client, retriever, "direct", hidden=["seed"])) == _target(direct)
    streamed = await _stream(client, "streamed", _target(direct))
    task_id = await _enqueue(client, "queued", _target(streamed))
    # Acceptance is not publication. The stream's version must still be visible.
    pending = await _visible(client, retriever, "streamed", hidden=["seed", "direct", "queued"])
    assert _target(pending) == _target(streamed)
    task = await _execute_and_reopen(client, db, task_id, "done")
    assert task["error"] is None
    current = await _visible(client, retriever, "queued", hidden=["seed", "direct", "streamed"])
    assert _target(task) == _target(current)

    receipts = [seed, direct, streamed, current]
    assert {r["document_id"] for r in receipts} == {seed["document_id"]}
    assert len({r["version_id"] for r in receipts}) == 4
    async with db.session_scope() as session:
        versions = {v.id: v for v in await session.scalars(select(DocumentVersion))}
    assert versions.keys() == {r["version_id"] for r in receipts}
    for receipt, word in zip(receipts, ("seed", "direct", "streamed", "queued"), strict=True):
        version = versions[receipt["version_id"]]
        assert version.document_id == seed["document_id"] and version.chunk_count == 3
        assert version.active == (word == "queued")
        assert version.task_id == (task_id if word == "queued" else None)
        original = (config.ORIGINALS_DIR / version.id).read_bytes()
        assert original == f"{word}\n# middle\n# tail".encode()
        assert version.source_sha256 == sha256(original).hexdigest()
        old = retriever.vectordb.get(ids=[f"{version.id}_chunk_0"])
        assert old["documents"] == [word + "\n"]
    assert retriever.retrieve("queued", top_k=1)[0]["metadata"]["version_id"] == seed["version_id"]


async def test_queued_replacement_becomes_stale_before_worker_runs(client, db, retriever):
    seed = await _sync(client, "seed")
    target = _target(seed)
    task_id = await _enqueue(client, "late", target)
    winner = await _stream(client, "winner", target)
    task = await _execute_and_reopen(client, db, task_id, "error")
    assert task["error"]
    assert task["document_id"] is task["version_id"] is None

    rejected = await client.post(UPLOAD, params=target, files=_files("late"))
    assert rejected.status_code == 200 and not rejected.json()["success"]
    failed, = rejected.json()["files"]
    assert not failed["success"] and failed["chunks"] == 0
    error = await _stream(client, "late", target, success=False)
    assert failed["error"] == error["message"] == task["error"]
    for method, suffix in [("GET", "/chunks"), ("DELETE", "")]:
        response = await client.request(method, f"{DOCS}/{NAME}{suffix}",
                                        params={"expected_version": seed["version_id"]})
        assert response.status_code == 409

    await db.dispose_engine()
    async with db.session_scope() as session:
        versions = (await session.scalars(select(DocumentVersion))).all()
    assert {v.id: (v.active, v.task_id) for v in versions} == {
        seed["version_id"]: (False, None), winner["version_id"]: (True, None),
    }
    current = await _visible(client, retriever, "winner", hidden=["seed", "late"])
    assert _target(current) == _target(winner)


async def test_metadata_without_vectors_cannot_replace_active_version(client, db, retriever, monkeypatch):
    seed = await _sync(client, "seed")
    store = retriever.vectordb

    def fail_index(n, dim):
        raise OSError("simulated HNSW write failure")

    # Leave Chroma's consumer intact: it logs the vector error but still stores metadata.
    with monkeypatch.context() as fault:
        fault.setattr(_vector_segment(store), "_ensure_index", fail_index)
        response = await client.post(UPLOAD, params=_target(seed), files=_files("broken"))

    staged = store.collection.get(where={"version_id": {"$ne": seed["version_id"]}},
                                  include=["documents", "metadatas", "embeddings"])
    assert len(staged["ids"]) == len(staged["metadatas"]) == 3
    assert "broken\n" in staged["documents"]
    assert staged["embeddings"] == []
    await db.dispose_engine()
    async with db.session_scope() as session:
        versions = (await session.scalars(select(DocumentVersion))).all()
    assert {v.id: v.active for v in versions} == {seed["version_id"]: True}, response.json()
    assert response.status_code == 200 and not response.json()["success"]
    failed, = response.json()["files"]
    assert not failed["success"] and failed["error"] and failed["chunks"] == 0
    current = await _visible(client, retriever, "seed", hidden=["broken"])
    assert _target(current) == _target(seed)


async def test_upload_answer_sse_http_and_reopen_share_evidence(client, db, monkeypatch):
    from backend.services import chat_service as chat
    from backend.repositories import RunRepository
    from rag.llm import LLMClient

    class OfflineModel(LLMClient):
        def __init__(self):
            pass

        def stream_generate(self, prompt, *args, **kwargs):
            assert 'seed' in prompt and '[doc_1]' in prompt
            yield 'answer[doc_'
            yield '1][doc_1]'

    monkeypatch.setattr(chat, '_chat_service_instance', None)
    monkeypatch.setattr(chat, 'Embedder', _Vectors)
    monkeypatch.setattr(chat, 'LLMClient', OfflineModel)
    receipt = await _sync(client, 'seed')
    key = receipt['version_id'] + '_chunk_0'
    base = '/api/v1/chat/'
    traces = set()
    for method in ('message', 'stream'):
        response = await client.post(base + method, json=dict(question='seed', session_id=method,
            enable_multi_query=False, enable_hybrid=False, enable_rerank=False))
        assert response.status_code == 200, response.text
        if method == 'message':
            result = response.json()
            text, sources, meta = result['answer'], result['citations'], result['metadata']
        else:
            events = [json.loads(line[6:]) for line in response.text.splitlines() if line]
            assert events[-1]['type'] == 'done', events
            meta = events[-1]['data']
            text = ''.join(e['data']['content'] for e in events if e['type'] == 'answer_chunk')
            sources, = [e['data']['citations'] for e in events if e['type'] == 'citations']
        assert text == 'answer[1][1]' and meta['source'] == 'documents'
        assert [(c['number'], c['chunk_id']) for c in sources] == [(1, key)]
        traces.add(meta['trace_id'])
        await db.dispose_engine()
        monkeypatch.setattr(chat, '_chat_service_instance', None)
        history = (await client.get(base + 'history/' + method)).json()['history']
        assert history[1]['content'] == text and history[1]['metadata']['trace_id'] == meta['trace_id']
        async with db.session_scope() as session:
            run = await RunRepository(session).get_by_trace(meta['trace_id'])
            assert [e.chunk_id for e in run.evidence if e.used_in_answer] == [key]
    assert len(traces) == 2
