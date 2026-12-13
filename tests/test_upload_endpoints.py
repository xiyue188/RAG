"""Upload routes with real multipart requests, isolated files and no model calls."""

import asyncio
import io
import json
import tempfile
import threading
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI, UploadFile

from backend.api import upload
from backend.db.models import Document, DocumentVersion
from backend.repositories import IngestTaskRepository
from backend.services import ingest_service, temp_files


pytestmark = pytest.mark.asyncio
URL = "/api/v1/documents/upload"
TASKS = "/api/v1/documents/tasks/"
TARGET = {"document_id": "doc-1", "expected_version": "v1"}


def files(*names):
    return [("files", (name, b"body", "text/plain")) for name in names]


def events(response):
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    return [json.loads(line.removeprefix("data: ")) for line in response.text.splitlines() if line]


@pytest.fixture
def staging(tmp_path, monkeypatch):
    directory = tmp_path / "staging"
    directory.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(directory))
    return directory


@pytest.fixture
def published(monkeypatch):
    calls = []

    async def stream(self, file_path, filename, category="uploaded", *, document_id=None,
                     expected_version=None, task_id=None):
        calls.append((filename, Path(file_path).read_bytes(), category, document_id,
                      expected_version, task_id))
        yield {"type": "storing_done", "data": {"filename": filename, "chunk_count": 99}}
        if filename == "eof.md":
            return
        if filename == "conflict.md":
            yield {"type": "error", "data": {"message": "stale version"}}
            return
        if filename == "incomplete.md":
            yield {"type": "upload_complete", "data": {"filename": filename, "chunk_count": 3}}
            return
        yield {"type": "upload_complete", "data": {
            "filename": filename, "document_id": "doc-1", "version_id": "v2", "chunk_count": 3,
        }}

    monkeypatch.setattr(upload, "get_ingestion_async", AsyncMock(return_value=object()))
    monkeypatch.setattr(upload.StreamingIngestionAdapter, "ingest_file_stream", stream)
    return calls


@pytest_asyncio.fixture
async def http(staging):
    app = FastAPI()
    app.include_router(upload.router, prefix="/api/v1")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                base_url="http://test") as http:
        yield http


@pytest.fixture
def client(http, published, monkeypatch):
    monkeypatch.setattr(ingest_service, "enqueue", AsyncMock())
    return http


async def test_fastapi_stream_preserves_real_adapter_error(http, staging, monkeypatch):
    # Blank input stops in the actual adapter before any model or vector store is needed.
    monkeypatch.setattr(upload, "get_ingestion_async", AsyncMock(return_value=object()))
    blank = {"files": ("empty.md", b"   ", "text/plain")}
    batch = events(await http.post(URL + "/stream", files=blank))
    assert batch[-1] == {"type": "all_complete", "data": {"total": 1, "success": 0, "failed": 1}}
    assert batch[-2]["type"] == "error"
    error = batch[-2]["data"]
    assert error["filename"] == "empty.md" and error["stage"] == "chunking" and error["message"]
    sync = (await http.post(URL, files=blank)).json()
    assert sync["files"][0]["error"] == error["message"]
    assert not list(staging.iterdir())


@pytest.mark.parametrize("route", ["", "/stream", "/async"])
@pytest.mark.parametrize("params, names", [
    ({"document_id": "doc-1"}, ["a.md"]),
    ({"expected_version": "v1"}, ["a.md"]),
    ({**TARGET, "expected_version": " "}, ["a.md"]),
    (TARGET, ["a.md", "b.md"]),
])
async def test_replacement_requires_one_file_and_both_ids(client, route, params, names, monkeypatch):
    def unexpected_write(*args):
        pytest.fail("invalid replacement was staged")

    monkeypatch.setattr(upload, "write_temp_file", unexpected_write)
    response = await client.post(URL + route, params=params, files=files(*names))
    assert response.status_code == 400


@pytest.mark.parametrize("route", ["", "/stream"])
async def test_replacement_uses_published_version(client, published, staging, route):
    response = await client.post(URL + route, params=TARGET, files=files("a.md"))
    assert published == [("a.md", b"body", "uploaded", "doc-1", "v1", None)]
    assert not list(staging.iterdir())
    if route:
        batch = events(response)
        assert [event["type"] for event in batch] == [
            "upload_start", "storing_done", "upload_complete", "all_complete",
        ]
        assert batch[2]["data"] == {"filename": "a.md", "document_id": "doc-1",
                                     "version_id": "v2", "chunk_count": 3}
    else:
        assert response.status_code == 200
        assert response.json() == {
            "success": True, "files_processed": 1, "files_failed": 0, "total_files": 1,
            "total_chunks": 3, "files": [{"filename": "a.md", "size": 4, "chunks": 3,
                                         "success": True, "error": None,
                                         "document_id": "doc-1", "version_id": "v2"}],
        }


@pytest.mark.parametrize("route", ["", "/stream"])
async def test_progress_without_terminal_and_explicit_error_are_failures(client, staging, route):
    response = await client.post(URL + route, files=files("eof.md", "conflict.md", "ok.md", "x.bin"))
    assert not list(staging.iterdir())
    if route:
        batch = events(response)
        assert batch[-1] == {"type": "all_complete", "data": {"total": 4, "success": 1, "failed": 3}}
        assert batch[-2]["type"] == "file_skipped"
        missing, conflict = [e["data"] for e in batch if e["type"] == "error"]
        assert missing["filename"] == "eof.md" and missing["message"]
        assert conflict["filename"] == "conflict.md" and conflict["message"] == "stale version"
    else:
        body = response.json()
        assert (body["files_processed"], body["files_failed"], body["total_chunks"]) == (1, 3, 3)
        missing, conflict, ok, skipped = body["files"]
        assert not missing["success"] and missing["error"] and missing["chunks"] == 0
        assert conflict["error"] == "stale version"
        assert ok["success"] and not skipped["success"]


@pytest.mark.parametrize("route", ["", "/stream"])
async def test_incomplete_receipt_is_not_success(client, route, staging):
    response = await client.post(URL + route, files=files("incomplete.md"))
    if route:
        batch = events(response)
        assert batch[-2]["type"] == "error"
        assert batch[-1]["data"] == {"total": 1, "success": 0, "failed": 1}
    else:
        assert not response.json()["success"] and response.json()["files"][0]["error"]
    assert not list(staging.iterdir())


def uploads():
    return [UploadFile(io.BytesIO(b"body"), filename=name) for name in ("a.md", "b.md")]


@pytest.mark.parametrize("stop_after", ["upload_start", "storing_done", "upload_complete"])
async def test_closing_stream_reclaims_unstarted_files(staging, published, stop_after):
    response = await upload.upload_documents_stream(uploads())
    async for frame in response.body_iterator:
        if json.loads(frame.removeprefix("data: "))["type"] == stop_after:
            break
    else:
        pytest.fail("missing stop event")
    await response.body_iterator.aclose()
    assert not list(staging.iterdir())
    assert len(published) == (0 if stop_after == "upload_start" else 1)


@pytest.mark.parametrize("disconnect_at", ["http.response.start", "http.response.body"])
async def test_cancelled_http_send_also_cleans_staging(staging, published, disconnect_at):
    response = await upload.upload_documents_stream(uploads())
    sending = asyncio.Event()

    async def send(message):
        if message["type"] == disconnect_at:
            sending.set()
            await asyncio.Event().wait()

    # Older Starlette also runs a receive loop, even if the server advertises ASGI 2.4.
    task = asyncio.create_task(response({"asgi": {"spec_version": "2.4"}}, asyncio.Event().wait, send))
    try:
        await asyncio.wait_for(sending.wait(), timeout=5)
    finally:
        task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not list(staging.iterdir())
    assert not published


async def test_asgi_disconnect_after_first_publication(staging, published):
    response = await upload.upload_documents_stream(uploads())
    completed = asyncio.Event()

    async def receive():
        await completed.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if b'"upload_complete"' in message.get("body", b""):
            completed.set()
            await asyncio.Event().wait()

    await asyncio.wait_for(response({"asgi": {"spec_version": "2.3"}}, receive, send), timeout=5)
    assert [call[0] for call in published] == ["a.md"]
    assert not list(staging.iterdir())


async def test_stream_init_failure_reports_each_file_and_cleans_staging(client, staging, monkeypatch):
    monkeypatch.setattr(upload, "get_ingestion_async", AsyncMock(side_effect=RuntimeError("private")))
    batch = events(await client.post(URL + "/stream", files=files("a.md", "b.md")))
    assert [e["type"] for e in batch] == ["upload_start", "error", "error", "all_complete"]
    assert batch[-1]["data"] == {"total": 2, "success": 0, "failed": 2}
    assert "private" not in str(batch)
    assert not list(staging.iterdir())


async def test_second_stage_failure_keeps_other_files(client, staging, monkeypatch, published):
    def write(content, suffix):
        if suffix == ".txt":
            raise OSError("disk full")
        return temp_files.write_temp_file(content, suffix)

    monkeypatch.setattr(upload, "write_temp_file", write)
    batch = events(await client.post(URL + "/stream", files=files("a.md", "b.txt", "c.md")))
    assert [call[0] for call in published] == ["a.md", "c.md"]
    assert [e["data"]["filename"] for e in batch if e["type"] == "error"] == ["b.txt"]
    assert batch[-1]["data"] == {"total": 3, "success": 2, "failed": 1}
    assert not list(staging.iterdir())


async def test_failed_disk_write_reclaims_partial_file(client, staging, monkeypatch):
    partial = tempfile.NamedTemporaryFile(delete=False)
    partial.write(b"part")
    partial.write = Mock(side_effect=OSError("disk full"))
    monkeypatch.setattr(tempfile, "NamedTemporaryFile", lambda **kwargs: partial)
    batch = events(await client.post(URL + "/stream", files=files("a.md")))
    assert batch[-2]["type"] == "error"
    assert not list(staging.iterdir())


async def test_cancel_while_second_write_is_in_flight(staging, monkeypatch):
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()

    def write(content, suffix):
        path = temp_files.write_temp_file(content, suffix)
        if len(list(staging.iterdir())) == 2:
            loop.call_soon_threadsafe(started.set)
            release.wait(timeout=5)
        return path

    monkeypatch.setattr(upload, "write_temp_file", write)
    task = asyncio.create_task(upload.upload_documents_stream(uploads()))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not list(staging.iterdir())


async def test_async_hands_off_only_after_enqueue(http, db, staging, monkeypatch):
    queue = asyncio.Queue()
    monkeypatch.setattr(ingest_service, "_queue", queue)
    response = await http.post(URL + "/async", params=TARGET, files=files("a.md"))
    assert response.status_code == 202
    task, = response.json()["tasks"]
    path, = staging.iterdir()
    assert path.read_bytes() == b"body"
    assert task["status"] == "pending" and task["error"] is None
    assert queue.get_nowait() == (task["task_id"], str(path), "a.md", "uploaded", "doc-1", "v1")


async def test_failed_enqueue_is_queryable_after_reopen_and_next_file_runs(client, db, staging):
    ingest_service.enqueue.side_effect = [RuntimeError("private"), None]
    response = await client.post(URL + "/async", files=files("bad.md", "ok.md"))
    assert response.status_code == 202
    failed, pending = response.json()["tasks"]
    assert failed["status"] == "error" and failed["task_id"] and failed["error"]
    assert "private" not in failed["error"]
    assert pending["status"] == "pending"
    assert list(staging.iterdir()) == [Path(ingest_service.enqueue.await_args.args[1])]
    await db.dispose_engine()
    for item in (failed, pending):
        saved = await client.get(TASKS + item["task_id"])
        assert saved.status_code == 200
        assert item.items() <= saved.json().items()
        assert saved.json()["document_id"] is None and saved.json()["version_id"] is None


async def test_create_failure_cleans_file_without_exposing_phantom_task(client, db, staging, monkeypatch):
    monkeypatch.setattr(IngestTaskRepository, "create", AsyncMock(side_effect=RuntimeError("private")))
    response = await client.post(URL + "/async", files=files("bad.md"))
    result, = response.json()["tasks"]
    assert result["status"] == "error" and result["task_id"] is None
    assert not list(staging.iterdir())
    ingest_service.enqueue.assert_not_awaited()


async def test_cancel_before_handoff_fails_the_saved_task(client, db, staging):
    ingest_service.enqueue.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await client.post(URL + "/async", files=files("a.md"))
    task_id = ingest_service.enqueue.await_args.args[0]
    saved = await client.get(TASKS + task_id)
    assert saved.json()["status"] == "error"
    assert not list(staging.iterdir())


@pytest.mark.parametrize("task_id, doc_id, version_id", [
    ("old", "doc-1", "v1"), ("new", "doc-1", "v2"), ("legacy", None, None),
])
async def test_task_returns_its_own_version_even_after_retirement(http, db, task_id, doc_id, version_id):
    async with db.session_scope() as session:
        session.add(Document(id="doc-1", kb_id="local", filename="a.md"))
        repo = IngestTaskRepository(session)
        for name in ("old", "new", "legacy"):
            await repo.create(filename="a.md", size_bytes=4, task_id=name)
            await repo.mark_running(name)
            await repo.mark_done(name, chunk_count=1)
        for name, version, active in [("old", "v1", False), ("new", "v2", True)]:
            session.add(DocumentVersion(id=version, document_id="doc-1", task_id=name,
                                        active=active, source_sha256="a" * 64,
                                        collection_name="test", chunk_count=1))
    await db.dispose_engine()
    response = await http.get(TASKS + task_id)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "done" and data["chunk_count"] == 1
    assert (data["document_id"], data["version_id"]) == (doc_id, version_id)
