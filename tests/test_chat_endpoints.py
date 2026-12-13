"""Process-local HTTP and SSE checks. Never initialize a model or a real service."""

import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI, HTTPException

from backend.api import routes, sse
from backend.schemas import QueryRequest
from backend.services import chat_service as service


pytestmark = pytest.mark.asyncio
BASE = "/api/v1/chat"
PRIVATE = "internal-only-diagnostic"
QUESTION = {"question": "Which section?", "enable_rerank": True, "enable_hybrid": False}
CHUNK = {"type": "answer_chunk", "data": {"content": "partial"}}
DONE = {"type": "done", "data": {"success": True, "trace_id": "trace-42", "source": "documents"}}
ERROR = {"type": "error", "data": {"code": "generation_failed", "message": "生成中断"}}
CITATION = {
    "number": 2, "chunk_id": "v1_chunk_9", "doc_id": "doc_3", "file": "policy.md",
    "category": "uploaded", "content": "section", "relevance": 0.0,
}


class ScriptedChat:
    def __init__(self):
        self.events = []
        self.closed = False
        self.requests = []

    ensure_session_id = staticmethod(service.ChatService.ensure_session_id)

    async def answer_stream(self, session_id, question, use_retrieval=True, enable_multi_query=True,
                            enable_rerank=False, enable_hybrid=True, enable_citation=True):
        self.requests.append((session_id, question, use_retrieval, enable_multi_query,
                              enable_rerank, enable_hybrid, enable_citation))
        try:
            for event in self.events:
                if isinstance(event, Exception):
                    raise event
                yield event
        finally:
            self.closed = True


@pytest.fixture
def chat(monkeypatch):
    stub = ScriptedChat()
    monkeypatch.setattr(service, "_chat_service_instance", stub)
    return stub


@pytest_asyncio.fixture
async def client(chat):
    app = FastAPI()
    app.include_router(routes.router, prefix="/api/v1")
    app.include_router(sse.router, prefix="/api/v1")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
        yield http


def frames(response):
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text.endswith("\n\n")
    return [json.loads(frame.removeprefix("data: ")) for frame in response.text.split("\n\n") if frame]


@pytest.mark.parametrize("source", ["documents", "general", "disabled"])
async def test_http_and_both_stream_routes_return_the_same_confirmed_answer(chat, client, source):
    metadata = {"trace_id": "trace-42", "source": source}
    receipt = {"success": True, **metadata}
    request = {**QUESTION, "session_id": "s1", "use_retrieval": source != "disabled"}
    citations = [CITATION] if source == "documents" else []
    chat.events = [
        {"type": "connected", "data": {"session_id": "s1"}},
        {"type": "resolved", "data": {"resolved": "section?"}},
        {"type": "answer_chunk", "data": {"content": "A"}},
    ]
    if citations:
        chat.events.extend([
            {"type": "answer_chunk", "data": {"content": "[2]"}},
            {"type": "citations", "data": {"citations": citations}},
        ])
    chat.events.append({"type": "done", "data": {**receipt, "full_prompt": PRIVATE, "run_id": 5}})
    http = await client.post(BASE + "/message", json=request)
    assert http.status_code == 200
    body = http.json()
    assert body["answer"] == ("A[2]" if citations else "A") and body["resolved_question"] == "section?"
    assert body["citations"] == citations
    assert body["metadata"] == metadata
    for response in (await client.post(BASE + "/stream", json=request),
                     await client.get(BASE + "/stream-get", params=request)):
        assert PRIVATE not in response.text
        assert frames(response) == [*chat.events[:-1], {"type": "done", "data": receipt}]
    assert chat.requests == [("s1", "Which section?", source != "disabled", True, True, False, True)] * 3


@pytest.mark.parametrize("events", [
    pytest.param([CHUNK, ERROR], id="partial-error"),
    pytest.param([CHUNK], id="bare-eof"),
    pytest.param([DONE], id="empty"),
    pytest.param([{"type": "answer_chunk", "data": {"content": " \n\t"}}, DONE], id="blank"),
    pytest.param([CHUNK, DONE, DONE], id="duplicate-done"),
    pytest.param([CHUNK, DONE, ERROR], id="done-error"),
    pytest.param([ERROR, DONE], id="error-done"),
    pytest.param([ERROR, ERROR], id="duplicate-error"),
    pytest.param([CHUNK, DONE, CHUNK], id="late-text"),
    pytest.param([CHUNK, {"type": "done", "data": {"success": True}}], id="no-metadata"),
    *[pytest.param([CHUNK, {"type": "done", "data": {**DONE["data"], key: value}}], id=label)
      for label, key, value in [("negative", "success", False), ("truthy", "success", 1),
                                ("trace-type", "trace_id", 5), ("trace-blank", "trace_id", " "),
                                ("unknown-source", "source", "unknown")]],
])
async def test_only_one_valid_final_done_can_confirm_nonblank_text(chat, client, events):
    chat.events = events
    http = await client.post(BASE + "/message", json=QUESTION)
    assert 500 <= http.status_code < 600
    assert "partial" not in http.text and "answer" not in http.json()
    stream = frames(await client.post(BASE + "/stream", json=QUESTION))
    assert [e["type"] for e in stream if e["type"] in ("done", "error")] == ["error"]
    assert stream[-1]["type"] == "error"
    assert stream[-1]["data"]["code"] and stream[-1]["data"]["message"]
    if events[0] == CHUNK:
        assert stream[0] == CHUNK


async def test_controlled_error_keeps_code_and_message_only(chat, client):
    chat.events = [CHUNK, {"type": "error", "data": {**ERROR["data"], "detail": PRIVATE}}]
    http = await client.post(BASE + "/message", json=QUESTION)
    assert http.status_code >= 500 and http.json() == {"detail": ERROR["data"]}
    stream = frames(await client.get(BASE + "/stream-get", params=QUESTION))
    assert stream == [CHUNK, ERROR]


async def test_service_initialization_failure_is_not_a_public_http_exception(client, monkeypatch, caplog):
    def unavailable():
        raise HTTPException(status_code=500, detail=PRIVATE)

    monkeypatch.setattr(service, "get_chat_service", unavailable)
    http = await client.post(BASE + "/message", json=QUESTION)
    stream = await client.post(BASE + "/stream", json=QUESTION)
    assert http.status_code >= 500
    assert PRIVATE not in http.text + stream.text + caplog.text
    error, = frames(stream)
    assert error["type"] == "error" and set(error["data"]) == {"code", "message"}


async def test_retrieval_results_keep_public_scores_without_nested_diagnostics(chat, client):
    row = {"rank": 1, "file": "policy.md", "category": "uploaded", "relevance": 0.0,
           "relevance_basis": "cosine", "cosine_distance": 2.0, "rrf_score": 0.01,
           "retrieved_by": ["vector"]}
    data = {"total": 1, "method": "hybrid", "results": [{**row, "full_prompt": PRIVATE, "detail": PRIVATE}]}
    chat.events = [{"type": "retrieval_results", "data": data}, CHUNK, DONE]
    events = frames(await client.post(BASE + "/stream", json=QUESTION))
    assert events == [{"type": "retrieval_results", "data": {**data, "results": [row]}}, CHUNK, DONE]


@pytest.mark.parametrize("prefix", [[], [CHUNK], [CHUNK, DONE]])
async def test_stream_exceptions_never_escape_or_follow_a_success(chat, client, caplog, prefix):
    chat.events = [*prefix, RuntimeError(PRIVATE)]
    http = await client.post(BASE + "/message", json=QUESTION)
    stream = await client.post(BASE + "/stream", json=QUESTION)
    assert http.status_code >= 500
    assert PRIVATE not in http.text + stream.text + caplog.text
    events = frames(stream)
    assert [event["type"] for event in events if event["type"] in ("done", "error")] == ["error"]
    assert set(events[-1]["data"]) == {"message", "code"}


async def test_private_fields_and_legacy_error_are_not_forwarded(chat, client):
    chat.events = [
        {"type": "_metadata", "data": {"full_prompt": PRIVATE}},
        {"type": "generation_start", "data": {"num_docs": 1, "prompt": PRIVATE}},
        {"type": "answer_chunk", "data": {"content": "partial", "full_prompt": PRIVATE}},
        {"type": "error", "data": {"message": PRIVATE, "error_type": "ValueError", "detail": PRIVATE}},
    ]
    response = await client.post(BASE + "/stream", json=QUESTION)
    assert PRIVATE not in response.text
    events = frames(response)
    assert [e["type"] for e in events] == ["generation_start", "answer_chunk", "error"]
    assert events[1] == CHUNK


@pytest.mark.parametrize("method, path, operation", [
    ("GET", "/history/s1", "get_session_history"), ("DELETE", "/session/s1", "clear_session"),
])
async def test_history_failures_are_not_empty_success_or_raw_exceptions(chat, client, caplog,
                                                                      method, path, operation):
    setattr(chat, operation, AsyncMock(side_effect=RuntimeError(PRIVATE)))
    response = await client.request(method, BASE + path)
    assert response.status_code >= 500
    assert PRIVATE not in response.text + caplog.text


async def test_close_after_first_chunk_closes_service_immediately(chat):
    chat.events = [CHUNK, DONE]
    response = await sse.chat_stream_post(QueryRequest(**QUESTION))
    body = response.body_iterator
    assert json.loads((await anext(body)).removeprefix("data: ")) == CHUNK
    assert not chat.closed
    await body.aclose()
    assert chat.closed


async def test_cancel_while_confirming_done_never_sends_a_terminal(chat):
    waiting = asyncio.Event()

    async def stream(**kwargs):
        try:
            yield CHUNK
            yield DONE
            waiting.set()
            await asyncio.Event().wait()
        finally:
            chat.closed = True

    chat.answer_stream = stream
    body = (await sse.chat_stream_get(**QUESTION)).body_iterator
    assert json.loads((await anext(body)).removeprefix("data: ")) == CHUNK
    pending = asyncio.create_task(anext(body))
    await asyncio.wait_for(waiting.wait(), timeout=5)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert chat.closed


async def test_close_does_not_emit_an_error_when_upstream_cleanup_fails(chat, caplog):
    async def stream(**kwargs):
        try:
            yield CHUNK
        finally:
            chat.closed = True
            raise RuntimeError(PRIVATE)

    chat.answer_stream = stream
    body = (await sse.chat_stream_post(QueryRequest(**QUESTION))).body_iterator
    await anext(body)
    await body.aclose()
    assert chat.closed and PRIVATE not in caplog.text


async def test_disconnect_during_send_closes_stream_without_confirming(chat):
    chat.events = [CHUNK, DONE]
    response = await sse.chat_stream_post(QueryRequest(**QUESTION))
    sending = asyncio.Event()
    sent = []

    async def receive():
        await sending.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message.get("body"):
            sent.append(json.loads(message["body"].removeprefix(b"data: ")))
            sending.set()
            await asyncio.Event().wait()

    await asyncio.wait_for(response({"asgi": {"spec_version": "2.3"}}, receive, send), timeout=5)
    assert sent == [CHUNK] and chat.closed
