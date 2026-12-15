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
from backend.services import chat_service as service, identity, libraries


pytestmark = pytest.mark.asyncio
BASE = "/api/v1/chat"
PRIVATE = "internal-only-diagnostic"
QUESTION = {"question": "Which section?", "enable_rerank": True, "enable_hybrid": False}
FOLLOW_UP = {**QUESTION, "session_id": "s1"}
ACCEPTED = {"type": "connected", "data": {"session_id": "s1", "trace_id": "trace-42"}}
CHUNK = {"type": "answer_chunk", "data": {"content": "partial"}}
DONE = {"type": "done", "data": {"success": True, "trace_id": "trace-42", "source": "documents"}}
ERROR = {"type": "error", "data": {"code": "generation_failed", "message": "生成中断"}}
REGISTRATION = {"type": "error", "data": {
    "code": "registration", "message": "问答未确认受理，请稍后重试", "trace_id": "trace-42",
}}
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
                            enable_rerank=False, enable_hybrid=True, enable_citation=True, *,
                            still_authorized=None):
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


async def test_public_citations_keep_occurrences_and_locator(chat, client):
    citation = {
        **CITATION,
        "occurrences": [{"number": 2, "answer_offset": 1}],
        "locator": {
            "document_id": "doc-3", "version_id": "v1", "chunk_id": "v1_chunk_9",
            "seq": 9, "char_start": 18, "char_end": 25,
        },
    }
    chat.events = [
        {"type": "connected", "data": {"session_id": "s1", "trace_id": "trace-42"}},
        {"type": "answer_chunk", "data": {"content": "A[2]"}},
        {"type": "citations", "data": {"citations": [citation]}},
        {"type": "done", "data": {"success": True, "trace_id": "trace-42", "source": "documents"}},
    ]

    response = await client.post(BASE + "/message", json={**QUESTION, "session_id": "s1"})
    assert response.status_code == 200
    assert response.json()["citations"][0]["occurrences"] == [{"number": 2, "answer_offset": 1}]
    assert response.json()["citations"][0]["locator"]["version_id"] == "v1"

    stream = await client.post(BASE + "/stream", json={**QUESTION, "session_id": "s1"})
    citations = next(event for event in frames(stream) if event["type"] == "citations")
    assert citations["data"]["citations"][0]["locator"]["chunk_id"] == "v1_chunk_9"


async def test_accepted_trace_is_public_from_connected_through_confirmation(chat, client):
    chat.events = [
        {"type": "connected", "data": {**ACCEPTED["data"], "run_id": 9, "detail": PRIVATE}},
        CHUNK, DONE,
    ]
    http = await client.post(BASE + "/message", json=FOLLOW_UP)
    assert http.status_code == 200 and http.json()["metadata"]["trace_id"] == "trace-42"
    for response in (await client.post(BASE + "/stream", json=FOLLOW_UP),
                     await client.get(BASE + "/stream-get", params=FOLLOW_UP)):
        assert frames(response) == [ACCEPTED, CHUNK, DONE]


@pytest.mark.parametrize("trace", [{}, {"trace_id": "trace-42"}])
async def test_accepted_failure_keeps_the_trace_even_when_service_omits_it(chat, client, trace):
    chat.events = [ACCEPTED, {"type": "error", "data": {**ERROR["data"], **trace, "detail": PRIVATE}}]
    expected = {**ERROR["data"], "trace_id": "trace-42"}
    http = await client.post(BASE + "/message", json=FOLLOW_UP)
    assert http.status_code == 502 and http.json() == {"detail": expected}
    assert frames(await client.post(BASE + "/stream", json=FOLLOW_UP)) == [
        ACCEPTED, {"type": "error", "data": expected},
    ]


@pytest.mark.parametrize("tail", [
    pytest.param([ACCEPTED, CHUNK, DONE], id="repeated-connected"),
    pytest.param([{"type": "connected", "data": {"session_id": "s1", "trace_id": "other"}}, DONE],
                 id="switched-connected"),
    pytest.param([{"type": "answer_chunk", "data": {"content": PRIVATE, "trace_id": "other"}}, DONE],
                 id="foreign-chunk"),
    pytest.param([{"type": "done", "data": {**DONE["data"], "trace_id": "other"}}], id="foreign-done"),
    pytest.param([{"type": "done", "data": {**DONE["data"], "session_id": "other"}}], id="wrong-session"),
    pytest.param([{"type": "done", "data": {"success": True, "source": "documents"}}], id="missing-trace"),
    pytest.param([{"type": "error", "data": {**ERROR["data"], "trace_id": "other", "message": PRIVATE}}],
                 id="foreign-error"),
    pytest.param([{"type": "error", "data": {"message": PRIVATE}}], id="raw-error"),
    pytest.param([], id="bare-eof"),
    pytest.param([DONE, DONE], id="duplicate-terminal"),
    pytest.param([RuntimeError(PRIVATE)], id="interrupted"),
    pytest.param([DONE, RuntimeError(PRIVATE)], id="failed-cleanup"),
])
async def test_invalid_receipt_only_retains_the_original_accepted_trace(chat, client, caplog, tail):
    chat.events = [ACCEPTED, CHUNK, *tail]
    http = await client.post(BASE + "/message", json=FOLLOW_UP)
    response = await client.post(BASE + "/stream", json=FOLLOW_UP)
    assert http.status_code == 502 and "partial" not in http.text
    error = http.json()["detail"]
    assert error["code"] == "chat_unconfirmed" and error["trace_id"] == "trace-42"
    assert frames(response) == [ACCEPTED, CHUNK, {"type": "error", "data": error}]
    assert PRIVATE not in http.text + response.text + caplog.text
    assert "other" not in http.text + response.text and chat.closed


@pytest.mark.parametrize("data", [
    {"session_id": "other", "trace_id": "trace-42"}, {"trace_id": "trace-42"},
    *[{"session_id": "s1", "trace_id": trace} for trace in (None, 42, " ", ".", "..", "x\r\nX-Bad: 1")],
])
async def test_invalid_connected_cannot_claim_a_run_or_expose_content(chat, client, data):
    chat.events = [{"type": "connected", "data": data}, CHUNK, DONE]
    http = await client.post(BASE + "/message", json=FOLLOW_UP)
    assert http.status_code == 502 and "x-trace-id" not in http.headers
    error, = frames(await client.post(BASE + "/stream", json=FOLLOW_UP))
    assert error["type"] == "error" and error["data"]["code"] == "chat_unconfirmed"
    assert "trace_id" not in error["data"] and http.json() == {"detail": error["data"]}


async def test_late_connected_cannot_claim_legacy_text(chat, client):
    chat.events = [CHUNK, ACCEPTED, DONE]
    http = await client.post(BASE + "/message", json=FOLLOW_UP)
    assert http.status_code == 502 and "x-trace-id" not in http.headers
    chunk, error = frames(await client.post(BASE + "/stream", json=FOLLOW_UP))
    assert chunk == CHUNK and error["type"] == "error" and "trace_id" not in error["data"]


async def test_internal_events_are_ignored_even_with_non_object_data(chat, client):
    chat.events = [ACCEPTED, {"type": "_citations", "data": [PRIVATE]}, CHUNK, DONE]
    response = await client.post(BASE + "/stream", json=FOLLOW_UP)
    assert frames(response) == [ACCEPTED, CHUNK, DONE]


async def test_sse_encoding_failure_keeps_accepted_trace(chat, client, caplog):
    chat.events = [ACCEPTED, {"type": "retrieval_results", "data": {
        "results": [{"file": PRIVATE, "relevance": float("nan")}],
    }}, CHUNK, DONE]
    response = await client.post(BASE + "/stream", json=FOLLOW_UP)
    start, error = frames(response)
    assert error["type"] == "error" and error["data"]["trace_id"] == "trace-42"
    assert start == ACCEPTED and chat.closed and PRIVATE not in response.text + caplog.text


async def test_http_response_validation_failure_keeps_accepted_trace(chat, client, caplog):
    chat.events = [ACCEPTED, {"type": "resolved", "data": {"resolved": [PRIVATE]}}, CHUNK, DONE]
    http = await client.post(BASE + "/message", json=FOLLOW_UP)
    assert http.status_code >= 500 and http.headers.get("X-Trace-Id") == "trace-42"
    assert PRIVATE not in http.text + caplog.text and "partial" not in http.text


@pytest.mark.parametrize("failure,code,status,detail", [
    (False, "access_revoked", 401, "authentication_required"),
    (identity.AnswerUnavailable(), "conversation_unavailable", 404, "conversation_unavailable"),
    (libraries.Unavailable(), "library_access_revoked", 404, "library_access_revoked"),
    (RuntimeError(PRIVATE), "identity_unavailable", 503, "identity_unavailable"),
])
async def test_final_access_failure_keeps_trace_and_http_detail(chat, client, monkeypatch, caplog,
                                                               failure, code, status, detail):
    chat.events = [ACCEPTED, CHUNK, DONE]
    check = AsyncMock(side_effect=failure or None, return_value=False)
    for module in (routes, sse):
        monkeypatch.setattr(module, "chat_options", AsyncMock(return_value={"still_authorized": check}))
    http = await client.post(BASE + "/message", json=FOLLOW_UP)
    response = await client.post(BASE + "/stream", json=FOLLOW_UP)
    assert http.status_code == status and http.json() == {"detail": detail}
    assert http.headers.get("X-Trace-Id") == "trace-42"
    start, chunk, error = frames(response)
    assert (start, chunk, error["type"]) == (ACCEPTED, CHUNK, "error")
    assert error["data"]["code"] == code and error["data"]["trace_id"] == "trace-42"
    assert PRIVATE not in http.text + response.text + caplog.text
    assert [call.kwargs for call in check.await_args_list] == [{"answer": ("s1", "trace-42")}] * 2


async def test_rejection_without_acceptance_has_no_trace(chat, client):
    chat.events = [{"type": "error", "data": {"code": "access_revoked", "message": "当前会话不可访问"}}]
    http = await client.post(BASE + "/message", json=FOLLOW_UP)
    assert http.status_code == 401 and http.json() == {"detail": "authentication_required"}
    assert "x-trace-id" not in http.headers
    assert frames(await client.post(BASE + "/stream", json=FOLLOW_UP)) == chat.events


@pytest.mark.parametrize("endpoint", ["message", "stream", "stream-get"])
async def test_only_registration_error_can_report_confirmed_trace_before_connected(chat, client, endpoint):
    chat.events = [{"type": "error", "data": {**REGISTRATION["data"], "detail": PRIVATE, "run_id": 5}}]
    if endpoint == "message":
        http = await client.post(BASE + "/message", json=QUESTION)
        assert http.status_code == 502 and http.headers.get("X-Trace-Id") == "trace-42"
        assert http.json() == {"detail": REGISTRATION["data"]}
    else:
        response = (await client.get(BASE + "/stream-get", params=QUESTION) if endpoint == "stream-get"
                    else await client.post(BASE + "/stream", json=QUESTION))
        assert frames(response) == [REGISTRATION]
    assert chat.closed


@pytest.mark.parametrize("events", [
    pytest.param([{"type": "error", "data": {**ERROR["data"], "trace_id": "trace-42"}}], id="generation"),
    pytest.param([{"type": "error", "data": {**REGISTRATION["data"], "code": "access_revoked"}}], id="access"),
    pytest.param([{"type": "error", "data": {"code": "registration", "message": "未受理"}}], id="missing"),
    pytest.param([{"type": "error", "data": {**REGISTRATION["data"], "trace_id": "x\r\ny"}}], id="unsafe"),
    pytest.param([{"type": "error", "data": {**REGISTRATION["data"], "session_id": "other"}}], id="foreign"),
    pytest.param([{"type": "connected", "data": {"session_id": "s1"}}, REGISTRATION], id="legacy-connected"),
    pytest.param([{"type": "_metadata", "data": {}}, REGISTRATION], id="internal-first"),
    pytest.param([CHUNK, REGISTRATION], id="late"),
    pytest.param([REGISTRATION, REGISTRATION], id="duplicate"),
    pytest.param([REGISTRATION, CHUNK], id="trailing-content"),
    pytest.param([REGISTRATION, RuntimeError(PRIVATE)], id="interrupted"),
])
async def test_unaccepted_error_cannot_supply_a_trace(chat, client, caplog, events):
    chat.events = events
    http = await client.post(BASE + "/message", json=FOLLOW_UP)
    response = await client.post(BASE + "/stream", json=FOLLOW_UP)
    assert http.status_code >= 400 and "x-trace-id" not in http.headers
    assert "trace_id" not in http.text + response.text
    assert PRIVATE not in http.text + response.text + caplog.text
    assert [e["type"] for e in frames(response) if e["type"] in ("error", "done")] == ["error"]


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
