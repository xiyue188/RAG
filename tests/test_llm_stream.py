"""Offline stream contracts, using the installed SDKs' request and event shapes."""

import asyncio
import traceback
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import dashscope
import httpx
import pytest
from anthropic import Anthropic
from anthropic.lib.streaming import MessageStreamManager
from anthropic.resources.messages import Messages
from anthropic.types import ContentBlockDeltaEvent, MessageDeltaEvent, MessageStopEvent
from dashscope.api_entities.dashscope_response import GenerationOutput, GenerationResponse
from openai import OpenAI
from openai.resources.chat.completions import Completions
from openai.types.chat import ChatCompletionChunk
from zhipuai.api_resource.chat.completions import Completions as ZhipuCompletions
from zhipuai.types.chat.chat_completion_chunk import ChatCompletionChunk as ZhipuChunk

from rag import llm


PRIVATE = "synthetic-private-prompt-and-key"


class _Stream:
    def __init__(self, *events, zhipu=False):
        self.events = events
        self.closed = Mock()
        if zhipu:  # StreamResponse in zhipuai 2.0.1 only exposes response.close().
            self.response = SimpleNamespace(close=self.closed)
        else:
            self.close = self.closed

    def __iter__(self):
        for event in self.events:
            if isinstance(event, BaseException):
                raise event
            yield event

    @property
    def text_stream(self):
        return (event.delta.text for event in self if event.type == "content_block_delta")


def _client(monkeypatch, provider, *attempts):
    if provider == "anthropic":
        sdk = SimpleNamespace(messages=create_autospec(Messages, instance=True))
        request = sdk.messages.stream
        request.side_effect = [MessageStreamManager(lambda s=s: s) for s in attempts]
    elif provider == "qwen":
        sdk = dashscope
        request = create_autospec(dashscope.Generation.call, side_effect=attempts)
        monkeypatch.setattr(dashscope.Generation, "call", request)
    else:
        resource = Completions if provider == "openai" else ZhipuCompletions
        completions = create_autospec(resource, instance=True)
        sdk = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        request = completions.create
        request.side_effect = attempts
    monkeypatch.setattr(llm, "get_llm_config", lambda: {"api_key": "offline", "model": "test"})
    monkeypatch.setattr(llm.LLMClient, "_init_client", lambda self: setattr(self, "client", sdk))
    monkeypatch.setattr(llm.LLMClient, "_RETRY_DELAY", 0)
    return llm.LLMClient(provider), request


def _delta(content=None, finish=None, *, model=ChatCompletionChunk):
    return model(id="id", created=1, model="test", object="chat.completion.chunk", choices=[{
        "index": 0, "delta": {"content": content}, "finish_reason": finish,
    }])


def _generate(client, stream):
    if stream:
        return "".join(client.stream_generate("question", system_prompt="system"))
    return client.generate("question", system_prompt="system")


@pytest.mark.parametrize("stream", [False, True], ids=["sync", "stream"])
def test_attempt_check_failure_is_never_retried_or_wrapped(monkeypatch, stream):
    client, request = _client(monkeypatch, "openai")
    failure = TimeoutError("timeout checking access")
    check = Mock(side_effect=failure)
    scoped = client.with_attempt_check(check)
    check.assert_not_called()
    with pytest.raises(TimeoutError) as error:
        _generate(scoped, stream)
    assert error.value is failure
    check.assert_called_once_with()
    request.assert_not_called()


@pytest.mark.parametrize("stream", [False, True], ids=["sync", "stream"])
@pytest.mark.parametrize("provider, sdk", [("openai", OpenAI), ("anthropic", Anthropic)])
def test_attempt_check_rejects_retry_after_timeout(monkeypatch, provider, sdk, stream):
    events = []
    revoked = PermissionError("access revoked")

    def check():
        events.append("check")
        if "backoff" in events:
            raise revoked

    def offline(request):
        events.append(request.method)
        raise httpx.ReadTimeout(PRIVATE, request=request)

    monkeypatch.setattr(llm.time, "sleep", lambda seconds: events.append("backoff"))
    client, _ = _client(monkeypatch, provider)
    with httpx.Client(transport=httpx.MockTransport(offline), trust_env=False) as transport:
        client.client = sdk(api_key="offline", base_url="https://offline.invalid/",
                            http_client=transport, max_retries=1)
        scoped = client.with_attempt_check(check)
        with pytest.raises(PermissionError) as error:
            _generate(scoped, stream)
        assert error.value is revoked
        assert events == ["check", "POST", "backoff", "check"]
        assert client.client.max_retries == 1


def test_attempt_checks_are_isolated_across_parallel_calls(monkeypatch):
    client, request = _client(monkeypatch, "openai", _Stream(_delta("other", "stop")),
                              _Stream(_delta("original", "stop")))
    together = Barrier(2, timeout=5)

    def deny():
        together.wait()
        raise PermissionError("access revoked")

    denied = client.with_attempt_check(deny)
    allowed = client.with_attempt_check(together.wait)
    assert denied is not allowed and allowed is not client and denied is not client
    assert denied.client is allowed.client is client.client
    assert denied.config is allowed.config is client.config
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(denied.generate, "question")
        assert _generate(allowed, stream=True) == "other"
        with pytest.raises(PermissionError):
            pending.result()
    assert _generate(client, stream=True) == "original"
    assert request.call_count == 2


def test_timeout_after_first_token_never_replays_answer(monkeypatch, caplog):
    partial = _Stream(_delta("A"), TimeoutError("timeout " + PRIVATE))
    replay = _Stream(_delta("AB", "stop"))
    client, request = _client(monkeypatch, "openai", partial, replay)
    answer = []
    with pytest.raises(RuntimeError) as error:
        answer.extend(client.answer_without_context_stream(PRIVATE))
    assert answer == ["A"] and request.call_count == 1
    partial.closed.assert_called_once()
    assert PRIVATE not in caplog.text + "".join(traceback.format_exception(error.value))


def test_transient_failure_before_first_text_retries_and_closes(monkeypatch, caplog):
    first = _Stream(_delta(), _delta(""), httpx.ReadTimeout(PRIVATE))
    second = _Stream(_delta("A"), _delta(" B", "stop"))
    client, request = _client(monkeypatch, "openai", first, second)
    assert list(client.stream_generate("question", temperature=0, max_tokens=5)) == ["A", " B"]
    assert request.call_count == 2
    assert request.call_args.kwargs["temperature"] == 0
    assert request.call_args.kwargs["max_tokens"] == 5
    assert request.call_args.kwargs["stream"] is True
    first.closed.assert_called_once()
    second.closed.assert_called_once()
    assert PRIVATE not in caplog.text


@pytest.mark.parametrize("failure, count", [(TimeoutError, 3), (ValueError, 1)])
def test_request_failures_are_bounded_and_redacted(monkeypatch, caplog, failure, count):
    client, request = _client(monkeypatch, "openai", *(failure(PRIVATE) for _ in range(4)))
    with pytest.raises(RuntimeError) as error:
        list(client.stream_generate(PRIVATE))
    assert request.call_count == count
    assert PRIVATE not in caplog.text + "".join(traceback.format_exception(error.value))


@pytest.mark.parametrize("provider, sdk", [("openai", OpenAI), ("anthropic", Anthropic)])
def test_real_sdk_retries_cannot_multiply_attempt_budget(monkeypatch, provider, sdk):
    attempts = []

    def offline(request):
        attempts.append(request.method)
        raise httpx.ConnectError(PRIVATE, request=request)

    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)
    client, _ = _client(monkeypatch, provider)
    with httpx.Client(transport=httpx.MockTransport(offline), trust_env=False) as transport:
        client.client = sdk(api_key="offline", base_url="https://offline.invalid/",
                            http_client=transport, max_retries=1)
        with pytest.raises(RuntimeError):
            list(client.stream_generate("question", system_prompt="system"))
        assert client.client.max_retries == 1  # Do not mutate the shared client.
    assert attempts == ["POST"] * 3


def test_nontransport_error_must_not_retry_because_of_prompt_text(monkeypatch):
    client, request = _client(monkeypatch, "openai", ValueError("invalid input: connection timeout"))
    with pytest.raises(RuntimeError):
        list(client.stream_generate("question"))
    request.assert_called_once()


@pytest.mark.parametrize("events", [
    [], [_delta(None, "stop")], [_delta(" \n", "stop")], [_delta("partial")],
    [_delta("A"), _delta(None, "length")], [_delta("A", "content_filter")],
    [_delta("A", "tool_calls")], [_delta("A", "stop"), _delta("B", "stop")],
])
def test_empty_truncated_or_conflicting_stream_cannot_succeed(monkeypatch, events):
    stream = _Stream(*events)
    client, request = _client(monkeypatch, "openai", stream)
    with pytest.raises(RuntimeError):
        list(client.stream_generate("question"))
    request.assert_called_once()
    stream.closed.assert_called_once()


@pytest.mark.parametrize("provider, model", [("openai", ChatCompletionChunk), ("zhipu", ZhipuChunk)])
def test_chat_stream_accepts_usage_only_frame_and_closes(monkeypatch, provider, model):
    usage = model(id="id", created=1, model="test", object="chat.completion.chunk", choices=[],
                  usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})
    stream = _Stream(_delta("A", model=model), _delta(None, "stop", model=model), usage,
                     zhipu=provider == "zhipu")
    client, request = _client(monkeypatch, provider, stream)
    assert list(client.answer_with_context_stream("question", "source")) == ["A"]
    request.assert_called_once()
    stream.closed.assert_called_once()


def test_consumer_close_stops_reading_and_releases_zhipu_response(monkeypatch):
    stream = _Stream(_delta("A", model=ZhipuChunk), AssertionError("read ahead"), zhipu=True)
    client, request = _client(monkeypatch, "zhipu", stream)
    answer = client.answer_smart_stream("question", [])
    assert next(answer)["mode"] == "without_context"
    assert next(answer) == "A"
    answer.close()
    request.assert_called_once()
    stream.closed.assert_called_once()


def test_cancellation_is_not_converted_to_model_failure(monkeypatch):
    stream = _Stream(asyncio.CancelledError())
    client, request = _client(monkeypatch, "openai", stream)
    with pytest.raises(asyncio.CancelledError):
        next(client.stream_generate("question"))
    request.assert_called_once()
    stream.closed.assert_called_once()


def test_citation_consumer_close_releases_response_even_if_cleanup_fails(monkeypatch, caplog):
    stream = _Stream(_delta("A"), AssertionError("read ahead"))
    stream.closed.side_effect = OSError(PRIVATE)
    client, request = _client(monkeypatch, "openai", stream)
    answer = client.answer_with_citations_stream("question", [{"document": "source", "metadata": {}}])
    assert next(answer)["mode"] == "with_citations"
    assert next(answer) == "A"
    answer.close()
    stream.closed.assert_called_once()
    request.assert_called_once()
    assert PRIVATE not in caplog.text


@pytest.mark.parametrize("reason, stopped, valid", [
    ("end_turn", True, True), ("stop_sequence", True, True), ("max_tokens", True, False),
    (None, True, False), ("end_turn", False, False),
])
def test_anthropic_needs_normal_reason_and_message_stop(monkeypatch, reason, stopped, valid):
    events = [ContentBlockDeltaEvent(type="content_block_delta", index=0,
                                     delta={"type": "text_delta", "text": "A"}),
              MessageDeltaEvent(type="message_delta", delta={"stop_reason": reason},
                                usage={"output_tokens": 1})]
    if stopped:
        events.append(MessageStopEvent(type="message_stop"))
    stream = _Stream(*events)
    client, request = _client(monkeypatch, "anthropic", stream)
    answer = client.stream_generate("question")
    if valid:
        assert list(answer) == ["A"]
    else:
        with pytest.raises(RuntimeError):
            list(answer)
    request.assert_called_once()
    stream.closed.assert_called_once()


def _qwen(text, reason):
    output = GenerationOutput(choices=[{"finish_reason": reason,
                                        "message": {"role": "assistant", "content": text}}])
    return GenerationResponse(status_code=200, output=output)


def test_qwen_requests_incremental_text_and_closes(monkeypatch):
    stream = _Stream(_qwen("A", "null"), _qwen("B", "stop"))
    client, request = _client(monkeypatch, "qwen", stream)
    assert list(client.stream_generate("question")) == ["A", "B"]
    assert request.call_args.kwargs["incremental_output"] is True
    assert request.call_args.kwargs["result_format"] == "message"
    stream.closed.assert_called_once()


@pytest.mark.parametrize("last", [
    pytest.param(_qwen("", "length"), id="length"),
    pytest.param(GenerationResponse(status_code=400, message=PRIVATE), id="api-error"),
])
def test_qwen_rejects_truncation_and_private_api_error(monkeypatch, caplog, last):
    stream = _Stream(_qwen("A", None), last)
    client, request = _client(monkeypatch, "qwen", stream)
    answer = client.stream_generate("question")
    assert next(answer) == "A"
    with pytest.raises(RuntimeError) as error:
        next(answer)
    assert PRIVATE not in caplog.text + "".join(traceback.format_exception(error.value))
    request.assert_called_once()
    stream.closed.assert_called_once()
